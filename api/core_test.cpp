#include "gtest/gtest.h"
#include "../support/main_thread_support.hpp"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Core/SessionManager.hpp"
#include "MayaFlux/Core/Windowing/WindowManager.hpp"
#include "MayaFlux/Kriya/BroadcastEvents.hpp"
#include "MayaFlux/Nodes/Generators/Sine.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

#include "MayaFlux/MayaFlux.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using namespace std::chrono_literals;

    constexpr auto k_end_deadline = 10s;

    struct StreamCase {
        const char* name;
        uint32_t sample_rate;
        uint32_t buffer_size;
        uint32_t channels;
    };

    template <typename Predicate>
    bool eventually(Predicate predicate, std::chrono::milliseconds timeout = 2s)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            if (predicate()) {
                return true;
            }
            service_main_queue();
        }
        return predicate();
    }

    /**
     * @brief Run @p work on its own thread and abort the process if it outlives the deadline.
     *
     * A deadlocked End() would otherwise hang the whole test binary, including its exit.
     * The main queue is served meanwhile, as an application's main loop does.
     */
    template <typename Work>
    void run_or_abort(Work work, const char* what)
    {
        auto done = std::make_shared<std::promise<void>>();
        auto finished = done->get_future();
        std::thread([done, work = std::move(work)]() mutable {
            work();
            done->set_value();
        }).detach();

        const auto deadline = std::chrono::steady_clock::now() + k_end_deadline;
        while (finished.wait_for(0s) != std::future_status::ready) {
            if (std::chrono::steady_clock::now() >= deadline) {
                std::cerr << "core_test: " << what << " did not finish within the deadline, aborting\n"
                          << std::flush;
                std::_Exit(EXIT_FAILURE);
            }
            service_main_queue();
        }
    }

    class StartGate {
    public:
        void open() { m_open.store(true, std::memory_order_release); }

        void wait() const
        {
            while (!m_open.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }

    private:
        std::atomic<bool> m_open { false };
    };

    class ApiCoreTest : public ::testing::Test {
    protected:
        void SetUp() override { MayaFlux::End(); }
        void TearDown() override { MayaFlux::End(); }
    };

    class ApiCoreThreadsTest : public ::testing::TestWithParam<size_t> {
    protected:
        void SetUp() override { MayaFlux::End(); }
        void TearDown() override { MayaFlux::End(); }
    };

    class ApiCoreEngineTest : public ::testing::TestWithParam<StreamCase> {
    protected:
        void SetUp() override
        {
            MayaFlux::End();
            const auto& stream = GetParam();
            MayaFlux::Init(stream.sample_rate, stream.buffer_size, stream.channels, 0);
            MayaFlux::Start();
        }

        void TearDown() override { MayaFlux::End(); }
    };

} // namespace

TEST_F(ApiCoreTest, ContextIsTheSameEngineAcrossCalls)
{
    auto* first = &MayaFlux::get_context();
    auto* second = &MayaFlux::get_context();

    EXPECT_EQ(first, second);
    EXPECT_TRUE(MayaFlux::is_initialized());
}

TEST_F(ApiCoreTest, EndWithoutAnEngineIsHarmless)
{
    MayaFlux::End();
    MayaFlux::End();

    EXPECT_FALSE(MayaFlux::is_initialized());
}

TEST_F(ApiCoreTest, EndIsIdempotent)
{
    (void)MayaFlux::get_context();

    MayaFlux::End();
    MayaFlux::End();
    MayaFlux::End();

    EXPECT_FALSE(MayaFlux::is_initialized());
}

TEST_F(ApiCoreTest, UnblockWithoutEngineIsHarmless)
{
    MayaFlux::End();
    MayaFlux::Unblock();

    EXPECT_FALSE(MayaFlux::is_initialized());
}

MAYAFLUX_TEST_WITH(TEST_F, ApiCoreTest, UnblockDoesNotTearDownTheEngine, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::audio_output, ::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
{
    MayaFlux::Init(48000, 512, 2, 0);
    MayaFlux::Unblock();

    EXPECT_TRUE(MayaFlux::is_initialized());
    EXPECT_TRUE(MayaFlux::is_configured());
}

#ifndef MAYAFLUX_PLATFORM_MACOS
TEST_F(ApiCoreTest, UnblockReleasesAwait)
{
    (void)MayaFlux::get_context();

    auto done = std::make_shared<std::promise<void>>();
    auto finished = done->get_future();
    std::thread([done] {
        MayaFlux::Await();
        done->set_value();
    }).detach();

    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(finished.wait_for(0s), std::future_status::timeout);

    MayaFlux::Unblock();

    if (finished.wait_for(k_end_deadline) != std::future_status::ready) {
        std::cerr << "core_test: Await did not return after Unblock, aborting\n"
                  << std::flush;
        std::_Exit(EXIT_FAILURE);
    }
    EXPECT_TRUE(MayaFlux::is_initialized());
}
#endif

TEST_F(ApiCoreTest, AGetterAfterEndCreatesAFreshEngine)
{
    (void)MayaFlux::get_context();
    MayaFlux::End();
    ASSERT_FALSE(MayaFlux::is_initialized());

    (void)MayaFlux::get_context();

    EXPECT_TRUE(MayaFlux::is_initialized());
}

TEST_F(ApiCoreTest, EndReleasesTheStatesAndTheNextEngineStartsWithNone)
{
    struct Tracked {
        std::shared_ptr<int> held = std::make_shared<int>(1);
        int value = 0;
    };
    MayaFlux::Init(48000, 512, 2, 0);
    std::weak_ptr<int> watched = MayaFlux::state<Tracked>().held;
    MayaFlux::state<Tracked>().value = 5;

    MayaFlux::End();
    EXPECT_TRUE(watched.expired());

    MayaFlux::Init(48000, 512, 2, 0);
    EXPECT_EQ(MayaFlux::state<Tracked>().value, 0);
    MayaFlux::End();
}

TEST_F(ApiCoreTest, EndReleasesWhatTheExecutableStored)
{
    (void)MayaFlux::get_context();
    std::weak_ptr<int> watched = MayaFlux::store(std::make_shared<int>(1));
    ASSERT_FALSE(watched.expired());

    MayaFlux::End();

    EXPECT_TRUE(watched.expired()) << "the library and this executable hold separate persistent stores";
}

TEST_P(ApiCoreThreadsTest, ConcurrentFirstGettersAgreeOnOneEngine)
{
    const size_t thread_count = GetParam();
    constexpr int k_rounds = 50;

    for (int round = 0; round < k_rounds; ++round) {
        MayaFlux::End();

        StartGate gate;
        std::vector<Core::Engine*> seen(thread_count, nullptr);
        std::vector<std::thread> threads;
        threads.reserve(thread_count);

        for (size_t i = 0; i < thread_count; ++i) {
            threads.emplace_back([&gate, &seen, i] {
                gate.wait();
                seen[i] = &MayaFlux::get_context();
            });
        }

        gate.open();
        for (auto& thread : threads) {
            thread.join();
        }

        auto* published = &MayaFlux::get_context();
        for (auto* engine : seen) {
            ASSERT_EQ(engine, published) << "round " << round;
        }
    }
}

TEST_P(ApiCoreThreadsTest, ConcurrentEndsAllReturnAndLeaveNoEngine)
{
    const size_t thread_count = GetParam();

    (void)MayaFlux::get_context();

    run_or_abort([thread_count] {
        StartGate gate;
        std::vector<std::thread> threads;
        threads.reserve(thread_count);

        for (size_t i = 0; i < thread_count; ++i) {
            threads.emplace_back([&gate] {
                gate.wait();
                MayaFlux::End();
            });
        }

        gate.open();
        for (auto& thread : threads) {
            thread.join();
        }
    },
        "concurrent End");

    EXPECT_FALSE(MayaFlux::is_initialized());
}

TEST_P(ApiCoreThreadsTest, GettersRacingEndNeverStallIt)
{
    const size_t thread_count = GetParam();

    (void)MayaFlux::get_context();

    auto stop = std::make_shared<std::atomic<bool>>(false);
    auto spins = std::make_shared<std::atomic<uint64_t>>(0);
    std::vector<std::thread> hammers;
    hammers.reserve(thread_count);

    for (size_t i = 0; i < thread_count; ++i) {
        hammers.emplace_back([stop, spins] {
            while (!stop->load(std::memory_order_acquire)) {
                (void)&MayaFlux::get_context();
                spins->fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    ASSERT_TRUE(eventually([&] { return spins->load(std::memory_order_relaxed) > 1000; }));

    run_or_abort([] { MayaFlux::End(); }, "End with getters running on other threads");

    stop->store(true, std::memory_order_release);
    for (auto& hammer : hammers) {
        hammer.join();
    }
}

MAYAFLUX_TEST_WITH(TEST_P, ApiCoreEngineTest, GlobalGetterOnTheAudioThreadDoesNotDeadlockEnd, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::audio_output, ::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
{
    auto calls = std::make_shared<std::atomic<int>>(0);
    auto sine = std::make_shared<Nodes::Generator::Sine>(440.0F, 0.5F);
    sine->on_tick([calls](const Nodes::NodeContext&) {
        (void)MayaFlux::get_scheduler();
        calls->fetch_add(1, std::memory_order_relaxed);
    });
    MayaFlux::get_node_graph_manager()->add_to_root(sine, Nodes::ProcessingToken::AUDIO_RATE);

    ASSERT_TRUE(eventually([&] { return calls->load(std::memory_order_relaxed) > 0; }))
        << "the audio thread never ran the callback";

    run_or_abort([] { MayaFlux::End(); }, "End with a global getter on the audio thread");

    EXPECT_FALSE(MayaFlux::is_initialized());
}

MAYAFLUX_TEST_WITH(TEST_P, ApiCoreEngineTest, GlobalGettersOnEveryDomainThreadDoNotDeadlockEnd, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::audio_output, ::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
{
    auto calls = std::make_shared<std::atomic<int>>(0);
    auto sine = std::make_shared<Nodes::Generator::Sine>(440.0F, 0.5F);
    sine->on_tick([calls](const Nodes::NodeContext&) {
        (void)MayaFlux::get_scheduler();
        (void)MayaFlux::get_node_graph_manager();
        (void)MayaFlux::get_buffer_manager();
        calls->fetch_add(1, std::memory_order_relaxed);
    });
    MayaFlux::get_node_graph_manager()->add_to_root(sine, Nodes::ProcessingToken::AUDIO_RATE);

    ASSERT_TRUE(eventually([&] { return calls->load(std::memory_order_relaxed) > 0; }));

    run_or_abort([] { MayaFlux::End(); }, "End with several global getters on the audio thread");

    EXPECT_FALSE(MayaFlux::is_initialized());
}

struct SessionTestState {
    std::atomic<int> beats { 0 };
};

MAYAFLUX_TEST_WITH(TEST_P, ApiCoreEngineTest, ASessionTakesWhatItsCodeMadeAndLeavesTheRest, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::audio_output, ::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
{
    auto outside = std::make_shared<std::atomic<int>>(0);
    MayaFlux::schedule_metro(0.005, [outside] { ++*outside; }, "outside");
    const auto windows = MayaFlux::get_window_manager().window_count();
    const auto nodes = MayaFlux::get_node_graph_manager()->get_registered_nodes().size();

    const auto session = MayaFlux::create_session("inside");
    ASSERT_NE(session, nullptr);
    EXPECT_EQ(MayaFlux::get_session_manager()->all_sessions(), std::vector { session });

    for (int round = 0; round < 3; ++round) {
        MayaFlux::open_session(session);
        auto& state = MayaFlux::state<SessionTestState>();
        EXPECT_EQ(state.beats.load(), 0) << "a fresh state each time";
        auto tone = vega.Sine(220.0F, 0.0F) | Audio;
        auto buffer = vega.AudioBuffer() | Audio[0];
        const auto window = MayaFlux::create_window({ .title = "session window", .width = 64, .height = 64 });
        ASSERT_NE(window, nullptr) << "the title is free again after a release";
        window->show();
        MayaFlux::schedule_metro(0.005, [&state] { ++state.beats; });
        MayaFlux::close_session(session);

        EXPECT_TRUE(eventually([&] { return state.beats.load() > 2; })) << "closing leaves it running";
        MayaFlux::release_session(session);

        EXPECT_TRUE(window->should_close());
        EXPECT_EQ(MayaFlux::get_node_graph_manager()->get_registered_nodes().size(), nodes);
        EXPECT_TRUE(MayaFlux::internal::held_states().empty());
    }

    EXPECT_TRUE(eventually([&] { return MayaFlux::get_window_manager().window_count() == windows; }));
    const int heard = outside->load();
    EXPECT_TRUE(eventually([&] { return outside->load() > heard; }));

    const auto coded = MayaFlux::create_session([] { auto tone = vega.Sine(110.0F, 0.0F) | Audio; }, "coded");
    ASSERT_NE(coded, nullptr);
    EXPECT_EQ(coded->name(), "coded");
    for (int round = 0; round < 2; ++round) {
        MayaFlux::run_session(coded);
        EXPECT_EQ(MayaFlux::get_node_graph_manager()->get_registered_nodes().size(), nodes + 1);
        MayaFlux::release_session(coded);
        EXPECT_EQ(MayaFlux::get_node_graph_manager()->get_registered_nodes().size(), nodes);
    }

    const auto manager = MayaFlux::get_session_manager();
    const auto everything = [&] { return manager->registered().size(); };
    const size_t before = everything();
    EXPECT_EQ(manager->outside().size(), before) << "no session has anything";
    MayaFlux::run_session(coded);
    MayaFlux::open_session(session);
    const auto shown = MayaFlux::create_window({ .title = "looked into", .width = 64, .height = 64 });
    MayaFlux::schedule_metro(0.005, [] { });
    EXPECT_EQ(manager->registered(session).windows.size(), 1U) << "while it is open";
    EXPECT_EQ(manager->registered(session).tasks.size(), 1U);
    EXPECT_EQ(manager->sessions_with(shown), std::vector { session });
    EXPECT_EQ(manager->open_sessions(), std::vector { session });
    MayaFlux::close_session(session);
    EXPECT_EQ(manager->registered(coded).nodes.size(), 1U);
    EXPECT_EQ(manager->outside().size(), before);
    EXPECT_EQ(everything(), before + manager->registered(session).size() + manager->registered(coded).size());
    MayaFlux::release_all_sessions();
    EXPECT_TRUE(eventually([&] { return everything() == before; }));
    EXPECT_TRUE(manager->sessions_with(shown).empty());

    MayaFlux::remove_session(coded);
    MayaFlux::run_session(coded);
    EXPECT_EQ(coded->size(), 0U);

    std::vector<int> found;
    const auto signal = std::make_shared<Vruta::BroadcastSource<int>>();
    const auto use_state = [&found](int left) {
        found.push_back(MayaFlux::state<SessionTestState>().beats.exchange(left));
        auto tone = vega.Sine(110.0F, 0.0F) | Audio;
    };
    const auto first = MayaFlux::create_session([use_state] { use_state(1); }, "first");
    const auto second = MayaFlux::create_session([use_state] { use_state(2); }, "second");
    first->add([signal, second] {
        MayaFlux::get_event_manager()->add_event(std::make_shared<Vruta::Event>(
            Kriya::on_signal(signal, [second](int) { MayaFlux::run_exclusive_session(second); })));
    });
    const auto alongside = MayaFlux::create_session([] { auto tone = vega.Sine(55.0F, 0.0F) | Audio; }, "alongside");

    MayaFlux::run_session(alongside);
    MayaFlux::run_session(first);
    EXPECT_EQ(alongside->size(), 1U);
    EXPECT_EQ(first->size(), 3U);
    signal->signal(1);
    signal->signal(1);
    EXPECT_EQ(alongside->size(), 0U);
    EXPECT_EQ(first->size(), 0U) << "its own event ended it";
    EXPECT_EQ(second->size(), 2U);
    MayaFlux::run_exclusive_session(second);
    EXPECT_EQ(second->size(), 2U) << "it starts over when it is up";
    EXPECT_EQ(found, (std::vector { 0, 0, 0 })) << "no state is handed over";
    MayaFlux::release_all_sessions();
    EXPECT_EQ(MayaFlux::get_node_graph_manager()->get_registered_nodes().size(), nodes);
    MayaFlux::run_exclusive_session(nullptr);

    run_or_abort([] { MayaFlux::End(); }, "End after sessions");
    EXPECT_EQ(MayaFlux::get_session_manager(), nullptr);
    EXPECT_EQ(MayaFlux::create_session("late"), nullptr);
    EXPECT_EQ(MayaFlux::create_session([] { }), nullptr);
    MayaFlux::release_session(session);
}

INSTANTIATE_TEST_SUITE_P(ThreadCounts, ApiCoreThreadsTest,
    ::testing::Values(2U, 8U, 32U),
    [](const auto& info) { return "Threads" + std::to_string(info.param); });

INSTANTIATE_TEST_SUITE_P(StreamLayouts, ApiCoreEngineTest,
    ::testing::Values(
        StreamCase { "Stereo48k512", 48000, 512, 2 },
        StreamCase { "Mono44k256", 44100, 256, 1 },
        StreamCase { "Stereo48k64", 48000, 64, 2 }),
    [](const auto& info) { return info.param.name; });

} // namespace MayaFlux::Test
