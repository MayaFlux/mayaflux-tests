#include <chrono>
#include <future>

#include "../support/registered_rates.hpp"
#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Core/Engine.hpp"
#include "MayaFlux/Core/SessionManager.hpp"
#include "MayaFlux/Core/SubsystemManager.hpp"
#include "MayaFlux/Core/Subsystems/AudioSubsystem.hpp"
#include "MayaFlux/Core/Subsystems/GraphicsSubsystem.hpp"
#include "MayaFlux/Core/Windowing/WindowManager.hpp"
#include "MayaFlux/Kriya/Tasks.hpp"
#include "MayaFlux/Nexus/Gallery.hpp"
#include "MayaFlux/Nexus/Tapestry.hpp"
#include "MayaFlux/Nodes/Generators/Sine.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"
#include "MayaFlux/Portal/Forma/Forma.hpp"
#include "MayaFlux/Portal/System/System.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/AudioBackendService.hpp"
#include "MayaFlux/Transitive/Memory/Persist.hpp"
#include "MayaFlux/Vruta/ChronUtils.hpp"
#include "MayaFlux/Vruta/Clock.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

#if defined(MAYAFLUX_PLATFORM_LINUX) || defined(MAYAFLUX_PLATFORM_MACOS)
#include <csignal>
#include <unistd.h>
#endif

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::audio_output, ::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))

namespace MayaFlux::Test {
namespace {

    using namespace std::chrono_literals;

    struct EngineCase {
        const char* name;
        uint32_t sample_rate;
        uint32_t buffer_size;
        uint32_t channels;
        uint32_t input_channels {};
    };

    Core::GlobalStreamInfo stream_for(const EngineCase& test_case)
    {
        Core::GlobalStreamInfo stream;
        stream.sample_rate = test_case.sample_rate;
        stream.buffer_size = test_case.buffer_size;
        stream.output.channels = test_case.channels;
        stream.input.enabled = test_case.input_channels > 0;
        stream.input.channels = test_case.input_channels;
        return stream;
    }

    Core::GlobalStreamInfo resolved_for(const EngineCase& test_case)
    {
        auto stream = stream_for(test_case);
        Core::SubsystemManager::resolve_configs(stream);
        return stream;
    }

    template <typename Predicate>
    bool eventually(Predicate predicate, std::chrono::milliseconds timeout = 2s)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            if (predicate()) {
                return true;
            }
            std::this_thread::sleep_for(2ms);
        }
        return predicate();
    }

    struct ShutdownRecord {
        bool initialized {};
        bool started {};
        bool stopped {};
        bool shutdown {};
        bool forma_available_at_stop {};
        bool system_available_at_stop {};
        bool forma_available_at_shutdown {};
    };

    class ShutdownProbe final : public Core::ISubsystem {
    public:
        explicit ShutdownProbe(ShutdownRecord& record)
            : record(record)
        {
        }

        void initialize(Core::SubsystemProcessingHandle& processing_handle) override
        {
            handle = &processing_handle;
            record.initialized = true;
        }

        void register_callbacks() override { }
        void start() override { record.started = true; }
        void stop() override
        {
            record.forma_available_at_stop = Portal::Forma::is_initialized();
            record.system_available_at_stop = Portal::System::is_initialized();
            record.stopped = true;
            record.started = false;
        }
        void pause() override { record.started = false; }
        void resume() override { record.started = true; }
        void shutdown() override
        {
            record.forma_available_at_shutdown = Portal::Forma::is_initialized();
            record.shutdown = true;
        }

        Core::SubsystemTokens get_tokens() const override
        {
            return {
                .Buffer = Buffers::ProcessingToken::AUDIO_BACKEND,
                .Node = Nodes::ProcessingToken::AUDIO_RATE,
                .Task = Vruta::ProcessingToken::SAMPLE_ACCURATE
            };
        }

        bool is_ready() const override { return record.initialized; }
        bool is_running() const override { return record.started; }
        Core::SubsystemType get_type() const override { return Core::SubsystemType::CUSTOM; }
        Core::SubsystemProcessingHandle* get_processing_context_handle() override { return handle; }

    private:
        ShutdownRecord& record;
        Core::SubsystemProcessingHandle* handle {};
    };

    class EngineConfigurationTest : public ::testing::TestWithParam<EngineCase> {
    protected:
        void SetUp() override { engine.Init(stream_for(GetParam())); }
        void TearDown() override
        {
            engine.Start();
            engine.End();
        }

        Core::Engine engine;
    };

    TEST_P(EngineConfigurationTest, AppliesStreamConfiguration)
    {
        const auto& requested = GetParam();
        const auto expected = resolved_for(requested);
        const auto& actual = engine.get_stream_info();
        EXPECT_TRUE(engine.is_configured());
        EXPECT_FALSE(engine.is_running());
        EXPECT_EQ(actual.sample_rate, expected.sample_rate);
        EXPECT_EQ(actual.buffer_size, expected.buffer_size);
        EXPECT_EQ(actual.output.channels, expected.output.channels);
        EXPECT_EQ(actual.input.enabled, requested.input_channels > 0);
        EXPECT_EQ(actual.input.channels, requested.input_channels);
    }

    TEST_P(EngineConfigurationTest, WiresCoreManagers)
    {
        ASSERT_NE(engine.get_scheduler(), nullptr);
        ASSERT_NE(engine.get_node_graph_manager(), nullptr);
        ASSERT_NE(engine.get_buffer_manager(), nullptr);
        EXPECT_NE(engine.get_event_manager(), nullptr);
        EXPECT_NE(engine.get_input_manager(), nullptr);
        EXPECT_NE(engine.get_io_manager(), nullptr);
        EXPECT_NE(engine.get_window_manager(), nullptr);
        const auto expected = resolved_for(GetParam());
        EXPECT_EQ(engine.get_scheduler()->get_rate(), expected.sample_rate);
        EXPECT_EQ(engine.get_buffer_manager()->get_buffer_size(Buffers::ProcessingToken::AUDIO_BACKEND), expected.buffer_size);
        EXPECT_EQ(engine.get_buffer_manager()->get_num_channels(Buffers::ProcessingToken::AUDIO_BACKEND), expected.output.channels);
    }

    TEST_P(EngineConfigurationTest, CreatesReadySubsystems)
    {
        auto manager = engine.get_subsystem_manager();
        ASSERT_NE(manager, nullptr);
        ASSERT_NE(manager->get_audio_subsystem(), nullptr);
        ASSERT_NE(manager->get_graphics_subsystem(), nullptr);
        ASSERT_NE(manager->get_input_subsystem(), nullptr);
        ASSERT_NE(manager->get_network_subsystem(), nullptr);
        EXPECT_TRUE(manager->get_audio_subsystem()->is_ready());
        EXPECT_TRUE(manager->get_graphics_subsystem()->is_ready());
        EXPECT_FALSE(manager->get_audio_subsystem()->is_running());
        EXPECT_FALSE(manager->get_graphics_subsystem()->is_running());
        EXPECT_NE(manager->get_audio_subsystem()->get_processing_context_handle(), nullptr);
        EXPECT_NE(manager->get_graphics_subsystem()->get_processing_context_handle(), nullptr);
    }

    TEST_P(EngineConfigurationTest, AllocatesEachOutputChannel)
    {
        auto buffers = engine.get_buffer_manager();
        ASSERT_NE(buffers, nullptr);
        for (uint32_t channel = 0; channel < resolved_for(GetParam()).output.channels; ++channel) {
            auto buffer = buffers->get_root_audio_buffer(Buffers::ProcessingToken::AUDIO_BACKEND, channel);
            ASSERT_NE(buffer, nullptr);
            EXPECT_EQ(buffer->get_channel_id(), channel);
            EXPECT_EQ(buffer->get_num_samples(), GetParam().buffer_size);
        }
    }

    INSTANTIATE_TEST_SUITE_P(StreamLayouts, EngineConfigurationTest,
        ::testing::Values(
            EngineCase { "Stereo48k", 48000, 512, 2 },
            EngineCase { "Mono44k", 44100, 256, 1 },
            EngineCase { "Duplex48k", 48000, 256, 2, 2 }),
        [](const auto& info) { return info.param.name; });

    class EngineRunningTest : public ::testing::TestWithParam<EngineCase> {
    protected:
        void SetUp() override
        {
            engine.Init(stream_for(GetParam()));
            engine.Start();
        }

        void TearDown() override { engine.End(); }

        Core::Engine engine;
    };

    TEST_P(EngineRunningTest, StartsActualAudioAndGraphicsBackends)
    {
        auto manager = engine.get_subsystem_manager();
        ASSERT_NE(manager, nullptr);
        ASSERT_NE(manager->get_audio_subsystem(), nullptr);
        ASSERT_NE(manager->get_graphics_subsystem(), nullptr);
        EXPECT_TRUE(engine.is_running());
        EXPECT_TRUE(manager->get_audio_subsystem()->is_running());
        EXPECT_TRUE(manager->get_graphics_subsystem()->is_running());
        EXPECT_TRUE(Portal::Forma::is_initialized());
        EXPECT_TRUE(Portal::System::is_initialized());
    }

    TEST_P(EngineRunningTest, AdvancesGraphicsFrameClock)
    {
        auto graphics = engine.get_subsystem_manager()->get_graphics_subsystem();
        ASSERT_NE(graphics, nullptr);
        const auto before = graphics->get_frame_clock().current_position();
        EXPECT_TRUE(eventually([&] { return graphics->get_frame_clock().current_position() > before; }));
    }

    TEST_P(EngineRunningTest, ProcessesRealAudioCallbacks)
    {
        auto* service = Registry::BackendRegistry::instance()
                            .get_service<Registry::Service::AudioBackendService>();
        ASSERT_NE(service, nullptr);
        auto callbacks = std::make_shared<std::atomic<uint32_t>>(0);
        const auto channels = resolved_for(GetParam()).output.channels;
        const auto observer = service->register_output_observer(
            [callbacks, channels](const double*, uint32_t samples) {
                if (samples >= channels && samples % channels == 0) {
                    callbacks->fetch_add(1, std::memory_order_release);
                }
            });
        const bool observed = eventually([&] { return callbacks->load(std::memory_order_acquire) >= 2; });
        service->unregister_output_observer(observer);
        EXPECT_TRUE(observed);
    }

    TEST_P(EngineRunningTest, PausesAndResumesSubsystems)
    {
        auto manager = engine.get_subsystem_manager();
        ASSERT_NE(manager, nullptr);
        engine.Pause();
        EXPECT_FALSE(engine.is_running());
        EXPECT_FALSE(manager->get_graphics_subsystem()->is_running());
        engine.Pause();
        engine.Resume();
        EXPECT_TRUE(engine.is_running());
        EXPECT_TRUE(manager->get_graphics_subsystem()->is_running());
        engine.Resume();
    }

    INSTANTIATE_TEST_SUITE_P(RealBackends, EngineRunningTest,
        ::testing::Values(
            EngineCase { "Stereo48k", 48000, 512, 2 },
            EngineCase { "Mono44k", 44100, 256, 1 }),
        [](const auto& info) { return info.param.name; });

    MAYAFLUX_TEST_WITH(TEST, EngineLifecycleTest, ConstructorHasNoActiveManagers, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        Core::Engine engine;
        EXPECT_FALSE(engine.is_configured());
        EXPECT_FALSE(engine.is_running());
        EXPECT_EQ(engine.get_scheduler(), nullptr);
        EXPECT_EQ(engine.get_node_graph_manager(), nullptr);
        EXPECT_EQ(engine.get_buffer_manager(), nullptr);
        EXPECT_EQ(engine.get_subsystem_manager(), nullptr);
        EXPECT_EQ(engine.get_gallery(), nullptr);
        EXPECT_NE(engine.get_stochastic_engine(), nullptr);
    }

    MAYAFLUX_TEST_WITH(TEST, EngineLifecycleTest, PauseResumeAndEndBeforeInitAreSafe, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        Core::Engine engine;
        engine.Pause();
        engine.Resume();
        engine.End();
        EXPECT_FALSE(engine.is_configured());
        EXPECT_FALSE(engine.is_running());
    }

    TEST(EngineLifecycleDeathTest, InitWithoutStartCanShutDown)
    {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(
            {
                Core::Engine engine;
                engine.Init(stream_for({ "Stereo48k", 48000, 512, 2 }));
                engine.End();
                if (engine.is_configured() || engine.is_running()) {
                    std::_Exit(1);
                }
                std::_Exit(0);
            },
            ::testing::ExitedWithCode(0), "");
    }

    TEST(EngineLifecycleTest, StartImplicitlyInitializes)
    {
        Core::Engine engine;
        engine.Start();
        ASSERT_TRUE(engine.is_configured());
        EXPECT_TRUE(engine.is_running());
        ASSERT_NE(engine.get_subsystem_manager(), nullptr);
        EXPECT_TRUE(engine.get_subsystem_manager()->get_audio_subsystem()->is_running());
        EXPECT_TRUE(engine.get_subsystem_manager()->get_graphics_subsystem()->is_running());
        engine.End();
        EXPECT_FALSE(engine.is_running());
    }

    TEST(EngineLifecycleTest, EndIsIdempotentAndAllowsRestart)
    {
        Core::Engine engine;
        engine.Start();
        engine.End();
        engine.End();
        EXPECT_FALSE(engine.is_configured());
        engine.Start();
        EXPECT_TRUE(engine.is_running());
        engine.End();
        EXPECT_FALSE(engine.is_running());
    }

    TEST(EngineFrameRateTest, TheSchedulerIsGivenTheTargetFrameRate)
    {
        const RegisteredRates back;
        for (const uint32_t target : { 144U, 30U, 0U, 60U }) {
            SCOPED_TRACE(target);
            const uint32_t expected = target > 0 ? target : 60U;
            Core::GlobalGraphicsConfig graphics;
            graphics.target_frame_rate = target;
            Core::Engine engine;
            engine.Init(stream_for({ "Stereo48k", 48000, 512, 2 }), graphics, {}, {});

            EXPECT_EQ(Vruta::s_registered_frame_rate, expected);
            EXPECT_EQ(Vruta::s_registered_sample_rate, 48000U);
            EXPECT_EQ(Vruta::seconds_to_frames(2.0), 2U * expected);
            EXPECT_EQ(engine.get_scheduler()->get_rate(Vruta::ProcessingToken::FRAME_ACCURATE), expected);
            engine.Start();
            engine.End();
        }
    }

    TEST(EngineFrameRateTest, ANodeMadeInARunningEngineStartsAtItsSampleRate)
    {
        const RegisteredRates back;
        Core::Engine engine;
        engine.Init(stream_for({ "Stereo44k1", 44100, 512, 2 }));
        const auto node = std::make_shared<Nodes::Generator::Sine>(440.0F);
        EXPECT_EQ(node->get_sample_rate(), engine.get_stream_info().sample_rate);
        engine.Start();
        engine.End();
    }

    TEST(EngineLifecycleTest, ShutsDownPortalsBeforeStoppingSubsystems)
    {
        Core::Engine engine;
        engine.Init(stream_for({ "Stereo48k", 48000, 512, 2 }));
        auto audio = engine.get_subsystem_manager()->get_audio_subsystem();
        auto graphics = engine.get_subsystem_manager()->get_graphics_subsystem();
        ShutdownRecord record;
        auto probe = std::make_shared<ShutdownProbe>(record);
        engine.get_subsystem_manager()->add_subsystem(Core::SubsystemType::CUSTOM, probe);
        ASSERT_TRUE(record.initialized);
        engine.Start();
        ASSERT_TRUE(record.started);
        engine.End();
        EXPECT_TRUE(record.stopped);
        EXPECT_TRUE(record.shutdown);
        EXPECT_FALSE(record.forma_available_at_stop);
        EXPECT_FALSE(record.system_available_at_stop);
        EXPECT_FALSE(record.forma_available_at_shutdown);
        EXPECT_FALSE(engine.is_running());
        EXPECT_FALSE(audio->is_running());
        EXPECT_FALSE(graphics->is_running());
        EXPECT_FALSE(audio->is_ready());
        EXPECT_FALSE(graphics->is_ready());
        EXPECT_FALSE(Portal::Forma::is_initialized());
        EXPECT_FALSE(Portal::System::is_initialized());
        EXPECT_EQ(Registry::BackendRegistry::instance()
                      .get_service<Registry::Service::AudioBackendService>(),
            nullptr);
    }

    MAYAFLUX_TEST_WITH(TEST, EngineLifecycleTest, ShutdownRequestIsObservable, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        Core::Engine engine;
        EXPECT_FALSE(engine.is_shutdown_requested());
        engine.request_shutdown();
        EXPECT_TRUE(engine.is_shutdown_requested());
    }

    TEST(EngineLifecycleTest, ExternalManagerReferencesOutliveEngine)
    {
        auto engine = std::make_unique<Core::Engine>();
        engine->Init(stream_for({ "Stereo48k", 48000, 512, 2 }));
        auto scheduler = engine->get_scheduler();
        auto graph = engine->get_node_graph_manager();
        auto buffers = engine->get_buffer_manager();
        engine->Start();
        engine->End();
        engine.reset();
        EXPECT_NE(scheduler, nullptr);
        EXPECT_NE(graph, nullptr);
        EXPECT_NE(buffers, nullptr);
        EXPECT_EQ(scheduler->get_rate(), 48000);
    }

    TEST(EngineLifecycleTest, MoveTransfersConfiguredEngine)
    {
        Core::Engine source;
        const EngineCase mono { "Mono44k", 44100, 256, 1 };
        source.Init(stream_for(mono));
        Core::Engine destination(std::move(source));
        EXPECT_FALSE(source.is_configured());
        EXPECT_TRUE(destination.is_configured());
        ASSERT_NE(destination.get_scheduler(), nullptr);
        EXPECT_EQ(destination.get_scheduler()->get_rate(), resolved_for(mono).sample_rate);
        destination.Start();
        destination.End();
    }

    TEST(EngineLifecycleTest, AMovedEngineStillEndsTheTapestriesOfItsSource)
    {
        Core::Engine source;
        source.Init(stream_for({ "Stereo48k", 48000, 512, 2 }));
        const auto tapestry = source.get_gallery()->create_tapestry();
        const auto fabric = tapestry->create_fabric();
        fabric->wire(std::make_shared<Nexus::Emitter>()).finalise();

        Core::Engine destination(std::move(source));
        EXPECT_EQ(source.get_gallery(), nullptr);
        ASSERT_NE(destination.get_gallery(), nullptr);
        EXPECT_EQ(fabric->all_ids().size(), 1U);

        destination.Start();
        destination.End();

        EXPECT_TRUE(fabric->all_ids().empty());
    }

    TEST(EngineLifecycleTest, EndStopsAHeldTapestryThatIsCommittingEveryFrame)
    {
        Core::Engine engine;
        engine.Start();
        const auto fired = std::make_shared<std::atomic<int>>(0);
        const auto detached = std::make_shared<std::atomic<int>>(0);
        const auto tapestry = engine.get_gallery()->create_tapestry();
        const auto fabric = tapestry->create_fabric();
        fabric->wire(std::make_shared<Nexus::Emitter>([fired](const Nexus::InfluenceContext&) { ++*fired; }))
            .on_detach([detached] { ++*detached; })
            .finalise();
        tapestry->commit_every();

        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (fired->load() == 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(5ms);
        }
        ASSERT_GT(fired->load(), 0);

        engine.End();
        const int at_end = fired->load();
        std::this_thread::sleep_for(50ms);

        EXPECT_EQ(fired->load(), at_end);
        EXPECT_EQ(detached->load(), 1);
        EXPECT_TRUE(fabric->all_ids().empty());
        EXPECT_EQ(tapestry->create_fabric(), nullptr);
    }

    TEST(EngineLifecycleTest, RealAudioOutputContainsNodeSignal)
    {
        Core::Engine engine;
        engine.Init(stream_for({ "Stereo48k", 48000, 512, 2 }));
        auto sine = std::make_shared<Nodes::Generator::Sine>(440.0F, 0.5);
        engine.get_node_graph_manager()->add_to_root(sine, Nodes::ProcessingToken::AUDIO_RATE);
        auto* service = Registry::BackendRegistry::instance()
                            .get_service<Registry::Service::AudioBackendService>();
        ASSERT_NE(service, nullptr);
        auto heard_signal = std::make_shared<std::atomic<bool>>(false);
        const auto observer = service->register_output_observer(
            [heard_signal](const double* samples, uint32_t count) {
                if (std::any_of(samples, samples + count,
                        [](double sample) { return std::abs(sample) > 1e-4; })) {
                    heard_signal->store(true, std::memory_order_release);
                }
            });
        engine.Start();
        const bool observed = eventually([&] { return heard_signal->load(std::memory_order_acquire); });
        service->unregister_output_observer(observer);
        engine.End();
        EXPECT_TRUE(observed);
    }

    TEST(EngineLifecycleTest, RealAudioCallbacksAdvanceScheduledTasks)
    {
        Core::Engine engine;
        engine.Init(stream_for({ "Stereo48k", 48000, 512, 2 }));
        auto executions = std::make_shared<int>(0);
        auto routine = Kriya::metro(0.005, [executions] { ++*executions; });
        engine.get_scheduler()->add_task(routine);
        auto* service = Registry::BackendRegistry::instance()
                            .get_service<Registry::Service::AudioBackendService>();
        ASSERT_NE(service, nullptr);
        auto callbacks = std::make_shared<std::atomic<uint32_t>>(0);
        const auto observer = service->register_output_observer(
            [callbacks](const double*, uint32_t) {
                callbacks->fetch_add(1, std::memory_order_release);
            });
        engine.Start();
        const bool observed = eventually([&] { return callbacks->load(std::memory_order_acquire) >= 8; });
        service->unregister_output_observer(observer);
        engine.End();
        EXPECT_TRUE(observed);
        EXPECT_GT(*executions, 0);
    }

#ifndef MAYAFLUX_PLATFORM_MACOS
    std::future<void> start_await(Core::Engine& engine)
    {
        auto done = std::make_shared<std::promise<void>>();
        auto finished = done->get_future();
        std::thread([&engine, done] {
            engine.await_shutdown();
            done->set_value();
        }).detach();
        return finished;
    }

    void expect_still_parked(std::future<void>& finished)
    {
        std::this_thread::sleep_for(50ms);
        EXPECT_EQ(finished.wait_for(0s), std::future_status::timeout);
    }

    void expect_released(std::future<void>& finished, const char* what)
    {
        if (finished.wait_for(10s) != std::future_status::ready) {
            std::cerr << "engine_test: " << what << " did not return within the deadline, aborting\n"
                      << std::flush;
            std::_Exit(EXIT_FAILURE);
        }
    }

    TEST(EngineLifecycleTest, RequestShutdownReleasesParkedAwait)
    {
        Core::Engine engine;
        auto finished = start_await(engine);
        expect_still_parked(finished);
        engine.request_shutdown();
        expect_released(finished, "await_shutdown");
        EXPECT_TRUE(engine.is_shutdown_requested());
    }

    TEST(EngineLifecycleTest, RequestBeforeAwaitDoesNotEndNextAwait)
    {
        Core::Engine engine;
        engine.request_shutdown();
        EXPECT_TRUE(engine.is_shutdown_requested());
        auto finished = start_await(engine);
        expect_still_parked(finished);
        engine.request_shutdown();
        expect_released(finished, "await_shutdown");
    }

    TEST(EngineLifecycleTest, SecondAwaitParksAgainAfterRelease)
    {
        Core::Engine engine;
        auto first = start_await(engine);
        expect_still_parked(first);
        engine.request_shutdown();
        expect_released(first, "first await_shutdown");
        auto second = start_await(engine);
        expect_still_parked(second);
        engine.request_shutdown();
        expect_released(second, "second await_shutdown");
    }
#endif

#if defined(MAYAFLUX_PLATFORM_LINUX) || defined(MAYAFLUX_PLATFORM_MACOS)
    using SignalAction = struct sigaction;

    void set_handler(int signal_number, void (*handler)(int))
    {
        SignalAction action {};
        sigemptyset(&action.sa_mask);
        action.sa_handler = handler;
        sigaction(signal_number, &action, nullptr);
    }

    class ReportsItsRelease {
    public:
        explicit ReportsItsRelease(const Core::Engine& engine)
            : m_engine(engine)
        {
        }

        ReportsItsRelease(const ReportsItsRelease&) = delete;
        ReportsItsRelease& operator=(const ReportsItsRelease&) = delete;

        ~ReportsItsRelease()
        {
            std::fputs(m_engine.is_running() ? "released under a running engine\n" : "released after the engine stopped\n",
                stderr);
        }

    private:
        const Core::Engine& m_engine;
    };

    void say_so_and_leave(int)
    {
        constexpr char said[] = "the program's own handler\n";
        [[maybe_unused]] const auto written = ::write(STDERR_FILENO, said, sizeof(said) - 1);
        ::_exit(7);
    }

    class EngineQuitDeathTest : public ::testing::TestWithParam<int> { };

    TEST_P(EngineQuitDeathTest, AQuitNobodyAwaitsEndsTheEngineAndThenTheProcess)
    {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(
            {
                set_handler(GetParam(), SIG_DFL);
                Core::Engine engine;
                engine.Start();
                MayaFlux::store(std::make_shared<ReportsItsRelease>(engine));
                kill(getpid(), GetParam());
                std::this_thread::sleep_for(20s);
                std::_Exit(1);
            },
            ::testing::KilledBySignal(GetParam()), "released after the engine stopped");
    }

    INSTANTIATE_TEST_SUITE_P(QuitSignals, EngineQuitDeathTest,
        ::testing::Values(SIGINT, SIGTERM, SIGHUP),
        [](const auto& info) {
            return std::string(info.param == SIGINT ? "Interrupt" : info.param == SIGTERM ? "Terminate" : "Hangup");
        });

    TEST(EngineQuitHandlerDeathTest, TheProgramsOwnHandlerRunsOnceTheEngineHasEnded)
    {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(
            {
                set_handler(SIGTERM, say_so_and_leave);
                Core::Engine engine;
                engine.Start();
                MayaFlux::store(std::make_shared<ReportsItsRelease>(engine));
                kill(getpid(), SIGTERM);
                std::this_thread::sleep_for(20s);
                std::_Exit(1);
            },
            ::testing::ExitedWithCode(7), "released after the engine stopped.*the program's own handler");
    }
#endif

#ifdef MAYAFLUX_PLATFORM_LINUX
    void keep_running(int) { }

    SignalAction action_of(int signal_number)
    {
        SignalAction action {};
        sigaction(signal_number, nullptr, &action);
        return action;
    }

    class EngineQuitSignalTest : public ::testing::TestWithParam<int> {
    protected:
        void SetUp() override
        {
            original = action_of(GetParam());
            original_other = action_of(other());
            set_handler(GetParam(), keep_running);
            set_handler(other(), keep_running);
        }

        void TearDown() override
        {
            sigaction(GetParam(), &original, nullptr);
            sigaction(other(), &original_other, nullptr);
        }

        [[nodiscard]] static int other() { return GetParam() == SIGTERM ? SIGINT : SIGTERM; }

        [[nodiscard]] static bool listening_on(int signal_number)
        {
            return eventually([signal_number] { return action_of(signal_number).sa_handler != keep_running; });
        }

        SignalAction original {};
        SignalAction original_other {};
    };

    MAYAFLUX_TEST_WITH(TEST_P, EngineQuitSignalTest, ReleasesParkedAwaitAndRestoresTheHandler, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        Core::Engine engine;
        auto finished = start_await(engine);
        ASSERT_TRUE(listening_on(GetParam()));
        EXPECT_FALSE(engine.is_shutdown_requested());
        ASSERT_EQ(kill(getpid(), GetParam()), 0);
        expect_released(finished, "await_shutdown after a quit signal");
        EXPECT_TRUE(engine.is_shutdown_requested());
        EXPECT_EQ(action_of(GetParam()).sa_handler, keep_running);
    }

    MAYAFLUX_TEST_WITH(TEST_P, EngineQuitSignalTest, IgnoredSignalStaysIgnoredAndDoesNotReleaseAwait, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        set_handler(GetParam(), SIG_IGN);
        Core::Engine engine;
        auto finished = start_await(engine);
        ASSERT_TRUE(listening_on(other()));
        EXPECT_EQ(action_of(GetParam()).sa_handler, SIG_IGN);
        ASSERT_EQ(kill(getpid(), GetParam()), 0);
        expect_still_parked(finished);
        engine.request_shutdown();
        expect_released(finished, "await_shutdown");
        EXPECT_EQ(action_of(GetParam()).sa_handler, SIG_IGN);
    }

    MAYAFLUX_TEST_WITH(TEST_P, EngineQuitSignalTest, SignalBetweenAwaitsDoesNotEndTheNextOne, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        Core::Engine engine;
        auto first = start_await(engine);
        ASSERT_TRUE(listening_on(GetParam()));
        ASSERT_EQ(kill(getpid(), GetParam()), 0);
        expect_released(first, "first await_shutdown");
        ASSERT_EQ(kill(getpid(), GetParam()), 0);
        auto second = start_await(engine);
        ASSERT_TRUE(listening_on(GetParam()));
        expect_still_parked(second);
        engine.request_shutdown();
        expect_released(second, "second await_shutdown");
    }

    MAYAFLUX_TEST_WITH(TEST_P, EngineQuitSignalTest, OneSignalReleasesEveryThreadAwaitingTheSameEngine, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        Core::Engine engine;
        auto first = start_await(engine);
        ASSERT_TRUE(listening_on(GetParam()));
        auto second = start_await(engine);
        expect_still_parked(second);
        ASSERT_EQ(kill(getpid(), GetParam()), 0);
        expect_released(first, "first awaiting thread");
        expect_released(second, "second awaiting thread");
        EXPECT_EQ(action_of(GetParam()).sa_handler, keep_running);
    }

    MAYAFLUX_TEST_WITH(TEST_P, EngineQuitSignalTest, AnotherEnginesAwaitDoesNotTakeTheSignalFromTheFirst, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        Core::Engine holder;
        Core::Engine late;
        auto first = start_await(holder);
        ASSERT_TRUE(listening_on(GetParam()));
        auto second = start_await(late);
        expect_still_parked(second);
        ASSERT_EQ(kill(getpid(), GetParam()), 0);
        expect_released(first, "await of the listening engine");
        expect_still_parked(second);
        EXPECT_FALSE(late.is_shutdown_requested());
        late.request_shutdown();
        expect_released(second, "await of the other engine");
        EXPECT_EQ(action_of(GetParam()).sa_handler, keep_running);
    }

    MAYAFLUX_TEST_WITH(TEST_P, EngineQuitSignalTest, ThreadsEnteringAndLeavingAwaitTogetherLeaveNothingInstalled, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        Core::Engine engine;
        for (int round = 0; round < 50; ++round) {
            std::array<std::future<void>, 4> waiting {
                start_await(engine), start_await(engine), start_await(engine), start_await(engine)
            };
            for (auto& finished : waiting) {
                ASSERT_TRUE(eventually([&] {
                    engine.request_shutdown();
                    return finished.wait_for(0s) == std::future_status::ready;
                })) << "round "
                    << round;
            }
        }
        EXPECT_EQ(action_of(GetParam()).sa_handler, keep_running);
    }

    INSTANTIATE_TEST_SUITE_P(QuitSignals, EngineQuitSignalTest,
        ::testing::Values(SIGINT, SIGTERM, SIGHUP),
        [](const auto& info) {
            return std::string(info.param == SIGINT ? "Interrupt" : info.param == SIGTERM ? "Terminate" : "Hangup");
        });

    TEST(EngineSystemMessageTest, ProgramListenersLastFromStartToEnd)
    {
        const auto original = action_of(SIGUSR1);
        set_handler(SIGUSR1, keep_running);
        const auto heard = std::make_shared<std::atomic<int>>(0);
        Core::Engine engine;

        for (int round = 1; round <= 2; ++round) {
            engine.Start();
            ASSERT_TRUE(Portal::System::is_initialized());
            ASSERT_TRUE(Portal::System::watch(Core::SystemMessage::USER1, [heard] { heard->fetch_add(1); }));
            ASSERT_EQ(kill(getpid(), SIGUSR1), 0);
            ASSERT_TRUE(eventually([&] { return heard->load() == round; })) << "round " << round;

            engine.End();
            EXPECT_EQ(action_of(SIGUSR1).sa_handler, keep_running);
            ASSERT_EQ(kill(getpid(), SIGUSR1), 0);
            std::this_thread::sleep_for(50ms);
            EXPECT_EQ(heard->load(), round);
        }
        sigaction(SIGUSR1, &original, nullptr);
    }

    TEST(EngineSystemMessageTest, ReplacingAndRemovingOnePortalListenerLeavesTheOthers)
    {
        const auto original_first = action_of(SIGUSR1);
        const auto original_second = action_of(SIGUSR2);
        set_handler(SIGUSR1, keep_running);
        set_handler(SIGUSR2, keep_running);
        const auto replaced = std::make_shared<std::atomic<int>>(0);
        const auto first = std::make_shared<std::atomic<int>>(0);
        const auto second = std::make_shared<std::atomic<int>>(0);

        Core::Engine engine;
        engine.Start();
        ASSERT_TRUE(Portal::System::is_initialized());
        ASSERT_TRUE(Portal::System::watch(Core::SystemMessage::USER1, [replaced] { replaced->fetch_add(1); }));
        ASSERT_TRUE(Portal::System::watch(Core::SystemMessage::USER1, [first] { first->fetch_add(1); }));
        ASSERT_TRUE(Portal::System::watch(Core::SystemMessage::USER2, [second] { second->fetch_add(1); }));

        ASSERT_EQ(kill(getpid(), SIGUSR1), 0);
        ASSERT_TRUE(eventually([&] { return first->load() == 1; }));
        EXPECT_EQ(replaced->load(), 0);
        EXPECT_EQ(second->load(), 0);

        Portal::System::unwatch(Core::SystemMessage::USER1);
        EXPECT_EQ(action_of(SIGUSR1).sa_handler, keep_running);
        ASSERT_EQ(kill(getpid(), SIGUSR2), 0);
        EXPECT_TRUE(eventually([&] { return second->load() == 1; }));
        EXPECT_EQ(first->load(), 1);

        engine.End();
        EXPECT_EQ(action_of(SIGUSR2).sa_handler, keep_running);
        sigaction(SIGUSR1, &original_first, nullptr);
        sigaction(SIGUSR2, &original_second, nullptr);
    }

    TEST(EngineSystemMessageTest, UnwatchingQuitThroughPortalDoesNotDeafenAwait)
    {
        const auto original = action_of(SIGTERM);
        set_handler(SIGTERM, keep_running);
        Core::Engine engine;
        engine.Start();
        ASSERT_TRUE(Portal::System::is_initialized());
        auto finished = start_await(engine);
        expect_still_parked(finished);

        Portal::System::unwatch(Core::SystemMessage::QUIT);
        ASSERT_EQ(kill(getpid(), SIGTERM), 0);
        expect_released(finished, "await_shutdown after an unrelated unwatch");

        engine.End();
        sigaction(SIGTERM, &original, nullptr);
    }

    TEST(EngineQuitHandlerDeathTest, AQuitAfterTheProgramEndedTheWaitStillEndsTheEngine)
    {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(
            {
                set_handler(SIGTERM, SIG_DFL);
                Core::Engine engine;
                engine.Start();
                MayaFlux::store(std::make_shared<ReportsItsRelease>(engine));
                auto waiting = start_await(engine);
                while (waiting.wait_for(10ms) != std::future_status::ready) {
                    engine.request_shutdown();
                }
                kill(getpid(), SIGTERM);
                std::this_thread::sleep_for(20s);
                std::_Exit(1);
            },
            ::testing::KilledBySignal(SIGTERM), "released after the engine stopped");
    }

    class EngineStartedQuitTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            original = action_of(SIGTERM);
            set_handler(SIGTERM, keep_running);
        }

        void TearDown() override { sigaction(SIGTERM, &original, nullptr); }

        SignalAction original {};
    };

    TEST_F(EngineStartedQuitTest, AnAwaitedQuitOnlyReleasesTheWaiter)
    {
        Core::Engine engine;
        engine.Start();
        auto finished = start_await(engine);
        expect_still_parked(finished);
        ASSERT_EQ(kill(getpid(), SIGTERM), 0);
        expect_released(finished, "await_shutdown of a started engine");
        EXPECT_EQ(action_of(SIGTERM).sa_handler, keep_running);
        ASSERT_EQ(kill(getpid(), SIGTERM), 0);
        std::this_thread::sleep_for(100ms);
        EXPECT_TRUE(engine.is_running());
        engine.End();
    }

    TEST_F(EngineStartedQuitTest, AWaitTheProgramEndedLeavesTheEngineListening)
    {
        Core::Engine engine;
        engine.Start();
        auto finished = start_await(engine);
        expect_still_parked(finished);
        engine.request_shutdown();
        expect_released(finished, "await_shutdown ended by the program");
        EXPECT_NE(action_of(SIGTERM).sa_handler, keep_running);
        engine.End();
        EXPECT_EQ(action_of(SIGTERM).sa_handler, keep_running);
    }

    TEST_F(EngineStartedQuitTest, EndStopsListening)
    {
        Core::Engine engine;
        engine.Start();
        EXPECT_NE(action_of(SIGTERM).sa_handler, keep_running);
        engine.End();
        EXPECT_EQ(action_of(SIGTERM).sa_handler, keep_running);
    }

    TEST_F(EngineStartedQuitTest, AnIgnoredQuitLeavesTheEngineRunning)
    {
        set_handler(SIGTERM, SIG_IGN);
        Core::Engine engine;
        engine.Start();
        ASSERT_EQ(kill(getpid(), SIGTERM), 0);
        std::this_thread::sleep_for(100ms);
        EXPECT_TRUE(engine.is_running());
        engine.End();
        EXPECT_EQ(action_of(SIGTERM).sa_handler, SIG_IGN);
    }

    TEST(EngineSessionTest, SessionsComeAndGoWhileTheEngineRuns)
    {
        Core::Engine engine;
        engine.Init(stream_for({ "Stereo48k", 48000, 512, 2 }));
        engine.Start();
        const auto graph = engine.get_node_graph_manager();
        const auto buffers = engine.get_buffer_manager();
        const auto audio = Buffers::ProcessingToken::AUDIO_BACKEND;
        const auto registered = [&] {
            return std::array { graph->get_registered_nodes().size(), buffers->get_buffers(audio, 0).size(),
                engine.get_scheduler()->get_added_tasks().size(), engine.get_window_manager()->window_count() };
        };
        const auto before = registered();

        Core::SessionManager sessions { engine.get_scheduler(), engine.get_event_manager(), graph, buffers, engine.get_gallery(),
            engine.get_window_manager(), engine.get_input_manager(), engine.get_io_manager() };
        const auto session = sessions.create_session();
        for (int round = 0; round < 40; ++round) {
            sessions.open(session);
            for (int i = 0; i < 5; ++i) {
                graph->add_to_root(std::make_shared<Nodes::Generator::Sine>(220.0F, 0.0F), Nodes::ProcessingToken::AUDIO_RATE, 0);
                buffers->add_buffer(std::make_shared<Buffers::AudioBuffer>(0, 512), audio, 0);
                engine.get_scheduler()->add_task(Kriya::metro(0.005, [] { }, Vruta::ProcessingToken::SAMPLE_ACCURATE));
            }
            engine.get_scheduler()->add_task(Kriya::metro(0.005, [] { }, Vruta::ProcessingToken::CONDITIONAL));
            sessions.close(session);
            ASSERT_EQ(session->size(), 16U) << round;
            std::this_thread::sleep_for(5ms);
            sessions.release(session);
        }

        std::this_thread::sleep_for(100ms);
        EXPECT_EQ(registered(), before);
        engine.End();
    }

    TEST_F(EngineStartedQuitTest, EndCalledByManyThreadsAtOnceTearsDownAndCanStartAgain)
    {
        Core::Engine engine;
        for (int round = 0; round < 3; ++round) {
            engine.Start();
            ASSERT_TRUE(engine.is_running());

            std::array<std::future<void>, 6> ending;
            for (auto& one : ending) {
                one = std::async(std::launch::async, [&engine] { engine.End(); });
            }
            for (auto& one : ending) {
                expect_released(one, "a concurrent End");
            }
            EXPECT_FALSE(engine.is_running());
            EXPECT_FALSE(engine.is_configured());
        }
    }
#endif

}
}
