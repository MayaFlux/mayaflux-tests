#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kriya/BroadcastEvents.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/AudioBackendService.hpp"
#include "MayaFlux/Registry/Service/DisplayService.hpp"
#include "MayaFlux/Vruta/BroadcastSource.hpp"
#include "MayaFlux/Vruta/Event.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    Vruta::Event one_value(Vruta::BroadcastSource<int>& source, std::vector<int>* seen)
    {
        auto value = co_await source.next();
        seen->push_back(value);
    }

    Vruta::Event each_value(Vruta::BroadcastSource<int>& source, std::vector<int>* seen)
    {
        for (;;) {
            auto value = co_await source.next();
            seen->push_back(value);
        }
    }

    using Registry::Service::AudioBackendService;

    /**
     * @brief Stands in for the audio subsystem's service, holding the observers so a test can run them.
     */
    class ScriptedAudioService {
    public:
        using Observer = std::function<void(const double*, uint32_t)>;

        ScriptedAudioService()
        {
            m_service->register_output_observer = [this](Observer observer) {
                observers.emplace(++m_last, std::move(observer));
                return m_last;
            };
            m_service->unregister_output_observer = [this](uint32_t id) { observers.erase(id); };
            Registry::BackendRegistry::instance().register_service<AudioBackendService>(
                [service = m_service]() -> void* { return service.get(); });
        }

        ~ScriptedAudioService()
        {
            Registry::BackendRegistry::instance().unregister_service<AudioBackendService>();
        }

        ScriptedAudioService(const ScriptedAudioService&) = delete;
        ScriptedAudioService& operator=(const ScriptedAudioService&) = delete;
        ScriptedAudioService(ScriptedAudioService&&) = delete;
        ScriptedAudioService& operator=(ScriptedAudioService&&) = delete;

        /** @brief Takes the service out of the registry while it stays alive to be inspected. */
        void withdraw()
        {
            Registry::BackendRegistry::instance().unregister_service<AudioBackendService>();
        }

        /** @brief Runs one observer from a copy, as a notification holding its own snapshot does. */
        [[nodiscard]] Observer observer() const
        {
            return observers.empty() ? Observer {} : observers.begin()->second;
        }

        std::map<uint32_t, Observer> observers;

    private:
        std::shared_ptr<AudioBackendService> m_service = std::make_shared<AudioBackendService>();
        uint32_t m_last { 0 };
    };

    Vruta::Event drop_the_source_when_signalled(
        std::shared_ptr<Vruta::BroadcastSource<bool>>* holder, bool* alive_while_signalled)
    {
        co_await (*holder)->next();
        const std::weak_ptr<Vruta::BroadcastSource<bool>> watch = *holder;
        holder->reset();
        *alive_while_signalled = !watch.expired();
    }

    using Registry::Service::DisplayService;

    /** @brief Stands in for the window backend's service, counting what is registered with it. */
    class ScriptedDisplayService {
    public:
        ScriptedDisplayService()
        {
            m_service->register_frame_observer = [this](const std::shared_ptr<void>&, const auto&) -> uint32_t {
                ids.insert(++m_last);
                return m_last;
            };
            m_service->unregister_frame_observer = [this](const std::shared_ptr<void>&, uint32_t id) {
                ids.erase(id);
            };
            Registry::BackendRegistry::instance().register_service<DisplayService>(
                [service = m_service]() -> void* { return service.get(); });
        }

        ~ScriptedDisplayService() { withdraw(); }

        ScriptedDisplayService(const ScriptedDisplayService&) = delete;
        ScriptedDisplayService& operator=(const ScriptedDisplayService&) = delete;
        ScriptedDisplayService(ScriptedDisplayService&&) = delete;
        ScriptedDisplayService& operator=(ScriptedDisplayService&&) = delete;

        /** @brief Takes the service out of the registry while it stays alive to be inspected. */
        void withdraw()
        {
            Registry::BackendRegistry::instance().unregister_service<DisplayService>();
        }

        std::set<uint32_t> ids;

    private:
        std::shared_ptr<DisplayService> m_service = std::make_shared<DisplayService>();
        uint32_t m_last { 0 };
    };

    /** @brief A window handle that is only ever passed along, never looked into. */
    std::shared_ptr<Core::Window> opaque_window()
    {
        const auto storage = std::make_shared<std::max_align_t>();
        return { storage, reinterpret_cast<Core::Window*>(storage.get()) };
    }

} // namespace

TEST(AudioOutputTickTest, EachNotificationSignalsTheSource)
{
    ScriptedAudioService service;
    auto tick = Kriya::audio_output_tick();
    ASSERT_NE(tick, nullptr);
    ASSERT_EQ(service.observers.size(), 1U);
    EXPECT_FALSE(tick->has_pending());

    const auto notify = service.observer();
    for (int cycle = 0; cycle < 3; ++cycle) {
        notify(nullptr, 0);
        EXPECT_TRUE(tick->has_pending()) << "cycle " << cycle;
        tick->clear();
    }
}

TEST(AudioOutputTickTest, ReleasingTheSourceUnregistersItsObserverAndNoOther)
{
    ScriptedAudioService service;
    auto first = Kriya::audio_output_tick();
    auto second = Kriya::audio_output_tick();
    ASSERT_EQ(service.observers.size(), 2U);

    first.reset();
    ASSERT_EQ(service.observers.size(), 1U);
    service.observer()(nullptr, 0);
    EXPECT_TRUE(second->has_pending());

    second.reset();
    EXPECT_TRUE(service.observers.empty());
}

TEST(AudioOutputTickTest, ANotificationAlreadyUnderwayDoesNotTouchAReleasedSource)
{
    ScriptedAudioService service;
    auto tick = Kriya::audio_output_tick();
    ASSERT_NE(tick, nullptr);
    const std::weak_ptr<Vruta::BroadcastSource<bool>> watch = tick;
    const auto underway = service.observer();

    tick.reset();
    ASSERT_TRUE(watch.expired());

    underway(nullptr, 0);
    EXPECT_TRUE(watch.expired());
    EXPECT_TRUE(service.observers.empty());
}

TEST(AudioOutputTickTest, TheSourceLivesUntilTheSignalThatReleasedItHasReturned)
{
    ScriptedAudioService service;
    auto tick = Kriya::audio_output_tick();
    ASSERT_NE(tick, nullptr);
    const std::weak_ptr<Vruta::BroadcastSource<bool>> watch = tick;

    bool alive_while_signalled = false;
    auto handler = drop_the_source_when_signalled(&tick, &alive_while_signalled);
    const auto notify = service.observer();
    notify(nullptr, 0);

    EXPECT_TRUE(alive_while_signalled);
    EXPECT_TRUE(watch.expired());
    EXPECT_TRUE(service.observers.empty());
}

TEST(BroadcastAwaiterTest, SuspendedHandlerReceivesTheNextSignalledValue)
{
    Vruta::BroadcastSource<int> source;
    std::vector<int> seen;
    auto handler = one_value(source, &seen);

    EXPECT_TRUE(handler.is_active());
    EXPECT_TRUE(seen.empty());

    source.signal(7);

    EXPECT_EQ(seen, std::vector<int> { 7 });
    EXPECT_FALSE(handler.is_active());
    EXPECT_FALSE(source.has_pending());
}

TEST(BroadcastAwaiterTest, DestroyedSuspendedAwaiterLeavesTheValuePending)
{
    Vruta::BroadcastSource<int> source;
    std::vector<int> first;
    std::vector<int> second;
    {
        auto handler = one_value(source, &first);
        EXPECT_TRUE(handler.is_active());
    }

    source.signal(3);

    EXPECT_TRUE(first.empty());
    EXPECT_TRUE(source.has_pending());

    auto next = one_value(source, &second);

    EXPECT_EQ(second, std::vector<int> { 3 });
    EXPECT_FALSE(next.is_active());
    EXPECT_FALSE(source.has_pending());
}

TEST(BroadcastAwaiterTest, ReawaitingHandlerReceivesEachValueOnce)
{
    Vruta::BroadcastSource<int> source;
    std::vector<int> seen;
    auto handler = each_value(source, &seen);

    source.signal(1);
    source.signal(2);
    source.signal(3);

    EXPECT_EQ(seen, (std::vector<int> { 1, 2, 3 }));
    EXPECT_TRUE(handler.is_active());
    EXPECT_FALSE(source.has_pending());
}

TEST(BroadcastAwaiterTest, ValueDeliveredToAWaiterIsNotRedeliveredToALaterOne)
{
    Vruta::BroadcastSource<int> source;
    std::vector<int> first;
    std::vector<int> second;
    auto a = one_value(source, &first);
    source.signal(5);

    auto b = one_value(source, &second);

    EXPECT_EQ(first, std::vector<int> { 5 });
    EXPECT_TRUE(second.empty());
    EXPECT_TRUE(b.is_active());
}

TEST(BroadcastOnSignalTest, CallbackRunsForEachSignalledValue)
{
    Vruta::EventManager manager;
    auto source = std::make_shared<Vruta::BroadcastSource<int>>();
    std::vector<int> seen;
    auto handler = std::make_shared<Vruta::Event>(
        Kriya::on_signal(source, [&seen](int value) { seen.push_back(value); }));
    manager.add_event(handler, "each");

    source->signal(4);
    source->signal(5);

    EXPECT_EQ(seen, (std::vector<int> { 4, 5 }));
    EXPECT_TRUE(handler->is_active());
}

TEST(BroadcastOnSignalTest, OnSignalMatchingFiresOnlyForAcceptedValues)
{
    Vruta::EventManager manager;
    auto source = std::make_shared<Vruta::BroadcastSource<int>>();
    std::vector<int> seen;
    auto handler = std::make_shared<Vruta::Event>(Kriya::on_signal_matching(
        source,
        [](int value) { return value % 2 == 0; },
        [&seen](int value) { seen.push_back(value); }));
    manager.add_event(handler, "matching");

    source->signal(1);
    source->signal(2);
    source->signal(3);
    source->signal(4);

    EXPECT_EQ(seen, (std::vector<int> { 2, 4 }));
    EXPECT_TRUE(handler->is_active());
}

TEST(BroadcastOnSignalTest, StopRequestSuppressesTheCallbackForTheWakingValue)
{
    Vruta::EventManager manager;
    auto source = std::make_shared<Vruta::BroadcastSource<int>>();
    std::vector<int> seen;
    auto handler = std::make_shared<Vruta::Event>(
        Kriya::on_signal(source, [&seen](int value) { seen.push_back(value); }));
    manager.add_event(handler, "stopping");

    handler->set_should_terminate(true);
    source->signal(8);

    EXPECT_TRUE(seen.empty());
    EXPECT_FALSE(handler->is_active());
}

TEST(BroadcastOnSignalTest, StopRequestSuppressesTheCallbackOnMatchingSignals)
{
    Vruta::EventManager manager;
    auto source = std::make_shared<Vruta::BroadcastSource<int>>();
    std::vector<int> seen;
    auto handler = std::make_shared<Vruta::Event>(Kriya::on_signal_matching(
        source,
        [](int value) { return value % 2 == 0; },
        [&seen](int value) { seen.push_back(value); }));
    manager.add_event(handler, "stopping_matching");

    handler->set_should_terminate(true);
    source->signal(4);

    EXPECT_TRUE(seen.empty());
    EXPECT_FALSE(handler->is_active());
}

TEST(BroadcastSubscribeTest, CancelledHeldHandlerDoesNotRunItsCallbackOnTheNextValue)
{
    Vruta::EventManager manager;
    auto source = std::make_shared<Vruta::BroadcastSource<int>>();
    std::vector<int> seen;
    auto held = Kriya::subscribe(manager, source, [&seen](int value) { seen.push_back(value); }, "held");

    source->signal(1);
    EXPECT_EQ(seen, std::vector<int> { 1 });

    EXPECT_TRUE(manager.cancel_event(std::string("held")));
    source->signal(2);

    EXPECT_EQ(seen, std::vector<int> { 1 });
    EXPECT_FALSE(held->is_active());
    EXPECT_FALSE(source->has_pending());
}

TEST(BroadcastSubscribeTest, SubscribeRegistersTheHandlerAndDeliversSignals)
{
    Vruta::EventManager manager;
    auto source = std::make_shared<Vruta::BroadcastSource<int>>();
    std::vector<int> seen;

    auto handler = Kriya::subscribe(manager, source, [&seen](int value) { seen.push_back(value); }, "listener");

    EXPECT_NE(manager.get_event("listener"), nullptr);
    source->signal(6);

    EXPECT_EQ(seen, std::vector<int> { 6 });
    EXPECT_TRUE(handler->is_active());
}

TEST(BroadcastSubscribeTest, ValueSignalledBeforeSubscribeIsDeliveredToTheNewListener)
{
    Vruta::EventManager manager;
    auto source = std::make_shared<Vruta::BroadcastSource<int>>();
    std::vector<int> seen;
    source->signal(9);

    auto handler = Kriya::subscribe(manager, source, [&seen](int value) { seen.push_back(value); }, "early");

    EXPECT_EQ(seen, std::vector<int> { 9 });
    EXPECT_FALSE(source->has_pending());
}

TEST(AudioOutputTickTest, ASourceReleasedAfterItsServiceWasWithdrawnTouchesNothingOfIt)
{
    ScriptedAudioService service;
    auto tick = Kriya::audio_output_tick();
    ASSERT_NE(tick, nullptr);

    service.withdraw();
    tick.reset();

    EXPECT_EQ(service.observers.size(), 1U);
}

TEST(WindowFrameTickTest, ReleasingTheSourceUnregistersItsObserver)
{
    ScriptedDisplayService service;
    auto tick = Kriya::window_frame_tick(opaque_window());
    ASSERT_NE(tick, nullptr);
    ASSERT_EQ(service.ids.size(), 1U);

    tick.reset();

    EXPECT_TRUE(service.ids.empty());
}

TEST(WindowFrameTickTest, ASourceReleasedAfterItsServiceWasWithdrawnTouchesNothingOfIt)
{
    ScriptedDisplayService service;
    auto tick = Kriya::window_frame_tick(opaque_window());
    ASSERT_NE(tick, nullptr);

    service.withdraw();
    tick.reset();

    EXPECT_EQ(service.ids.size(), 1U);
}

} // namespace MayaFlux::Test
