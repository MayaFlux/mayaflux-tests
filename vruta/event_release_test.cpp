#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kriya/Awaiters/BroadcastAwaiter.hpp"
#include "MayaFlux/Kriya/Awaiters/EventAwaiter.hpp"
#include "MayaFlux/Kriya/Awaiters/GetPromise.hpp"
#include "MayaFlux/Kriya/Awaiters/NetworkAwaiter.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    using Token = std::shared_ptr<std::atomic<int>>;
    using Step = std::function<void()>;

    Token make_token() { return std::make_shared<std::atomic<int>>(0); }

    struct WindowRig {
        std::shared_ptr<Vruta::WindowEventSource> source = std::make_shared<Vruta::WindowEventSource>();

        auto next() const { return Kriya::WindowEventAwaiter(*source, Vruta::WindowEventFilter { Core::WindowEventType::KEY_PRESSED }); }
        void fire() const
        {
            Core::WindowEvent event;
            event.type = Core::WindowEventType::KEY_PRESSED;
            event.data = Core::WindowEvent::KeyData { static_cast<int16_t>(IO::Keys::A), 0, 0 };
            source->signal(event);
        }
    };

    struct BroadcastRig {
        std::shared_ptr<Vruta::BroadcastSource<std::string>> source = std::make_shared<Vruta::BroadcastSource<std::string>>();

        auto next() const { return source->next(); }
        void fire() const { source->signal("a value long enough to be allocated on the heap"); }
    };

    struct NetworkRig {
        std::shared_ptr<Vruta::NetworkSource> source = std::make_shared<Vruta::NetworkSource>();

        auto next() const { return source->next_message(); }
        void fire() const { source->signal({ .endpoint_id = 1, .data = std::vector<uint8_t>(32, 7), .sender_address = "somewhere" }); }
    };

    /** @brief Runs @p step on each signal, then reads its own frame, which has to be there still. */
    template <typename Rig>
    Vruta::Event acting_listener(Rig rig, Token token, Step step)
    {
        const std::vector<int> own(64, 1);
        auto& promise = co_await Kriya::GetEventPromise {};
        while (!promise.should_terminate) {
            co_await rig.next();
            if (promise.should_terminate)
                break;
            step();
            token->fetch_add(std::accumulate(own.begin(), own.end(), 0) / 64);
        }
    }

    /** @brief Never looks at whether it should end. */
    template <typename Rig>
    Vruta::Event endless_listener(Rig rig, Token token, Step step)
    {
        (void)co_await Kriya::GetEventPromise {};
        for (;;) {
            co_await rig.next();
            step();
            token->fetch_add(1);
        }
    }

    /** @brief Acts as soon as it is started, before it waits on anything. */
    template <typename Rig>
    Vruta::Event eager_listener(Rig rig, Token token, Step step)
    {
        (void)co_await Kriya::GetEventPromise {};
        step();
        token->fetch_add(1);
        co_await rig.next();
        token->fetch_add(100);
    }

    template <typename Rig>
    std::shared_ptr<Vruta::Event> make_listener(const Rig& rig, const Token& token, Step step = [] { })
    {
        return std::make_shared<Vruta::Event>(acting_listener(rig, token, std::move(step)));
    }

} // namespace

template <typename Rig>
class EventReleaseTest : public ::testing::Test {
protected:
    Vruta::EventManager manager;
    Rig rig;
    Token token = make_token();

    void expect_one_step_then_gone(Step step)
    {
        manager.add_event(make_listener(rig, token, std::move(step)), "self");
        rig.fire();
        EXPECT_EQ(token->load(), 1) << "the step that removed the handler runs to its end";
        EXPECT_EQ(token.use_count(), 1) << "the handler is destroyed once that step is over";
        rig.fire();
        EXPECT_EQ(token->load(), 1);
    }
};

using Rigs = ::testing::Types<WindowRig, BroadcastRig, NetworkRig>;
TYPED_TEST_SUITE(EventReleaseTest, Rigs);

TYPED_TEST(EventReleaseTest, AHandlerCancelsItselfByName)
{
    this->expect_one_step_then_gone([this] { EXPECT_TRUE(this->manager.cancel_event("self")); });
}

TYPED_TEST(EventReleaseTest, AHandlerRemovesItself)
{
    this->expect_one_step_then_gone([this] { EXPECT_TRUE(this->manager.remove_event("self")); });
}

TYPED_TEST(EventReleaseTest, AHandlerCancelsItselfByPointer)
{
    this->expect_one_step_then_gone([this] { EXPECT_TRUE(this->manager.cancel_event(this->manager.get_event("self"))); });
}

TYPED_TEST(EventReleaseTest, AHandlerEndsEverythingItselfIncluded)
{
    this->expect_one_step_then_gone([this] { this->manager.terminate_all_events(); });
    EXPECT_TRUE(this->manager.get_all_events().empty());
}

TYPED_TEST(EventReleaseTest, AHandlerReplacesItselfAndTheNewOneTakesOver)
{
    const auto next = make_token();
    this->manager.add_event(make_listener(this->rig, this->token, [this, next] {
        this->manager.add_event(make_listener(this->rig, next), "self");
    }),
        "self");

    this->rig.fire();
    EXPECT_EQ(this->token->load(), 1);
    EXPECT_EQ(this->token.use_count(), 1);
    EXPECT_EQ(next->load(), 0);

    this->rig.fire();
    this->rig.fire();
    EXPECT_EQ(this->token->load(), 1);
    EXPECT_EQ(next->load(), 2);
}

TYPED_TEST(EventReleaseTest, ACompletionCallbackLetsGoOfTheLastReference)
{
    auto event = make_listener(this->rig, this->token, [this] { this->manager.cancel_event("self"); });
    event->on_complete([&event] { event.reset(); });
    this->manager.add_event(event, "self");

    this->rig.fire();
    EXPECT_EQ(event, nullptr);
    EXPECT_EQ(this->token->load(), 1);
    EXPECT_EQ(this->token.use_count(), 1);
}

TYPED_TEST(EventReleaseTest, AnEventOutsideAManagerIsReleasedByItsOwnHandler)
{
    std::shared_ptr<Vruta::Event> event;
    event = make_listener(this->rig, this->token, [&event] { event.reset(); });
    event->resume();
    this->rig.fire();
    EXPECT_EQ(this->token->load(), 1);
    EXPECT_EQ(this->token.use_count(), 1);
}

TYPED_TEST(EventReleaseTest, AHandlerThatLoopsForeverStillGoesWhenItCancelsItself)
{
    this->manager.add_event(std::make_shared<Vruta::Event>(endless_listener(
                                this->rig, this->token, [this] { this->manager.cancel_event("self"); })),
        "self");
    this->rig.fire();
    EXPECT_EQ(this->token->load(), 1);
    EXPECT_EQ(this->token.use_count(), 1);
    this->rig.fire();
    EXPECT_EQ(this->token->load(), 1);
}

TYPED_TEST(EventReleaseTest, AHandlerCancelsItselfInTheStepThatStartsIt)
{
    this->manager.add_event(std::make_shared<Vruta::Event>(eager_listener(
                                this->rig, this->token, [this] { EXPECT_TRUE(this->manager.cancel_event("self")); })),
        "self");
    EXPECT_EQ(this->token->load(), 1);
    EXPECT_EQ(this->token.use_count(), 1);
    this->rig.fire();
    EXPECT_EQ(this->token->load(), 1);
}

TEST(EventReleaseSourceTest, AHandlerThatOwnsItsSourceEndsBothFromInsideTheSignal)
{
    Vruta::EventManager manager;
    const auto token = make_token();
    NetworkRig rig;
    const std::weak_ptr<Vruta::NetworkSource> watch = rig.source;
    auto* const source = rig.source.get();
    manager.add_event(make_listener(rig, token, [&manager] { manager.cancel_event("owner"); }), "owner");
    rig.source.reset();

    source->signal({ .endpoint_id = 1, .data = { 1 }, .sender_address = {} });
    EXPECT_EQ(token->load(), 1);
    EXPECT_TRUE(watch.expired());
}

} // namespace MayaFlux::Test
