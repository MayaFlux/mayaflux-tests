#include "../../support/scripted_window.hpp"
#include "../../support/test_metadata.hpp"
#include "../../transitive/facet_fixtures.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Kriya/Awaiters/GetPromise.hpp"
#include "MayaFlux/Kriya/BroadcastEvents.hpp"
#include "MayaFlux/Kriya/InputEvents.hpp"
#include "MayaFlux/Kriya/NetworkEvents.hpp"
#include "MayaFlux/Portal/Forma/Inspect/EventInspect.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"
#include "MayaFlux/Vruta/NetworkSource.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

namespace {

    using Rows = std::vector<std::pair<std::string, std::string>>;

    Rows rows_of(const AccessorTree& tree)
    {
        Rows out;
        for (const auto& value : tree.values)
            out.emplace_back(value.name, value.text());
        return out;
    }

    Vruta::Event inspected_listener(std::shared_ptr<Vruta::BroadcastSource<int>> source, bool keeps)
    {
        auto& promise = co_await Kriya::GetEventPromise {};
        if (keeps)
            promise.set_state(FacetFromSettings {});
        while (!promise.should_terminate)
            co_await source->next();
    }

    class EventTreeTest : public ::testing::Test {
    protected:
        std::shared_ptr<Vruta::Event> add(Vruta::Event event)
        {
            auto held = std::make_shared<Vruta::Event>(std::move(event));
            events->add_event(held);
            return held;
        }

        void TearDown() override { events->terminate_all_events(); }

        std::shared_ptr<ScriptedWindow> window = std::make_shared<ScriptedWindow>(640, 480);
        std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
    };

}

TEST_F(EventTreeTest, AWindowHasTheKeysButtonsAndEventsBoundOnIt)
{
    add(Kriya::key_pressed(window, IO::Keys::Space, [] { }));
    add(Kriya::key_pressed(window, IO::Keys::S | IO::Modifiers::Ctrl, [] { }));
    add(Kriya::key_pressed(window, IO::Keys::N1 | IO::Modifiers::None, [] { }));
    add(Kriya::key_held(window, IO::Keys::W, [] { }));
    add(Kriya::mouse_pressed(window, IO::MouseButtons::Left, [](double, double) { }));
    add(Kriya::mouse_scrolled(window, [](double, double) { }));
    add(Kriya::key_pressed(window, IO::Keys::Up, [] { }));
    add(Kriya::mouse_dragged(window, IO::MouseButtons::Right, [](double, double) { }, {}, {}));

    const auto tree = Forma::events_tree(events);
    EXPECT_EQ(rows_of(tree), (Rows { { "events", "8" } }));
    ASSERT_EQ(tree.trees.size(), 1U);
    EXPECT_EQ(rows_of(tree.trees.front()),
        (Rows { { "KEY_PRESSED", "Space" }, { "KEY_PRESSED", "Ctrl S" }, { "KEY_PRESSED", "N1 alone" }, { "every event", "W" },
            { "MOUSE_BUTTON_PRESSED", "Left" }, { "MOUSE_SCROLLED", "" }, { "KEY_PRESSED", "Up" }, { "drag", "Right" } }));
}

TEST_F(EventTreeTest, EachWindowIsItsOwnAlsoWhenTheirTitlesAreTheSame)
{
    const auto other = std::make_shared<ScriptedWindow>(640, 480);
    add(Kriya::key_pressed(window, IO::Keys::A, [] { }));
    add(Kriya::key_pressed(other, IO::Keys::B, [] { }));
    add(Kriya::key_pressed(window, IO::Keys::C, [] { }));

    const auto tree = Forma::events_tree(events);
    ASSERT_EQ(tree.trees.size(), 2U);
    EXPECT_NE(tree.trees[0].name, tree.trees[1].name);
    EXPECT_EQ(rows_of(tree.trees[0]), (Rows { { "KEY_PRESSED", "A" }, { "KEY_PRESSED", "C" } }));
    EXPECT_EQ(rows_of(tree.trees[1]), (Rows { { "KEY_PRESSED", "B" } }));
}

TEST_F(EventTreeTest, ASourceHasWhatItSendsAndWhoListens)
{
    const auto numbers = std::make_shared<Vruta::BroadcastSource<int>>();
    const auto settings = std::make_shared<Vruta::BroadcastSource<FacetFromSettings>>();
    const auto network = std::make_shared<Vruta::NetworkSource>();
    add(Kriya::on_signal(numbers, [](int) { }));
    add(Kriya::on_signal_matching(settings, [](const auto&) { return true; }, [](const auto&) { }));
    add(Kriya::message_received(network, [](const Core::NetworkMessage&) { }));
    add(Kriya::message_received(network, std::string("10.0.0.1"), [](const Core::NetworkMessage&) { }));

    const auto tree = Forma::events_tree(events);
    ASSERT_EQ(tree.trees.size(), 3U);
    EXPECT_EQ(tree.trees[0].name, "source of int");
    EXPECT_EQ(rows_of(tree.trees[0]), (Rows { { "listener", "all of it" } }));
    EXPECT_EQ(tree.trees[1].name, "source of FacetFromSettings");
    EXPECT_EQ(rows_of(tree.trees[1]), (Rows { { "listener", "what it chooses" } }));
    EXPECT_EQ(tree.trees[2].name, "source of NetworkMessage");
    EXPECT_EQ(rows_of(tree.trees[2]), (Rows { { "listener", "all of it" }, { "listener", "what it chooses" } }));
}

TEST_F(EventTreeTest, OneOfAnotherKindHasWhatItKeepsOrIsCounted)
{
    const auto one = std::make_shared<Vruta::BroadcastSource<int>>();
    const auto two = std::make_shared<Vruta::BroadcastSource<int>>();
    const auto keeping = add(inspected_listener(one, true));
    const auto silent = add(inspected_listener(two, false));

    const auto tree = Forma::events_tree(events);
    EXPECT_EQ(rows_of(tree), (Rows { { "events", "2" }, { "events that say nothing", "1" } }));
    ASSERT_EQ(tree.trees.size(), 1U);
    ASSERT_EQ(tree.trees.front().trees.size(), 1U);
    EXPECT_EQ(tree.trees.front().trees.front().name, "FacetFromSettings");

    EXPECT_EQ(Forma::event_tree(keeping).trees.size(), 1U);
    EXPECT_EQ(rows_of(Forma::event_tree(silent)), (Rows { { "active", "true" } }));
}

TEST_F(EventTreeTest, ItIsMadeAgainWhenAnEventComesOrGoesAndNotWhenOneFires)
{
    int pressed = 0;
    const auto space = add(Kriya::key_pressed(window, IO::Keys::Space, [&pressed] { ++pressed; }));
    const auto tree = Forma::events_tree(events);
    window->key_down(IO::Keys::Space);
    window->key_down(IO::Keys::Space);
    EXPECT_EQ(pressed, 2) << "it waits for the filter it keeps";
    EXPECT_FALSE(tree.stale());

    add(Kriya::window_closed(window, [] { }));
    ASSERT_TRUE(tree.stale());
    const auto again = tree.remake();
    EXPECT_EQ(rows_of(again.trees.front()), (Rows { { "KEY_PRESSED", "Space" }, { "WINDOW_CLOSED", "" } }));

    events->cancel_event(space);
    EXPECT_TRUE(again.stale());
    EXPECT_EQ(rows_of(again.trees.front()).front().second, "ended") << "while it is held elsewhere";
    EXPECT_EQ(rows_of(again.remake().trees.front()), (Rows { { "WINDOW_CLOSED", "" } }));
}

TEST_F(EventTreeTest, OneEventIsShownAlsoBeforeItHasBegun)
{
    const auto event = std::make_shared<Vruta::Event>(Kriya::key_released(window, IO::Keys::Escape, [] { }));
    const auto before = Forma::event_tree(event);
    EXPECT_EQ(rows_of(before), (Rows { { "active", "true" } }));
    events->add_event(event);
    ASSERT_TRUE(before.stale());
    const auto tree = before.remake();
    ASSERT_EQ(tree.values.size(), 2U);
    EXPECT_EQ(tree.values[0].name, "window");
    EXPECT_EQ(rows_of(tree)[1], (std::pair<std::string, std::string> { "KEY_RELEASED", "Escape" }));

    EXPECT_TRUE(Forma::event_tree(nullptr).name.empty());
    EXPECT_TRUE(Forma::events_tree(nullptr).name.empty());
}

}
