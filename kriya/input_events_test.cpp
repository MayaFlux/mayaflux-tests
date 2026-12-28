#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/scripted_window.hpp"
#include "MayaFlux/IO/Keys.hpp"
#include "MayaFlux/Kriya/InputEvents.hpp"
#include "MayaFlux/Vruta/Event.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    struct InputRig {
        std::shared_ptr<ScriptedWindow> window = std::make_shared<ScriptedWindow>(400U, 300U);
        Vruta::EventManager manager;

        void start(const std::string& name, Vruta::Event handler)
        {
            manager.add_event(std::make_shared<Vruta::Event>(std::move(handler)), name);
        }
    };

} // namespace

TEST(InputEventsModifiedKeyTest, KeyPressedWithModifiersFiresOnlyForExactlyThoseHeld)
{
    InputRig rig;
    int calls = 0;
    rig.start("paste", Kriya::key_pressed(rig.window, IO::Keys::V | IO::Modifiers::Ctrl, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::V);
    EXPECT_EQ(calls, 0);

    rig.window->key_down(IO::Keys::V, IO::Modifiers::Shift);
    EXPECT_EQ(calls, 0);

    rig.window->key_down(IO::Keys::V, IO::Modifiers::Ctrl | IO::Modifiers::Shift);
    EXPECT_EQ(calls, 0);

    rig.window->key_down(IO::Keys::V, IO::Modifiers::Ctrl);
    EXPECT_EQ(calls, 1);

    rig.window->key_down(IO::Keys::C, IO::Modifiers::Ctrl);
    EXPECT_EQ(calls, 1);
}

TEST(InputEventsModifiedKeyTest, LockBitsDoNotAffectAModifierMatch)
{
    InputRig rig;
    int calls = 0;
    rig.start("paste", Kriya::key_pressed(rig.window, IO::Keys::V | IO::Modifiers::Ctrl, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::V,
        IO::Modifiers::Ctrl | IO::Modifiers::CapsLock | IO::Modifiers::NumLock);

    EXPECT_EQ(calls, 1);
}

TEST(InputEventsModifiedKeyTest, ExplicitNoneMatchesOnlyAKeyWithNoModifiersHeld)
{
    InputRig rig;
    int calls = 0;
    rig.start("plain", Kriya::key_pressed(rig.window, IO::Keys::A | IO::Modifiers::None, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::A, IO::Modifiers::Ctrl);
    EXPECT_EQ(calls, 0);

    rig.window->key_down(IO::Keys::A, IO::Modifiers::NumLock);
    EXPECT_EQ(calls, 1);
}

TEST(InputEventsModifiedKeyTest, ABareKeyAcceptsAnyModifiers)
{
    InputRig rig;
    int calls = 0;
    rig.start("any_mods", Kriya::key_pressed(rig.window, IO::Keys::A, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::A);
    rig.window->key_down(IO::Keys::A, IO::Modifiers::Ctrl | IO::Modifiers::Alt);

    EXPECT_EQ(calls, 2);
}

TEST(InputEventsModifiedKeyTest, KeyHeldWithModifiersFollowsPressAndRepeatsOnly)
{
    InputRig rig;
    int calls = 0;
    rig.start("extend", Kriya::key_held(rig.window, IO::Keys::Left | IO::Modifiers::Shift, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::Left);
    EXPECT_EQ(calls, 0);

    rig.window->key_down(IO::Keys::Left, IO::Modifiers::Shift);
    rig.window->key_repeat(IO::Keys::Left, IO::Modifiers::Shift);
    EXPECT_EQ(calls, 2);

    rig.window->key_up(IO::Keys::Left, IO::Modifiers::Shift);
    EXPECT_EQ(calls, 2);
}

TEST(InputEventsModifiedKeyTest, KeyReleasedMatchesTheKeyWhateverModifiersAreHeld)
{
    InputRig rig;
    int calls = 0;
    rig.start("release_v", Kriya::key_released(rig.window, IO::Keys::V, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::V, IO::Modifiers::Ctrl);
    rig.window->key_up(IO::Keys::V);

    EXPECT_EQ(calls, 1);
}

TEST(InputEventsModifiedKeyTest, KeyHeldWithModifiersStopsFiringOnceAModifierIsLifted)
{
    InputRig rig;
    int calls = 0;
    rig.start("extend", Kriya::key_held(rig.window, IO::Keys::Left | IO::Modifiers::Shift, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::Left, IO::Modifiers::Shift);
    rig.window->key_repeat(IO::Keys::Left, IO::Modifiers::Shift);
    EXPECT_EQ(calls, 2);

    rig.window->key_repeat(IO::Keys::Left);
    EXPECT_EQ(calls, 2);

    rig.window->key_repeat(IO::Keys::Left, IO::Modifiers::Shift);
    EXPECT_EQ(calls, 3);
}

TEST(InputEventsModifiedKeyTest, ChordsOnTheSameKeyFireIndependently)
{
    InputRig rig;
    int plain_paste = 0;
    int special_paste = 0;
    rig.start("paste", Kriya::key_pressed(rig.window, IO::Keys::V | IO::Modifiers::Ctrl, [&]() { ++plain_paste; }));
    rig.start("special", Kriya::key_pressed(rig.window, IO::Keys::V | IO::Modifiers::Ctrl | IO::Modifiers::Shift, [&]() { ++special_paste; }));

    rig.window->key_down(IO::Keys::V, IO::Modifiers::Ctrl);
    EXPECT_EQ(plain_paste, 1);
    EXPECT_EQ(special_paste, 0);

    rig.window->key_down(IO::Keys::V, IO::Modifiers::Ctrl | IO::Modifiers::Shift);
    EXPECT_EQ(plain_paste, 1);
    EXPECT_EQ(special_paste, 1);
}

TEST(InputEventsModifiedKeyTest, KeyPressedWithModifiersIgnoresRepeatsAndReleases)
{
    InputRig rig;
    int calls = 0;
    rig.start("paste", Kriya::key_pressed(rig.window, IO::Keys::V | IO::Modifiers::Ctrl, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::V, IO::Modifiers::Ctrl);
    rig.window->key_repeat(IO::Keys::V, IO::Modifiers::Ctrl);
    rig.window->key_up(IO::Keys::V, IO::Modifiers::Ctrl);

    EXPECT_EQ(calls, 1);
}

TEST(InputEventsKeyTest, KeyPressedFiresOnlyForItsKeyOnPress)
{
    InputRig rig;
    int calls = 0;
    rig.start("press_a", Kriya::key_pressed(rig.window, IO::Keys::A, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::B);
    EXPECT_EQ(calls, 0);

    rig.window->key_down(IO::Keys::A);
    EXPECT_EQ(calls, 1);

    rig.window->key_up(IO::Keys::A);
    EXPECT_EQ(calls, 1);
}

TEST(InputEventsKeyTest, KeyReleasedFiresOnlyForItsKeyOnRelease)
{
    InputRig rig;
    int calls = 0;
    rig.start("release_a", Kriya::key_released(rig.window, IO::Keys::A, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::A);
    EXPECT_EQ(calls, 0);

    rig.window->key_up(IO::Keys::B);
    EXPECT_EQ(calls, 0);

    rig.window->key_up(IO::Keys::A);
    EXPECT_EQ(calls, 1);
}

TEST(InputEventsKeyTest, KeyHeldFiresOnPressAndIgnoresRelease)
{
    InputRig rig;
    int calls = 0;
    rig.start("held_a", Kriya::key_held(rig.window, IO::Keys::A, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::A);
    EXPECT_EQ(calls, 1);

    rig.window->key_up(IO::Keys::A);
    EXPECT_EQ(calls, 1);
}

TEST(InputEventsKeyTest, TextInputDeliversCodepointsInOrder)
{
    InputRig rig;
    std::vector<uint32_t> seen;
    rig.start("text", Kriya::text_input(rig.window, [&seen](uint32_t cp) { seen.push_back(cp); }));

    rig.window->type(0x61);
    rig.window->key_down(IO::Keys::B);
    rig.window->type(0x62);

    EXPECT_EQ(seen, (std::vector<uint32_t> { 0x61, 0x62 }));
}

TEST(InputEventsKeyTest, AnyKeyReportsEachPressedKey)
{
    InputRig rig;
    std::vector<IO::Keys> seen;
    rig.start("any", Kriya::any_key(rig.window, [&seen](IO::Keys key) { seen.push_back(key); }));

    rig.window->key_down(IO::Keys::A);
    rig.window->key_up(IO::Keys::A);
    rig.window->key_down(IO::Keys::B);

    EXPECT_EQ(seen, (std::vector<IO::Keys> { IO::Keys::A, IO::Keys::B }));
}

TEST(InputEventsMouseTest, MousePressedReportsThePositionAtTheClick)
{
    InputRig rig;
    std::vector<std::pair<double, double>> seen;
    rig.start("click_left", Kriya::mouse_pressed(rig.window, IO::MouseButtons::Left,
                                [&seen](double x, double y) { seen.emplace_back(x, y); }));

    rig.window->move_to_pixel(10.0, 20.0);
    rig.window->press(IO::MouseButtons::Right);
    EXPECT_TRUE(seen.empty());

    rig.window->press(IO::MouseButtons::Left);
    EXPECT_EQ(seen, (std::vector<std::pair<double, double>> { { 10.0, 20.0 } }));
}

TEST(InputEventsMouseTest, MouseReleasedFiresOnReleaseOfItsButton)
{
    InputRig rig;
    int calls = 0;
    rig.start("release_left", Kriya::mouse_released(rig.window, IO::MouseButtons::Left,
                                  [&calls](double, double) { ++calls; }));

    rig.window->press(IO::MouseButtons::Left);
    EXPECT_EQ(calls, 0);

    rig.window->release(IO::MouseButtons::Left);
    EXPECT_EQ(calls, 1);
}

TEST(InputEventsMouseTest, MouseMovedReportsEachMotion)
{
    InputRig rig;
    std::vector<std::pair<double, double>> seen;
    rig.start("move", Kriya::mouse_moved(rig.window,
                          [&seen](double x, double y) { seen.emplace_back(x, y); }));

    rig.window->move_to_pixel(1.0, 2.0);
    rig.window->move_to_pixel(3.0, 4.0);

    EXPECT_EQ(seen, (std::vector<std::pair<double, double>> { { 1.0, 2.0 }, { 3.0, 4.0 } }));
}

TEST(InputEventsMouseTest, MouseDraggedFiresOnlyWhileTheButtonIsHeld)
{
    InputRig rig;
    std::vector<std::pair<double, double>> seen;
    rig.start("drag", Kriya::mouse_dragged(rig.window, IO::MouseButtons::Left,
                          [&seen](double x, double y) { seen.emplace_back(x, y); }));

    rig.window->move_to_pixel(5.0, 5.0);
    EXPECT_TRUE(seen.empty());

    rig.window->press(IO::MouseButtons::Left);
    rig.window->move_to_pixel(6.0, 7.0);
    EXPECT_EQ(seen, (std::vector<std::pair<double, double>> { { 6.0, 7.0 } }));

    rig.window->release(IO::MouseButtons::Left);
    rig.window->move_to_pixel(8.0, 9.0);
    EXPECT_EQ(seen.size(), 1U);
}

TEST(InputEventsMouseTest, ADragWithEndsPairsEveryStartWithOneEnd)
{
    InputRig rig;
    std::vector<std::string> seen;
    rig.start("drag", Kriya::mouse_dragged(
                          rig.window, IO::MouseButtons::Left,
                          [&seen](double, double) { seen.emplace_back("move"); },
                          [&seen](double, double) { seen.emplace_back("start"); },
                          [&seen](double, double) { seen.emplace_back("end"); }));

    rig.window->release(IO::MouseButtons::Left);
    rig.window->move_to_pixel(1.0, 1.0);
    EXPECT_TRUE(seen.empty());

    rig.window->press(IO::MouseButtons::Left);
    rig.window->move_to_pixel(6.0, 7.0);
    rig.window->release(IO::MouseButtons::Left);
    rig.window->release(IO::MouseButtons::Left);
    rig.window->press(IO::MouseButtons::Left);
    rig.window->release(IO::MouseButtons::Left);

    EXPECT_EQ(seen, (std::vector<std::string> { "start", "move", "end", "start", "end" }));
}

TEST(InputEventsMouseTest, ADragWithEndsReportsWhereItStartedAndFinishedAndIgnoresOtherButtons)
{
    InputRig rig;
    std::vector<std::pair<double, double>> ends;
    rig.start("drag", Kriya::mouse_dragged(
                          rig.window, IO::MouseButtons::Left, {},
                          [&ends](double x, double y) { ends.emplace_back(x, y); },
                          [&ends](double x, double y) { ends.emplace_back(x, y); }));

    rig.window->move_to_pixel(2.0, 3.0);
    rig.window->press(IO::MouseButtons::Left);
    rig.window->press(IO::MouseButtons::Right);
    rig.window->move_to_pixel(400.0, 500.0);
    rig.window->release(IO::MouseButtons::Right);
    EXPECT_EQ(ends.size(), 1U);
    rig.window->release(IO::MouseButtons::Left);

    EXPECT_EQ(ends, (std::vector<std::pair<double, double>> { { 2.0, 3.0 }, { 400.0, 500.0 } }));
}

TEST(InputEventsMouseTest, MouseScrolledReportsBothOffsets)
{
    InputRig rig;
    std::vector<std::pair<double, double>> seen;
    rig.start("scroll", Kriya::mouse_scrolled(rig.window,
                            [&seen](double x, double y) { seen.emplace_back(x, y); }));

    rig.window->scroll(0.5, -1.0);

    EXPECT_EQ(seen, (std::vector<std::pair<double, double>> { { 0.5, -1.0 } }));
}

TEST(InputEventsWindowTest, WindowResizedReportsTheNewSize)
{
    InputRig rig;
    std::vector<std::pair<uint32_t, uint32_t>> seen;
    rig.start("resize", Kriya::window_resized(rig.window,
                            [&seen](uint32_t w, uint32_t h) { seen.emplace_back(w, h); }));

    rig.window->move_to_pixel(1.0, 1.0);
    EXPECT_TRUE(seen.empty());

    rig.window->resize(640U, 480U);
    EXPECT_EQ(seen, (std::vector<std::pair<uint32_t, uint32_t>> { { 640U, 480U } }));
}

TEST(InputEventsWindowTest, WindowClosedFiresOnEachClose)
{
    InputRig rig;
    int calls = 0;
    rig.start("close", Kriya::window_closed(rig.window, [&calls]() { ++calls; }));

    rig.window->key_down(IO::Keys::A);
    EXPECT_EQ(calls, 0);

    rig.window->close();
    EXPECT_EQ(calls, 1);

    rig.window->close();
    EXPECT_EQ(calls, 2);
}

TEST(InputEventsCancelTest, CancelledHeldKeyHandlerDoesNotRunItsCallbackOnTheNextPress)
{
    InputRig rig;
    int calls = 0;
    auto held = std::make_shared<Vruta::Event>(
        Kriya::key_pressed(rig.window, IO::Keys::A, [&calls]() { ++calls; }));
    rig.manager.add_event(held, "held_press");

    rig.window->key_down(IO::Keys::A);
    EXPECT_EQ(calls, 1);

    EXPECT_TRUE(rig.manager.cancel_event(std::string("held_press")));
    rig.window->key_down(IO::Keys::A);

    EXPECT_EQ(calls, 1);
    EXPECT_FALSE(held->is_active());
}

TEST(InputEventsCancelTest, EveryHandlerRunsOncePerEventUntilItIsCancelled)
{
    InputRig rig;
    std::map<std::string, int> calls;
    const auto count = [&calls](const std::string& name) { return [&calls, name](auto...) { ++calls[name]; }; };
    const auto left = IO::MouseButtons::Left;

    rig.start("key_pressed", Kriya::key_pressed(rig.window, IO::Keys::A, count("key_pressed")));
    rig.start("key_released", Kriya::key_released(rig.window, IO::Keys::A, count("key_released")));
    rig.start("key_held", Kriya::key_held(rig.window, IO::Keys::A, count("key_held")));
    rig.start("text_input", Kriya::text_input(rig.window, count("text_input")));
    rig.start("any_key", Kriya::any_key(rig.window, count("any_key")));
    rig.start("mouse_pressed", Kriya::mouse_pressed(rig.window, left, count("mouse_pressed")));
    rig.start("mouse_released", Kriya::mouse_released(rig.window, left, count("mouse_released")));
    rig.start("mouse_moved", Kriya::mouse_moved(rig.window, count("mouse_moved")));
    rig.start("mouse_dragged", Kriya::mouse_dragged(rig.window, left, count("mouse_dragged")));
    rig.start("mouse_scrolled", Kriya::mouse_scrolled(rig.window, count("mouse_scrolled")));
    rig.start("window_resized", Kriya::window_resized(rig.window, count("window_resized")));
    rig.start("window_closed", Kriya::window_closed(rig.window, count("window_closed")));

    const auto play = [&rig, left] {
        rig.window->key_down(IO::Keys::A);
        rig.window->key_up(IO::Keys::A);
        rig.window->type(U'a');
        rig.window->press(left);
        rig.window->move_to_pixel(3.0, 4.0);
        rig.window->release(left);
        rig.window->scroll(0.0, 1.0);
        rig.window->resize(320U, 200U);
        rig.window->close();
    };

    play();
    EXPECT_EQ(calls.size(), 12U);
    for (const auto& [name, seen] : calls) {
        EXPECT_EQ(seen, 1) << name;
    }

    const auto names = calls | std::views::keys | std::ranges::to<std::vector>();
    for (const auto& name : names) {
        EXPECT_TRUE(rig.manager.cancel_event(name)) << name;
    }
    play();
    for (const auto& [name, seen] : calls) {
        EXPECT_EQ(seen, 1) << name << " after it was cancelled";
    }
}

TEST(InputEventsMouseTest, TwoDragsOnOneWindowKeepTheirOwnState)
{
    InputRig rig;
    std::vector<std::string> seen;
    const auto say = [&seen](std::string what) { return [&seen, what](double, double) { seen.push_back(what); }; };
    rig.start("left", Kriya::mouse_dragged(rig.window, IO::MouseButtons::Left, say("left"), say("left start"), say("left end")));
    rig.start("right", Kriya::mouse_dragged(rig.window, IO::MouseButtons::Right, say("right"), say("right start"), say("right end")));

    rig.window->press(IO::MouseButtons::Left);
    rig.window->press(IO::MouseButtons::Right);
    rig.window->release(IO::MouseButtons::Left);
    rig.window->move_to_pixel(5.0, 5.0);
    rig.window->release(IO::MouseButtons::Right);

    EXPECT_EQ(seen, (std::vector<std::string> { "left start", "right start", "left end", "right", "right end" }));
}

TEST(InputEventsMouseTest, APressWhileADragIsOpenEndsItFirst)
{
    InputRig rig;
    std::vector<std::string> seen;
    rig.start("drag", Kriya::mouse_dragged(
                          rig.window, IO::MouseButtons::Left, {},
                          [&seen](double, double) { seen.emplace_back("start"); },
                          [&seen](double, double) { seen.emplace_back("end"); }));

    rig.window->press(IO::MouseButtons::Left);
    rig.window->press(IO::MouseButtons::Left);
    rig.window->release(IO::MouseButtons::Left);

    EXPECT_EQ(seen, (std::vector<std::string> { "start", "end", "start", "end" }));
}

TEST(InputEventsKeyTest, AHandlerMayAddAnotherFromItsCallback)
{
    InputRig rig;
    int first = 0;
    int second = 0;
    rig.start("first", Kriya::key_pressed(rig.window, IO::Keys::A, [&] {
        if (++first == 1) {
            rig.start("second", Kriya::key_pressed(rig.window, IO::Keys::A, [&second] { ++second; }));
        }
    }));

    rig.window->key_down(IO::Keys::A);
    const int during = second;
    rig.window->key_down(IO::Keys::A);

    EXPECT_EQ(first, 2);
    EXPECT_EQ(second, during + 1);
}

} // namespace MayaFlux::Test
