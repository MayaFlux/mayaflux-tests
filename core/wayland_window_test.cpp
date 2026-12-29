#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#if defined(MAYAFLUX_PLATFORM_LINUX) && defined(WAYLAND_BACKEND)


#include "../support/wayland_test_support.hpp"

#include "MayaFlux/Core/Backends/Windowing/Wayland/KeyMapping.hpp"
#include "MayaFlux/Core/Backends/Windowing/Wayland/WaylandWindow.hpp"
#include "MayaFlux/Kriya/Awaiters/EventAwaiter.hpp"
#include "MayaFlux/Kriya/Awaiters/GetPromise.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"
#include "MayaFlux/Vruta/WindowEventSource.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display>() }))

namespace MayaFlux::Test {

namespace {

    using Core::WindowEvent;
    using Core::WindowEventType;

    std::unique_ptr<Core::WaylandWindow> make_window(
        const Core::WindowCreateInfo& info = small_window())
    {
        return std::make_unique<Core::WaylandWindow>(info, Core::GlobalGraphicsConfig {});
    }

    // ------------------------------------------------------------------
    // Connection failure
    // ------------------------------------------------------------------

    TEST(WaylandWindowTest, UnreachableCompositorLeavesInertWindow)
    {
        const ScopedEnv display("WAYLAND_DISPLAY", "mayaflux-test-no-such-socket");
        const ScopedEnv socket_fd("WAYLAND_SOCKET", "");
        unsetenv("WAYLAND_SOCKET");

        auto window = make_window();

        EXPECT_EQ(window->get_native_display(), nullptr);
        EXPECT_EQ(window->get_native_handle(), nullptr);
        EXPECT_FALSE(window->should_close());

        EXPECT_NO_THROW(window->show());
        EXPECT_NO_THROW(window->hide());
        EXPECT_NO_THROW(window->poll());
        EXPECT_NO_THROW(window->set_title("still safe"));
        EXPECT_NO_THROW(window->set_size(100, 100));
        EXPECT_NO_THROW(window->destroy());
        EXPECT_NO_THROW(window->destroy());
    }

    // ------------------------------------------------------------------
    // Lifecycle
    // ------------------------------------------------------------------

    TEST(WaylandWindowTest, ConstructorCreatesSurfaceAndDisplayWithRequestedTitle)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window(small_window("MayaFlux Title Test"));

        EXPECT_NE(window->get_native_handle(), nullptr);
        EXPECT_NE(window->get_native_display(), nullptr);
        EXPECT_EQ(window->get_create_info().title, "MayaFlux Title Test");
        EXPECT_FALSE(window->should_close());
    }

    TEST(WaylandWindowTest, InitialStateReflectsRequestedSize)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();

        EXPECT_GT(window->get_state().current_width, 0U);
        EXPECT_GT(window->get_state().current_height, 0U);
    }

    TEST(WaylandWindowTest, DestroyReleasesSurfaceAndIsIdempotent)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        ASSERT_NE(window->get_native_handle(), nullptr);

        window->poll();
        window->destroy();
        EXPECT_EQ(window->get_native_handle(), nullptr);

        EXPECT_NO_THROW(window->destroy());
        EXPECT_EQ(window->get_native_handle(), nullptr);
    }

    TEST(WaylandWindowTest, PollAfterDestroyIsSafe)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        window->destroy();

        EXPECT_NO_THROW(window->poll());
        EXPECT_NO_THROW(window->poll());
        EXPECT_FALSE(window->should_close());
    }

    TEST(WaylandWindowTest, ShowAndHideAfterDestroyAreSafe)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        window->destroy();

        EXPECT_NO_THROW(window->show());
        EXPECT_NO_THROW(window->hide());
        EXPECT_NO_THROW(window->set_title("after destroy"));
        EXPECT_NO_THROW(window->set_size(200, 200));
    }

    TEST(WaylandWindowTest, DestructionWithoutDestroyIsClean)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        window->poll();
        EXPECT_NO_THROW(window.reset());
    }

    TEST(WaylandWindowTest, RepeatedCreationAndDestructionInOneProcess)
    {
        REQUIRE_COMPOSITOR();

        for (int i = 0; i < 5; ++i) {
            auto window = make_window(small_window("Cycle " + std::to_string(i)));
            ASSERT_NE(window->get_native_handle(), nullptr);
            pump(*window);
        }
    }

    TEST(WaylandWindowTest, ConcurrentWindowsAreIndependent)
    {
        REQUIRE_COMPOSITOR();

        auto first = make_window(small_window("First"));
        auto second = make_window(small_window("Second"));

        ASSERT_NE(first->get_native_handle(), nullptr);
        ASSERT_NE(second->get_native_handle(), nullptr);
        EXPECT_NE(first->get_native_handle(), second->get_native_handle());
        EXPECT_NE(first->get_native_display(), second->get_native_display());

        first->destroy();
        EXPECT_EQ(first->get_native_handle(), nullptr);
        EXPECT_NE(second->get_native_handle(), nullptr);
        EXPECT_NO_THROW(pump(*second));
        EXPECT_FALSE(second->should_close());
    }

    // ------------------------------------------------------------------
    // Window interface
    // ------------------------------------------------------------------

    TEST(WaylandWindowTest, PollOnIdleWindowDeliversNoCloseAndKeepsRunning)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();

        pump(*window, 20);

        EXPECT_FALSE(window->should_close());
        EXPECT_NE(window->get_native_handle(), nullptr);
    }

    TEST(WaylandWindowTest, ShowAndHideKeepWindowUsable)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();

        window->hide();
        pump(*window);
        window->show();
        pump(*window);

        EXPECT_FALSE(window->should_close());
        EXPECT_NE(window->get_native_handle(), nullptr);
    }

    TEST(WaylandWindowTest, RequestCloseFlagsWindowAndDeliversClosedOnce)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        std::vector<WindowEvent> events;
        window->set_event_callback([&events](const WindowEvent& event) { events.push_back(event); });
        EXPECT_FALSE(window->should_close());

        window->request_close();
        window->request_close();
        pump(*window);

        EXPECT_TRUE(window->should_close());
        EXPECT_NE(window->get_native_handle(), nullptr);

        size_t closed = 0;
        for (const auto& event : events) {
            if (event.type == WindowEventType::WINDOW_CLOSED)
                ++closed;
        }
        EXPECT_EQ(closed, 1U);
        EXPECT_NO_THROW(window->destroy());
    }

    struct CloseProbe {
        int resumes {};
        bool closed_inside_first_dispatch {};
    };

    Vruta::Event close_on_first_event(
        Core::Window* window,
        Vruta::WindowEventSource* source,
        CloseProbe* probe)
    {
        auto& promise = co_await Kriya::GetEventPromise {};
        while (!promise.should_terminate) {
            co_await Kriya::WindowEventAwaiter(*source);
            if (++probe->resumes == 1) {
                window->request_close();
                probe->closed_inside_first_dispatch = window->should_close();
            }
        }
    }

    TEST(WaylandWindowTest, RequestCloseFromInsideDispatchIsDeferredUntilDispatchEnds)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        std::vector<WindowEvent> events;
        window->set_event_callback([&events](const WindowEvent& event) { events.push_back(event); });

        CloseProbe probe;
        Vruta::EventManager manager;
        auto& source = window->get_event_source();
        manager.add_event(
            std::make_shared<Vruta::Event>(close_on_first_event(window.get(), &source, &probe)),
            "close_on_first_event");

        WindowEvent press;
        press.type = WindowEventType::MOUSE_BUTTON_PRESSED;
        source.signal(press);

        EXPECT_FALSE(probe.closed_inside_first_dispatch);
        EXPECT_TRUE(window->should_close());

        size_t closed = 0;
        for (const auto& event : events) {
            if (event.type == WindowEventType::WINDOW_CLOSED) {
                ++closed;
            }
        }
        EXPECT_EQ(closed, 1U);
    }

    TEST(WaylandWindowTest, RequestCloseFromAnotherThreadWithNoDispatchRunningDeliversOnce)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        std::vector<WindowEvent> events;
        window->set_event_callback([&events](const WindowEvent& event) { events.push_back(event); });

        std::thread other([&window] { window->request_close(); });
        other.join();

        EXPECT_TRUE(window->should_close());
        size_t closed = 0;
        for (const auto& event : events) {
            if (event.type == WindowEventType::WINDOW_CLOSED) {
                ++closed;
            }
        }
        EXPECT_EQ(closed, 1U);
    }

    TEST(WaylandWindowTest, RequestCloseAfterDestroyIsSafe)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        window->destroy();

        EXPECT_NO_THROW(window->request_close());
        EXPECT_TRUE(window->should_close());
    }

    TEST(WaylandWindowTest, SetTitleUpdatesCreateInfo)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();

        window->set_title("Renamed");
        pump(*window);

        EXPECT_EQ(window->get_create_info().title, "Renamed");
    }

    TEST(WaylandWindowTest, SetSizeUpdatesCreateInfoAndKeepsWindowAlive)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();

        window->set_size(400, 300);
        pump(*window);

        EXPECT_EQ(window->get_create_info().width, 400U);
        EXPECT_EQ(window->get_create_info().height, 300U);
        EXPECT_FALSE(window->should_close());
    }

    TEST(WaylandWindowTest, SetPositionIsIgnoredBecauseClientsCannotPlaceWindows)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        const auto before = window->get_state();

        EXPECT_NO_THROW(window->set_position(50, 60));
        pump(*window);

        EXPECT_EQ(window->get_state().current_width, before.current_width);
        EXPECT_EQ(window->get_state().current_height, before.current_height);
        EXPECT_FALSE(window->should_close());
    }

    TEST(WaylandWindowTest, EventCallbackReplacementIsAccepted)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        std::vector<WindowEvent> first;
        std::vector<WindowEvent> second;

        window->set_event_callback([&first](const WindowEvent& event) { first.push_back(event); });
        window->set_event_callback([&second](const WindowEvent& event) { second.push_back(event); });
        pump(*window);

        EXPECT_TRUE(first.empty());
        for (const auto& event : second)
            EXPECT_NE(event.type, WindowEventType::WINDOW_CLOSED);
    }

    TEST(WaylandWindowTest, EventSourceReferenceIsStable)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        const auto* const_source = &std::as_const(*window).get_event_source();

        EXPECT_EQ(&window->get_event_source(), const_source);
    }

    TEST(WaylandWindowTest, StoresRenderTrackingAndFlagState)
    {
        REQUIRE_COMPOSITOR();

        auto holder = make_window();
        auto& window = *holder;

        EXPECT_FALSE(window.is_graphics_registered());
        window.set_graphics_registered(true);
        EXPECT_TRUE(window.is_graphics_registered());

        EXPECT_FALSE(window.is_capture_enabled());
        window.set_capture_enabled(true);
        EXPECT_TRUE(window.is_capture_enabled());

        EXPECT_TRUE(window.get_frame_commands().empty());
        window.track_frame_command(7);
        window.track_frame_command(9);
        EXPECT_EQ(window.get_frame_commands(), (std::vector<uint64_t> { 7, 9 }));
        window.clear_frame_commands();
        EXPECT_TRUE(window.get_frame_commands().empty());

        EXPECT_TRUE(window.get_rendering_buffers().empty());

        Core::InputConfig input;
        input.keyboard_enabled = false;
        input.cursor_mode = Core::CursorMode::HIDDEN;
        window.set_input_config(input);
        EXPECT_FALSE(window.get_input_config().keyboard_enabled);
        EXPECT_EQ(window.get_input_config().cursor_mode, Core::CursorMode::HIDDEN);

        window.set_color({ 0.25F, 0.5F, 0.75F, 1.0F });
        EXPECT_EQ(window.get_create_info().clear_color, (std::array<float, 4> { 0.25F, 0.5F, 0.75F, 1.0F }));
    }

    TEST(WaylandWindowTest, UnregisteringUnknownRenderingBufferIsSafe)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();

        EXPECT_NO_THROW(window->unregister_rendering_buffer(nullptr));
        EXPECT_TRUE(window->get_rendering_buffers().empty());
    }

    // ------------------------------------------------------------------
    // Cursor modes
    // ------------------------------------------------------------------

    TEST(WaylandWindowTest, CursorModesCanBeSwitchedAcrossPolls)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        window->show();
        pump(*window);

        for (const auto mode : { Core::CursorMode::HIDDEN, Core::CursorMode::DISABLED,
                 Core::CursorMode::CAPTURED, Core::CursorMode::NORMAL }) {
            Core::InputConfig input;
            input.cursor_mode = mode;
            window->set_input_config(input);
            pump(*window);

            EXPECT_EQ(window->get_input_config().cursor_mode, mode);
            EXPECT_FALSE(window->should_close());
        }
    }

    std::shared_ptr<const Core::CursorImage> cursor_picture(uint32_t width, uint32_t height, uint32_t scale = 1)
    {
        auto image = std::make_shared<Core::CursorImage>();
        image->width = width;
        image->height = height;
        image->scale = scale;
        image->hotspot_x = width / 2;
        image->hotspot_y = height / 2;
        image->rgba.resize(static_cast<size_t>(width) * height * 4);
        for (size_t i = 0; i < image->rgba.size(); ++i) {
            image->rgba[i] = static_cast<uint8_t>((i * 37) % 256);
        }
        return image;
    }

    std::vector<std::shared_ptr<const Core::CursorImage>> unusable_cursor_pictures()
    {
        std::vector<std::shared_ptr<const Core::CursorImage>> out;
        auto empty = std::make_shared<Core::CursorImage>();
        out.push_back(empty);
        auto short_pixels = std::make_shared<Core::CursorImage>(*cursor_picture(8, 8));
        short_pixels->rgba.pop_back();
        out.push_back(short_pixels);
        auto outside = std::make_shared<Core::CursorImage>(*cursor_picture(8, 8));
        outside->hotspot_x = 8;
        out.push_back(outside);
        auto no_scale = std::make_shared<Core::CursorImage>(*cursor_picture(8, 8));
        no_scale->scale = 0;
        out.push_back(no_scale);
        auto no_rows = std::make_shared<Core::CursorImage>(*cursor_picture(8, 8));
        no_rows->height = 0;
        no_rows->rgba.clear();
        out.push_back(no_rows);
        return out;
    }

    TEST(WaylandWindowTest, ACursorPictureCanBeSetInEveryModeChangedAndClearedAcrossPolls)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        window->show();
        pump(*window);

        for (const auto mode : { Core::CursorMode::NORMAL, Core::CursorMode::HIDDEN, Core::CursorMode::DISABLED,
                 Core::CursorMode::CAPTURED }) {
            for (const auto& image : { cursor_picture(16, 16), cursor_picture(1, 1), cursor_picture(64, 32, 2),
                     std::shared_ptr<const Core::CursorImage> {}, cursor_picture(16, 16) }) {
                Core::InputConfig input;
                input.cursor_mode = mode;
                input.cursor_image = image;
                window->set_input_config(input);
                pump(*window);

                EXPECT_EQ(window->get_input_config().cursor_image, image);
                EXPECT_EQ(window->get_input_config().cursor_mode, mode);
                EXPECT_FALSE(window->should_close());
            }
        }
    }

    TEST(WaylandWindowTest, APictureThatIsNotValidIsKeptInTheConfigAndNeverBreaksTheWindow)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        window->show();
        pump(*window);

        for (const auto& image : unusable_cursor_pictures()) {
            Core::InputConfig input;
            input.cursor_image = image;
            window->set_input_config(input);
            EXPECT_NO_THROW(pump(*window));
            EXPECT_FALSE(window->should_close());
        }
    }

    TEST(WaylandWindowTest, APictureSetBeforeTheWindowIsShownAndSetAgainIsAccepted)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        Core::InputConfig input;
        input.cursor_image = cursor_picture(24, 24);
        for (int i = 0; i < 3; ++i) {
            window->set_input_config(input);
        }
        window->show();
        pump(*window);

        EXPECT_EQ(window->get_input_config().cursor_image, input.cursor_image);
        EXPECT_FALSE(window->should_close());
    }

    TEST(WaylandWindowTest, DestroyWithACursorPictureAppliedIsClean)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        Core::InputConfig input;
        input.cursor_image = cursor_picture(32, 32);
        window->set_input_config(input);
        pump(*window);

        EXPECT_NO_THROW(window->destroy());
        EXPECT_NO_THROW(window->set_input_config(input));
        EXPECT_NO_THROW(window->poll());
    }

    TEST(WaylandWindowTest, RawMouseMotionWithALockedModeIsAccepted)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        Core::InputConfig input;
        input.cursor_mode = Core::CursorMode::DISABLED;
        input.raw_mouse_motion = true;

        window->set_input_config(input);
        pump(*window);

        EXPECT_TRUE(window->get_input_config().raw_mouse_motion);
        EXPECT_FALSE(window->should_close());
    }

    TEST(WaylandWindowTest, DestroyWithACursorModeAppliedIsClean)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        Core::InputConfig input;
        input.cursor_mode = Core::CursorMode::CAPTURED;
        window->set_input_config(input);
        pump(*window);

        EXPECT_NO_THROW(window->destroy());
        EXPECT_NO_THROW(window->destroy());
        EXPECT_NO_THROW(window->poll());
    }

    // ------------------------------------------------------------------
    // Clipboard
    // ------------------------------------------------------------------

    TEST(WaylandWindowTest, ACopyIsReadBackFromTheSameWindow)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        pump(*window);
        int calls = 0;
        std::optional<std::string> got;

        window->set_clipboard_text("h\xC3\xA9llo");
        window->request_clipboard_text([&](std::optional<std::string> text) {
            got = std::move(text);
            ++calls;
        });
        pump(*window);

        EXPECT_EQ(calls, 1);
        ASSERT_TRUE(got.has_value());
        EXPECT_EQ(*got, "h\xC3\xA9llo");
    }

    TEST(WaylandWindowTest, ASecondCopyReplacesTheFirst)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        pump(*window);
        std::optional<std::string> got;

        window->set_clipboard_text("one");
        window->set_clipboard_text("two");
        window->request_clipboard_text([&](std::optional<std::string> text) { got = std::move(text); });
        pump(*window);

        ASSERT_TRUE(got.has_value());
        EXPECT_EQ(*got, "two");
    }

    TEST(WaylandWindowTest, ARequestStillPendingWhenTheWindowIsDestroyedIsDeliveredOnce)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        pump(*window);
        int calls = 0;
        std::optional<std::string> got;

        window->set_clipboard_text("kept");
        window->request_clipboard_text([&](std::optional<std::string> text) {
            got = std::move(text);
            ++calls;
        });
        window->destroy();
        pump(*window);

        EXPECT_EQ(calls, 1);
        ASSERT_TRUE(got.has_value());
        EXPECT_EQ(*got, "kept");
    }

    TEST(WaylandWindowTest, ARequestAfterDestroyDeliversNothingOnce)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        pump(*window);
        window->destroy();
        int calls = 0;
        std::optional<std::string> got = "unset";

        window->request_clipboard_text([&](std::optional<std::string> text) {
            got = std::move(text);
            ++calls;
        });
        pump(*window);

        EXPECT_EQ(calls, 1);
        EXPECT_FALSE(got.has_value());
    }

    TEST(WaylandWindowTest, AnEmptyClipboardCallbackIsIgnored)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();

        EXPECT_NO_THROW(window->request_clipboard_text({}));
        EXPECT_NO_THROW(pump(*window));
    }

    TEST(WaylandWindowTest, CopyAndRequestAfterDestroyAreSafe)
    {
        REQUIRE_COMPOSITOR();

        auto window = make_window();
        window->destroy();

        EXPECT_NO_THROW(window->set_clipboard_text("late"));
        EXPECT_NO_THROW(pump(*window));
    }

    // ------------------------------------------------------------------
    // Key mapping
    // ------------------------------------------------------------------

    MAYAFLUX_TEST_WITH(TEST, WaylandKeyMappingTest, AKeyIsTheSameWhateverModifiersAreHeld, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        constexpr xkb_keycode_t digits = 10; // the key of 1, the others follow
        constexpr xkb_keycode_t q = 24;
        constexpr xkb_keycode_t shift = 50;
        const std::unique_ptr<xkb_context, decltype(&xkb_context_unref)> context(xkb_context_new(XKB_CONTEXT_NO_FLAGS), &xkb_context_unref);
        ASSERT_NE(context, nullptr);

        for (const auto& [layout, on_q] : { std::pair { "us", IO::Keys::Q }, std::pair { "fr", IO::Keys::A }, std::pair { "de", IO::Keys::Q } }) {
            const xkb_rule_names names { .rules = nullptr, .model = nullptr, .layout = layout, .variant = nullptr, .options = nullptr };
            const std::unique_ptr<xkb_keymap, decltype(&xkb_keymap_unref)> keymap(
                xkb_keymap_new_from_names(context.get(), &names, XKB_KEYMAP_COMPILE_NO_FLAGS), &xkb_keymap_unref);
            ASSERT_NE(keymap, nullptr) << layout;
            const std::unique_ptr<xkb_state, decltype(&xkb_state_unref)> state(xkb_state_new(keymap.get()), &xkb_state_unref);

            for (const bool held : { false, true }) {
                xkb_state_update_key(state.get(), shift, held ? XKB_KEY_DOWN : XKB_KEY_UP);
                for (int i = 0; i < 9; ++i) {
                    EXPECT_EQ(Core::from_xkb_key(state.get(), digits + i), static_cast<IO::Keys>(static_cast<int>(IO::Keys::N1) + i))
                        << layout << (held ? " shift " : " ") << i + 1;
                }
                EXPECT_EQ(Core::from_xkb_key(state.get(), q), on_q) << layout << held;
                EXPECT_EQ(Core::from_xkb_key(state.get(), 65), IO::Keys::Space);
                EXPECT_EQ(Core::from_xkb_key(state.get(), shift), IO::Keys::LShift);
            }
        }
    }

    MAYAFLUX_TEST_WITH(TEST, WaylandKeyMappingTest, PrintableKeysymsMapToUppercaseKeys, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        EXPECT_EQ(Core::from_xkb_keysym(XKB_KEY_a), IO::Keys::A);
        EXPECT_EQ(Core::from_xkb_keysym(XKB_KEY_A), IO::Keys::A);
        EXPECT_EQ(Core::from_xkb_keysym(XKB_KEY_z), IO::Keys::Z);
        EXPECT_EQ(Core::from_xkb_keysym(XKB_KEY_0), IO::Keys::N0);
        EXPECT_EQ(Core::from_xkb_keysym(XKB_KEY_space), IO::Keys::Space);
    }

    MAYAFLUX_TEST_WITH(TEST, WaylandKeyMappingTest, NamedKeysRoundTripThroughKeysym, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        constexpr std::array keys {
            IO::Keys::A, IO::Keys::Z, IO::Keys::N0, IO::Keys::N9, IO::Keys::Space,
            IO::Keys::Escape, IO::Keys::Enter, IO::Keys::Tab, IO::Keys::Backspace,
            IO::Keys::Insert, IO::Keys::Delete,
            IO::Keys::Left, IO::Keys::Right, IO::Keys::Up, IO::Keys::Down,
            IO::Keys::PageUp, IO::Keys::PageDown, IO::Keys::Home, IO::Keys::End,
            IO::Keys::CapsLock, IO::Keys::ScrollLock, IO::Keys::NumLock,
            IO::Keys::PrintScreen, IO::Keys::Pause,
            IO::Keys::F1, IO::Keys::F12, IO::Keys::F25,
            IO::Keys::KP0, IO::Keys::KP9, IO::Keys::KPDecimal, IO::Keys::KPDivide,
            IO::Keys::KPMultiply, IO::Keys::KPSubtract, IO::Keys::KPAdd,
            IO::Keys::KPEnter, IO::Keys::KPEqual,
            IO::Keys::LShift, IO::Keys::RShift, IO::Keys::LCtrl, IO::Keys::RCtrl,
            IO::Keys::LAlt, IO::Keys::RAlt, IO::Keys::LSuper, IO::Keys::RSuper,
            IO::Keys::Menu
        };

        for (const IO::Keys key : keys) {
            const xkb_keysym_t sym = Core::to_xkb_keysym(key);
            EXPECT_NE(sym, static_cast<xkb_keysym_t>(XKB_KEY_NoSymbol)) << static_cast<int>(key);
            EXPECT_EQ(Core::from_xkb_keysym(sym), key) << static_cast<int>(key);
        }
    }

    MAYAFLUX_TEST_WITH(TEST, WaylandKeyMappingTest, ModifierKeysMapToDistinctCodes, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        constexpr std::array syms {
            XKB_KEY_Shift_L, XKB_KEY_Shift_R, XKB_KEY_Control_L, XKB_KEY_Control_R,
            XKB_KEY_Alt_L, XKB_KEY_Alt_R, XKB_KEY_Super_L, XKB_KEY_Super_R
        };

        std::vector<IO::Keys> mapped;
        for (const auto sym : syms) {
            const IO::Keys key = Core::from_xkb_keysym(sym);
            EXPECT_NE(key, IO::Keys::Unknown);
            mapped.push_back(key);
        }

        for (size_t i = 0; i < mapped.size(); ++i)
            for (size_t j = i + 1; j < mapped.size(); ++j)
                EXPECT_NE(mapped[i], mapped[j]);
    }

    MAYAFLUX_TEST_WITH(TEST, WaylandKeyMappingTest, UnmappedKeysymsReportUnknownAndInvalid, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        constexpr std::array unmapped {
            XKB_KEY_eacute, XKB_KEY_Hyper_L, XKB_KEY_ISO_Left_Tab, XKB_KEY_Multi_key
        };

        for (const auto sym : unmapped) {
            EXPECT_EQ(Core::from_xkb_keysym(sym), IO::Keys::Unknown) << sym;
            EXPECT_FALSE(Core::is_valid_xkb_keysym(sym)) << sym;
        }

        EXPECT_FALSE(Core::is_valid_xkb_keysym(XKB_KEY_NoSymbol));
        EXPECT_EQ(Core::from_xkb_keysym(XKB_KEY_NoSymbol), IO::Keys::Unknown);
    }

    MAYAFLUX_TEST_WITH(TEST, WaylandKeyMappingTest, ValidKeysymsAreReportedValid, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        EXPECT_TRUE(Core::is_valid_xkb_keysym(XKB_KEY_a));
        EXPECT_TRUE(Core::is_valid_xkb_keysym(XKB_KEY_Escape));
        EXPECT_TRUE(Core::is_valid_xkb_keysym(XKB_KEY_F13));
        EXPECT_TRUE(Core::is_valid_xkb_keysym(XKB_KEY_KP_Enter));
    }

    MAYAFLUX_TEST_WITH(TEST, WaylandKeyMappingTest, UnmappedKeysConvertToNoSymbol, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        EXPECT_EQ(Core::to_xkb_keysym(IO::Keys::Unknown), static_cast<xkb_keysym_t>(XKB_KEY_NoSymbol));
    }

    struct ScancodeCase {
        const char* name;
        uint32_t scancode;
        IO::Keys key;
    };

    class WaylandEvdevScancodeTest : public ::testing::TestWithParam<ScancodeCase> { };

    MAYAFLUX_TEST_WITH(TEST_P, WaylandEvdevScancodeTest, KeypadScancodeMapsToPhysicalKey, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        const auto& param = GetParam();
        EXPECT_EQ(Core::from_evdev_scancode(param.scancode), param.key);
    }

    INSTANTIATE_TEST_SUITE_P(
        WaylandKeyMapping,
        WaylandEvdevScancodeTest,
        ::testing::Values(
            ScancodeCase { "KP7", 71, IO::Keys::KP7 },
            ScancodeCase { "KP8", 72, IO::Keys::KP8 },
            ScancodeCase { "KP9", 73, IO::Keys::KP9 },
            ScancodeCase { "KP4", 75, IO::Keys::KP4 },
            ScancodeCase { "KP5", 76, IO::Keys::KP5 },
            ScancodeCase { "KP6", 77, IO::Keys::KP6 },
            ScancodeCase { "KP1", 79, IO::Keys::KP1 },
            ScancodeCase { "KP2", 80, IO::Keys::KP2 },
            ScancodeCase { "KP3", 81, IO::Keys::KP3 },
            ScancodeCase { "KP0", 82, IO::Keys::KP0 },
            ScancodeCase { "KPDecimal", 83, IO::Keys::KPDecimal },
            ScancodeCase { "KPDivide", 98, IO::Keys::KPDivide },
            ScancodeCase { "KPMultiply", 55, IO::Keys::KPMultiply },
            ScancodeCase { "KPSubtract", 74, IO::Keys::KPSubtract },
            ScancodeCase { "KPAdd", 78, IO::Keys::KPAdd },
            ScancodeCase { "KPEnter", 96, IO::Keys::KPEnter },
            ScancodeCase { "KPEqual", 117, IO::Keys::KPEqual },
            ScancodeCase { "LetterAIsNotHandled", 30, IO::Keys::Unknown },
            ScancodeCase { "ZeroIsNotHandled", 0, IO::Keys::Unknown }),
        [](const ::testing::TestParamInfo<ScancodeCase>& info) { return std::string(info.param.name); });

} // namespace
} // namespace MayaFlux::Test

#endif
