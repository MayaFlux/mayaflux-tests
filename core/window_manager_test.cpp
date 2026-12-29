#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#if defined(MAYAFLUX_PLATFORM_LINUX) && defined(WAYLAND_BACKEND)


#include "../support/wayland_test_support.hpp"

#include "MayaFlux/Core/Windowing/WindowManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display>() }))

namespace MayaFlux::Test {
namespace {

    Core::WindowCreateInfo window_info(const std::string& title, bool processing = true)
    {
        Core::WindowCreateInfo info;
        info.title = title;
        info.width = 320;
        info.height = 240;
        info.register_for_processing = processing;
        return info;
    }

    bool contains(const std::vector<std::shared_ptr<Core::Window>>& windows,
        const std::shared_ptr<Core::Window>& window)
    {
        return std::ranges::find(windows, window) != windows.end();
    }

    // ------------------------------------------------------------------
    // Creation and lookup
    // ------------------------------------------------------------------

    TEST(WindowManagerTest, CreateWindowRegistersWindowForLookup)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };

        auto window = manager.create_window(window_info("Alpha"));

        ASSERT_NE(window, nullptr);
        EXPECT_EQ(manager.window_count(), 1U);
        EXPECT_EQ(manager.find_window("Alpha"), window);
        EXPECT_EQ(manager.get_window(0), window);
        EXPECT_EQ(manager.get_windows().size(), 1U);
        EXPECT_NE(window->get_native_handle(), nullptr);
    }

    TEST(WindowManagerTest, DuplicateTitleReturnsNullAndKeepsFirstWindow)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };

        auto first = manager.create_window(window_info("Alpha"));
        ASSERT_NE(first, nullptr);

        EXPECT_EQ(manager.create_window(window_info("Alpha")), nullptr);
        EXPECT_EQ(manager.window_count(), 1U);
        EXPECT_EQ(manager.find_window("Alpha"), first);
    }

    TEST(WindowManagerTest, LookupMissesReturnNull)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };
        auto window = manager.create_window(window_info("Alpha"));
        ASSERT_NE(window, nullptr);

        EXPECT_EQ(manager.find_window("Missing"), nullptr);
        EXPECT_EQ(manager.get_window(1), nullptr);
        EXPECT_EQ(manager.get_window(100), nullptr);
    }

    TEST(WindowManagerTest, WindowsAreReturnedInCreationOrder)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };

        auto first = manager.create_window(window_info("First"));
        auto second = manager.create_window(window_info("Second"));
        ASSERT_NE(first, nullptr);
        ASSERT_NE(second, nullptr);

        EXPECT_EQ(manager.get_window(0), first);
        EXPECT_EQ(manager.get_window(1), second);
        EXPECT_EQ(manager.get_windows(), (std::vector<std::shared_ptr<Core::Window>> { first, second }));
    }

    TEST(WindowManagerTest, ProcessingRegistrationFollowsCreateInfo)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };

        auto processed = manager.create_window(window_info("Processed", true));
        auto passive = manager.create_window(window_info("Passive", false));
        ASSERT_NE(processed, nullptr);
        ASSERT_NE(passive, nullptr);

        const auto processing = manager.get_processing_windows();
        EXPECT_EQ(manager.window_count(), 2U);
        EXPECT_TRUE(contains(processing, processed));
        EXPECT_FALSE(contains(processing, passive));
    }

    TEST(WindowManagerTest, UnsupportedBackendCreatesNothing)
    {
        Core::GlobalGraphicsConfig config;
        config.windowing_backend = Core::GlobalGraphicsConfig::WindowingBackend::NONE;
        Core::WindowManager manager { config };

        EXPECT_EQ(manager.create_window(window_info("Alpha")), nullptr);
        EXPECT_EQ(manager.window_count(), 0U);
        EXPECT_EQ(manager.find_window("Alpha"), nullptr);
    }

    TEST(WindowManagerTest, UnreachableCompositorCreatesNothing)
    {
        const ScopedEnv display("WAYLAND_DISPLAY", "mayaflux-test-no-such-socket");
        const ScopedEnv socket_fd("WAYLAND_SOCKET", nullptr);
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };

        EXPECT_EQ(manager.create_window(window_info("Alpha")), nullptr);
        EXPECT_EQ(manager.window_count(), 0U);
        EXPECT_EQ(manager.find_window("Alpha"), nullptr);
        EXPECT_TRUE(manager.get_processing_windows().empty());
    }

    TEST(WindowManagerTest, FailedCreationDoesNotReserveTitle)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };

        {
            const ScopedEnv display("WAYLAND_DISPLAY", "mayaflux-test-no-such-socket");
            const ScopedEnv socket_fd("WAYLAND_SOCKET", nullptr);
            ASSERT_EQ(manager.create_window(window_info("Alpha")), nullptr);
        }

        auto window = manager.create_window(window_info("Alpha"));
        ASSERT_NE(window, nullptr);
        EXPECT_EQ(manager.window_count(), 1U);
    }

    // ------------------------------------------------------------------
    // Destruction
    // ------------------------------------------------------------------

    TEST(WindowManagerTest, DestroyWindowUnregistersFromEveryView)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };
        auto window = manager.create_window(window_info("Alpha"));
        ASSERT_NE(window, nullptr);

        manager.destroy_window(window);

        EXPECT_EQ(manager.window_count(), 0U);
        EXPECT_EQ(manager.find_window("Alpha"), nullptr);
        EXPECT_EQ(manager.get_window(0), nullptr);
        EXPECT_FALSE(contains(manager.get_processing_windows(), window));
    }

    TEST(WindowManagerTest, DestroyWindowWithoutBackendCleanupKeepsNativeSurface)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };
        auto window = manager.create_window(window_info("Alpha"));
        ASSERT_NE(window, nullptr);

        manager.destroy_window(window);

        EXPECT_NE(window->get_native_handle(), nullptr);
    }

    TEST(WindowManagerTest, DestroyWindowWithBackendCleanupReleasesNativeSurface)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };
        auto window = manager.create_window(window_info("Alpha"));
        ASSERT_NE(window, nullptr);

        manager.destroy_window(window, true);

        EXPECT_EQ(manager.window_count(), 0U);
        EXPECT_EQ(window->get_native_handle(), nullptr);
    }

    TEST(WindowManagerTest, DestroyWindowAfterTerminateStillReleasesNativeSurface)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };
        auto window = manager.create_window(window_info("Alpha"));
        ASSERT_NE(window, nullptr);

        manager.set_terminate();
        manager.destroy_window(window, true);

        EXPECT_EQ(manager.window_count(), 0U);
        EXPECT_EQ(window->get_native_handle(), nullptr);
    }

    TEST(WindowManagerTest, DestroyWindowIgnoresNull)
    {
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };

        EXPECT_NO_THROW(manager.destroy_window(nullptr));
        EXPECT_NO_THROW(manager.destroy_window(nullptr, true));
        EXPECT_EQ(manager.window_count(), 0U);
    }

    TEST(WindowManagerTest, DestroyByTitleRemovesOnlyThatWindow)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };
        auto first = manager.create_window(window_info("First"));
        auto second = manager.create_window(window_info("Second"));
        ASSERT_NE(first, nullptr);
        ASSERT_NE(second, nullptr);

        EXPECT_TRUE(manager.destroy_window_by_title("First"));
        EXPECT_FALSE(manager.destroy_window_by_title("First"));
        EXPECT_FALSE(manager.destroy_window_by_title("Missing"));

        EXPECT_EQ(manager.window_count(), 1U);
        EXPECT_EQ(manager.find_window("First"), nullptr);
        EXPECT_EQ(manager.find_window("Second"), second);
    }

    TEST(WindowManagerTest, DestroyedTitleCanBeReused)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };
        auto first = manager.create_window(window_info("Alpha"));
        ASSERT_NE(first, nullptr);

        manager.destroy_window(first);
        auto second = manager.create_window(window_info("Alpha"));

        ASSERT_NE(second, nullptr);
        EXPECT_NE(second, first);
        EXPECT_EQ(manager.find_window("Alpha"), second);
    }

    TEST(WindowManagerTest, AClosingWindowGivesUpItsTitleAndTakesNoOtherWithIt)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };
        auto first = manager.create_window(window_info("Alpha"));
        ASSERT_NE(first, nullptr);
        EXPECT_EQ(manager.create_window(window_info("Alpha")), nullptr);

        first->request_close();
        auto second = manager.create_window(window_info("Alpha"));
        ASSERT_NE(second, nullptr);
        EXPECT_EQ(manager.find_window("Alpha"), second);

        EXPECT_EQ(manager.destroy_closed_windows(), 1U);
        EXPECT_EQ(manager.find_window("Alpha"), second);
        EXPECT_EQ(manager.window_count(), 1U);
    }

    TEST(WindowManagerTest, FreshWindowsAreNotClosedAndCloseSweepDestroysNothing)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };
        auto window = manager.create_window(window_info("Alpha"));
        ASSERT_NE(window, nullptr);

        EXPECT_FALSE(manager.any_window_should_close());
        EXPECT_EQ(manager.destroy_closed_windows(), 0U);
        EXPECT_EQ(manager.window_count(), 1U);
    }

    TEST(WindowManagerTest, DestructionReleasesManagedWindows)
    {
        REQUIRE_COMPOSITOR();
        std::weak_ptr<Core::Window> weak;
        {
            Core::WindowManager manager { Core::GlobalGraphicsConfig {} };
            weak = manager.create_window(window_info("Alpha"));
            ASSERT_FALSE(weak.expired());
        }

        EXPECT_TRUE(weak.expired());
    }

    // ------------------------------------------------------------------
    // Processing
    // ------------------------------------------------------------------

    TEST(WindowManagerTest, ProcessReportsWhetherWindowsRemain)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };

        EXPECT_FALSE(manager.process());

        auto window = manager.create_window(window_info("Alpha"));
        ASSERT_NE(window, nullptr);
        EXPECT_TRUE(manager.process());
        EXPECT_FALSE(window->should_close());

        manager.destroy_window(window);
        EXPECT_FALSE(manager.process());
    }

    TEST(WindowManagerTest, WindowsOpenedWhilePollingArePolledInTheSamePass)
    {
        REQUIRE_COMPOSITOR();
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };

        auto first = manager.create_window(window_info("First"));
        auto second = manager.create_window(window_info("Second"));
        ASSERT_NE(first, nullptr);
        ASSERT_NE(second, nullptr);

        // A clipboard read finishes inside the window's poll(), like an event
        // handler does. Opening windows there grows the processing list while
        // process() is walking it.
        int pass = 0;
        int opened_in = 0;
        std::vector<std::shared_ptr<Core::Window>> opened;
        std::vector<int> polled_in;

        first->request_clipboard_text([&](std::optional<std::string>) {
            opened_in = pass;
            for (int i = 0; i < 3; ++i) {
                auto window = manager.create_window(window_info("Opened " + std::to_string(i)));
                ASSERT_NE(window, nullptr);
                window->request_clipboard_text([&](std::optional<std::string>) { polled_in.push_back(pass); });
                opened.push_back(std::move(window));
            }
        });

        while (opened_in == 0 && pass < 200) {
            ++pass;
            manager.process();
        }

        ASSERT_NE(opened_in, 0) << "the first window's clipboard read never finished";
        ASSERT_EQ(opened.size(), 3U);
        EXPECT_EQ(manager.window_count(), 5U);
        EXPECT_EQ(manager.get_processing_windows().size(), 5U);
        EXPECT_EQ(polled_in, std::vector<int>(3, opened_in));
    }

    TEST(WindowManagerTest, ProcessRunsFrameHookEachCallUntilUnregistered)
    {
        Core::WindowManager manager { Core::GlobalGraphicsConfig {} };
        int calls = 0;

        manager.register_frame_hook("counter", [&calls] { ++calls; });
        manager.process();
        manager.process();
        EXPECT_EQ(calls, 2);

        manager.unregister_frame_hook("counter");
        manager.process();
        EXPECT_EQ(calls, 2);
    }

} // namespace
} // namespace MayaFlux::Test

#endif
