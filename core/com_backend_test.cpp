#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#if defined(MAYAFLUX_PLATFORM_WINDOWS)

#include <chrono>
#include <condition_variable>
#include <expected>

#include <windows.h>

#include "MayaFlux/Core/Backends/System/COMBackend.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::desktop_dialog, ::MayaFlux::Test::Meta::Capability::display>() }))

namespace MayaFlux::Test {
namespace {

    using namespace std::chrono_literals;

    class DialogOutcome {
    public:
        void set(Core::FileDialogResult result)
        {
            {
                std::lock_guard lock(m_mutex);
                ++m_calls;
                m_result = std::move(result);
            }
            m_changed.notify_all();
        }

        bool wait(std::chrono::milliseconds timeout)
        {
            std::unique_lock lock(m_mutex);
            return m_changed.wait_for(lock, timeout, [&] { return m_calls > 0; });
        }

        [[nodiscard]] int calls() const
        {
            std::lock_guard lock(m_mutex);
            return m_calls;
        }

        [[nodiscard]] Core::FileDialogResult result() const
        {
            std::lock_guard lock(m_mutex);
            return m_result.value_or(std::unexpected(Core::SystemDialogError::NotSupported));
        }

    private:
        mutable std::mutex m_mutex;
        std::condition_variable m_changed;
        std::optional<Core::FileDialogResult> m_result;
        int m_calls { 0 };
    };

    Core::FileDialogCallback record_into(const std::shared_ptr<DialogOutcome>& outcome)
    {
        return [outcome](Core::FileDialogResult result) { outcome->set(std::move(result)); };
    }

    BOOL CALLBACK find_dialog(HWND hwnd, LPARAM out)
    {
        DWORD process = 0;
        GetWindowThreadProcessId(hwnd, &process);
        if (process != GetCurrentProcessId() || !IsWindowVisible(hwnd))
            return TRUE;

        wchar_t name[32] {};
        GetClassNameW(hwnd, name, 32);
        if (std::wstring(name) != L"#32770")
            return TRUE;

        *reinterpret_cast<HWND*>(out) = hwnd;
        return FALSE;
    }

    HWND wait_for_dialog(const DialogOutcome& outcome, std::chrono::milliseconds timeout = 5s)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            if (outcome.calls() > 0)
                return nullptr;
            HWND dialog = nullptr;
            EnumWindows(find_dialog, reinterpret_cast<LPARAM>(&dialog));
            if (dialog)
                return dialog;
            std::this_thread::sleep_for(10ms);
        }
        return nullptr;
    }

    Core::FilesDialogCallback record_first_into(const std::shared_ptr<DialogOutcome>& outcome)
    {
        return [outcome](Core::FilesDialogResult result) {
            if (result) {
                outcome->set(result->front());
            } else {
                outcome->set(std::unexpected(result.error()));
            }
        };
    }

    enum class Dialog : uint8_t {
        Open,
        Save,
        Files,
        Folder,
    };

    struct DialogKind {
        const char* name;
        Dialog dialog;
    };

    void present(Core::COMBackend& backend, const DialogKind& kind,
        const std::shared_ptr<DialogOutcome>& outcome, std::filesystem::path start_dir = {})
    {
        std::vector<Core::SystemFileFilter> filters { { "Audio", { "wav", "flac" } }, { "All", { "*" } } };
        switch (kind.dialog) {
        case Dialog::Open:
            backend.open_file(record_into(outcome), filters, std::move(start_dir));
            break;
        case Dialog::Save:
            backend.save_file(record_into(outcome), "take.wav", filters, std::move(start_dir));
            break;
        case Dialog::Files:
            backend.open_files(record_first_into(outcome), filters, std::move(start_dir));
            break;
        case Dialog::Folder:
            backend.open_folder(record_into(outcome), std::move(start_dir));
            break;
        }
    }

    class ComDialogTest : public ::testing::TestWithParam<DialogKind> { };

    const auto k_kind_name = [](const ::testing::TestParamInfo<DialogKind>& info) {
        return std::string(info.param.name);
    };

    const auto k_kinds = ::testing::Values(DialogKind { "Open", Dialog::Open }, DialogKind { "Save", Dialog::Save },
        DialogKind { "Files", Dialog::Files }, DialogKind { "Folder", Dialog::Folder });

    TEST(ComBackendTest, InitializeAndShutdownAreIdempotent)
    {
        Core::COMBackend backend;
        EXPECT_FALSE(backend.is_initialized());

        EXPECT_TRUE(backend.initialize());
        EXPECT_TRUE(backend.is_initialized());
        EXPECT_TRUE(backend.initialize());
        EXPECT_TRUE(backend.is_initialized());

        backend.shutdown();
        EXPECT_FALSE(backend.is_initialized());
        backend.shutdown();
        EXPECT_FALSE(backend.is_initialized());

        EXPECT_TRUE(backend.initialize());
        EXPECT_TRUE(backend.is_initialized());
        backend.shutdown();
    }

    TEST(ComBackendTest, KeepingAwakeIsTakenOnlyWhileInitialized)
    {
        Core::COMBackend backend;
        EXPECT_FALSE(backend.keep_awake("Too early"));
        ASSERT_TRUE(backend.initialize());
        EXPECT_TRUE(backend.keep_awake("Recording a take"));
        EXPECT_TRUE(backend.keep_awake("Recording a take"));
        backend.allow_sleep();
        backend.allow_sleep();
        EXPECT_TRUE(backend.keep_awake("Again"));
        backend.shutdown();
        EXPECT_FALSE(backend.keep_awake("Too late"));
    }

    MAYAFLUX_TEST_WITH(TEST_P, ComDialogTest, UninitializedBackendReportsBackendErrorSynchronously, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        Core::COMBackend backend;
        auto outcome = std::make_shared<DialogOutcome>();

        present(backend, GetParam(), outcome);

        EXPECT_EQ(outcome->calls(), 1);
        const auto result = outcome->result();
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), Core::SystemDialogError::BackendError);
    }

    TEST_P(ComDialogTest, ShutdownBackendReportsBackendErrorSynchronously)
    {
        Core::COMBackend backend;
        ASSERT_TRUE(backend.initialize());
        backend.shutdown();
        auto outcome = std::make_shared<DialogOutcome>();

        present(backend, GetParam(), outcome);

        EXPECT_EQ(outcome->calls(), 1);
        const auto result = outcome->result();
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), Core::SystemDialogError::BackendError);
    }

    TEST_P(ComDialogTest, ClosingDialogDeliversCancelledExactlyOnce)
    {
        Core::COMBackend backend;
        ASSERT_TRUE(backend.initialize());
        auto outcome = std::make_shared<DialogOutcome>();

        present(backend, GetParam(), outcome);
        EXPECT_EQ(outcome->calls(), 0);

        const HWND dialog = wait_for_dialog(*outcome);
        if (!dialog && outcome->calls() == 0)
            GTEST_SKIP() << "No file dialog appeared in this session";
        if (!dialog)
            GTEST_SKIP() << "Shell file dialog could not be created in this session";

        PostMessageW(dialog, WM_CLOSE, 0, 0);
        ASSERT_TRUE(outcome->wait(5s));
        std::this_thread::sleep_for(50ms);

        EXPECT_EQ(outcome->calls(), 1);
        const auto result = outcome->result();
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), Core::SystemDialogError::Cancelled);
        backend.shutdown();
    }

    TEST_P(ComDialogTest, UnresolvableStartDirectoryStillOpensDialog)
    {
        Core::COMBackend backend;
        ASSERT_TRUE(backend.initialize());
        auto outcome = std::make_shared<DialogOutcome>();

        present(backend, GetParam(), outcome, "Z:\\mayaflux\\no\\such\\directory");

        const HWND dialog = wait_for_dialog(*outcome);
        if (!dialog && outcome->calls() == 0)
            GTEST_SKIP() << "No file dialog appeared in this session";
        if (!dialog)
            GTEST_SKIP() << "Shell file dialog could not be created in this session";

        PostMessageW(dialog, WM_CLOSE, 0, 0);
        ASSERT_TRUE(outcome->wait(5s));

        const auto result = outcome->result();
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), Core::SystemDialogError::Cancelled);
        backend.shutdown();
    }

    MAYAFLUX_TEST_WITH(TEST, ComBackendTest, AMessageWindowsHasNoSourceForIsRefusedAndClaimsNothing, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        Core::COMBackend first;
        Core::COMBackend second;
        for (const auto message : { Core::SystemMessage::USER1, Core::SystemMessage::USER2, Core::SystemMessage::RESUMED }) {
            EXPECT_FALSE(first.watch(message, [] { }));
            EXPECT_FALSE(second.watch(message, [] { }));
        }
        EXPECT_TRUE(first.watch(Core::SystemMessage::QUIT, [] { }));
        EXPECT_FALSE(second.watch(Core::SystemMessage::QUIT, [] { }));
        first.unwatch(Core::SystemMessage::QUIT);
        EXPECT_TRUE(second.watch(Core::SystemMessage::QUIT, [] { }));
    }

    HWND own_session_window()
    {
        HWND found = nullptr;
        while ((found = FindWindowExW(nullptr, found, L"MayaFluxSessionWindow", nullptr)) != nullptr) {
            DWORD owner = 0;
            GetWindowThreadProcessId(found, &owner);
            if (owner == GetCurrentProcessId()) {
                return found;
            }
        }
        return nullptr;
    }

    std::optional<DWORD_PTR> send_to(HWND window, UINT message, WPARAM wparam)
    {
        DWORD_PTR answer = 0;
        if (!SendMessageTimeoutW(window, message, wparam, 0, SMTO_ABORTIFHUNG, 2000, &answer)) {
            return std::nullopt;
        }
        return answer;
    }

    MAYAFLUX_TEST_WITH(TEST, ComSessionTest, TheEndSessionQueryIsAnsweredYesAndACancelledEndIsNotAQuit, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        Core::COMBackend backend;
        const auto heard = std::make_shared<std::atomic<int>>(0);
        ASSERT_TRUE(backend.watch(Core::SystemMessage::QUIT, [heard] { heard->fetch_add(1); }));
        const HWND window = own_session_window();
        ASSERT_NE(window, nullptr);

        EXPECT_EQ(send_to(window, WM_QUERYENDSESSION, 0), std::optional<DWORD_PTR>(TRUE));
        EXPECT_TRUE(send_to(window, WM_ENDSESSION, FALSE).has_value());
        EXPECT_EQ(heard->load(), 0);

        backend.unwatch(Core::SystemMessage::QUIT);
        EXPECT_EQ(send_to(window, WM_QUERYENDSESSION, 0), std::optional<DWORD_PTR>(TRUE));
        EXPECT_TRUE(send_to(window, WM_ENDSESSION, TRUE).has_value()) << "an end nobody hears must not be held";
        EXPECT_EQ(heard->load(), 0);
    }

    MAYAFLUX_TEST_WITH(TEST, ComSessionDeathTest, ASessionEndReportsQuitAndPassingItOnEndsTheProcess, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(
            {
                Core::COMBackend backend;
                const auto heard = std::make_shared<std::atomic<int>>(0);
                static_cast<void>(backend.watch(Core::SystemMessage::QUIT, [heard] { heard->fetch_add(1); }));
                SendNotifyMessageW(own_session_window(), WM_ENDSESSION, TRUE, 0);
                for (int round = 0; round < 200 && heard->load() == 0; ++round) {
                    Sleep(10);
                }
                if (heard->load() == 0) {
                    std::_Exit(1);
                }
                backend.pass_on(Core::SystemMessage::QUIT);
                std::_Exit(2);
            },
            ::testing::ExitedWithCode(static_cast<int>(STATUS_CONTROL_C_EXIT)), "");
    }

    INSTANTIATE_TEST_SUITE_P(ComBackend, ComDialogTest, k_kinds, k_kind_name);

}
}

#endif
