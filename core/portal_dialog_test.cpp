#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Portal/System/Dialog/Chooser.hpp"
#include "MayaFlux/Portal/System/System.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    namespace Dialog = Portal::System::Dialog;
    using Paths = std::vector<std::filesystem::path>;

    /** @brief Answers each open dialog at once with the start directory it was given. */
    class AnsweringBackend final : public Core::SystemBackend {
    public:
        [[nodiscard]] bool initialize() override { return true; }
        void shutdown() override { }
        [[nodiscard]] bool is_initialized() const override { return true; }
        bool watch(Core::SystemMessage, std::function<void()>) override { return false; }
        void unwatch(Core::SystemMessage) override { }
        void pass_on(Core::SystemMessage) override { }

        bool keep_awake(const std::string& reason) override
        {
            reasons.push_back(reason);
            return true;
        }

        void allow_sleep() override { ++allowed; }

        std::vector<std::string> reasons;
        int allowed { 0 };

        void open_file(Core::FileDialogCallback callback, std::vector<Core::SystemFileFilter>,
            std::filesystem::path start_dir) override
        {
            callback(start_dir);
        }

        void open_files(Core::FilesDialogCallback callback, std::vector<Core::SystemFileFilter> filters,
            std::filesystem::path start_dir) override
        {
            Paths chosen;
            for (const auto& filter : filters) {
                chosen.push_back(start_dir / filter.name);
            }
            if (chosen.empty()) {
                callback(std::unexpected(Core::SystemDialogError::Cancelled));
                return;
            }
            callback(std::move(chosen));
        }

        void open_folder(Core::FileDialogCallback callback, std::filesystem::path start_dir) override
        {
            callback(start_dir / "folder");
        }

        void save_file(Core::FileDialogCallback callback, std::string, std::vector<Core::SystemFileFilter>,
            std::filesystem::path start_dir) override
        {
            callback(start_dir);
        }
    };

    class PortalDialogTest : public ::testing::Test {
    protected:
        void SetUp() override { Portal::System::shutdown(); }
        void TearDown() override { Portal::System::shutdown(); }
    };

    TEST_F(PortalDialogTest, FolderAndFilesReachTheBackendAndComeBack)
    {
        ASSERT_TRUE(Portal::System::initialize(std::make_shared<AnsweringBackend>()));

        const auto folder = Dialog::open_folder<std::filesystem::path>(
            [](std::filesystem::path chosen) { return chosen; },
            [](Core::SystemDialogError) { ADD_FAILURE(); },
            "start");
        const auto files = Dialog::open_files<Paths>(
            [](Paths chosen) { return chosen; },
            [](Core::SystemDialogError) { ADD_FAILURE(); },
            { { "one", { "wav" } }, { "two", { "wav" } } }, "start");

        EXPECT_EQ(folder, std::filesystem::path("start") / "folder");
        EXPECT_EQ(files, (Paths { std::filesystem::path("start") / "one", std::filesystem::path("start") / "two" }));
    }

    TEST_F(PortalDialogTest, ACancelledSelectionReturnsNothingAndSaysWhy)
    {
        ASSERT_TRUE(Portal::System::initialize(std::make_shared<AnsweringBackend>()));
        std::optional<Core::SystemDialogError> said;

        const auto count = Dialog::open_files<size_t>(
            [](Paths chosen) { return chosen.size(); },
            [&said](Core::SystemDialogError error) { said = error; });

        EXPECT_EQ(count, 0U);
        EXPECT_EQ(said, Core::SystemDialogError::Cancelled);
    }

    TEST_F(PortalDialogTest, KeepingAwakeReachesTheBackendOnlyWhileInitialized)
    {
        const auto backend = std::make_shared<AnsweringBackend>();
        EXPECT_FALSE(Portal::System::keep_awake("Too early"));
        EXPECT_NO_THROW(Portal::System::allow_sleep());
        ASSERT_TRUE(Portal::System::initialize(backend));

        EXPECT_TRUE(Portal::System::keep_awake("Recording"));
        Portal::System::allow_sleep();

        EXPECT_EQ(backend->reasons, (std::vector<std::string> { "Recording" }));
        EXPECT_EQ(backend->allowed, 1);
    }

    TEST_F(PortalDialogTest, WithoutThePortalEveryNewDialogReportsBackendErrorAtOnce)
    {
        std::vector<Core::SystemDialogError> said;

        Dialog::open_files([&said](Dialog::ChooserFilesResult result) {
            ASSERT_FALSE(result.has_value());
            said.push_back(result.error());
        });
        Dialog::open_folder([&said](Dialog::ChooserResult result) {
            ASSERT_FALSE(result.has_value());
            said.push_back(result.error());
        });

        EXPECT_EQ(said, (std::vector { Core::SystemDialogError::BackendError, Core::SystemDialogError::BackendError }));
    }

} // namespace
} // namespace MayaFlux::Test
