#include "file_contract_fixture.hpp"
#include "../support/test_metadata.hpp"

#include "MayaFlux/IO/FileWriter.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    struct WriterPathCase {
        const char* input;
        const char* expected;
    };

    class FileWriterPathTest
        : public FileContractFixture
        , public ::testing::WithParamInterface<WriterPathCase> {
    };

    TEST_P(FileWriterPathTest, BareNamesUseTheSuppliedOutputDirectory)
    {
        const auto& param = GetParam();
        const auto output = root() / "output";

        EXPECT_EQ(IO::resolve_write_path(param.input, output.string()),
            (output / param.expected).string());
    }

    INSTANTIATE_TEST_SUITE_P(
        Names,
        FileWriterPathTest,
        ::testing::Values(
            WriterPathCase { "notes.txt", "notes.txt" },
            WriterPathCase { "image.png", "image.png" }));

    TEST_F(FileContractFixture, AbsoluteWriterPathIsUnchanged)
    {
        const auto path = root() / "output" / "notes.txt";

        EXPECT_EQ(std::filesystem::path(IO::resolve_write_path(path.string())), path);
    }

    class ProjectRootScope {
    public:
        explicit ProjectRootScope(const std::filesystem::path& root)
            : m_previous(Config::project_root())
        {
            Config::set_project_root(root.string());
        }

        ProjectRootScope(const ProjectRootScope&) = delete;
        ProjectRootScope& operator=(const ProjectRootScope&) = delete;
        ProjectRootScope(ProjectRootScope&&) = delete;
        ProjectRootScope& operator=(ProjectRootScope&&) = delete;

        ~ProjectRootScope() { Config::set_project_root(m_previous); }

    private:
        std::string m_previous;
    };

    TEST_F(FileContractFixture, AProjectRootTheUserSetIsKeptBeforeItExists)
    {
        const auto project = root() / "not" / "made" / "yet";
        const ProjectRootScope scope(project);

        EXPECT_EQ(std::filesystem::path(IO::resolve_write_path("takes/probe.mp4")),
            project / "takes" / "probe.mp4");
    }

    TEST_F(FileContractFixture, ARelativePathUnderAnExistingProjectRootStaysUnderIt)
    {
        const auto project = root() / "project";
        std::filesystem::create_directories(project);
        const ProjectRootScope scope(project);

        EXPECT_EQ(std::filesystem::path(IO::resolve_write_path("takes/probe.mp4")),
            project / "takes" / "probe.mp4");
    }

    struct SequenceCase {
        const char* pattern;
        uint64_t frame;
        const char* expected;
    };

    class FileWriterSequenceTest : public FileContractFixture,
                                   public ::testing::WithParamInterface<SequenceCase> { };

    TEST_P(FileWriterSequenceTest, FormatsTheFrameInTheOutputName)
    {
        const auto& param = GetParam();
        const auto resolved = IO::resolve_sequence_path(param.pattern, param.frame);

        EXPECT_EQ(std::filesystem::path(resolved).filename(), param.expected);
    }

    INSTANTIATE_TEST_SUITE_P(
        Frames,
        FileWriterSequenceTest,
        ::testing::Values(
            SequenceCase { "smoke.{:04}.vdb", 7, "smoke.0007.vdb" },
            SequenceCase { "smoke.{:04}.vdb", 42, "smoke.0042.vdb" },
            SequenceCase { "frame.{}.png", 12, "frame.12.png" }));

    TEST_F(FileContractFixture, SequencePathRejectsMultipleReplacementFields)
    {
        EXPECT_THROW(IO::resolve_sequence_path("frame.{}.{}.png", 7), std::format_error);
    }

}
}
