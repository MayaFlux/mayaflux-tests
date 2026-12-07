#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/scoped_working_dir.hpp"
#include "MayaFlux/Transitive/Platform/HostEnvironment.hpp"

#include <fstream>

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    namespace fs = std::filesystem;
    using MayaFlux::Platform::SystemConfig;

    class BesideExecutable : public ::testing::Test {
    protected:
        void SetUp() override
        {
            const auto directory = SystemConfig::executable_directory();
            if (directory.empty() || !fs::is_directory(directory)) {
                GTEST_SKIP() << "the executable's directory cannot be found";
            }
            m_candidate = directory / MayaFlux::Platform::interpreter_pch_name;
            if (fs::exists(m_candidate)) {
                GTEST_SKIP() << "a file of that name already sits beside the test executable";
            }
            std::error_code error;
            fs::create_directory(m_candidate, error);
            if (error) {
                GTEST_SKIP() << "the executable's directory is not writable";
            }
            fs::remove(m_candidate, error);
            m_owned = true;
        }

        void TearDown() override
        {
            if (m_owned) {
                std::error_code error;
                fs::remove_all(m_candidate, error);
            }
        }

        [[nodiscard]] const fs::path& candidate() const { return m_candidate; }

        void make_file() const { std::ofstream(m_candidate, std::ios::binary) << "precompiled"; }

    private:
        fs::path m_candidate;
        bool m_owned { false };
    };

    TEST_F(BesideExecutable, ExecutableDirectoryIsAbsoluteAndIgnoresTheWorkingDirectory)
    {
        const auto before = SystemConfig::executable_directory();
        ASSERT_FALSE(before.empty());
        EXPECT_TRUE(before.is_absolute());

        const ScopedWorkingDir elsewhere;
        EXPECT_EQ(SystemConfig::executable_directory(), before);
    }

    TEST_F(BesideExecutable, NothingBuiltFindsNothing)
    {
        EXPECT_FALSE(SystemConfig::find_interpreter_pch().has_value());
    }

    TEST_F(BesideExecutable, ADirectoryOfThatNameIsNotAHeader)
    {
        fs::create_directory(candidate());
        EXPECT_FALSE(SystemConfig::find_interpreter_pch().has_value());
    }

    TEST_F(BesideExecutable, AFileOfThatNameIsFound)
    {
        make_file();
        const auto found = SystemConfig::find_interpreter_pch();
        ASSERT_TRUE(found.has_value());
        EXPECT_EQ(*found, candidate());
    }

    TEST_F(BesideExecutable, TheFileIsOnlyFoundWhileItExists)
    {
        make_file();
        ASSERT_TRUE(SystemConfig::find_interpreter_pch().has_value());
        fs::remove(candidate());
        EXPECT_FALSE(SystemConfig::find_interpreter_pch().has_value());
    }

}
}
