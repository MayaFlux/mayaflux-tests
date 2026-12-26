#pragma once

#include "gtest/gtest.h"

#include "../support/scoped_working_dir.hpp"

namespace MayaFlux::Test {

class FileContractFixture : public ::testing::Test {
protected:
    [[nodiscard]] std::filesystem::path root() const
    {
        return std::filesystem::current_path();
    }

    /** @brief Polls @p done until it answers true or ten seconds pass. */
    template <typename Done>
    static bool eventually(Done&& done)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!done()) {
            if (std::chrono::steady_clock::now() > deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return true;
    }

    void write(const std::filesystem::path& relative, const std::string& content = "data") const
    {
        m_files.write(relative, content);
    }

private:
    ScopedWorkingDir m_files;
};

}
