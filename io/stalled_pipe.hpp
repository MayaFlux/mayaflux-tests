#pragma once

#if !defined(_WIN32)

#include <fcntl.h>
#include <poll.h>
#include <csignal>
#include <sys/stat.h>
#include <unistd.h>

namespace MayaFlux::Test {

/**
 * @brief A named pipe a writer can open but that takes nothing until released.
 *
 * Stands in for an encoder that cannot finish, since the writer blocks once the
 * pipe is full. A writer opening it waits for the reader, so a late reader
 * stands in for a file that is slow to open. Reading gives up after half a
 * minute, so a writer that never closes its file fails the test instead of
 * hanging it.
 */
class StalledPipe {
public:
    explicit StalledPipe(const std::filesystem::path& path, std::chrono::milliseconds reader_arrives = {})
    {
        std::signal(SIGPIPE, SIG_IGN);
        if (::mkfifo(path.c_str(), 0600) != 0) {
            return;
        }
        if (reader_arrives.count() == 0) {
            m_fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
            if (m_fd < 0) {
                return;
            }
        }
        m_ready = true;
        m_reader = std::thread([this, name = path.string(), reader_arrives] {
            if (reader_arrives.count() != 0) {
                std::this_thread::sleep_for(reader_arrives);
                m_fd = ::open(name.c_str(), O_RDONLY | O_NONBLOCK);
            }
            read_to_end();
        });
    }

    ~StalledPipe()
    {
        m_abandoned.store(true);
        join();
        if (m_fd >= 0) {
            ::close(m_fd);
        }
    }

    StalledPipe(const StalledPipe&) = delete;
    StalledPipe& operator=(const StalledPipe&) = delete;
    StalledPipe(StalledPipe&&) = delete;
    StalledPipe& operator=(StalledPipe&&) = delete;

    [[nodiscard]] bool is_ready() const { return m_ready; }

    void release_after(std::chrono::milliseconds delay)
    {
        m_delay = delay;
        m_released.store(true);
    }

    void join()
    {
        if (m_reader.joinable()) {
            m_reader.join();
        }
    }

    /** @brief True once the writer has closed its end. Valid after join(). */
    [[nodiscard]] bool ended() const { return m_ended; }

    /** @brief Bytes the writer delivered. Valid after join(). */
    [[nodiscard]] size_t bytes() const { return m_bytes; }

private:
    void read_to_end()
    {
        while (!m_released.load()) {
            if (m_abandoned.load()) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::this_thread::sleep_for(m_delay);

        std::vector<uint8_t> chunk(1U << 16);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (std::chrono::steady_clock::now() < deadline) {
            pollfd waiting { .fd = m_fd, .events = POLLIN, .revents = 0 };
            if (::poll(&waiting, 1, 100) <= 0) {
                continue;
            }
            const auto got = ::read(m_fd, chunk.data(), chunk.size());
            if (got == 0) {
                m_ended = true;
                return;
            }
            if (got > 0) {
                m_bytes += static_cast<size_t>(got);
            }
        }
    }

    int m_fd { -1 };
    bool m_ready {};
    std::thread m_reader;
    std::atomic<bool> m_released { false };
    std::atomic<bool> m_abandoned { false };
    std::chrono::milliseconds m_delay {};
    size_t m_bytes {};
    bool m_ended {};
};

}

#endif
