#pragma once

#include "gtest/gtest.h"

#include "log_capture.hpp"

namespace MayaFlux::Test {

/**
 * @brief Runs @p body on @p count threads released together, then joins them.
 *
 * Each thread spins until all are started, so the bodies overlap as much as
 * the scheduler allows.
 *
 * @param count Number of threads.
 * @param body  Called once per thread with its index.
 */
inline void run_threads_together(size_t count, const std::function<void(size_t)>& body)
{
    std::atomic<size_t> ready { 0 };
    std::atomic<bool> go { false };
    std::vector<std::thread> threads;
    threads.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        threads.emplace_back([&ready, &go, &body, i] {
            ++ready;
            while (!go.load()) {
                std::this_thread::yield();
            }
            body(i);
        });
    }
    while (ready.load() < count) {
        std::this_thread::yield();
    }
    go.store(true);
    for (auto& thread : threads) {
        thread.join();
    }
}

/**
 * @brief Validation layer messages logged since the last LogCapture::clear().
 *
 * Needs LogCapture::install() first. Empty when the layer is not loaded, so it
 * proves nothing on a machine without it.
 */
inline std::vector<std::string> validation_messages()
{
    std::vector<std::string> found;
    for (auto& message : LogCapture::messages()) {
        if (message.find("Validation layer") != std::string::npos) {
            found.push_back(std::move(message));
        }
    }
    return found;
}

/** @brief Fails the running test once per validation layer message since the last LogCapture::clear(). */
inline void expect_no_validation_messages()
{
    for (const auto& message : validation_messages()) {
        ADD_FAILURE() << message;
    }
}

}
