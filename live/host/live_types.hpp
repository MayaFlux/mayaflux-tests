#pragma once

/**
 * @file live_types.hpp
 * @brief Types shared by the host and by live code, for the live matrix.
 */

#include <array>
#include <deque>
#include <list>
#include <set>

namespace hc {

struct Pod {
    int a;
    float b;
};

struct Base {
    virtual ~Base() = default;
    virtual std::string name() const { return "base"; }
};

struct Derived : Base {
    int extra = 7;
    std::string name() const override { return "derived"; }
};

struct alignas(64) Wide {
    double v[8];
};

enum class Colour : uint8_t {
    Red,
    Green
};

struct Bits {
    unsigned a : 3;
    unsigned b : 5;
};

union Number {
    float f;
    uint32_t u;
};

template <class T>
struct Box {
    T value;
    T twice() const { return value + value; }
};

struct HostState {
    int hits = 3;
    std::vector<int> seen;
};

struct LiveState {
    std::string text;
};

struct Thrower {
    void fire() const { throw std::runtime_error("host threw"); }
};

struct Counter {
    std::atomic<int> n { 0 };
    std::mutex m;
};

/** @brief Defined in the host executable only, not in this header. */
int host_only_function(int x);

/** @brief A thread local the host executable defines, starting at 17 on every thread. */
extern thread_local int host_thread_local;

/** @brief Reads host_thread_local on the calling thread, from inside the host executable. */
int host_thread_local_value();

} // namespace hc
