#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kriya/Awaiters/NetworkAwaiter.hpp"
#include "MayaFlux/Vruta/NetworkSource.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    Core::NetworkMessage numbered_message(uint64_t n)
    {
        return {
            .endpoint_id = n,
            .data = std::vector<uint8_t>(1 + n % 64, static_cast<uint8_t>(n)),
            .sender_address = "sender-with-a-long-enough-address-to-allocate-" + std::to_string(n),
        };
    }

    bool same_message(const Core::NetworkMessage& a, const Core::NetworkMessage& b)
    {
        return a.endpoint_id == b.endpoint_id && a.data == b.data && a.sender_address == b.sender_address;
    }

}

TEST(NetworkSourceQueueTest, MessagesArriveWholeAndInOrderOverManyRefills)
{
    Vruta::NetworkSource source;
    uint64_t sent = 0;
    uint64_t read = 0;

    for (int round = 0; round < 6; ++round) {
        for (int i = 0; i < 100; ++i) {
            source.signal(numbered_message(sent++));
        }
        EXPECT_TRUE(source.has_pending()) << "round " << round;
        EXPECT_EQ(source.pending_count(), 100U) << "round " << round;

        while (read < sent) {
            auto next = source.next_message();
            ASSERT_TRUE(next.await_ready()) << "message " << read;
            ASSERT_TRUE(same_message(next.await_resume(), numbered_message(read))) << "message " << read;
            ++read;
        }
        EXPECT_FALSE(source.has_pending()) << "round " << round;
        EXPECT_EQ(source.pending_count(), 0U) << "round " << round;
    }
}

TEST(NetworkSourceQueueTest, CountingFromAThirdThreadWhileMessagesFlowDisturbsNothing)
{
    constexpr uint64_t k_count = 20000;
    Vruta::NetworkSource source;
    std::atomic<uint64_t> consumed { 0 };
    std::atomic<bool> done { false };
    std::atomic<bool> out_of_range { false };

    std::thread producer([&] {
        for (uint64_t i = 0; i < k_count; ++i) {
            while (i - consumed.load() >= 200 && !done.load()) {
                std::this_thread::yield();
            }
            source.signal(numbered_message(i));
        }
    });
    std::thread observer([&] {
        while (!done.load()) {
            if (source.pending_count() >= 256) {
                out_of_range.store(true);
            }
            (void)source.has_pending();
        }
    });

    bool broken = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (consumed.load() < k_count && std::chrono::steady_clock::now() < deadline) {
        auto next = source.next_message();
        if (!next.await_ready()) {
            std::this_thread::yield();
            continue;
        }
        broken = broken || !same_message(next.await_resume(), numbered_message(consumed.load()));
        ++consumed;
    }
    done.store(true);
    producer.join();
    observer.join();

    EXPECT_EQ(consumed.load(), k_count);
    EXPECT_FALSE(broken);
    EXPECT_FALSE(out_of_range.load());
}

}
