#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Transitive/Memory/RingBuffer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    struct OwningCargo {
        std::shared_ptr<int> token;
        std::vector<uint64_t> body;
    };

    using SingleFixedQueue = Memory::FixedQueue<int, 4>;

    using FixedDelayLine = Memory::RingBuffer<int,
        Memory::FixedStorage<int, 8>,
        Memory::SingleThreadedPolicy,
        Memory::HistoryBufferAccess>;

    template <typename Queue>
    std::vector<typename Queue::value_type> drain(Queue& queue)
    {
        std::vector<typename Queue::value_type> out;
        while (auto value = queue.pop()) {
            out.push_back(*value);
        }
        return out;
    }

    template <typename Queue>
    std::vector<int> fill_until_refused(Queue& queue)
    {
        std::vector<int> accepted;
        for (int i = 0; i < 1000 && queue.push(i); ++i) {
            accepted.push_back(i);
        }
        return accepted;
    }

    std::vector<int> as_vector(std::span<const int> view)
    {
        return { view.begin(), view.end() };
    }

}

// =========================================================================
// LockFreeQueue: one producer, one consumer
// =========================================================================

TEST(LockFreeQueueTest, AnUntouchedQueueHasNothingToGive)
{
    Memory::LockFreeQueue<int, 4> queue;

    EXPECT_TRUE(queue.empty());
    EXPECT_EQ(queue.size(), 0U);
    EXPECT_FALSE(queue.pop().has_value());
    EXPECT_TRUE(queue.snapshot().empty());
}

TEST(LockFreeQueueTest, ARefusedPushLeavesWhatWasAcceptedIntact)
{
    Memory::LockFreeQueue<int, 8> queue;
    const auto accepted = fill_until_refused(queue);

    ASSERT_GE(accepted.size(), queue.capacity() - 1);
    EXPECT_EQ(queue.size(), accepted.size());
    EXPECT_FALSE(queue.push(-1));
    EXPECT_FALSE(queue.push(-2));
    EXPECT_EQ(drain(queue), accepted);
    EXPECT_TRUE(queue.empty());

    ASSERT_TRUE(queue.push(42));
    EXPECT_EQ(queue.pop(), std::optional<int> { 42 });
}

TEST(LockFreeQueueTest, OrderAndSizeHoldThroughManyWraparounds)
{
    Memory::LockFreeQueue<int, 4> queue;
    int written = 0;
    int read = 0;

    for (int round = 0; round < 100; ++round) {
        for (int i = 0; i < 1 + round % 3; ++i) {
            ASSERT_TRUE(queue.push(written++)) << "round " << round;
        }
        EXPECT_EQ(queue.size(), static_cast<size_t>(written - read)) << "round " << round;
        while (auto value = queue.pop()) {
            ASSERT_EQ(*value, read++) << "round " << round;
        }
        EXPECT_TRUE(queue.empty()) << "round " << round;
    }
    EXPECT_EQ(read, written);
}

TEST(LockFreeQueueTest, ASnapshotConsumesNothingEvenAcrossTheWrap)
{
    Memory::LockFreeQueue<int, 4> queue;
    ASSERT_TRUE(queue.push(1));
    ASSERT_TRUE(queue.push(2));
    ASSERT_EQ(queue.pop(), std::optional<int> { 1 });
    ASSERT_EQ(queue.pop(), std::optional<int> { 2 });
    ASSERT_TRUE(queue.push(3));
    ASSERT_TRUE(queue.push(4));
    ASSERT_TRUE(queue.push(5));

    EXPECT_EQ(queue.snapshot(), (std::vector<int> { 3, 4, 5 }));
    EXPECT_EQ(queue.snapshot(), (std::vector<int> { 3, 4, 5 }));
    EXPECT_EQ(drain(queue), (std::vector<int> { 3, 4, 5 }));
}

TEST(LockFreeQueueTest, ResetDiscardsWhatWasQueuedAndTheQueueWorksAfterwards)
{
    Memory::LockFreeQueue<int, 4> queue;
    ASSERT_TRUE(queue.push(1));
    ASSERT_TRUE(queue.push(2));

    queue.reset();

    EXPECT_TRUE(queue.empty());
    EXPECT_FALSE(queue.pop().has_value());
    ASSERT_TRUE(queue.push(7));
    EXPECT_EQ(drain(queue), std::vector<int> { 7 });
}

TEST(LockFreeQueueTest, APoppedSlotKeepsNothingAlive)
{
    Memory::LockFreeQueue<std::shared_ptr<int>, 4> queue;
    std::vector<std::weak_ptr<int>> carried;

    for (int i = 0; i < 3; ++i) {
        const auto value = std::make_shared<int>(i);
        carried.emplace_back(value);
        ASSERT_TRUE(queue.push(value));
    }

    for (int i = 0; i < 3; ++i) {
        const auto popped = queue.pop();
        ASSERT_TRUE(popped.has_value());
        ASSERT_NE(*popped, nullptr);
        EXPECT_EQ(**popped, i);
    }

    for (size_t i = 0; i < carried.size(); ++i) {
        EXPECT_TRUE(carried[i].expired()) << "slot " << i << " still owns the value popped from it";
    }
}

TEST(LockFreeQueueTest, AReusedSlotCarriesNothingOfItsPreviousValue)
{
    Memory::LockFreeQueue<std::variant<std::string, std::vector<int>>, 4> queue;
    const std::string long_text(200, 'x');

    for (int round = 0; round < 20; ++round) {
        ASSERT_TRUE(queue.push(long_text)) << "round " << round;
        ASSERT_TRUE(queue.push(std::vector<int> { round })) << "round " << round;

        const auto first = queue.pop();
        const auto second = queue.pop();
        ASSERT_TRUE(first && second) << "round " << round;
        ASSERT_TRUE(std::holds_alternative<std::string>(*first)) << "round " << round;
        ASSERT_TRUE(std::holds_alternative<std::vector<int>>(*second)) << "round " << round;
        EXPECT_EQ(std::get<std::string>(*first), long_text) << "round " << round;
        EXPECT_EQ(std::get<std::vector<int>>(*second), std::vector<int> { round }) << "round " << round;
    }
}

TEST(LockFreeQueueTest, OwningValuesArriveWholeAndInOrderWhileSlotsAreReused)
{
    constexpr uint64_t k_count = 20000;
    const auto token = std::make_shared<int>(0);
    Memory::LockFreeQueue<OwningCargo, 4> queue;

    std::thread producer([&] {
        for (uint64_t i = 0; i < k_count; ++i) {
            const OwningCargo cargo { .token = token, .body = std::vector<uint64_t>(1 + i % 7, i) };
            while (!queue.push(cargo)) {
                std::this_thread::yield();
            }
        }
    });

    uint64_t received = 0;
    std::optional<uint64_t> first_broken;
    while (received < k_count) {
        const auto cargo = queue.pop();
        if (!cargo) {
            std::this_thread::yield();
            continue;
        }
        const bool whole = cargo->token == token
            && cargo->body == std::vector<uint64_t>(1 + received % 7, received);
        if (!whole && !first_broken) {
            first_broken = received;
        }
        ++received;
    }
    producer.join();

    EXPECT_FALSE(first_broken.has_value()) << "value " << first_broken.value_or(0) << " arrived wrong or out of order";
    EXPECT_FALSE(queue.pop().has_value());
    EXPECT_EQ(token.use_count(), 1) << "drained slots still own what they carried";
}

TEST(LockFreeQueueTest, ASnapshotTakenWhileTheProducerPushesIsAnUnbrokenRun)
{
    constexpr int k_count = 20000;
    Memory::LockFreeQueue<int, 16> queue;

    std::thread producer([&] {
        for (int i = 0; i < k_count; ++i) {
            while (!queue.push(i)) {
                std::this_thread::yield();
            }
        }
    });

    int expected = 0;
    bool broken = false;
    while (expected < k_count) {
        const auto seen = queue.snapshot();
        for (size_t i = 0; i < seen.size(); ++i) {
            broken = broken || seen[i] != expected + static_cast<int>(i);
        }
        if (const auto value = queue.pop()) {
            broken = broken || *value != expected;
            ++expected;
        } else {
            std::this_thread::yield();
        }
    }
    producer.join();

    EXPECT_FALSE(broken);
}

// =========================================================================
// MPSCQueue: any number of producers, one consumer
// =========================================================================

TEST(MpscQueueTest, ItHoldsItsWholeCapacityAndRefusesTheNext)
{
    Memory::MPSCQueue<int, 4> queue;
    const auto accepted = fill_until_refused(queue);

    EXPECT_EQ(accepted.size(), queue.capacity());
    EXPECT_EQ(drain(queue), accepted);
}

TEST(MpscQueueTest, SizeAndEmptyAgreeWithWhatIsQueued)
{
    Memory::MPSCQueue<int, 4> queue;

    for (int round = 0; round < 3; ++round) {
        for (size_t queued = 0; queued < queue.capacity(); ++queued) {
            ASSERT_TRUE(queue.push(1)) << "round " << round;
            EXPECT_EQ(queue.size(), queued + 1) << "round " << round;
            EXPECT_FALSE(queue.empty()) << "round " << round;
        }
        ASSERT_EQ(drain(queue).size(), queue.capacity()) << "round " << round;
        EXPECT_EQ(queue.size(), 0U) << "round " << round;
        EXPECT_TRUE(queue.empty()) << "round " << round;
    }
}

TEST(MpscQueueTest, AfterARefusedPushTheNextAcceptedValueCanBePopped)
{
    Memory::MPSCQueue<int, 4> queue;
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(queue.push(i));
    }
    ASSERT_FALSE(queue.push(-1));
    ASSERT_EQ(drain(queue), (std::vector<int> { 0, 1, 2, 3 }));

    ASSERT_TRUE(queue.push(7));
    EXPECT_EQ(queue.pop(), std::optional<int> { 7 });
}

TEST(MpscQueueTest, ConcurrentProducersEachArriveCompleteAndInTheirOwnOrder)
{
    constexpr uint64_t k_producers = 4;
    constexpr uint64_t k_each = 200;
    Memory::MPSCQueue<uint64_t, 1024> queue;

    std::atomic<uint64_t> refused { 0 };
    std::vector<std::thread> producers;
    for (uint64_t p = 0; p < k_producers; ++p) {
        producers.emplace_back([&, p] {
            for (uint64_t i = 0; i < k_each; ++i) {
                if (!queue.push(p * k_each + i)) {
                    ++refused;
                }
            }
        });
    }

    std::array<uint64_t, k_producers> next {};
    uint64_t received = 0;
    bool out_of_order = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (received < k_producers * k_each && std::chrono::steady_clock::now() < deadline) {
        const auto value = queue.pop();
        if (!value) {
            std::this_thread::yield();
            continue;
        }
        const uint64_t producer = *value / k_each;
        out_of_order = out_of_order || *value % k_each != next[producer];
        ++next[producer];
        ++received;
    }
    for (auto& thread : producers) {
        thread.join();
    }

    EXPECT_EQ(refused.load(), 0U);
    EXPECT_EQ(received, k_producers * k_each);
    EXPECT_FALSE(out_of_order);
}

TEST(MpscQueueTest, APoppedSlotKeepsNothingAlive)
{
    Memory::MPSCQueue<std::shared_ptr<int>, 4> queue;
    std::weak_ptr<int> carried;
    {
        const auto value = std::make_shared<int>(1);
        carried = value;
        ASSERT_TRUE(queue.push(value));
        ASSERT_TRUE(queue.pop().has_value());
    }
    EXPECT_TRUE(carried.expired());
}

TEST(MpscQueueTest, ProducersRetryingAFullQueueLoseAndRepeatNothing)
{
    constexpr uint64_t k_producers = 4;
    constexpr uint64_t k_each = 5000;
    Memory::MPSCQueue<uint64_t, 4> queue;

    std::atomic<bool> give_up { false };
    std::vector<std::thread> producers;
    for (uint64_t p = 0; p < k_producers; ++p) {
        producers.emplace_back([&, p] {
            for (uint64_t i = 0; i < k_each; ++i) {
                while (!queue.push(p * k_each + i)) {
                    if (give_up.load()) {
                        return;
                    }
                    std::this_thread::yield();
                }
            }
        });
    }

    std::array<uint64_t, k_producers> next {};
    uint64_t received = 0;
    bool wrong = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (received < k_producers * k_each && std::chrono::steady_clock::now() < deadline) {
        const auto value = queue.pop();
        if (!value) {
            std::this_thread::yield();
            continue;
        }
        const uint64_t producer = *value / k_each;
        wrong = wrong || *value % k_each != next[producer];
        ++next[producer];
        ++received;
    }

    give_up.store(true);
    for (auto& thread : producers) {
        thread.join();
    }

    ASSERT_EQ(received, k_producers * k_each) << "the queue stalled";
    EXPECT_FALSE(wrong);
    EXPECT_TRUE(queue.empty());
    EXPECT_EQ(queue.size(), 0U);
}

// =========================================================================
// Single threaded queues
// =========================================================================

TEST(SingleThreadedRingTest, AFixedQueueRefusesWhenFullAndKeepsOrderAcrossWraps)
{
    SingleFixedQueue queue;
    for (int round = 0; round < 10; ++round) {
        const auto accepted = fill_until_refused(queue);
        ASSERT_GE(accepted.size(), queue.capacity() - 1) << "round " << round;
        EXPECT_EQ(queue.size(), accepted.size()) << "round " << round;
        EXPECT_EQ(drain(queue), accepted) << "round " << round;
    }
}

TEST(SingleThreadedRingTest, AFixedQueueViewsAndSnapshotsWhatItHolds)
{
    const auto shows = [] {
        SingleFixedQueue queue;
        if (!queue.push(1) || !queue.push(2)) {
            std::exit(2);
        }
        const bool right = queue.snapshot() == std::vector<int> { 1, 2 }
            && as_vector(queue.linearized_view()) == std::vector<int> { 1, 2 };
        std::exit(right ? 0 : 1);
    };

    EXPECT_EXIT(shows(), ::testing::ExitedWithCode(0), "");
}

TEST(SingleThreadedRingTest, ADynamicQueueKeepsItsContentsWhenGrown)
{
    Memory::DynamicQueue<int> queue(4);
    ASSERT_TRUE(queue.push(0));
    ASSERT_TRUE(queue.push(1));
    ASSERT_EQ(queue.pop(), std::optional<int> { 0 });
    ASSERT_TRUE(queue.push(2));
    ASSERT_TRUE(queue.push(3));

    queue.resize(8);

    EXPECT_EQ(queue.capacity(), 8U);
    EXPECT_EQ(queue.size(), 3U);
    ASSERT_TRUE(queue.push(4));
    EXPECT_EQ(drain(queue), (std::vector<int> { 1, 2, 3, 4 }));
}

TEST(SingleThreadedRingTest, ADynamicQueueShrunkBelowItsContentsStaysWithinItsCapacity)
{
    Memory::DynamicQueue<int> queue(8);
    for (int i = 0; i < 6; ++i) {
        ASSERT_TRUE(queue.push(i));
    }

    queue.resize(4);

    EXPECT_EQ(queue.capacity(), 4U);
    ASSERT_LT(queue.size(), queue.capacity());

    const auto kept = drain(queue);
    ASSERT_FALSE(kept.empty());
    for (size_t i = 0; i < kept.size(); ++i) {
        EXPECT_EQ(kept[i], static_cast<int>(i));
    }
    ASSERT_TRUE(queue.push(9));
    EXPECT_EQ(drain(queue), std::vector<int> { 9 });
}

TEST(SingleThreadedRingTest, APoppedSlotKeepsNothingAlive)
{
    Memory::FixedQueue<std::shared_ptr<int>, 4> queue;
    std::weak_ptr<int> carried;
    {
        const auto value = std::make_shared<int>(1);
        carried = value;
        ASSERT_TRUE(queue.push(value));
        ASSERT_TRUE(queue.pop().has_value());
    }
    EXPECT_TRUE(carried.expired());
}

TEST(SingleThreadedRingTest, ADynamicQueueOfNoCapacityRefusesEverythingUntilGrown)
{
    Memory::DynamicQueue<int> queue(0);

    EXPECT_FALSE(queue.push(1));
    EXPECT_FALSE(queue.pop().has_value());
    EXPECT_EQ(queue.size(), 0U);
    EXPECT_TRUE(queue.snapshot().empty());

    queue.resize(4);
    ASSERT_TRUE(queue.push(2));
    EXPECT_EQ(drain(queue), std::vector<int> { 2 });
}

// =========================================================================
// RingBuffer with history access
// =========================================================================

TEST(DelayLineRingTest, ItKeepsTheLastValuesNewestFirst)
{
    FixedDelayLine delay;
    for (int i = 1; i <= 3; ++i) {
        ASSERT_TRUE(delay.push(i)) << "push " << i;
    }

    EXPECT_EQ(delay.size(), 3U);
    EXPECT_EQ(delay.peek_newest(), 3);
    EXPECT_EQ(delay.peek_oldest(), 1);
    EXPECT_EQ(delay[0], 3);
    EXPECT_EQ(delay[1], 2);
    EXPECT_EQ(delay[2], 1);

    delay.overwrite_newest(30);
    EXPECT_EQ(delay[0], 30);
    EXPECT_EQ(delay[1], 2);
}

TEST(DelayLineRingTest, PushingWhenFullDropsTheOldest)
{
    FixedDelayLine delay;
    for (int i = 1; i <= 100; ++i) {
        ASSERT_TRUE(delay.push(i)) << "push " << i;
    }

    EXPECT_EQ(delay.size(), delay.capacity());
    EXPECT_EQ(delay.peek_newest(), 100);
    EXPECT_EQ(delay.peek_oldest(), 93);
    EXPECT_EQ(as_vector(delay.linearized_view()), (std::vector<int> { 100, 99, 98, 97, 96, 95, 94, 93 }));
}

TEST(DelayLineRingTest, PopTakesTheOldestAndReleasesIt)
{
    Memory::RingBuffer<std::shared_ptr<int>,
        Memory::FixedStorage<std::shared_ptr<int>, 4>,
        Memory::SingleThreadedPolicy,
        Memory::HistoryBufferAccess>
        delay;
    std::weak_ptr<int> first;
    for (int i = 0; i < 3; ++i) {
        const auto value = std::make_shared<int>(i);
        if (i == 0) {
            first = value;
        }
        ASSERT_TRUE(delay.push(value));
    }

    {
        const auto popped = delay.pop();
        ASSERT_TRUE(popped.has_value());
        EXPECT_EQ(**popped, 0);
    }
    EXPECT_TRUE(first.expired());
    EXPECT_EQ(delay.size(), 2U);
    EXPECT_EQ(*delay.peek_oldest(), 1);
}

TEST(DelayLineRingTest, ResizingKeepsTheNewestInOrder)
{
    Memory::RingBuffer<int,
        Memory::DynamicStorage<int>,
        Memory::SingleThreadedPolicy,
        Memory::HistoryBufferAccess>
        delay(4);
    for (int i = 1; i <= 6; ++i) {
        ASSERT_TRUE(delay.push(i));
    }

    delay.resize(8);
    EXPECT_EQ(delay.snapshot(), (std::vector<int> { 6, 5, 4, 3 }));
    ASSERT_TRUE(delay.push(7));
    EXPECT_EQ(delay.snapshot(), (std::vector<int> { 7, 6, 5, 4, 3 }));

    delay.resize(2);
    EXPECT_EQ(delay.snapshot(), (std::vector<int> { 7, 6 }));
    ASSERT_TRUE(delay.push(8));
    EXPECT_EQ(delay.snapshot(), (std::vector<int> { 8, 7 }));

    delay.reset();
    EXPECT_TRUE(delay.empty());
    EXPECT_FALSE(delay.pop().has_value());
}

// =========================================================================
// HistoryBuffer
// =========================================================================

TEST(HistoryBufferTest, ItStartsFullOfZerosAtItsCapacity)
{
    const Memory::HistoryBuffer<double> history(4);

    EXPECT_EQ(history.size(), 4U);
    EXPECT_EQ(history.capacity(), 4U);
    EXPECT_FALSE(history.empty());
    for (size_t k = 0; k < 4; ++k) {
        EXPECT_EQ(history[k], 0.0) << "offset " << k;
    }
}

TEST(HistoryBufferTest, IndexCountsBackFromTheNewestAcrossManyWraps)
{
    Memory::HistoryBuffer<int> history(3);
    for (int i = 1; i <= 100; ++i) {
        history.push(i);
        EXPECT_EQ(history[0], i);
        EXPECT_EQ(history.newest(), i);
        EXPECT_EQ(history[1], std::max(i - 1, 0));
        EXPECT_EQ(history[2], std::max(i - 2, 0));
        EXPECT_EQ(history.oldest(), std::max(i - 2, 0));
    }
    EXPECT_EQ(as_vector(history.linearized_view()), (std::vector<int> { 100, 99, 98 }));
}

TEST(HistoryBufferTest, OverwriteAndUpdateTouchOnlyTheirOwnOffset)
{
    Memory::HistoryBuffer<int> history(3);
    history.push(1);
    history.push(2);
    history.push(3);

    history.overwrite_newest(30);
    history.update(2, 10);
    history.update(3, 999);
    history.update(100, 999);

    EXPECT_EQ(as_vector(history.linearized_view()), (std::vector<int> { 30, 2, 10 }));
}

TEST(HistoryBufferTest, ResetReturnsEveryOffsetToZero)
{
    Memory::HistoryBuffer<int> history(3);
    history.push(5);
    history.push(6);

    history.reset();

    EXPECT_EQ(history.size(), 3U);
    EXPECT_EQ(as_vector(history.linearized_view()), (std::vector<int> { 0, 0, 0 }));
}

TEST(HistoryBufferTest, InitialConditionsAreNewestFirstPaddedAndTruncated)
{
    Memory::HistoryBuffer<int> history(3);
    history.push(9);

    history.set_initial_conditions({ 7 });
    EXPECT_EQ(as_vector(history.linearized_view()), (std::vector<int> { 7, 0, 0 }));

    history.set_initial_conditions({ 1, 2, 3, 4, 5 });
    EXPECT_EQ(as_vector(history.linearized_view()), (std::vector<int> { 1, 2, 3 }));

    history.push(8);
    EXPECT_EQ(as_vector(history.linearized_view()), (std::vector<int> { 8, 1, 2 }));
}

TEST(HistoryBufferTest, SavedStateRestoresAfterTheHeadHasMoved)
{
    Memory::HistoryBuffer<int> history(4);
    for (int i = 1; i <= 6; ++i) {
        history.push(i);
    }
    const auto saved = history.save_state();
    EXPECT_EQ(saved, (std::vector<int> { 6, 5, 4, 3 }));

    history.push(70);
    history.push(80);
    history.restore_state(saved);

    EXPECT_EQ(as_vector(history.linearized_view()), saved);
    history.push(7);
    EXPECT_EQ(as_vector(history.linearized_view()), (std::vector<int> { 7, 6, 5, 4 }));
}

TEST(HistoryBufferTest, ResizeKeepsTheNewestAndPadsWithZeros)
{
    Memory::HistoryBuffer<int> history(4);
    for (int i = 1; i <= 6; ++i) {
        history.push(i);
    }

    history.resize(2);
    EXPECT_EQ(as_vector(history.linearized_view()), (std::vector<int> { 6, 5 }));

    history.resize(5);
    EXPECT_EQ(as_vector(history.linearized_view()), (std::vector<int> { 6, 5, 0, 0, 0 }));

    history.push(7);
    EXPECT_EQ(as_vector(history.linearized_view()), (std::vector<int> { 7, 6, 5, 0, 0 }));
}

TEST(HistoryBufferTest, AZeroCapacityIgnoresPushesAndCanBeGrown)
{
    Memory::HistoryBuffer<int> history(0);
    history.push(1);

    EXPECT_EQ(history.size(), 0U);
    EXPECT_TRUE(history.linearized_view().empty());
    EXPECT_TRUE(history.save_state().empty());

    history.resize(2);
    history.push(3);
    EXPECT_EQ(as_vector(history.linearized_view()), (std::vector<int> { 3, 0 }));
}

}
