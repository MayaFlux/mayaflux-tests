#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/Root/RootParallelAudioBuffer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

using Buffers::AudioBuffer;
using Buffers::RootParallelAudioBuffer;

namespace {

    constexpr uint32_t k_capacity = RootParallelAudioBuffer::k_capacity_blocks;

    class RootParallelAudioBufferFixture : public ::testing::Test {
    protected:
        void SetUp() override { make_root(512); }

        void make_root(uint32_t samples)
        {
            root = std::make_shared<RootParallelAudioBuffer>(0, samples);
            root->resize(samples);
            root->initialize();
            root->set_mix_normalization(false);
            size = root->get_num_samples();
            child.reset();
        }

        std::shared_ptr<AudioBuffer> make_child(double value)
        {
            child = std::make_shared<AudioBuffer>();
            child->resize(size);
            std::ranges::fill(child->get_data(), value);
            root->add_child_buffer(child);
            return child;
        }

        void publish(double value)
        {
            if (!child) {
                make_child(value);
            }
            std::ranges::fill(child->get_data(), value);
            root->process_default();
            root->handle_cycle_complete();
        }

        /**
         * @brief Publishes a block whose every sample holds the position it is meant to land at.
         *
         * Valid while the reader is not past the producer, where the next block lands at landed_end().
         */
        void publish_positions()
        {
            if (!child) {
                make_child(0.0);
            }
            const uint64_t base = root->landed_end() == 0 ? root->playhead() : root->landed_end();
            auto& data = child->get_data();
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] = static_cast<double>(base + i);
            }
            root->process_default();
            root->handle_cycle_complete();
        }

        static bool uniform(std::span<const double> block, double value)
        {
            return std::ranges::all_of(block, [value](double sample) { return sample == value; });
        }

        static ::testing::AssertionResult holds_positions(std::span<const double> samples, uint64_t from)
        {
            for (size_t i = 0; i < samples.size(); ++i) {
                if (samples[i] != static_cast<double>(from + i)) {
                    return ::testing::AssertionFailure()
                        << "sample " << i << " at position " << (from + i) << " holds " << samples[i];
                }
            }
            return ::testing::AssertionSuccess();
        }

        std::shared_ptr<RootParallelAudioBuffer> root;
        std::shared_ptr<AudioBuffer> child;
        uint32_t size { 0 };
    };

}

using RootParallelAudioBufferTest = RootParallelAudioBufferFixture;

TEST_F(RootParallelAudioBufferTest, AFreshRootReadsASilentBlockOfItsSizeAtGenerationZero)
{
    const auto block = root->read_block();

    EXPECT_EQ(block.size(), size);
    EXPECT_TRUE(uniform(block, 0.0));
    EXPECT_EQ(root->block_generation(), 0U);
    EXPECT_EQ(root->late_reads(), 1U);
    EXPECT_EQ(root->landed_end(), 0U);
}

TEST_F(RootParallelAudioBufferTest, AZeroFrameReadIsNeverLateAndDoesNotMoveThePlayhead)
{
    const auto empty = root->read_at(0, 0);

    EXPECT_TRUE(empty.empty());
    EXPECT_EQ(root->late_reads(), 0U);
    EXPECT_EQ(root->playhead(), 0U);
}

TEST_F(RootParallelAudioBufferTest, ACompletedCycleIsReadAtThePositionItLandedAt)
{
    publish(0.5);

    EXPECT_EQ(root->landed_end(), size);
    const auto block = root->read_at(0, size);
    EXPECT_TRUE(uniform(block, 0.5));
    EXPECT_EQ(root->block_generation(), 1U);
    EXPECT_EQ(root->late_reads(), 0U);
}

TEST_F(RootParallelAudioBufferTest, EachBlockIsReadOnceInTheOrderItLandedAndThenSilenceNotARepeat)
{
    publish(0.1);
    publish(0.2);
    publish(0.3);

    EXPECT_TRUE(uniform(root->read_block(), 0.1));
    EXPECT_EQ(root->block_generation(), 1U);
    EXPECT_TRUE(uniform(root->read_block(), 0.2));
    EXPECT_EQ(root->block_generation(), 2U);
    EXPECT_TRUE(uniform(root->read_block(), 0.3));
    EXPECT_EQ(root->block_generation(), 3U);
    EXPECT_EQ(root->late_reads(), 0U);

    EXPECT_TRUE(uniform(root->read_block(), 0.0));
    EXPECT_EQ(root->block_generation(), 3U);
    EXPECT_EQ(root->late_reads(), 1U);
}

TEST_F(RootParallelAudioBufferTest, AHeldSpanIsUntouchedByLaterPublishes)
{
    publish(0.1);
    const auto held = root->read_block();
    ASSERT_TRUE(uniform(held, 0.1));

    publish(0.2);
    publish(0.3);

    EXPECT_TRUE(uniform(held, 0.1));
}

TEST_F(RootParallelAudioBufferTest, AMixInProgressIsNeverRead)
{
    publish(0.5);
    ASSERT_TRUE(uniform(root->read_block(), 0.5));

    std::ranges::fill(child->get_data(), 0.9);
    root->process_default();

    EXPECT_TRUE(uniform(root->read_block(), 0.0));
    EXPECT_EQ(root->landed_end(), size);
}

TEST_F(RootParallelAudioBufferTest, WhatFollowsTheMixIsPartOfThePublishedBlock)
{
    make_child(0.25);
    root->process_default();
    for (double& sample : root->get_data()) {
        sample *= 2.0;
    }

    root->handle_cycle_complete();

    EXPECT_TRUE(uniform(root->read_block(), 0.5));
}

TEST_F(RootParallelAudioBufferTest, ABackendStyleReadSeesTheWorkingBufferOnTheBaseClass)
{
    RootParallelAudioBuffer* parallel = root.get();
    Buffers::RootAudioBuffer& base = *parallel;
    make_child(0.5);
    root->process_default();

    EXPECT_EQ(base.get_data().front(), 0.5);
    EXPECT_TRUE(uniform(root->read_block(), 0.0));
}

TEST_F(RootParallelAudioBufferTest, ReadsOfAnyLengthGiveEverySampleOfItsOwnPositionAcrossBlockEdges)
{
    make_root(8);
    for (int block = 0; block < 6; ++block) {
        publish_positions();
    }

    uint64_t position = 0;
    for (const uint32_t frames : { 3U, 5U, 8U, 1U, 13U, 2U, 16U }) {
        const auto read = root->read_at(position, frames);
        ASSERT_EQ(read.size(), frames);
        EXPECT_TRUE(holds_positions(read, position)) << "read of " << frames << " at " << position;
        position += frames;
    }

    EXPECT_EQ(position, 48U);
    EXPECT_EQ(root->late_reads(), 0U);
    EXPECT_EQ(root->block_generation(), 6U);
}

TEST_F(RootParallelAudioBufferTest, AReadPastTheLandedEndIsSilentFromThereAndCountsAsOneLateRead)
{
    make_root(8);
    publish_positions();
    publish_positions();

    const auto read = root->read_at(0, 21);

    EXPECT_TRUE(holds_positions(read.first(16), 0));
    EXPECT_TRUE(uniform(read.subspan(16), 0.0));
    EXPECT_EQ(root->late_reads(), 1U);
    EXPECT_EQ(root->playhead(), 21U);
}

TEST_F(RootParallelAudioBufferTest, TheFirstBlockStartsAtTheReadersPlayheadNotAtZero)
{
    make_root(8);
    (void)root->read_block();
    (void)root->read_block();
    (void)root->read_at(16, 5);
    ASSERT_EQ(root->playhead(), 21U);

    publish(0.4);

    EXPECT_EQ(root->landed_end(), 29U);
    EXPECT_TRUE(uniform(root->read_at(21, 8), 0.4));
    EXPECT_EQ(root->skipped_blocks(), 0U);
}

TEST_F(RootParallelAudioBufferTest, ABlockMadeAfterTheReaderPassedItsPositionResumesOnTheNextBlockOnTime)
{
    make_root(8);
    publish(0.1);
    ASSERT_TRUE(uniform(root->read_at(0, 8), 0.1));
    ASSERT_TRUE(uniform(root->read_at(8, 8), 0.0));

    publish(0.7);

    EXPECT_EQ(root->skipped_blocks(), 1U);
    EXPECT_EQ(root->landed_end(), 24U);
    EXPECT_TRUE(uniform(root->read_at(16, 8), 0.7));
    EXPECT_EQ(root->late_reads(), 1U);
}

TEST_F(RootParallelAudioBufferTest, AReaderInsideAnUnlandedBlockMakesTheProducerResumeAtTheNextBlockEdge)
{
    make_root(8);
    publish(0.1);
    (void)root->read_at(0, 8);
    (void)root->read_at(8, 3);

    publish(0.7);

    EXPECT_EQ(root->skipped_blocks(), 1U);
    EXPECT_EQ(root->landed_end(), 24U);
    EXPECT_TRUE(uniform(root->read_at(11, 5), 0.0));
    EXPECT_TRUE(uniform(root->read_at(16, 8), 0.7));
}

TEST_F(RootParallelAudioBufferTest, AStallOfManyBlocksIsSkippedInOneStep)
{
    make_root(8);
    publish(0.1);
    uint64_t position = 0;
    for (int i = 0; i < 40; ++i) {
        (void)root->read_at(position, 8);
        position += 8;
    }

    publish(0.6);

    EXPECT_EQ(root->skipped_blocks(), 39U);
    EXPECT_EQ(root->landed_end(), position + 8);
    EXPECT_TRUE(uniform(root->read_at(position, 8), 0.6));
}

TEST_F(RootParallelAudioBufferTest, AFullRingDropsTheCycleAndNeverOverwritesAnUnreadBlock)
{
    make_root(8);
    for (uint32_t block = 1; block <= k_capacity; ++block) {
        publish(static_cast<double>(block));
    }
    ASSERT_EQ(root->landed_end(), static_cast<uint64_t>(k_capacity) * 8);

    publish(999.0);

    EXPECT_EQ(root->dropped_blocks(), 1U);
    EXPECT_EQ(root->landed_end(), static_cast<uint64_t>(k_capacity) * 8);

    for (uint32_t block = 1; block <= k_capacity; ++block) {
        ASSERT_TRUE(uniform(root->read_block(), static_cast<double>(block))) << "block " << block;
    }

    publish(1000.0);
    EXPECT_EQ(root->landed_end(), static_cast<uint64_t>(k_capacity + 1) * 8);
    EXPECT_TRUE(uniform(root->read_block(), 1000.0));
    EXPECT_EQ(root->late_reads(), 0U);
}

TEST_F(RootParallelAudioBufferTest, OneFreedBlockLetsExactlyOneMoreCycleLand)
{
    make_root(8);
    for (uint32_t block = 0; block < k_capacity; ++block) {
        publish(1.0);
    }
    (void)root->read_at(0, 4);

    publish(2.0);
    EXPECT_EQ(root->dropped_blocks(), 1U);

    (void)root->read_at(4, 4);
    publish(3.0);
    publish(4.0);

    EXPECT_EQ(root->dropped_blocks(), 2U);
    EXPECT_EQ(root->landed_end(), static_cast<uint64_t>(k_capacity + 1) * 8);
}

TEST_F(RootParallelAudioBufferTest, ManyLapsOfTheRingWithIrregularReadsHearEverySampleAtItsPositionOnce)
{
    make_root(8);
    std::mt19937 random(7);
    std::uniform_int_distribution<uint32_t> frames(1, 20);

    uint64_t position = 0;
    while (position < 8000) {
        while (root->landed_end() < position + 24) {
            publish_positions();
        }
        const uint32_t count = frames(random);
        ASSERT_TRUE(holds_positions(root->read_at(position, count), position)) << "at " << position;
        position += count;
    }

    EXPECT_EQ(root->late_reads(), 0U);
    EXPECT_EQ(root->dropped_blocks(), 0U);
    EXPECT_EQ(root->skipped_blocks(), 0U);
}

TEST_F(RootParallelAudioBufferTest, ResizeEmptiesTheRingAndTheNextBlockStartsAtThePlayhead)
{
    publish(0.5);
    publish(0.6);
    (void)root->read_block();

    root->resize(128);
    size = 128;
    child->resize(128);

    const auto empty = root->read_at(root->playhead(), 128);
    EXPECT_EQ(empty.size(), 128U);
    EXPECT_TRUE(uniform(empty, 0.0));

    publish(0.8);
    EXPECT_TRUE(uniform(root->read_block(), 0.8));
}

TEST_F(RootParallelAudioBufferTest, AConcurrentReaderOnlyEverHearsTheBlockThatLandedAtItsPosition)
{
    constexpr uint64_t blocks = 20000;
    std::vector<double> landed(blocks, 0.0);
    std::vector<double> heard(blocks, 0.0);
    std::atomic<bool> done { false };
    std::atomic<uint64_t> torn { 0 };

    make_child(0.0);

    std::thread consumer([&] {
        uint64_t position = 0;
        while (position < blocks * size) {
            if (done.load(std::memory_order_acquire) && position >= root->landed_end()) {
                break;
            }
            const auto block = root->read_at(position, size);
            if (!uniform(block, block.front())) {
                ++torn;
            }
            heard[position / size] = block.front();
            position += size;
        }
    });

    double value = 0.0;
    while (root->landed_end() < blocks * size) {
        value += 1.0;
        const uint64_t before = root->landed_end();
        std::ranges::fill(child->get_data(), value);
        root->process_default();
        root->handle_cycle_complete();
        const uint64_t after = root->landed_end();
        if (after != before && after <= blocks * size) {
            landed[(after - size) / size] = value;
        } else {
            std::this_thread::yield();
        }
    }
    done.store(true, std::memory_order_release);
    consumer.join();

    uint64_t wrong = 0;
    uint64_t on_time = 0;
    for (uint64_t block = 0; block < blocks; ++block) {
        if (heard[block] == 0.0) {
            continue;
        }
        ++on_time;
        if (heard[block] != landed[block]) {
            ++wrong;
        }
    }

    EXPECT_EQ(torn.load(), 0U);
    EXPECT_EQ(wrong, 0U);
    EXPECT_GT(on_time, 0U);
}

}
