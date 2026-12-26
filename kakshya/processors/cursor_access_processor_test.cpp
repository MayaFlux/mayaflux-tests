#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/Processors/CursorAccessProcessor.hpp"
#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Kinesis/Tendency/TimeMap.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::CursorAccessProcessor;
    using Kakshya::DataVariant;
    using Kakshya::DynamicSoundStream;
    using Kakshya::OrganizationStrategy;
    using Kakshya::SoundStreamContainer;

    constexpr uint32_t k_cursor_access_processor_rate = 1000;
    constexpr uint32_t k_cursor_access_processor_channels = 2;
    constexpr uint64_t k_cursor_access_processor_frames = 16;
    constexpr uint64_t k_cursor_access_processor_block = 4;

    double cursor_access_processor_sample(uint64_t frame, uint32_t channel)
    {
        return 1.0 + 10.0 * static_cast<double>(frame) + static_cast<double>(channel);
    }

    std::vector<double> ramp(uint32_t channel, uint64_t first, uint64_t count)
    {
        std::vector<double> values;
        for (uint64_t f = first; f < first + count; ++f) {
            values.push_back(cursor_access_processor_sample(f, channel));
        }
        return values;
    }

    std::shared_ptr<DynamicSoundStream> make_stream(OrganizationStrategy organization, uint64_t frames = k_cursor_access_processor_frames, uint32_t channels = k_cursor_access_processor_channels)
    {
        auto stream = std::make_shared<DynamicSoundStream>(k_cursor_access_processor_rate, channels);
        stream->get_structure().organization = organization;

        if (organization == OrganizationStrategy::INTERLEAVED) {
            std::vector<double> flat;
            for (uint64_t f = 0; f < frames; ++f) {
                for (uint32_t c = 0; c < channels; ++c) {
                    flat.push_back(cursor_access_processor_sample(f, c));
                }
            }
            stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(flat) }, 0);
        } else {
            std::vector<std::vector<double>> columns;
            for (uint32_t c = 0; c < channels; ++c) {
                columns.push_back(ramp(c, 0, frames));
            }
            std::vector<std::span<const double>> spans(columns.begin(), columns.end());
            stream->write_frames(std::move(spans), 0);
        }
        return stream;
    }

    std::vector<double> channel_of(const std::vector<DataVariant>& pd, OrganizationStrategy organization, uint32_t channel, uint32_t channels = k_cursor_access_processor_channels)
    {
        if (organization == OrganizationStrategy::INTERLEAVED) {
            const auto& flat = std::get<std::vector<double>>(pd.at(0));
            std::vector<double> values;
            for (size_t f = 0; f * channels + channel < flat.size(); ++f) {
                values.push_back(flat[f * channels + channel]);
            }
            return values;
        }
        return std::get<std::vector<double>>(pd.at(channel));
    }

    class CursorAccessProcessorTest : public ::testing::TestWithParam<OrganizationStrategy> {
    protected:
        void SetUp() override
        {
            stream = make_stream(GetParam());
            processor = std::make_shared<CursorAccessProcessor>(k_cursor_access_processor_block);
        }

        void attach()
        {
            processor->on_attach(stream);
        }

        std::vector<double> run(uint32_t channel = 0)
        {
            processor->process(stream);
            return channel_of(stream->get_dynamic_data(processor->get_slot_index()), GetParam(), channel);
        }

        std::shared_ptr<DynamicSoundStream> stream;
        std::shared_ptr<CursorAccessProcessor> processor;
    };

    INSTANTIATE_TEST_SUITE_P(Organizations, CursorAccessProcessorTest,
        ::testing::Values(OrganizationStrategy::INTERLEAVED, OrganizationStrategy::PLANAR),
        [](const ::testing::TestParamInfo<OrganizationStrategy>& info) {
            return std::string(info.param == OrganizationStrategy::INTERLEAVED ? "Interleaved" : "Planar");
        });

    TEST_P(CursorAccessProcessorTest, StartsInactiveWithoutASlot)
    {
        EXPECT_FALSE(processor->is_active());
        EXPECT_FALSE(processor->is_processing());
        EXPECT_EQ(processor->get_slot_index(), std::numeric_limits<uint32_t>::max());
        EXPECT_EQ(processor->loop_count(), 0U);
    }

    TEST_P(CursorAccessProcessorTest, AttachingAllocatesADynamicSlotAndDetachingReleasesIt)
    {
        attach();

        const uint32_t slot = processor->get_slot_index();
        EXPECT_NE(slot, std::numeric_limits<uint32_t>::max());
        EXPECT_NO_THROW((void)stream->get_dynamic_data(slot));

        processor->on_detach(stream);

        EXPECT_EQ(stream->allocate_dynamic_slot(), slot);
    }

    TEST_P(CursorAccessProcessorTest, TwoProcessorsOnOneStreamGetIndependentSlots)
    {
        const auto other = std::make_shared<CursorAccessProcessor>(k_cursor_access_processor_block);

        attach();
        other->on_attach(stream);

        EXPECT_NE(processor->get_slot_index(), other->get_slot_index());
    }

    TEST_P(CursorAccessProcessorTest, AttachingToAnotherContainerKindIsRefused)
    {
        const auto plain = std::make_shared<SoundStreamContainer>(k_cursor_access_processor_rate, k_cursor_access_processor_channels);

        EXPECT_NO_THROW(processor->on_attach(plain));
        EXPECT_NO_THROW(processor->process(plain));
        EXPECT_NO_THROW(processor->on_detach(plain));

        EXPECT_EQ(processor->get_slot_index(), std::numeric_limits<uint32_t>::max());
    }

    TEST_P(CursorAccessProcessorTest, AnInactiveProcessorWritesSilenceAndDoesNotAdvance)
    {
        attach();

        EXPECT_EQ(run(0), std::vector<double>(k_cursor_access_processor_block, 0.0));
        EXPECT_EQ(run(1), std::vector<double>(k_cursor_access_processor_block, 0.0));

        EXPECT_EQ(processor->cursor(), 0U);
        EXPECT_FALSE(processor->is_active());
    }

    TEST_P(CursorAccessProcessorTest, TheLoopRegionDefaultsToTheWholeStream)
    {
        attach();

        EXPECT_EQ(processor->loop_start(), 0U);
        EXPECT_EQ(processor->loop_end(), k_cursor_access_processor_frames);
    }

    TEST_P(CursorAccessProcessorTest, ResettingActivatesAndReadsFromTheLoopStart)
    {
        processor->set_loop_region(2, 10);
        attach();

        processor->reset();

        EXPECT_TRUE(processor->is_active());
        EXPECT_EQ(run(0), ramp(0, 2, k_cursor_access_processor_block));
        EXPECT_EQ(processor->cursor(), 6U);
    }

    TEST_P(CursorAccessProcessorTest, EveryChannelOfTheBlockIsFilled)
    {
        attach();
        processor->reset();

        processor->process(stream);

        const auto& pd = stream->get_dynamic_data(processor->get_slot_index());
        EXPECT_EQ(channel_of(pd, GetParam(), 0), ramp(0, 0, k_cursor_access_processor_block));
        EXPECT_EQ(channel_of(pd, GetParam(), 1), ramp(1, 0, k_cursor_access_processor_block));
    }

    TEST_P(CursorAccessProcessorTest, ConsecutiveBlocksFollowOneAnother)
    {
        attach();
        processor->reset();

        EXPECT_EQ(run(0), ramp(0, 0, k_cursor_access_processor_block));
        EXPECT_EQ(run(0), ramp(0, 4, k_cursor_access_processor_block));
        EXPECT_EQ(run(0), ramp(0, 8, k_cursor_access_processor_block));
        EXPECT_EQ(run(0), ramp(0, 12, k_cursor_access_processor_block));
        EXPECT_EQ(processor->cursor(), 0U);
    }

    TEST_P(CursorAccessProcessorTest, AOneShotEndsAtTheLoopEndAndFiresTheCallbackOnce)
    {
        processor->set_loop_region(0, 8);
        int ended = 0;
        processor->set_on_end([&ended] { ++ended; });
        attach();
        processor->reset();

        run();
        EXPECT_TRUE(processor->is_active());
        EXPECT_EQ(ended, 0);
        EXPECT_EQ(run(), ramp(0, 4, k_cursor_access_processor_block));

        EXPECT_FALSE(processor->is_active());
        EXPECT_EQ(ended, 1);
        EXPECT_EQ(processor->cursor(), 0U);
        EXPECT_EQ(run(), std::vector<double>(k_cursor_access_processor_block, 0.0));
        EXPECT_EQ(ended, 1);
    }

    TEST_P(CursorAccessProcessorTest, AOneShotNeverPlaysPastItsLoopEnd)
    {
        processor->set_loop_region(0, 6);
        attach();
        processor->reset();

        run();
        const auto last = run();

        EXPECT_EQ(last, ramp(0, 4, 2));
        EXPECT_FALSE(processor->is_active());
    }

    TEST_P(CursorAccessProcessorTest, ABlockPastTheEndOfTheStreamIsShort)
    {
        stream = make_stream(GetParam(), 6);
        attach();
        processor->reset();

        run();
        EXPECT_EQ(run(0), ramp(0, 4, 2));
    }

    TEST_P(CursorAccessProcessorTest, LoopingWrapsToTheLoopStartAndKeepsPlaying)
    {
        processor->set_loop_region(0, 8);
        processor->set_looping(true);
        attach();
        processor->reset();

        run();
        EXPECT_EQ(run(), ramp(0, 4, k_cursor_access_processor_block));
        EXPECT_TRUE(processor->is_active());
        EXPECT_EQ(processor->cursor(), 0U);
        EXPECT_EQ(run(), ramp(0, 0, k_cursor_access_processor_block));
        EXPECT_TRUE(processor->is_active());
    }

    TEST_P(CursorAccessProcessorTest, ALoopEndPastTheStreamIsTreatedAsTheStreamEnd)
    {
        processor->set_loop_region(0, k_cursor_access_processor_frames + 5);
        processor->set_looping(true);
        attach();
        processor->reset();

        for (uint64_t block = 0; block < k_cursor_access_processor_frames / k_cursor_access_processor_block; ++block) {
            EXPECT_EQ(run(), ramp(0, block * k_cursor_access_processor_block, k_cursor_access_processor_block)) << block;
        }

        EXPECT_TRUE(processor->is_active());
        EXPECT_EQ(run(), ramp(0, 0, k_cursor_access_processor_block));
    }

    TEST_P(CursorAccessProcessorTest, AOneShotWithAnEndPastTheStreamStopsOnItsLastBlock)
    {
        processor->set_loop_region(0, k_cursor_access_processor_frames + 1);
        int ended = 0;
        processor->set_on_end([&ended] { ++ended; });
        attach();
        processor->reset();

        for (uint64_t block = 0; block < k_cursor_access_processor_frames / k_cursor_access_processor_block; ++block) {
            run();
        }

        EXPECT_FALSE(processor->is_active());
        EXPECT_EQ(ended, 1);
    }

    TEST_P(CursorAccessProcessorTest, ALoopCountStopsPlaybackAfterThatManyLoops)
    {
        processor->set_loop_region(0, 8);
        processor->set_looping(true);
        processor->set_loop_count(2);
        int ended = 0;
        processor->set_on_end([&ended] { ++ended; });
        attach();
        processor->reset();

        for (int i = 0; i < 3; ++i) {
            run();
            EXPECT_TRUE(processor->is_active()) << i;
        }
        run();

        EXPECT_FALSE(processor->is_active());
        EXPECT_EQ(ended, 1);
        EXPECT_EQ(processor->loop_count(), 2U);
    }

    TEST_P(CursorAccessProcessorTest, ResettingRestartsTheLoopCount)
    {
        processor->set_loop_region(0, 8);
        processor->set_looping(true);
        processor->set_loop_count(1);
        attach();
        processor->reset();
        run();
        run();
        ASSERT_FALSE(processor->is_active());

        processor->reset();

        EXPECT_TRUE(processor->is_active());
        EXPECT_EQ(run(), ramp(0, 0, k_cursor_access_processor_block));
    }

    TEST_P(CursorAccessProcessorTest, SpeedReadsFramesAtThatRateWithinEachBlock)
    {
        processor->set_speed(2.0);
        attach();
        processor->reset();

        std::vector<double> first;
        std::vector<double> second;
        for (uint64_t n = 0; n < k_cursor_access_processor_block; ++n) {
            first.push_back(cursor_access_processor_sample(2 * n, 0));
            second.push_back(cursor_access_processor_sample(8 + 2 * n, 0));
        }

        EXPECT_EQ(run(), first);
        EXPECT_EQ(processor->cursor(), 8U);
        EXPECT_EQ(run(), second);
    }

    TEST_P(CursorAccessProcessorTest, ASlowSpeedInterpolatesBetweenFrames)
    {
        processor->set_speed(0.5);
        attach();
        processor->reset();

        const auto at = [](double u) {
            const auto frame = static_cast<uint64_t>(std::floor(u));
            return cursor_access_processor_sample(frame, 0) + (u - std::floor(u)) * (cursor_access_processor_sample(frame + 1, 0) - cursor_access_processor_sample(frame, 0));
        };

        const auto first = run();
        const auto second = run();

        ASSERT_EQ(first.size(), k_cursor_access_processor_block);
        ASSERT_EQ(second.size(), k_cursor_access_processor_block);
        for (uint64_t n = 0; n < k_cursor_access_processor_block; ++n) {
            EXPECT_NEAR(first[n], at(0.5 * static_cast<double>(n)), 1e-9) << n;
            EXPECT_NEAR(second[n], at(2.0 + 0.5 * static_cast<double>(n)), 1e-9) << n;
        }
    }

    TEST_P(CursorAccessProcessorTest, ChangingTheSpeedWhilePlayingCarriesOnFromTheCursor)
    {
        attach();
        processor->reset();
        EXPECT_EQ(run(), ramp(0, 0, k_cursor_access_processor_block));

        processor->set_speed(2.0);

        const auto faster = run();
        ASSERT_EQ(faster.size(), k_cursor_access_processor_block);
        for (uint64_t n = 0; n < k_cursor_access_processor_block; ++n) {
            EXPECT_EQ(faster[n], cursor_access_processor_sample(4 + 2 * n, 0)) << n;
        }
        EXPECT_EQ(processor->cursor(), 12U);
    }

    TEST_P(CursorAccessProcessorTest, AOneShotAtSpeedEndsWithTheBlockThatReachedTheEnd)
    {
        int ended = 0;
        processor->set_on_end([&ended] { ++ended; });
        processor->set_speed(2.0);
        attach();
        processor->reset();

        run();
        EXPECT_TRUE(processor->is_active());
        run();

        EXPECT_FALSE(processor->is_active());
        EXPECT_EQ(ended, 1);
        EXPECT_EQ(run(), std::vector<double>(k_cursor_access_processor_block, 0.0));
    }

    TEST_P(CursorAccessProcessorTest, ALoopingVoiceAtSpeedWrapsInsideTheRegion)
    {
        processor->set_loop_region(0, 8);
        processor->set_looping(true);
        processor->set_speed(2.0);
        attach();
        processor->reset();

        const auto first = run();
        const auto second = run();

        EXPECT_EQ(first, second);
        EXPECT_TRUE(processor->is_active());
    }

    TEST_P(CursorAccessProcessorTest, TheLoopCountEndsAVoiceThatLoopsAtSpeed)
    {
        int ended = 0;
        processor->set_on_end([&ended] { ++ended; });
        processor->set_loop_region(0, 8);
        processor->set_looping(true);
        processor->set_loop_count(2);
        processor->set_speed(2.0);
        attach();
        processor->reset();

        run();
        EXPECT_TRUE(processor->is_active());
        run();

        EXPECT_FALSE(processor->is_active());
        EXPECT_EQ(ended, 1);
    }

    TEST_P(CursorAccessProcessorTest, ResettingDropsTheFractionalPosition)
    {
        processor->set_speed(0.625);
        attach();
        processor->reset();
        const auto first = run();
        run();
        run();

        processor->reset();

        EXPECT_EQ(run(), first);
    }

    TEST_P(CursorAccessProcessorTest, SubFrameAdvancesAccumulate)
    {
        processor->set_speed(0.625);
        attach();
        processor->reset();

        std::vector<uint64_t> cursors;
        for (int i = 0; i < 4; ++i) {
            run();
            cursors.push_back(processor->cursor());
        }

        EXPECT_EQ(cursors, (std::vector<uint64_t> { 2, 5, 7, 10 }));
    }

    TEST_P(CursorAccessProcessorTest, NonPositiveSpeedsAreIgnored)
    {
        processor->set_speed(2.0);
        processor->set_speed(0.0);
        processor->set_speed(-1.0);
        attach();
        processor->reset();

        run();

        EXPECT_EQ(processor->cursor(), 8U);
    }

    TEST_P(CursorAccessProcessorTest, StoppingKeepsTheCursorAndResettingRewinds)
    {
        attach();
        processor->reset();
        run();

        processor->stop();

        EXPECT_FALSE(processor->is_active());
        EXPECT_EQ(processor->cursor(), 4U);
        EXPECT_EQ(run(), std::vector<double>(k_cursor_access_processor_block, 0.0));
        EXPECT_EQ(processor->cursor(), 4U);

        processor->reset();
        EXPECT_EQ(processor->cursor(), 0U);
        EXPECT_TRUE(processor->is_active());
    }

    TEST_P(CursorAccessProcessorTest, TheBlockSizeCanChange)
    {
        attach();
        processor->reset();

        processor->set_frames_per_block(2);

        EXPECT_EQ(run(), ramp(0, 0, 2));
        EXPECT_EQ(processor->cursor(), 2U);
    }

    TEST_P(CursorAccessProcessorTest, AnInactiveBlockHasTheCurrentBlockSize)
    {
        attach();
        processor->set_frames_per_block(3);

        EXPECT_EQ(run(1), std::vector<double>(3, 0.0));
    }

    TEST_P(CursorAccessProcessorTest, TheLoopRegionIsInFramesNotSamples)
    {
        processor->set_loop_region(5, 9);
        attach();
        processor->reset();

        EXPECT_EQ(processor->loop_start(), 5U);
        EXPECT_EQ(processor->loop_end(), 9U);
        EXPECT_EQ(run(1), ramp(1, 5, k_cursor_access_processor_block));
    }

    void expect_near(const std::vector<double>& actual, const std::vector<double>& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-9) << i;
        }
    }

    class CursorTimeMapTest : public CursorAccessProcessorTest {
    protected:
        static std::shared_ptr<const Kinesis::TimeMap> map_of(std::function<double(double)> fn)
        {
            return std::make_shared<const Kinesis::TimeMap>(Kinesis::TimeMap {
                .fn = [fn = std::move(fn)](const double& t) { return fn(t); } });
        }

        void start_with(const std::shared_ptr<const Kinesis::TimeMap>& map, uint64_t region_end = k_cursor_access_processor_frames)
        {
            processor->set_loop_region(0, region_end);
            processor->set_time_map(map);
            attach();
            processor->reset();
        }
    };

    INSTANTIATE_TEST_SUITE_P(Organizations, CursorTimeMapTest,
        ::testing::Values(OrganizationStrategy::INTERLEAVED, OrganizationStrategy::PLANAR),
        [](const ::testing::TestParamInfo<OrganizationStrategy>& info) {
            return std::string(info.param == OrganizationStrategy::INTERLEAVED ? "Interleaved" : "Planar");
        });

    TEST_P(CursorTimeMapTest, ARealtimeMapReadsFramesLikeNormalSpeed)
    {
        start_with(map_of([](double t) { return t * k_cursor_access_processor_rate; }));

        expect_near(run(0), ramp(0, 0, k_cursor_access_processor_block));
        expect_near(run(0), ramp(0, 4, k_cursor_access_processor_block));
        expect_near(run(1), ramp(1, 8, k_cursor_access_processor_block));
    }

    TEST_P(CursorTimeMapTest, FractionalPositionsInterpolateLinearly)
    {
        start_with(map_of([](double t) { return t * k_cursor_access_processor_rate * 0.5; }));

        const auto out = run(0);

        expect_near(out, (std::vector<double> { cursor_access_processor_sample(0, 0), cursor_access_processor_sample(0, 0) + 5.0, cursor_access_processor_sample(1, 0), cursor_access_processor_sample(1, 0) + 5.0 }));
    }

    TEST_P(CursorTimeMapTest, AReversingMapPlaysBackwards)
    {
        start_with(map_of([](double t) { return 15.0 - t * k_cursor_access_processor_rate; }));

        expect_near(run(0), (std::vector<double> { cursor_access_processor_sample(15, 0), cursor_access_processor_sample(14, 0), cursor_access_processor_sample(13, 0), cursor_access_processor_sample(12, 0) }));
        expect_near(run(0), (std::vector<double> { cursor_access_processor_sample(11, 0), cursor_access_processor_sample(10, 0), cursor_access_processor_sample(9, 0), cursor_access_processor_sample(8, 0) }));
    }

    TEST_P(CursorTimeMapTest, AFixedPositionHoldsOneFrame)
    {
        start_with(map_of([](double) { return 3.0; }));

        expect_near(run(1), std::vector<double>(k_cursor_access_processor_block, cursor_access_processor_sample(3, 1)));
    }

    TEST_P(CursorTimeMapTest, LeavingTheRegionEndsTheVoiceAfterTheFramesInside)
    {
        int ended = 0;
        processor->set_on_end([&ended] { ++ended; });
        start_with(map_of([](double t) { return t * k_cursor_access_processor_rate + 14.0; }));

        const auto out = run(0);

        expect_near(out, (std::vector<double> { cursor_access_processor_sample(14, 0), cursor_access_processor_sample(15, 0), 0.0, 0.0 }));
        EXPECT_FALSE(processor->is_active());
        EXPECT_EQ(ended, 1);
        expect_near(run(0), std::vector<double>(k_cursor_access_processor_block, 0.0));
    }

    TEST_P(CursorTimeMapTest, ALoopingMapWrapsInsideTheRegion)
    {
        processor->set_looping(true);
        start_with(map_of([](double t) { return t * k_cursor_access_processor_rate; }), 8);

        run();
        expect_near(run(0), ramp(0, 4, k_cursor_access_processor_block));
        expect_near(run(0), ramp(0, 0, k_cursor_access_processor_block));
        EXPECT_TRUE(processor->is_active());
    }

    TEST_P(CursorTimeMapTest, TheLoopCountEndsALoopingMapAfterThatManyWraps)
    {
        int ended = 0;
        processor->set_on_end([&ended] { ++ended; });
        processor->set_looping(true);
        processor->set_loop_count(2);
        start_with(map_of([](double t) { return 2.0 * t * k_cursor_access_processor_rate; }), 8);

        run();
        EXPECT_TRUE(processor->is_active());
        run();

        EXPECT_FALSE(processor->is_active());
        EXPECT_EQ(ended, 1);
    }

    TEST_P(CursorTimeMapTest, AMapThatStaysInsideTheRegionNeverUsesUpTheLoopCount)
    {
        processor->set_looping(true);
        processor->set_loop_count(1);
        start_with(map_of([](double t) { return 4.0 + 3.0 * std::sin(10.0 * t); }), 8);

        for (int i = 0; i < 20; ++i) {
            run();
        }

        EXPECT_TRUE(processor->is_active());
    }

    TEST_P(CursorTimeMapTest, ReversingPastTheRegionStartCountsAsAPass)
    {
        int ended = 0;
        processor->set_on_end([&ended] { ++ended; });
        processor->set_looping(true);
        processor->set_loop_count(1);
        start_with(map_of([](double t) { return 2.0 - 2.0 * t * k_cursor_access_processor_rate; }), 8);

        run();

        EXPECT_FALSE(processor->is_active());
        EXPECT_EQ(ended, 1);
    }

    TEST_P(CursorTimeMapTest, WithoutALoopCountAMapLoopsForever)
    {
        processor->set_looping(true);
        start_with(map_of([](double t) { return 2.0 * t * k_cursor_access_processor_rate; }), 8);

        for (int i = 0; i < 20; ++i) {
            run();
        }

        EXPECT_TRUE(processor->is_active());
    }

    TEST_P(CursorTimeMapTest, ADifferentMapRestartsTheClockButTheSameMapDoesNot)
    {
        const auto map = map_of([](double t) { return t * k_cursor_access_processor_rate; });
        start_with(map);
        run();
        run();

        processor->set_time_map(map);
        expect_near(run(0), ramp(0, 8, k_cursor_access_processor_block));

        processor->set_time_map(map_of([](double t) { return t * k_cursor_access_processor_rate; }));
        expect_near(run(0), ramp(0, 0, k_cursor_access_processor_block));
    }

    TEST_P(CursorTimeMapTest, ResettingRestartsTheClock)
    {
        start_with(map_of([](double t) { return t * k_cursor_access_processor_rate; }));
        run();
        run();

        processor->reset();

        expect_near(run(0), ramp(0, 0, k_cursor_access_processor_block));
    }

    TEST_P(CursorTimeMapTest, ClearingTheMapGoesBackToSpeedReading)
    {
        start_with(map_of([](double t) { return t * k_cursor_access_processor_rate; }));
        run();

        processor->set_time_map(nullptr);

        expect_near(run(0), ramp(0, 4, k_cursor_access_processor_block));
    }

    TEST_P(CursorTimeMapTest, ARepeatRestartsTheMapEveryLength)
    {
        start_with(map_of([](double t) { return t * k_cursor_access_processor_rate; }));
        processor->set_repeat(map_of([](double) { return 0.004; }));

        expect_near(run(0), ramp(0, 0, k_cursor_access_processor_block));
        expect_near(run(0), ramp(0, 0, k_cursor_access_processor_block));
    }

    TEST_P(CursorTimeMapTest, ARepeatShorterThanTheBlockRepeatsInsideIt)
    {
        start_with(map_of([](double t) { return t * k_cursor_access_processor_rate; }));
        processor->set_repeat(map_of([](double) { return 0.002; }));

        expect_near(run(0), (std::vector<double> { cursor_access_processor_sample(0, 0), cursor_access_processor_sample(1, 0), cursor_access_processor_sample(0, 0), cursor_access_processor_sample(1, 0) }));
    }

    TEST_P(CursorTimeMapTest, ClearingTheRepeatLetsTheMapRunOn)
    {
        start_with(map_of([](double t) { return t * k_cursor_access_processor_rate; }));
        processor->set_repeat(map_of([](double) { return 0.004; }));
        run();
        run();

        processor->set_repeat(nullptr);

        expect_near(run(0), ramp(0, 8, k_cursor_access_processor_block));
    }

    TEST_P(CursorTimeMapTest, AnEmptyRegionEndsTheVoiceWithSilence)
    {
        int ended = 0;
        processor->set_on_end([&ended] { ++ended; });
        processor->set_loop_region(5, 5);
        processor->set_time_map(map_of([](double t) { return t * k_cursor_access_processor_rate; }));
        attach();
        processor->reset();

        expect_near(run(0), std::vector<double>(k_cursor_access_processor_block, 0.0));

        EXPECT_FALSE(processor->is_active());
        EXPECT_EQ(ended, 1);
    }

    struct CursorAccessProcessorStreamShape {
        OrganizationStrategy organization;
        uint32_t channels;
    };

    class CursorAccessProcessorShapeTest : public ::testing::TestWithParam<CursorAccessProcessorStreamShape> {
    protected:
        void SetUp() override
        {
            processor = std::make_shared<CursorAccessProcessor>(k_cursor_access_processor_block);
        }

        [[nodiscard]] OrganizationStrategy organization() const { return GetParam().organization; }
        [[nodiscard]] uint32_t channels() const { return GetParam().channels; }

        static std::shared_ptr<const Kinesis::TimeMap> map_of(std::function<double(double)> fn)
        {
            return std::make_shared<const Kinesis::TimeMap>(Kinesis::TimeMap {
                .fn = [fn = std::move(fn)](const double& t) { return fn(t); } });
        }

        void make_written_stream(uint64_t frames = k_cursor_access_processor_frames)
        {
            stream = make_stream(organization(), frames, channels());
        }

        void make_ring(uint64_t capacity)
        {
            stream = std::make_shared<DynamicSoundStream>(k_cursor_access_processor_rate, channels());
            stream->get_structure().organization = organization();
            stream->enable_circular_buffer(capacity);
        }

        void append(uint64_t first, uint64_t count)
        {
            for (uint32_t c = 0; c < channels(); ++c) {
                const auto values = ramp(c, first, count);
                stream->append_frames(std::span<const double>(values), c);
            }
        }

        void start()
        {
            processor->on_attach(stream);
            processor->reset();
        }

        void run() { processor->process(stream); }

        [[nodiscard]] std::vector<double> block_of(uint32_t channel) const
        {
            return channel_of(stream->get_dynamic_data(processor->get_slot_index()), organization(), channel, channels());
        }

        void expect_block(uint64_t first) const
        {
            for (uint32_t c = 0; c < channels(); ++c) {
                expect_near(block_of(c), ramp(c, first, k_cursor_access_processor_block));
            }
        }

        std::shared_ptr<DynamicSoundStream> stream;
        std::shared_ptr<CursorAccessProcessor> processor;
    };

    INSTANTIATE_TEST_SUITE_P(Shapes, CursorAccessProcessorShapeTest,
        ::testing::Values(
            CursorAccessProcessorStreamShape { OrganizationStrategy::INTERLEAVED, 1 },
            CursorAccessProcessorStreamShape { OrganizationStrategy::INTERLEAVED, 2 },
            CursorAccessProcessorStreamShape { OrganizationStrategy::INTERLEAVED, 3 },
            CursorAccessProcessorStreamShape { OrganizationStrategy::PLANAR, 1 },
            CursorAccessProcessorStreamShape { OrganizationStrategy::PLANAR, 2 },
            CursorAccessProcessorStreamShape { OrganizationStrategy::PLANAR, 3 }),
        [](const ::testing::TestParamInfo<CursorAccessProcessorStreamShape>& info) {
            return std::string(info.param.organization == OrganizationStrategy::INTERLEAVED ? "Interleaved" : "Planar")
                + std::to_string(info.param.channels) + "ch";
        });

    TEST_P(CursorAccessProcessorShapeTest, EveryChannelOfSuccessiveBlocksIsFilled)
    {
        make_written_stream();
        start();

        run();
        expect_block(0);
        run();
        expect_block(k_cursor_access_processor_block);
    }

    TEST_P(CursorAccessProcessorShapeTest, AnInactiveBlockIsSilentInEveryChannel)
    {
        make_written_stream();
        processor->on_attach(stream);

        run();

        for (uint32_t c = 0; c < channels(); ++c) {
            EXPECT_EQ(block_of(c), std::vector<double>(k_cursor_access_processor_block, 0.0)) << c;
        }
    }

    TEST_P(CursorAccessProcessorShapeTest, AMappedReadFillsEveryChannel)
    {
        make_written_stream();
        processor->set_loop_region(0, k_cursor_access_processor_frames);
        processor->set_time_map(map_of([](double t) { return t * k_cursor_access_processor_rate; }));
        start();

        run();
        expect_block(0);
        run();
        expect_block(k_cursor_access_processor_block);
    }

    TEST_P(CursorAccessProcessorShapeTest, ALaggedTapTrailsAWriteHeadThatWrapsTheRing)
    {
        constexpr uint64_t ring = 16;
        constexpr double lag = 8.0;
        make_ring(ring);
        append(0, 8);
        const auto origin = static_cast<double>(stream->get_write_head(0));
        processor->set_loop_region(0, ring);
        processor->set_looping(true);
        processor->set_time_map(std::make_shared<const Kinesis::TimeMap>(
            Kinesis::TimeMaps::lagged(origin, k_cursor_access_processor_rate, Kinesis::TimeMap { .fn = [](const double&) { return lag; } })));
        start();

        for (uint64_t block = 0; block < 7; ++block) {
            append(8 + block * k_cursor_access_processor_block, k_cursor_access_processor_block);
            run();
            expect_block(block * k_cursor_access_processor_block);
            if (HasFatalFailure()) {
                return;
            }
        }
    }

} // namespace
} // namespace MayaFlux::Test
