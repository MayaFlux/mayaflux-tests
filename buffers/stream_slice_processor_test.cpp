#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/Container/StreamSliceProcessor.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::AudioBuffer;
    using Buffers::StreamSliceProcessor;
    using Kakshya::DynamicSoundStream;
    using Kakshya::OrganizationStrategy;
    using Kakshya::StreamSlice;

    constexpr uint32_t k_stream_slice_processor_rate = 1000;
    constexpr uint32_t k_channels = 2;
    constexpr uint64_t k_frames = 16;
    constexpr uint32_t k_stream_slice_processor_block = 4;

    double stream_slice_processor_sample(uint64_t frame, uint32_t channel)
    {
        return 1.0 + 10.0 * static_cast<double>(frame) + static_cast<double>(channel);
    }

    std::vector<double> stream_slice_processor_ramp(uint32_t channel, uint64_t first, uint64_t count, double scale = 1.0)
    {
        std::vector<double> values;
        for (uint64_t f = first; f < first + count; ++f) {
            values.push_back(scale * stream_slice_processor_sample(f, channel));
        }
        return values;
    }

    std::vector<double> sum(const std::vector<double>& a, const std::vector<double>& b)
    {
        std::vector<double> total(a.size());
        std::ranges::transform(a, b, total.begin(), std::plus<> {});
        return total;
    }

    void expect_near(const std::vector<double>& actual, const std::vector<double>& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-9) << i;
        }
    }

    std::shared_ptr<DynamicSoundStream> make_stream(OrganizationStrategy organization)
    {
        auto stream = std::make_shared<DynamicSoundStream>(k_stream_slice_processor_rate, k_channels);
        stream->get_structure().organization = organization;

        if (organization == OrganizationStrategy::INTERLEAVED) {
            std::vector<double> flat;
            for (uint64_t f = 0; f < k_frames; ++f) {
                for (uint32_t c = 0; c < k_channels; ++c) {
                    flat.push_back(stream_slice_processor_sample(f, c));
                }
            }
            stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(flat) }, 0);
        } else {
            std::vector<std::vector<double>> columns;
            for (uint32_t c = 0; c < k_channels; ++c) {
                columns.push_back(stream_slice_processor_ramp(c, 0, k_frames));
            }
            std::vector<std::span<const double>> spans(columns.begin(), columns.end());
            stream->write_frames(std::move(spans), 0);
        }
        return stream;
    }

    std::shared_ptr<AudioBuffer> make_buffer(uint32_t channel)
    {
        auto buffer = std::make_shared<AudioBuffer>(channel, k_stream_slice_processor_block);
        buffer->resize(k_stream_slice_processor_block);
        return buffer;
    }

    class StreamSliceProcessorTest : public ::testing::TestWithParam<OrganizationStrategy> {
    protected:
        void SetUp() override
        {
            stream = make_stream(GetParam());
            buffer = make_buffer(0);
            processor = std::make_shared<StreamSliceProcessor>();
            processor->on_attach(buffer);
        }

        std::vector<double> play()
        {
            processor->processing_function(buffer);
            return buffer->get_data();
        }

        std::shared_ptr<DynamicSoundStream> stream;
        std::shared_ptr<AudioBuffer> buffer;
        std::shared_ptr<StreamSliceProcessor> processor;
    };

    INSTANTIATE_TEST_SUITE_P(Organizations, StreamSliceProcessorTest,
        ::testing::Values(OrganizationStrategy::INTERLEAVED, OrganizationStrategy::PLANAR),
        [](const ::testing::TestParamInfo<OrganizationStrategy>& info) {
            return std::string(info.param == OrganizationStrategy::INTERLEAVED ? "Interleaved" : "Planar");
        });

    TEST_P(StreamSliceProcessorTest, IsCompatibleWithAudioBuffersOnly)
    {
        EXPECT_TRUE(processor->is_compatible_with(buffer));
        EXPECT_FALSE(processor->is_compatible_with(nullptr));
    }

    TEST_P(StreamSliceProcessorTest, StartsWithNoSlots)
    {
        EXPECT_EQ(processor->slot_count(), 0U);
        EXPECT_FALSE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, LoadingBeforeAttachmentIsIgnored)
    {
        StreamSliceProcessor unattached;

        unattached.load(0, StreamSlice::from_stream(stream));

        EXPECT_EQ(unattached.slot_count(), 0U);
        EXPECT_EQ(stream->allocate_dynamic_slot(), 0U);
    }

    TEST_P(StreamSliceProcessorTest, LoadingASliceWithoutAStreamIsIgnored)
    {
        processor->load(0, StreamSlice {});

        EXPECT_EQ(processor->slot_count(), 0U);
    }

    TEST_P(StreamSliceProcessorTest, LoadedSlotsAreInactiveAndKnowTheirIndex)
    {
        StreamSlice slice = StreamSlice::from_stream(stream);
        slice.active = true;

        processor->load(0, slice);

        EXPECT_EQ(processor->slot_count(), 1U);
        EXPECT_FALSE(processor->slice(0).active);
        EXPECT_EQ(processor->slice(0).index, 0U);
        EXPECT_FALSE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, LoadingPastTheEndGrowsThePoolToThatIndex)
    {
        processor->load(2, StreamSlice::from_stream(stream));

        EXPECT_EQ(processor->slot_count(), 3U);
        EXPECT_EQ(processor->slice(2).index, 2U);
        EXPECT_EQ(processor->slice(2).stream, stream);
    }

    TEST_P(StreamSliceProcessorTest, AnInactiveProcessorWritesSilence)
    {
        processor->load(0, StreamSlice::from_stream(stream));
        std::ranges::fill(buffer->get_data(), 7.0);

        EXPECT_EQ(play(), std::vector<double>(k_stream_slice_processor_block, 0.0));
    }

    TEST_P(StreamSliceProcessorTest, BindingPlaysTheSliceFromItsFirstFrame)
    {
        processor->load(0, StreamSlice::from_frame_range(stream, 4, 11));

        processor->bind(0);

        EXPECT_TRUE(processor->any_active());
        expect_near(play(), stream_slice_processor_ramp(0, 4, k_stream_slice_processor_block));
        expect_near(play(), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, AOneShotPlaysItsWholeRegionThenStopsAndReportsTheSlot)
    {
        std::vector<size_t> ended;
        processor->set_on_end([&ended](size_t index) { ended.push_back(index); });
        processor->load(0, StreamSlice::from_frame_range(stream, 4, 11));
        processor->bind(0);

        play();
        EXPECT_TRUE(ended.empty());
        expect_near(play(), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block));

        EXPECT_EQ(ended, (std::vector<size_t> { 0 }));
        EXPECT_FALSE(processor->any_active());
        EXPECT_FALSE(processor->slice(0).active);
        EXPECT_EQ(play(), std::vector<double>(k_stream_slice_processor_block, 0.0));
    }

    TEST_P(StreamSliceProcessorTest, AOneShotPlaysItsLastFrameAndNothingBeyond)
    {
        processor->load(0, StreamSlice::from_frame_range(stream, 0, 5));
        processor->bind(0);

        play();
        const auto last = play();

        expect_near(last, (std::vector<double> { stream_slice_processor_sample(4, 0), stream_slice_processor_sample(5, 0), 0.0, 0.0 }));
        EXPECT_FALSE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, ASliceOfOneFramePlaysThatFrame)
    {
        processor->load(0, StreamSlice::from_frame_range(stream, 3, 3));
        processor->bind(0);

        expect_near(play(), (std::vector<double> { stream_slice_processor_sample(3, 0), 0.0, 0.0, 0.0 }));
        EXPECT_FALSE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, BindingAgainRestartsFromTheRegionStart)
    {
        processor->load(0, StreamSlice::from_frame_range(stream, 2, 13));
        processor->bind(0);
        play();

        processor->bind(0);

        expect_near(play(), stream_slice_processor_ramp(0, 2, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, UnbindingSilencesTheSlot)
    {
        processor->load(0, StreamSlice::from_stream(stream));
        processor->bind(0);
        play();

        processor->unbind(0);

        EXPECT_FALSE(processor->any_active());
        EXPECT_EQ(play(), std::vector<double>(k_stream_slice_processor_block, 0.0));
    }

    TEST_P(StreamSliceProcessorTest, MissingSlotsAreIgnoredWhenBoundOrUnbound)
    {
        EXPECT_NO_THROW(processor->bind(5));
        EXPECT_NO_THROW(processor->unbind(5));
        EXPECT_FALSE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, TheBuffersChannelSelectsTheStreamChannel)
    {
        const auto second = make_buffer(1);
        StreamSliceProcessor other;
        other.on_attach(second);
        other.load(0, StreamSlice::from_stream(stream));
        other.bind(0);

        other.processing_function(second);

        expect_near(second->get_data(), stream_slice_processor_ramp(1, 0, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, ASourceChannelOverridesTheBuffersChannel)
    {
        StreamSlice slice = StreamSlice::from_stream(stream);
        slice.with_source_channel(1);
        processor->load(0, slice);
        processor->bind(0);

        expect_near(play(), stream_slice_processor_ramp(1, 0, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, ScaleMultipliesTheOutput)
    {
        StreamSlice slice = StreamSlice::from_stream(stream);
        slice.with_scale(0.5);
        processor->load(0, slice);
        processor->bind(0);

        expect_near(play(), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block, 0.5));
    }

    TEST_P(StreamSliceProcessorTest, ActiveSlotsAreMixedIntoTheBuffer)
    {
        processor->load(0, StreamSlice::from_frame_range(stream, 0, 3));
        processor->load(1, StreamSlice::from_frame_range(stream, 8, 11));
        processor->bind(0);
        processor->bind(1);

        expect_near(play(), sum(stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block)));
    }

    TEST_P(StreamSliceProcessorTest, OnlyBoundSlotsContributeToTheMix)
    {
        processor->load(0, StreamSlice::from_frame_range(stream, 0, 3));
        processor->load(1, StreamSlice::from_frame_range(stream, 8, 11));
        processor->bind(1);

        expect_near(play(), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, EachSlotEndsOnItsOwnAndReportsItsIndex)
    {
        std::vector<size_t> ended;
        processor->set_on_end([&ended](size_t index) { ended.push_back(index); });
        processor->load(0, StreamSlice::from_frame_range(stream, 0, 3));
        processor->load(1, StreamSlice::from_frame_range(stream, 0, 7));
        processor->bind(0);
        processor->bind(1);

        play();
        EXPECT_EQ(ended, (std::vector<size_t> { 0 }));
        EXPECT_TRUE(processor->any_active());
        play();

        EXPECT_EQ(ended, (std::vector<size_t> { 0, 1 }));
        EXPECT_FALSE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, ALoopingSliceKeepsPlaying)
    {
        StreamSlice slice = StreamSlice::from_frame_range(stream, 0, 7);
        slice.with_looping(true);
        processor->load(0, slice);
        processor->bind(0);

        expect_near(play(), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block));
        expect_near(play(), stream_slice_processor_ramp(0, 4, k_stream_slice_processor_block));
        expect_near(play(), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block));
        EXPECT_TRUE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, ASliceEndingOnePastTheLastFrameStillLoopsTheWholeStream)
    {
        StreamSlice slice = StreamSlice::from_frame_range(stream, 0, k_frames);
        slice.with_looping(true);
        processor->load(0, slice);
        processor->bind(0);

        for (uint64_t block = 0; block < k_frames / k_stream_slice_processor_block; ++block) {
            expect_near(play(), stream_slice_processor_ramp(0, block * k_stream_slice_processor_block, k_stream_slice_processor_block));
        }

        EXPECT_TRUE(processor->any_active());
        expect_near(play(), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, ASliceEndingOnePastTheLastFrameStopsOnItsLastBlock)
    {
        int ended = 0;
        processor->set_on_end([&ended](size_t) { ++ended; });
        processor->load(0, StreamSlice::from_frame_range(stream, 0, k_frames));
        processor->bind(0);

        for (uint64_t block = 0; block < k_frames / k_stream_slice_processor_block; ++block) {
            play();
        }

        EXPECT_EQ(ended, 1);
        EXPECT_FALSE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, AWholeStreamSliceLoopsAcrossItsLastFrame)
    {
        StreamSlice slice = StreamSlice::from_stream(stream);
        slice.with_looping(true);
        processor->load(0, slice);
        processor->bind(0);

        for (uint64_t block = 0; block < k_frames / k_stream_slice_processor_block; ++block) {
            play();
        }

        expect_near(play(), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block));
        EXPECT_TRUE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, AWholeStreamSliceIncludesItsLastFrame)
    {
        processor->load(0, StreamSlice::from_stream(stream));
        processor->bind(0);

        for (uint64_t block = 0; block + 1 < k_frames / k_stream_slice_processor_block; ++block) {
            play();
        }

        expect_near(play(), stream_slice_processor_ramp(0, k_frames - k_stream_slice_processor_block, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, ALoopCountStopsALoopingSlice)
    {
        int ended = 0;
        processor->set_on_end([&ended](size_t) { ++ended; });
        StreamSlice slice = StreamSlice::from_frame_range(stream, 0, 7);
        slice.with_looping(true).with_loop_count(2);
        processor->load(0, slice);
        processor->bind(0);

        for (int i = 0; i < 3; ++i) {
            play();
            EXPECT_TRUE(processor->any_active()) << i;
        }
        play();

        EXPECT_FALSE(processor->any_active());
        EXPECT_EQ(ended, 1);
    }

    TEST_P(StreamSliceProcessorTest, EditsToTheSliceTakeEffectOnTheNextBlock)
    {
        processor->load(0, StreamSlice::from_stream(stream));
        processor->bind(0);
        expect_near(play(), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block));

        processor->slice(0).with_speed(2.0);

        expect_near(play(), { stream_slice_processor_sample(4, 0), stream_slice_processor_sample(6, 0), stream_slice_processor_sample(8, 0), stream_slice_processor_sample(10, 0) });
        expect_near(play(), { stream_slice_processor_sample(12, 0), stream_slice_processor_sample(14, 0), 0.0, 0.0 });
        EXPECT_FALSE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, ATimeMapDrivesThePlayback)
    {
        StreamSlice slice = StreamSlice::from_stream(stream);
        slice.with_time_map(Kinesis::TimeMap { .fn = [](const double& t) { return t * k_stream_slice_processor_rate; } });
        processor->load(0, slice);
        processor->bind(0);

        expect_near(play(), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block));
        expect_near(play(), stream_slice_processor_ramp(0, 4, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, LoadingASlotAgainReplacesItAndKeepsOneStreamSlot)
    {
        processor->load(0, StreamSlice::from_stream(stream));
        processor->load(0, StreamSlice::from_frame_range(stream, 8, 15));
        processor->bind(0);

        expect_near(play(), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block));
        EXPECT_EQ(stream->allocate_dynamic_slot(), 1U);
    }

    TEST_P(StreamSliceProcessorTest, DetachingReleasesTheStreamSlotsAndClearsTheSlices)
    {
        processor->load(0, StreamSlice::from_stream(stream));
        processor->bind(0);

        processor->on_detach(buffer);

        EXPECT_EQ(processor->slice(0).stream, nullptr);
        EXPECT_FALSE(processor->any_active());
        EXPECT_EQ(stream->allocate_dynamic_slot(), 0U);
    }

    TEST_P(StreamSliceProcessorTest, TwoProcessorsPlayOneStreamIndependently)
    {
        const auto second_buffer = make_buffer(0);
        StreamSliceProcessor other;
        other.on_attach(second_buffer);
        processor->load(0, StreamSlice::from_stream(stream));
        other.load(0, StreamSlice::from_stream(stream));
        processor->bind(0);
        other.bind(0);

        play();
        play();
        other.processing_function(second_buffer);

        expect_near(second_buffer->get_data(), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block));
        expect_near(play(), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block));
    }

    Kakshya::Region stream_slice_processor_region(const std::shared_ptr<DynamicSoundStream>& stream, uint64_t first, uint64_t last)
    {
        return StreamSlice::from_frame_range(stream, first, last).region;
    }

    std::vector<double> stream_slice_processor_faded(uint64_t first, std::vector<double> gains)
    {
        for (size_t i = 0; i < gains.size(); ++i) {
            gains[i] *= stream_slice_processor_sample(first + i, 0);
        }
        return gains;
    }

    TEST_P(StreamSliceProcessorTest, StartWithNoSlotLoadedStartsNothing)
    {
        EXPECT_FALSE(processor->start(stream_slice_processor_region(stream, 0, 3)));
        EXPECT_FALSE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, StartTakesAnIdleSlotBeforeASoundingOne)
    {
        processor->load(0, StreamSlice::from_stream(stream).with_looping(true));
        processor->load(1, StreamSlice::from_stream(stream));
        processor->bind(0);

        EXPECT_EQ(processor->start(stream_slice_processor_region(stream, 8, 11)), 1U);
    }

    TEST_P(StreamSliceProcessorTest, StartTakesTheSlotStartedLongestAgoWhenNoneIsIdle)
    {
        for (size_t i = 0; i < 3; ++i) {
            processor->load(i, StreamSlice::from_stream(stream).with_looping(true));
        }
        processor->bind(1);
        processor->bind(0);
        processor->bind(2);

        EXPECT_EQ(processor->start(stream_slice_processor_region(stream, 0, 3)), 1U);
        EXPECT_EQ(processor->start(stream_slice_processor_region(stream, 0, 3)), 0U);
        EXPECT_EQ(processor->start(stream_slice_processor_region(stream, 0, 3)), 2U);
        EXPECT_EQ(processor->start(stream_slice_processor_region(stream, 0, 3)), 1U);
    }

    TEST_P(StreamSliceProcessorTest, StartReadsTheRegionWithWhatTheLoadedSliceCarries)
    {
        processor->load(0, StreamSlice::from_frame_range(stream, 0, 3).with_scale(0.5));

        processor->start(stream_slice_processor_region(stream, 8, 11));

        expect_near(play(), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block, 0.5));
        EXPECT_EQ(play(), std::vector<double>(k_stream_slice_processor_block, 0.0));
        EXPECT_FALSE(processor->any_active());
    }

    TEST_P(StreamSliceProcessorTest, StartAtALevelSetsTheScaleOfThatReading)
    {
        processor->load(0, StreamSlice::from_frame_range(stream, 0, 3).with_scale(0.5));

        processor->start(stream_slice_processor_region(stream, 8, 11), 0, 0.25);

        expect_near(play(), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block, 0.25));
    }

    TEST_P(StreamSliceProcessorTest, StartWithAnOffsetBeginsThatManyFramesIn)
    {
        processor->load(0, StreamSlice::from_frame_range(stream, 0, 3));

        processor->start(stream_slice_processor_region(stream, 8, 15), 2);

        expect_near(play(), { 0.0, 0.0, stream_slice_processor_sample(8, 0), stream_slice_processor_sample(9, 0) });
        expect_near(play(), stream_slice_processor_ramp(0, 10, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, ASoundingSlotTakenWithoutAReleaseIsCut)
    {
        processor->load(0, StreamSlice::from_stream(stream).with_looping(true));
        processor->bind(0);
        play();

        processor->start(stream_slice_processor_region(stream, 8, 15));

        expect_near(play(), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, ASoundingSlotTakenWithAReleaseFadesUnderTheNewReading)
    {
        processor->load(0, StreamSlice::from_stream(stream).with_looping(true));
        processor->set_release(4);
        processor->bind(0);
        play();

        processor->start(stream_slice_processor_region(stream, 8, 15));

        expect_near(play(), sum(stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block), stream_slice_processor_faded(4, { 1.0, 0.75, 0.5, 0.25 })));
        expect_near(play(), stream_slice_processor_ramp(0, 12, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, AReleaseBeginsOnTheNewReadingsFirstFrame)
    {
        processor->set_release(4);
        processor->load(0, StreamSlice::from_stream(stream).with_looping(true));
        processor->bind(0);
        play();

        processor->start(stream_slice_processor_region(stream, 8, 15), 2);

        expect_near(play(), sum({ 0.0, 0.0, stream_slice_processor_sample(8, 0), stream_slice_processor_sample(9, 0) }, stream_slice_processor_faded(4, { 1.0, 1.0, 1.0, 0.75 })));
        expect_near(play(), sum(stream_slice_processor_ramp(0, 10, k_stream_slice_processor_block), stream_slice_processor_faded(8, { 0.5, 0.25, 0.0, 0.0 })));
    }

    TEST_P(StreamSliceProcessorTest, AFadingReadingThatEndsDoesNotEndTheSlot)
    {
        std::vector<size_t> ended;
        processor->set_on_end([&ended](size_t index) { ended.push_back(index); });
        processor->set_release(8);
        processor->load(0, StreamSlice::from_frame_range(stream, 0, 5));
        processor->bind(0);
        play();

        processor->start(stream_slice_processor_region(stream, 8, 15));

        expect_near(play(), sum(stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block), stream_slice_processor_faded(4, { 1.0, 0.875, 0.0, 0.0 })));
        EXPECT_TRUE(ended.empty());
        EXPECT_TRUE(processor->slice(0).active);
    }

    TEST_P(StreamSliceProcessorTest, AReadingStillFadingKeepsTheProcessorActive)
    {
        processor->set_release(8);
        processor->load(0, StreamSlice::from_stream(stream));
        processor->bind(0);
        play();

        processor->start(stream_slice_processor_region(stream, 0, 1));
        play();

        EXPECT_FALSE(processor->slice(0).active);
        EXPECT_TRUE(processor->any_active());
        expect_near(play(), stream_slice_processor_faded(8, { 0.5, 0.375, 0.25, 0.125 }));
        EXPECT_FALSE(processor->any_active());
        EXPECT_EQ(play(), std::vector<double>(k_stream_slice_processor_block, 0.0));
    }

    TEST_P(StreamSliceProcessorTest, ASlotTakenBeforeItSoundedHasNothingToFade)
    {
        processor->set_release(4);
        processor->load(0, StreamSlice::from_stream(stream).with_looping(true));
        processor->start(stream_slice_processor_region(stream, 0, 3), 2 * k_stream_slice_processor_block);

        processor->start(stream_slice_processor_region(stream, 8, 15));

        expect_near(play(), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, BindingASoundingSlotCutsItWhateverTheRelease)
    {
        processor->set_release(4);
        processor->load(0, StreamSlice::from_stream(stream).with_looping(true));
        processor->bind(0);
        play();

        processor->bind(0);

        expect_near(play(), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, AReleaseHoldsASecondStreamSlotForEachLoadedSlot)
    {
        processor->load(0, StreamSlice::from_stream(stream));

        processor->set_release(4);

        EXPECT_EQ(stream->allocate_dynamic_slot(), 2U);
    }

    TEST_P(StreamSliceProcessorTest, ClearingTheReleaseLetsTheSecondStreamSlotGo)
    {
        processor->load(0, StreamSlice::from_stream(stream));
        processor->set_release(4);

        processor->set_release(0);

        EXPECT_EQ(stream->allocate_dynamic_slot(), 1U);
    }

    TEST_P(StreamSliceProcessorTest, DetachingReleasesTheSecondStreamSlotsToo)
    {
        processor->set_release(4);
        processor->load(0, StreamSlice::from_stream(stream));

        processor->on_detach(buffer);

        EXPECT_EQ(stream->allocate_dynamic_slot(), 0U);
        EXPECT_EQ(stream->allocate_dynamic_slot(), 1U);
        EXPECT_EQ(stream->allocate_dynamic_slot(), 2U);
    }

    TEST_P(StreamSliceProcessorTest, AReloadStartsOverAndKeepsReferencesToTheSlice)
    {
        processor->load(0, StreamSlice::from_stream(stream));
        auto& held = processor->slice(0);
        processor->bind(0);
        play();
        held.scale = 0.5;

        processor->reload(0);
        EXPECT_FALSE(held.active);
        processor->bind(0);

        EXPECT_EQ(&held, &processor->slice(0));
        EXPECT_TRUE(held.active);
        expect_near(play(), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block, 0.5));
    }

    TEST_P(StreamSliceProcessorTest, AReferenceToASliceOutlivesTheLoadingOfOtherSlots)
    {
        processor->load(0, StreamSlice::from_stream(stream));
        auto& held = processor->slice(0);
        processor->bind(0);

        for (size_t i = 1; i < 100; ++i) {
            processor->load(i, StreamSlice::from_stream(stream));
        }
        held.scale = 0.25;

        EXPECT_EQ(&held, &processor->slice(0));
        expect_near(play(), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block, 0.25));
    }

    TEST_P(StreamSliceProcessorTest, AReloadTakesUpAnotherStreamAndLetsTheFirstGo)
    {
        const auto other = make_stream(GetParam());
        processor->load(0, StreamSlice::from_frame_range(stream, 8, 15));
        processor->bind(0);
        play();

        processor->slice(0).stream = other;
        processor->reload(0);
        processor->bind(0);

        expect_near(play(), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block));
        EXPECT_EQ(stream->allocate_dynamic_slot(), 0U);
        EXPECT_EQ(other->allocate_dynamic_slot(), 1U);
    }

    TEST_P(StreamSliceProcessorTest, AReloadCutsAReadingStillFading)
    {
        processor->set_release(8);
        processor->load(0, StreamSlice::from_stream(stream).with_looping(true));
        processor->bind(0);
        play();
        processor->start(stream_slice_processor_region(stream, 8, 15));
        play();

        processor->reload(0);
        processor->bind(0);

        expect_near(play(), stream_slice_processor_ramp(0, 8, k_stream_slice_processor_block));
    }

    TEST_P(StreamSliceProcessorTest, ReloadingOverAndOverHoldsOneStreamSlot)
    {
        processor->load(0, StreamSlice::from_stream(stream));

        for (int i = 0; i < 50; ++i) {
            processor->reload(0);
            processor->bind(0);
            play();
            const uint32_t next = stream->allocate_dynamic_slot();
            EXPECT_EQ(next, 1U) << i;
            stream->release_dynamic_slot(next);
        }
    }

    TEST_P(StreamSliceProcessorTest, ReloadingASlotWithNothingInItDoesNothing)
    {
        processor->reload(0);
        EXPECT_EQ(processor->slot_count(), 0U);

        processor->load(2, StreamSlice::from_stream(stream));
        processor->reload(0);
        processor->bind(0);

        EXPECT_FALSE(processor->any_active());
        EXPECT_EQ(play(), std::vector<double>(k_stream_slice_processor_block, 0.0));
    }

    TEST_P(StreamSliceProcessorTest, AnEndingVoiceMayBeReplayedAndOthersLoadedFromItsCallback)
    {
        processor->load(0, StreamSlice::from_frame_range(stream, 0, 3));
        processor->load(1, StreamSlice::from_stream(stream).with_looping(true));
        int ended = 0;
        processor->set_on_end([&](size_t index) {
            ++ended;
            processor->reload(index);
            processor->bind(index);
            for (size_t i = 2; i < 40; ++i) {
                processor->load(i, StreamSlice::from_stream(stream));
            }
        });
        processor->bind(0);
        processor->bind(1);

        expect_near(play(), sum(stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block), stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block)));
        expect_near(play(), sum(stream_slice_processor_ramp(0, 0, k_stream_slice_processor_block), stream_slice_processor_ramp(0, 4, k_stream_slice_processor_block)));

        EXPECT_EQ(ended, 2);
        EXPECT_EQ(processor->slot_count(), 40U);
    }

    TEST_P(StreamSliceProcessorTest, AProcessorThatGoesAwayLetsItsStreamSlotsGo)
    {
        processor->set_release(4);
        processor->load(0, StreamSlice::from_stream(stream));

        processor.reset();

        EXPECT_EQ(stream->allocate_dynamic_slot(), 0U);
        EXPECT_EQ(stream->allocate_dynamic_slot(), 1U);
        EXPECT_EQ(stream->allocate_dynamic_slot(), 2U);
    }

    TEST_P(StreamSliceProcessorTest, AnotherProcessorLoadingFromTheStreamLeavesAPlayingVoiceAlone)
    {
        const auto second_buffer = make_buffer(0);
        StreamSliceProcessor other;
        other.on_attach(second_buffer);
        processor->load(0, StreamSlice::from_stream(stream));
        processor->bind(0);

        for (uint64_t first = 0; first < k_frames; first += k_stream_slice_processor_block) {
            for (size_t i = 0; i < 20; ++i) {
                other.load(first * 20 + i, StreamSlice::from_stream(stream));
            }
            expect_near(play(), stream_slice_processor_ramp(0, first, k_stream_slice_processor_block));
        }
    }

    /**
     * @brief Eight looping voices of a constant stream, processed without pause on a thread.
     *
     * Every voice adds 1.0 or nothing, and voice 0 is left alone, so each sample of a block is a
     * whole number from 1 up to the voices there are.
     */
    class StreamSliceLiveTest : public ::testing::Test {
    protected:
        static constexpr uint32_t k_live_block = 512;
        static constexpr size_t k_voices = 8;

        void SetUp() override
        {
            stream = std::make_shared<DynamicSoundStream>(48000, 2);
            stream->get_structure().organization = OrganizationStrategy::PLANAR;
            const std::vector<double> ones(static_cast<size_t>(k_live_block) * 32, 1.0);
            stream->write_frames(std::vector<std::span<const double>> { ones, ones }, 0);
            attach(processor, buffer);
            for (size_t i = 0; i < k_voices; ++i) {
                processor.load(i, looping());
                processor.bind(i);
            }
        }

        static void attach(StreamSliceProcessor& to, std::shared_ptr<AudioBuffer>& on)
        {
            on = std::make_shared<AudioBuffer>(0, k_live_block);
            on->resize(k_live_block);
            to.on_attach(on);
        }

        [[nodiscard]] StreamSlice looping() const
        {
            auto slice = StreamSlice::from_stream(stream);
            slice.looping = true;
            return slice;
        }

        /** Make @p changes changes, with blocks processed between and during them. */
        void run(size_t changes, const std::function<void(size_t)>& change)
        {
            std::atomic<bool> stop { false };
            std::atomic<size_t> blocks { 0 };
            std::atomic<size_t> wrong { 0 };
            {
                std::jthread sound([&] {
                    while (!stop.load()) {
                        processor.processing_function(buffer);
                        const auto most = static_cast<double>(processor.slot_count());
                        for (const double value : buffer->get_data()) {
                            if (value < 1.0 || value > most || value != std::floor(value)) {
                                wrong.fetch_add(1);
                                break;
                            }
                        }
                        blocks.fetch_add(1);
                    }
                });
                for (size_t i = 0; i < changes; ++i) {
                    change(i);
                    if (i % 8 == 0) {
                        const size_t seen = blocks.load();
                        while (blocks.load() == seen) {
                            std::this_thread::yield();
                        }
                    }
                }
                stop.store(true);
            }
            EXPECT_EQ(wrong.load(), 0U);
            EXPECT_GE(blocks.load(), changes / 8);
        }

        std::shared_ptr<DynamicSoundStream> stream;
        std::shared_ptr<AudioBuffer> buffer;
        StreamSliceProcessor processor;
    };

    TEST_F(StreamSliceLiveTest, VoicesAreAddedWhileTheOthersSound)
    {
        run(400, [this](size_t i) {
            processor.load(k_voices + i, looping());
            if (i % 10 == 0) {
                processor.bind(k_voices + i);
            }
        });
        EXPECT_EQ(processor.slot_count(), k_voices + 400);
    }

    TEST_F(StreamSliceLiveTest, VoicesAreReplayedWhileTheySound)
    {
        run(4000, [this](size_t i) {
            const size_t voice = 1 + i % (k_voices - 1);
            processor.reload(voice);
            processor.bind(voice);
        });
        EXPECT_EQ(processor.slot_count(), k_voices);
    }

    TEST_F(StreamSliceLiveTest, VoicesAreGivenNewSlicesWhileTheySound)
    {
        run(4000, [this](size_t i) {
            const size_t voice = 1 + i % (k_voices - 1);
            processor.load(voice, looping());
            processor.bind(voice);
        });
    }

    TEST_F(StreamSliceLiveTest, AnotherProcessorLoadsFromTheSameStream)
    {
        StreamSliceProcessor other;
        std::shared_ptr<AudioBuffer> other_buffer;
        attach(other, other_buffer);

        run(1500, [&](size_t i) { other.load(i, looping()); });
    }

    TEST_P(StreamSliceProcessorTest, NullBuffersAreIgnored)
    {
        EXPECT_NO_THROW(processor->processing_function(nullptr));
        EXPECT_NO_THROW(processor->on_attach(nullptr));
    }

} // namespace
} // namespace MayaFlux::Test
