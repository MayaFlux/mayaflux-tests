#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/Container/StreamSliceProcessor.hpp"
#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Kriya/SlicePattern.hpp"
#include "MayaFlux/Vruta/ChronUtils.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::AudioBuffer;
    using Buffers::StreamSliceProcessor;
    using Kakshya::DynamicSoundStream;
    using Kakshya::OrganizationStrategy;
    using Kakshya::Region;
    using Kakshya::StreamSlice;

    constexpr uint32_t k_slice_pattern_rate = 48000;
    constexpr uint32_t k_slice_pattern_block = 8;
    constexpr uint64_t k_slice_pattern_frames = 64;

    double slice_pattern_sample(uint64_t frame)
    {
        return 1.0 + static_cast<double>(frame);
    }

    std::shared_ptr<DynamicSoundStream> slice_pattern_stream(uint32_t rate)
    {
        auto stream = std::make_shared<DynamicSoundStream>(rate, 1);
        stream->get_structure().organization = OrganizationStrategy::PLANAR;
        std::vector<double> values;
        for (uint64_t f = 0; f < k_slice_pattern_frames; ++f) {
            values.push_back(slice_pattern_sample(f));
        }
        stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(values) }, 0);
        return stream;
    }

    std::vector<double> slice_pattern_at(size_t length, std::vector<std::pair<size_t, double>> values)
    {
        std::vector<double> out(length, 0.0);
        for (const auto& [frame, value] : values) {
            out[frame] = value;
        }
        return out;
    }

    void slice_pattern_expect_near(const std::vector<double>& actual, const std::vector<double>& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-9) << i;
        }
    }

    class SlicePatternTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            scheduler = std::make_shared<Vruta::TaskScheduler>(k_slice_pattern_rate);
            stream = slice_pattern_stream(k_slice_pattern_rate);
        }

        void TearDown() override
        {
            for (size_t n = 0; n < outputs.size(); ++n) {
                outputs[n]->on_detach(buffers[n]);
            }
        }

        std::shared_ptr<StreamSliceProcessor> output(uint32_t channel, size_t voices)
        {
            auto buffer = std::make_shared<AudioBuffer>(channel, k_slice_pattern_block);
            buffer->resize(k_slice_pattern_block);
            auto processor = std::make_shared<StreamSliceProcessor>();
            processor->on_attach(buffer);
            for (size_t i = 0; i < voices; ++i) {
                processor->load(i, StreamSlice::from_frame_range(stream, 0, 0).with_source_channel(0));
            }
            buffers.push_back(buffer);
            outputs.push_back(processor);
            heard.emplace_back();
            return processor;
        }

        [[nodiscard]] Region frame(uint64_t f) const
        {
            return StreamSlice::from_frame_range(stream, f, f).region;
        }

        static double frames_apart(double frames)
        {
            return frames / k_slice_pattern_rate;
        }

        void tick(uint32_t count = 1)
        {
            for (uint32_t i = 0; i < count; ++i) {
                scheduler->process_buffer_cycle_tasks();
                for (size_t n = 0; n < outputs.size(); ++n) {
                    outputs[n]->processing_function(buffers[n]);
                    const auto& data = buffers[n]->get_data();
                    heard[n].insert(heard[n].end(), data.begin(), data.end());
                }
                scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, k_slice_pattern_block);
            }
        }

        std::shared_ptr<Vruta::TaskScheduler> scheduler;
        std::shared_ptr<DynamicSoundStream> stream;
        std::vector<std::shared_ptr<AudioBuffer>> buffers;
        std::vector<std::shared_ptr<StreamSliceProcessor>> outputs;
        std::vector<std::vector<double>> heard;
    };

    TEST_F(SlicePatternTest, EachStepStartsOnItsOwnFrameAcrossBlocks)
    {
        const auto out = output(0, 4);

        const auto routine = Kriya::slice_pattern(scheduler, { out },
            std::vector { frame(10), frame(20), frame(30), frame(40) }, std::vector { frames_apart(3) });
        ASSERT_TRUE(routine);
        tick(2);

        EXPECT_EQ(heard[0], slice_pattern_at(16, { { 0, slice_pattern_sample(10) }, { 3, slice_pattern_sample(20) }, { 6, slice_pattern_sample(30) }, { 9, slice_pattern_sample(40) } }));
    }

    TEST_F(SlicePatternTest, TheSecondsAreSummedSoFractionalGapsDoNotDrift)
    {
        const auto out = output(0, 4);

        Kriya::slice_pattern(scheduler, { out },
            [this](uint64_t step) { return frame(10 + step); }, std::vector { frames_apart(2.4) });
        tick(2);

        EXPECT_EQ(heard[0], slice_pattern_at(16, { { 0, slice_pattern_sample(10) }, { 2, slice_pattern_sample(11) }, { 5, slice_pattern_sample(12) }, { 7, slice_pattern_sample(13) }, { 10, slice_pattern_sample(14) }, { 12, slice_pattern_sample(15) }, { 14, slice_pattern_sample(16) } }));
    }

    TEST_F(SlicePatternTest, ZeroGapsStillLeaveAFrameBetweenSteps)
    {
        const auto out = output(0, k_slice_pattern_block);

        Kriya::slice_pattern(scheduler, { out },
            [this](uint64_t step) { return frame(1 + step); }, std::vector { 0.0 });
        tick(1);

        std::vector<double> expected;
        for (uint64_t f = 0; f < k_slice_pattern_block; ++f) {
            expected.push_back(slice_pattern_sample(1 + f));
        }
        EXPECT_EQ(heard[0], expected);
    }

    TEST_F(SlicePatternTest, TheFirstStepFallsOnTheFirstFrameOfTheBlockAfterItIsAdded)
    {
        const auto out = output(0, 2);
        tick(3);

        Kriya::slice_pattern(scheduler, { out }, std::vector { frame(30), frame(31) }, std::vector { frames_apart(3) });
        tick(1);

        ASSERT_EQ(heard[0].size(), 4U * k_slice_pattern_block);
        const std::vector<double> last(heard[0].begin() + 3 * k_slice_pattern_block, heard[0].end());
        EXPECT_EQ(last, slice_pattern_at(k_slice_pattern_block, { { 0, slice_pattern_sample(30) }, { 3, slice_pattern_sample(31) } }));
    }

    TEST_F(SlicePatternTest, ARegionStartsOnEveryOutput)
    {
        const auto left = output(0, 1);
        const auto right = output(1, 1);

        Kriya::slice_pattern(scheduler, { left, right }, std::vector { frame(10) }, std::vector { 1.0 });
        tick(1);

        const auto expected = slice_pattern_at(k_slice_pattern_block, { { 0, slice_pattern_sample(10) } });
        EXPECT_EQ(heard[0], expected);
        EXPECT_EQ(heard[1], expected);
    }

    TEST_F(SlicePatternTest, APairStartsOnEachOutputAtItsLevelAndSkipsTheRest)
    {
        const auto left = output(0, 2);
        const auto right = output(1, 2);

        Kriya::slice_pattern(scheduler, { left, right },
            std::vector {
                std::pair { frame(10), std::vector { 0.5, 0.25 } },
                std::pair { frame(20), std::vector { 0.0, 1.0 } },
                std::pair { frame(30), std::vector { 0.75 } } },
            std::vector { frames_apart(2) });
        tick(1);

        slice_pattern_expect_near(heard[0], slice_pattern_at(k_slice_pattern_block, { { 0, 0.5 * slice_pattern_sample(10) }, { 4, 0.75 * slice_pattern_sample(30) } }));
        slice_pattern_expect_near(heard[1], slice_pattern_at(k_slice_pattern_block, { { 0, 0.25 * slice_pattern_sample(10) }, { 2, slice_pattern_sample(20) } }));
    }

    TEST_F(SlicePatternTest, ATupleStartsEachVoiceUnderItsEnvelopeWhichStaysUntilAnotherIsGiven)
    {
        const auto left = output(0, 1);
        const auto right = output(1, 1);
        const auto envelope_of = [](double gain) {
            return std::make_shared<const Kinesis::TimeMap>(Kinesis::TimeMap { .fn = [gain](const double&) { return gain; } });
        };
        using Shaped = std::tuple<Region, std::vector<double>, std::shared_ptr<const Kinesis::TimeMap>>;

        Kriya::slice_pattern(scheduler, { left, right },
            std::vector {
                Shaped { frame(10), std::vector { 1.0, 0.5 }, envelope_of(0.5) },
                Shaped { frame(20), std::vector { 1.0, 1.0 }, nullptr },
                Shaped { frame(30), std::vector { 0.0, 1.0 }, envelope_of(0.25) } },
            std::vector { frames_apart(k_slice_pattern_block) });
        tick(3);

        const size_t heard_frames = 3 * k_slice_pattern_block;
        slice_pattern_expect_near(heard[0], slice_pattern_at(heard_frames,
            { { 0, 0.5 * slice_pattern_sample(10) }, { k_slice_pattern_block, 0.5 * slice_pattern_sample(20) } }));
        slice_pattern_expect_near(heard[1], slice_pattern_at(heard_frames,
            { { 0, 0.25 * slice_pattern_sample(10) }, { k_slice_pattern_block, 0.5 * slice_pattern_sample(20) },
                { 2 * k_slice_pattern_block, 0.25 * slice_pattern_sample(30) } }));
    }

    TEST_F(SlicePatternTest, ARangeEndsTheRoutineAfterItsLastStepAndItsWait)
    {
        const auto out = output(0, 2);

        const auto routine = Kriya::slice_pattern(scheduler, { out }, std::vector { frame(1) }, std::vector { frames_apart(20) });
        tick(2);
        EXPECT_TRUE(routine->is_active());

        tick(1);
        EXPECT_FALSE(routine->is_active());
    }

    TEST_F(SlicePatternTest, ARecurringRangeKeepsStarting)
    {
        const auto out = output(0, 2);

        const auto routine = Kriya::slice_pattern(scheduler, { out }, Kriya::recurring(std::vector { frame(5) }), std::vector { frames_apart(4) });
        tick(4);

        std::vector<std::pair<size_t, double>> onsets;
        for (size_t f = 0; f < 4 * k_slice_pattern_block; f += 4) {
            onsets.emplace_back(f, slice_pattern_sample(5));
        }
        EXPECT_EQ(heard[0], slice_pattern_at(4 * k_slice_pattern_block, onsets));
        EXPECT_TRUE(routine->is_active());
    }

    TEST_F(SlicePatternTest, WhatCannotRunIsRefused)
    {
        const auto out = output(0, 1);
        const auto unattached = std::make_shared<StreamSliceProcessor>();
        const std::vector regions { frame(1) };

        EXPECT_FALSE(Kriya::slice_pattern(nullptr, { out }, regions, std::vector { 1.0 }));
        EXPECT_FALSE(Kriya::slice_pattern(scheduler, {}, regions, std::vector { 1.0 }));
        EXPECT_FALSE(Kriya::slice_pattern(scheduler, { out, nullptr }, regions, std::vector { 1.0 }));
        EXPECT_FALSE(Kriya::slice_pattern(scheduler, { unattached }, regions, std::vector { 1.0 }));
        EXPECT_FALSE(Kriya::slice_pattern(scheduler, { out }, regions, std::vector<double> {}));
        EXPECT_FALSE(Kriya::slice_pattern(scheduler, { out }, regions, Kinesis::TimeMap {}));
    }

    class RenderSlicePatternTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            stream = slice_pattern_stream(Vruta::s_registered_sample_rate);
        }

        [[nodiscard]] StreamSlice voice() const
        {
            return StreamSlice::from_frame_range(stream, 0, 0);
        }

        [[nodiscard]] Region frame(uint64_t f) const
        {
            return region(f, f);
        }

        [[nodiscard]] Region region(uint64_t first, uint64_t last) const
        {
            return StreamSlice::from_frame_range(stream, first, last).region;
        }

        static double frames_apart(double frames)
        {
            return frames / static_cast<double>(Vruta::s_registered_sample_rate);
        }

        std::shared_ptr<DynamicSoundStream> stream;
    };

    TEST_F(RenderSlicePatternTest, ItSoundsWhatTheRoutineSoundsAndEndsWithIt)
    {
        const auto out = Kriya::render_slice_pattern({ { voice(), voice(), voice(), voice() } },
            std::vector { frame(10), frame(20), frame(30), frame(40) }, std::vector { frames_apart(3) },
            k_slice_pattern_frames, k_slice_pattern_block);

        ASSERT_EQ(out.size(), 1U);
        EXPECT_EQ(out[0], slice_pattern_at(16, { { 0, slice_pattern_sample(10) }, { 3, slice_pattern_sample(20) }, { 6, slice_pattern_sample(30) }, { 9, slice_pattern_sample(40) } }));
    }

    TEST_F(RenderSlicePatternTest, ItLastsUntilTheLastVoiceEnds)
    {
        const auto out = Kriya::render_slice_pattern({ { StreamSlice::from_frame_range(stream, 0, 9) } },
            std::vector { region(0, 9) }, std::vector { 0.0 }, k_slice_pattern_frames, 4);

        ASSERT_EQ(out.size(), 1U);
        std::vector<double> expected;
        for (uint64_t f = 0; f < 10; ++f) {
            expected.push_back(slice_pattern_sample(f));
        }
        expected.resize(12, 0.0);
        EXPECT_EQ(out[0], expected);
    }

    TEST_F(RenderSlicePatternTest, ARecurringPatternStopsAtMostFramesOnABlockEdge)
    {
        const auto out = Kriya::render_slice_pattern({ { voice(), voice() } },
            Kriya::recurring(std::vector { frame(5) }), std::vector { frames_apart(4) }, 20, k_slice_pattern_block);

        ASSERT_EQ(out.size(), 1U);
        EXPECT_EQ(out[0].size(), 24U);
    }

    TEST_F(RenderSlicePatternTest, NothingLoadedRendersNothing)
    {
        EXPECT_TRUE(Kriya::render_slice_pattern({}, std::vector { frame(1) }, std::vector { 1.0 }, 64).empty());
        EXPECT_TRUE(Kriya::render_slice_pattern({ {}, {} }, std::vector { frame(1) }, std::vector { 1.0 }, 64).empty());
        EXPECT_TRUE(Kriya::render_slice_pattern({ { voice() } }, std::vector { frame(1) }, std::vector { 1.0 }, 64, 0).empty());
    }

    TEST_F(RenderSlicePatternTest, AnOutputWithNoVoicesStaysSilentAlongsideTheOthers)
    {
        const auto out = Kriya::render_slice_pattern({ { voice() }, {} },
            std::vector { frame(10) }, std::vector { 0.0 }, k_slice_pattern_frames, k_slice_pattern_block);

        ASSERT_EQ(out.size(), 2U);
        EXPECT_EQ(out[0], slice_pattern_at(k_slice_pattern_block, { { 0, slice_pattern_sample(10) } }));
        EXPECT_EQ(out[1], std::vector<double>(k_slice_pattern_block, 0.0));
    }

    TEST_F(RenderSlicePatternTest, AReleaseFadesAVoiceTakenWhileItSounds)
    {
        const auto out = Kriya::render_slice_pattern({ { StreamSlice::from_stream(stream).with_looping(true) } },
            std::vector { region(0, 63), region(32, 63) }, std::vector { frames_apart(k_slice_pattern_block) },
            2 * k_slice_pattern_block, k_slice_pattern_block, 4);

        ASSERT_EQ(out.size(), 1U);
        ASSERT_EQ(out[0].size(), 2U * k_slice_pattern_block);
        const std::vector<double> weights { 1.0, 0.75, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0 };
        for (uint64_t n = 0; n < k_slice_pattern_block; ++n) {
            const double expected = slice_pattern_sample(32 + n) + weights[n] * slice_pattern_sample(k_slice_pattern_block + n);
            EXPECT_NEAR(out[0][k_slice_pattern_block + n], expected, 1e-9) << n;
        }
    }

    TEST_F(RenderSlicePatternTest, RenderingLeavesTheRegisteredRatesAsTheyWere)
    {
        const uint32_t sample_rate = Vruta::s_registered_sample_rate;
        const uint32_t frame_rate = Vruta::s_registered_frame_rate;
        Vruta::s_registered_sample_rate = 44100;
        Vruta::s_registered_frame_rate = 30;

        Kriya::render_slice_pattern({ { voice() } }, std::vector { frame(1) }, std::vector { 0.0 }, 16);
        const uint32_t sample_after = Vruta::s_registered_sample_rate;
        const uint32_t frame_after = Vruta::s_registered_frame_rate;

        Vruta::s_registered_sample_rate = sample_rate;
        Vruta::s_registered_frame_rate = frame_rate;
        EXPECT_EQ(sample_after, 44100U);
        EXPECT_EQ(frame_after, 30U);
    }

} // namespace
} // namespace MayaFlux::Test
