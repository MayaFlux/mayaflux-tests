#include "gtest/gtest.h"
#include "../support/frame_scheduler.hpp"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Kriya/BufferPipeline.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::DataVariant;
    using Kriya::BufferOperation;
    using Kriya::BufferPipeline;

    class BufferPipelineCadenceTest : public ::testing::Test {
    protected:
        void TearDown() override
        {
            if (pipeline) {
                pipeline->end();
            }
        }

        /** One audio buffer cycle over a block that continues the count. */
        void hear()
        {
            for (auto& sample : source->get_data()) {
                sample = static_cast<double>(next++);
            }
            frames.scheduler->process_buffer_cycle_tasks();
        }

        void frame() { frames.tick(); }

        void start()
        {
            frame();
            frames.scheduler->process_buffer_cycle_tasks();
        }

        void collect_into_pipeline() { collect_into_pipeline_with(BufferOperation::capture_from(source)); }

        void collect_into_pipeline_with(BufferOperation capture)
        {
            *pipeline
                >> std::move(capture)
                >> BufferOperation::dispatch_to([this](DataVariant& data, uint32_t) {
                       const auto& values = std::get<std::vector<double>>(data);
                       sizes.push_back(values.size());
                       seen.insert(seen.end(), values.begin(), values.end());
                   });
        }

        [[nodiscard]] bool counts_up_from_zero() const
        {
            for (size_t i = 0; i < seen.size(); ++i) {
                if (seen[i] != static_cast<double>(i)) {
                    return false;
                }
            }
            return true;
        }

        [[nodiscard]] size_t block() const { return source->get_data().size(); }

        FrameScheduler frames;
        std::shared_ptr<Buffers::AudioBuffer> source = std::make_shared<Buffers::AudioBuffer>(0);
        std::shared_ptr<BufferPipeline> pipeline = BufferPipeline::create(frames.scheduler);
        std::vector<double> seen;
        std::vector<size_t> sizes;
        uint64_t next {};
    };

    TEST_F(BufferPipelineCadenceTest, EverySampleOfEveryBufferArrivesInOrderHoweverManyBuffersAFrameSpans)
    {
        collect_into_pipeline();
        pipeline->execute_capture_to_frame();
        start();
        next = 0;

        for (const int buffers : { 1, 3, 0, 5, 2 }) {
            for (int i = 0; i < buffers; ++i) {
                hear();
            }
            frame();
        }
        frame();

        EXPECT_EQ(seen.size(), 11 * block());
        EXPECT_TRUE(counts_up_from_zero());
        EXPECT_EQ(sizes, (std::vector<size_t> { block(), 3 * block(), 5 * block(), 2 * block() }));
        EXPECT_EQ(pipeline->dropped_samples(), 0U);
    }

    TEST_F(BufferPipelineCadenceTest, AConditionHoldsBackTheFrameSideAndTheCaptureGoesOn)
    {
        std::vector<uint32_t> after;
        collect_into_pipeline();
        *pipeline
            >> BufferOperation::when([](uint32_t cycle) { return cycle == 1; })
            >> BufferOperation::dispatch_to([&after](uint32_t cycle) { after.push_back(cycle); });
        pipeline->execute_capture_to_frame();
        start();
        next = 0;
        for (int i = 0; i < 3; ++i) {
            hear();
            frame();
        }

        EXPECT_EQ(seen.size(), 3 * block());
        EXPECT_TRUE(counts_up_from_zero());
        EXPECT_EQ(after, std::vector<uint32_t> { 1 });
    }

    TEST_F(BufferPipelineCadenceTest, AConditionHoldsBackAPipelineOfFramesUnderBothStrategies)
    {
        for (const auto strategy : { Kriya::ExecutionStrategy::PHASED, Kriya::ExecutionStrategy::STREAMING }) {
            const auto framed = BufferPipeline::create(frames.scheduler);
            std::vector<uint32_t> before;
            std::vector<uint32_t> after;
            framed->with_strategy(strategy);
            *framed
                >> BufferOperation::dispatch_to([&before](uint32_t cycle) { before.push_back(cycle); })
                >> BufferOperation::when([](uint32_t cycle) { return cycle % 2 == 1; })
                >> BufferOperation::dispatch_to([&after](uint32_t cycle) { after.push_back(cycle); });
            framed->execute_frame_rate(4);
            for (int i = 0; i < 12; ++i) {
                frame();
            }
            EXPECT_EQ(before, (std::vector<uint32_t> { 0, 1, 2, 3 }));
            EXPECT_EQ(after, (std::vector<uint32_t> { 1, 3 }));
            framed->end();
        }
    }

    TEST_F(BufferPipelineCadenceTest, AFrameWithNothingNewRunsNothingAndSpendsNoCycle)
    {
        collect_into_pipeline();
        pipeline->execute_capture_to_frame(1);
        frame();
        frame();
        frame();

        EXPECT_TRUE(sizes.empty());
        EXPECT_TRUE(pipeline->is_running());
    }

    TEST_F(BufferPipelineCadenceTest, AFrameSideThatFallsBehindKeepsTheOldestAndCountsTheRest)
    {
        collect_into_pipeline();
        pipeline->execute_capture_to_frame();
        start();
        next = 0;

        const uint64_t buffers = BufferPipeline::k_capture_queue_samples / block() + 4;
        for (uint64_t i = 0; i < buffers; ++i) {
            hear();
        }
        frame();
        frame();

        EXPECT_TRUE(counts_up_from_zero());
        EXPECT_LT(seen.size(), buffers * block());
        EXPECT_EQ(seen.size() + pipeline->dropped_samples(), buffers * block());
    }

    TEST_F(BufferPipelineCadenceTest, ReachingTheCycleLimitCompletesOnceAndStopsCapturing)
    {
        int completed = 0;
        uint64_t captured = 0;
        *pipeline
            >> BufferOperation::capture(Kriya::BufferCapture(source).on_data_ready([&](DataVariant&, uint32_t) { ++captured; }))
            >> BufferOperation::dispatch_to([](DataVariant&, uint32_t) { });
        pipeline->on_complete([&] { ++completed; });
        pipeline->execute_capture_to_frame(2);
        start();

        for (int i = 0; i < 6; ++i) {
            hear();
            frame();
        }
        const uint64_t after = captured;
        hear();
        hear();

        EXPECT_EQ(completed, 1);
        EXPECT_FALSE(pipeline->is_running());
        EXPECT_EQ(captured, after);
    }

    TEST_F(BufferPipelineCadenceTest, EndStopsBothSidesAndCompletesOnce)
    {
        int completed = 0;
        collect_into_pipeline();
        pipeline->on_complete([&] { ++completed; });
        pipeline->execute_capture_to_frame();
        start();
        hear();
        frame();
        const size_t before = seen.size();

        pipeline->end();
        pipeline->end();
        hear();
        frame();
        hear();
        frame();

        EXPECT_EQ(completed, 1);
        EXPECT_FALSE(pipeline->is_running());
        EXPECT_EQ(seen.size(), before);
    }

    TEST_F(BufferPipelineCadenceTest, EndBeforeEitherSideHasRunLeavesNothingCapturing)
    {
        uint64_t captured = 0;
        *pipeline
            >> BufferOperation::capture(Kriya::BufferCapture(source).on_data_ready([&](DataVariant&, uint32_t) { ++captured; }));
        pipeline->execute_capture_to_frame();
        pipeline->end();

        for (int i = 0; i < 4; ++i) {
            hear();
            frame();
        }

        EXPECT_EQ(captured, 0U);
        EXPECT_FALSE(pipeline->is_running());
    }

    TEST_F(BufferPipelineCadenceTest, APipelineWithNoAudioCaptureIsRefusedBeforeAnythingStarts)
    {
        *pipeline >> BufferOperation::dispatch_to([](DataVariant&, uint32_t) { });

        EXPECT_THROW(pipeline->execute_capture_to_frame(), std::invalid_argument);
        EXPECT_FALSE(pipeline->is_running());
    }

    TEST_F(BufferPipelineCadenceTest, OverlappingWindowsSlideByTheHopAcrossFramesAndNoneIsPartFilled)
    {
        const size_t window = 2 * block() + block() / 2;
        std::vector<std::vector<double>> windows;
        *pipeline
            >> BufferOperation::capture_from(source).with_window(static_cast<uint32_t>(window), 0.8F)
            >> BufferOperation::dispatch_to([&](DataVariant& data, uint32_t) { windows.push_back(std::get<std::vector<double>>(data)); });
        pipeline->execute_capture_to_frame();
        start();
        next = 0;

        hear();
        hear();
        frame();
        EXPECT_TRUE(windows.empty());

        for (int i = 0; i < 4; ++i) {
            hear();
        }
        frame();

        const size_t hop = window / 5;
        ASSERT_GT(windows.size(), 2U);
        for (size_t i = 0; i < windows.size(); ++i) {
            ASSERT_EQ(windows[i].size(), window);
            EXPECT_EQ(windows[i].front(), static_cast<double>(i * hop));
            EXPECT_EQ(windows[i].back() - windows[i].front(), static_cast<double>(window - 1));
        }
        EXPECT_GT(windows.back().back() + static_cast<double>(hop) + 1.0, static_cast<double>(6 * block() - 1));
    }

    TEST_F(BufferPipelineCadenceTest, ForCyclesJoinsThatManyBlocksAndKeepsTheRemainderForLater)
    {
        collect_into_pipeline_with(BufferOperation::capture_from(source).for_cycles(3));
        pipeline->execute_capture_to_frame();
        start();
        next = 0;

        for (int i = 0; i < 7; ++i) {
            hear();
        }
        frame();
        EXPECT_EQ(sizes, (std::vector<size_t> { 3 * block(), 3 * block() }));

        hear();
        hear();
        frame();

        EXPECT_EQ(sizes.size(), 3U);
        EXPECT_TRUE(counts_up_from_zero());
    }

    TEST_F(BufferPipelineCadenceTest, ACircularCaptureHandsOnTheNewestSamplesOnlyWhenSomethingArrived)
    {
        collect_into_pipeline_with(BufferOperation::capture_from(source).as_circular(static_cast<uint32_t>(2 * block())));
        pipeline->execute_capture_to_frame();
        start();
        next = 0;

        for (int i = 0; i < 5; ++i) {
            hear();
        }
        frame();
        frame();

        ASSERT_EQ(sizes, (std::vector<size_t> { 2 * block() }));
        EXPECT_EQ(seen.front(), static_cast<double>(3 * block()));
    }

    TEST_F(BufferPipelineCadenceTest, AGateIsAskedEveryBufferCycleNotEveryFrame)
    {
        int asked = 0;
        collect_into_pipeline_with(BufferOperation::capture(
            Kriya::BufferCapture(source).until_condition([&asked] { ++asked; return asked == 2 || asked == 3; })));
        pipeline->execute_capture_to_frame();
        start();
        next = 0;
        asked = 0;

        for (int i = 0; i < 5; ++i) {
            hear();
        }
        frame();

        EXPECT_EQ(asked, 5);
        ASSERT_EQ(sizes, (std::vector<size_t> { 2 * block() }));
        EXPECT_EQ(seen.front(), static_cast<double>(block()));
    }

    TEST_F(BufferPipelineCadenceTest, TheCycleLimitStopsPartWayThroughAFramesWindows)
    {
        collect_into_pipeline_with(BufferOperation::capture_from(source).with_window(static_cast<uint32_t>(block()), 0.0F));
        pipeline->execute_capture_to_frame(2);
        start();
        for (int i = 0; i < 6; ++i) {
            hear();
        }
        frame();

        EXPECT_EQ(sizes.size(), 2U);
        EXPECT_FALSE(pipeline->is_running());
    }

    TEST_F(BufferPipelineCadenceTest, ASecondStartWhileRunningIsRefused)
    {
        collect_into_pipeline();
        pipeline->execute_capture_to_frame();

        EXPECT_THROW(pipeline->execute_capture_to_frame(), std::logic_error);
    }

    TEST_F(BufferPipelineCadenceTest, AFailureOnEitherSideStopsBothAndCompletesOnce)
    {
        for (const bool while_capturing : { true, false }) {
            SCOPED_TRACE(while_capturing);
            pipeline = BufferPipeline::create(frames.scheduler);
            int completed = 0;
            int heard = 0;
            *pipeline
                >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) {
                       ++heard;
                       if (while_capturing) {
                           throw std::runtime_error("capture");
                       }
                   })
                >> BufferOperation::dispatch_to([&](DataVariant&, uint32_t) {
                       if (!while_capturing) {
                           throw std::runtime_error("dispatch");
                       }
                   });
            pipeline->on_complete([&] { ++completed; });
            pipeline->execute_capture_to_frame();
            start();
            for (int i = 0; i < 4; ++i) {
                hear();
                frame();
            }
            const int after = heard;
            hear();
            hear();

            EXPECT_FALSE(pipeline->is_running());
            EXPECT_EQ(completed, 1);
            EXPECT_EQ(heard, after);
            pipeline->end();
        }
    }

    TEST_F(BufferPipelineCadenceTest, CaptureStartedAtAnyMomentKeepsHearingEveryBuffer)
    {
        for (const bool late : { false, true }) {
            for (const bool in_sample_pass : { false, true }) {
                SCOPED_TRACE(::testing::Message() << "late " << late << ", in the sample pass " << in_sample_pass);
                const auto scheduler = std::make_shared<Vruta::TaskScheduler>(48000);
                const auto callback = [&](const std::function<void()>& between = {}) {
                    scheduler->process_buffer_cycle_tasks();
                    if (between) {
                        between();
                    }
                    scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, block());
                };
                for (int i = 0; i < (late ? 500 : 0); ++i) {
                    callback();
                }

                int heard = 0;
                const auto listening = BufferPipeline::create(scheduler);
                *listening
                    >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++heard; })
                    >> BufferOperation::dispatch_to([](DataVariant&, uint32_t) { });
                if (in_sample_pass) {
                    callback([&] { listening->execute_capture_to_frame(); });
                } else {
                    listening->execute_capture_to_frame();
                    callback();
                }
                heard = 0;
                for (int i = 0; i < 40; ++i) {
                    callback();
                }

                EXPECT_EQ(heard, 40);
                listening->end();
            }
        }
    }

} // namespace
} // namespace MayaFlux::Test
