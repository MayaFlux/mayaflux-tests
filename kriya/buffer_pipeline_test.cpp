#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../kakshya/video_test_support.hpp"
#include "../support/frame_scheduler.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/BufferProcessor.hpp"
#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Kakshya/Source/DynamicVideoStream.hpp"
#include "MayaFlux/Kriya/Awaiters/DelayAwaiters.hpp"
#include "MayaFlux/Kriya/BufferPipeline.hpp"
#include "MayaFlux/Kriya/SamplingPipeline.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::AudioBuffer;
    using Buffers::ProcessingToken;
    using Kakshya::DataVariant;
    using Kakshya::DynamicSoundStream;
    using Kakshya::DynamicVideoStream;
    using Kriya::BufferOperation;
    using Kriya::BufferPipeline;
    using Kriya::ExecutionStrategy;

    constexpr uint32_t k_buffer_pipeline_rate = 48000;

    double sample(uint64_t index)
    {
        return 1.0 + static_cast<double>(index);
    }

    std::vector<double> ramp_blocks(uint64_t first_block, uint64_t blocks, uint64_t block)
    {
        std::vector<double> values;
        values.reserve(blocks * block);
        for (uint64_t i = first_block * block; i < (first_block + blocks) * block; ++i) {
            values.push_back(sample(i));
        }
        return values;
    }

    std::vector<double> buffer_pipeline_values_of(const DataVariant& data)
    {
        const auto* values = std::get_if<std::vector<double>>(&data);
        return values ? *values : std::vector<double> {};
    }

    size_t size_of(const DataVariant& data)
    {
        return std::visit([](const auto& values) { return values.size(); }, data);
    }

    Vruta::SoundRoutine count_sample_delays(int& hits, uint64_t samples)
    {
        for (int i = 0; i < 3; ++i) {
            ++hits;
            co_await Kriya::SampleDelay { samples };
        }
    }

    class FillProcessor : public Buffers::BufferProcessor {
    public:
        void processing_function(const std::shared_ptr<Buffers::Buffer>& buffer) override
        {
            auto& data = std::dynamic_pointer_cast<AudioBuffer>(buffer)->get_data();
            data = ramp_blocks(runs, 1, data.size());
            ++runs;
        }

        uint64_t runs {};
    };

    class BufferPipelineTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            block = Buffers::s_preferred_buffer_size;
            scheduler = std::make_shared<Vruta::TaskScheduler>(k_buffer_pipeline_rate);
            manager = std::make_shared<Buffers::BufferManager>();
            source = make_buffer();
            set_source_block(0);
        }

        void TearDown() override
        {
            for (const auto& pipeline : pipelines) {
                pipeline->end();
            }
        }

        [[nodiscard]] std::shared_ptr<AudioBuffer> make_buffer() const
        {
            return std::make_shared<AudioBuffer>(0, static_cast<uint32_t>(block));
        }

        std::shared_ptr<BufferPipeline> make_pipeline()
        {
            auto pipeline = BufferPipeline::create(scheduler, manager);
            pipelines.push_back(pipeline);
            return pipeline;
        }

        void set_source_block(uint64_t index)
        {
            source->get_data() = ramp_blocks(index, 1, block);
        }

        /** @brief Whether it is released, by the thread that releases what tasks held. */
        [[nodiscard]] static bool goes(const std::weak_ptr<BufferPipeline>& pipeline)
        {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!pipeline.expired() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            return pipeline.expired();
        }

        void tick()
        {
            ++ticks;
            scheduler->process_buffer_cycle_tasks();
            scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, block);
        }

        void tick(uint32_t count)
        {
            for (uint32_t i = 0; i < count; ++i) {
                tick();
            }
        }

        uint32_t run(const std::shared_ptr<BufferPipeline>& pipeline, uint32_t limit = 600)
        {
            uint32_t used = 0;
            while (pipeline->is_running() && used < limit) {
                tick();
                ++used;
            }
            return used;
        }

        Kriya::OperationFunction advancing_source()
        {
            return [this](DataVariant&, uint32_t) { set_source_block(++next_block); };
        }

        uint64_t block {};
        uint64_t next_block {};
        uint32_t ticks {};
        std::shared_ptr<Vruta::TaskScheduler> scheduler;
        std::shared_ptr<Buffers::BufferManager> manager;
        std::shared_ptr<AudioBuffer> source;
        std::vector<std::shared_ptr<BufferPipeline>> pipelines;
    };

    TEST_F(BufferPipelineTest, ACaptureThenATransformRunOncePerCycle)
    {
        const auto pipeline = make_pipeline();
        std::vector<uint32_t> captured;
        std::vector<uint32_t> transformed;
        int completed = 0;
        pipeline->on_complete([&completed] { ++completed; });

        *pipeline
            >> BufferOperation::capture_from(source).for_cycles(1).on_data_ready([&](DataVariant&, uint32_t cycle) { captured.push_back(cycle); })
            >> BufferOperation::transform([&](DataVariant& data, uint32_t cycle) {
                   transformed.push_back(cycle);
                   return data;
               });
        pipeline->execute_for_cycles(3);
        run(pipeline);

        EXPECT_EQ(captured, (std::vector<uint32_t> { 0, 1, 2 }));
        EXPECT_EQ(transformed, (std::vector<uint32_t> { 0, 1, 2 }));
        EXPECT_EQ(completed, 1);
        EXPECT_FALSE(pipeline->is_running());
        EXPECT_EQ(pipeline->get_current_cycle(), 3U);
    }

    TEST_F(BufferPipelineTest, ATransformSeesTheBufferContents)
    {
        const auto pipeline = make_pipeline();
        std::vector<double> seen;

        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::transform([&](DataVariant& data, uint32_t) {
                   seen = buffer_pipeline_values_of(data);
                   return data;
               });
        pipeline->execute_once();
        run(pipeline);

        EXPECT_EQ(seen, ramp_blocks(0, 1, block));
    }

    TEST_F(BufferPipelineTest, AccumulationJoinsTheCapturedBlocksInOrder)
    {
        const auto pipeline = make_pipeline();
        std::vector<std::vector<double>> seen;

        *pipeline
            >> BufferOperation::capture_from(source).for_cycles(4).on_data_ready(advancing_source())
            >> BufferOperation::transform([&](DataVariant& data, uint32_t) {
                   seen.push_back(buffer_pipeline_values_of(data));
                   return data;
               });
        pipeline->execute_for_cycles(1);
        run(pipeline);

        ASSERT_EQ(seen.size(), 1U);
        EXPECT_EQ(seen[0], ramp_blocks(0, 4, block));
    }

    TEST_F(BufferPipelineTest, AccumulationStartsOverEveryCycle)
    {
        const auto pipeline = make_pipeline();
        std::vector<std::vector<double>> seen;

        *pipeline
            >> BufferOperation::capture_from(source).for_cycles(4).on_data_ready(advancing_source())
            >> BufferOperation::transform([&](DataVariant& data, uint32_t) {
                   seen.push_back(buffer_pipeline_values_of(data));
                   return data;
               });
        pipeline->execute_for_cycles(2);
        run(pipeline);

        ASSERT_EQ(seen.size(), 2U);
        EXPECT_EQ(seen[0], ramp_blocks(0, 4, block));
        EXPECT_EQ(seen[1], ramp_blocks(4, 4, block));
    }

    TEST_F(BufferPipelineTest, ACircularCaptureKeepsTheNewestSamples)
    {
        const auto pipeline = make_pipeline();
        std::vector<double> seen;

        *pipeline
            >> BufferOperation::capture_from(source).for_cycles(5).as_circular(static_cast<uint32_t>(2 * block)).on_data_ready(advancing_source())
            >> BufferOperation::transform([&](DataVariant& data, uint32_t) {
                   seen = buffer_pipeline_values_of(data);
                   return data;
               });
        pipeline->execute_for_cycles(1);
        run(pipeline);

        EXPECT_EQ(seen, ramp_blocks(3, 2, block));
    }

    TEST_F(BufferPipelineTest, AnOverlappingWindowSlidesByTheHop)
    {
        const auto pipeline = make_pipeline();
        std::vector<double> seen;

        *pipeline
            >> BufferOperation::capture_from(source).for_cycles(5).with_window(static_cast<uint32_t>(2 * block), 0.5F).on_data_ready(advancing_source())
            >> BufferOperation::transform([&](DataVariant& data, uint32_t) {
                   seen = buffer_pipeline_values_of(data);
                   return data;
               });
        pipeline->execute_for_cycles(1);
        run(pipeline);

        EXPECT_EQ(seen, ramp_blocks(3, 2, block));
    }

    TEST_F(BufferPipelineTest, AWindowWithoutOverlapRestartsOnceFull)
    {
        const auto pipeline = make_pipeline();
        std::vector<double> seen;

        *pipeline
            >> BufferOperation::capture_from(source).for_cycles(5).with_window(static_cast<uint32_t>(2 * block), 0.0F).on_data_ready(advancing_source())
            >> BufferOperation::transform([&](DataVariant& data, uint32_t) {
                   seen = buffer_pipeline_values_of(data);
                   return data;
               });
        pipeline->execute_for_cycles(1);
        run(pipeline);

        EXPECT_EQ(seen, ramp_blocks(4, 1, block));
    }

    TEST_F(BufferPipelineTest, ATriggeredCaptureKeepsDataOnlyOnceItsConditionHolds)
    {
        const auto pipeline = make_pipeline();
        std::vector<size_t> sizes;
        int asked = 0;

        *pipeline
            >> BufferOperation::capture_from(source).until_condition([&asked] { return ++asked >= 3; })
            >> BufferOperation::transform([&](DataVariant& data, uint32_t) {
                   sizes.push_back(size_of(data));
                   return data;
               });
        pipeline->execute_for_cycles(3);
        run(pipeline);

        EXPECT_EQ(sizes, (std::vector<size_t> { 0, 0, block }));
    }

    TEST_F(BufferPipelineTest, OnCaptureProcessingRunsTheDefaultProcessorBeforeEachRead)
    {
        const auto fill = std::make_shared<FillProcessor>();
        source->set_default_processor(fill);
        const auto pipeline = make_pipeline();
        std::vector<double> first_samples;

        *pipeline
            >> BufferOperation::capture_from(source).for_cycles(3).on_capture_processing().on_data_ready([&](DataVariant& data, uint32_t) {
                   first_samples.push_back(buffer_pipeline_values_of(data).front());
               });
        pipeline->execute_for_cycles(1);
        run(pipeline);

        EXPECT_EQ(fill->runs, 3U);
        EXPECT_EQ(first_samples, (std::vector<double> { sample(0), sample(block), sample(2 * block) }));
    }

    TEST_F(BufferPipelineTest, AutomaticAndManualProcessingNeverRunTheDefaultProcessor)
    {
        const auto fill = std::make_shared<FillProcessor>();
        source->set_default_processor(fill);
        const auto automatic = make_pipeline();
        const auto manual = make_pipeline();

        *automatic >> BufferOperation::capture_from(source).for_cycles(2).auto_processing();
        *manual >> BufferOperation::capture_from(source).for_cycles(2).manual_processing();
        automatic->execute_for_cycles(1);
        manual->execute_for_cycles(1);
        run(automatic);
        run(manual);

        EXPECT_EQ(fill->runs, 0U);
    }

    TEST_F(BufferPipelineTest, ACapturedBlockIsRoutedStraightIntoASoundStream)
    {
        const auto stream = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto pipeline = make_pipeline();

        *pipeline
            >> BufferOperation::capture_from(source).for_cycles(3).on_data_ready(advancing_source())
            >> BufferOperation::route_to_container(stream);
        pipeline->execute_for_cycles(1);
        run(pipeline);

        EXPECT_EQ(stream->get_write_head(0), 3 * block);
        const auto frames = stream->get_channel_frames(0, 0, 3 * block);
        EXPECT_EQ(std::vector<double>(frames.begin(), frames.end()), ramp_blocks(0, 3, block));
    }

    TEST_F(BufferPipelineTest, TheRouteChannelSelectsTheStreamChannel)
    {
        const auto stream = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 2);
        const auto pipeline = make_pipeline();

        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::route_to_container(stream, 1);
        pipeline->execute_for_cycles(1);
        run(pipeline);

        EXPECT_EQ(stream->get_write_head(0), 0U);
        EXPECT_EQ(stream->get_write_head(1), block);
        const auto frames = stream->get_channel_frames(1, 0, block);
        EXPECT_EQ(std::vector<double>(frames.begin(), frames.end()), ramp_blocks(0, 1, block));
    }

    TEST_F(BufferPipelineTest, WhatIsRoutedIsWhatTheTransformReturned)
    {
        const auto stream = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto pipeline = make_pipeline();

        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::transform([](DataVariant& data, uint32_t) {
                   auto values = std::get<std::vector<double>>(data);
                   for (double& value : values) {
                       value *= 0.5;
                   }
                   return DataVariant(std::move(values));
               })
            >> BufferOperation::route_to_container(stream);
        pipeline->execute_for_cycles(1);
        run(pipeline);

        std::vector<double> expected = ramp_blocks(0, 1, block);
        for (double& value : expected) {
            value *= 0.5;
        }
        const auto frames = stream->get_channel_frames(0, 0, block);
        EXPECT_EQ(std::vector<double>(frames.begin(), frames.end()), expected);
    }

    TEST_F(BufferPipelineTest, ARoutedBufferTakesTheDataWhenTheManagerNextProcesses)
    {
        const auto target = make_buffer();
        manager->add_buffer(target, ProcessingToken::AUDIO_BACKEND, 0);
        const auto pipeline = make_pipeline();

        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::route_to_buffer(target);
        pipeline->execute_for_cycles(1);
        run(pipeline);

        EXPECT_EQ(target->get_data(), std::vector<double>(block, 0.0));
        manager->process_token(ProcessingToken::AUDIO_BACKEND, 1);
        EXPECT_EQ(target->get_data(), ramp_blocks(0, 1, block));
    }

    TEST_F(BufferPipelineTest, LoadingFillsTheBufferWithTheRequestedRangeEveryCycle)
    {
        const auto stream = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto ramp = ramp_blocks(0, 4, block);
        stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(ramp) }, 0);
        const auto target = make_buffer();
        const auto pipeline = make_pipeline();
        std::vector<std::vector<double>> after_cycle;
        pipeline->with_lifecycle({}, [&](uint32_t) { after_cycle.push_back(target->get_data()); });

        *pipeline >> BufferOperation::load_from_container(stream, target, 0, static_cast<uint32_t>(block));
        pipeline->execute_for_cycles(2);
        run(pipeline);

        ASSERT_EQ(after_cycle.size(), 2U);
        EXPECT_EQ(after_cycle[0], ramp_blocks(0, 1, block));
        EXPECT_EQ(after_cycle[1], ramp_blocks(0, 1, block));
    }

    TEST_F(BufferPipelineTest, LoadingWithoutALengthTakesTheRestOfTheStream)
    {
        const auto stream = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto ramp = ramp_blocks(0, 4, block);
        stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(ramp) }, 0);
        const auto whole = make_buffer();
        const auto tail = make_buffer();
        const auto pipeline = make_pipeline();

        *pipeline >> BufferOperation::load_from_container(stream, whole);
        *pipeline >> BufferOperation::load_from_container(stream, tail, 3 * block);
        pipeline->execute_once();
        run(pipeline);

        EXPECT_EQ(whole->get_data(), ramp);
        EXPECT_EQ(tail->get_data(), ramp_blocks(3, 1, block));
    }

    TEST_F(BufferPipelineTest, LoadingLeavesTheStreamsReadPositionAlone)
    {
        const auto stream = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto ramp = ramp_blocks(0, 4, block);
        stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(ramp) }, 0);
        stream->set_read_position({ 7 });
        const auto pipeline = make_pipeline();

        *pipeline >> BufferOperation::load_from_container(stream, make_buffer(), 0, static_cast<uint32_t>(block));
        pipeline->execute_for_cycles(2);
        run(pipeline);

        EXPECT_EQ(stream->get_read_position(), (std::vector<uint64_t> { 7 }));
    }

    TEST_F(BufferPipelineTest, LoadingStartsAtTheRequestedFrame)
    {
        const auto stream = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto ramp = ramp_blocks(0, 4, block);
        stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(ramp) }, 0);
        const auto target = make_buffer();
        const auto pipeline = make_pipeline();

        *pipeline >> BufferOperation::load_from_container(stream, target, 2 * block, static_cast<uint32_t>(block));
        pipeline->execute_once();
        run(pipeline);

        EXPECT_EQ(target->get_data(), ramp_blocks(2, 1, block));
    }

    TEST_F(BufferPipelineTest, FusingBuffersWritesTheFusedResultIntoTheTarget)
    {
        const auto low = make_buffer();
        const auto high = make_buffer();
        low->get_data().assign(block, 1.0);
        high->get_data().assign(block, 3.0);
        const auto target = make_buffer();
        const auto pipeline = make_pipeline();
        std::vector<uint32_t> cycles;

        *pipeline
            >> BufferOperation::fuse_data(
                { low, high },
                [&](std::vector<DataVariant>& inputs, uint32_t cycle) {
                    cycles.push_back(cycle);
                    auto fused = std::get<std::vector<double>>(inputs[0]);
                    const auto& other = std::get<std::vector<double>>(inputs[1]);
                    for (size_t i = 0; i < fused.size(); ++i) {
                        fused[i] = (fused[i] + other[i]) / 2.0;
                    }
                    return DataVariant(std::move(fused));
                },
                target);
        pipeline->execute_for_cycles(2);
        run(pipeline);

        EXPECT_EQ(cycles, (std::vector<uint32_t> { 0, 1 }));
        EXPECT_EQ(target->get_data(), std::vector<double>(block, 2.0));
    }

    TEST_F(BufferPipelineTest, FusingStreamsWritesTheFusedResultIntoTheTargetStream)
    {
        const auto left = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto right = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto target = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto ramp = ramp_blocks(0, 1, block);
        const std::vector<double> constant(block, 10.0);
        left->write_frames(std::vector<std::span<const double>> { std::span<const double>(ramp) }, 0);
        right->write_frames(std::vector<std::span<const double>> { std::span<const double>(constant) }, 0);
        const auto pipeline = make_pipeline();

        *pipeline
            >> BufferOperation::fuse_containers(
                { left, right },
                [](std::vector<DataVariant>& inputs, uint32_t) {
                    auto fused = std::get<std::vector<double>>(inputs[0]);
                    const auto& other = std::get<std::vector<double>>(inputs[1]);
                    for (size_t i = 0; i < fused.size(); ++i) {
                        fused[i] += other[i];
                    }
                    return DataVariant(std::move(fused));
                },
                target);
        pipeline->execute_once();
        run(pipeline);

        std::vector<double> expected = ramp;
        for (double& value : expected) {
            value += 10.0;
        }
        EXPECT_EQ(target->get_write_head(0), block);
        const auto frames = target->get_channel_frames(0, 0, block);
        EXPECT_EQ(std::vector<double>(frames.begin(), frames.end()), expected);
    }

    TEST_F(BufferPipelineTest, AnyDataShapeCanBeRoutedIntoAVideoStream)
    {
        const auto video = std::make_shared<DynamicVideoStream>(VideoSupport::rgba8_spec(0));
        const auto pipeline = make_pipeline();

        *pipeline
            >> BufferOperation::transform([](DataVariant&, uint32_t) { return DataVariant(VideoSupport::frames_bytes(0, 2)); })
            >> BufferOperation::route_to_container(video);
        pipeline->execute_once();
        run(pipeline);

        EXPECT_EQ(video->get_write_head(), 2U);
        EXPECT_EQ(VideoSupport::pixels_of(*video, 0), VideoSupport::frame_bytes(0));
        EXPECT_EQ(VideoSupport::pixels_of(*video, 1), VideoSupport::frame_bytes(1));
    }

    TEST_F(BufferPipelineTest, ADispatchHandlerReceivesTheLatestDataAndTheCycle)
    {
        const auto pipeline = make_pipeline();
        std::vector<uint32_t> cycles;
        std::vector<double> first_samples;

        *pipeline
            >> BufferOperation::capture_from(source).on_data_ready(advancing_source())
            >> BufferOperation::dispatch_to([&](DataVariant& data, uint32_t cycle) {
                   cycles.push_back(cycle);
                   first_samples.push_back(buffer_pipeline_values_of(data).front());
               });
        pipeline->execute_for_cycles(3);
        run(pipeline);

        EXPECT_EQ(cycles, (std::vector<uint32_t> { 0, 1, 2 }));
        EXPECT_EQ(first_samples, (std::vector<double> { sample(0), sample(block), sample(2 * block) }));
    }

    TEST_F(BufferPipelineTest, AnOperationEveryNCyclesRunsOnTheMultiples)
    {
        const auto pipeline = make_pipeline();
        std::vector<uint32_t> cycles;
        auto transform = BufferOperation::transform([&](DataVariant& data, uint32_t cycle) {
            cycles.push_back(cycle);
            return data;
        });
        transform.every_n_cycles(3);

        *pipeline >> BufferOperation::capture_from(source);
        *pipeline >> std::move(transform);
        pipeline->execute_for_cycles(9);
        run(pipeline);

        EXPECT_EQ(cycles, (std::vector<uint32_t> { 0, 3, 6 }));
    }

    class PipelineGateTest : public BufferPipelineTest, public ::testing::WithParamInterface<ExecutionStrategy> {
    protected:
        std::shared_ptr<BufferPipeline> make_gated()
        {
            auto pipeline = make_pipeline();
            pipeline->with_strategy(GetParam());
            return pipeline;
        }

        BufferOperation noting(std::vector<uint32_t>& cycles)
        {
            return BufferOperation::dispatch_to([&cycles](uint32_t cycle) { cycles.push_back(cycle); });
        }
    };

    TEST_P(PipelineGateTest, NothingAfterAFalseConditionRunsInThatCycleAndAllBeforeItDoes)
    {
        const auto pipeline = make_gated();
        std::vector<uint32_t> captured;
        std::vector<uint32_t> asked;
        std::vector<uint32_t> before;
        std::vector<uint32_t> after;
        std::vector<uint32_t> last;
        *pipeline
            >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t cycle) { captured.push_back(cycle); })
            >> noting(before)
            >> BufferOperation::when([&](uint32_t cycle) { asked.push_back(cycle); return cycle % 2 == 0; })
            >> noting(after)
            >> noting(last);
        pipeline->execute_for_cycles(5);
        run(pipeline);

        const std::vector<uint32_t> every { 0, 1, 2, 3, 4 };
        const std::vector<uint32_t> open { 0, 2, 4 };
        EXPECT_EQ(captured, every);
        EXPECT_EQ(before, every);
        EXPECT_EQ(asked, every) << "once a cycle";
        EXPECT_EQ(after, open);
        EXPECT_EQ(last, open);
    }

    TEST_P(PipelineGateTest, SeveralConditionsAllHaveToHoldAndNoneIsAskedPastAShutOne)
    {
        const auto pipeline = make_gated();
        std::vector<uint32_t> second;
        std::vector<uint32_t> after;
        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::when([](uint32_t cycle) { return cycle >= 2; })
            >> BufferOperation::when([&](uint32_t cycle) { second.push_back(cycle); return cycle != 3; })
            >> noting(after);
        pipeline->execute_for_cycles(5);
        run(pipeline);

        EXPECT_EQ(second, (std::vector<uint32_t> { 2, 3, 4 }));
        EXPECT_EQ(after, (std::vector<uint32_t> { 2, 4 }));
    }

    TEST_P(PipelineGateTest, AConditionThatIsNotDueOrHasNoFunctionLetsEverythingRun)
    {
        const auto pipeline = make_gated();
        auto seldom = BufferOperation::when([](uint32_t) { return false; });
        seldom.every_n_cycles(3);
        std::vector<uint32_t> after;
        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::when({})
            >> std::move(seldom)
            >> noting(after);
        pipeline->execute_for_cycles(6);
        run(pipeline);

        EXPECT_EQ(after, (std::vector<uint32_t> { 1, 2, 4, 5 }));
    }

    TEST_P(PipelineGateTest, ACaptureAfterTheConditionIsHeardButItsRouteWritesOnlyWhileOpenAndNothingTwice)
    {
        const auto pipeline = make_gated();
        const auto stream = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        int heard = 0;
        *pipeline
            >> BufferOperation::when([](uint32_t cycle) { return cycle != 1; })
            >> BufferOperation::capture_from(source).for_cycles(2).on_data_ready([&](DataVariant&, uint32_t) {
                   ++heard;
                   set_source_block(++next_block);
               })
            >> BufferOperation::route_to_container(stream);
        pipeline->execute_for_cycles(3);
        run(pipeline);

        EXPECT_EQ(heard, 6);
        EXPECT_EQ(stream->get_num_frames(), 4 * block) << "two blocks in each of the two open cycles";
    }

    TEST_P(PipelineGateTest, ShutForGoodItStillEndsByItsCount)
    {
        const auto pipeline = make_gated();
        std::vector<uint32_t> after;
        *pipeline >> BufferOperation::when([](uint32_t) { return false; }) >> noting(after);
        pipeline->execute_for_cycles(4);
        run(pipeline);

        EXPECT_TRUE(after.empty());
        EXPECT_FALSE(pipeline->is_running());
        EXPECT_EQ(pipeline->get_current_cycle(), 4U);
    }

    INSTANTIATE_TEST_SUITE_P(Strategies, PipelineGateTest,
        ::testing::Values(ExecutionStrategy::PHASED, ExecutionStrategy::STREAMING),
        [](const ::testing::TestParamInfo<ExecutionStrategy>& info) { return info.param == ExecutionStrategy::PHASED ? "Phased" : "Streaming"; });

    TEST_F(BufferPipelineTest, AStreamingModifierActsOnTheBufferWhileRunningAndLetsGoAfterwards)
    {
        const auto target = make_buffer();
        target->get_data().assign(block, 1.0);
        manager->add_buffer(target, ProcessingToken::AUDIO_BACKEND, 0);
        const auto pipeline = make_pipeline();
        auto modify = BufferOperation::modify_buffer(target, [](const std::shared_ptr<AudioBuffer>& buffer) {
            for (double& value : buffer->get_data()) {
                value *= 0.5;
            }
        });
        modify.as_streaming();

        *pipeline >> std::move(modify);
        pipeline->execute_for_cycles(4);
        for (uint32_t i = 0; i < 100 && pipeline->is_running(); ++i) {
            tick();
            manager->process_token(ProcessingToken::AUDIO_BACKEND, 1);
        }

        const double settled = target->get_data().front();
        EXPECT_LT(settled, 1.0);
        EXPECT_GT(settled, 0.0);
        manager->process_token(ProcessingToken::AUDIO_BACKEND, 1);
        manager->process_token(ProcessingToken::AUDIO_BACKEND, 1);
        EXPECT_DOUBLE_EQ(target->get_data().front(), settled);
    }

    TEST_F(BufferPipelineTest, StreamingFlowsEachCapturedBlockThroughToTheNextOperation)
    {
        const auto pipeline = make_pipeline();
        std::vector<size_t> sizes;

        pipeline->with_strategy(ExecutionStrategy::STREAMING);
        *pipeline
            >> BufferOperation::capture_from(source).for_cycles(3).on_data_ready(advancing_source())
            >> BufferOperation::transform([&](DataVariant& data, uint32_t) {
                   sizes.push_back(size_of(data));
                   return data;
               });
        pipeline->execute_for_cycles(1);
        run(pipeline);

        EXPECT_EQ(sizes, (std::vector<size_t> { block, 2 * block, 3 * block }));
    }

    TEST_F(BufferPipelineTest, StreamingKeepsFlowingOverSeveralCycles)
    {
        const auto pipeline = make_pipeline();
        std::vector<uint32_t> transformed;

        pipeline->with_strategy(ExecutionStrategy::STREAMING);
        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::transform([&](DataVariant& data, uint32_t cycle) {
                   transformed.push_back(cycle);
                   return data;
               });
        pipeline->execute_for_cycles(3);
        run(pipeline);

        EXPECT_EQ(transformed, (std::vector<uint32_t> { 0, 1, 2 }));
    }

    TEST_F(BufferPipelineTest, ExecuteOnceRunsExactlyOneCycle)
    {
        const auto pipeline = make_pipeline();
        std::vector<uint32_t> captured;
        int completed = 0;
        pipeline->on_complete([&completed] { ++completed; });

        *pipeline >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t cycle) { captured.push_back(cycle); });
        pipeline->execute_once();
        run(pipeline);

        EXPECT_EQ(captured, (std::vector<uint32_t> { 0 }));
        EXPECT_EQ(completed, 1);
        EXPECT_FALSE(pipeline->is_running());
    }

    TEST_F(BufferPipelineTest, BufferRateExecutionRunsTheGivenNumberOfCycles)
    {
        const auto pipeline = make_pipeline();
        int captured = 0;

        *pipeline >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++captured; });
        pipeline->execute_buffer_rate(5);
        run(pipeline);

        EXPECT_EQ(captured, 5);
    }

    TEST_F(BufferPipelineTest, AContinuousPipelineKeepsRunningUntilItIsEnded)
    {
        const auto pipeline = make_pipeline();
        int captured = 0;

        *pipeline >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++captured; });
        pipeline->execute_continuous();
        tick(12);

        EXPECT_TRUE(pipeline->is_running());
        EXPECT_GE(captured, 10);

        pipeline->end();

        EXPECT_FALSE(pipeline->is_running());
    }

    TEST_F(BufferPipelineTest, StoppingAContinuousPipelineEndsItAtTheEndOfTheCycleInProgress)
    {
        const auto pipeline = make_pipeline();
        int captured = 0;

        *pipeline >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++captured; });
        pipeline->execute_continuous();
        tick(4);
        pipeline->stop_continuous();
        tick(2);
        const int at_stop = captured;
        tick(6);

        EXPECT_EQ(captured, at_stop);
        EXPECT_FALSE(pipeline->is_running());
    }

    TEST_F(BufferPipelineTest, EndingCancelsARunningPipelineAndReportsCompletionOnce)
    {
        const auto pipeline = make_pipeline();
        int completed = 0;
        pipeline->on_complete([&completed] { ++completed; });

        *pipeline >> BufferOperation::capture_from(source);
        pipeline->execute_continuous();
        tick(3);
        ASSERT_TRUE(pipeline->is_running());

        pipeline->end();
        pipeline->end();

        EXPECT_FALSE(pipeline->is_running());
        EXPECT_EQ(completed, 1);
    }

    TEST_F(BufferPipelineTest, AnEmptyPipelineFinishesAtOnce)
    {
        const auto pipeline = make_pipeline();

        pipeline->execute_for_cycles(3);
        tick();

        EXPECT_FALSE(pipeline->is_running());
    }

    TEST_F(BufferPipelineTest, ExecutingWithoutASchedulerIsRefused)
    {
        const auto pipeline = std::make_shared<BufferPipeline>();

        EXPECT_THROW(pipeline->execute_once(), std::runtime_error);
        EXPECT_THROW(pipeline->execute_for_cycles(2), std::runtime_error);
        EXPECT_THROW(pipeline->execute_buffer_rate(2), std::runtime_error);
        EXPECT_THROW(pipeline->execute_scheduled(2, 8), std::runtime_error);
    }

    TEST_F(BufferPipelineTest, EachCaptureIterationWaitsOneBufferCycle)
    {
        const auto pipeline = make_pipeline();
        std::vector<uint32_t> at_tick;

        *pipeline >> BufferOperation::capture_from(source).for_cycles(4).on_data_ready([&](DataVariant&, uint32_t) { at_tick.push_back(ticks); });
        pipeline->execute_for_cycles(1);
        run(pipeline);

        ASSERT_EQ(at_tick.size(), 4U);
        for (size_t i = 1; i < at_tick.size(); ++i) {
            EXPECT_EQ(at_tick[i] - at_tick[i - 1], 1U) << i;
        }
    }

    TEST_F(BufferPipelineTest, TheHarnessResumesASampleDelayOnceEnoughSamplesHavePassed)
    {
        int hits = 0;
        const auto routine = std::make_shared<Vruta::SoundRoutine>(count_sample_delays(hits, 4 * block));
        scheduler->add_task(routine);

        tick(40);

        EXPECT_EQ(hits, 3);
        EXPECT_FALSE(routine->is_active());
    }

    TEST_F(BufferPipelineTest, ScheduledExecutionSpacesOperationsBySamples)
    {
        const auto plain = make_pipeline();
        *plain
            >> BufferOperation::capture_from(source)
            >> BufferOperation::transform([](DataVariant& data, uint32_t) { return data; });
        plain->execute_for_cycles(3);
        const uint32_t plain_ticks = run(plain);

        const auto spaced = make_pipeline();
        std::vector<uint32_t> transformed_at;
        *spaced
            >> BufferOperation::capture_from(source)
            >> BufferOperation::transform([&](DataVariant& data, uint32_t) {
                   transformed_at.push_back(ticks);
                   return data;
               });
        spaced->execute_scheduled(3, 4 * block);
        const uint32_t spaced_ticks = run(spaced);

        EXPECT_EQ(transformed_at.size(), 3U);
        EXPECT_GE(spaced_ticks, plain_ticks + 3 * 2);
    }

    TEST_F(BufferPipelineTest, LifecycleCallbacksBracketEveryCycle)
    {
        const auto pipeline = make_pipeline();
        std::vector<std::string> events;
        pipeline->with_lifecycle(
            [&](uint32_t cycle) { events.push_back("start" + std::to_string(cycle)); },
            [&](uint32_t cycle) { events.push_back("end" + std::to_string(cycle)); });

        *pipeline >> BufferOperation::capture_from(source);
        pipeline->execute_for_cycles(3);
        run(pipeline);

        EXPECT_EQ(events, (std::vector<std::string> { "start0", "end0", "start1", "end1", "start2", "end2" }));
    }

    TEST_F(BufferPipelineTest, AnAsynchronousBranchRunsWhenItsConditionHolds)
    {
        const auto pipeline = make_pipeline();
        int main_captures = 0;
        int branch_runs = 0;

        *pipeline >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++main_captures; });
        pipeline->branch_if(
            [](uint32_t cycle) { return cycle % 3 == 0; },
            [&](BufferPipeline& branch) {
                branch >> BufferOperation::dispatch_to([&](DataVariant&, uint32_t) { ++branch_runs; });
            },
            false);
        pipeline->execute_for_cycles(9);
        run(pipeline);
        tick(6);

        EXPECT_EQ(main_captures, 9);
        EXPECT_EQ(branch_runs, 3);
    }

    TEST_F(BufferPipelineTest, ASynchronousBranchFinishesInsideTheCycleThatStartedIt)
    {
        const auto pipeline = make_pipeline();
        std::vector<std::string> events;
        pipeline->with_lifecycle(
            [&](uint32_t cycle) { events.push_back("start" + std::to_string(cycle)); },
            [&](uint32_t cycle) { events.push_back("end" + std::to_string(cycle)); });

        *pipeline >> BufferOperation::capture_from(source);
        pipeline->branch_if(
            [](uint32_t cycle) { return cycle == 1; },
            [&](BufferPipeline& branch) {
                branch >> BufferOperation::dispatch_to([&](DataVariant&, uint32_t) { events.emplace_back("branch"); });
            },
            true);
        pipeline->execute_for_cycles(3);
        run(pipeline);

        const auto start = std::ranges::find(events, "start1");
        const auto branch = std::ranges::find(events, "branch");
        const auto end = std::ranges::find(events, "end1");
        ASSERT_NE(branch, events.end());
        EXPECT_LT(start, branch);
        EXPECT_LT(branch, end);
    }

    TEST_F(BufferPipelineTest, ARouteAfterAGatedCaptureWritesOnlyWhatTheGateLetThrough)
    {
        const auto stream = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto pipeline = make_pipeline();
        int asked = 0;

        *pipeline
            >> BufferOperation::capture(Kriya::BufferCapture(source)
                    .until_condition([&asked] { return ++asked == 2; })
                    .on_data_ready([this](DataVariant&, uint32_t) { set_source_block(++next_block); }))
            >> BufferOperation::route_to_container(stream);
        pipeline->execute_for_cycles(3);
        run(pipeline);

        ASSERT_EQ(stream->get_write_head(0), block);
        const auto frames = stream->get_channel_frames(0, 0, block);
        EXPECT_EQ(std::vector<double>(frames.begin(), frames.end()), ramp_blocks(1, 1, block));
    }

    TEST_F(BufferPipelineTest, ARouteAfterAWindowedCaptureWritesTheWindowNotEveryBlock)
    {
        const auto stream = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto pipeline = make_pipeline();

        *pipeline
            >> BufferOperation::capture_from(source).for_cycles(4).with_window(static_cast<uint32_t>(2 * block), 0.0F).on_data_ready(advancing_source())
            >> BufferOperation::route_to_container(stream);
        pipeline->execute_for_cycles(1);
        run(pipeline);

        ASSERT_EQ(stream->get_write_head(0), 2 * block);
        const auto frames = stream->get_channel_frames(0, 0, 2 * block);
        EXPECT_EQ(std::vector<double>(frames.begin(), frames.end()), ramp_blocks(2, 2, block));
    }

    TEST_F(BufferPipelineTest, ATriggeredCaptureDoesNotHandOnAnEarlierCyclesData)
    {
        const auto pipeline = make_pipeline();
        std::vector<size_t> sizes;
        int asked = 0;

        *pipeline
            >> BufferOperation::capture_from(source).until_condition([&asked] { return ++asked == 1; })
            >> BufferOperation::transform([&](DataVariant& data, uint32_t) {
                   sizes.push_back(size_of(data));
                   return data;
               });
        pipeline->execute_for_cycles(3);
        run(pipeline);

        EXPECT_EQ(sizes, (std::vector<size_t> { block, 0, 0 }));
    }

    TEST_F(BufferPipelineTest, FrameRateStreamingRunsEveryOperationEveryCycle)
    {
        FrameScheduler frames;
        const auto pipeline = BufferPipeline::create(frames.scheduler, manager);
        pipelines.push_back(pipeline);
        pipeline->with_strategy(ExecutionStrategy::STREAMING);
        int dispatched = 0;

        *pipeline >> BufferOperation::dispatch_to([&](DataVariant&, uint32_t) { ++dispatched; });
        pipeline->execute_frame_rate(4);
        for (int i = 0; i < 12; ++i) {
            frames.tick();
        }

        EXPECT_EQ(dispatched, 4);
    }

    TEST_F(BufferPipelineTest, FrameRateStreamingRunsAStepOnceThoughItIsAlsoFlowedInto)
    {
        FrameScheduler frames;
        const auto pipeline = BufferPipeline::create(frames.scheduler, manager);
        pipelines.push_back(pipeline);
        pipeline->with_strategy(ExecutionStrategy::STREAMING);
        int dispatched = 0;

        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::dispatch_to([&](DataVariant&, uint32_t) { ++dispatched; });
        pipeline->execute_frame_rate(3);
        for (int i = 0; i < 12; ++i) {
            frames.tick();
        }

        EXPECT_EQ(dispatched, 3);
    }

    struct FailurePoint {
        std::string name;
        std::function<void(BufferPipeline&)> arrange;
    };

    class BufferPipelineFailureTest : public BufferPipelineTest,
                                      public ::testing::WithParamInterface<FailurePoint> { };

    TEST_P(BufferPipelineFailureTest, AFailureEndsThatPipelineOnceAndLeavesOthersRunning)
    {
        const auto healthy = make_pipeline();
        int healthy_cycles = 0;
        *healthy >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++healthy_cycles; });
        healthy->execute_continuous();

        for (const auto strategy : { ExecutionStrategy::PHASED, ExecutionStrategy::STREAMING }) {
            SCOPED_TRACE(static_cast<int>(strategy));
            const auto failing = make_pipeline();
            int completed = 0;
            failing->with_strategy(strategy);
            *failing >> BufferOperation::capture_from(source);
            GetParam().arrange(*failing);
            failing->on_complete([&completed] { ++completed; });
            failing->execute_continuous();
            tick(6);

            EXPECT_FALSE(failing->is_running());
            EXPECT_EQ(completed, 1);
            failing->end();
            EXPECT_EQ(completed, 1);
        }

        const int before = healthy_cycles;
        tick(3);
        EXPECT_TRUE(healthy->is_running());
        EXPECT_EQ(healthy_cycles, before + 3);
    }

    INSTANTIATE_TEST_SUITE_P(EveryCallable, BufferPipelineFailureTest,
        ::testing::Values(
            FailurePoint { "Transform", [](BufferPipeline& pipeline) {
                              pipeline >> BufferOperation::transform([](DataVariant&, uint32_t) -> DataVariant { throw std::runtime_error("transform"); });
                          } },
            FailurePoint { "NotAStandardException", [](BufferPipeline& pipeline) {
                              pipeline >> BufferOperation::dispatch_to([](DataVariant&, uint32_t) { throw 7; });
                          } },
            FailurePoint { "CycleHandler", [](BufferPipeline& pipeline) {
                              pipeline >> BufferOperation::dispatch_to([](uint32_t) { throw std::runtime_error("cycle handler"); });
                          } },
            FailurePoint { "CycleStart", [](BufferPipeline& pipeline) {
                              pipeline.with_lifecycle([](uint32_t) { throw std::runtime_error("start"); }, {});
                          } },
            FailurePoint { "CycleEnd", [](BufferPipeline& pipeline) {
                              pipeline.with_lifecycle({}, [](uint32_t) { throw std::runtime_error("end"); });
                          } },
            FailurePoint { "When", [](BufferPipeline& pipeline) {
                              pipeline >> BufferOperation::when([](uint32_t) -> bool { throw std::runtime_error("when"); });
                          } },
            FailurePoint { "BranchCondition", [](BufferPipeline& pipeline) {
                              pipeline.branch_if([](uint32_t) -> bool { throw std::runtime_error("condition"); },
                                  [](BufferPipeline& branch) { branch >> BufferOperation::dispatch_to([](DataVariant&, uint32_t) { }); });
                          } }),
        [](const ::testing::TestParamInfo<FailurePoint>& info) { return info.param.name; });

    TEST_F(BufferPipelineTest, AFailingBranchDoesNotStopItsParent)
    {
        const auto pipeline = make_pipeline();
        int captured = 0;
        *pipeline >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++captured; });
        pipeline->branch_if([](uint32_t cycle) { return cycle == 1; },
            [](BufferPipeline& branch) {
                branch >> BufferOperation::dispatch_to([](DataVariant&, uint32_t) { throw std::runtime_error("branch"); });
            },
            true);
        pipeline->execute_for_cycles(4);
        run(pipeline);

        EXPECT_EQ(captured, 4);
        EXPECT_FALSE(pipeline->is_running());
    }

    TEST_F(BufferPipelineTest, AThrowingCompletionCallbackStillEndsThePipeline)
    {
        const auto pipeline = make_pipeline();
        *pipeline >> BufferOperation::capture_from(source);
        pipeline->on_complete([] { throw std::runtime_error("complete"); });
        pipeline->execute_for_cycles(2);
        run(pipeline);

        EXPECT_FALSE(pipeline->is_running());
    }

    TEST_F(BufferPipelineTest, AFrameRateFailureEndsThePipelineOnce)
    {
        for (const auto strategy : { ExecutionStrategy::PHASED, ExecutionStrategy::STREAMING }) {
            SCOPED_TRACE(static_cast<int>(strategy));
            FrameScheduler frames;
            const auto pipeline = BufferPipeline::create(frames.scheduler, manager);
            pipelines.push_back(pipeline);
            int completed = 0;
            pipeline->with_strategy(strategy);
            *pipeline >> BufferOperation::dispatch_to([](DataVariant&, uint32_t) { throw std::runtime_error("dispatch"); });
            pipeline->on_complete([&completed] { ++completed; });
            pipeline->execute_frame_rate();
            for (int i = 0; i < 4; ++i) {
                frames.tick();
            }

            EXPECT_FALSE(pipeline->is_running());
            EXPECT_EQ(completed, 1);
            pipeline->end();
        }
    }

    TEST_F(BufferPipelineTest, EndingFromInsideACycleReportsCompletionOnce)
    {
        const auto pipeline = make_pipeline();
        int completed = 0;
        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::dispatch_to([raw = pipeline.get()](DataVariant&, uint32_t) { raw->end(); });
        pipeline->on_complete([&completed] { ++completed; });
        pipeline->execute_continuous();
        tick(6);

        EXPECT_FALSE(pipeline->is_running());
        EXPECT_EQ(completed, 1);
    }

    TEST_F(BufferPipelineTest, AFinishedPipelineNobodyHoldsIsReleasedAfterItsLastBlockIsWritten)
    {
        const auto target = make_buffer();
        manager->add_buffer(target, ProcessingToken::AUDIO_BACKEND, 0);
        auto pipeline = BufferPipeline::create(scheduler, manager);
        const std::weak_ptr<BufferPipeline> watched = pipeline;

        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::route_to_buffer(target);
        pipeline->execute_for_cycles(1);
        run(pipeline);
        pipeline.reset();

        tick(3);
        EXPECT_FALSE(watched.expired());

        manager->process_token(ProcessingToken::AUDIO_BACKEND, 1);
        EXPECT_EQ(target->get_data(), ramp_blocks(0, 1, block));

        tick(2);
        EXPECT_TRUE(goes(watched));
    }

    TEST_F(BufferPipelineTest, AFailedPipelineNobodyHoldsIsReleased)
    {
        auto pipeline = BufferPipeline::create(scheduler, manager);
        const std::weak_ptr<BufferPipeline> watched = pipeline;
        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::dispatch_to([](DataVariant&, uint32_t) { throw std::runtime_error("dispatch"); });
        pipeline->execute_continuous();
        pipeline.reset();
        tick(6);

        EXPECT_TRUE(goes(watched));
    }

    TEST_F(BufferPipelineTest, AnEndedPipelineIsReleasedOnceTheSchedulerLetsItGo)
    {
        auto pipeline = BufferPipeline::create(scheduler, manager);
        const std::weak_ptr<BufferPipeline> watched = pipeline;
        *pipeline >> BufferOperation::capture_from(source);
        pipeline->execute_continuous();
        tick(2);
        pipeline->end();
        pipeline.reset();

        EXPECT_FALSE(watched.expired());
        tick(1);
        EXPECT_TRUE(goes(watched));
    }

    TEST_F(BufferPipelineTest, ASchedulerNobodyHoldsGoesWithWhatRunsOnItAndWhatEndedWithoutAnotherPass)
    {
        const auto stream = std::make_shared<Kakshya::DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        stream->enable_circular_buffer(block * 4);
        auto own = std::make_shared<Vruta::TaskScheduler>(k_buffer_pipeline_rate);
        const std::weak_ptr<Vruta::TaskScheduler> clock = own;

        const auto start = [&] {
            auto pipeline = BufferPipeline::create(own, manager);
            *pipeline >> BufferOperation::capture_from(source);
            pipeline->execute_continuous();
            return pipeline;
        };
        auto running = start();
        auto ended = start();
        auto playing = std::make_shared<Kriya::SamplingPipeline>(stream, *manager, own, 0U, static_cast<uint32_t>(block));
        playing->keep_while_playing();
        playing->build();
        playing->load(0, playing->slice_from_stream());
        playing->play_continuous(0);
        own->process_buffer_cycle_tasks();
        own->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, block);
        ended->end();

        const std::weak_ptr<BufferPipeline> watched_running = running;
        const std::weak_ptr<BufferPipeline> watched_ended = ended;
        const std::weak_ptr<Kriya::SamplingPipeline> watched_playing = playing;
        running.reset();
        ended.reset();
        playing.reset();
        ASSERT_FALSE(watched_running.expired());
        ASSERT_FALSE(watched_playing.expired());

        own.reset();

        EXPECT_TRUE(clock.expired());
        EXPECT_TRUE(watched_running.expired());
        EXPECT_TRUE(watched_ended.expired());
        EXPECT_TRUE(watched_playing.expired());
    }

    TEST_F(BufferPipelineTest, APipelineWhoseSchedulerIsGoneRefusesToRunAndEndsQuietly)
    {
        auto own = std::make_shared<Vruta::TaskScheduler>(k_buffer_pipeline_rate);
        const auto pipeline = BufferPipeline::create(own, manager);
        *pipeline >> BufferOperation::capture_from(source);
        pipeline->execute_continuous();
        own.reset();

        EXPECT_FALSE(pipeline->is_running());
        EXPECT_NO_THROW(pipeline->end());
        EXPECT_THROW(pipeline->execute_continuous(), std::runtime_error);
    }

    TEST_F(BufferPipelineTest, DroppingASamplerWhileItPlaysOnAnotherThreadIsSafe)
    {
        const auto stream = std::make_shared<Kakshya::DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        stream->enable_circular_buffer(block * 4);
        std::atomic<bool> running { true };
        std::thread audio([&] {
            while (running.load()) {
                tick(1);
            }
        });

        std::vector<std::weak_ptr<Kriya::SamplingPipeline>> watched;
        for (int round = 0; round < 300; ++round) {
            auto sampler = std::make_shared<Kriya::SamplingPipeline>(stream, *manager, scheduler, 0U, static_cast<uint32_t>(block));
            sampler->build();
            sampler->load(0, sampler->slice_from_stream());
            sampler->play_continuous(0);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            watched.push_back(sampler);
        }

        running.store(false);
        audio.join();
        for (const auto& sampler : watched) {
            EXPECT_TRUE(sampler.expired());
        }
    }

    TEST_F(BufferPipelineTest, APipelineCanBeStartedAgainFromItsCompletion)
    {
        FrameScheduler frames;
        const auto pipeline = BufferPipeline::create(frames.scheduler, manager);
        pipelines.push_back(pipeline);
        int captured = 0;
        int completed = 0;
        *pipeline >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++captured; });
        pipeline->on_complete([&, raw = pipeline.get()] {
            if (++completed == 1) {
                raw->execute_frame_rate(2);
            }
        });
        pipeline->execute_frame_rate(2);
        for (int i = 0; i < 12; ++i) {
            frames.tick();
        }

        EXPECT_EQ(captured, 4);
        EXPECT_EQ(completed, 2);
        EXPECT_FALSE(pipeline->is_running());
        pipeline->end();
    }

    TEST_F(BufferPipelineTest, AContinuousPipelineWithNothingToWaitForYieldsEveryBuffer)
    {
        constexpr int spinning = 1000;
        for (const auto strategy : { ExecutionStrategy::PHASED, ExecutionStrategy::STREAMING }) {
            SCOPED_TRACE(static_cast<int>(strategy));
            const auto pipeline = make_pipeline();
            int dispatched = 0;
            pipeline->with_strategy(strategy);
            pipeline->capture_timing(Vruta::DelayContext::SAMPLE_BASED);
            *pipeline >> BufferOperation::dispatch_to([&, raw = pipeline.get()](DataVariant&, uint32_t) {
                if (++dispatched == spinning) {
                    raw->stop_continuous();
                }
            });
            pipeline->execute_buffer_rate();
            tick(5);

            EXPECT_TRUE(pipeline->is_running());
            EXPECT_GT(dispatched, 1);
            EXPECT_LE(dispatched, 6);
            pipeline->end();
        }
    }

    TEST_F(BufferPipelineTest, AStreamingCycleWaitsForItsSynchronousBranch)
    {
        const auto pipeline = make_pipeline();
        std::vector<std::string> events;
        pipeline->with_strategy(ExecutionStrategy::STREAMING);
        pipeline->with_lifecycle({}, [&](uint32_t cycle) { events.push_back("end" + std::to_string(cycle)); });
        *pipeline >> BufferOperation::capture_from(source);
        pipeline->branch_if([](uint32_t cycle) { return cycle == 1; },
            [&](BufferPipeline& branch) {
                branch >> BufferOperation::dispatch_to([&](DataVariant&, uint32_t) { events.emplace_back("branch"); });
            },
            true);
        pipeline->execute_for_cycles(3);
        run(pipeline);

        EXPECT_EQ(events, (std::vector<std::string> { "end0", "branch", "end1", "end2" }));
    }

    TEST_F(BufferPipelineTest, ASynchronousBranchThatRoutesDoesNotHoldUpItsParent)
    {
        const auto target = make_buffer();
        manager->add_buffer(target, ProcessingToken::AUDIO_BACKEND, 0);
        const auto pipeline = make_pipeline();
        *pipeline >> BufferOperation::capture_from(source);
        pipeline->branch_if([](uint32_t) { return true; },
            [&](BufferPipeline& branch) {
                branch
                    >> BufferOperation::transform([this](DataVariant&, uint32_t) -> DataVariant { return ramp_blocks(0, 1, block); })
                    >> BufferOperation::route_to_buffer(target);
            },
            true);
        pipeline->execute_for_cycles(3);

        EXPECT_LT(run(pipeline, 50), 50U);
    }

    TEST_F(BufferPipelineTest, EndingWhileTheLastWriteIsPendingReportsNothingMoreAndReleases)
    {
        const auto target = make_buffer();
        manager->add_buffer(target, ProcessingToken::AUDIO_BACKEND, 0);
        auto pipeline = BufferPipeline::create(scheduler, manager);
        const std::weak_ptr<BufferPipeline> watched = pipeline;
        int completed = 0;
        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::route_to_buffer(target);
        pipeline->on_complete([&completed] { ++completed; });
        pipeline->execute_for_cycles(1);
        run(pipeline);
        ASSERT_EQ(completed, 1);

        pipeline->end();
        pipeline.reset();

        EXPECT_EQ(completed, 1);
        tick(3);
        EXPECT_TRUE(goes(watched));
        manager->process_token(ProcessingToken::AUDIO_BACKEND, 1);
    }

    TEST_F(BufferPipelineTest, ARunStartedWhileTheLastOneAwaitsItsWriteIsNotReleasedWithIt)
    {
        const auto target = make_buffer();
        manager->add_buffer(target, ProcessingToken::AUDIO_BACKEND, 0);
        auto pipeline = BufferPipeline::create(scheduler, manager);
        const std::weak_ptr<BufferPipeline> watched = pipeline;
        int captured = 0;
        int completed = 0;
        *pipeline
            >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++captured; })
            >> BufferOperation::route_to_buffer(target);
        pipeline->on_complete([&completed] { ++completed; });
        pipeline->execute_for_cycles(1);
        run(pipeline);
        pipeline->execute_for_cycles(4);
        pipeline.reset();

        tick(2);
        EXPECT_FALSE(watched.expired());
        for (int i = 0; i < 8; ++i) {
            tick();
            manager->process_token(ProcessingToken::AUDIO_BACKEND, 1);
        }

        EXPECT_EQ(captured, 5);
        EXPECT_EQ(completed, 2);
        EXPECT_TRUE(goes(watched));
    }

    TEST_F(BufferPipelineTest, EndingFromAnotherThreadAsARunFinishesReportsOnceAndReleasesOnce)
    {
        for (int round = 0; round < 300; ++round) {
            const auto clock = std::make_shared<Vruta::TaskScheduler>(k_buffer_pipeline_rate);
            auto pipeline = BufferPipeline::create(clock, manager);
            const std::weak_ptr<BufferPipeline> watched = pipeline;
            std::atomic<int> completed { 0 };
            *pipeline >> BufferOperation::capture_from(source);
            pipeline->on_complete([&completed] { ++completed; });
            pipeline->execute_for_cycles(3);
            clock->process_buffer_cycle_tasks();

            std::atomic<bool> go { false };
            std::thread audio([&] {
                while (!go.load()) { }
                for (int i = 0; i < 4; ++i) {
                    clock->process_buffer_cycle_tasks();
                }
            });
            go.store(true);
            pipeline->end();
            audio.join();
            clock->process_buffer_cycle_tasks();
            pipeline.reset();

            ASSERT_EQ(completed.load(), 1) << round;
            clock->process_buffer_cycle_tasks();
            clock->terminate_all_tasks();
            ASSERT_TRUE(watched.expired()) << round;
        }
    }

    TEST_F(BufferPipelineTest, APipelineAddedInTheSamplePassCapturesEveryBuffer)
    {
        tick(300);
        scheduler->process_buffer_cycle_tasks();
        const auto pipeline = make_pipeline();
        int captured = 0;
        *pipeline >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++captured; });
        pipeline->execute_buffer_rate();
        scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, block);
        captured = 0;
        tick(50);

        EXPECT_EQ(captured, 50);
    }

    TEST_F(BufferPipelineTest, ALateSynchronousBranchThatCapturesHandsItsParentBack)
    {
        for (const auto strategy : { ExecutionStrategy::PHASED, ExecutionStrategy::STREAMING }) {
            SCOPED_TRACE(static_cast<int>(strategy));
            const auto pipeline = make_pipeline();
            int parent = 0;
            int child = 0;
            pipeline->with_strategy(strategy);
            *pipeline >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++parent; });
            pipeline->branch_if([](uint32_t cycle) { return cycle == 100; },
                [&](BufferPipeline& branch) {
                    branch >> BufferOperation::capture_from(source).for_cycles(3).on_data_ready([&](DataVariant&, uint32_t) { ++child; });
                },
                true);
            pipeline->execute_for_cycles(120);

            EXPECT_LT(run(pipeline, 200), 200U);
            EXPECT_EQ(parent, 120);
            EXPECT_EQ(child, 3);
        }
    }

    TEST_F(BufferPipelineTest, ABufferRatePipelineStartedFromItsCompletionKeepsCapturing)
    {
        const auto pipeline = make_pipeline();
        int captured = 0;
        int completed = 0;
        tick(100);
        *pipeline >> BufferOperation::capture_from(source).on_data_ready([&](DataVariant&, uint32_t) { ++captured; });
        pipeline->on_complete([&, raw = pipeline.get()] {
            if (++completed == 1) {
                raw->execute_for_cycles(5);
            }
        });
        pipeline->execute_for_cycles(5);
        tick(20);

        EXPECT_EQ(captured, 10);
        EXPECT_EQ(completed, 2);
    }

    TEST_F(BufferPipelineTest, APipelineStartedLateBetweenBuffersKeepsTheRhythmItHasFromTheStart)
    {
        const auto rhythm = [this](ExecutionStrategy strategy, uint32_t per_cycle, uint32_t before) {
            scheduler = std::make_shared<Vruta::TaskScheduler>(k_buffer_pipeline_rate);
            ticks = 0;
            tick(before);
            std::vector<uint32_t> events;
            const auto pipeline = make_pipeline();
            pipeline->with_strategy(strategy);
            *pipeline
                >> BufferOperation::capture_from(source).for_cycles(per_cycle).on_data_ready([&](DataVariant&, uint32_t) { events.push_back(ticks - before); })
                >> BufferOperation::dispatch_to([&](DataVariant&, uint32_t) { events.push_back(1000 + ticks - before); });
            pipeline->on_complete([&] { events.push_back(2000 + ticks - before); });
            pipeline->execute_for_cycles(4);
            tick(20);
            return events;
        };

        for (const auto strategy : { ExecutionStrategy::PHASED, ExecutionStrategy::STREAMING }) {
            for (const uint32_t per_cycle : { 1U, 3U }) {
                SCOPED_TRACE(::testing::Message() << static_cast<int>(strategy) << " x" << per_cycle);
                const auto from_start = rhythm(strategy, per_cycle, 0);
                ASSERT_EQ(std::ranges::count_if(from_start, [](uint32_t event) { return event < 1000; }), static_cast<std::ptrdiff_t>(4 * per_cycle));
                EXPECT_EQ(rhythm(strategy, per_cycle, 700), from_start);
            }
        }
    }

    TEST_F(BufferPipelineTest, AHandlerThatChangesItsDataChangesNothingDownstream)
    {
        const auto stream = std::make_shared<DynamicSoundStream>(k_buffer_pipeline_rate, 1);
        const auto pipeline = make_pipeline();
        std::vector<double> second;

        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::dispatch_to([](DataVariant& data, uint32_t) { std::get<std::vector<double>>(data).assign(3, -1.0); })
            >> BufferOperation::dispatch_to([&](DataVariant& data, uint32_t) { second = buffer_pipeline_values_of(data); })
            >> BufferOperation::route_to_container(stream);
        pipeline->execute_for_cycles(1);
        run(pipeline);

        EXPECT_EQ(second, ramp_blocks(0, 1, block));
        ASSERT_EQ(stream->get_write_head(0), block);
        const auto frames = stream->get_channel_frames(0, 0, block);
        EXPECT_EQ(std::vector<double>(frames.begin(), frames.end()), ramp_blocks(0, 1, block));
    }

    TEST_F(BufferPipelineTest, ACycleHandlerRunsWithTheDataHandlersAndKeepsItsInterval)
    {
        const auto pipeline = make_pipeline();
        std::vector<uint32_t> with_data;
        std::vector<uint32_t> without;
        std::vector<uint32_t> spaced;
        auto every_third = BufferOperation::dispatch_to([&](uint32_t cycle) { spaced.push_back(cycle); });
        every_third.every_n_cycles(3);

        *pipeline
            >> BufferOperation::capture_from(source)
            >> BufferOperation::dispatch_to([&](DataVariant&, uint32_t cycle) { with_data.push_back(cycle); })
            >> BufferOperation::dispatch_to([&](uint32_t cycle) { without.push_back(cycle); });
        *pipeline >> std::move(every_third);
        pipeline->execute_for_cycles(7);
        run(pipeline);

        ASSERT_EQ(with_data.size(), 7U);
        EXPECT_EQ(without, with_data);
        EXPECT_EQ(spaced, (std::vector<uint32_t> { 0, 3, 6 }));
    }

    TEST_F(BufferPipelineTest, AnOperationNeverSeesAnEarlierCyclesDataFromTheFirstCycleOn)
    {
        for (const auto strategy : { ExecutionStrategy::PHASED, ExecutionStrategy::STREAMING }) {
            SCOPED_TRACE(static_cast<int>(strategy));
            const auto pipeline = make_pipeline();
            std::vector<size_t> sizes;
            auto capture = static_cast<BufferOperation>(BufferOperation::capture_from(source));
            capture.every_n_cycles(4);
            pipeline->with_strategy(strategy);
            *pipeline >> std::move(capture);
            *pipeline >> BufferOperation::dispatch_to([&](DataVariant& data, uint32_t) { sizes.push_back(size_of(data)); });
            pipeline->execute_for_cycles(8);
            run(pipeline);

            EXPECT_EQ(sizes, (std::vector<size_t> { block, 0, 0, 0, block, 0, 0, 0 }));
        }
    }

    TEST_F(BufferPipelineTest, StreamedAccumulationStartsOverEveryCycle)
    {
        const auto pipeline = make_pipeline();
        std::vector<size_t> sizes;

        pipeline->with_strategy(ExecutionStrategy::STREAMING);
        *pipeline
            >> BufferOperation::capture_from(source).for_cycles(2)
            >> BufferOperation::dispatch_to([&](DataVariant& data, uint32_t) { sizes.push_back(size_of(data)); });
        pipeline->execute_for_cycles(5);
        run(pipeline);

        std::vector<size_t> expected;
        for (int cycle = 0; cycle < 5; ++cycle) {
            expected.insert(expected.end(), { block, 2 * block });
        }
        EXPECT_EQ(sizes, expected);
    }

} // namespace
} // namespace MayaFlux::Test
