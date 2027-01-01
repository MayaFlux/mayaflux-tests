#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Executors/ShaderExecutionContext.hpp"
#include "MayaFlux/Yantra/Executors/TensorKernels/Stages.hpp"
#include "MayaFlux/Yantra/Inference/Models/ModelRun.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Kakshya::TensorDType;
    using Kakshya::TensorSpec;
    using Yantra::GpuDispatchRecorder;
    using Yantra::InferenceExecutionContext;
    using Yantra::InferenceGraph;
    using Yantra::ModelRun;
    namespace run_kernels = Yantra::TensorKernels;

    constexpr uint32_t k_run_values = 5000;

    /** Doubles its input. */
    struct DoublingGraph {
        InferenceGraph graph;
        InferenceGraph::Value input = graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 0 }));
        InferenceGraph::Value output = graph.add(run_kernels::Map { .scale = 2.0F }, { input });

        DoublingGraph() { graph.output(output); }
    };

    /** A shader on a context of its own, as a model may run before, after or in place of a graph. */
    struct AddingOne {
        Yantra::ShaderExecutionContext<> context;

        explicit AddingOne(const std::shared_ptr<GpuDispatchRecorder>& recording)
            : context(Yantra::GpuComputeConfig { .shader_path = run_kernels::linear_shader, .workgroup_size = { 16, 16, 1 }, .push_constant_size = sizeof(run_kernels::LinearPC) },
                  std::vector<Yantra::GpuBufferBinding> {}, "AddingOne", true)
        {
            EXPECT_TRUE(context.ensure_gpu_ready());
            context.set_recording(recording);
            context.ensure_shared_buffer(0, 0, k_run_values, Yantra::GpuBufferBinding::ElementType::FLOAT32);
            context.fill_shared(0, 0, 0U);
        }

        void record(uint64_t from)
        {
            context.record_stages({ run_kernels::map_stage(from, context.shared_buffer_address(0, 0), 1, k_run_values, k_run_values, k_run_values,
                run_kernels::Activation::None, 1.0F, 1.0F) });
        }

        [[nodiscard]] std::vector<float> read()
        {
            std::vector<float> out(k_run_values);
            context.download_shared(0, 0, out.data(), out.size() * sizeof(float));
            return out;
        }
    };

    size_t taken_in_time(ModelRun& run)
    {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!run.ready() && std::chrono::steady_clock::now() < end) {
            std::this_thread::yield();
        }
        return run.take().value_or(0);
    }

    template <typename Fixture>
    class ModelRunGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(ModelRunGpuTest, HardwareOptions);

    TYPED_TEST(ModelRunGpuTest, AShaderAfterTheGraphIsPartOfTheRunThatFollowsTheRecording)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        DoublingGraph doubling;
        InferenceExecutionContext context(doubling.graph, {}, recording);
        AddingOne after(recording);
        ModelRun run("Mixed");

        for (const float value : { 3.0F, -4.0F }) {
            context.set(doubling.input, { k_run_values }, std::vector<float>(k_run_values, value));
            context.record();
            after.record(context.slot(doubling.output).address());
            run.submit(*recording, 7);
            EXPECT_TRUE(run.busy());
            EXPECT_THROW(run.refuse_outstanding(), std::logic_error);
            EXPECT_EQ(taken_in_time(run), 7U);
            EXPECT_FALSE(run.busy());
            EXPECT_FALSE(run.take());
            EXPECT_EQ(after.read(), std::vector<float>(k_run_values, 2.0F * value + 1.0F));
        }
    }

    TYPED_TEST(ModelRunGpuTest, AModelWithNoGraphRunsAndMayChangeToAContextAndBack)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        AddingOne alone(recording);
        DoublingGraph doubling;
        InferenceExecutionContext context(doubling.graph, {}, recording);
        ModelRun run("Alone");

        alone.record(alone.context.shared_buffer_address(0, 0));
        run.submit(*recording, 1);
        EXPECT_EQ(taken_in_time(run), 1U);

        context.set(doubling.input, { k_run_values }, std::vector<float>(k_run_values, 1.5F));
        context.record();
        run.submit(context, 2);
        EXPECT_TRUE(context.busy());
        EXPECT_EQ(taken_in_time(run), 2U);
        EXPECT_FALSE(context.busy()) << "the context may run again once the model took its run";

        alone.record(alone.context.shared_buffer_address(0, 0));
        run.submit(*recording, 3);
        EXPECT_FALSE(context.busy());
        EXPECT_EQ(taken_in_time(run), 3U);
        EXPECT_EQ(alone.read(), std::vector<float>(k_run_values, 2.0F));
    }

    TYPED_TEST(ModelRunGpuTest, ARunOfNothingIsOverAtOnceAndLeavesWhatIsRecordedUnsubmitted)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        DoublingGraph doubling;
        InferenceExecutionContext context(doubling.graph, {}, recording);
        context.set(doubling.input, { 8 }, std::vector<float>(8, 1.0F));
        context.record();
        ModelRun run("Nothing");
        const auto before = recording->submit();
        context.record();
        for (const bool by_context : { true, false }) {
            by_context ? run.submit(context, 0) : run.submit(*recording, 0);
            EXPECT_TRUE(run.busy());
            EXPECT_TRUE(run.ready());
            EXPECT_EQ(run.take(), std::optional<size_t>(0));
            EXPECT_FALSE(context.busy());
        }
        EXPECT_TRUE(before);
        EXPECT_EQ(context.read(doubling.output), std::vector<float>(8, 2.0F));
    }

    TYPED_TEST(ModelRunGpuTest, ADiscardedRunIsForgottenEitherWay)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        DoublingGraph doubling;
        InferenceExecutionContext context(doubling.graph, {}, recording);
        ModelRun run("Discarded");
        run.discard();
        for (const bool by_context : { true, false, true }) {
            context.set(doubling.input, { 64 }, std::vector<float>(64, 1.0F));
            context.record();
            by_context ? run.submit(context, 5) : run.submit(*recording, 5);
            run.discard();
            EXPECT_FALSE(run.busy());
            EXPECT_TRUE(run.ready());
            EXPECT_FALSE(run.take());
            EXPECT_NO_THROW(run.refuse_outstanding());
        }
    }

} // namespace
} // namespace MayaFlux::Test
