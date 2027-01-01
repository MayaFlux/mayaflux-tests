#include "gtest/gtest.h"
#include "../../support/frame_scheduler.hpp"
#include "../../support/gpu_dispatch_test_support.hpp"
#include "../../support/live_commands.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Kriya/Earshot.hpp"
#include "MayaFlux/Yantra/Analyzers/SpectralAnalyzer.hpp"
#include "MayaFlux/Yantra/Executors/InferenceExecutionContext.hpp"
#include "MayaFlux/Yantra/Executors/ShaderExecutionContext.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using EarshotHookGpuTest = GpuDispatch::GpuDispatchFixture<false>;

    /** Runs a graph on what it hears and gives the result as it leaves the graph. */
    struct HeardByAGraph {
        using input_type = Yantra::Datum<std::vector<Kakshya::DataVariant>>;
        using Tensor = std::shared_ptr<Kakshya::TensorContainer>;

        Yantra::InferenceGraph graph;
        Yantra::InferenceGraph::Value in { graph.input(Kakshya::TensorSpec::contiguous(Kakshya::TensorDType::of<float>(), { 0 })) };
        Yantra::InferenceGraph::Value out { graph.add(Yantra::TensorKernels::Map { .scale = 2.0F }, { in }) };
        std::unique_ptr<Yantra::InferenceExecutionContext> context;

        HeardByAGraph()
        {
            graph.output(out);
            context = std::make_unique<Yantra::InferenceExecutionContext>(graph, Kakshya::TensorSet {});
        }

        Yantra::Datum<Tensor> apply_operation(const input_type& input)
        {
            auto heard = input.data.front();
            const auto samples = Kakshya::convert_variant<float>(heard);
            context->set(in, { samples.size() }, std::vector<float>(samples.begin(), samples.end()));
            context->record();
            return Yantra::Datum<Tensor>(context->tensor(out));
        }
    };

    TEST_F(EarshotHookGpuTest, ATensorLeftOnTheDeviceIsCompleteWhenTheHandlerGetsIt)
    {
        FrameScheduler frames;
        const auto manager = std::make_shared<Buffers::BufferManager>();
        const auto source = std::make_shared<Buffers::AudioBuffer>(0);
        const auto operation = std::make_shared<HeardByAGraph>();
        static_assert(Kriya::BlockingConsumer<HeardByAGraph>);

        const auto earshot = std::make_shared<Kriya::Earshot>(manager, frames.scheduler, source);
        earshot->capture().with_window(1024, 0.0F);
        int results = 0;
        earshot->hook(operation, [&](const Yantra::Datum<HeardByAGraph::Tensor>& heard) {
            ++results;
            EXPECT_TRUE(heard.data->is_held());
            EXPECT_TRUE(heard.data->is_ready());
            EXPECT_EQ(heard.data->get_data().to_vector<float>().value(), std::vector<float>(1024, 0.5F));
        });
        earshot->start();
        frames.tick();
        frames.scheduler->process_buffer_cycle_tasks();
        std::ranges::fill(source->get_data(), 0.25);
        frames.scheduler->process_buffer_cycle_tasks();
        frames.scheduler->process_buffer_cycle_tasks();
        for (int i = 0; i < 5000 && results == 0; ++i) {
            frames.tick();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        earshot->stop();
        EXPECT_GE(results, 1);
    }

    constexpr std::string_view k_count_up_source = R"(#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0, std430) readonly buffer In { uint in_values[]; };
layout(set = 0, binding = 1, std430) buffer Out { uint out_values[]; };
void main() { out_values[gl_GlobalInvocationID.x] = in_values[gl_GlobalInvocationID.x] + 1u; }
)";

    /** A compute context followed by its own submission, numbering what it is given. */
    struct Dispatched {
        using input_type = Yantra::Datum<std::vector<Kakshya::DataVariant>>;

        Yantra::ShaderExecutionContext<> context;
        uint32_t given { 0 };

        explicit Dispatched(Portal::Graphics::ShaderID shader)
            : context([shader] {
                auto config = GpuDispatch::compute_config(shader, 0);
                config.workgroup_size = { 1, 1, 1 };
                return config;
            }())
        {
            context.output(1, sizeof(uint32_t), Yantra::GpuBufferBinding::ElementType::UINT32);
        }

        auto dispatch_async(const input_type& /*heard*/)
        {
            context.input(0, std::vector<uint32_t> { given++ }, Yantra::GpuBufferBinding::ElementType::UINT32);
            return context.dispatch_async({});
        }

        uint32_t collect_result()
        {
            const auto result = context.collect_result();
            uint32_t out = 0;
            std::memcpy(&out, result.aux.at(1).data(), sizeof(out));
            return out;
        }
    };
    static_assert(Kriya::DispatchableConsumer<Dispatched>);

    /** Hears many deliveries with a context that is followed by its own submission, and gives what came back. */
    std::vector<uint32_t> hear_many(const std::shared_ptr<Dispatched>& consumer, size_t deliveries)
    {
        FrameScheduler frames;
        const auto manager = std::make_shared<Buffers::BufferManager>();
        const auto source = std::make_shared<Buffers::AudioBuffer>(0);
        const auto earshot = std::make_shared<Kriya::Earshot>(manager, frames.scheduler, source);
        earshot->capture().with_window(1024, 0.0F);
        std::vector<uint32_t> answers;
        earshot->hook(consumer, [&answers](uint32_t answer) { answers.push_back(answer); });
        earshot->start();
        frames.tick();
        for (size_t i = 0; i < 20 * deliveries && answers.size() < deliveries; ++i) {
            frames.scheduler->process_buffer_cycle_tasks();
            frames.tick();
            GpuDispatch::foundry().wait_submitted();
        }
        earshot->stop();
        return answers;
    }

    TEST_F(EarshotHookGpuTest, AContextFollowedByItsSubmissionAnswersEachDeliveryOnceInOrder)
    {
        const auto shader = GpuDispatch::load_compute(k_count_up_source);
        ASSERT_NE(shader, Portal::Graphics::INVALID_SHADER);
        const auto answers = hear_many(std::make_shared<Dispatched>(shader), 15);
        EXPECT_EQ(answers, GpuDispatch::ascending(15));
    }

    /** Shows a fault until submissions are followed by their points: Earshot never releases the fence. */
    TEST_F(EarshotHookGpuTest, DISABLED_AContextFollowedByItsSubmissionKeepsNoFinishedDispatch)
    {
        const auto shader = GpuDispatch::load_compute(k_count_up_source);
        ASSERT_NE(shader, Portal::Graphics::INVALID_SHADER);
        const LiveCommands commands;
        EXPECT_EQ(hear_many(std::make_shared<Dispatched>(shader), 15).size(), 15U);
        EXPECT_LE(commands.count(), 1U);
    }

    TEST_F(EarshotHookGpuTest, AnAnalyzerHooksInAsItIsAndItsResultComesBackOnTheCallingThread)
    {
        FrameScheduler frames;
        const auto manager = std::make_shared<Buffers::BufferManager>();
        const auto source = std::make_shared<Buffers::AudioBuffer>(0);

        Yantra::SpectralAnalyzerConfig config;
        config.window_size = 512;
        config.hop_size = 256;
        const auto analyzer = std::make_shared<Yantra::StandardSpectralAnalyzer>(config);

        const auto earshot = std::make_shared<Kriya::Earshot>(manager, frames.scheduler, source);
        earshot->capture().with_window(1024, 0.0F);
        int results = 0;
        std::thread::id handled_on;
        earshot->hook(analyzer, [&](const auto&) {
            ++results;
            handled_on = std::this_thread::get_id();
        });
        earshot->start();
        frames.tick();
        frames.scheduler->process_buffer_cycle_tasks();

        auto& block = source->get_data();
        for (size_t i = 0; i < block.size(); ++i) {
            block[i] = std::sin(0.1 * static_cast<double>(i));
        }
        frames.scheduler->process_buffer_cycle_tasks();
        frames.scheduler->process_buffer_cycle_tasks();

        for (int i = 0; i < 5000 && results == 0; ++i) {
            frames.tick();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        earshot->stop();

        EXPECT_EQ(results, 1);
        EXPECT_EQ(handled_on, std::this_thread::get_id());
    }

} // namespace
} // namespace MayaFlux::Test
