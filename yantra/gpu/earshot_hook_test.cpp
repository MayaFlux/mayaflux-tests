#include "gtest/gtest.h"
#include "../../support/frame_scheduler.hpp"
#include "../../support/gpu_dispatch_test_support.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Kriya/Earshot.hpp"
#include "MayaFlux/Yantra/Analyzers/SpectralAnalyzer.hpp"
#include "MayaFlux/Yantra/Executors/InferenceExecutionContext.hpp"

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
