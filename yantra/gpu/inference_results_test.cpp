#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>
#include <thread>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Executors/InferenceExecutionContext.hpp"
#include "MayaFlux/Yantra/Executors/ShaderExecutionContext.hpp"
#include "MayaFlux/Yantra/Executors/TensorKernels/Stages.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Kakshya::GpuDataFormat;
    using Kakshya::TensorContainer;
    using Kakshya::TensorDType;
    using Kakshya::TensorSet;
    using Kakshya::TensorSpec;
    using Portal::Graphics::BindingDirection;
    using Portal::Graphics::ShaderSpec;
    using Yantra::GpuDispatchRecorder;
    using Yantra::InferenceExecutionContext;
    using Yantra::InferenceGraph;
    namespace nn = Yantra::TensorKernels;

    TensorSpec result_floats(std::vector<uint64_t> shape) { return TensorSpec::contiguous(TensorDType::of<float>(), std::move(shape)); }

    std::vector<float> result_noise(size_t count, uint32_t seed)
    {
        std::mt19937 engine(seed);
        std::uniform_real_distribution<float> draw(-1.0F, 1.0F);
        std::vector<float> out(count);
        std::ranges::generate(out, [&] { return draw(engine); });
        return out;
    }

    std::vector<float> result_values(const std::shared_ptr<TensorContainer>& tensor) { return tensor->get_data().to_vector<float>().value_or(std::vector<float> {}); }

    std::vector<float> result_times(std::vector<float> values, float factor)
    {
        std::ranges::for_each(values, [factor](float& value) { value *= factor; });
        return values;
    }

    /** An input of any length, twice and four times what it is, the first given out and the second kept. */
    struct ResultLine {
        InferenceGraph graph;
        InferenceGraph::Value in = graph.input(result_floats({ 0 }));
        InferenceGraph::Value twice = graph.add(nn::Map { .scale = 2.0F }, { in });
        InferenceGraph::Value four = graph.add(nn::Map { .scale = 2.0F }, { twice });

        ResultLine()
        {
            graph.output(twice);
            graph.keep(four);
        }
    };

    template <typename Fixture>
    class InferenceResultsTest : public Fixture { };

    using ResultsHardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(InferenceResultsTest, ResultsHardwareOptions);

    TYPED_TEST(InferenceResultsTest, ResultsOfAnySizeReachTheHostWholeHoweverTheyAreAskedFor)
    {
        const ResultLine line;
        InferenceExecutionContext context(line.graph, TensorSet {});
        for (const size_t count : { 1, 255, 256, 257, 300000, 999, 300001 }) {
            SCOPED_TRACE(count);
            const auto values = result_noise(count, static_cast<uint32_t>(count));
            const auto want = result_times(values, 2.0F);
            context.set(line.in, { count }, values);
            context.record();
            EXPECT_EQ(context.read(line.twice), want);
            EXPECT_EQ(context.read(line.twice), want) << "a second time";
            EXPECT_EQ(context.read(line.four), result_times(values, 4.0F));

            const auto other = result_noise(count, static_cast<uint32_t>(count + 1));
            context.set(line.in, { count }, other);
            context.record();
            context.submit();
            while (!context.take()) {
                std::this_thread::yield();
            }
            EXPECT_EQ(context.read(line.twice), result_times(other, 2.0F));
            EXPECT_EQ(context.read(line.four), result_times(other, 4.0F));
            EXPECT_EQ(context.read(line.in), other);
        }
    }

    TYPED_TEST(InferenceResultsTest, OnceARunIsTakenItsOutputsAreReadWithNoMoreWorkForTheDevice)
    {
        const ResultLine line;
        InferenceExecutionContext context(line.graph, TensorSet {});
        const auto values = result_noise(100000, 1);
        context.set(line.in, { values.size() }, values);
        context.record();
        context.submit();
        while (!context.take()) {
            std::this_thread::yield();
        }
        const uint64_t before = submissions_on(*this->backend());
        EXPECT_EQ(context.read(line.twice), result_times(values, 2.0F));
        EXPECT_EQ(submissions_on(*this->backend()), before);
    }

    TYPED_TEST(InferenceResultsTest, AReadOfARunThatIsNotSubmittedYetIsOneSubmission)
    {
        const ResultLine line;
        InferenceExecutionContext context(line.graph, TensorSet {});
        const auto values = result_noise(100000, 1);
        context.set(line.in, { values.size() }, values);
        context.record();
        const uint64_t before = submissions_on(*this->backend());
        EXPECT_EQ(context.read(line.twice), result_times(values, 2.0F));
        EXPECT_EQ(submissions_on(*this->backend()), before + 1);
    }

    TYPED_TEST(InferenceResultsTest, ALargeTensorThatSaysItIsReadyIsReadWithoutWaitingAndStaysWhenTheNextRunComes)
    {
        const ResultLine line;
        for (const bool own : { false, true }) {
            SCOPED_TRACE(own);
            InferenceExecutionContext context(line.graph, TensorSet {}, own ? std::make_shared<GpuDispatchRecorder>(true) : nullptr);
            const auto values = result_noise(50000, 7);
            context.set(line.in, { values.size() }, values);
            context.record();
            const auto first = context.tensor(line.twice);
            context.set(line.in, { values.size() }, std::vector<float>(values.size(), 0.0F));
            context.record();
            const auto second = context.tensor(line.twice);
            while (!first->is_ready() || !second->is_ready()) {
                std::this_thread::yield();
            }
            const uint64_t before = submissions_on(*this->backend());
            EXPECT_EQ(result_values(first), result_times(values, 2.0F));
            EXPECT_EQ(result_values(second), std::vector<float>(values.size(), 0.0F));
            EXPECT_EQ(submissions_on(*this->backend()), before);

            context.record();
            const auto third = context.tensor(line.twice);
            ASSERT_TRUE(third->wait());
            EXPECT_TRUE(third->is_ready()) << "whoever is given it after a wait does not wait again";
        }
    }

    TYPED_TEST(InferenceResultsTest, ThreadsThatAskForOneTensorAtOnceAllGetItsValues)
    {
        const ResultLine line;
        InferenceExecutionContext context(line.graph, TensorSet {});
        for (uint32_t round = 0; round < 8; ++round) {
            const auto values = result_noise(40000, round);
            context.set(line.in, { values.size() }, values);
            context.record();
            const auto tensor = context.tensor(line.twice);
            std::atomic<int> right { 0 };
            {
                std::vector<std::jthread> threads;
                for (int i = 0; i < 4; ++i) {
                    threads.emplace_back([&, i] {
                        if (i % 2 == 0) {
                            static_cast<void>(tensor->is_ready());
                        }
                        right += result_values(tensor) == result_times(values, 2.0F) ? 1 : 0;
                    });
                }
            }
            EXPECT_EQ(right, 4);
        }
    }

    TYPED_TEST(InferenceResultsTest, APartOfAResultIsReadAloneAndFeedsAnotherModelWhereItLies)
    {
        const ResultLine line;
        InferenceExecutionContext context(line.graph, TensorSet {});
        InferenceExecutionContext next(line.graph, TensorSet {});
        const auto values = result_noise(3 * 7000, 3);
        context.set(line.in, { values.size() }, values);
        context.record();
        const auto want = [&](float factor) { return result_times({ values.begin() + 7000, values.begin() + 14000 }, factor); };

        const auto part = context.tensor(line.four, 7000, TensorSpec::contiguous(TensorDType::of<float>(), { 70, 100 }, "middle"));
        ASSERT_NE(part, nullptr);
        EXPECT_EQ(part->spec().shape, (std::vector<uint64_t> { 70, 100 }));
        EXPECT_EQ(part->spec().name, "middle");
        EXPECT_EQ(part->device_address(), context.tensor(line.four)->device_address() + 7000 * sizeof(float));
        const uint64_t before = submissions_on(*this->backend());
        next.set(line.in, { 7000 }, part);
        next.record();
        EXPECT_EQ(next.read(line.twice), want(8.0F));
        EXPECT_EQ(submissions_on(*this->backend()), before + 1) << "nothing went through the host";
        EXPECT_EQ(result_values(part), want(4.0F));
        EXPECT_EQ(context.read(line.four, 7000, 7000), want(4.0F));
        EXPECT_EQ(context.read(line.four, 20999, 1), std::vector { values.back() * 4.0F });
        EXPECT_TRUE(context.read(line.four, 21000, 0).empty());

        EXPECT_THROW(std::ignore = context.read(line.four, 20999, 2), std::invalid_argument);
        EXPECT_THROW(std::ignore = context.read(line.four, std::numeric_limits<uint64_t>::max(), 2), std::invalid_argument);
        EXPECT_THROW(std::ignore = context.tensor(line.four, 14001, result_floats({ 7000 })), std::invalid_argument);
        EXPECT_THROW(std::ignore = context.tensor(line.four, 0, TensorSpec::contiguous(TensorDType::of<double>(), { 4 })), std::invalid_argument);
    }

    TYPED_TEST(InferenceResultsTest, ABufferReadThroughAnyContextHoldsWhatWasWrittenToIt)
    {
        for (const bool recorded : { false, true }) {
            SCOPED_TRACE(recorded);
            Yantra::ShaderExecutionContext<> plain(Yantra::GpuComputeConfig { .shader_path = nn::positions_shader, .workgroup_size = { nn::element_workgroup, 1, 1 }, .push_constant_size = sizeof(nn::PositionsPC) });
            ASSERT_TRUE(plain.ensure_gpu_ready());
            if (recorded) {
                plain.set_recording(std::make_shared<GpuDispatchRecorder>(true));
            }
            plain.ensure_shared_buffer(0, 0, 9000, Yantra::GpuBufferBinding::ElementType::FLOAT32, Portal::Graphics::BufferUsageHint::COMPUTE);
            const auto values = result_noise(9000, 4);
            plain.upload_shared_raw(0, 0, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
            std::vector<float> got(9000);
            plain.download_shared(0, 0, got.data(), got.size() * sizeof(float));
            EXPECT_EQ(got, values);
            std::vector<float> tail(3000);
            ASSERT_TRUE(plain.shared_slot(0, 0).reader(6000 * sizeof(float))(std::as_writable_bytes(std::span(tail))));
            EXPECT_EQ(tail, std::vector<float>(values.begin() + 6000, values.end()));
            EXPECT_FALSE(plain.shared_slot(0, 0).reader(6001 * sizeof(float))(std::as_writable_bytes(std::span(tail))));
        }
    }

    TYPED_TEST(InferenceResultsTest, AStreamTakesTensorsFromTheDeviceAndTheHostInAnyOrderAndOfAnySize)
    {
        const ResultLine line;
        InferenceExecutionContext source(line.graph, TensorSet {});
        InferenceGraph graph;
        const auto audio = graph.input(result_floats({ 1, 1, 0 }));
        const auto taps = graph.weight(*Kakshya::TensorData::from_values<float>(result_noise(24, 9), { 2, 1, 12 }));
        graph.output(graph.add(nn::Conv1d { .c_in = 1, .c_out = 2, .kernel = 12, .stride = 5, .pad = 4 }, { audio }, { taps }));
        InferenceExecutionContext whole(graph, TensorSet {});
        auto streamed = graph;
        streamed.stream(audio);
        InferenceExecutionContext stream(streamed, TensorSet {});

        std::mt19937 engine(11);
        for (const size_t samples : { 2000, 311, 5000 }) {
            SCOPED_TRACE(samples);
            const auto signal = result_noise(samples, static_cast<uint32_t>(samples));
            const auto doubled = result_times(signal, 2.0F);
            const auto all = whole.run(doubled);
            std::vector<std::vector<float>> got(2);
            for (size_t at = 0; at < samples;) {
                const size_t part = std::min<size_t>(1 + engine() % (at < samples / 2 ? 40 : 900), samples - at);
                const bool ends = at + part == samples;
                size_t count = 0;
                const auto place = static_cast<std::ptrdiff_t>(at);
                const auto until = place + static_cast<std::ptrdiff_t>(part);
                switch (engine() % 3) {
                case 0:
                    source.set(line.in, { part }, std::span(signal).subspan(at, part));
                    source.record();
                    count = stream.advance(source.tensor(line.twice), ends);
                    break;
                case 1:
                    count = stream.advance(std::make_shared<TensorContainer>(*Kakshya::TensorData::from_values<double>(std::vector<double>(doubled.begin() + place, doubled.begin() + until), { 1, part })), ends);
                    break;
                default:
                    count = stream.advance(std::span(doubled).subspan(at, part), ends);
                }
                for (; count > 0; count = stream.advance(std::shared_ptr<TensorContainer> {})) {
                    stream.record();
                    const auto values = stream.read(stream.graph().outputs().front());
                    ASSERT_EQ(values.size(), 2 * count);
                    got[0].insert(got[0].end(), values.begin(), values.begin() + static_cast<std::ptrdiff_t>(count));
                    got[1].insert(got[1].end(), values.begin() + static_cast<std::ptrdiff_t>(count), values.end());
                }
                at += part;
            }
            ASSERT_GE(got[0].size(), samples / 5);
            ASSERT_LE(got[0].size(), all.size() / 2);
            for (size_t i = 0; i < got[0].size(); ++i) {
                ASSERT_NEAR(got[0][i], all[i], 2.0e-6) << i;
                ASSERT_NEAR(got[1][i], all[all.size() / 2 + i], 2.0e-6) << i;
            }
        }
        EXPECT_THROW(std::ignore = stream.advance(std::make_shared<TensorContainer>(result_floats({ 2, 8 }))), std::invalid_argument);
    }

    TYPED_TEST(InferenceResultsTest, TheWorkgroupsOfACountAreThoseTheHostWouldLayOut)
    {
        Yantra::ShaderExecutionContext<> plain(Yantra::GpuComputeConfig { .shader_path = nn::groups_shader, .workgroup_size = { 1, 1, 1 }, .push_constant_size = sizeof(nn::GroupsPC) });
        ASSERT_TRUE(plain.ensure_gpu_ready());
        plain.ensure_shared_buffer(0, 0, 1, Yantra::GpuBufferBinding::ElementType::FLOAT32);
        plain.ensure_shared_buffer(0, 1, 3, Yantra::GpuBufferBinding::ElementType::UINT32);
        const auto groups = [&](float count, uint32_t per_row, uint32_t rows) {
            plain.upload_shared_raw(0, 0, reinterpret_cast<const uint8_t*>(&count), sizeof(count));
            plain.record_stages({ nn::groups_stage({ .count = plain.shared_buffer_address(0, 0), .dst = plain.shared_buffer_address(0, 1), .per_row = per_row, .local = 64, .rows = rows, .most_rows = 3000000 }) });
            std::array<uint32_t, 3> out {};
            plain.download_shared(0, 1, out.data(), sizeof(out));
            return out;
        };
        plain.set_recording(std::make_shared<GpuDispatchRecorder>(true));
        using Groups = std::array<uint32_t, 3>;
        for (const uint32_t count : { 1U, 64U, 65U, 2097152U, 2097153U, 2999999U }) {
            EXPECT_EQ(groups(static_cast<float>(count), 1, 0), nn::detail::group_grid(count, 64)) << count;
        }
        EXPECT_EQ(groups(3.0F, 100, 0), nn::detail::group_grid(300, 64));
        EXPECT_EQ(groups(2.5F, 64, 0), (Groups { 3, 1, 1 }));
        EXPECT_EQ(groups(65.0F, 1, 7), (Groups { 2, 7, 1 }));
        EXPECT_EQ(groups(0.0F, 1, 0)[0], 0U);
        EXPECT_EQ(groups(0.0F, 1, 7)[0], 0U);
        EXPECT_EQ(groups(-4.0F, 1, 0)[0], 0U);
        EXPECT_EQ(groups(std::numeric_limits<float>::quiet_NaN(), 1, 0)[0], 0U);
        EXPECT_EQ(groups(std::numeric_limits<float>::infinity(), 1, 7), (Groups { 46875, 7, 1 })) << "no more than there is room for";
    }

    TYPED_TEST(InferenceResultsTest, AStepLimitedByACountGivesEveryEntryBeforeItAndWritesNoneFarPastIt)
    {
        constexpr size_t rows = 4096;
        InferenceGraph graph;
        const auto in = graph.input(result_floats({ rows, 8 }));
        const auto count = graph.input(result_floats({ 1 }));
        const auto half = graph.add(nn::Map { .scale = 0.5F }, { count });
        const auto weight = graph.weight(*Kakshya::TensorData::from_values<float>(result_noise(40, 2), { 5, 8 }));
        const auto across = graph.add(nn::Permute { { 1, 0 } }, { in });
        const auto build = [&](bool limited) {
            const auto mapped = graph.add(nn::Map { .function = nn::Activation::Tanh, .scale = 3.0F }, { in });
            const auto joined = graph.add(nn::Combine { .op = nn::Arithmetic::Add }, { mapped, in });
            const auto dense = graph.add(nn::Linear { .in = 8, .out = 5, .activation = nn::Activation::Gelu }, { across }, { weight });
            if (limited) {
                graph.limit(mapped, count);
                graph.limit(joined, count);
                graph.limit(dense, half, 1);
            }
            graph.keep(mapped);
            graph.keep(joined);
            graph.keep(dense);
            return std::array { mapped, joined, dense };
        };
        const auto whole = build(false);
        const auto some = build(true);
        InferenceExecutionContext context(graph, TensorSet {});
        std::vector<std::vector<float>> before(3);
        for (const float given : { 4096.0F, 100.0F, 1.0F, 0.0F, 3000.0F, 1.0e9F }) {
            SCOPED_TRACE(given);
            context.set(in, { rows, 8 }, result_noise(rows * 8, static_cast<uint32_t>(given)));
            context.set(count, { 1 }, std::vector { given });
            context.record();
            for (size_t i = 0; i < whole.size(); ++i) {
                SCOPED_TRACE(i);
                const auto want = context.read(whole[i]);
                const auto got = context.read(some[i]);
                const auto there = static_cast<size_t>(std::min(i == 2 ? std::ceil(given / 2.0F) : given, 4096.0F));
                const size_t reached = (there + 63) / 64 * 64;
                for (size_t at = 0; at < got.size(); ++at) {
                    const size_t row = i == 2 ? at % rows : at / 8;
                    if (row < there) {
                        ASSERT_EQ(got[at], want[at]) << at;
                    } else if (row >= reached && !before[i].empty()) {
                        ASSERT_EQ(got[at], before[i][at]) << at;
                    }
                }
                before[i] = got;
            }
        }
    }

    TYPED_TEST(InferenceResultsTest, AKernelWrittenBesideItsStepRunsWithNoFileAndReadsWhatItNames)
    {
        const nn::SpecKernel blend(ShaderSpec::Assemble {}
                .addressed()
                .ssbo("a", BindingDirection::Input, GpuDataFormat::FLOAT32)
                .ssbo("b", BindingDirection::Input, GpuDataFormat::FLOAT32)
                .ssbo("result", BindingDirection::Output, GpuDataFormat::FLOAT32)
                .pc("count", GpuDataFormat::UINT32)
                .pc("gain")
                .workgroup(64)
                .function("float", "lifted", "float x", "return x + 1.0;")
                .kernel(MF_KERNEL([](float* a, float* b, float* result, uint count, float gain, uint i) {
                    if (i < count)
                        result[i] = lifted(a[i]) * gain - b[count - 1u - i];
                }))
                .build());
        InferenceGraph graph;
        const auto a = graph.input(result_floats({ 0 }));
        const auto b = graph.input(result_floats({ 0 }));
        const auto out = graph.add(InferenceGraph::Custom {
                                       .shape = [](std::span<const TensorSpec> inputs) -> std::expected<TensorSpec, std::string> { return inputs[0]; },
                                       .stages = [blend](const InferenceGraph::CustomCall& call) {
                                           const auto count = static_cast<uint32_t>(*call.result.element_count());
                                           return std::vector { nn::kernel_stage(blend, { call.input_addresses[0], call.input_addresses[1], call.result_address }, count, count, 3.0F) };
                                       },
                                   },
            { a, b });
        graph.output(out);
        InferenceExecutionContext context(graph, TensorSet {});
        for (const size_t count : { size_t { 1 }, size_t { 65 }, size_t { 32768 } * 64 + 5 }) {
            SCOPED_TRACE(count);
            const auto x = result_noise(count, 1);
            const auto y = result_noise(count, 2);
            context.set(a, { count }, x);
            context.set(b, { count }, y);
            context.record();
            const auto got = context.read(out);
            ASSERT_EQ(got.size(), count);
            for (size_t i = 0; i < count; ++i) {
                ASSERT_NEAR(got[i], (x[i] + 1.0F) * 3.0F - y[count - 1 - i], 2.0e-6F) << i;
            }
        }
        const std::array<uint64_t, 2> few { 1, 2 };
        const std::array<uint64_t, 3> all { 1, 2, 3 };
        EXPECT_THROW(std::ignore = nn::kernel_stage(blend, few, 4, 4U, 1.0F), std::invalid_argument);
        EXPECT_THROW(std::ignore = nn::kernel_stage(blend, all, 4, 4U), std::invalid_argument);
        EXPECT_THROW(std::ignore = nn::kernel_stage(blend, all, 4, 4U, 1U), std::invalid_argument) << "a whole number for a float";
        EXPECT_THROW(nn::SpecKernel(ShaderSpec::Assemble {}.ssbo("a", BindingDirection::InOut, GpuDataFormat::FLOAT32).build()), std::invalid_argument);
    }

    /** Values a half holds exactly, so that keeping them in halves loses nothing. */
    std::vector<float> result_halves(size_t count, uint32_t seed)
    {
        auto values = result_noise(count, seed);
        std::ranges::for_each(values, [](float& value) { value = std::round(value * 512.0F) / 1024.0F; });
        return values;
    }

    TYPED_TEST(InferenceResultsTest, WeightsThatAHalfHoldsGiveTheSameBitsInHalfTheMemoryForEveryKernelThatReadsThem)
    {
        InferenceGraph graph;
        uint32_t seed = 20;
        const auto weight = [&](std::vector<uint64_t> shape) {
            size_t count = 1;
            std::ranges::for_each(shape, [&](uint64_t extent) { count *= extent; });
            return graph.weight(*Kakshya::TensorData::from_values<float>(result_halves(count, seed++), std::move(shape)));
        };
        const auto sound = graph.input(result_floats({ 1, 3, 0 }));
        const auto picks = graph.input(result_floats({ 0 }));
        const auto all = weight({ 6, 5 });
        const auto table = weight({ 7, 5 });
        const auto looked = graph.add(nn::Lookup { .rows = 7, .width = 5 }, { picks }, { table });
        const auto upper = graph.part(all, 0, { 2, 5 });
        const auto lower = graph.part(all, 20, { 2, 5 });
        const auto narrow = graph.add(nn::Conv1d { .c_in = 3, .c_out = 5, .kernel = 3, .pad = 1 }, { sound }, { weight({ 5, 3, 3 }), weight({ 5 }) });
        const auto plane = graph.add(nn::Reshape { { 1, 5, 2, 0 } }, { narrow });
        const auto wide = weight({ 24, 5, 3, 3 });
        const auto few = weight({ 7, 5, 3, 3 });
        for (const auto value : { graph.add(nn::Linear { .in = 5, .out = 2 }, { looked }, { upper }), graph.add(nn::Linear { .in = 5, .out = 2 }, { looked }, { lower, weight({ 2 }) }), looked, narrow,
                 graph.add(nn::Conv2d { .c_in = 5, .c_out = 24, .kernel_h = 3, .kernel_w = 3, .pad = 1 }, { plane }, { wide, weight({ 24 }) }),
                 graph.add(nn::Conv2d { .c_in = 5, .c_out = 7, .kernel_h = 3, .kernel_w = 3, .pad = 1 }, { plane }, { few }) }) {
            graph.output(value);
        }
        auto halved = graph;
        halved.halve_weights();
        InferenceExecutionContext whole(graph, TensorSet {});
        InferenceExecutionContext half(halved, TensorSet {});
        for (auto* context : { &whole, &half }) {
            context->set(sound, { 1, 3, 130 }, result_noise(390, 1));
            context->set(picks, { 9 }, std::vector { 0.0F, 6.0F, 3.0F, 3.0F, 1.0F, 5.0F, 2.0F, 4.0F, 6.0F });
            context->record();
        }
        for (const auto value : graph.outputs()) {
            EXPECT_EQ(half.read(value), whole.read(value)) << "value " << value.index;
        }
        for (const auto halves : { all, table, wide, few, upper }) {
            EXPECT_THROW(std::ignore = half.weight(halves), std::invalid_argument) << "weight " << halves.index;
            EXPECT_NO_THROW(std::ignore = whole.weight(halves));
        }
    }

    TYPED_TEST(InferenceResultsTest, AWeightThatAHalfOrAKernelCannotTakeStaysWhole)
    {
        InferenceGraph graph;
        const auto in = graph.input(result_floats({ 2, 0 }));
        const auto held = [&](std::vector<float> values, std::vector<uint64_t> shape) { return graph.weight(*Kakshya::TensorData::from_values<float>(values, std::move(shape))); };
        const auto large = held({ 1.0F, 70000.0F, -2.0F, 0.5F }, { 2, 2 });
        const auto fine = held({ 0.1F, 0.2F, 0.3F, 0.4F }, { 2, 2 });
        const auto both = held({ 1.0F, 2.0F, 3.0F, 4.0F }, { 2, 2 });
        const auto odd = held({ 9.0F, 1.0F, 2.0F, 3.0F, 4.0F }, { 5 });
        const auto shifted = graph.part(odd, 1, { 2, 2 });
        const auto bias = held({ 0.1F, 0.7F }, { 2 });
        const auto dense = [&](InferenceGraph::Weight weight) { return graph.add(nn::Linear { .in = 2, .out = 2 }, { in }, { weight, bias }); };
        std::vector<InferenceGraph::Value> outputs { dense(large), dense(fine), dense(both), dense(shifted), graph.add(nn::Constant {}, {}, { both }) };
        std::ranges::for_each(outputs, [&](auto value) { graph.output(value); });
        auto halved = graph;
        halved.halve_weights();
        InferenceExecutionContext whole(graph, TensorSet {});
        InferenceExecutionContext half(halved, TensorSet {});
        for (auto* context : { &whole, &half }) {
            context->set(in, { 2, 3 }, result_noise(6, 1));
            context->record();
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto want = whole.read(outputs[i]);
            const auto got = half.read(outputs[i]);
            if (i != 1) {
                EXPECT_EQ(got, want) << i;
                continue;
            }
            EXPECT_NE(got, want) << "a tenth is no half";
            for (size_t at = 0; at < want.size(); ++at) {
                EXPECT_NEAR(got[at], want[at], 2.0e-4F);
            }
        }
        for (const auto weight : { large, both, odd, bias }) {
            EXPECT_NO_THROW(std::ignore = half.weight(weight)) << weight.index;
        }
        EXPECT_THROW(std::ignore = half.weight(fine), std::invalid_argument);
        EXPECT_THROW(std::ignore = nn::with_half_weights(nn::positions_stage(1, 1)), std::invalid_argument);
    }

} // namespace
} // namespace MayaFlux::Test
