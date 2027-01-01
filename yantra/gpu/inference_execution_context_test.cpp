#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <complex>
#include <random>

#include "../../support/concurrent_support.hpp"
#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/ComputeMatrix.hpp"
#include "MayaFlux/Yantra/ComputePipeline.hpp"
#include "MayaFlux/Yantra/Executors/InferenceExecutionContext.hpp"
#include "MayaFlux/Yantra/Executors/ShaderExecutionContext.hpp"
#include "MayaFlux/Yantra/Executors/TensorKernels/Blocks.hpp"
#include "MayaFlux/Yantra/Transformers/GpuTransformer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Kakshya::TensorContainer;
    using Kakshya::TensorData;
    using Kakshya::TensorDType;
    using Kakshya::TensorSet;
    using Kakshya::TensorSpec;
    using Yantra::Datum;
    using Yantra::DependencyStage;
    using Yantra::ExecutionContext;
    using Yantra::GpuDispatchRecorder;
    using Yantra::GpuTransformer;
    using Yantra::InferenceExecutionContext;
    using Yantra::InferenceGraph;
    using Shape = std::vector<uint64_t>;
    using Tensor = std::shared_ptr<TensorContainer>;
    namespace nn = Yantra::TensorKernels;

    uint64_t count_of(const Shape& shape)
    {
        return std::accumulate(shape.begin(), shape.end(), uint64_t { 1 }, std::multiplies<> {});
    }

    TensorSpec floats(Shape shape)
    {
        return TensorSpec::contiguous(TensorDType::of<float>(), std::move(shape));
    }

    std::vector<float> noise(size_t count, uint32_t seed, float reach = 1.0F)
    {
        std::mt19937 engine(seed);
        std::uniform_real_distribution<float> draw(-reach, reach);
        std::vector<float> out(count);
        std::ranges::generate(out, [&] { return draw(engine); });
        return out;
    }

    /** Weights of a checkpoint, made as they are asked for. */
    struct Checkpoint {
        TensorSet set;
        uint32_t seed { 100 };

        InferenceGraph::Weight add(InferenceGraph& graph, const Shape& shape, float reach = 0.5F)
        {
            const std::string name = "w" + std::to_string(set.tensors.size());
            set.tensors.push_back(*TensorData::from_values<float>(noise(count_of(shape), seed++, reach), shape, name));
            return graph.weight(nn::TensorRequirement { name, shape });
        }

        [[nodiscard]] std::vector<float> values(size_t index) const { return *set.tensors[index].to_vector<float>(); }
    };

    void expect_near(const std::vector<float>& got, const std::vector<double>& want, double tolerance)
    {
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < got.size(); ++i) {
            ASSERT_NEAR(got[i], want[i], tolerance) << "element " << i;
        }
    }

    /** Runs one layer over the inputs given. */
    std::vector<float> run_one(InferenceGraph::Layer layer, const std::vector<std::pair<Shape, std::vector<float>>>& inputs)
    {
        InferenceGraph graph;
        std::vector<InferenceGraph::Value> from;
        for (const auto& [shape, values] : inputs) {
            from.push_back(graph.input(floats(shape)));
        }
        const auto out = graph.add(std::move(layer), from);
        graph.output(out);
        InferenceExecutionContext context(graph, TensorSet {});
        for (size_t i = 0; i < inputs.size(); ++i) {
            context.set(from[i], inputs[i].first, inputs[i].second);
        }
        context.record();
        return context.read(out);
    }

    template <typename Fixture>
    class InferenceExecutionContextTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(InferenceExecutionContextTest, HardwareOptions);

    TYPED_TEST(InferenceExecutionContextTest, EveryOrderOfUpToFourAxesAgreesWithTheHost)
    {
        for (const Shape& shape : { Shape { 131 }, Shape { 7, 19 }, Shape { 5, 3, 11 }, Shape { 3, 5, 2, 7 } }) {
            const auto values = noise(count_of(shape), 1);
            std::vector<uint32_t> order(shape.size());
            std::iota(order.begin(), order.end(), 0U);
            do {
                const auto got = run_one(nn::Permute { order }, { { shape, values } });
                std::vector<double> want;
                Shape at(shape.size(), 0);
                const std::function<void(size_t)> walk = [&](size_t axis) {
                    if (axis == order.size()) {
                        size_t index = 0;
                        for (size_t i = 0; i < shape.size(); ++i) {
                            index = index * shape[i] + at[i];
                        }
                        want.push_back(values[index]);
                        return;
                    }
                    auto& along = at[order[axis]];
                    for (along = 0; along < shape[order[axis]]; ++along) {
                        walk(axis + 1);
                    }
                };
                walk(0);
                ASSERT_NO_FATAL_FAILURE(expect_near(got, want, 0.0));
            } while (std::ranges::next_permutation(order).found);
        }
    }

    /** Convolution over time, a recurrence and a dense layer in double, on the host. */
    std::vector<double> host_recurrent(const std::vector<float>& audio, const Checkpoint& weights, size_t hidden, size_t kernel, size_t stride, size_t out)
    {
        const auto taps = weights.values(0);
        const auto offset = weights.values(1);
        const size_t steps = (audio.size() - kernel) / stride + 1;
        std::vector<std::vector<double>> x(steps, std::vector<double>(hidden));
        for (size_t t = 0; t < steps; ++t) {
            for (size_t c = 0; c < hidden; ++c) {
                double sum = offset[c];
                for (size_t k = 0; k < kernel; ++k) {
                    sum += static_cast<double>(taps[c * kernel + k]) * audio[t * stride + k];
                }
                x[t][c] = std::max(sum, 0.0);
            }
        }
        const auto w_ih = weights.values(2);
        const auto w_hh = weights.values(3);
        const auto b_ih = weights.values(4);
        const auto b_hh = weights.values(5);
        const auto dense = weights.values(6);
        const auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
        std::vector<double> h(hidden, 0.0);
        std::vector<double> c(hidden, 0.0);
        std::vector<double> result(out * steps);
        for (size_t t = 0; t < steps; ++t) {
            std::vector<double> gates(4 * hidden);
            for (size_t r = 0; r < gates.size(); ++r) {
                gates[r] = static_cast<double>(b_ih[r]) + b_hh[r];
                for (size_t j = 0; j < hidden; ++j) {
                    gates[r] += w_ih[r * hidden + j] * x[t][j] + w_hh[r * hidden + j] * h[j];
                }
            }
            for (size_t u = 0; u < hidden; ++u) {
                c[u] = sigmoid(gates[hidden + u]) * c[u] + sigmoid(gates[u]) * std::tanh(gates[2 * hidden + u]);
                h[u] = sigmoid(gates[3 * hidden + u]) * std::tanh(c[u]);
            }
            for (size_t o = 0; o < out; ++o) {
                double sum = 0.0;
                for (size_t j = 0; j < hidden; ++j) {
                    sum += dense[o * hidden + j] * h[j];
                }
                result[o * steps + t] = sigmoid(sum);
            }
        }
        return result;
    }

    TYPED_TEST(InferenceExecutionContextTest, AConvolutionOverTimeIntoARecurrenceAgreesWithADoubleHostPassAtEverySize)
    {
        constexpr uint32_t hidden = 24;
        constexpr uint32_t kernel = 5;
        constexpr uint32_t stride = 3;
        InferenceGraph graph;
        Checkpoint weights;
        const auto audio = graph.input(floats({ 1, 1, 0 }));
        const auto taps = weights.add(graph, { hidden, 1, kernel });
        const auto offset = weights.add(graph, { hidden });
        auto value = graph.add(nn::Conv1d { .c_in = 1, .c_out = hidden, .kernel = kernel, .stride = stride, .activation = nn::Activation::Relu },
            { audio }, { taps, offset });
        value = graph.add(nn::Permute { { 1, 0 } }, { graph.add(nn::Reshape { { hidden, 0 } }, { value }) });
        std::vector<InferenceGraph::Weight> cell;
        for (const Shape& shape : { Shape { 4 * hidden, hidden }, Shape { 4 * hidden, hidden }, Shape { 4 * hidden }, Shape { 4 * hidden } }) {
            cell.push_back(weights.add(graph, shape));
        }
        value = graph.add(nn::Lstm { .hidden = hidden }, { value }, cell, { graph.state({ 2, hidden }) });
        value = graph.add(nn::Permute { { 1, 0 } }, { value });
        value = graph.add(nn::Linear { .in = hidden, .out = 3, .activation = nn::Activation::Sigmoid }, { value }, { weights.add(graph, { 3, hidden }) });
        graph.output(value);

        InferenceExecutionContext context(graph, weights.set);
        for (const size_t samples : { size_t { 200 }, size_t { 3001 }, size_t { 5 }, size_t { 200 } }) {
            const auto signal = noise(samples, static_cast<uint32_t>(samples));
            context.reset_state();
            context.set(audio, { 1, 1, samples }, signal);
            context.record();
            ASSERT_NO_FATAL_FAILURE(expect_near(context.read(value), host_recurrent(signal, weights, hidden, kernel, stride, 3), 2.0e-5)) << samples;
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, ATransposedConvolutionSpreadsEveryInputAsTheHostDoes)
    {
        struct Case {
            nn::ConvTranspose layer;
            Shape in;
        };
        const std::vector<Case> cases {
            { { .c_in = 2, .c_out = 3, .width = { .kernel = 5 } }, { 2, 2, 1, 7 } },
            { { .c_in = 4, .c_out = 6, .groups = 2, .width = { .kernel = 8, .stride = 4, .pad = 2, .extra = 3 } }, { 1, 4, 1, 9 } },
            { { .c_in = 3, .c_out = 2, .width = { .kernel = 2, .stride = 5 }, .height = { .kernel = 3, .stride = 2, .pad = 1, .dilation = 3 } }, { 2, 3, 4, 5 } },
            { { .c_in = 6, .c_out = 6, .groups = 6, .width = { .kernel = 3, .stride = 2, .pad = 2, .dilation = 2, .extra = 1 }, .height = { .kernel = 4, .stride = 3, .pad = 3 } }, { 1, 6, 5, 6 } },
        };
        for (const auto& [layer, in] : cases) {
            InferenceGraph graph;
            Checkpoint weights;
            const auto x = graph.input(floats(in));
            const uint64_t each = layer.c_out / layer.groups;
            const auto out = graph.add(layer, { x }, { weights.add(graph, { layer.c_in, each, layer.height.kernel, layer.width.kernel }), weights.add(graph, { layer.c_out }) });
            graph.output(out);
            InferenceExecutionContext context(graph, weights.set);
            const auto values = noise(count_of(in), 41);
            context.set(x, in, values);
            context.record();

            const auto taps = weights.values(0);
            const auto bias = weights.values(1);
            const Shape shape = context.spec(out)->shape;
            std::vector<double> want(count_of(shape));
            for (size_t i = 0; i < want.size(); ++i) {
                want[i] = bias[i / (shape[2] * shape[3]) % shape[1]];
            }
            for (size_t i = 0; i < values.size(); ++i) {
                const size_t w = i % in[3];
                const size_t h = i / in[3] % in[2];
                const size_t c = i / (in[3] * in[2]) % in[1];
                const size_t n = i / (in[3] * in[2] * in[1]);
                for (size_t tap = 0; tap < each * layer.height.kernel * layer.width.kernel; ++tap) {
                    const size_t kw = tap % layer.width.kernel;
                    const size_t kh = tap / layer.width.kernel % layer.height.kernel;
                    const size_t channel = tap / (layer.width.kernel * layer.height.kernel) + c / (in[1] / layer.groups) * each;
                    const auto to_w = static_cast<int64_t>(w * layer.width.stride + kw * layer.width.dilation) - layer.width.pad;
                    const auto to_h = static_cast<int64_t>(h * layer.height.stride + kh * layer.height.dilation) - layer.height.pad;
                    if (to_w >= 0 && to_h >= 0 && to_w < static_cast<int64_t>(shape[3]) && to_h < static_cast<int64_t>(shape[2])) {
                        want[((n * shape[1] + channel) * shape[2] + static_cast<size_t>(to_h)) * shape[3] + static_cast<size_t>(to_w)]
                            += static_cast<double>(values[i]) * taps[c * each * layer.height.kernel * layer.width.kernel + tap];
                    }
                }
            }
            ASSERT_NO_FATAL_FAILURE(expect_near(context.read(out), want, 2.0e-6)) << layer.c_in << " to " << layer.c_out;
        }
    }

    /** One LSTM or GRU in double on the host, over sequences one after another. kept is its state, changed as it runs. */
    std::vector<double> host_cell(bool gru, bool reverse, const std::vector<float>& x, size_t sequences, size_t width, size_t hidden,
        const std::vector<std::vector<float>>& weights, std::vector<double>& kept)
    {
        const size_t gates = gru ? 3 : 4;
        const size_t steps = x.size() / sequences / width;
        const auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
        std::vector<double> out(sequences * steps * hidden);
        for (size_t s = 0; s < sequences; ++s) {
            double* h = kept.data() + s * (gru ? 1 : 2) * hidden;
            double* c = h + hidden;
            for (size_t i = 0; i < steps; ++i) {
                const size_t t = reverse ? steps - 1 - i : i;
                std::vector<double> in(gates * hidden);
                std::vector<double> back(gates * hidden);
                for (size_t row = 0; row < in.size(); ++row) {
                    in[row] = weights.size() > 2 ? weights[2][row] : 0.0;
                    back[row] = weights.size() > 2 ? weights[3][row] : 0.0;
                    for (size_t j = 0; j < width; ++j) {
                        in[row] += static_cast<double>(weights[0][row * width + j]) * x[(s * steps + t) * width + j];
                    }
                    for (size_t j = 0; j < hidden; ++j) {
                        back[row] += weights[1][row * hidden + j] * h[j];
                    }
                }
                for (size_t u = 0; u < hidden; ++u) {
                    const auto gate = [&](size_t which) { return in[which * hidden + u] + back[which * hidden + u]; };
                    if (gru) {
                        const double update = sigmoid(gate(1));
                        h[u] = (1.0 - update) * std::tanh(in[2 * hidden + u] + sigmoid(gate(0)) * back[2 * hidden + u]) + update * h[u];
                    } else {
                        c[u] = sigmoid(gate(1)) * c[u] + sigmoid(gate(0)) * std::tanh(gate(2));
                        h[u] = sigmoid(gate(3)) * std::tanh(c[u]);
                    }
                    out[(s * steps + t) * hidden + u] = h[u];
                }
            }
        }
        return out;
    }

    TYPED_TEST(InferenceExecutionContextTest, RecurrencesOfEveryWidthAndDirectionAgreeWithADoubleHostPassFromAnyState)
    {
        struct Case {
            bool gru;
            bool reverse;
            bool biased;
            uint32_t sequences;
            uint32_t width;
            uint32_t hidden;
        };
        for (const Case& c : { Case { false, false, true, 3, 5, 9 }, Case { false, true, false, 1, 40, 7 }, Case { true, false, true, 2, 6, 6 },
                 Case { true, true, false, 4, 3, 17 }, Case { false, false, true, 1, 3, 768 }, Case { true, true, true, 2, 9, 513 } }) {
            SCOPED_TRACE(std::format("gru {} reverse {} hidden {}", c.gru, c.reverse, c.hidden));
            constexpr uint64_t steps = 6;
            const uint64_t rows = (c.gru ? 3ULL : 4ULL) * c.hidden;
            const Shape state { c.sequences, c.gru ? 1U : 2U, c.hidden };
            InferenceGraph graph;
            Checkpoint weights;
            const auto x = graph.input(floats({ c.sequences, steps, c.width }));
            const auto begin = graph.input(floats(state));
            const float reach = 1.0F / std::sqrt(static_cast<float>(c.hidden));
            std::vector<InferenceGraph::Weight> cell { weights.add(graph, { rows, c.width }), weights.add(graph, { rows, c.hidden }, reach) };
            if (c.biased) {
                cell.push_back(weights.add(graph, { rows }));
                cell.push_back(weights.add(graph, { rows }));
            }
            const auto kept = graph.state(state);
            const auto layer = c.gru ? InferenceGraph::Layer(nn::Gru { .hidden = c.hidden, .width = c.width, .reverse = c.reverse })
                                     : InferenceGraph::Layer(nn::Lstm { .hidden = c.hidden, .width = c.width, .reverse = c.reverse });
            const auto out = graph.add(layer, { x, begin }, cell, { kept });
            const auto last = graph.add(nn::Recall {}, {}, {}, { kept });
            graph.output(out);
            graph.output(last);

            std::vector<std::vector<float>> given;
            for (size_t i = 0; i < cell.size(); ++i) {
                given.push_back(weights.values(i));
            }
            InferenceExecutionContext context(graph, weights.set);
            for (const uint32_t seed : { 31U, 32U }) {
                const auto values = noise(c.sequences * steps * c.width, seed);
                const auto from = noise(count_of(state), seed + 10);
                context.set(x, { c.sequences, steps, c.width }, values);
                context.set(begin, state, from);
                context.record();
                std::vector<double> host(from.begin(), from.end());
                const auto want = host_cell(c.gru, c.reverse, values, c.sequences, c.width, c.hidden, given, host);
                ASSERT_NO_FATAL_FAILURE(expect_near(context.read(out), want, 2.0e-6));
                ASSERT_NO_FATAL_FAILURE(expect_near(context.read(last), host, 2.0e-6));
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, StateRunsOnBetweenRunsUntilItIsReset)
    {
        constexpr uint32_t hidden = 8;
        InferenceGraph graph;
        Checkpoint weights;
        const auto steps = graph.input(floats({ 0, hidden }));
        std::vector<InferenceGraph::Weight> cell;
        for (const Shape& shape : { Shape { 32, 8 }, Shape { 32, 8 }, Shape { 32 }, Shape { 32 } }) {
            cell.push_back(weights.add(graph, shape));
        }
        const auto out = graph.add(nn::Lstm { .hidden = hidden }, { steps }, cell, { graph.state({ 2, hidden }) });
        graph.output(out);

        InferenceExecutionContext context(graph, weights.set);
        const auto values = noise(30 * hidden, 9);
        const auto run = [&](size_t first, size_t count) {
            context.set(steps, { count, hidden }, std::span(values).subspan(first * hidden, count * hidden));
            context.record();
            return context.read(out);
        };

        const auto whole = run(0, 30);
        context.reset_state();
        auto split = run(0, 7);
        for (const auto& [first, count] : { std::pair { 7, 1 }, std::pair { 8, 22 } }) {
            const auto part = run(first, count);
            split.insert(split.end(), part.begin(), part.end());
        }
        EXPECT_EQ(split, whole);
        EXPECT_NE(run(0, 30), whole);
        context.reset_state();
        EXPECT_EQ(run(0, 30), whole);
    }

    TYPED_TEST(InferenceExecutionContextTest, ATransformerBlockAsAGraphGivesWhatTheBlockOfStagesGives)
    {
        constexpr uint32_t width = 32;
        constexpr uint32_t heads = 4;
        constexpr uint32_t expanded = 64;
        constexpr uint32_t tokens = 37;
        constexpr float epsilon = 1.0e-6F;
        InferenceGraph graph;
        Checkpoint weights;
        const auto in = graph.input(floats({ width, 0 }));
        const auto pair = [&](const Shape& weight, float reach) {
            const auto first = weights.add(graph, weight, reach);
            return std::vector { first, weights.add(graph, { weight.front() }, reach) };
        };
        const auto linear = [&](InferenceGraph::Value from, uint32_t in_width, uint32_t out_width, nn::Activation activation = nn::Activation::None) {
            return graph.add(nn::Linear { .in = in_width, .out = out_width, .activation = activation }, { from }, pair({ out_width, in_width }, 0.2F));
        };
        const auto normed = graph.add(nn::Normalize { .axis = 0, .epsilon = epsilon }, { in }, pair({ width }, 0.5F));
        const auto q = linear(normed, width, width);
        const auto k = linear(normed, width, width);
        const auto v = linear(normed, width, width);
        const auto scores = graph.add(nn::Softmax { .axis = 2 }, { graph.add(nn::AttentionScores { .heads = heads }, { q, k }) });
        graph.keep(scores);
        const auto mixed = linear(graph.add(nn::AttentionMix {}, { scores, v }), width, width);
        const auto attended = graph.add(nn::Add {}, { in, mixed });
        const auto wide = linear(graph.add(nn::Normalize { .axis = 0, .epsilon = epsilon }, { attended }, pair({ width }, 0.5F)), width, expanded, nn::Activation::Gelu);
        const auto out = graph.add(nn::Add {}, { attended, linear(wide, expanded, width) });
        graph.output(out);

        const auto values = noise(static_cast<size_t>(width) * tokens, 5);
        InferenceExecutionContext context(graph, weights.set);
        context.set(in, { width, tokens }, values);
        context.record();
        const auto got = context.read(out);
        const auto rows = context.read(scores);

        Yantra::ShaderExecutionContext<> plain(Yantra::GpuComputeConfig { .shader_path = nn::map_shader, .workgroup_size = { nn::element_workgroup, 1, 1 }, .push_constant_size = sizeof(nn::MapPC) });
        ASSERT_TRUE(plain.ensure_gpu_ready());
        uint32_t next = 0;
        const auto buffer = [&](size_t count) {
            plain.ensure_shared_buffer(0, next, count, Yantra::GpuBufferBinding::ElementType::FLOAT32);
            return plain.shared_buffer_address(0, next++);
        };
        const auto fill = [&](uint32_t binding, const std::vector<float>& from) {
            plain.upload_shared_raw(0, binding, reinterpret_cast<const uint8_t*>(from.data()), from.size() * sizeof(float));
        };
        const size_t size = static_cast<size_t>(width) * tokens;
        const nn::TransformerBuffers buffers { .hidden = buffer(size), .normed = buffer(size), .stats = buffer(2 * tokens),
            .query = buffer(size), .key = buffer(size), .value = buffer(size), .scores = buffer(static_cast<size_t>(heads) * tokens * tokens),
            .expanded = buffer(static_cast<size_t>(expanded) * tokens) };
        fill(0, values);
        std::vector<uint64_t> at;
        for (size_t i = 0; i < weights.set.tensors.size(); ++i) {
            const auto held = weights.values(i);
            at.push_back(buffer(held.size()));
            fill(next - 1, held);
        }
        ASSERT_EQ(at.size(), 16U);
        const nn::TransformerWeights block { .norm_attention = at[0], .norm_attention_bias = at[1], .query = at[2], .query_bias = at[3],
            .key = at[4], .key_bias = at[5], .value = at[6], .value_bias = at[7], .output = at[8], .output_bias = at[9],
            .norm_feed = at[10], .norm_feed_bias = at[11], .expand = at[12], .expand_bias = at[13], .reduce = at[14], .reduce_bias = at[15] };
        std::vector<DependencyStage> stages;
        nn::append_transformer_block(stages, block, buffers, width, heads, expanded, tokens, epsilon);
        plain.record_stages(stages);
        std::vector<float> want(size);
        plain.download_shared(0, 0, want.data(), want.size() * sizeof(float));

        EXPECT_EQ(got, want);
        ASSERT_EQ(rows.size(), static_cast<size_t>(heads) * tokens * tokens);
        for (size_t row = 0; row < rows.size(); row += tokens) {
            EXPECT_NEAR(std::accumulate(rows.begin() + static_cast<long>(row), rows.begin() + static_cast<long>(row + tokens), 0.0), 1.0, 1.0e-5);
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, RepeatsAheadOfWhatAKernelTakesRunAsIfEachWereAlone)
    {
        const auto expect_alone = [](const InferenceGraph::Layer& layer, const std::vector<Shape>& shapes, uint64_t repeats) {
            std::vector<std::pair<Shape, std::vector<float>>> together;
            for (size_t i = 0; i < shapes.size(); ++i) {
                Shape shape = shapes[i];
                shape.insert(shape.begin(), repeats);
                together.emplace_back(shape, noise(count_of(shape), static_cast<uint32_t>(40 + i)));
            }
            const auto got = run_one(layer, together);
            std::vector<float> want;
            for (uint64_t repeat = 0; repeat < repeats; ++repeat) {
                std::vector<std::pair<Shape, std::vector<float>>> alone;
                for (size_t i = 0; i < shapes.size(); ++i) {
                    const auto count = static_cast<long>(count_of(shapes[i]));
                    const auto first = together[i].second.begin() + static_cast<long>(repeat) * count;
                    alone.emplace_back(shapes[i], std::vector<float>(first, first + count));
                }
                const auto one = run_one(layer, alone);
                want.insert(want.end(), one.begin(), one.end());
            }
            ASSERT_FALSE(got.empty());
            EXPECT_EQ(got, want);
        };
        expect_alone(nn::AttentionScores { .heads = 2 }, { { 6, 5 }, { 6, 3 } }, 3);
        expect_alone(nn::AttentionScores { .heads = 1, .cosine = true }, { { 3, 5 }, { 3, 3 } }, 2);
        expect_alone(nn::AttentionMix {}, { { 2, 5, 3 }, { 6, 3 } }, 3);
        expect_alone(nn::MaxPool { .kernel = 3, .stride = 2, .pad = 1 }, { { 3, 5, 7 } }, 3);
        expect_alone(nn::PixelShuffle { .factor = 3 }, { { 9, 3, 5 } }, 3);
        expect_alone(nn::Resize { .height = 7, .width = 3 }, { { 1, 5, 5 } }, 3);
    }

    TYPED_TEST(InferenceExecutionContextTest, ADenseLayerOverRepeatsOfAnOddSizeAgreesWithTheHost)
    {
        InferenceGraph graph;
        Checkpoint weights;
        const auto in = graph.input(floats({ 3, 5, 7 }));
        const auto weight = weights.add(graph, { 3, 5 });
        const auto out = graph.add(nn::Linear { .in = 5, .out = 3 }, { in }, { weight, weights.add(graph, { 3 }) });
        graph.output(out);
        const auto values = noise(105, 3);
        InferenceExecutionContext context(graph, weights.set);
        context.set(in, { 3, 5, 7 }, values);
        context.record();

        const auto w = weights.values(0);
        const auto b = weights.values(1);
        std::vector<double> want;
        for (size_t repeat = 0; repeat < 3; ++repeat) {
            for (size_t o = 0; o < 3; ++o) {
                for (size_t n = 0; n < 7; ++n) {
                    double sum = b[o];
                    for (size_t i = 0; i < 5; ++i) {
                        sum += static_cast<double>(w[o * 5 + i]) * values[(repeat * 5 + i) * 7 + n];
                    }
                    want.push_back(sum);
                }
            }
        }
        expect_near(context.read(out), want, 1.0e-6);
    }

    TYPED_TEST(InferenceExecutionContextTest, TwoValuesCombineAsOnTheHostWhicheverAxesRepeat)
    {
        using nn::Arithmetic;
        const std::vector<std::pair<Arithmetic, std::function<double(double, double)>>> ops {
            { Arithmetic::Add, [](double a, double b) { return a + b; } },
            { Arithmetic::Subtract, [](double a, double b) { return a - b; } },
            { Arithmetic::Multiply, [](double a, double b) { return a * b; } },
            { Arithmetic::Divide, [](double a, double b) { return a / b; } },
            { Arithmetic::Larger, [](double a, double b) { return std::max(a, b); } },
            { Arithmetic::Smaller, [](double a, double b) { return std::min(a, b); } },
            { Arithmetic::Equal, [](double a, double b) { return a == b ? 1.0 : 0.0; } },
            { Arithmetic::Greater, [](double a, double b) { return a > b ? 1.0 : 0.0; } },
            { Arithmetic::AtLeast, [](double a, double b) { return a >= b ? 1.0 : 0.0; } },
            { Arithmetic::Angle, [](double a, double b) { return std::atan2(a, b); } },
        };
        const std::vector<std::pair<Shape, Shape>> shapes {
            { { 3, 5, 7 }, { 3, 5, 7 } }, { { 3, 5, 7 }, { 5, 1 } }, { { 7 }, { 3, 5, 1 } }, { { 3, 1, 7 }, { 1, 5, 1 } },
            { { 2, 1, 3, 1 }, { 1, 5, 1, 4 } }, { { 2, 3, 2, 3, 5 }, { 2, 3, 1, 1, 5 } }, { { 1 }, { 4, 6 } }, { { 1, 1 }, { 1 } },
        };
        for (const auto& [op, host] : ops) {
            for (const auto& [a, b] : shapes) {
                const auto x = noise(count_of(a), 21);
                auto y = noise(count_of(b), 22);
                std::ranges::for_each(y, [](float& value) { value += value < 0.0F ? -0.5F : 0.5F; });
                const auto got = run_one(nn::Combine { .op = op }, { { a, x }, { b, y } });

                const size_t rank = std::max(a.size(), b.size());
                const auto extent = [&](const Shape& of, size_t axis) { return axis + of.size() < rank ? uint64_t { 1 } : of[axis + of.size() - rank]; };
                std::vector<double> want;
                const std::function<void(size_t, size_t, size_t)> walk = [&](size_t axis, size_t at_a, size_t at_b) {
                    if (axis == rank) {
                        want.push_back(host(x[at_a], y[at_b]));
                        return;
                    }
                    const uint64_t own_a = extent(a, axis);
                    const uint64_t own_b = extent(b, axis);
                    for (uint64_t i = 0; i < std::max(own_a, own_b); ++i) {
                        walk(axis + 1, at_a * own_a + (own_a == 1 ? 0 : i), at_b * own_b + (own_b == 1 ? 0 : i));
                    }
                };
                walk(0, 0, 0);
                ASSERT_NO_FATAL_FAILURE(expect_near(got, want, 1.0e-6)) << static_cast<int>(op) << " " << a.size() << " " << b.size();
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, EqualIsTrueOnlyOfTheSameNumberAndFillingLeavesTheRestAlone)
    {
        constexpr float endless = std::numeric_limits<float>::infinity();
        const std::vector<float> a { 1.0F, -0.0F, endless, 0.5F, -endless, 3.0F };
        const std::vector<float> b { 1.0F, 0.0F, endless, std::nextafter(0.5F, 1.0F), endless, 0.0F };
        const Shape shape { 6 };
        const std::vector inputs { std::pair { shape, a }, std::pair { shape, b } };
        EXPECT_EQ(run_one(nn::Combine { .op = nn::Arithmetic::Equal }, inputs), (std::vector { 1.0F, 1.0F, 1.0F, 0.0F, 0.0F, 0.0F }));
        EXPECT_EQ(run_one(nn::Combine { .op = nn::Arithmetic::AtLeast }, inputs), (std::vector { 1.0F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F }));
        EXPECT_EQ(run_one(nn::Combine { .op = nn::Arithmetic::Fill, .value = -endless }, { { { 2, 3 }, a }, { { 3 }, { 0.0F, 1.0F, 0.0F } } }),
            (std::vector { 1.0F, -endless, endless, 0.5F, -endless, 3.0F }));
    }

    TYPED_TEST(InferenceExecutionContextTest, ANumberPicksItsRowAndOneThatNamesNoneIsNotANumber)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 2, 3 }));
        const auto table = noise(5 * 7, 28);
        const auto out = graph.add(nn::Lookup { .rows = 5, .width = 7 }, { in }, { graph.weight(*TensorData::from_values<float>(table, { 5, 7 })) });
        graph.output(out);
        InferenceExecutionContext context(graph, TensorSet {});
        const std::vector picks { 4.0F, 0.0F, 5.0F, -1.0F, 2.0F, 4.0F };
        context.set(in, { 2, 3 }, picks);
        context.record();
        EXPECT_EQ(context.spec(out)->shape, (Shape { 7, 2, 3 }));
        const auto got = context.read(out);
        ASSERT_EQ(got.size(), 42U);
        for (size_t i = 0; i < got.size(); ++i) {
            const float pick = picks[i % 6];
            if (pick < 0.0F || pick >= 5.0F) {
                EXPECT_TRUE(std::isnan(got[i])) << i;
            } else {
                EXPECT_EQ(got[i], table[static_cast<size_t>(pick) * 7 + i / 6]) << i;
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, PositionsCountAsFarAsAnotherValueIsLong)
    {
        const auto got = run_one(nn::Positions { .like = 1 }, { { { 2, 131 }, noise(262, 27) } });
        std::vector<double> want(131);
        std::iota(want.begin(), want.end(), 0.0);
        expect_near(got, want, 0.0);
    }

    TYPED_TEST(InferenceExecutionContextTest, EveryEdgeOfAPaddedAxisHoldsWhatItSays)
    {
        const Shape shape { 3, 5, 4 };
        const auto values = noise(count_of(shape), 23);
        const std::vector<std::pair<nn::PadEdge, std::function<int(int)>>> edges {
            { nn::PadEdge::Value, [](int at) { return at < 0 || at > 4 ? -1 : at; } },
            { nn::PadEdge::Mirror, [](int at) { return at < 0 ? -at : (at > 4 ? 8 - at : at); } },
            { nn::PadEdge::Hold, [](int at) { return std::clamp(at, 0, 4); } },
            { nn::PadEdge::Wrap, [](int at) { return (at + 5) % 5; } },
        };
        for (const auto& [edge, source] : edges) {
            for (const auto& [before, after] : { std::pair { 0, 0 }, std::pair { 4, 0 }, std::pair { 0, 3 }, std::pair { 2, 4 } }) {
                const auto got = run_one(nn::Pad { .axis = 1, .before = static_cast<uint32_t>(before), .after = static_cast<uint32_t>(after), .edge = edge, .value = 7.5F },
                    { { shape, values } });
                std::vector<double> want;
                for (int outer = 0; outer < 3; ++outer) {
                    for (int along = -before; along < 5 + after; ++along) {
                        for (int inner = 0; inner < 4; ++inner) {
                            const int from = source(along);
                            want.push_back(from < 0 ? 7.5 : values[static_cast<size_t>((outer * 5 + from) * 4 + inner)]);
                        }
                    }
                }
                ASSERT_NO_FATAL_FAILURE(expect_near(got, want, 0.0)) << static_cast<int>(edge) << " " << before << " " << after;
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, NoQueryWeighsAKeyAfterItAndTheOthersAreAsBefore)
    {
        for (const bool cosine : { false, true }) {
            constexpr size_t queries = 70;
            constexpr size_t keys = 81;
            const auto q = noise(6 * queries, 24);
            const auto k = noise(6 * keys, 25);
            const auto open = run_one(nn::AttentionScores { .heads = 2, .cosine = cosine }, { { { 6, queries }, q }, { { 6, keys }, k } });
            const auto got = run_one(nn::AttentionScores { .heads = 2, .cosine = cosine, .causal = true }, { { { 6, queries }, q }, { { 6, keys }, k } });
            ASSERT_EQ(got.size(), open.size());
            for (size_t i = 0; i < got.size(); ++i) {
                if (i % keys > (i / keys) % queries) {
                    ASSERT_LT(got[i], -1.0e38F) << i;
                } else {
                    ASSERT_EQ(got[i], open[i]) << i;
                }
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, ACombinedValueIsNotWrittenOverTheSmallerOfItsTwo)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 4, 6 }));
        const auto wide = graph.add(nn::Map { .scale = 2.0F }, { in });
        const auto thin = graph.add(nn::Reduce { .axis = 0 }, { in });
        const auto first = graph.add(nn::Combine { .op = nn::Arithmetic::Subtract }, { thin, wide });
        const auto second = graph.add(nn::Combine { .op = nn::Arithmetic::Add }, { graph.add(nn::Slice { .axis = 0, .count = 1 }, { first }), first });
        graph.output(second);
        InferenceExecutionContext context(graph, TensorSet {});
        const auto values = noise(24, 26);
        context.set(in, { 4, 6 }, values);
        context.record();

        const auto between = [&](size_t row, size_t column) {
            double sum = 0.0;
            for (size_t r = 0; r < 4; ++r) {
                sum += values[r * 6 + column];
            }
            return sum - 2.0 * values[row * 6 + column];
        };
        std::vector<double> want;
        for (size_t i = 0; i < 24; ++i) {
            want.push_back(between(0, i % 6) + between(i / 6, i % 6));
        }
        expect_near(context.read(second), want, 1.0e-5);
    }

    TYPED_TEST(InferenceExecutionContextTest, JoiningAndCuttingAMiddleAxisAreEachOthersInverse)
    {
        InferenceGraph graph;
        const auto a = graph.input(floats({ 3, 2, 5 }));
        const auto b = graph.input(floats({ 3, 1, 5 }));
        const auto c = graph.input(floats({ 3, 4, 5 }));
        const auto joined = graph.add(nn::Concat { .axis = 1 }, { a, b, c });
        const auto first = graph.add(nn::Slice { .axis = 1, .count = 2 }, { joined });
        const auto middle = graph.add(nn::Slice { .axis = 1, .first = 2, .count = 1 }, { joined });
        const auto last = graph.add(nn::Slice { .axis = 1, .first = 3 }, { joined });
        for (const auto value : { joined, first, middle, last }) {
            graph.output(value);
        }
        InferenceExecutionContext context(graph, TensorSet {});
        const auto va = noise(30, 1);
        const auto vb = noise(15, 2);
        const auto vc = noise(60, 3);
        context.set(a, { 3, 2, 5 }, va);
        context.set(b, { 3, 1, 5 }, vb);
        context.set(c, { 3, 4, 5 }, vc);
        context.record();
        EXPECT_EQ(context.read(first), va);
        EXPECT_EQ(context.read(middle), vb);
        EXPECT_EQ(context.read(last), vc);
        const auto all = context.read(joined);
        ASSERT_EQ(all.size(), 105U);
        EXPECT_EQ(all[10], vb[0]);
        EXPECT_EQ(all[35], va[10]);
    }

    TYPED_TEST(InferenceExecutionContextTest, NothingAStepOverwritesIsLostToALaterReaderOrToTheCaller)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 4, 6 }));
        const auto twice = graph.add(nn::Map { .scale = 2.0F }, { in });
        const auto flat = graph.add(nn::Reshape { { 24 } }, { twice });
        const auto soft = graph.add(nn::Softmax { .axis = 0 }, { flat });
        const auto down = graph.add(nn::Softmax { .axis = 0 }, { in });
        const auto sum = graph.add(nn::Add {}, { graph.add(nn::Reshape { { 4, 6 } }, { soft }), twice });
        graph.keep(flat);
        graph.keep(soft);
        graph.output(sum);
        graph.output(down);
        InferenceExecutionContext context(graph, TensorSet {});
        const auto values = noise(24, 6);
        context.set(in, { 4, 6 }, values);
        context.record();

        double all = 0.0;
        for (const float value : values) {
            all += std::exp(2.0 * value);
        }
        std::vector<double> want_twice;
        std::vector<double> want_soft;
        std::vector<double> want_sum;
        std::vector<double> want_down;
        for (size_t i = 0; i < 24; ++i) {
            want_twice.push_back(2.0 * values[i]);
            want_soft.push_back(std::exp(2.0 * values[i]) / all);
            want_sum.push_back(want_soft.back() + 2.0 * values[i]);
            double column = 0.0;
            for (size_t row = 0; row < 4; ++row) {
                column += std::exp(static_cast<double>(values[row * 6 + i % 6]));
            }
            want_down.push_back(std::exp(static_cast<double>(values[i])) / column);
        }
        expect_near(context.read(soft), want_soft, 1.0e-6);
        expect_near(context.read(sum), want_sum, 1.0e-6);
        expect_near(context.read(down), want_down, 1.0e-6);
        expect_near(context.read(twice), want_twice, 0.0);
        expect_near(context.read(flat), want_twice, 0.0);
        EXPECT_EQ(context.read(in), values);
    }

    TYPED_TEST(InferenceExecutionContextTest, WeightsMayBeHeldHereCutFromAnotherOrOfAnotherElementType)
    {
        InferenceGraph graph;
        TensorSet set;
        set.tensors.push_back(*TensorData::from_values<double>(std::vector<double> { 1, 0, 0, 2, 3, 0, 0, 4 }, { 4, 2 }, "both"));
        const auto in = graph.input(floats({ 2, 1 }));
        const auto both = graph.weight(nn::TensorRequirement { "both", { 4, 2 } });
        std::ignore = graph.weight(*TensorData::from_values<float>(std::vector<float> { 7.0F }));
        const auto held = graph.weight(*TensorData::from_values<float>(std::vector<float> { 10.0F, 20.0F }));
        const auto first = graph.add(nn::Linear { .in = 2, .out = 2 }, { in }, { graph.part(both, 0, { 2, 2 }), held });
        const auto second = graph.add(nn::Linear { .in = 2, .out = 2 }, { in }, { graph.part(both, 4, { 2, 2 }), graph.part(held, 0, { 2 }) });
        graph.output(first);
        graph.output(second);
        InferenceExecutionContext context(graph, set);
        context.set(in, { 2, 1 }, std::vector<float> { 1.0F, 1.0F });
        context.record();
        EXPECT_EQ(context.read(first), (std::vector<float> { 11.0F, 22.0F }));
        EXPECT_EQ(context.read(second), (std::vector<float> { 13.0F, 24.0F }));
    }

    TYPED_TEST(InferenceExecutionContextTest, EveryWeightArrivesWhereItBelongsWhateverItsTypeSizeAndStrides)
    {
        InferenceGraph graph;
        TensorSet weights;
        std::vector<std::vector<float>> wanted;
        std::vector<InferenceGraph::Value> read;
        const auto expect = [&](InferenceGraph::Weight weight, std::vector<float> values) {
            const auto value = graph.add(nn::Constant {}, {}, { weight });
            graph.keep(value);
            read.push_back(value);
            wanted.push_back(std::move(values));
        };
        const auto named = [&](TensorData tensor, std::vector<float> values) {
            const auto shape = tensor.spec().shape;
            const std::string name = tensor.spec().name;
            weights.tensors.push_back(std::move(tensor));
            expect(graph.weight(nn::TensorRequirement { name, shape }), std::move(values));
        };

        for (const size_t count : { size_t { 1 }, size_t { 3 }, size_t { 4 }, size_t { 5 }, size_t { 257 } }) {
            const auto values = noise(count, static_cast<uint32_t>(count));
            named(*TensorData::from_values<float>(values, { count }, "float_" + std::to_string(count)), values);
        }
        const std::vector<double> doubles { 0.1, -2.5, 1.0e-3, 7.0, 1.0 / 3.0 };
        named(*TensorData::from_values<double>(doubles, { 5 }, "double"), std::vector<float>(doubles.begin(), doubles.end()));
        const std::vector<int8_t> bytes_of { -128, 0, 127 };
        named(*TensorData::from_values<int8_t>(bytes_of, { 3 }, "int8"), { -128.0F, 0.0F, 127.0F });

        auto turned = TensorSpec::contiguous(TensorDType::of<float>(), { 2, 3 }, "turned");
        turned.strides = { 1, 2 };
        const std::vector<float> laid { 1, 4, 2, 5, 3, 6 };
        named(*TensorData::from_bytes(turned, std::as_bytes(std::span(laid))), { 1, 2, 3, 4, 5, 6 });

        const auto own = noise(7, 90);
        const auto held = graph.weight(*TensorData::from_values<float>(own, { 7 }));
        expect(graph.part(held, 2, { 3 }), { own[2], own[3], own[4] });
        expect(held, own);

        constexpr size_t large = size_t { 16 } * 1024 * 1024;
        std::vector<float> ramp(large);
        std::ranges::generate(ramp, [next = 0U]() mutable { return static_cast<float>(next++); });
        named(*TensorData::from_values<float>(ramp, { large }, "large"), ramp);
        named(*TensorData::from_values<float>(own, { 7 }, "after"), own);

        InferenceExecutionContext context(graph, weights);
        context.record();
        for (size_t i = 0; i < read.size(); ++i) {
            EXPECT_EQ(context.read(read[i]), wanted[i]) << i;
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, EachRunTakesThePartItsNumbersNameAndItsResultHasThatSize)
    {
        constexpr uint32_t rows = 40;
        constexpr uint32_t width = 3;
        InferenceGraph graph;
        const auto input = graph.input(floats({ 0, width }));
        const auto first = graph.number();
        const auto count = graph.number();
        const auto doubled = graph.add(nn::Map { .scale = 2.0F }, { input });
        const auto part = graph.add(nn::Slice { .axis = 0 }, { doubled }, { first, count });
        graph.output(graph.add(nn::Map { .shift = 1.0F }, { part }));
        InferenceExecutionContext context(graph, TensorSet {});
        const auto values = noise(static_cast<size_t>(rows) * width, 8);
        context.set(input, { rows, width }, values);

        context.set(first, 0);
        EXPECT_THROW(context.record(), std::logic_error) << "the other was never set";
        EXPECT_THROW(context.set(InferenceGraph::Number { 2 }, 1), std::invalid_argument);

        const auto run = [&](uint32_t from, uint32_t taken) {
            context.set(first, from);
            context.set(count, taken);
            context.record();
            return context.tensor(graph.outputs().front());
        };
        std::vector<std::tuple<uint32_t, uint32_t, Tensor>> held;
        for (const auto& [from, taken] : std::vector<std::pair<uint32_t, uint32_t>> { { 0, 1 }, { 39, 1 }, { 7, 12 }, { 8, 12 }, { 0, 40 }, { 28, 12 }, { 3, 2 } }) {
            held.emplace_back(from, taken, run(from, taken));
        }
        EXPECT_THROW(run(29, 12), std::invalid_argument);
        EXPECT_THROW(run(1, 0), std::invalid_argument);
        held.emplace_back(28, 12, run(28, 12));
        context.set(input, { 5, width }, std::span(values).first(15));
        EXPECT_THROW(context.record(), std::invalid_argument) << "the numbers of a longer input";
        held.emplace_back(4, 1, run(4, 1));

        for (const auto& [from, taken, tensor] : held) {
            ASSERT_EQ(tensor->spec().shape, (Shape { taken, width }));
            const auto got = *tensor->get_data().template to_vector<float>();
            for (size_t i = 0; i < got.size(); ++i) {
                ASSERT_EQ(got[i], values[from * width + i] * 2.0F + 1.0F) << from << " and " << taken << " at " << i;
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, ACustomStepReadsTheNumbersOfEachRunInTheOrderItNamesThem)
    {
        InferenceGraph graph;
        const auto input = graph.input(floats({ 4 }));
        const auto place = graph.number();
        const auto often = graph.number();
        const auto memory = graph.state({ 12 });
        const auto wrote = graph.add(InferenceGraph::Custom {
                                         .shape = [](std::span<const TensorSpec>) -> std::expected<TensorSpec, std::string> { return floats({ 12 }); },
                                         .stages = [](const InferenceGraph::CustomCall& call) {
                                             return std::vector {
                                                 nn::map_stage(call.input_addresses[0], call.state_addresses[0] + call.numbers[1] * 4 * sizeof(float), 1, 4, 4, 4,
                                                     nn::Activation::None, static_cast<float>(call.numbers[0])),
                                                 nn::map_stage(call.state_addresses[0], call.result_address, 1, 12, 12, 12),
                                             };
                                         },
                                     },
            { input }, {}, { memory }, { often, place });
        graph.output(wrote);
        InferenceExecutionContext context(graph, TensorSet {});
        context.set(input, { 4 }, std::vector<float> { 1, 2, 3, 4 });
        context.set(often, 1);
        context.set(place, 2);
        context.record();
        context.set(place, 0);
        context.set(often, 10);
        context.record();
        EXPECT_EQ(context.read(wrote), (std::vector<float> { 10, 20, 30, 40, 0, 0, 0, 0, 1, 2, 3, 4 }));
    }

    TYPED_TEST(InferenceExecutionContextTest, TheRolesOfAnInputLabelTheResultAndNeverRefuseIt)
    {
        using Role = Kakshya::DataDimension::Role;
        const auto labelled = [](Shape shape, std::vector<Role> roles) {
            auto spec = floats(shape);
            for (size_t axis = 0; axis < shape.size(); ++axis) {
                spec.axes.emplace_back(std::string {}, shape[axis], 1, roles[axis]);
            }
            const auto values = noise(count_of(shape), 3);
            return std::make_shared<TensorContainer>(*TensorData::from_bytes(spec, std::as_bytes(std::span(values))));
        };
        const auto roles_of = [](const Tensor& tensor) {
            std::vector<Role> roles;
            std::ranges::transform(tensor->get_dimensions(), std::back_inserter(roles), &Kakshya::DataDimension::role);
            return roles;
        };

        InferenceGraph graph;
        const auto input = graph.input(floats({ 1, 4, 0 }));
        const auto taps = graph.weight(*TensorData::from_values<float>(noise(4, 4), { 4, 1, 1 }));
        graph.output(graph.add(nn::GroupedConv1d { .c_in = 4, .c_out = 4, .kernel = 1, .groups = 4 }, { input }, { taps }));
        InferenceExecutionContext context(graph, TensorSet {});

        context.set(input, { 1, 4, 50 }, labelled({ 4, 50 }, { Role::CHANNEL, Role::TIME }));
        context.record();
        const auto named = context.tensor(graph.outputs().front());
        EXPECT_EQ(roles_of(named), (std::vector { Role::CUSTOM, Role::CHANNEL, Role::TIME }));
        Datum<Tensor> datum(named);
        EXPECT_EQ(std::get<0>(Yantra::OperationHelper::extract_structured_double(datum)).size(), 4U);

        context.set(input, { 1, 4, 50 }, named);
        context.record();
        EXPECT_EQ(roles_of(context.tensor(graph.outputs().front())), roles_of(named)) << "read in place on the device";

        context.set(input, { 1, 4, 50 }, labelled({ 1, 4, 50 }, { Role::CUSTOM, Role::TIME, Role::CHANNEL }));
        ASSERT_NO_THROW(context.record()) << "time where the kernel takes channels";
        const auto plain = context.tensor(graph.outputs().front());
        EXPECT_FALSE(std::ranges::contains(roles_of(plain), Role::CHANNEL));
        EXPECT_EQ(plain->get_total_elements(), 200U);

        context.set(input, { 1, 4, 50 }, noise(200, 5));
        context.record();
        EXPECT_FALSE(std::ranges::contains(roles_of(context.tensor(graph.outputs().front())), Role::CHANNEL)) << "labels of the run before";
    }

    TYPED_TEST(InferenceExecutionContextTest, ACustomStepRunsBetweenTwoOthersWithItsWeightAndState)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 5 }));
        const auto before = graph.add(nn::Map { .scale = 2.0F }, { in });
        const InferenceGraph::Custom running_sum {
            .shape = [](std::span<const TensorSpec> inputs) -> std::expected<TensorSpec, std::string> { return inputs[0]; },
            .stages = [](const InferenceGraph::CustomCall& call) {
                const auto count = static_cast<uint32_t>(*call.result.element_count());
                return std::vector {
                    nn::add_stage(call.input_addresses[0], call.weight_addresses[0], call.result_address, count),
                    nn::add_stage(call.result_address, call.state_addresses[0], call.result_address, count),
                    nn::map_stage(call.result_address, call.state_addresses[0], 1, count, count, count),
                };
            },
        };
        const auto custom = graph.add(running_sum, { before },
            { graph.weight(*TensorData::from_values<float>(std::vector<float> { 1, 2, 3, 4, 5 })) }, { graph.state({ 5 }) });
        const auto out = graph.add(nn::Map { .shift = 100.0F }, { custom });
        graph.output(out);
        InferenceExecutionContext context(graph, TensorSet {});
        context.set(in, { 5 }, std::vector<float> { 1, 1, 1, 1, 1 });
        context.record();
        EXPECT_EQ(context.read(out), (std::vector<float> { 103, 104, 105, 106, 107 }));
        context.record();
        EXPECT_EQ(context.read(out), (std::vector<float> { 106, 108, 110, 112, 114 }));
    }

    TYPED_TEST(InferenceExecutionContextTest, AStepInPlaceKeepsWhatItLeavesAloneAndChangesNothingAnotherReads)
    {
        constexpr uint32_t count = 200;
        const InferenceGraph::Custom replaces_three {
            .shape = [](std::span<const TensorSpec> inputs) -> std::expected<TensorSpec, std::string> { return inputs[0]; },
            .stages = [](const InferenceGraph::CustomCall& call) {
                EXPECT_EQ(call.input_addresses[0], call.result_address);
                return std::vector { nn::map_stage(call.input_addresses[1], call.result_address + 7 * sizeof(float), 1, 3, 3, 3) };
            },
            .in_place = true,
        };
        InferenceGraph graph;
        const auto in = graph.input(floats({ count }));
        const auto doubled = graph.add(nn::Map { .scale = 2.0F }, { in });
        const auto alone = graph.add(replaces_three, { doubled, in });
        const auto read_later = graph.add(nn::Map { .scale = 3.0F }, { in });
        const auto beside = graph.add(replaces_three, { read_later, in });
        const auto of_input = graph.add(replaces_three, { in, in });
        const auto kept = graph.add(nn::Map { .scale = 5.0F }, { in });
        const auto of_kept = graph.add(replaces_three, { kept, kept });
        for (const auto value : { of_input, kept, of_kept }) {
            graph.output(value);
        }
        std::vector<InferenceGraph::Value> passed_on;
        for (const auto value : { alone, beside, read_later }) {
            passed_on.push_back(graph.add(nn::Map { .shift = 1.0F }, { value }));
            graph.output(passed_on.back());
        }
        InferenceExecutionContext context(graph, TensorSet {});
        const auto values = noise(count, 4);
        context.set(in, { count }, values);

        const auto expect = [&](InferenceGraph::Value value, float scale, float put, float shift) {
            const auto got = context.read(value);
            ASSERT_EQ(got.size(), count);
            for (size_t i = 0; i < count; ++i) {
                const float want = i >= 7 && i < 10 && put != 0.0F ? values[i - 7] * put : values[i] * scale;
                ASSERT_FLOAT_EQ(got[i], want + shift) << i;
            }
        };
        for (size_t run = 0; run < 2; ++run) {
            context.record();
            ASSERT_NO_FATAL_FAILURE(expect(of_input, 1.0F, 1.0F, 0.0F));
            ASSERT_NO_FATAL_FAILURE(expect(kept, 5.0F, 0.0F, 0.0F));
            ASSERT_NO_FATAL_FAILURE(expect(of_kept, 5.0F, 5.0F, 0.0F));
            ASSERT_NO_FATAL_FAILURE(expect(passed_on[0], 2.0F, 1.0F, 1.0F));
            ASSERT_NO_FATAL_FAILURE(expect(passed_on[1], 3.0F, 1.0F, 1.0F));
            ASSERT_NO_FATAL_FAILURE(expect(passed_on[2], 3.0F, 0.0F, 1.0F));
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, RunningStepsTogetherGivesTheBitsOfRunningThemOneByOne)
    {
        const InferenceGraph::Custom doubles_a_corner {
            .shape = [](std::span<const TensorSpec> inputs) -> std::expected<TensorSpec, std::string> { return inputs[0]; },
            .stages = [](const InferenceGraph::CustomCall& call) {
                return std::vector { nn::map_stage(call.input_addresses[1], call.result_address, 1, 5, 5, 5, nn::Activation::None, 2.0F) };
            },
            .in_place = true,
        };
        constexpr uint32_t width = 12;
        for (uint32_t seed = 0; seed < 60; ++seed) {
            SCOPED_TRACE(seed);
            std::mt19937 engine(seed);
            const auto pick = [&](size_t below) { return std::uniform_int_distribution<size_t>(0, below - 1)(engine); };
            InferenceGraph graph;
            Checkpoint weights;
            const auto input = graph.input(floats({ 5, width, 9 }));
            const auto state = graph.state({ 5, 1, 9 });
            std::vector<InferenceGraph::Value> made { input };
            for (size_t i = 0; i < 40; ++i) {
                const auto value = made[pick(made.size())];
                const auto other = made[pick(made.size())];
                switch (pick(9)) {
                case 0:
                    made.push_back(graph.add(nn::Linear { .in = width, .out = width }, { value }, { weights.add(graph, { width, width }, 0.2F) }));
                    break;
                case 1:
                    made.push_back(graph.add(nn::AttentionMix {}, { graph.add(nn::Softmax { .axis = 3 }, { graph.add(nn::AttentionScores { .heads = 3 }, { value, other }) }), value }));
                    break;
                case 2:
                    made.push_back(graph.add(nn::Normalize { .axis = static_cast<uint32_t>(pick(3)), .affine = nn::NormAffine::None }, { value }));
                    break;
                case 3:
                    made.push_back(graph.add(nn::Softmax { .axis = static_cast<uint32_t>(pick(3)) }, { value }));
                    break;
                case 4: {
                    const auto apart = graph.add(nn::Concat { .axis = 1 }, { graph.add(nn::Slice { .axis = 1, .first = 4 }, { value }), graph.add(nn::Slice { .axis = 1, .count = 4 }, { other }) });
                    made.push_back(graph.add(nn::Reshape { { 5, width, 9 } }, { apart }));
                    break;
                }
                case 5:
                    made.push_back(graph.add(doubles_a_corner, { value, other }));
                    break;
                case 6:
                    made.push_back(graph.add(nn::Rnn { .hidden = 9 }, { value }, { weights.add(graph, { 9, 9 }, 0.2F), weights.add(graph, { 9, 9 }, 0.2F) }, { state }));
                    break;
                case 7:
                    made.push_back(graph.add(nn::Map { .function = nn::Activation::Sin, .scale = 0.7F }, { value }));
                    break;
                default:
                    made.push_back(graph.add(nn::Add {}, { value, other }));
                    break;
                }
            }
            for (size_t i = 0; i < 4; ++i) {
                graph.output(graph.add(nn::Map { .scale = 0.5F }, { made[made.size() - 1 - i] }));
            }

            std::vector<std::vector<float>> wanted;
            for (const float most : { 0.0F, 1.0F, 1.5F, 100.0F }) {
                graph.memory_for_concurrency(most);
                InferenceExecutionContext context(graph, weights.set);
                std::vector<std::vector<float>> got;
                for (uint32_t run = 0; run < 2; ++run) {
                    context.set(input, { 5, width, 9 }, noise(size_t { 5 } * width * 9, seed + run));
                    context.record();
                    for (const auto value : graph.outputs()) {
                        got.push_back(context.read(value));
                    }
                }
                if (most == 0.0F) {
                    wanted = got;
                    continue;
                }
                for (size_t i = 0; i < got.size(); ++i) {
                    ASSERT_TRUE(std::ranges::equal(got[i], wanted[i], {}, [](float v) { return std::bit_cast<uint32_t>(v); }, [](float v) { return std::bit_cast<uint32_t>(v); }))
                        << "output " << i << " with " << most << " times the memory";
                }
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, AScanGivesWhatEveryElementAndThoseBeforeItComeTo)
    {
        using Portal::Graphics::KernelOp;
        for (const Shape& shape : { Shape { 7 }, Shape { 256 }, Shape { 257 }, Shape { 3, 1000, 4 }, Shape { 300, 513 }, Shape { 70000 }, Shape { 600, 2 } }) {
            for (uint32_t axis = 0; axis < shape.size(); ++axis) {
                const auto values = noise(count_of(shape), 3, 1.05F);
                const size_t extent = shape[axis];
                size_t inner = 1;
                for (size_t i = axis + 1; i < shape.size(); ++i) {
                    inner *= shape[i];
                }
                for (const auto op : { KernelOp::Sum, KernelOp::Multiply, KernelOp::Max, KernelOp::Min }) {
                    SCOPED_TRACE(std::format("{} axes, along {} of {}, {}", shape.size(), axis, extent, static_cast<int>(op)));
                    std::vector<double> want(values.begin(), values.end());
                    for (size_t i = 0; i < want.size(); ++i) {
                        if (i / inner % extent != 0) {
                            const double before = want[i - inner];
                            want[i] = op == KernelOp::Sum ? before + want[i] : op == KernelOp::Multiply ? before * want[i] : op == KernelOp::Max ? std::max(before, want[i]) : std::min(before, want[i]);
                        }
                    }
                    ASSERT_NO_FATAL_FAILURE(expect_near(run_one(nn::Scan { .axis = axis, .op = op }, { { shape, values } }), want, op == KernelOp::Sum ? 5.0e-5 : 2.0e-6));
                }
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, ATransformOfAnyLengthAgreesWithTheSumsItStandsForAndComesBack)
    {
        for (const auto& [outer, points, inner] : std::vector<std::array<uint32_t, 3>> { { 2, 1, 3 }, { 1, 2, 1 }, { 3, 3, 2 }, { 1, 5, 1 }, { 2, 16, 2 }, { 1, 400, 2 }, { 2, 512, 1 }, { 1, 513, 2 },
                 { 1, 2000, 1 }, { 1, 2048, 1 }, { 2, 4096, 1 }, { 2, 3001, 2 } }) {
            SCOPED_TRACE(std::format("{} x {} x {}", outer, points, inner));
            const Shape shape { outer, points, inner };
            const auto values = noise(count_of(shape), points);
            const uint32_t bins = points / 2 + 1;
            std::vector<double> want(size_t { 2 } * outer * bins * inner);
            for (size_t o = 0; o < outer; ++o) {
                for (size_t i = 0; i < inner; ++i) {
                    for (size_t k = 0; k < bins; ++k) {
                        std::complex<double> sum {};
                        for (size_t t = 0; t < points; ++t) {
                            sum += static_cast<double>(values[(o * points + t) * inner + i]) * std::polar(1.0, -2.0 * std::numbers::pi * static_cast<double>(k * t % points) / points);
                        }
                        want[2 * ((o * bins + k) * inner + i)] = sum.real();
                        want[2 * ((o * bins + k) * inner + i) + 1] = sum.imag();
                    }
                }
            }
            const auto spectrum = run_one(nn::Fourier { .axis = 1 }, { { shape, values } });
            ASSERT_NO_FATAL_FAILURE(expect_near(spectrum, want, 1.5e-6 * std::sqrt(points) + 2.0e-7));
            const auto back = run_one(nn::Fourier { .axis = 1, .points = points, .inverse = true }, { { { outer, bins, inner, 2 }, spectrum } });
            ASSERT_NO_FATAL_FAILURE(expect_near(back, std::vector<double>(values.begin(), values.end()), 1.5e-6));
        }

        const auto values = noise(10, 5);
        auto longer = values;
        longer.resize(16, 0.0F);
        EXPECT_EQ(run_one(nn::Fourier { .axis = 0, .points = 16 }, { { { 10 }, values } }), run_one(nn::Fourier { .axis = 0 }, { { { 16 }, longer } }));
        EXPECT_EQ(run_one(nn::Fourier { .axis = 0, .points = 7 }, { { { 10 }, values } }), run_one(nn::Fourier { .axis = 0 }, { { { 7 }, { values.begin(), values.begin() + 7 } } }));
    }

    TYPED_TEST(InferenceExecutionContextTest, LinesOfAnyLengthAreSortedAsAStableSortOnTheHostDoes)
    {
        using Limits = std::numeric_limits<float>;
        for (const Shape& shape : { Shape { 1 }, Shape { 2 }, Shape { 3, 7, 2 }, Shape { 2, 256 }, Shape { 511 }, Shape { 513, 3 }, Shape { 2, 1500, 2 }, Shape { 4096 }, Shape { 100000 } }) {
            for (uint32_t axis = 0; axis < shape.size(); ++axis) {
                auto values = noise(count_of(shape), 17, 40.0F);
                for (size_t i = 0; i < values.size(); ++i) {
                    values[i] = i % 3 == 0 ? std::round(values[i]) : values[i];
                    values[i] = i % 29 == 5 ? Limits::quiet_NaN() : i % 31 == 7 ? Limits::infinity() : i % 37 == 9 ? -Limits::infinity() : i % 41 == 3 ? -0.0F : values[i];
                }
                const size_t extent = shape[axis];
                size_t inner = 1;
                for (size_t i = axis + 1; i < shape.size(); ++i) {
                    inner *= shape[i];
                }
                for (const bool descending : { false, true }) {
                    SCOPED_TRACE(std::format("{} axes, along {} of {}, descending {}", shape.size(), axis, extent, descending));
                    std::vector<float> want(values.size());
                    std::vector<float> places(values.size());
                    for (size_t line = 0; line < values.size() / extent; ++line) {
                        const size_t base = line / inner * extent * inner + line % inner;
                        std::vector<size_t> order(extent);
                        std::iota(order.begin(), order.end(), size_t { 0 });
                        std::ranges::stable_sort(order, [&](size_t a, size_t b) {
                            const float x = values[base + a * inner];
                            const float y = values[base + b * inner];
                            if (std::isnan(x) || std::isnan(y)) {
                                return descending ? std::isnan(x) && !std::isnan(y) : !std::isnan(x) && std::isnan(y);
                            }
                            return descending ? x > y : x < y;
                        });
                        for (size_t i = 0; i < extent; ++i) {
                            want[base + i * inner] = values[base + order[i] * inner];
                            places[base + i * inner] = static_cast<float>(order[i]);
                        }
                    }
                    const auto got = run_one(nn::Sort { .axis = axis, .descending = descending }, { { shape, values } });
                    ASSERT_TRUE(std::ranges::equal(got, want, [](float a, float b) { return a == b || (std::isnan(a) && std::isnan(b)); }));
                    ASSERT_EQ(run_one(nn::Sort { .axis = axis, .descending = descending, .places = true }, { { shape, values } }), places);
                }
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, PlacesPickForEveryLineOrForEachItsOwn)
    {
        const Shape shape { 3, 5, 4, 2 };
        const auto values = noise(count_of(shape), 8);
        for (uint32_t axis = 0; axis < 4; ++axis) {
            for (uint32_t own = 0; own < 16; ++own) {
                Shape places = shape;
                for (uint32_t other = 0; other < 4; ++other) {
                    places[other] = other == axis ? 7 : ((own >> other) & 1U) != 0 ? shape[other] : 1;
                }
                SCOPED_TRACE(std::format("along {}, places {} {} {} {}", axis, places[0], places[1], places[2], places[3]));
                const auto limit = static_cast<float>(shape[axis]);
                auto picks = noise(count_of(places), own + 1, limit + 0.99F);
                std::ranges::for_each(picks, [](float& pick) { pick = std::trunc(pick); });
                if (!nn::pick_shapes(shape, places, axis)) {
                    continue;
                }
                const auto got = run_one(nn::Gather { .axis = axis }, { { shape, values }, { places, picks } });
                Shape result = shape;
                result[axis] = 7;
                ASSERT_EQ(got.size(), count_of(result));
                for (size_t i = 0; i < got.size(); ++i) {
                    std::array<size_t, 4> at {};
                    size_t rest = i;
                    size_t place = 0;
                    for (size_t a = 4; a-- > 0;) {
                        at[a] = rest % result[a];
                        rest /= result[a];
                    }
                    for (size_t a = 0; a < 4; ++a) {
                        place = place * places[a] + (places[a] == 1 ? 0 : at[a]);
                    }
                    const float pick = picks[place] < 0.0F ? picks[place] + limit : picks[place];
                    if (pick < 0.0F || pick >= limit) {
                        ASSERT_TRUE(std::isnan(got[i])) << i;
                        continue;
                    }
                    at[axis] = static_cast<size_t>(pick);
                    ASSERT_EQ(got[i], values[((at[0] * shape[1] + at[1]) * shape[2] + at[2]) * shape[3] + at[3]]) << i;
                }
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, AScatterWritesEachElementAtItsPlaceAndNowhereElse)
    {
        using Portal::Graphics::KernelOp;
        const std::array<std::optional<KernelOp>, 5> ops { std::nullopt, KernelOp::Sum, KernelOp::Multiply, KernelOp::Max, KernelOp::Min };
        uint32_t seed = 0;
        for (const auto& shape : { Shape { 3, 5, 4 }, Shape { 1, 300, 1 }, Shape { 40, 2, 30 } }) {
            for (const auto& op : ops) {
                for (const auto& each : { Shape { 1, 1 }, Shape { shape[0], 1 }, Shape { 1, shape[2] }, Shape { shape[0], shape[2] } }) {
                    SCOPED_TRACE(std::format("{} by {} by {}, op {}, places for {} by {}", shape[0], shape[1], shape[2], op ? static_cast<int>(*op) : -1, each[0], each[1]));
                    constexpr uint64_t count = 9;
                    const Shape places { each[0], count, each[1] };
                    const Shape source { shape[0], count, shape[2] };
                    const auto whole = [&](const Shape& of, float most) {
                        auto values = noise(count_of(of), ++seed, most);
                        std::ranges::for_each(values, [](float& value) { value = std::trunc(value); });
                        return values;
                    };
                    const auto before = whole(shape, 5.0F);
                    const auto values = whole(source, op == KernelOp::Multiply ? 2.5F : 50.0F);
                    auto picks = whole(places, static_cast<float>(shape[1]) + 1.5F);
                    picks[seed % picks.size()] = std::numeric_limits<float>::quiet_NaN();
                    picks[(seed + 1) % picks.size()] = -std::numeric_limits<float>::infinity();

                    auto want = before;
                    for (uint64_t k = 0; k < count; ++k) {
                        for (uint64_t o = 0; o < shape[0]; ++o) {
                            for (uint64_t i = 0; i < shape[2]; ++i) {
                                const float pick = picks[((each[0] == 1 ? 0 : o) * count + k) * each[1] + (each[1] == 1 ? 0 : i)];
                                const float place = pick < 0.0F ? pick + static_cast<float>(shape[1]) : pick;
                                if (!(place >= 0.0F && place < static_cast<float>(shape[1]))) {
                                    continue;
                                }
                                float& to = want[(o * shape[1] + static_cast<uint64_t>(place)) * shape[2] + i];
                                const float from = values[(o * count + k) * shape[2] + i];
                                to = !op ? from : (*op == KernelOp::Sum ? to + from : (*op == KernelOp::Multiply ? to * from : (*op == KernelOp::Max ? std::max(to, from) : std::min(to, from))));
                            }
                        }
                    }

                    InferenceGraph graph;
                    const auto onto = graph.input(TensorSpec::contiguous(TensorDType::of<float>(), shape));
                    const auto at = graph.input(TensorSpec::contiguous(TensorDType::of<float>(), places));
                    const auto given = graph.input(TensorSpec::contiguous(TensorDType::of<float>(), source));
                    const auto first = graph.add(nn::Map {}, { onto });
                    const auto written = graph.add(nn::Scatter { .axis = 1, .op = op }, { first, at, given });
                    graph.output(written);
                    graph.output(graph.add(nn::Map {}, { first }));
                    InferenceExecutionContext context(graph, {});
                    context.set(onto, shape, before);
                    context.set(at, places, picks);
                    context.set(given, source, values);
                    context.record();
                    EXPECT_EQ(context.read(graph.outputs()[0]), want);
                    EXPECT_EQ(context.read(graph.outputs()[1]), before) << "what it writes over is read by another step";
                }
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, ACarriedInputIsWhatTheRunBeforeLeftAndItsRowsComeAndGoAtTheEnd)
    {
        InferenceGraph graph;
        const auto x = graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 0, 3 }));
        const auto total = graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 0, 3 }));
        const auto left = graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 2 }));
        const auto right = graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 2 }));
        const auto sum = graph.add(nn::Add {}, { total, x });
        graph.output(sum);
        graph.output(graph.add(nn::Map {}, { left }));
        graph.carry(total, sum, 0.5F, x);
        graph.carry(left, right, 1.0F);
        graph.carry(right, left, 2.0F);
        ASSERT_EQ(graph.inputs().size(), 1U);

        InferenceExecutionContext context(graph, {});
        uint32_t seed = 300;
        for (int again = 0; again < 2; ++again) {
            std::vector<float> want;
            int run = 0;
            for (const size_t rows : { size_t { 2 }, size_t { 2 }, size_t { 5 }, size_t { 1 }, size_t { 4 }, size_t { 700 }, size_t { 699 }, size_t { 701 } }) {
                SCOPED_TRACE(std::format("run {}, {} rows, round {}", run, rows, again));
                const auto given = noise(rows * 3, ++seed);
                want.resize(rows * 3, 0.5F);
                for (size_t i = 0; i < want.size(); ++i) {
                    want[i] += given[i];
                }
                context.set(x, { rows, 3 }, given);
                context.record();
                if (run != 3) {
                    EXPECT_EQ(context.read(graph.outputs()[0]), want);
                }
                EXPECT_EQ(context.read(graph.outputs()[1]), std::vector<float>(2, run % 2 == 0 ? 1.0F : 2.0F)) << "two that change places";
                ++run;
            }
            context.reset_state();
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, WhatCannotBeCarriedIsRefused)
    {
        const auto make = [] {
            InferenceGraph graph;
            const std::array inputs { graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 0, 3 })), graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 2, 3 })),
                graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 2, 0 })) };
            graph.output(graph.add(nn::Map {}, { inputs[1] }));
            return std::pair { graph, inputs };
        };
        auto [graph, inputs] = make();
        EXPECT_THROW(graph.carry(graph.outputs().front(), inputs[1]), std::invalid_argument) << "not an input";
        EXPECT_THROW(graph.carry(inputs[0], inputs[1]), std::invalid_argument) << "rows that nothing gives";
        EXPECT_THROW(graph.carry(inputs[0], inputs[1], 0.0F, inputs[0]), std::invalid_argument) << "rows of its own";
        EXPECT_THROW(graph.carry(inputs[1], inputs[1], 0.0F, inputs[0]), std::invalid_argument) << "a fixed shape";
        EXPECT_THROW(graph.carry(inputs[2], inputs[1]), std::invalid_argument) << "another axis that varies";
        ASSERT_EQ(graph.inputs().size(), 3U);
        graph.carry(inputs[1], inputs[2]);
        const auto plan = graph.plan(std::vector { TensorSpec::contiguous(TensorDType::of<float>(), { 1, 3 }), TensorSpec::contiguous(TensorDType::of<float>(), { 2, 4 }) });
        ASSERT_FALSE(plan);
        EXPECT_NE(plan.error().find("Retain"), std::string::npos) << plan.error();
    }

    TYPED_TEST(InferenceExecutionContextTest, AStateThatFollowsItsInputStartsFromZeroForAnyNumberOfSequences)
    {
        InferenceGraph graph;
        const auto in = graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 0, 5, 4 }));
        std::vector<InferenceGraph::Weight> cell;
        uint32_t seed = 70;
        for (const Shape& shape : std::initializer_list<Shape> { { 12, 4 }, { 12, 4 }, { 12 }, { 12 } }) {
            cell.push_back(graph.weight(*TensorData::from_values<float>(noise(count_of(shape), ++seed, 0.7F), shape)));
        }
        const auto state = graph.state({ 0, 1, 4 }, InferenceGraph::StateUse::Fresh);
        graph.output(graph.add(nn::Gru { .hidden = 4 }, { in }, cell, { state }));
        graph.output(graph.add(nn::Recall {}, {}, {}, { state }));
        EXPECT_THROW(std::ignore = graph.state({ 0, 0, 1, 4 }), std::invalid_argument) << "rows are all that may come and go in a state that is carried";

        InferenceExecutionContext context(graph, {});
        const auto all = noise(40 * 20, 90);
        std::vector<std::vector<float>> alone;
        for (const uint64_t sequences : { uint64_t { 40 }, uint64_t { 1 }, uint64_t { 7 }, uint64_t { 40 } }) {
            const auto some = std::span(all).first(sequences * 20);
            context.set(in, { sequences, 5, 4 }, some);
            context.record();
            const auto steps = context.read(graph.outputs()[0]);
            const auto last = context.read(graph.outputs()[1]);
            ASSERT_EQ(steps.size(), sequences * 20);
            ASSERT_EQ(last.size(), sequences * 4);
            if (alone.empty()) {
                alone = { steps, last };
            }
            EXPECT_TRUE(std::ranges::equal(steps, std::span(alone[0]).first(steps.size())));
            EXPECT_TRUE(std::ranges::equal(last, std::span(alone[1]).first(last.size())));
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, WhereTheLargestSoFarLiesIsTheLastOfEqualOnes)
    {
        using Portal::Graphics::KernelOp;
        for (const size_t count : { 5, 256, 700, 3000 }) {
            auto values = noise(count * 2, 6, 9.0F);
            std::ranges::for_each(values, [](float& value) { value = std::round(value); });
            for (const auto op : { KernelOp::Max, KernelOp::Min }) {
                std::vector<float> want(values.size());
                for (size_t i = 0; i < values.size(); ++i) {
                    const size_t before = i < 2 ? i : static_cast<size_t>(want[i - 2]) * 2 + i % 2;
                    const bool over = op == KernelOp::Max ? values[i] >= values[before] : values[i] <= values[before];
                    want[i] = over ? static_cast<float>(i / 2) : want[i - 2];
                }
                ASSERT_EQ(run_one(nn::Scan { .axis = 0, .op = op, .places = true }, { { { count, 2 }, values } }), want) << count;
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, AComplexTransformOfAnyLengthAgreesWithItsSumsAndComesBack)
    {
        for (const uint32_t points : { 1U, 2U, 7U, 64U, 300U, 513U, 2048U, 3001U, 4096U }) {
            SCOPED_TRACE(points);
            const auto values = noise(size_t { 4 } * points, points);
            std::vector<double> want(values.size());
            for (size_t line = 0; line < 2; ++line) {
                for (size_t k = 0; k < points; ++k) {
                    std::complex<double> sum {};
                    for (size_t t = 0; t < points; ++t) {
                        const size_t at = 2 * (t * 2 + line);
                        sum += std::complex<double>(values[at], values[at + 1]) * std::polar(1.0, -2.0 * std::numbers::pi * static_cast<double>(k * t % points) / points);
                    }
                    want[2 * (k * 2 + line)] = sum.real();
                    want[2 * (k * 2 + line) + 1] = sum.imag();
                }
            }
            const Shape shape { points, 2, 2 };
            const auto bins = run_one(nn::Fourier { .axis = 0, .complex = true }, { { shape, values } });
            ASSERT_NO_FATAL_FAILURE(expect_near(bins, want, 2.0e-6 * std::sqrt(points) + 2.0e-7));
            ASSERT_NO_FATAL_FAILURE(expect_near(run_one(nn::Fourier { .axis = 0, .inverse = true, .complex = true }, { { shape, bins } }),
                std::vector<double>(values.begin(), values.end()), 2.0e-6));
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, OneGraphFeedsAnotherOnTheDeviceInOneSubmission)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 0 }));
        const auto out = graph.add(nn::Map { .scale = 3.0F, .shift = 1.0F }, { in });
        graph.output(out);
        auto recording = std::make_shared<GpuDispatchRecorder>(true);
        InferenceExecutionContext first(graph, TensorSet {}, recording);
        InferenceExecutionContext second(graph, TensorSet {}, recording);
        first.set(in, { 100 }, std::vector<float>(100, 1.0F));
        first.record();
        second.set(in, { 100 }, first.tensor(out)->device_address());
        second.record();
        second.submit();
        EXPECT_TRUE(second.busy());
        EXPECT_THROW(second.record(), std::logic_error);
        EXPECT_THROW(second.submit(), std::logic_error);
        while (!second.ready()) {
            std::this_thread::yield();
        }
        EXPECT_TRUE(second.take());
        EXPECT_FALSE(second.take());
        EXPECT_FALSE(second.slot(in));
        EXPECT_EQ(second.read(out), std::vector<float>(100, 13.0F));
    }

    /** One input of any length, scaled and shifted. */
    struct Line {
        InferenceGraph graph;
        InferenceGraph::Value in;
        InferenceGraph::Value out;

        explicit Line(float scale = 2.0F, float shift = 1.0F)
            : in(graph.input(floats({ 0 })))
            , out(graph.add(nn::Map { .scale = scale, .shift = shift }, { in }))
        {
            graph.output(out);
        }
    };

    std::vector<float> values_of(const Tensor& tensor)
    {
        return tensor->get_data().template to_vector<float>().value_or(std::vector<float> {});
    }

    TYPED_TEST(InferenceExecutionContextTest, AResultKeepsItsValuesOverLaterRunsAndOverItsContext)
    {
        const Line line;
        std::vector<Tensor> kept;
        {
            InferenceExecutionContext context(line.graph, TensorSet {});
            for (size_t run = 0; run < 5; ++run) {
                context.set(line.in, { 50 + run * 300 }, std::vector<float>(50 + run * 300, static_cast<float>(run)));
                context.record();
                kept.push_back(context.tensor(line.out));
                EXPECT_EQ(context.tensor(line.out)->device_address(), kept.back()->device_address());
            }
            EXPECT_EQ(values_of(kept[1]), std::vector<float>(350, 3.0F));
        }
        for (size_t run = 0; run < kept.size(); ++run) {
            EXPECT_EQ(values_of(kept[run]), std::vector<float>(50 + run * 300, 2.0F * static_cast<float>(run) + 1.0F)) << "run " << run;
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, ResultsThatAreLetGoTakeNoMoreMemoryAndASlotStaysWhereItIs)
    {
        const Line line;
        InferenceExecutionContext context(line.graph, TensorSet {});
        const auto run = [&](float value) {
            context.set(line.in, { 64 }, std::vector<float>(64, value));
            context.record();
        };
        run(0.0F);
        const auto plotted = context.slot(line.out);
        const auto hold = plotted.hold();
        const uint64_t place = plotted.address();
        for (int i = 1; i < 6; ++i) {
            run(static_cast<float>(i));
            EXPECT_EQ(context.slot(line.out).address(), place);
        }
        EXPECT_EQ(context.read(line.out), std::vector<float>(64, 11.0F));

        std::set<uint64_t> places;
        Tensor latest;
        for (int i = 0; i < 40; ++i) {
            run(static_cast<float>(i));
            latest = context.tensor(line.out);
            places.insert(latest->device_address());
            ASSERT_EQ(values_of(latest), std::vector<float>(64, 2.0F * static_cast<float>(i) + 1.0F));
        }
        EXPECT_LE(places.size(), 3U);
    }

    /** Feed a context, run it, and take what it gives. */
    template <typename Values>
    Tensor pass_on(InferenceExecutionContext& context, const Line& line, const Values& values, uint64_t count)
    {
        context.set(line.in, { count }, values);
        context.record();
        return context.tensor(line.out);
    }

    TYPED_TEST(InferenceExecutionContextTest, AChainIsOneSubmissionUnlessEachContextIsGivenARecordingOfItsOwn)
    {
        enum class Recordings : uint8_t { None,
            One,
            Each };
        const Line line;
        const auto values = noise(500, 4);
        for (const auto given : { Recordings::None, Recordings::One, Recordings::Each }) {
            const auto one = given == Recordings::One ? std::make_shared<GpuDispatchRecorder>(true) : nullptr;
            const auto next = [&] { return given == Recordings::Each ? std::make_shared<GpuDispatchRecorder>(true) : one; };
            InferenceExecutionContext first(line.graph, TensorSet {}, next());
            InferenceExecutionContext second(line.graph, TensorSet {}, next());
            InferenceExecutionContext third(line.graph, TensorSet {}, next());

            for (int run = 0; run < 3; ++run) {
                const uint64_t before = submissions_on(*this->backend());
                const auto last = pass_on(third, line, pass_on(second, line, pass_on(first, line, values, 500), 500), 500);
                const auto got = values_of(last);
                EXPECT_EQ(submissions_on(*this->backend()) - before, given == Recordings::Each ? 3U : 1U) << "run " << run;
                ASSERT_EQ(got.size(), values.size());
                for (size_t i = 0; i < got.size(); ++i) {
                    ASSERT_NEAR(got[i], 8.0F * values[i] + 7.0F, 1.0e-5F);
                }
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, ARecordingTheCallerGaveIsJoinedByNobodyAndOneOfItsOwnIsNotLeft)
    {
        const Line line;
        const std::vector<float> values(64, 1.0F);
        const auto mine = std::make_shared<GpuDispatchRecorder>(true);
        InferenceExecutionContext given(line.graph, TensorSet {}, mine);
        InferenceExecutionContext free(line.graph, TensorSet {});

        pass_on(free, line, pass_on(given, line, values, 64), 64);
        EXPECT_FALSE(mine->is_open()) << "the work before it is submitted";
        uint64_t before = submissions_on(*this->backend());
        mine->wait();
        EXPECT_EQ(submissions_on(*this->backend()), before) << "the second run was put on the caller's recording";
        EXPECT_EQ(free.read(line.out), std::vector<float>(64, 7.0F));

        InferenceExecutionContext source(line.graph, TensorSet {});
        const auto made = pass_on(source, line, values, 64);
        before = submissions_on(*this->backend());
        pass_on(given, line, made, 64);
        EXPECT_EQ(submissions_on(*this->backend()), before + 1) << "the work before it starts at once";
        EXPECT_TRUE(mine->is_open());
        EXPECT_EQ(given.read(line.out), std::vector<float>(64, 7.0F));
    }

    TYPED_TEST(InferenceExecutionContextTest, InputsFromSeveralRecordingsAllArriveWhicheverIsJoined)
    {
        InferenceGraph graph;
        const auto a = graph.input(floats({ 0 }));
        const auto b = graph.input(floats({ 0 }));
        const auto out = graph.add(nn::Combine { .op = nn::Arithmetic::Subtract }, { a, b });
        graph.output(out);
        const Line line;
        InferenceExecutionContext left(line.graph, TensorSet {});
        InferenceExecutionContext right(line.graph, TensorSet {});
        InferenceExecutionContext both(graph, TensorSet {});
        for (int run = 1; run < 8; ++run) {
            const uint64_t count = 40U * static_cast<uint64_t>(run % 3 + 1);
            const auto value = static_cast<float>(run);
            const auto from_left = pass_on(left, line, std::vector<float>(count, value), count);
            const auto from_right = pass_on(right, line, std::vector<float>(count, 10.0F * value), count);
            both.set(run % 2 == 0 ? a : b, { count }, run % 2 == 0 ? from_left : from_right);
            if (run % 4 == 3) {
                both.set(a, { count }, std::vector<float>(count, 0.5F));
            } else {
                both.set(run % 2 == 0 ? b : a, { count }, run % 2 == 0 ? from_right : from_left);
            }
            both.record();
            const float first = run % 4 == 3 ? 0.5F : 2.0F * value + 1.0F;
            EXPECT_EQ(both.read(out), std::vector<float>(count, first - (20.0F * value + 1.0F))) << "run " << run;
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, MovingBetweenRecordingsKeepsEveryResultAndFreesNothingInUse)
    {
        LogCapture::install();
        LogCapture::clear();
        const Line line;
        std::array<std::unique_ptr<InferenceExecutionContext>, 3> sources;
        for (auto& source : sources) {
            source = std::make_unique<InferenceExecutionContext>(line.graph, TensorSet {});
        }
        auto reader = std::make_unique<InferenceExecutionContext>(line.graph, TensorSet {});
        std::vector<std::pair<Tensor, std::vector<float>>> kept;
        for (size_t run = 0; run < 60; ++run) {
            const uint64_t count = 100 + (run * 7919) % 5000;
            const auto value = static_cast<float>(run);
            auto result = pass_on(*reader, line, pass_on(*sources[run % 3], line, std::vector<float>(count, value), count), count);
            if (run % 4 == 0) {
                kept.emplace_back(std::move(result), std::vector<float>(count, 4.0F * value + 3.0F));
            }
            if (run % 11 == 0) {
                EXPECT_EQ(reader->read(line.out), std::vector<float>(count, 4.0F * value + 3.0F)) << "run " << run;
            }
            if (run % 17 == 16) {
                sources[run % 3] = std::make_unique<InferenceExecutionContext>(line.graph, TensorSet {});
            }
        }
        reader.reset();
        for (auto& source : sources) {
            source.reset();
        }
        for (const auto& [tensor, want] : kept) {
            EXPECT_EQ(values_of(tensor), want);
        }
        kept.clear();
        flush_retired_resources();
        expect_no_validation_messages();
    }

    TYPED_TEST(InferenceExecutionContextTest, AContextMayGoWhileItsWorkWaitsOnTheRecordingOfAnother)
    {
        LogCapture::install();
        LogCapture::clear();
        const Line line;
        auto source = std::make_unique<InferenceExecutionContext>(line.graph, TensorSet {});
        Tensor last;
        {
            InferenceExecutionContext reader(line.graph, TensorSet {});
            last = pass_on(reader, line, pass_on(*source, line, std::vector<float>(300, 2.0F), 300), 300);
        }
        EXPECT_EQ(pass_on(*source, line, std::vector<float>(300, 5.0F), 300)->get_total_elements(), 300U);
        EXPECT_EQ(source->read(line.out), std::vector<float>(300, 11.0F));

        InferenceExecutionContext after(line.graph, TensorSet {});
        const auto behind = pass_on(after, line, pass_on(*source, line, std::vector<float>(300, 1.0F), 300), 300);
        source.reset();
        EXPECT_EQ(values_of(behind), std::vector<float>(300, 7.0F));
        EXPECT_EQ(values_of(pass_on(after, line, std::vector<float>(20, 0.0F), 20)), std::vector<float>(20, 1.0F));
        EXPECT_EQ(values_of(last), std::vector<float>(300, 11.0F));
        expect_no_validation_messages();
    }

    TYPED_TEST(InferenceExecutionContextTest, StateAndAnOutstandingRunSurviveAMove)
    {
        const Line line;
        InferenceExecutionContext source(line.graph, TensorSet {});
        InferenceExecutionContext reader(line.graph, TensorSet {});
        pass_on(reader, line, std::vector<float>(50, 1.0F), 50);
        const auto submitted = reader.tensor(line.out);
        reader.submit();
        EXPECT_TRUE(reader.busy());
        reader.set(line.in, { 50 }, pass_on(source, line, std::vector<float>(50, 4.0F), 50));
        EXPECT_THROW(reader.record(), std::logic_error);
        reader.discard();
        EXPECT_TRUE(reader.ready());
        EXPECT_EQ(values_of(submitted), std::vector<float>(50, 3.0F));
        reader.record();
        reader.submit();
        reader.discard();
        EXPECT_EQ(reader.read(line.out), std::vector<float>(50, 19.0F));
    }

    TYPED_TEST(InferenceExecutionContextTest, WhatIsAskedForStaysPutAndMayHaveOtherWorkBesideIt)
    {
        const Line line;
        const std::vector<float> values(64, 1.0F);
        InferenceExecutionContext source(line.graph, TensorSet {});
        InferenceExecutionContext reader(line.graph, TensorSet {});
        const auto joined = pass_on(reader, line, pass_on(source, line, values, 64), 64);

        const auto asked = reader.recording();
        EXPECT_EQ(reader.recording(), asked);
        EXPECT_EQ(values_of(joined), std::vector<float>(64, 7.0F));
        pass_on(reader, line, pass_on(source, line, values, 64), 64);
        EXPECT_EQ(reader.recording(), asked) << "it left the recording the caller holds";

        static_cast<void>(asked->command());
        InferenceExecutionContext other(line.graph, TensorSet {});
        EXPECT_EQ(values_of(pass_on(other, line, reader.tensor(line.out), 64)), std::vector<float>(64, 15.0F));
        EXPECT_TRUE(asked->is_open()) << "another context closed a command buffer that the caller records into";
        asked->wait();

        InferenceExecutionContext drawn(line.graph, TensorSet {});
        pass_on(drawn, line, values, 64);
        const auto slot = drawn.slot(line.out);
        const auto read = slot.reader();
        for (int run = 1; run < 5; ++run) {
            pass_on(drawn, line, pass_on(source, line, std::vector<float>(64, static_cast<float>(run)), 64), 64);
            std::vector<float> got(64);
            const auto now = drawn.slot(line.out);
            EXPECT_TRUE(now.reader()(std::as_writable_bytes(std::span(got))));
            EXPECT_EQ(got, std::vector<float>(64, 4.0F * static_cast<float>(run) + 3.0F));
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, ARecordingMayBeSharedAtAnyTimeAndGivenUpAgain)
    {
        const Line line;
        const std::vector<float> values(64, 1.0F);
        InferenceExecutionContext source(line.graph, TensorSet {});
        InferenceExecutionContext reader(line.graph, TensorSet {});
        const auto first = pass_on(reader, line, pass_on(source, line, values, 64), 64);

        EXPECT_THROW(reader.share_recording(std::make_shared<GpuDispatchRecorder>(false)), std::invalid_argument);
        reader.record();
        EXPECT_EQ(reader.read(line.out), std::vector<float>(64, 7.0F)) << "a refused recording changed something";

        const auto mine = std::make_shared<GpuDispatchRecorder>(true);
        reader.share_recording(mine);
        EXPECT_EQ(reader.recording(), mine);
        reader.record();
        EXPECT_TRUE(mine->is_open());
        EXPECT_EQ(reader.read(line.out), std::vector<float>(64, 7.0F));

        reader.share_recording(nullptr);
        const uint64_t before = submissions_on(*this->backend());
        const auto again = pass_on(reader, line, pass_on(source, line, values, 64), 64);
        EXPECT_EQ(values_of(again), std::vector<float>(64, 7.0F));
        EXPECT_EQ(submissions_on(*this->backend()), before + 1);
        EXPECT_EQ(values_of(first), std::vector<float>(64, 7.0F));
    }

    TYPED_TEST(InferenceExecutionContextTest, ThreadsThatChainOntoOneSourceAllReadWhatItGaveThem)
    {
        constexpr size_t k_threads = 6;
        constexpr int k_runs = 40;
        LogCapture::install();
        LogCapture::clear();
        const Line line;
        std::array<Memory::Intake<std::pair<Tensor, float>>, k_threads> handed;
        std::atomic<size_t> read { 0 };
        std::atomic<size_t> wrong { 0 };
        run_threads_together(k_threads + 1, [&](size_t thread) {
            if (thread == k_threads) {
                InferenceExecutionContext source(line.graph, TensorSet {});
                for (int run = 0; run < k_runs; ++run) {
                    const uint64_t count = 64U + 32U * static_cast<uint64_t>(run % 5);
                    const auto made = pass_on(source, line, std::vector<float>(count, static_cast<float>(run)), count);
                    for (auto& to : handed) {
                        to.push({ made, 2.0F * static_cast<float>(run) + 1.0F });
                    }
                }
                return;
            }
            InferenceExecutionContext near(line.graph, TensorSet {});
            InferenceExecutionContext far(line.graph, TensorSet {});
            int taken = 0;
            while (taken < k_runs && !::testing::Test::HasFatalFailure()) {
                handed[thread].drain([&](const std::vector<std::pair<Tensor, float>>& batch) {
                    for (const auto& [made, value] : batch) {
                        const uint64_t count = made->get_total_elements();
                        const auto result = pass_on(far, line, pass_on(near, line, made, count), count);
                        if (taken++ % 3 != 0) {
                            wrong += values_of(result) != std::vector<float>(count, 4.0F * value + 3.0F) ? 1 : 0;
                            ++read;
                        }
                    }
                });
                std::this_thread::yield();
            }
        });
        flush_retired_resources();
        EXPECT_EQ(wrong.load(), 0U);
        EXPECT_EQ(read.load(), k_threads * 26U);
        expect_no_validation_messages();
    }

    TYPED_TEST(InferenceExecutionContextTest, AWeightOfOneContextServesAnotherInWholeOrInPartAndOutlivesIt)
    {
        const auto values = noise(12, 8);
        InferenceGraph owner;
        const auto from = owner.input(floats({ 4, 0 }));
        const auto taps = owner.weight(*TensorData::from_values<float>(values, { 3, 4 }));
        const auto owned = owner.add(nn::Linear { .in = 4, .out = 3 }, { from }, { taps });
        owner.output(owned);

        InferenceGraph borrower;
        const auto in = borrower.input(floats({ 4, 0 }));
        InferenceGraph::Value whole {};
        InferenceGraph::Value last_row {};
        const auto x = noise(20, 9);
        std::vector<float> want;
        {
            InferenceExecutionContext context(owner, TensorSet {});
            EXPECT_EQ(std::get<std::shared_ptr<const TensorData>>(context.graph().weights()[0].from), nullptr) << "the host still holds what was uploaded";
            context.set(from, { 4, 5 }, x);
            context.record();
            want = context.read(owned);

            const auto held = context.weight(taps);
            EXPECT_EQ(values_of(held), values);
            EXPECT_EQ(held->spec().shape, (Shape { 3, 4 }));
            EXPECT_THROW(static_cast<void>(context.weight({ 1 })), std::invalid_argument);
            const auto borrowed = borrower.weight(held);
            whole = borrower.add(nn::Linear { .in = 4, .out = 3 }, { in }, { borrowed });
            last_row = borrower.add(nn::Linear { .in = 4, .out = 1 }, { in }, { borrower.part(borrowed, 8, { 1, 4 }) });
            borrower.output(whole);
            borrower.output(last_row);
        }
        flush_retired_resources();
        InferenceExecutionContext context(borrower, TensorSet {});
        context.set(in, { 4, 5 }, x);
        context.record();
        EXPECT_EQ(context.read(whole), want);
        EXPECT_EQ(context.read(last_row), std::vector<float>(want.begin() + 10, want.end()));
        InferenceExecutionContext again(context.graph(), TensorSet {});
        EXPECT_EQ(again.weight({ 0 })->device_address(), context.weight({ 0 })->device_address()) << "a shared weight was copied";

        EXPECT_THROW(borrower.weight(std::make_shared<TensorContainer>(*TensorData::from_values<float>(values, { 3, 4 }))), std::invalid_argument);
        EXPECT_THROW(borrower.weight(Tensor {}), std::invalid_argument);
    }

    TYPED_TEST(InferenceExecutionContextTest, AGraphThatLetItsValuesGoIsRefusedAndOneThatSharesThemIsNot)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 2, 0 }));
        graph.output(graph.add(nn::Linear { .in = 2, .out = 1 }, { in }, { graph.weight(*TensorData::from_values<float>(std::vector<float> { 2.0F, 3.0F }, { 1, 2 })) }));
        const InferenceGraph shares = graph;
        const InferenceExecutionContext first(graph, TensorSet {});
        EXPECT_THROW(InferenceExecutionContext(first.graph(), TensorSet {}), std::invalid_argument);
        graph.release_values();
        EXPECT_THROW(InferenceExecutionContext(graph, TensorSet {}), std::invalid_argument);
        InferenceExecutionContext second(shares, TensorSet {});
        EXPECT_EQ(second.run(std::vector<float> { 1.0F, 1.0F }), std::vector<float> { 5.0F });
    }

    TYPED_TEST(InferenceExecutionContextTest, OtherWorkMayWriteAnInputInPlaceAndReadAResultOnAnotherRecording)
    {
        const Line line;
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        InferenceExecutionContext context(line.graph, TensorSet {}, recording);
        EXPECT_THROW(static_cast<void>(context.input_slot(line.in, { 0 })), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(context.input_slot(line.out, { 4 })), std::invalid_argument);

        Yantra::GpuResourceManager writer;
        writer.set_recording(recording);
        for (const uint64_t count : { uint64_t { 32 }, uint64_t { 700 }, uint64_t { 9 } }) {
            writer.import_shared(0, 0, context.input_slot(line.in, { count }), Yantra::GpuBufferBinding::ElementType::FLOAT32);
            const std::vector<float> values(count, static_cast<float>(count));
            writer.upload_shared_raw(0, 0, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
            context.record();
            EXPECT_EQ(context.read(line.out), std::vector<float>(count, 2.0F * static_cast<float>(count) + 1.0F));
        }

        const auto slot = context.slot(line.out);
        EXPECT_TRUE(slot.handle().buffer);
        EXPECT_GE(slot.handle().size_bytes, 700U * sizeof(float));
        GpuDispatchRecorder graphics(false);
        context.hand_over(line.out, graphics);
        EXPECT_FALSE(recording->is_open());
        EXPECT_TRUE(graphics.is_open());
        graphics.wait();
        EXPECT_EQ(context.read(line.out).front(), 19.0F);
        InferenceExecutionContext fresh(line.graph, TensorSet {});
        EXPECT_THROW(fresh.hand_over(line.out, graphics), std::invalid_argument);
    }

    TYPED_TEST(InferenceExecutionContextTest, AnInputMayBeLetGoOfRightAfterTheRunThatReadsItIsRecorded)
    {
        const Line line;
        InferenceExecutionContext reader(line.graph, TensorSet {});
        {
            InferenceExecutionContext writer(line.graph, TensorSet {});
            writer.set(line.in, { 200 }, std::vector<float>(200, 3.0F));
            writer.record();
            reader.set(line.in, { 200 }, writer.tensor(line.out));
            reader.record();
            for (int i = 0; i < 4; ++i) {
                writer.set(line.in, { 200 }, std::vector<float>(200, -50.0F));
                writer.record();
                EXPECT_EQ(writer.read(line.out).front(), -99.0F);
            }
        }
        EXPECT_EQ(reader.read(line.out), std::vector<float>(200, 15.0F));
        reader.record();
        EXPECT_EQ(reader.read(line.out), std::vector<float>(200, 15.0F)) << "an input stays until it is set again";
    }

    TYPED_TEST(InferenceExecutionContextTest, AnOutputMayBeTheInputOfTheNextRun)
    {
        const Line line(0.5F, 1.0F);
        InferenceExecutionContext context(line.graph, TensorSet {});
        context.set(line.in, { 30 }, std::vector<float>(30, 10.0F));
        float want = 10.0F;
        for (int i = 0; i < 12; ++i) {
            context.record();
            want = 0.5F * want + 1.0F;
            context.set(line.in, { 30 }, context.tensor(line.out));
        }
        context.record();
        EXPECT_EQ(context.read(line.out), std::vector<float>(30, 0.5F * want + 1.0F));
    }

    TYPED_TEST(InferenceExecutionContextTest, AskingWhetherAResultIsReadyComesToAnEndAndReadsNothing)
    {
        const Line line;
        InferenceExecutionContext context(line.graph, TensorSet {});
        context.set(line.in, { 1000 }, std::vector<float>(1000, 1.0F));
        context.record();
        const auto polled = context.tensor(line.out);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!polled->is_ready() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        EXPECT_TRUE(polled->is_ready());
        EXPECT_TRUE(polled->wait());
        EXPECT_TRUE(polled->is_held());
        EXPECT_EQ(values_of(polled), std::vector<float>(1000, 3.0F));
    }

    TYPED_TEST(InferenceExecutionContextTest, ATensorThatCannotBeReadInPlaceGoesThroughTheHost)
    {
        const Line line;
        InferenceExecutionContext graphics(line.graph, TensorSet {}, std::make_shared<GpuDispatchRecorder>(false));
        InferenceExecutionContext compute(line.graph, TensorSet {});
        graphics.set(line.in, { 20 }, std::vector<float>(20, 1.0F));
        graphics.record();
        compute.set(line.in, { 20 }, graphics.tensor(line.out));
        compute.record();
        EXPECT_EQ(compute.read(line.out), std::vector<float>(20, 7.0F));

        const auto whole = std::make_shared<TensorContainer>(*TensorData::from_values<int64_t>(std::vector<int64_t>(6, 4), { 2, 3 }));
        compute.set(line.in, { 6 }, whole);
        compute.record();
        EXPECT_EQ(compute.read(line.out), std::vector<float>(6, 9.0F));
        EXPECT_THROW(compute.set(line.in, { 7 }, whole), std::invalid_argument);
        EXPECT_THROW(compute.set(line.in, { 7 }, Tensor {}), std::invalid_argument);
        compute.record();
        EXPECT_EQ(compute.read(line.out), std::vector<float>(6, 9.0F));
    }

    TYPED_TEST(InferenceExecutionContextTest, ARunThatFailsHalfRecordedLeavesTheResultsBeforeItAndRunsAgain)
    {
        bool broken = false;
        InferenceGraph graph;
        const auto in = graph.input(floats({ 0 }));
        const auto middle = graph.add(nn::Map { .scale = 2.0F }, { in });
        const InferenceGraph::Custom sometimes {
            .shape = [](std::span<const TensorSpec> inputs) -> std::expected<TensorSpec, std::string> { return inputs[0]; },
            .stages = [&broken](const InferenceGraph::CustomCall& call) {
                auto stage = nn::map_stage(call.input_addresses[0], call.result_address, 1,
                    static_cast<uint32_t>(call.result.shape[0]), static_cast<uint32_t>(call.result.shape[0]), static_cast<uint32_t>(call.result.shape[0]));
                if (broken) {
                    stage.stage_fn = [](Yantra::GpuDispatchCore&) { throw std::runtime_error("broken"); };
                }
                return std::vector { stage };
            },
        };
        const auto out = graph.add(sometimes, { middle });
        graph.output(out);
        InferenceExecutionContext context(graph, TensorSet {});
        context.set(in, { 10 }, std::vector<float>(10, 1.0F));
        context.record();
        const auto before = context.tensor(out);

        broken = true;
        context.set(in, { 10 }, std::vector<float>(10, 5.0F));
        EXPECT_THROW(context.record(), std::runtime_error);
        EXPECT_EQ(values_of(before), std::vector<float>(10, 2.0F));
        broken = false;
        context.record();
        EXPECT_EQ(context.read(out), std::vector<float>(10, 10.0F));
    }

    TYPED_TEST(InferenceExecutionContextTest, ContextsOnSeveralThreadsShareARecordingAndOthersReadWhatTheyGive)
    {
        constexpr size_t k_threads = 6;
        constexpr int k_runs = 40;
        const Line line;
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        std::vector<std::unique_ptr<InferenceExecutionContext>> contexts;
        for (size_t i = 0; i < k_threads; ++i) {
            contexts.push_back(std::make_unique<InferenceExecutionContext>(line.graph, TensorSet {}, recording));
        }
        std::array<Memory::Intake<std::pair<Tensor, float>>, k_threads> handed;
        std::atomic<size_t> read { 0 };
        std::atomic<size_t> wrong { 0 };
        const auto check = [&](const std::pair<Tensor, float>& result) {
            if (values_of(result.first) != std::vector<float>(128, result.second)) {
                ++wrong;
            }
            ++read;
        };

        run_threads_together(k_threads, [&](size_t thread) {
            auto& context = *contexts[thread];
            const size_t reader = (thread + 1) % k_threads;
            for (int run = 0; run < k_runs; ++run) {
                const auto value = static_cast<float>(thread * 1000 + run);
                context.set(line.in, { 128 }, std::vector<float>(128, value));
                context.record();
                handed[reader].push({ context.tensor(line.out), 2.0F * value + 1.0F });
                handed[thread].drain([&](const std::vector<std::pair<Tensor, float>>& batch) { std::ranges::for_each(batch, check); });
            }
        });
        for (auto& left : handed) {
            left.drain([&](const std::vector<std::pair<Tensor, float>>& batch) { std::ranges::for_each(batch, check); });
        }
        EXPECT_EQ(wrong.load(), 0U);
        EXPECT_EQ(read.load(), k_threads * k_runs);
    }

    TYPED_TEST(InferenceExecutionContextTest, AGraphIsAnOperationWhoseResultOutlivesTheNextRun)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 2, 0 }));
        graph.output(graph.add(nn::Reduce { .axis = 0 }, { in }));
        auto operation = std::make_shared<GpuTransformer<Tensor>>(std::make_shared<InferenceExecutionContext>(graph, TensorSet {}));
        Yantra::ComputationPipeline<Tensor> pipeline;
        pipeline.add_operation(operation, "model");

        const auto run = [&](const std::vector<double>& values) {
            const uint64_t columns = values.size() / 2;
            const Datum<Tensor> input(std::make_shared<TensorContainer>(*TensorData::from_values<double>(values, { 2, columns })));
            return pipeline.process(input);
        };
        const auto first = run({ 1, 2, 3, 10, 20, 30 });
        const auto second = run({ 5, 5 });
        ASSERT_TRUE(first.data && second.data);
        EXPECT_EQ(first.data->get_data().spec().shape, (Shape { 3 }));
        EXPECT_EQ(*first.data->get_data().template to_vector<float>(), (std::vector<float> { 11, 22, 33 }));
        EXPECT_EQ(*second.data->get_data().template to_vector<float>(), (std::vector<float> { 10 }));
    }

    TYPED_TEST(InferenceExecutionContextTest, AMatrixRunsAGraphByNameAndInAChain)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 0 }));
        graph.output(graph.add(nn::Map { .scale = 2.0F, .shift = 1.0F }, { in }));
        auto matrix = Yantra::ComputeMatrix::create();
        ASSERT_TRUE(matrix->add_operation("model", std::make_shared<GpuTransformer<Tensor>>(std::make_shared<InferenceExecutionContext>(graph, TensorSet {}))));

        const Datum<Tensor> input(std::make_shared<TensorContainer>(*TensorData::from_values<float>(std::vector<float> { 1, 2, 3 })));
        const auto once = matrix->template execute_named<GpuTransformer<Tensor>, Tensor, Tensor>("model", input);
        ASSERT_TRUE(once && once->data);
        EXPECT_EQ(*once->data->get_data().template to_vector<float>(), (std::vector<float> { 3, 5, 7 }));

        const Tensor twice = matrix->with(input).template then<GpuTransformer<Tensor>>("model").template then<GpuTransformer<Tensor>>("model").get();
        ASSERT_NE(twice, nullptr);
        EXPECT_EQ(*twice->get_data().template to_vector<float>(), (std::vector<float> { 7, 11, 15 }));
    }

    /** Sound into frames whose ends are padded inside the model, as an exported one pads them, and three values that grow differently. */
    struct Padded {
        InferenceGraph graph;
        Checkpoint weights;
        InferenceGraph::Value audio = graph.input(floats({ 1, 0 }));

        Padded()
        {
            const auto frames = graph.add(nn::Conv1d { .c_in = 1, .c_out = 6, .kernel = 16, .stride = 4, .pad = 6, .activation = nn::Activation::Relu },
                { graph.add(nn::Reshape { { 1, 1, 0 } }, { audio }) }, { weights.add(graph, { 6, 1, 16 }), weights.add(graph, { 6 }) });
            const auto wide = graph.add(nn::Conv1d { .c_in = 6, .c_out = 4, .kernel = 3, .pad = 1 }, { frames }, { weights.add(graph, { 4, 6, 3 }), weights.add(graph, { 4 }) });
            const auto across = graph.add(nn::Reshape { { 4, 0 } }, { wide });
            graph.output(graph.add(nn::Map { .scale = 2.0F }, { across }));
            graph.output(graph.add(nn::Reshape { { 0 } }, { graph.add(nn::Permute { { 1, 0 } }, { across }) }));
            graph.keep(graph.add(nn::Permute { { 1, 0 } }, { graph.add(nn::Reshape { { 6, 0 } }, { frames }) }));
        }
    };

    /** What a run of Padded gives, each value with its results first. */
    std::array<std::vector<float>, 3> read_padded(InferenceExecutionContext& context)
    {
        const auto across = context.read(context.graph().outputs()[0]);
        std::vector<float> turned(across.size());
        const size_t count = across.size() / 4;
        for (size_t i = 0; i < across.size(); ++i) {
            turned[i % count * 4 + i / count] = across[i];
        }
        return { turned, context.read(context.graph().outputs()[1]), context.read(context.graph().kept()[0]) };
    }

    std::vector<double> widened(const std::vector<float>& values) { return { values.begin(), values.end() }; }

    TYPED_TEST(InferenceExecutionContextTest, AStreamCutAnywhereGivesWhatOneRunOverAllOfItGives)
    {
        const Padded model;
        InferenceExecutionContext whole(model.graph, model.weights.set);
        auto graph = model.graph;
        graph.stream(model.audio, { .hop_size = 4, .after = 4, .context = 3, .max_results = 9 });
        InferenceExecutionContext stream(graph, model.weights.set);

        std::mt19937 engine(5);
        for (const size_t samples : { 4, 7, 12, 29, 30, 31, 200, 1003, 1003 }) {
            SCOPED_TRACE(samples);
            const auto signal = noise(samples, static_cast<uint32_t>(samples));
            whole.set(model.audio, { 1, samples }, signal);
            whole.record();
            const auto want = read_padded(whole);

            std::array<std::vector<float>, 3> got;
            size_t at = 0;
            uint64_t results = 0;
            while (at < samples) {
                const size_t part = std::min<size_t>(1 + engine() % 60, samples - at);
                const bool ends = at + part == samples;
                size_t count = stream.advance(std::span(signal).subspan(at, part), ends);
                for (; count > 0; count = stream.advance({})) {
                    ASSERT_LE(count, 9U);
                    results += count;
                    EXPECT_TRUE(stream.next_result() == results || (ends && stream.next_result() == 0));
                    stream.record();
                    const auto values = read_padded(stream);
                    ASSERT_EQ(values[0].size(), count * 4);
                    for (size_t i = 0; i < got.size(); ++i) {
                        got[i].insert(got[i].end(), values[i].begin(), values[i].end());
                    }
                }
                at += part;
            }
            EXPECT_EQ(results, samples / 4);
            EXPECT_EQ(stream.next_result(), 0U);
            for (size_t i = 0; i < got.size(); ++i) {
                SCOPED_TRACE(i);
                ASSERT_NO_FATAL_FAILURE(expect_near(got[i], widened(want[i]), 2.0e-6));
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, AResultOfAStreamComesOnceItsSamplesAreThereAndReadsSilencePastTheEnds)
    {
        struct Window {
            uint32_t hop, before, after, context;
        };
        for (const auto& [hop, before, after, context] : { Window { 3, 4, 3, 0 }, Window { 3, 4, 3, 2 }, Window { 5, 0, 2, 0 }, Window { 2, 0, 9, 1 }, Window { 4, 6, 0, 0 } }) {
            SCOPED_TRACE(std::format("{} {} {} {}", hop, before, after, context));
            InferenceGraph graph;
            Checkpoint weights;
            const auto audio = graph.input(floats({ 1, 1, 0 }));
            const uint32_t kernel = before + after;
            graph.output(graph.add(nn::Conv1d { .c_in = 1, .c_out = 1, .kernel = kernel, .stride = hop }, { audio }, { weights.add(graph, { 1, 1, kernel }) }));
            graph.stream(audio, { .hop_size = hop, .before = before, .after = after, .context = context });
            InferenceExecutionContext stream(graph, weights.set);
            const auto taps = weights.values(0);

            for (const size_t samples : { 1, 2, 40, 41, 42, 43 }) {
                const auto signal = noise(samples, 3);
                const auto host = [&](size_t result) {
                    double sum = 0.0;
                    for (size_t k = 0; k < kernel; ++k) {
                        const auto at = static_cast<int64_t>(result * hop + k) - before;
                        sum += at >= 0 && at < static_cast<int64_t>(samples) ? static_cast<double>(taps[k]) * signal[static_cast<size_t>(at)] : 0.0;
                    }
                    return sum;
                };
                size_t given = 0;
                const auto take = [&](size_t count) {
                    if (count == 0) {
                        return;
                    }
                    stream.record();
                    std::vector<double> want(count);
                    for (size_t i = 0; i < count; ++i) {
                        want[i] = host(given + i);
                    }
                    given += count;
                    ASSERT_NO_FATAL_FAILURE(expect_near(stream.read(stream.graph().outputs().front()), want, 2.0e-6));
                };
                const auto complete = [&](size_t heard, size_t ahead) {
                    return heard >= after + ahead * hop ? (heard - after - ahead * hop) / hop + 1 : 0;
                };
                for (size_t at = 0; at < samples; ++at) {
                    ASSERT_NO_FATAL_FAILURE(take(stream.advance(std::span(signal).subspan(at, 1))));
                    ASSERT_EQ(given, complete(at + 1, context)) << "after " << at + 1 << " samples";
                }
                ASSERT_NO_FATAL_FAILURE(take(stream.advance({}, true)));
                EXPECT_EQ(given, std::max({ samples / hop, complete(samples, 0), size_t { 1 } })) << samples;
            }
        }
    }

    TYPED_TEST(InferenceExecutionContextTest, AStreamCarriesStateOverItsPartsAndNoneIntoTheNext)
    {
        constexpr uint32_t hidden = 8;
        InferenceGraph graph;
        Checkpoint weights;
        const auto audio = graph.input(floats({ 0 }));
        const auto frames = graph.add(nn::Conv1d { .c_in = 1, .c_out = hidden, .kernel = 10, .stride = 4 },
            { graph.add(nn::Reshape { { 1, 1, 0 } }, { audio }) }, { weights.add(graph, { hidden, 1, 10 }) });
        std::vector<InferenceGraph::Weight> cell;
        for (const Shape& shape : { Shape { 32, 8 }, Shape { 32, 8 }, Shape { 32 }, Shape { 32 } }) {
            cell.push_back(weights.add(graph, shape));
        }
        graph.output(graph.add(nn::Lstm { .hidden = hidden }, { graph.add(nn::Permute { { 1, 0 } }, { graph.add(nn::Reshape { { hidden, 0 } }, { frames }) }) },
            cell, { graph.state({ 2, hidden }) }));
        graph.stream(audio, { .hop_size = 4, .before = 6, .after = 4 });
        InferenceExecutionContext stream(graph, weights.set);

        const auto signal = noise(400, 12);
        const auto run = [&](const std::vector<size_t>& parts, bool flush_tail) {
            std::vector<float> out;
            size_t at = 0;
            for (const size_t part : parts) {
                for (size_t count = stream.advance(std::span(signal).subspan(at, part), flush_tail && at + part == 400); count > 0; count = stream.advance({})) {
                    stream.record();
                    const auto values = stream.read(stream.graph().outputs().front());
                    out.insert(out.end(), values.begin(), values.end());
                }
                at += part;
            }
            return out;
        };
        const auto whole = run({ 400 }, true);
        EXPECT_EQ(whole.size(), 100U * hidden);
        EXPECT_EQ(run({ 1, 9, 130, 3, 257 }, true), whole) << "a stream after one that ended";
        static_cast<void>(run({ 50, 60 }, false));
        stream.reset_state();
        EXPECT_EQ(stream.next_result(), 0U);
        EXPECT_EQ(run({ 200, 200 }, true), whole) << "a stream after one that was left";
    }

    TYPED_TEST(InferenceExecutionContextTest, AnOperationOverAStreamGivesAnEmptyTensorUntilAResultIsComplete)
    {
        InferenceGraph graph;
        const auto audio = graph.input(floats({ 1, 16 }));
        graph.output(graph.add(nn::Reduce { .axis = 1 }, { audio }));
        graph.stream(audio, { .hop_size = 8, .before = 8, .after = 8 });
        auto context = std::make_shared<InferenceExecutionContext>(graph, TensorSet {});
        GpuTransformer<Tensor> operation(context);

        const auto give = [&](const std::vector<double>& samples) {
            const Datum<Tensor> input(std::make_shared<TensorContainer>(*TensorData::from_values<double>(samples, { 1, samples.size() })));
            return operation.apply_operation(input).data;
        };
        const auto early = give({ 1, 2, 3 });
        ASSERT_NE(early, nullptr);
        EXPECT_EQ(early->get_total_elements(), 0U);
        EXPECT_EQ(values_of(give({ 4, 5, 6, 7, 8, 9 })), (std::vector<float> { 36 }));
        EXPECT_EQ(values_of(give(std::vector<double>(15, 1.0))), (std::vector<float> { 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 7 }));
        const Datum<Tensor> none(early);
        EXPECT_EQ(values_of(operation.apply_operation(none).data), (std::vector<float> { 9 + 7 + 8 }));

        const Datum<Tensor> two(std::make_shared<TensorContainer>(*TensorData::from_values<double>(std::vector<double>(8, 1.0), { 2, 4 })));
        EXPECT_THROW(std::ignore = context->execute(two, ExecutionContext {}), std::invalid_argument);
    }

    TYPED_TEST(InferenceExecutionContextTest, AStreamIsGivenItsSamplesByAdvanceAloneAndEndsBeforeAnotherBegins)
    {
        const Padded model;
        InferenceExecutionContext plain(model.graph, model.weights.set);
        EXPECT_THROW(std::ignore = plain.advance(noise(8, 1)), std::logic_error);

        auto graph = model.graph;
        graph.stream(model.audio, { .hop_size = 4, .after = 4, .context = 3, .max_results = 2 });
        InferenceExecutionContext stream(graph, model.weights.set);
        EXPECT_THROW(stream.set(model.audio, { 1, 8 }, noise(8, 1)), std::invalid_argument);
        EXPECT_THROW(std::ignore = stream.input_slot(model.audio, { 1, 8 }), std::invalid_argument);
        EXPECT_THROW(stream.record(), std::logic_error);
        EXPECT_EQ(stream.advance({}, true), 0U) << "there is no stream to end";

        stream.prepare();
        EXPECT_TRUE(stream.slot(graph.outputs().front()));
        EXPECT_EQ(stream.next_result(), 0U);

        EXPECT_EQ(stream.advance(noise(20, 1), true), 2U);
        EXPECT_THROW(std::ignore = stream.advance(noise(4, 1)), std::logic_error);
        stream.record();
        stream.submit();
        EXPECT_THROW(std::ignore = stream.advance({}), std::logic_error) << "a run is outstanding";
        stream.discard();
        EXPECT_EQ(stream.advance({}), 2U);
        EXPECT_EQ(stream.advance({}), 1U);
        EXPECT_EQ(stream.advance({}), 0U);
        EXPECT_EQ(stream.advance(noise(20, 1)), 2U);
        EXPECT_EQ(stream.next_result(), 2U);
    }

    TYPED_TEST(InferenceExecutionContextTest, WhatCannotRunIsRefusedAndTheNextRunStillWorks)
    {
        InferenceGraph graph;
        Checkpoint weights;
        const auto in = graph.input(floats({ 4, 0 }));
        const auto other = graph.input(floats({ 4, 0 }));
        const auto hidden = graph.add(nn::Add {}, { in, other });
        const auto out = graph.add(nn::Linear { .in = 4, .out = 2 }, { hidden }, { weights.add(graph, { 2, 4 }) });
        graph.output(out);

        EXPECT_EQ(InferenceExecutionContext::diagnose(graph, TensorSet {}), "missing tensor 'w0'");
        EXPECT_THROW(InferenceExecutionContext(graph, TensorSet {}), std::invalid_argument);

        InferenceExecutionContext context(graph, weights.set);
        EXPECT_FALSE(context.spec(out));
        EXPECT_FALSE(context.slot(out));
        EXPECT_EQ(context.tensor(out), nullptr);
        EXPECT_TRUE(context.read(out).empty());
        EXPECT_THROW(context.set(out, { 4, 1 }, noise(4, 1)), std::invalid_argument);
        EXPECT_THROW(context.set(in, { 4, 2 }, noise(4, 1)), std::invalid_argument);
        EXPECT_THROW(context.set(in, { 4, 1 }, uint64_t { 0 }), std::invalid_argument);
        context.set(in, { 4, 3 }, noise(12, 1));
        EXPECT_THROW(context.record(), std::logic_error);
        context.set(other, { 4, 2 }, noise(8, 1));
        EXPECT_THROW(context.record(), std::invalid_argument);
        context.set(other, { 4, 3 }, noise(12, 2));
        context.record();
        EXPECT_EQ(context.read(out).size(), 6U);
        EXPECT_TRUE(context.read(hidden).empty());
        EXPECT_THROW((void)context.execute(Datum<Tensor>(Tensor {}), ExecutionContext {}), std::logic_error);
    }

} // namespace
} // namespace MayaFlux::Test
