#include "MayaFlux/Yantra/Inference/InferenceGraph.hpp"
#include "MayaFlux/Yantra/Executors/GpuDispatchCore.hpp"

#include <gtest/gtest.h>
#include "../support/test_metadata.hpp"

#include <random>
#include <set>

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using namespace Yantra;
    using Kakshya::DataDimension;
    using Kakshya::TensorDType;
    using Kakshya::TensorSpec;
    using Role = DataDimension::Role;
    using Home = InferencePlan::Home;
    using Shape = std::vector<uint64_t>;
    namespace nn = TensorKernels;

    TensorSpec floats(Shape shape, const std::vector<Role>& roles = {})
    {
        auto spec = TensorSpec::contiguous(TensorDType::of<float>(), std::move(shape));
        for (size_t axis = 0; axis < roles.size(); ++axis) {
            spec.axes.emplace_back("", spec.shape[axis], 1, roles[axis]);
        }
        return spec;
    }

    /** One layer over inputs of these shapes, with weights and states of these shapes. */
    std::expected<InferencePlan, std::string> plan_one(InferenceGraph::Layer layer, const std::vector<TensorSpec>& inputs,
        const std::vector<Shape>& weights = {}, const std::vector<Shape>& states = {})
    {
        InferenceGraph graph;
        std::vector<InferenceGraph::Value> from;
        for (const auto& spec : inputs) {
            from.push_back(graph.input(spec));
        }
        std::vector<InferenceGraph::Weight> held;
        for (const auto& shape : weights) {
            held.push_back(graph.weight(nn::TensorRequirement { "w", shape }));
        }
        std::vector<InferenceGraph::State> kept;
        for (const auto& shape : states) {
            kept.push_back(graph.state(shape));
        }
        graph.output(graph.add(std::move(layer), from, held, kept));
        return graph.plan(inputs);
    }

    void expect_shape(const std::expected<InferencePlan, std::string>& plan, const Shape& shape)
    {
        ASSERT_TRUE(plan) << plan.error();
        EXPECT_EQ(plan->values.back().shape, shape);
    }

    void expect_refusal(const std::expected<InferencePlan, std::string>& plan, std::string_view layer)
    {
        ASSERT_FALSE(plan);
        EXPECT_TRUE(plan.error().starts_with("step 0, " + std::string(layer) + ": ")) << plan.error();
    }

    TEST(InferenceGraphTest, AWindowLongerThanItsPaddedInputIsRefusedAndOneThatJustFitsGivesOneValue)
    {
        const nn::Conv1d layer { .c_in = 2, .c_out = 3, .kernel = 5, .stride = 7, .pad = 1 };
        expect_shape(plan_one(layer, { floats({ 1, 2, 3 }) }, { { 3, 2, 5 } }), { 1, 3, 1 });
        expect_refusal(plan_one(layer, { floats({ 1, 2, 2 }) }, { { 3, 2, 5 } }), "Conv1d");
        expect_refusal(plan_one(nn::MaxPool { .kernel = 4 }, { floats({ 1, 3, 9 }) }), "MaxPool");
        expect_refusal(plan_one(nn::GroupedConv1d { .c_in = 2, .c_out = 2, .kernel = 3, .groups = 2, .trim = 1 },
                           { floats({ 1, 2, 3 }) }, { { 2, 1, 3 } }),
            "GroupedConv1d");
    }

    TEST(InferenceGraphTest, AZeroKernelStrideOrDilationIsRefusedAndNotDividedBy)
    {
        const auto in = std::vector { floats({ 1, 2, 8 }) };
        expect_refusal(plan_one(nn::Conv1d { .c_in = 2, .c_out = 2, .kernel = 0 }, in, { { 2, 2, 1 } }), "Conv1d");
        expect_refusal(plan_one(nn::Conv1d { .c_in = 2, .c_out = 2, .kernel = 3, .stride = 0 }, in, { { 2, 2, 3 } }), "Conv1d");
        expect_refusal(plan_one(nn::Conv1d { .c_in = 2, .c_out = 2, .kernel = 3, .dilation = 0 }, in, { { 2, 2, 3 } }), "Conv1d");
        expect_refusal(plan_one(nn::GroupedConv1d { .c_in = 2, .c_out = 2, .kernel = 3, .groups = 0 }, in, { { 2, 2, 3 } }), "GroupedConv1d");
        expect_refusal(plan_one(nn::MaxPool { .kernel = 2, .stride = 0 }, { floats({ 1, 4, 4 }) }), "MaxPool");
        expect_refusal(plan_one(nn::PixelShuffle { .factor = 0 }, { floats({ 4, 4, 4 }) }), "PixelShuffle");
        expect_refusal(plan_one(nn::AttentionScores { .heads = 0 }, { floats({ 8, 3 }), floats({ 8, 3 }) }), "AttentionScores");
        expect_refusal(plan_one(nn::FrameAudio { .chunk_size = 0, .context = 4 }, { floats({ 8 }) }), "FrameAudio");
    }

    TEST(InferenceGraphTest, AWeightOfTheRightCountAndTheWrongShapeIsRefused)
    {
        const auto in = std::vector { floats({ 4, 10 }) };
        const nn::Linear layer { .in = 4, .out = 6 };
        expect_shape(plan_one(layer, in, { { 6, 4 }, { 6 } }), { 6, 10 });
        expect_refusal(plan_one(layer, in, { { 4, 6 }, { 6 } }), "Linear");
        expect_refusal(plan_one(layer, in, { { 6, 4 }, { 4 } }), "Linear");
        expect_refusal(plan_one(layer, in), "Linear");
        expect_refusal(plan_one(layer, in, { { 6, 4 }, { 6 }, { 6 } }), "Linear");
    }

    TEST(InferenceGraphTest, ANormalisationIsRefusedAWeightItsIndexWouldRunPast)
    {
        const auto in = std::vector { floats({ 2, 8, 5 }) };
        expect_shape(plan_one(nn::Normalize { .axis = 1 }, in, { { 8 }, { 8 } }), { 2, 8, 5 });
        expect_shape(plan_one(nn::Rotate { .axis = 1 }, { floats({ 2, 8, 5 }), floats({ 1, 8, 5 }), floats({ 8, 5 }) }), { 2, 8, 5 });
        expect_refusal(plan_one(nn::Rotate { .axis = 1 }, { floats({ 2, 8, 5 }), floats({ 8, 4 }), floats({ 8, 5 }) }), "Rotate");
        expect_refusal(plan_one(nn::Rotate { .axis = 2 }, { floats({ 2, 8, 5 }), floats({ 5 }), floats({ 5 }) }), "Rotate");
        expect_shape(plan_one(nn::Normalize { .axis = 2, .affine = nn::NormAffine::Outer }, in, { { 16 }, { 16 } }), { 2, 8, 5 });
        expect_refusal(plan_one(nn::Normalize { .axis = 2, .affine = nn::NormAffine::Outer }, in, { { 8 }, { 8 } }), "Normalize");
        expect_refusal(plan_one(nn::Normalize { .axis = 3 }, in, { { 8 }, { 8 } }), "Normalize");
        expect_refusal(plan_one(nn::Normalize { .axis = 1, .affine = nn::NormAffine::None }, in, { { 8 }, { 8 } }), "Normalize");
    }

    TEST(InferenceGraphTest, AStepIsRefusedAChannelsFirstValueWhoseExtentsAgreeByAccident)
    {
        const std::vector<Shape> weights { { 512, 128 }, { 512, 128 }, { 512 }, { 512 } };
        const nn::Lstm layer { .hidden = 128 };
        expect_shape(plan_one(layer, { floats({ 128, 128 }, { Role::TIME, Role::CHANNEL }) }, weights, { { 2, 128 } }), { 128, 128 });
        expect_shape(plan_one(layer, { floats({ 128, 128 }) }, weights, { { 2, 128 } }), { 128, 128 });
        expect_refusal(plan_one(layer, { floats({ 128, 128 }, { Role::CHANNEL, Role::TIME }) }, weights, { { 2, 128 } }), "Lstm");
    }

    TEST(InferenceGraphTest, RolesFollowAValueThroughConvolutionReshapeAndPermute)
    {
        const std::vector<Shape> lstm { { 128, 32 }, { 128, 32 }, { 128 }, { 128 } };
        const auto build = [&](bool permute) {
            InferenceGraph graph;
            const auto in = graph.input(floats({ 1, 1, 0 }, { Role::INSTANCE, Role::CHANNEL, Role::TIME }));
            auto value = graph.add(nn::Conv1d { .c_in = 1, .c_out = 32, .kernel = 1 }, { in }, { graph.weight(nn::TensorRequirement { "c", { 32, 1, 1 } }) });
            value = graph.add(nn::Reshape { { 32, 0 } }, { value });
            if (permute) {
                value = graph.add(nn::Permute { { 1, 0 } }, { value });
            }
            std::vector<InferenceGraph::Weight> weights;
            for (const auto& shape : lstm) {
                weights.push_back(graph.weight(nn::TensorRequirement { "l", shape }));
            }
            graph.output(graph.add(nn::Lstm { .hidden = 32 }, { value }, weights, { graph.state({ 2, 32 }) }));
            return graph.plan(std::vector { floats({ 1, 1, 32 }) });
        };
        const auto straight = build(false);
        ASSERT_FALSE(straight);
        EXPECT_TRUE(straight.error().starts_with("step 2, Lstm: ")) << straight.error();
        const auto turned = build(true);
        ASSERT_TRUE(turned) << turned.error();
        EXPECT_EQ(turned->values.back().shape, (Shape { 32, 32 }));
    }

    TEST(WeightLayoutTest, AMatrixTurnsAndACutTakesOnlyWhatItNamesAndNothingOutside)
    {
        using namespace Yantra::TensorKernels;
        const std::vector<float> matrix { 1, 2, 3, 4, 5, 6 };
        EXPECT_EQ(transposed(matrix, 2, 3), (std::vector<float> { 1, 4, 2, 5, 3, 6 }));
        EXPECT_EQ(transposed(transposed(matrix, 2, 3), 3, 2), matrix);
        EXPECT_EQ(transposed(matrix, 1, 6), matrix);
        EXPECT_TRUE(transposed(matrix, 2, 4).empty());
        EXPECT_TRUE(transposed({}, 2, 3).empty());

        const auto whole = Kakshya::TensorSpec::contiguous(Kakshya::TensorDType::of<float>(), { 2, 3 });
        const std::array<uint64_t, 2> origin { 0, 1 };
        const std::array<uint64_t, 2> extent { 2, 2 };
        EXPECT_EQ(float32_values(matrix, *whole.window(origin, extent)), (std::vector<float> { 2, 3, 5, 6 }));
    }

    TEST(InferenceGraphTest, TheStateOfARecurrenceHasToBeThereAndFitIt)
    {
        const std::vector<Shape> weights { { 32, 8 }, { 32, 8 }, { 32 }, { 32 } };
        const auto in = std::vector { floats({ 3, 8 }) };
        expect_refusal(plan_one(nn::Lstm { .hidden = 8 }, in, weights), "Lstm");
        expect_refusal(plan_one(nn::Lstm { .hidden = 8 }, in, weights, { { 8, 2 } }), "Lstm");
        expect_refusal(plan_one(nn::Lstm { .hidden = 769 }, { floats({ 3, 769 }) }, { { 3076, 769 }, { 3076, 769 }, { 3076 }, { 3076 } }, { { 2, 769 } }), "Lstm");
    }

    TEST(InferenceGraphTest, ARecurrenceMayBeWiderThanItsInputAndRunSeveralSequences)
    {
        const std::vector<Shape> weights { { 24, 5 }, { 24, 8 } };
        const nn::Gru layer { .hidden = 8, .width = 5, .reverse = true };
        expect_shape(plan_one(layer, { floats({ 4, 3, 5 }) }, weights, { { 4, 1, 8 } }), { 4, 3, 8 });
        expect_shape(plan_one(layer, { floats({ 4, 3, 5 }), floats({ 4, 1, 8 }) }, weights, { { 4, 1, 8 } }), { 4, 3, 8 });
        expect_refusal(plan_one(layer, { floats({ 4, 3, 5 }), floats({ 1, 8 }) }, weights, { { 4, 1, 8 } }), "Gru");
        expect_refusal(plan_one(layer, { floats({ 4, 3, 5 }) }, weights, { { 1, 8 } }), "Gru");
        expect_refusal(plan_one(layer, { floats({ 4, 3, 8 }) }, weights, { { 4, 1, 8 } }), "Gru");
        expect_refusal(plan_one(layer, { floats({ 4, 3, 5 }) }, { { 24, 5 }, { 24, 8 }, { 24 } }, { { 4, 1, 8 } }), "Gru");
        expect_refusal(plan_one(nn::Lstm { .hidden = 8, .width = 5 }, { floats({ 3, 5 }) }, weights, { { 2, 8 } }), "Lstm");
    }

    TEST(InferenceGraphTest, FramesNeedWholeChunksAfterTheirContext)
    {
        const nn::FrameAudio layer { .chunk_size = 512, .context = 64, .pad = 64 };
        expect_shape(plan_one(layer, { floats({ 64 + 3 * 512 }) }), { 3, 1, 640 });
        expect_refusal(plan_one(layer, { floats({ 64 }) }), "FrameAudio");
        expect_refusal(plan_one(layer, { floats({ 3 * 512 }) }), "FrameAudio");
        expect_refusal(plan_one(nn::FrameAudio { .chunk_size = 4, .context = 1, .pad = 5 }, { floats({ 9 }) }), "FrameAudio");
    }

    TEST(InferenceGraphTest, AttentionTakesDifferentQueriesAndKeysAndRefusesDifferentHeads)
    {
        const auto scores = plan_one(nn::AttentionScores { .heads = 2 }, { floats({ 5, 8, 3 }), floats({ 5, 8, 7 }) });
        expect_shape(scores, { 5, 2, 3, 7 });
        expect_shape(plan_one(nn::AttentionScores { .heads = 2 }, { floats({ 8, 3 }), floats({ 8, 7 }), floats({ 7 }) }), { 2, 3, 7 });
        expect_refusal(plan_one(nn::AttentionScores { .heads = 2 }, { floats({ 8, 3 }), floats({ 8, 7 }), floats({ 3 }) }), "AttentionScores");
        expect_refusal(plan_one(nn::AttentionScores { .heads = 3 }, { floats({ 8, 3 }), floats({ 8, 7 }) }), "AttentionScores");
        expect_refusal(plan_one(nn::AttentionScores { .heads = 2 }, { floats({ 8, 3 }), floats({ 6, 7 }) }), "AttentionScores");

        expect_shape(plan_one(nn::AttentionMix {}, { floats({ 5, 2, 3, 7 }), floats({ 5, 8, 7 }) }), { 5, 8, 3 });
        expect_refusal(plan_one(nn::AttentionMix {}, { floats({ 5, 2, 3, 7 }), floats({ 5, 8, 3 }) }), "AttentionMix");
        expect_refusal(plan_one(nn::AttentionMix {}, { floats({ 5, 2, 3, 7 }), floats({ 4, 8, 7 }) }), "AttentionMix");
        expect_refusal(plan_one(nn::AttentionMix {}, { floats({ 3, 3, 7 }), floats({ 8, 7 }) }), "AttentionMix");
    }

    TEST(InferenceGraphTest, ACopyOfColumnsMayNeitherLeaveOneUnwrittenNorReadPastItsSource)
    {
        const auto in = std::vector { floats({ 4, 10 }) };
        nn::Columns layer { .rows = 4, .count = 5, .src_columns = 10, .dst_columns = 5, .src_offset = 1, .src_step = 2 };
        expect_shape(plan_one(layer, in), { 4, 5 });
        layer.src_offset = 2;
        expect_refusal(plan_one(layer, in), "Columns");
        layer.src_offset = 0;
        layer.dst_columns = 6;
        expect_refusal(plan_one(layer, in), "Columns");
    }

    TEST(InferenceGraphTest, JoiningCuttingAndReorderingKeepEveryElementOrAreRefused)
    {
        expect_shape(plan_one(nn::Concat { .axis = 1 }, { floats({ 2, 3, 4 }), floats({ 2, 1, 4 }), floats({ 2, 6, 4 }) }), { 2, 10, 4 });
        expect_refusal(plan_one(nn::Concat { .axis = 1 }, { floats({ 2, 3, 4 }), floats({ 3, 3, 4 }) }), "Concat");
        expect_refusal(plan_one(nn::Concat { .axis = 1 }, { floats({ 2, 3 }), floats({ 2 }) }), "Concat");
        expect_shape(plan_one(nn::Slice { .axis = 1, .first = 2 }, { floats({ 2, 5 }) }), { 2, 3 });
        expect_refusal(plan_one(nn::Slice { .axis = 1, .first = 5 }, { floats({ 2, 5 }) }), "Slice");
        expect_refusal(plan_one(nn::Slice { .axis = 1, .first = 2, .count = 0xFFFFFFFFU }, { floats({ 2, 5 }) }), "Slice");
        expect_shape(plan_one(nn::Permute { { 2, 0, 1 } }, { floats({ 2, 3, 4 }) }), { 4, 2, 3 });
        expect_refusal(plan_one(nn::Permute { { 0, 0, 1 } }, { floats({ 2, 3, 4 }) }), "Permute");
        expect_refusal(plan_one(nn::Permute { { 1, 0 } }, { floats({ 2, 3, 4 }) }), "Permute");
        expect_refusal(plan_one(nn::Permute { { 0, 1, 2, 3, 4 } }, { floats({ 1, 1, 1, 1, 1 }) }), "Permute");
        expect_shape(plan_one(nn::Reshape { { 6, 0 } }, { floats({ 2, 3, 4 }) }), { 6, 4 });
        expect_refusal(plan_one(nn::Reshape { { 5, 0 } }, { floats({ 2, 3, 4 }) }), "Reshape");
        expect_refusal(plan_one(nn::Reshape { { 0, 0 } }, { floats({ 2, 3, 4 }) }), "Reshape");
        expect_refusal(plan_one(nn::Reshape { {} }, { floats({ 1 }) }), "Reshape");
    }

    TEST(InferenceGraphTest, AResultWithMoreElementsThanAKernelCountsIsRefused)
    {
        const uint64_t side = 1U << 16U;
        expect_refusal(plan_one(nn::AttentionScores { .heads = 1 }, { floats({ 1, side }), floats({ 1, side }) }), "AttentionScores");
    }

    TEST(InferenceGraphTest, InputsAreCheckedAgainstWhatWasDeclared)
    {
        InferenceGraph graph;
        graph.output(graph.add(nn::Map {}, { graph.input(floats({ 1, 4, 0 })) }));

        EXPECT_TRUE(graph.plan(std::vector { floats({ 1, 4, 9 }) }));
        EXPECT_FALSE(graph.plan(std::vector { floats({ 1, 4, 0 }) }));
        EXPECT_FALSE(graph.plan(std::vector { floats({ 1, 5, 9 }) }));
        EXPECT_FALSE(graph.plan(std::vector { floats({ 1, 4 }) }));
        EXPECT_FALSE(graph.plan({}));
        EXPECT_FALSE(graph.plan(std::vector { TensorSpec::contiguous(TensorDType::of<double>(), { 1, 4, 9 }) }));
        auto turned = floats({ 1, 4, 9 });
        turned.strides = { 36, 1, 4 };
        EXPECT_FALSE(graph.plan(std::vector { turned }));
    }

    TEST(InferenceGraphTest, AGraphNothingCanBeReadFromIsRefused)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 4 }));
        const auto out = graph.add(nn::Map {}, { in });
        EXPECT_FALSE(graph.plan(std::vector { floats({ 4 }) }));
        graph.keep(out);
        EXPECT_TRUE(graph.plan(std::vector { floats({ 4 }) }));
    }

    TEST(InferenceGraphTest, HandlesTheGraphNeverGaveAreRefused)
    {
        const auto in = std::vector { floats({ 4, 4 }) };
        {
            InferenceGraph graph;
            std::ignore = graph.input(in[0]);
            graph.output({ 7 });
            EXPECT_FALSE(graph.plan(in));
        }
        {
            InferenceGraph graph;
            std::ignore = graph.input(in[0]);
            graph.output(graph.add(nn::Map {}, { { 1 } }));
            EXPECT_FALSE(graph.plan(in));
        }
        {
            InferenceGraph graph;
            const auto value = graph.input(in[0]);
            graph.output(graph.add(nn::Linear { .in = 4, .out = 4 }, { value }, { { 3 } }));
            EXPECT_FALSE(graph.plan(in));
        }
    }

    TEST(InferenceGraphTest, APartOfAWeightStaysInsideIt)
    {
        const auto in = std::vector { floats({ 4, 2 }) };
        const auto build = [&](size_t first) {
            InferenceGraph graph;
            const auto value = graph.input(in[0]);
            const auto whole = graph.weight(nn::TensorRequirement { "in_proj_weight", { 12, 4 } });
            graph.output(graph.add(nn::Linear { .in = 4, .out = 4 }, { value }, { graph.part(whole, first, { 4, 4 }) }));
            return graph.plan(in);
        };
        EXPECT_TRUE(build(32));
        EXPECT_FALSE(build(33));
        EXPECT_FALSE(build(std::numeric_limits<size_t>::max()));
    }

    TEST(InferenceGraphTest, ACustomStepSaysItsOwnShapeAndItsReasonIsPassedOn)
    {
        const auto custom = [](std::expected<TensorSpec, std::string> answer) {
            return InferenceGraph::Custom {
                .shape = [answer = std::move(answer)](std::span<const TensorSpec>) { return answer; },
                .stages = [](const InferenceGraph::CustomCall&) { return std::vector<DependencyStage> {}; },
            };
        };
        const auto in = std::vector { floats({ 4 }) };
        expect_shape(plan_one(custom(floats({ 2, 9 })), in), { 2, 9 });
        const auto refused = plan_one(custom(std::unexpected("only on tuesdays")), in);
        expect_refusal(refused, "Custom");
        EXPECT_NE(refused.error().find("only on tuesdays"), std::string::npos);
        expect_refusal(plan_one(custom(floats({ 2, 0 })), in), "Custom");
        expect_refusal(plan_one(InferenceGraph::Custom {}, in), "Custom");
    }

    TEST(InferenceGraphTest, ASoftmaxOverAValueReadLaterWorksOnACopy)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 4, 4 }));
        const auto first = graph.add(nn::Linear { .in = 4, .out = 4 }, { in }, { graph.weight(nn::TensorRequirement { "w", { 4, 4 } }) });
        const auto soft = graph.add(nn::Softmax { .axis = 1 }, { first });
        const auto sum = graph.add(nn::Add {}, { soft, first });
        const auto last = graph.add(nn::Softmax { .axis = 1 }, { sum });
        graph.output(graph.add(nn::Linear { .in = 4, .out = 4 }, { last }, { graph.weight(nn::TensorRequirement { "w", { 4, 4 } }) }));
        const auto plan = graph.plan(std::vector { floats({ 4, 4 }) });
        ASSERT_TRUE(plan) << plan.error();
        EXPECT_TRUE(plan->steps[1].copies_input);
        EXPECT_NE(plan->places[soft.index].offset, plan->places[first.index].offset);
        EXPECT_FALSE(plan->steps[3].copies_input);
    }

    TEST(InferenceGraphTest, AReshapeOfAnInputIsNeverWrittenOver)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 4, 4 }));
        const auto flat = graph.add(nn::Reshape { { 16 } }, { in });
        const auto soft = graph.add(nn::Softmax { .axis = 0 }, { flat });
        graph.output(graph.add(nn::Map {}, { soft }));
        const auto plan = graph.plan(std::vector { floats({ 4, 4 }) });
        ASSERT_TRUE(plan) << plan.error();
        EXPECT_EQ(plan->places[flat.index].home, Home::Input);
        EXPECT_TRUE(plan->steps[1].copies_input);
    }

    TEST(InferenceGraphTest, AConstantIsReadWhereItsWeightLiesAndNeverWrittenOver)
    {
        InferenceGraph graph;
        const auto weight = graph.weight({ "table", { 4, 4 } });
        const auto shifted = graph.part(weight, 2, { 4 });
        const auto table = graph.add(nn::Constant {}, {}, { weight });
        const auto flat = graph.add(nn::Reshape { { 16 } }, { table });
        const auto soft = graph.add(nn::Softmax { .axis = 0 }, { flat });
        const auto uneven = graph.add(nn::Constant {}, {}, { shifted });
        const auto given = graph.add(nn::Constant {}, {}, { weight });
        graph.output(graph.add(nn::Map {}, { soft }));
        graph.output(graph.add(nn::Map {}, { uneven }));
        graph.output(given);
        const auto plan = graph.plan({});
        ASSERT_TRUE(plan) << plan.error();
        EXPECT_EQ(plan->places[flat.index].home, Home::Weight);
        EXPECT_EQ(plan->places[flat.index].weight, weight.index);
        EXPECT_TRUE(plan->steps[2].copies_input);
        EXPECT_EQ(plan->places[soft.index].home, Home::Scratch);
        EXPECT_EQ(plan->places[uneven.index].home, Home::Scratch) << "a kernel loads 16 bytes at a time";
        EXPECT_EQ(plan->places[given.index].home, Home::Own) << "a caller gets memory of its own";
        EXPECT_EQ(plan->steps[2].group, plan->steps[0].group) << "a constant is there before anything runs";
    }

    TEST(InferenceGraphTest, WhatNothingReadsIsTakenOutWithItsWeightsAndTheRestStaysAsItWas)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 1, 4, 8 }));
        const auto unread = graph.weight({ "unread", { 4, 4 } });
        const auto whole = graph.weight({ "whole", { 32 } });
        const auto half = graph.part(whole, 16, { 4, 4 });
        const auto state = graph.state({ 1, 2, 8 });
        std::vector<InferenceGraph::Weight> cell;
        for (const std::vector<uint64_t>& shape : std::initializer_list<std::vector<uint64_t>> { { 32, 8 }, { 32, 8 }, { 32 }, { 32 } }) {
            cell.push_back(graph.weight({ std::format("cell{}", cell.size()), shape }));
        }
        const auto dead = graph.add(nn::Linear { .in = 4, .out = 4 }, { in }, { unread });
        static_cast<void>(graph.add(nn::Map {}, { dead }));
        static_cast<void>(graph.add(nn::Lstm { .hidden = 8 }, { in }, cell, { state }));
        const auto kept = graph.add(nn::Linear { .in = 4, .out = 4 }, { in }, { half });
        graph.output(kept);
        graph.drop_unread();

        ASSERT_EQ(graph.steps().size(), 2U) << "the step that keeps state and the one that is read";
        EXPECT_EQ(graph.outputs().front().index, kept.index);
        ASSERT_EQ(graph.weights().size(), 6U);
        const auto used = graph.steps().back().weights.front();
        const auto* part = std::get_if<InferenceGraph::Part>(&graph.weights()[used.index].from);
        ASSERT_NE(part, nullptr);
        EXPECT_EQ(part->first, 16U);
        EXPECT_EQ(std::get<nn::TensorRequirement>(graph.weights()[part->of.index].from).name, "whole");
        const auto plan = graph.plan(std::vector { floats({ 1, 4, 8 }) });
        EXPECT_TRUE(plan) << plan.error();
    }

    TEST(InferenceGraphTest, KeepingAReshapeKeepsTheMemoryItIsAViewOf)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 4, 4 }));
        const auto mapped = graph.add(nn::Map {}, { in });
        const auto flat = graph.add(nn::Reshape { { 16 } }, { mapped });
        graph.keep(flat);
        graph.output(graph.add(nn::Softmax { .axis = 0 }, { flat }));
        const auto plan = graph.plan(std::vector { floats({ 4, 4 }) });
        ASSERT_TRUE(plan) << plan.error();
        EXPECT_EQ(plan->places[mapped.index].home, Home::Own);
        EXPECT_EQ(plan->places[flat.index].home, Home::Own);
        EXPECT_EQ(plan->places[flat.index].root, mapped.index);
        EXPECT_TRUE(plan->steps[2].copies_input);
        EXPECT_EQ(plan->scratch, 0U);
    }

    TEST(InferenceGraphTest, AChainOfAnyLengthNeedsTheMemoryOfTwoValues)
    {
        InferenceGraph graph;
        auto value = graph.input(floats({ 8, 8 }));
        const auto weight = graph.weight(nn::TensorRequirement { "w", { 8, 8 } });
        for (int i = 0; i < 40; ++i) {
            value = graph.add(nn::Linear { .in = 8, .out = 8 }, { value }, { weight });
        }
        graph.output(value);
        const auto plan = graph.plan(std::vector { floats({ 8, 8 }) });
        ASSERT_TRUE(plan) << plan.error();
        EXPECT_EQ(plan->scratch, 128U);
    }

    TEST(InferenceGraphTest, ATwoDimensionalConvolutionSizesEachAxisByItsOwnKernelAndChecksItsGroups)
    {
        const nn::Conv2d layer { .c_in = 4, .c_out = 6, .kernel_h = 3, .kernel_w = 5, .groups = 2, .stride = 2, .pad = 1 };
        expect_shape(plan_one(layer, { floats({ 1, 4, 9, 8 }) }, { { 6, 2, 3, 5 }, { 6 } }), { 1, 6, 5, 3 });
        expect_shape(plan_one(layer, { floats({ 1, 4, 1, 3 }) }, { { 6, 2, 3, 5 } }), { 1, 6, 1, 1 });
        expect_refusal(plan_one(layer, { floats({ 1, 4, 1, 2 }) }, { { 6, 2, 3, 5 } }), "Conv2d");
        expect_refusal(plan_one(layer, { floats({ 1, 4, 9, 8 }) }, { { 6, 4, 3, 5 } }), "Conv2d");
        expect_refusal(plan_one(layer, { floats({ 1, 4, 9, 8 }) }, { { 6, 2, 5, 3 } }), "Conv2d");
        expect_refusal(plan_one(layer, { floats({ 4, 9, 8 }) }, { { 6, 2, 3, 5 } }), "Conv2d");
        expect_refusal(plan_one(nn::Conv2d { .c_in = 4, .c_out = 6, .kernel_h = 1, .kernel_w = 1, .groups = 4 },
                           { floats({ 1, 4, 2, 2 }) }, { { 6, 1, 1, 1 } }),
            "Conv2d");
        expect_refusal(plan_one(nn::Conv2d { .c_in = 4, .c_out = 6, .kernel_h = 1, .kernel_w = 1, .activation = nn::Activation::Log },
                           { floats({ 1, 4, 2, 2 }) }, { { 6, 4, 1, 1 } }),
            "Conv2d");
    }

    TEST(InferenceGraphTest, ATransposedConvolutionUndoesTheSizeOfAStridedOneOrIsRefused)
    {
        const nn::ConvTranspose sequence { .c_in = 4, .c_out = 6, .groups = 2, .width = { .kernel = 8, .stride = 4, .pad = 2, .extra = 1 } };
        expect_shape(plan_one(sequence, { floats({ 1, 4, 9 }) }, { { 4, 3, 8 }, { 6 } }), { 1, 6, 37 });
        const nn::ConvTranspose plane { .c_in = 3, .c_out = 2, .width = { .kernel = 4, .stride = 3, .dilation = 2 }, .height = { .kernel = 3, .stride = 2, .pad = 1 } };
        expect_shape(plan_one(plane, { floats({ 2, 3, 5, 6 }) }, { { 3, 2, 3, 4 } }), { 2, 2, 9, 22 });
        expect_refusal(plan_one(sequence, { floats({ 1, 4, 9 }) }, { { 6, 2, 8 } }), "ConvTranspose");
        expect_refusal(plan_one(plane, { floats({ 3, 5, 6 }) }, { { 3, 2, 3, 4 } }), "ConvTranspose");
        expect_refusal(plan_one(nn::ConvTranspose { .c_in = 1, .c_out = 1, .width = { .kernel = 2, .pad = 1 } }, { floats({ 1, 1, 1 }) }, { { 1, 1, 2 } }), "ConvTranspose");
        expect_refusal(plan_one(nn::ConvTranspose { .c_in = 1, .c_out = 1, .width = { .kernel = 2, .stride = 0 } }, { floats({ 1, 1, 5 }) }, { { 1, 1, 2 } }), "ConvTranspose");
    }

    TEST(InferenceGraphTest, DeformableAttentionTakesOnlyValuesThatFitItsLevelsAndPlaces)
    {
        nn::DeformAttention layer { .heads = 2, .dim = 4, .queries = 5, .points = 3, .levels = 2, .widths = { 4, 2 }, .heights = { 3, 1 } };
        const auto value = floats({ 8, 14 });
        const auto offsets = floats({ 24, 5 });
        const auto logits = floats({ 12, 5 });
        const auto reference = floats({ 5, 2 });
        expect_shape(plan_one(layer, { value, offsets, logits, reference }), { 8, 5 });
        expect_refusal(plan_one(layer, { floats({ 8, 12 }), offsets, logits, reference }), "DeformAttention");
        expect_refusal(plan_one(layer, { value, logits, offsets, reference }), "DeformAttention");
        expect_refusal(plan_one(layer, { value, offsets, logits, floats({ 2, 5 }) }), "DeformAttention");
        expect_refusal(plan_one(layer, { value, offsets, logits }), "DeformAttention");
        layer.levels = nn::deform_levels + 1;
        expect_refusal(plan_one(layer, { value, offsets, logits, reference }), "DeformAttention");
    }

    TEST(InferenceGraphTest, ReducingDropsTheAxisAndLeavesOneElementOfAValueWithNoOther)
    {
        using Portal::Graphics::KernelOp;
        expect_shape(plan_one(nn::Reduce { .axis = 1 }, { floats({ 2, 3, 4 }) }), { 2, 4 });
        expect_shape(plan_one(nn::Reduce { .axis = 0, .op = KernelOp::Max }, { floats({ 7 }) }), { 1 });
        expect_refusal(plan_one(nn::Reduce { .axis = 3 }, { floats({ 2, 3, 4 }) }), "Reduce");
        expect_refusal(plan_one(nn::Reduce { .axis = 0, .op = KernelOp::Abs }, { floats({ 2, 3 }) }), "Reduce");
    }

    TEST(InferenceGraphTest, PlanesAndComplexHalvesThatDoNotDivideAreRefused)
    {
        expect_shape(plan_one(nn::Magnitude {}, { floats({ 2, 258, 4 }) }), { 2, 129, 4 });
        expect_refusal(plan_one(nn::Magnitude {}, { floats({ 2, 257, 4 }) }), "Magnitude");
        expect_refusal(plan_one(nn::Magnitude {}, { floats({ 258, 4 }) }), "Magnitude");

        expect_shape(plan_one(nn::PixelShuffle { .factor = 2 }, { floats({ 12, 3, 5 }) }), { 3, 6, 10 });
        expect_refusal(plan_one(nn::PixelShuffle { .factor = 2 }, { floats({ 6, 3, 5 }) }), "PixelShuffle");

        expect_shape(plan_one(nn::Resize { .height = 7, .width = 1 }, { floats({ 2, 3, 4, 5 }) }), { 2, 3, 7, 1 });
        expect_refusal(plan_one(nn::Resize { .height = 7 }, { floats({ 3, 4, 5 }) }), "Resize");
        expect_refusal(plan_one(nn::Resize { .height = 7, .width = 7 }, { floats({ 4, 5 }) }), "Resize");
        expect_refusal(plan_one(nn::GridSample {}, { floats({ 2, 3, 4, 5 }), floats({ 1, 6, 7, 2 }) }), "GridSample");
        expect_refusal(plan_one(nn::GridSample {}, { floats({ 2, 3, 4, 5 }), floats({ 2, 6, 7, 3 }) }), "GridSample");
        expect_refusal(plan_one(nn::GridSample {}, { floats({ 2, 3, 4, 5, 6 }), floats({ 2, 6, 7, 8, 2 }) }), "GridSample");
        expect_refusal(plan_one(nn::GridSample { .cubic = true }, { floats({ 2, 3, 4, 5, 6 }), floats({ 2, 6, 7, 8, 3 }) }), "GridSample");
        expect_refusal(plan_one(nn::GridSample { .nearest = true, .cubic = true }, { floats({ 2, 3, 4, 5 }), floats({ 2, 6, 7, 2 }) }), "GridSample");
        expect_refusal(plan_one(nn::GridSample { .edge = nn::PadEdge::Wrap }, { floats({ 2, 3, 4, 5 }), floats({ 2, 6, 7, 2 }) }), "GridSample");
        expect_refusal(plan_one(nn::Largest { .keep = 6 }, { floats({ 4, 5 }) }), "Largest");
        expect_refusal(plan_one(nn::Largest { .keep = 0 }, { floats({ 4, 5 }) }), "Largest");
        expect_refusal(plan_one(nn::Largest { .keep = nn::largest_most + 1 }, { floats({ 4, 500 }) }), "Largest");
        expect_refusal(plan_one(nn::Resize { .height = 7, .width = 7 },
                           { floats({ 4, 5, 3 }, { Role::SPATIAL_Y, Role::SPATIAL_X, Role::CHANNEL }) }),
            "Resize");
    }

    TEST(InferenceGraphTest, ASumOfTwoShapesWithOneCountIsRefused)
    {
        expect_refusal(plan_one(nn::Add {}, { floats({ 3, 4 }), floats({ 4, 3 }) }), "Add");
        expect_refusal(plan_one(nn::Add {}, { floats({ 3, 4 }), floats({ 1, 4 }) }), "Add");
        expect_refusal(plan_one(nn::Add {}, { floats({ 3, 4 }) }), "Add");
    }

    TEST(InferenceGraphTest, TheReasonNamesTheStepThatFailedAndNotTheFirst)
    {
        InferenceGraph graph;
        auto value = graph.input(floats({ 4, 4 }));
        value = graph.add(nn::Map {}, { value });
        value = graph.add(nn::Map {}, { value });
        graph.output(graph.add(nn::Slice { .axis = 9 }, { value }));
        const auto plan = graph.plan(std::vector { floats({ 4, 4 }) });
        ASSERT_FALSE(plan);
        EXPECT_TRUE(plan.error().starts_with("step 2, Slice: ")) << plan.error();
    }

    TEST(InferenceGraphTest, OneGraphPlansEverySizeOfInputAsIfItWereTheFirst)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 1, 2, 0 }));
        const auto wide = graph.add(nn::Conv1d { .c_in = 2, .c_out = 8, .kernel = 3 }, { in }, { graph.weight(nn::TensorRequirement { "w", { 8, 2, 3 } }) });
        graph.output(graph.add(nn::Softmax { .axis = 1 }, { graph.add(nn::Normalize { .axis = 1, .affine = nn::NormAffine::None }, { wide }) }));

        const auto small = graph.plan(std::vector { floats({ 1, 2, 5 }) });
        const auto large = graph.plan(std::vector { floats({ 1, 2, 500 }) });
        const auto again = graph.plan(std::vector { floats({ 1, 2, 5 }) });
        EXPECT_FALSE(graph.plan(std::vector { floats({ 1, 2, 2 }) }));
        ASSERT_TRUE(small && large && again);
        EXPECT_EQ(large->values.back().shape, (Shape { 1, 8, 498 }));
        EXPECT_GT(large->scratch, small->scratch);
        EXPECT_EQ(again->scratch, small->scratch);
        EXPECT_EQ(again->values.back().shape, small->values.back().shape);
    }

    TEST(InferenceGraphTest, AStepNobodyReadsTakesNothingFromTheOnesAfterIt)
    {
        const auto build = [](bool unread) {
            InferenceGraph graph;
            const auto in = graph.input(floats({ 8, 8 }));
            const auto weight = graph.weight(nn::TensorRequirement { "w", { 8, 8 } });
            const nn::Linear layer { .in = 8, .out = 8 };
            if (unread) {
                std::ignore = graph.add(layer, { in }, { weight });
            }
            graph.output(graph.add(layer, { graph.add(layer, { in }, { weight }) }, { weight }));
            return graph.plan(std::vector { floats({ 8, 8 }) });
        };
        const auto without = build(false);
        const auto with = build(true);
        ASSERT_TRUE(without && with);
        EXPECT_EQ(with->scratch, without->scratch);
    }

    TEST(InferenceGraphTest, AnInputThatIsAlsoAnOutputStaysTheInput)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 4 }));
        graph.output(in);
        graph.output(graph.add(nn::Map {}, { in }));
        const auto plan = graph.plan(std::vector { floats({ 4 }) });
        ASSERT_TRUE(plan) << plan.error();
        EXPECT_EQ(plan->places[in.index].home, Home::Input);
        EXPECT_EQ(plan->scratch, 0U);
    }

    TEST(InferenceGraphTest, TwoShapesPairFromTheirLastAxisAndAnExtentOfOneStandsForAny)
    {
        expect_shape(plan_one(nn::Combine {}, { floats({ 2, 3, 4 }), floats({ 3, 1 }) }), { 2, 3, 4 });
        expect_shape(plan_one(nn::Combine {}, { floats({ 1, 4 }), floats({ 5, 3, 1 }) }), { 5, 3, 4 });
        expect_shape(plan_one(nn::Combine {}, { floats({ 2, 3, 2, 3, 2, 3 }), floats({ 1, 1, 2, 3, 1, 1 }) }), { 2, 3, 2, 3, 2, 3 });
        expect_refusal(plan_one(nn::Combine {}, { floats({ 3, 4 }), floats({ 4, 3 }) }), "Combine");
        expect_refusal(plan_one(nn::Combine {}, { floats({ 3, 4 }), floats({ 3 }) }), "Combine");
        expect_refusal(plan_one(nn::Combine {}, { floats({ 2, 1, 2, 1, 2 }), floats({ 1, 2, 1, 2, 1 }) }), "Combine");
        expect_refusal(plan_one(nn::Combine {}, { floats({ 3, 4 }) }), "Combine");
    }

    TEST(InferenceGraphTest, APaddedAxisGrowsAndAnEdgeCannotGiveMoreThanItHas)
    {
        const std::vector in { floats({ 2, 3, 4 }) };
        expect_shape(plan_one(nn::Pad { .axis = 1, .before = 9, .after = 1 }, in), { 2, 13, 4 });
        expect_shape(plan_one(nn::Pad { .axis = 1, .before = 9, .edge = nn::PadEdge::Hold }, in), { 2, 12, 4 });
        expect_shape(plan_one(nn::Pad { .axis = 1, .before = 2, .after = 2, .edge = nn::PadEdge::Mirror }, in), { 2, 7, 4 });
        expect_shape(plan_one(nn::Pad { .axis = 1, .before = 3, .after = 3, .edge = nn::PadEdge::Wrap }, in), { 2, 9, 4 });
        expect_refusal(plan_one(nn::Pad { .axis = 1, .after = 3, .edge = nn::PadEdge::Mirror }, in), "Pad");
        expect_refusal(plan_one(nn::Pad { .axis = 1, .before = 4, .edge = nn::PadEdge::Wrap }, in), "Pad");
        expect_refusal(plan_one(nn::Pad { .axis = 3, .before = 1 }, in), "Pad");
    }

    TEST(InferenceGraphTest, ASliceByNumbersPlansAsOneWrittenWithThemOrIsRefusedAsItWouldBe)
    {
        const std::vector in { floats({ 3, 9, 2 }) };
        InferenceGraph graph;
        const auto input = graph.input(in.front());
        const auto first = graph.number();
        const auto count = graph.number();
        graph.output(graph.add(nn::Slice { .axis = 1 }, { input }, { first, count }));
        const auto some = graph.plan(in, std::vector<uint32_t> { 2, 4 });
        ASSERT_TRUE(some) << some.error();
        for (uint32_t at = 0; at < 12; ++at) {
            for (uint32_t taken = 1; taken < 12; ++taken) {
                const std::vector<uint32_t> numbers { at, taken };
                const auto given = graph.plan(in, numbers);
                const auto written = plan_one(nn::Slice { .axis = 1, .first = at, .count = taken }, in);
                ASSERT_EQ(given.has_value(), written.has_value()) << at << ", " << taken;
                if (given) {
                    EXPECT_EQ(given->values.back().shape, written->values.back().shape);
                }
                EXPECT_EQ(graph.holds_for(*some, numbers), written.has_value() && taken == 4) << at << ", " << taken;
            }
        }
        EXPECT_FALSE(graph.plan(in, std::vector<uint32_t> { 1, 0 })) << "0 is not the rest when a run asks for it";
        EXPECT_FALSE(graph.plan(in, std::vector<uint32_t> { std::numeric_limits<uint32_t>::max(), 1 }));
        EXPECT_FALSE(graph.plan(in, std::vector<uint32_t> { 1, std::numeric_limits<uint32_t>::max() }));
        EXPECT_FALSE(graph.plan(in, std::vector<uint32_t> { 1 }));
        EXPECT_FALSE(graph.plan(in));
        EXPECT_FALSE(graph.holds_for(*some, {}));
    }

    TEST(InferenceGraphTest, ANumberGoesOnlyWhereItIsReadAndNotBesideWhatTheLayerSays)
    {
        const std::vector in { floats({ 9, 2 }) };
        const auto refused = [&](InferenceGraph::Layer layer, size_t read, std::string_view name) {
            InferenceGraph graph;
            const auto input = graph.input(in.front());
            std::vector<InferenceGraph::Number> numbers;
            for (size_t i = 0; i < read; ++i) {
                numbers.push_back(graph.number());
            }
            graph.output(graph.add(std::move(layer), { input }, {}, {}, numbers));
            expect_refusal(graph.plan(in, std::vector<uint32_t>(read, 1)), name);
        };
        refused(nn::Softmax { .axis = 0 }, 1, "Softmax");
        refused(nn::Slice { .axis = 0 }, 3, "Slice");
        refused(nn::Slice { .axis = 0, .first = 1 }, 1, "Slice");
        refused(nn::Slice { .axis = 0, .count = 1 }, 2, "Slice");

        InferenceGraph other;
        static_cast<void>(other.number());
        const auto foreign = other.number();
        InferenceGraph graph;
        static_cast<void>(graph.number());
        graph.output(graph.add(nn::Slice { .axis = 0 }, { graph.input(in.front()) }, { foreign }));
        expect_refusal(graph.plan(in, std::vector<uint32_t> { 1 }), "Slice");

        InferenceGraph mixed;
        const auto input = mixed.input(in.front());
        const auto at = mixed.number();
        mixed.output(mixed.add(nn::Slice { .axis = 0, .count = 2, .from_end = true }, { input }, { at }));
        expect_shape(mixed.plan(in, std::vector<uint32_t> { 9 }), { 2, 2 });
        EXPECT_FALSE(mixed.plan(in, std::vector<uint32_t> { 1 })) << "two from one before the end";
    }

    TEST(InferenceGraphTest, AReshapeKeepsTheAxesItNamesWhateverTheirLengths)
    {
        const nn::Reshape layer { { 1, nn::Reshape::as_axis(0), 1, nn::Reshape::as_axis(2) } };
        expect_shape(plan_one(layer, { floats({ 5, 1, 7 }) }), { 1, 5, 1, 7 });
        expect_shape(plan_one(layer, { floats({ 1, 1, 9 }) }), { 1, 1, 1, 9 });
        expect_shape(plan_one(nn::Reshape { { nn::Reshape::as_axis(2), 0 } }, { floats({ 5, 2, 7 }) }), { 7, 10 });
        expect_refusal(plan_one(layer, { floats({ 5, 2, 7 }) }), "Reshape");
        expect_refusal(plan_one(layer, { floats({ 5, 7 }) }), "Reshape");
    }

    TEST(InferenceGraphTest, ACutAsLongAsAnotherValueFollowsItAndStaysInside)
    {
        const nn::Slice layer { .axis = 0, .like = 1 };
        expect_shape(plan_one(layer, { floats({ 9, 2 }), floats({ 3, 7 }) }), { 7, 2 });
        expect_shape(plan_one(layer, { floats({ 9, 2 }), floats({ 3, 9 }) }), { 9, 2 });
        expect_refusal(plan_one(layer, { floats({ 9, 2 }), floats({ 3, 10 }) }), "Slice");
        expect_refusal(plan_one(layer, { floats({ 9, 2 }), floats({ 3 }) }), "Slice");
        const std::vector in { floats({ 9, 2 }) };
        expect_shape(plan_one(nn::Slice { .axis = 0, .first = 1, .count = 1, .from_end = true }, in), { 1, 2 });
        expect_shape(plan_one(nn::Slice { .axis = 0, .first = 9, .from_end = true }, in), { 9, 2 });
        expect_shape(plan_one(nn::Slice { .axis = 0, .first = 2, .leave = 6 }, in), { 1, 2 });
        expect_refusal(plan_one(nn::Slice { .axis = 0, .first = 2, .leave = 7 }, in), "Slice");
        expect_refusal(plan_one(nn::Slice { .axis = 0, .first = 0, .from_end = true }, in), "Slice");
        expect_refusal(plan_one(nn::Slice { .axis = 0, .first = 10, .from_end = true }, in), "Slice");
        expect_refusal(plan_one(nn::Slice { .axis = 0, .first = 2, .count = 3, .from_end = true }, in), "Slice");
        expect_refusal(plan_one(nn::Slice { .axis = 0, .count = 2, .like = 1 }, { floats({ 9, 2 }), floats({ 3, 7 }) }), "Slice");
    }

    /** Runs a plan with a tag for every float of scratch: which value wrote it last. */
    InferenceGraph::Custom changes_its_input()
    {
        return { .shape = [](std::span<const TensorSpec> inputs) -> std::expected<TensorSpec, std::string> { return inputs[0]; },
            .stages = [](const InferenceGraph::CustomCall&) { return std::vector<DependencyStage> {}; },
            .in_place = true };
    }

    void expect_no_value_is_lost(const InferenceGraph& graph, const InferencePlan& plan, uint32_t seed)
    {
        constexpr uint32_t nobody = std::numeric_limits<uint32_t>::max();
        using Range = std::pair<size_t, size_t>;
        std::vector<uint32_t> tags(plan.scratch, nobody);
        const auto range_of = [&](uint32_t value) {
            return Range { plan.places[value].offset, plan.places[value].offset + *plan.values[value].element_count() };
        };
        const auto overlap = [](Range a, Range b) { return a.first < b.second && b.first < a.second; };
        const auto& steps = graph.steps();

        ASSERT_EQ(plan.order.size(), steps.size());
        ASSERT_EQ(std::set<uint32_t>(plan.order.begin(), plan.order.end()).size(), steps.size());
        std::set<uint32_t> made;
        for (const auto input : graph.inputs()) {
            made.insert(input.index);
        }
        for (size_t begin = 0, end = 0; begin < plan.order.size(); begin = end) {
            const uint32_t group = plan.steps[plan.order[begin]].group;
            while (end < plan.order.size() && plan.steps[plan.order[end]].group == group) {
                ++end;
            }
            ASSERT_TRUE(end == plan.order.size() || plan.steps[plan.order[end]].group > group);
            const auto together = std::span(plan.order).subspan(begin, end - begin);

            std::vector<std::pair<uint32_t, Range>> written;
            for (const uint32_t i : together) {
                const auto& step = steps[i];
                const uint32_t result = step.result.index;
                if (std::holds_alternative<nn::Reshape>(step.layer)) {
                    made.insert(result);
                    continue;
                }
                if (plan.places[result].home == Home::Scratch) {
                    written.emplace_back(i, range_of(result));
                    ASSERT_EQ(written.back().second.first % 4, 0U);
                }
                if (const auto work = plan.steps[i].work) {
                    const auto axis = std::get<nn::Normalize>(step.layer).axis;
                    written.emplace_back(i, Range { *work, *work + 2 * *plan.values[result].element_count() / plan.values[result].shape[axis] });
                }
            }
            for (size_t a = 0; a < written.size(); ++a) {
                ASSERT_LE(written[a].second.second, plan.scratch);
                for (size_t b = 0; b < a; ++b) {
                    ASSERT_FALSE(overlap(written[a].second, written[b].second)) << "seed " << seed << " steps " << written[a].first << " and " << written[b].first;
                }
            }
            for (const uint32_t i : together) {
                const auto& step = steps[i];
                const uint32_t result = step.result.index;
                if (std::holds_alternative<nn::Reshape>(step.layer)) {
                    continue;
                }
                const auto* custom = std::get_if<InferenceGraph::Custom>(&step.layer);
                const bool may_overwrite = std::holds_alternative<nn::Add>(step.layer) || std::holds_alternative<nn::Map>(step.layer) || std::holds_alternative<nn::Combine>(step.layer)
                    || std::holds_alternative<nn::Softmax>(step.layer) || std::holds_alternative<nn::Normalize>(step.layer) || custom;
                if (custom) {
                    const bool takes_it = plan.places[result].home == Home::Scratch && plan.places[step.from[0].index].home == Home::Scratch && range_of(step.from[0].index) == range_of(result);
                    ASSERT_NE(plan.steps[i].copies_input, takes_it) << "seed " << seed << " step " << i;
                }
                for (const auto from : step.from) {
                    ASSERT_TRUE(made.contains(from.index)) << "seed " << seed << " step " << i << " reads value " << from.index << " of its own group or a later one";
                    if (plan.places[from.index].home != Home::Scratch) {
                        continue;
                    }
                    const auto range = range_of(from.index);
                    for (size_t at = range.first; at < range.second; ++at) {
                        ASSERT_EQ(tags[at], plan.places[from.index].root) << "seed " << seed << " step " << i << " reads value " << from.index;
                    }
                    for (const auto& [writer, over] : written) {
                        if (overlap(range, over)) {
                            ASSERT_TRUE(writer == i && may_overwrite && over == range) << "seed " << seed << ": step " << writer << " writes over what step " << i << " reads";
                            ASSERT_TRUE(!custom || from.index == step.from[0].index) << "seed " << seed << " step " << i;
                        }
                    }
                }
            }
            for (const auto& [i, range] : written) {
                const uint32_t result = steps[i].result.index;
                const bool is_result = range == range_of(result);
                std::fill(tags.begin() + static_cast<long>(range.first), tags.begin() + static_cast<long>(range.second), is_result ? result : nobody);
            }
            for (const uint32_t i : together) {
                made.insert(steps[i].result.index);
            }
        }
    }

    TEST(InferenceGraphTest, NoValueIsOverwrittenBeforeItsLastReaderInAnyBranchingGraph)
    {
        for (uint32_t seed = 0; seed < 400; ++seed) {
            std::mt19937 engine(seed);
            const auto pick = [&](size_t below) { return std::uniform_int_distribution<size_t>(0, below - 1)(engine); };

            InferenceGraph graph;
            const auto weight = [&](uint64_t out, uint64_t in) { return graph.weight(nn::TensorRequirement { "w", { out, in } }); };
            const auto in = std::vector { floats({ 1 + pick(6), 1 + pick(7) }) };
            std::vector<std::pair<InferenceGraph::Value, Shape>> made { { graph.input(in[0]), in[0].shape } };

            const size_t steps = 1 + pick(30);
            for (size_t i = 0; i < steps; ++i) {
                const auto [value, shape] = made[pick(made.size())];
                switch (pick(9)) {
                case 0: {
                    const uint64_t out = 1 + pick(9);
                    made.emplace_back(graph.add(nn::Linear { .in = static_cast<uint32_t>(shape[0]), .out = static_cast<uint32_t>(out) },
                                          { value }, { weight(out, shape[0]) }),
                        Shape { out, shape[1] });
                    break;
                }
                case 1: {
                    std::vector<InferenceGraph::Value> alike;
                    for (const auto& [other, its] : made) {
                        if (its == shape) {
                            alike.push_back(other);
                        }
                    }
                    made.emplace_back(graph.add(nn::Add {}, { value, alike[pick(alike.size())] }), shape);
                    break;
                }
                case 2:
                    made.emplace_back(graph.add(nn::Softmax { .axis = static_cast<uint32_t>(pick(2)) }, { value }), shape);
                    break;
                case 3:
                    made.emplace_back(graph.add(nn::Normalize { .axis = static_cast<uint32_t>(pick(2)), .affine = nn::NormAffine::None }, { value }), shape);
                    break;
                case 4:
                    made.emplace_back(graph.add(nn::Reshape { { shape[1], shape[0] } }, { value }), Shape { shape[1], shape[0] });
                    break;
                case 5: {
                    const auto axis = static_cast<uint32_t>(pick(2));
                    Shape one = shape;
                    one[axis] = 1;
                    made.emplace_back(graph.add(nn::Slice { .axis = axis, .count = 1 }, { value }), one);
                    break;
                }
                case 6: {
                    std::vector<std::pair<InferenceGraph::Value, Shape>> fits;
                    for (const auto& [other, its] : made) {
                        if (const auto pairing = nn::pair_shapes(shape, its)) {
                            fits.emplace_back(other, pairing->shape);
                        }
                    }
                    const auto& [other, together] = fits[pick(fits.size())];
                    made.emplace_back(graph.add(nn::Combine {}, { value, other }), together);
                    break;
                }
                case 7: {
                    const auto other = made[pick(made.size())].first;
                    made.emplace_back(graph.add(changes_its_input(), { value, other }), shape);
                    break;
                }
                default:
                    made.emplace_back(graph.add(nn::Map {}, { value }), shape);
                    break;
                }
                if (pick(8) == 0) {
                    graph.keep(made.back().first);
                }
            }
            graph.output(made.back().first);

            graph.memory_for_concurrency(0.0F);
            const auto alone = graph.plan(in);
            ASSERT_TRUE(alone) << "seed " << seed << ": " << alone.error();
            ASSERT_NO_FATAL_FAILURE(expect_no_value_is_lost(graph, *alone, seed));
            ASSERT_TRUE(std::ranges::is_sorted(alone->order));
            for (const float most : { 1.0F, 1.5F, 1000.0F }) {
                graph.memory_for_concurrency(most);
                const auto plan = graph.plan(in);
                ASSERT_TRUE(plan) << "seed " << seed << ": " << plan.error();
                ASSERT_LE(static_cast<float>(plan->scratch), most * static_cast<float>(alone->scratch));
                ASSERT_NO_FATAL_FAILURE(expect_no_value_is_lost(graph, *plan, seed));
            }
        }
    }

    TEST(InferenceGraphTest, AStepInPlaceTakesItsFirstInputAndNoOtherAndIsAsLargeAsIt)
    {
        const auto in = std::vector { floats({ 6 }) };
        const auto plan_with = [&](bool read_later, bool twice) {
            InferenceGraph graph;
            const auto input = graph.input(in[0]);
            const auto value = graph.add(nn::Map {}, { input });
            const auto other = graph.add(nn::Map {}, { input });
            const auto changed = graph.add(changes_its_input(), { value, twice ? value : other });
            graph.output(graph.add(nn::Add {}, { changed, read_later ? value : input }));
            graph.memory_for_concurrency(0.0F);
            const auto plan = graph.plan(in);
            EXPECT_TRUE(plan) << plan.error();
            return std::pair { plan->steps[2].copies_input, plan->places[changed.index].offset == plan->places[value.index].offset };
        };
        EXPECT_EQ(plan_with(false, false), (std::pair { false, true }));
        EXPECT_EQ(plan_with(true, false), (std::pair { true, false })) << "a later step reads the input";
        EXPECT_EQ(plan_with(false, true), (std::pair { true, false })) << "the step reads it a second time";

        auto shorter = changes_its_input();
        shorter.shape = [](std::span<const TensorSpec>) -> std::expected<TensorSpec, std::string> { return floats({ 5 }); };
        expect_refusal(plan_one(shorter, in), "Custom");
        expect_refusal(plan_one(shorter, {}), "Custom");
    }

    TEST(InferenceGraphTest, StepsThatNeedNothingOfEachOtherShareAGroupAndThoseOnOneStateDoNot)
    {
        InferenceGraph graph;
        const auto input = graph.input(floats({ 4, 8 }));
        std::vector<InferenceGraph::Value> branches;
        for (size_t i = 0; i < 4; ++i) {
            branches.push_back(graph.add(nn::Reduce { .axis = 1 }, { graph.add(nn::Softmax { .axis = 1 }, { graph.add(nn::Map {}, { input }) }) }));
        }
        graph.output(graph.add(nn::Concat { .axis = 0 }, branches));
        graph.memory_for_concurrency(8.0F);
        const auto wide = graph.plan(std::vector { floats({ 4, 8 }) });
        ASSERT_TRUE(wide);
        EXPECT_EQ(wide->steps[wide->order.back()].group, 3U) << "four branches of three steps and what joins them";
        graph.memory_for_concurrency(0.0F);
        const auto alone = graph.plan(std::vector { floats({ 4, 8 }) });
        EXPECT_EQ(alone->steps[alone->order.back()].group, 12U);
        EXPECT_LT(alone->scratch, wide->scratch);

        InferenceGraph kept;
        const auto state = kept.state({ 1, 3 });
        std::vector<InferenceGraph::Weight> cell { kept.weight(nn::TensorRequirement { "a", { 3, 2 } }), kept.weight(nn::TensorRequirement { "b", { 3, 3 } }) };
        const auto steps = kept.input(floats({ 5, 2 }));
        kept.output(kept.add(nn::Rnn { .hidden = 3, .width = 2 }, { steps }, cell, { state }));
        kept.output(kept.add(nn::Recall {}, {}, {}, { state }));
        const auto plan = kept.plan(std::vector { floats({ 5, 2 }) });
        ASSERT_TRUE(plan) << plan.error();
        EXPECT_LT(plan->steps[0].group, plan->steps[1].group);
    }

    TEST(InferenceGraphTest, ScansTransformsAndVolumesSayTheirShapesAndWhatTheyCannotTake)
    {
        using Portal::Graphics::KernelOp;
        expect_shape(plan_one(nn::Scan { .axis = 1 }, { floats({ 3, 700, 2 }) }), { 3, 700, 2 });
        expect_refusal(plan_one(nn::Scan { .axis = 3 }, { floats({ 3, 700, 2 }) }), "Scan");
        expect_refusal(plan_one(nn::Scan { .axis = 0, .op = KernelOp::Sub }, { floats({ 3 }) }), "Scan");

        expect_shape(plan_one(nn::Fourier { .axis = 1 }, { floats({ 3, 7, 2 }) }), { 3, 4, 2, 2 });
        expect_shape(plan_one(nn::Fourier { .axis = 0, .points = 16 }, { floats({ 5 }) }), { 9, 2 });
        expect_shape(plan_one(nn::Fourier { .axis = 1, .inverse = true }, { floats({ 3, 4, 2, 2 }) }), { 3, 6, 2 });
        expect_shape(plan_one(nn::Fourier { .axis = 0, .points = 7, .inverse = true }, { floats({ 4, 2 }) }), { 7 });
        expect_refusal(plan_one(nn::Fourier { .axis = 1, .inverse = true }, { floats({ 4, 2 }) }), "Fourier");
        expect_refusal(plan_one(nn::Fourier { .axis = 0, .inverse = true }, { floats({ 4, 3 }) }), "Fourier");
        expect_refusal(plan_one(nn::Fourier { .axis = 0, .inverse = true }, { floats({ 1, 2 }) }), "Fourier");
        expect_refusal(plan_one(nn::Fourier { .axis = 0, .points = 70000 }, { floats({ 4 }) }), "Fourier");
        expect_shape(plan_one(nn::Fourier { .axis = 0, .points = 1U << 17U }, { floats({ 4 }) }), { (1U << 16U) + 1, 2 });

        const nn::Conv3d layer { .c_in = 4, .c_out = 6, .groups = 2, .depth = { .kernel = 3, .pad = 1 }, .height = { .kernel = 2, .stride = 2 }, .width = { .kernel = 2, .dilation = 3 } };
        expect_shape(plan_one(layer, { floats({ 2, 4, 5, 8, 9 }) }, { { 6, 2, 3, 2, 2 }, { 6 } }), { 2, 6, 5, 4, 6 });
        expect_refusal(plan_one(layer, { floats({ 2, 4, 5, 8, 9 }) }, { { 6, 4, 3, 2, 2 } }), "Conv3d");
        expect_refusal(plan_one(layer, { floats({ 2, 4, 5, 8, 3 }) }, { { 6, 2, 3, 2, 2 } }), "Conv3d");
        expect_shape(plan_one(nn::Pool { .width = { .kernel = 3, .stride = 2, .pad = 1 }, .average = true }, { floats({ 4, 1, 1, 9 }) }), { 4, 1, 1, 5 });
        expect_refusal(plan_one(nn::Pool { .width = { .kernel = 3 } }, { floats({ 4, 1, 1, 2 }) }), "Pool");
        expect_refusal(plan_one(nn::Pool { .width = { .kernel = 3, .stride = 0 } }, { floats({ 4, 1, 1, 9 }) }), "Pool");
        expect_shape(plan_one(nn::Fourier { .axis = 0, .points = 6, .inverse = true, .complex = true }, { floats({ 9, 3, 2 }) }), { 6, 3, 2 });
        expect_refusal(plan_one(nn::Fourier { .axis = 0, .complex = true }, { floats({ 9, 3 }) }), "Fourier");
        expect_refusal(plan_one(nn::Scan { .axis = 0, .places = true }, { floats({ 9 }) }), "Scan");
        expect_shape(plan_one(nn::Sort { .axis = 1 }, { floats({ 3, 700, 2 }) }), { 3, 700, 2 });
        expect_refusal(plan_one(nn::Sort { .axis = 3 }, { floats({ 3, 700, 2 }) }), "Sort");
        expect_shape(plan_one(nn::Gather { .axis = 1 }, { floats({ 3, 7, 2 }), floats({ 1, 9, 1 }) }), { 3, 9, 2 });
        expect_shape(plan_one(nn::Gather { .axis = 0 }, { floats({ 7, 1 }), floats({ 2, 5 }) }), { 2, 5 });
        expect_refusal(plan_one(nn::Gather { .axis = 1 }, { floats({ 3, 7, 2 }), floats({ 4, 9, 1 }) }), "Gather");
        expect_shape(plan_one(nn::Scatter { .axis = 1 }, { floats({ 3, 7, 2 }), floats({ 1, 9, 1 }), floats({ 3, 9, 2 }) }), { 3, 7, 2 });
        expect_refusal(plan_one(nn::Scatter { .axis = 1 }, { floats({ 3, 7, 2 }), floats({ 1, 8, 1 }), floats({ 3, 9, 2 }) }), "Scatter");
        expect_refusal(plan_one(nn::Scatter { .axis = 1 }, { floats({ 3, 7, 2 }), floats({ 1, 9, 1 }), floats({ 1, 9, 2 }) }), "Scatter");
        expect_refusal(plan_one(nn::Scatter { .axis = 2 }, { floats({ 3, 7, 2 }), floats({ 3, 1, 4 }), floats({ 3, 7, 4 }) }), "Scatter");
        expect_refusal(plan_one(nn::Scatter { .axis = 1, .op = Portal::Graphics::KernelOp::Scale }, { floats({ 3, 7, 2 }), floats({ 1, 9, 1 }), floats({ 3, 9, 2 }) }), "Scatter");
        expect_refusal(plan_one(nn::Gather { .axis = 0 }, { floats({ 3, 7 }), floats({ 9 }) }), "Gather");
        expect_shape(plan_one(nn::Pool { .width = { .kernel = 2, .stride = 2 }, .rounds_up = true }, { floats({ 4, 1, 1, 9 }) }), { 4, 1, 1, 5 });
        expect_shape(plan_one(nn::Pool { .width = { .kernel = 1, .stride = 4 }, .rounds_up = true }, { floats({ 4, 1, 1, 8 }) }), { 4, 1, 1, 2 });
        expect_shape(plan_one(nn::ConvTranspose { .c_in = 2, .c_out = 4, .groups = 2, .width = { .kernel = 4, .stride = 3 }, .height = { .kernel = 3, .stride = 2 }, .depth = { .kernel = 2 } },
                         { floats({ 1, 2, 3, 6, 5 }) }, { { 2, 2, 2, 3, 4 } }), { 1, 4, 4, 13, 16 });
        expect_shape(plan_one(nn::Rnn { .hidden = 8, .width = 5 }, { floats({ 4, 3, 5 }) }, { { 8, 5 }, { 8, 8 }, { 8 }, { 8 } }, { { 4, 1, 8 } }), { 4, 3, 8 });
    }

    TEST(InferenceGraphTest, AStreamCutsWhatGrowsToTheResultsAskedForAndLeavesTheRest)
    {
        InferenceGraph graph;
        const auto input = graph.input(floats({ 1, 0 }));
        const auto frames = graph.add(nn::Reshape { { 0, 4 } }, { input });
        const auto total = graph.add(nn::Reduce { .axis = 0 }, { frames });
        const auto flat = graph.add(nn::Reshape { { 0, 2 } }, { graph.add(nn::Map {}, { frames }) });
        graph.output(frames);
        graph.output(total);
        graph.output(flat);
        graph.keep(frames);
        EXPECT_FALSE(graph.streamed());
        graph.stream(input, { .hop_size = 4, .after = 4, .context = 2 });

        ASSERT_TRUE(graph.streamed());
        EXPECT_EQ(graph.streamed()->input.index, input.index);
        EXPECT_EQ(graph.streamed()->settings.context, 2U);
        ASSERT_EQ(graph.streamed()->cuts.size(), 2U) << "one for each size a result has";
        EXPECT_NE(graph.outputs()[0].index, frames.index);
        EXPECT_EQ(graph.outputs()[0].index, graph.kept()[0].index);
        EXPECT_EQ(graph.outputs()[1].index, total.index);

        std::vector<uint32_t> numbers(graph.number_count());
        for (const auto& cut : graph.streamed()->cuts) {
            numbers[cut.first.index] = 2 * cut.size;
            numbers[cut.count.index] = 3 * cut.size;
        }
        const auto plan = graph.plan(std::vector { floats({ 1, 28 }) }, numbers);
        ASSERT_TRUE(plan) << plan.error();
        EXPECT_EQ(plan->values[graph.outputs()[0].index].shape, (Shape { 3, 4 }));
        EXPECT_EQ(plan->values[graph.outputs()[1].index].shape, (Shape { 4 }));
        EXPECT_EQ(plan->values[graph.outputs()[2].index].shape, (Shape { 6, 2 }));
    }

    TEST(InferenceGraphTest, AStreamTheGraphCannotBeIsRefused)
    {
        const auto refused = [](const Shape& shape, InferenceGraph::Stream settings, std::optional<InferenceGraph::StateUse> state = std::nullopt) {
            InferenceGraph graph;
            const auto input = graph.input(floats(shape));
            auto value = graph.add(nn::Reshape { { 0, 4 } }, { input });
            if (state) {
                std::vector<InferenceGraph::Weight> cell;
                for (const Shape& its : { Shape { 16, 4 }, Shape { 16, 4 }, Shape { 16 }, Shape { 16 } }) {
                    cell.push_back(graph.weight(nn::TensorRequirement { "w", its }));
                }
                value = graph.add(nn::Lstm { .hidden = 4 }, { value }, cell, { graph.state({ 2, 4 }, *state) });
            }
            graph.output(value);
            try {
                graph.stream(input, settings);
            } catch (const std::invalid_argument&) {
                EXPECT_FALSE(graph.streamed());
                return true;
            }
            return false;
        };
        using Use = InferenceGraph::StateUse;
        EXPECT_FALSE(refused({ 0 }, { .hop_size = 4, .after = 4 }));
        EXPECT_FALSE(refused({ 0 }, { .hop_size = 4, .after = 4, .context = 3 }));
        EXPECT_FALSE(refused({ 1, 8 }, { .hop_size = 8, .after = 8 }));
        EXPECT_FALSE(refused({ 0 }, { .hop_size = 4, .after = 4 }, Use::Carried));
        EXPECT_FALSE(refused({ 0 }, { .hop_size = 4, .after = 4, .context = 3 }, Use::Fresh));

        EXPECT_TRUE(refused({ 0 }, {}));
        EXPECT_TRUE(refused({ 0 }, { .hop_size = 4 }));
        EXPECT_TRUE(refused({ 0 }, { .hop_size = 4, .after = 4, .max_results = 0 }));
        EXPECT_TRUE(refused({ 0 }, { .hop_size = 4, .before = 4, .after = 4 })) << "the first run has a result too many";
        EXPECT_TRUE(refused({ 0 }, { .hop_size = 3, .after = 4 })) << "the steps do not fit the graph";
        EXPECT_FALSE(refused({ 2, 0 }, { .hop_size = 4, .after = 4 })) << "two channels";
        EXPECT_TRUE(refused({ 0, 0 }, { .hop_size = 4, .after = 4 })) << "two lengths that vary";
        EXPECT_TRUE(refused({ 2, 0 }, { .hop_size = 4, .after = 4, .axis = 0 })) << "an axis that is not the one that varies";
        EXPECT_TRUE(refused({ 2, 8 }, { .hop_size = 8, .after = 8 })) << "a fixed shape that does not say its axis";
        EXPECT_FALSE(refused({ 2, 8 }, { .hop_size = 8, .after = 8, .axis = 1 }));
        EXPECT_TRUE(refused({ 1, 8 }, { .hop_size = 4, .after = 4 })) << "a fixed length that is not read whole";
        EXPECT_TRUE(refused({ 1, 8 }, { .hop_size = 8, .after = 8, .context = 1 }));
        EXPECT_TRUE(refused({ 0 }, { .hop_size = 4, .after = 4, .context = 3 }, Use::Carried));
        EXPECT_TRUE(refused({ 0 }, { .hop_size = 4, .after = 4 }, Use::Fresh));

        InferenceGraph graph;
        const auto input = graph.input(floats({ 1, 0 }));
        const auto total = graph.add(nn::Reduce { .axis = 1 }, { input });
        graph.output(total);
        EXPECT_THROW(graph.stream(total, { .hop_size = 4, .after = 4 }), std::invalid_argument);
        EXPECT_THROW(graph.stream(input, { .hop_size = 4, .after = 4 }), std::invalid_argument) << "nothing grows";
        graph.output(graph.add(nn::Reshape { { 0, 4 } }, { input }));
        graph.stream(input, { .hop_size = 4, .after = 4 });
        EXPECT_THROW(graph.stream(input, { .hop_size = 4, .after = 4 }), std::invalid_argument) << "declared already";
    }

    /** How a graph over [1, 1, samples] made by build reads a stream, or why it cannot be said. */
    std::expected<InferenceGraph::Stream, std::string> settings_of(const std::function<InferenceGraph::Value(InferenceGraph&, InferenceGraph::Value)>& build)
    {
        InferenceGraph graph;
        const auto input = graph.input(floats({ 1, 1, 0 }));
        graph.output(build(graph, input));
        auto settings = graph.stream_settings(input);
        if (settings) {
            EXPECT_NO_THROW(graph.stream(input, *settings)) << "what was worked out describes the graph";
        }
        return settings;
    }

    InferenceGraph::Value layered(InferenceGraph& graph, InferenceGraph::Value from, const nn::Conv1d& layer)
    {
        return graph.add(layer, { from }, { graph.weight(nn::TensorRequirement { "w", { layer.c_out, layer.c_in, layer.kernel } }) });
    }

    TEST(InferenceStreamSettingsTest, StridesWindowsAndPaddingSayHowAStreamIsRead)
    {
        using Graph = InferenceGraph;
        using Value = InferenceGraph::Value;
        using Stream = InferenceGraph::Stream;
        const auto expect = [](const std::expected<Stream, std::string>& got, const Stream& want) {
            ASSERT_TRUE(got) << got.error();
            EXPECT_EQ(*got, want) << std::format("{} {} {} {}", got->hop_size, got->before, got->after, got->context);
        };
        expect(settings_of([](Graph& graph, Value in) { return layered(graph, in, { .c_in = 1, .c_out = 4, .kernel = 400, .stride = 160 }); }),
            { .hop_size = 160, .after = 400 });
        expect(settings_of([](Graph& graph, Value in) {
            return layered(graph, layered(graph, in, { .c_in = 1, .c_out = 4, .kernel = 10, .stride = 5 }), { .c_in = 4, .c_out = 2, .kernel = 3, .stride = 2, .dilation = 2 });
        }),
            { .hop_size = 10, .after = 30 });
        expect(settings_of([](Graph& graph, Value in) { return layered(graph, in, { .c_in = 1, .c_out = 1, .kernel = 5, .pad = 2 }); }),
            { .hop_size = 1, .after = 1, .context = 2 });
        expect(settings_of([](Graph& graph, Value in) {
            return layered(graph, layered(graph, in, { .c_in = 1, .c_out = 4, .kernel = 16, .stride = 4, .pad = 6 }), { .c_in = 4, .c_out = 2, .kernel = 3, .pad = 1 });
        }),
            { .hop_size = 4, .after = 4, .context = 3 });
        expect(settings_of([](Graph& graph, Value in) { return graph.add(nn::Reshape { { 0, 32 } }, { in }); }), { .hop_size = 32, .after = 32 });
        expect(settings_of([](Graph& graph, Value in) {
            const auto frames = graph.add(nn::Reshape { { 0, 32 } }, { in });
            return graph.add(nn::Reduce { .axis = 1 }, { frames });
        }),
            { .hop_size = 32, .after = 32 });
        expect(settings_of([](Graph& graph, Value in) {
            const auto turned = graph.add(nn::Permute { { 1, 0 } }, { graph.add(nn::Reshape { { 4, 0 } }, { layered(graph, in, { .c_in = 1, .c_out = 4, .kernel = 8, .stride = 8 }) }) });
            return graph.add(nn::Softmax { .axis = 1 }, { turned });
        }),
            { .hop_size = 8, .after = 8 });
    }

    TEST(InferenceStreamSettingsTest, WhatHasToSeeTheWholeSignalIsNamedWithItsStep)
    {
        using Graph = InferenceGraph;
        using Value = InferenceGraph::Value;
        const auto refuses = [](const std::function<Value(Graph&, Value)>& build, std::string_view layer) {
            const auto got = settings_of(build);
            ASSERT_FALSE(got) << layer;
            EXPECT_NE(got.error().find(std::format(", {}, ", layer)), std::string::npos) << got.error();
        };
        const auto steps = [](Graph& graph, Value in) { return graph.add(nn::Reshape { { 0, 8 } }, { in }); };
        const auto across = [steps](Graph& graph, Value in) { return graph.add(nn::Permute { { 1, 0 } }, { steps(graph, in) }); };
        refuses([&](Graph& graph, Value in) { const auto x = across(graph, in); return graph.add(nn::AttentionScores {}, { x, x }); }, "AttentionScores");
        refuses([&](Graph& graph, Value in) { return graph.add(nn::Softmax { .axis = 0 }, { steps(graph, in) }); }, "Softmax");
        refuses([&](Graph& graph, Value in) { return graph.add(nn::Normalize { .axis = 2, .affine = nn::NormAffine::None }, { in }); }, "Normalize");
        refuses([&](Graph& graph, Value in) { return graph.add(nn::Reduce { .axis = 2 }, { in }); }, "Reduce");
        refuses([&](Graph& graph, Value in) { return graph.add(nn::Scan { .axis = 2 }, { in }); }, "Scan");
        refuses([&](Graph& graph, Value in) { return graph.add(nn::Slice { .axis = 2, .count = 4 }, { in }); }, "Slice");
        refuses([&](Graph& graph, Value in) { return graph.add(nn::Combine {}, { in, graph.add(nn::Positions { .like = 2 }, { in }) }); }, "Combine");
        refuses([&](Graph& graph, Value in) { return graph.add(nn::Resize { .height = 1, .width = 16 }, { in }); }, "Resize");
        refuses([&](Graph& graph, Value in) {
            return graph.add(Graph::Custom { .shape = [](std::span<const TensorSpec> inputs) -> std::expected<TensorSpec, std::string> { return inputs[0]; },
                                 .stages = [](const Graph::CustomCall&) { return std::vector<DependencyStage> {}; } },
                { in });
        },
            "Custom");
        refuses([&](Graph& graph, Value in) {
            const auto named = [&](Shape shape) { return graph.weight(nn::TensorRequirement { "w", std::move(shape) }); };
            const auto first = named({ 24, 8 });
            return graph.add(nn::Gru { .hidden = 8, .reverse = true }, { steps(graph, in) }, { first, named({ 24, 8 }) }, { graph.state({ 1, 8 }) });
        },
            "Gru");

        InferenceGraph fixed;
        const auto window = fixed.input(floats({ 1, 1, 512 }));
        fixed.output(fixed.add(nn::Map {}, { window }));
        EXPECT_FALSE(fixed.stream_settings(window));
        EXPECT_THROW(fixed.stream(window), std::invalid_argument);
        EXPECT_FALSE(fixed.stream_settings(fixed.outputs().front())) << "not an input";
    }

    TEST(InferenceGraphTest, ALimitIsACountMadeBeforeTheStepItLimits)
    {
        InferenceGraph graph;
        const auto in = graph.input(floats({ 8, 2 }));
        const auto two = graph.input(floats({ 2 }));
        const auto early = graph.add(nn::Map {}, { in });
        const auto total = graph.add(nn::Reduce { .axis = 0 }, { graph.add(nn::Reshape { { 16 } }, { in }) });
        const auto late = graph.add(nn::Map {}, { in });
        graph.output(early);
        graph.output(late);
        EXPECT_THROW(graph.limit(in, total), std::invalid_argument) << "an input is made by no step";
        EXPECT_THROW(graph.limit(early, total), std::invalid_argument) << "the count comes later";
        EXPECT_THROW(graph.limit(late, InferenceGraph::Value { 99 }), std::invalid_argument);

        graph.limit(late, total);
        graph.drop_unread();
        const std::array specs { floats({ 8, 2 }), floats({ 2 }) };
        const auto plan = graph.plan(specs);
        ASSERT_TRUE(plan) << plan.error();
        uint32_t counted = 0;
        uint32_t limited = 0;
        for (size_t i = 0; i < graph.steps().size(); ++i) {
            counted = graph.steps()[i].result.index == total.index ? plan->steps[i].group : counted;
            limited = graph.steps()[i].result.index == late.index ? plan->steps[i].group : limited;
        }
        EXPECT_LT(counted, limited) << "nothing but the limit reads the count";

        graph.limit(late, total, 2);
        EXPECT_FALSE(graph.plan(specs)) << "there is no such axis";
        graph.limit(late, two);
        EXPECT_FALSE(graph.plan(specs)) << "two numbers are not a count";
    }

} // namespace
} // namespace MayaFlux::Test
