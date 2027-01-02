#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include <fstream>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Executors/InferenceExecutionContext.hpp"
#include "MayaFlux/Yantra/Inference/InferenceOperation.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::InferenceExecutionContext;
    using Yantra::InferenceGraph;

    struct StateRun {
        std::vector<std::pair<std::vector<uint64_t>, std::vector<float>>> in;
        std::vector<std::pair<std::vector<uint64_t>, std::vector<float>>> out;
    };

    std::string state_model(const std::string& name) { return "tests/models/state/" + name + ".pt2"; }

    std::vector<StateRun> state_runs(const std::string& name)
    {
        std::ifstream shapes("tests/models/state/" + name + ".txt");
        std::ifstream values("tests/models/state/" + name + ".ref", std::ios::binary);
        std::vector<StateRun> runs;
        for (std::string line; std::getline(shapes, line);) {
            std::istringstream words(line);
            std::string kind;
            words >> kind;
            if (kind == "run") {
                runs.emplace_back();
                continue;
            }
            const std::vector<uint64_t> shape { std::istream_iterator<uint64_t>(words), {} };
            std::vector<float> held(std::accumulate(shape.begin(), shape.end(), uint64_t { 1 }, std::multiplies {}));
            values.read(reinterpret_cast<char*>(held.data()), static_cast<std::streamsize>(held.size() * sizeof(float)));
            EXPECT_TRUE(values.good()) << name;
            (kind == "in" ? runs.back().in : runs.back().out).emplace_back(shape, std::move(held));
        }
        return runs;
    }

    void expect_runs(InferenceExecutionContext& context, const std::vector<StateRun>& runs, float tolerance = 3.0e-5F)
    {
        const auto inputs = context.graph().inputs();
        const auto outputs = context.graph().outputs();
        ASSERT_FALSE(runs.empty());
        for (size_t r = 0; r < runs.size(); ++r) {
            ASSERT_EQ(inputs.size(), runs[r].in.size());
            for (size_t i = 0; i < inputs.size(); ++i) {
                context.set(inputs[i], runs[r].in[i].first, runs[r].in[i].second);
            }
            context.record();
            for (size_t o = 0; o < outputs.size(); ++o) {
                SCOPED_TRACE(std::format("run {}, output {}", r, o));
                const auto got = context.read(outputs[o]);
                const auto& want = runs[r].out[o].second;
                ASSERT_EQ(got.size(), want.size());
                const float most = std::max(1.0e-3F, std::abs(*std::ranges::max_element(want, {}, [](float value) { return std::abs(value); })));
                for (size_t k = 0; k < got.size(); ++k) {
                    ASSERT_NEAR(got[k], want[k], tolerance * most) << "element " << k;
                }
            }
        }
    }

    class ModelStateGpuTest : public GpuDispatch::GpuDispatchFixture<true> { };

    class WrittenBuffersGpuTest : public ModelStateGpuTest, public ::testing::WithParamInterface<std::string> { };

    TEST_P(WrittenBuffersGpuTest, AModelsOwnBuffersGoOnFromRunToRunAndBeginAgain)
    {
        const auto model = Yantra::read_exported_model(state_model(GetParam()));
        ASSERT_TRUE(model) << model.error();
        InferenceExecutionContext context(*model);
        const auto runs = state_runs(GetParam());
        ASSERT_NO_FATAL_FAILURE(expect_runs(context, runs));
        context.reset_state();
        ASSERT_NO_FATAL_FAILURE(expect_runs(context, runs)) << "after starting again";
    }

    INSTANTIATE_TEST_SUITE_P(Known, WrittenBuffersGpuTest, ::testing::Values("fixed_cache", "buffers", "buffers_lowered", "ring"), [](const auto& info) { return info.param; });

    class GrowingCacheGpuTest : public ModelStateGpuTest, public ::testing::WithParamInterface<std::string> { };

    TEST_P(GrowingCacheGpuTest, AnInputThatGrowsBeginsWithNothingAndNeedsNothingSet)
    {
        auto model = Yantra::read_exported_model(state_model(GetParam()));
        ASSERT_TRUE(model) << model.error();
        const auto inputs = model->graph.inputs();
        const auto outputs = model->graph.outputs();
        for (size_t i = 1; i < inputs.size(); ++i) {
            model->graph.carry(inputs[i], outputs[i]);
        }
        InferenceExecutionContext context(*model);
        const auto runs = state_runs(GetParam());
        ASSERT_NO_FATAL_FAILURE(expect_runs(context, runs));
        context.reset_state();
        ASSERT_NO_FATAL_FAILURE(expect_runs(context, runs)) << "after starting again";
    }

    TEST_P(GrowingCacheGpuTest, WhatItHoldsStaysWhenARunIsPreparedFirstOrTheCacheIsTakenOut)
    {
        auto model = Yantra::read_exported_model(state_model(GetParam()));
        ASSERT_TRUE(model) << model.error();
        const auto inputs = model->graph.inputs();
        const auto outputs = model->graph.outputs();
        for (size_t i = 1; i < inputs.size(); ++i) {
            model->graph.carry(inputs[i], outputs[i]);
        }
        InferenceExecutionContext context(*model);
        const auto runs = state_runs(GetParam());
        std::vector<std::shared_ptr<Kakshya::TensorContainer>> caches;
        for (const auto& run : runs) {
            context.set(inputs[0], run.in[0].first, run.in[0].second);
            context.prepare();
            context.record();
            caches.push_back(context.tensor(outputs[1]));
        }
        for (size_t r = 0; r < runs.size(); ++r) {
            const auto got = *caches[r]->get_data().to_vector<float>();
            const auto& want = runs[r].out[1].second;
            ASSERT_EQ(got.size(), want.size()) << "run " << r;
            for (size_t k = 0; k < got.size(); ++k) {
                ASSERT_NEAR(got[k], want[k], 2.0e-4F) << "run " << r << ", element " << k;
            }
        }
    }

    INSTANTIATE_TEST_SUITE_P(Known, GrowingCacheGpuTest, ::testing::Values("growing_attention", "growing_cache"), [](const auto& info) { return info.param; });

    TEST_F(ModelStateGpuTest, ABufferWrittenInPartIsChangedWhereItLies)
    {
        const auto model = Yantra::read_exported_model(state_model("ring"));
        ASSERT_TRUE(model) << model.error();
        InferenceExecutionContext context(*model);
        const auto& graph = context.graph();
        std::vector<Kakshya::TensorSpec> specs = graph.input_specs();
        const auto plan = graph.plan(specs);
        ASSERT_TRUE(plan) << plan.error();
        size_t in_state = 0;
        for (const auto& step : graph.steps()) {
            if (std::holds_alternative<Yantra::TensorKernels::Scatter>(step.layer) || std::holds_alternative<Yantra::TensorKernels::Recall>(step.layer)) {
                EXPECT_EQ(plan->places[step.result.index].home, Yantra::InferencePlan::Home::State);
                ++in_state;
            }
        }
        EXPECT_EQ(in_state, 2U);
    }

    TEST_F(ModelStateGpuTest, RootMeanSquaresAndRotationsAreOneStepEach)
    {
        const auto model = Yantra::read_exported_model(state_model("fixed_cache"));
        ASSERT_TRUE(model) << model.error();
        size_t turned = 0;
        size_t normal = 0;
        size_t reduced = 0;
        for (const auto& step : model->graph.steps()) {
            turned += std::holds_alternative<Yantra::TensorKernels::Rotate>(step.layer) ? 1 : 0;
            reduced += std::holds_alternative<Yantra::TensorKernels::Reduce>(step.layer) ? 1 : 0;
            if (const auto* layer = std::get_if<Yantra::TensorKernels::Normalize>(&step.layer)) {
                EXPECT_FALSE(layer->centred);
                EXPECT_EQ(layer->affine, Yantra::TensorKernels::NormAffine::Along) << "its weight goes with it";
                ++normal;
            }
        }
        EXPECT_EQ(turned, 4U) << "queries and keys of two layers";
        EXPECT_EQ(normal, 5U);
        EXPECT_EQ(reduced, 1U) << "how many tokens there are, counted once";
    }

    using StateTensor = std::shared_ptr<Kakshya::TensorContainer>;

    /** Where in the sequence the tokens of a run go. */
    struct TokenPlaces {
        std::vector<uint32_t> at;
    };

    Yantra::Datum<StateTensor> state_input(const StateRun& run)
    {
        Yantra::Datum<StateTensor> out(std::make_shared<Kakshya::TensorContainer>(*Kakshya::TensorData::from_values<float>(run.in[0].second, run.in[0].first)));
        if (run.in.size() > 1) {
            out.facets.set(TokenPlaces { .at = { run.in[1].second.begin(), run.in[1].second.end() } });
        }
        return out;
    }

    void expect_answer(const StateTensor& got, const StateRun& run)
    {
        ASSERT_NE(got, nullptr);
        const auto values = *got->get_data().to_vector<float>();
        const auto& want = run.out[0].second;
        ASSERT_EQ(values.size(), want.size());
        for (size_t i = 0; i < want.size(); ++i) {
            ASSERT_NEAR(values[i], want[i], 1.0e-4F) << "element " << i;
        }
    }

    TEST_F(ModelStateGpuTest, AnOperationKeepsStateOnlyWhereItsSettingsSaySo)
    {
        const auto runs = state_runs("fixed_cache");
        Yantra::TensorInferenceOperation model({ {}, state_model("fixed_cache") });
        model.feed(1, &TokenPlaces::at);
        for (int again = 0; again < 2; ++again) {
            ASSERT_NO_FATAL_FAILURE(expect_answer(model.apply_operation(state_input(runs[0])).data, runs[0])) << "anew every time";
        }
        model.set_config(Yantra::InferenceConfig { .model_path = state_model("fixed_cache"), .keeps_state = true });
        for (int again = 0; again < 2; ++again) {
            for (size_t r = 0; r < runs.size(); ++r) {
                SCOPED_TRACE(std::format("run {}, time {}", r, again));
                ASSERT_NO_FATAL_FAILURE(expect_answer(model.apply_operation(state_input(runs[r])).data, runs[r]));
            }
            model.reset_state();
        }
    }

    TEST_F(ModelStateGpuTest, AnOperationCarriesWhatItsModelGivesBack)
    {
        const auto runs = state_runs("growing_cache");
        Yantra::TensorInferenceOperation model({ {}, state_model("growing_cache") });
        for (size_t i = 1; i < 5; ++i) {
            model.carry(i, i);
        }
        for (int again = 0; again < 2; ++again) {
            for (size_t r = 0; r < runs.size(); ++r) {
                SCOPED_TRACE(std::format("run {}, time {}", r, again));
                ASSERT_TRUE(model.submit(state_input(runs[r])));
                auto answer = model.collect();
                for (int attempt = 0; attempt < 5000 && !answer; ++attempt) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    answer = model.collect();
                }
                ASSERT_TRUE(answer);
                ASSERT_NO_FATAL_FAILURE(expect_answer(answer->data, runs[r]));
            }
            model.reset_state();
        }
        model.carry(7, 1);
        EXPECT_THROW(std::ignore = model.apply_operation(state_input(runs[0])), std::runtime_error);
    }

    /** What a step of attention is given of those before it, as flat numbers. */
    struct FlatPast {
        std::vector<float> keys;
        std::vector<float> values;
    };

    TEST_F(ModelStateGpuTest, AFlatListOfNumbersFillsTheShapeAnInputHas)
    {
        const auto runs = state_runs("growing_attention");
        Yantra::TensorInferenceOperation model({ {}, state_model("growing_attention") });
        model.feed(1, &FlatPast::keys);
        model.feed(2, &FlatPast::values);
        model.attach([](InferenceExecutionContext& context) { return FlatPast { .keys = context.read(context.graph().outputs()[1]), .values = {} }; });
        auto input = state_input(runs[1]);
        input.facets.set(FlatPast { .keys = runs[0].out[1].second, .values = runs[0].out[2].second });
        ASSERT_NO_FATAL_FAILURE(expect_answer(model.apply_operation(input).data, runs[1]));
        input.facets.set(FlatPast { .keys = std::vector<float>(17, 1.0F), .values = runs[0].out[2].second });
        EXPECT_THROW(std::ignore = model.apply_operation(input), std::runtime_error) << "no whole rows";
    }

} // namespace
} // namespace MayaFlux::Test
