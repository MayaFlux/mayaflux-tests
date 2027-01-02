#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include <fstream>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Inference/InferenceOperation.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::InferenceConfig;
    using Yantra::InferenceExecutionContext;
    using Yantra::InferenceGraph;
    using Yantra::ModelLayer;
    using LayerTensor = std::shared_ptr<Kakshya::TensorContainer>;

    /** A tensor that PyTorch's hooks saw a layer give. The first of a reference is the input. */
    struct Hooked {
        std::string layer;
        std::string kind;
        size_t call {};
        std::vector<uint64_t> shape;
        std::vector<float> values;
    };

    std::string layers_model(const std::string& name) { return "tests/models/layers/" + name + ".pt2"; }

    std::vector<Hooked> hooked_reference(const std::string& name)
    {
        std::ifstream shapes("tests/models/layers/" + name + ".txt");
        std::ifstream values("tests/models/layers/" + name + ".ref", std::ios::binary);
        std::vector<Hooked> out;
        for (std::string line; std::getline(shapes, line);) {
            std::istringstream words(line);
            auto& one = out.emplace_back();
            words >> one.layer >> one.kind >> one.call;
            one.shape.assign(std::istream_iterator<uint64_t>(words), {});
            one.values.resize(std::accumulate(one.shape.begin(), one.shape.end(), uint64_t { 1 }, std::multiplies {}));
            values.read(reinterpret_cast<char*>(one.values.data()), static_cast<std::streamsize>(one.values.size() * sizeof(float)));
            EXPECT_TRUE(values.good()) << name;
        }
        return out;
    }

    bool agrees(const std::vector<float>& got, const Hooked& want)
    {
        return got.size() == want.values.size() && std::ranges::equal(got, want.values, [](float a, float b) { return std::abs(a - b) <= 2.0e-5F * std::max(1.0F, std::abs(b)); });
    }

    class ModelLayersGpuTest : public GpuDispatch::GpuDispatchFixture<true> { };

    TEST_F(ModelLayersGpuTest, EveryLayerGivesWhatPyTorchsHooksSee)
    {
        for (const std::string name : { "mixed", "words" }) {
            SCOPED_TRACE(name);
            const auto reference = hooked_reference(name);
            const auto layers = Yantra::read_exported_layers(layers_model(name));
            ASSERT_TRUE(layers) << layers.error();
            std::vector<std::string> names;
            std::ranges::transform(*layers, std::back_inserter(names), &ModelLayer::name);
            const auto model = Yantra::read_exported_model(layers_model(name), InferenceGraph::StateUse::Fresh, names);
            ASSERT_TRUE(model) << model.error();
            InferenceExecutionContext context(*model);
            context.set(context.graph().inputs().front(), reference[0].shape, reference[0].values);
            context.record();

            size_t compared = 0;
            for (const auto& layer : *layers) {
                SCOPED_TRACE(layer.name);
                std::vector<const Hooked*> wanted;
                for (const auto& one : reference) {
                    if (one.layer == layer.name) {
                        EXPECT_EQ(one.kind, layer.kind);
                        EXPECT_EQ(one.shape.size(), layer.shapes.front().size());
                        EXPECT_LT(one.call, layer.calls);
                        wanted.push_back(&one);
                    }
                }
                ASSERT_FALSE(wanted.empty());
                const auto values = context.graph().named(layer.name);
                EXPECT_EQ(values.size(), layer.shapes.size());
                ASSERT_LE(values.size(), wanted.size());
                ASSERT_GE(values.size(), layer.calls);
                auto next = wanted.begin();
                for (const auto value : values) {
                    const auto got = context.read(value);
                    next = std::find_if(next, wanted.end(), [&](const Hooked* one) { return context.spec(value)->shape == one->shape && agrees(got, *one); });
                    ASSERT_NE(next, wanted.end()) << "what it gives is not what PyTorch saw";
                    ++next;
                    ++compared;
                }
            }
            EXPECT_GE(compared, layers->size());
            const auto plain = Yantra::read_exported_model(layers_model(name));
            EXPECT_LT(plain->graph.steps().size(), model->graph.steps().size()) << "nothing is kept that nobody asks for";
            EXPECT_TRUE(plain->graph.names().empty());
            InferenceExecutionContext unasked(*plain);
            unasked.set(unasked.graph().inputs().front(), reference[0].shape, reference[0].values);
            unasked.record();
            const auto want = unasked.read(unasked.graph().outputs().front());
            const auto got = context.read(context.graph().outputs().front());
            ASSERT_EQ(got.size(), want.size());
            for (size_t i = 0; i < want.size(); ++i) {
                ASSERT_NEAR(got[i], want[i], 2.0e-5F * std::max(1.0F, std::abs(want[i])));
            }
        }
    }

    TEST_F(ModelLayersGpuTest, TheListSaysHowTheModelIsBuilt)
    {
        const auto layers = *Yantra::read_exported_layers(layers_model("mixed"));
        const auto block = std::ranges::find(layers, "block", &ModelLayer::name);
        ASSERT_NE(block, layers.end());
        EXPECT_EQ(block->kind, "Block");
        EXPECT_EQ(block->depth, 0U);
        EXPECT_EQ(block->calls, 2U);
        EXPECT_EQ(block->shapes, (std::vector<std::vector<uint64_t>> { { 1, 12, 8 }, { 1, 12, 8 } }));
        EXPECT_EQ((block + 1)->name, "block.wide");
        EXPECT_EQ((block + 1)->depth, 1U);

        const auto words = *Yantra::read_exported_layers(layers_model("words"));
        EXPECT_EQ(std::ranges::count(words, "LlamaDecoderLayer", &ModelLayer::kind), 2);
        EXPECT_EQ(std::ranges::find(words, "LlamaDecoderLayer", &ModelLayer::kind)->shapes.front(), (std::vector<uint64_t> { 1, 0, 32 })) << "0 for a length that varies";
        EXPECT_FALSE(Yantra::read_exported_layers("tests/models/layers/nowhere.pt2"));
    }

    TEST_F(ModelLayersGpuTest, ALayerTheModelDoesNotHaveIsRefusedWithThoseThatSoundLikeIt)
    {
        const auto model = Yantra::read_exported_model(layers_model("words"), InferenceGraph::StateUse::Fresh, { "layers.0.mlp" });
        ASSERT_FALSE(model);
        EXPECT_NE(model.error().find("no layer 'layers.0.mlp'"), std::string::npos) << model.error();
        EXPECT_NE(model.error().find("'model.model.layers.0.mlp'"), std::string::npos) << model.error();
    }

    TEST_F(ModelLayersGpuTest, AnOperationLeavesItsLayersOnTheFacets)
    {
        const auto reference = hooked_reference("words");
        InferenceConfig config { .model_path = layers_model("words") };
        config.inside = { "model.model.layers.0", "model.model.layers.1.mlp" };
        Yantra::TensorInferenceOperation words(config);
        const auto answer = words.apply_operation(Yantra::Datum<LayerTensor>(std::make_shared<Kakshya::TensorContainer>(*Kakshya::TensorData::from_values<float>(reference[0].values, reference[0].shape))));
        const auto* seen = answer.facets.get<Yantra::LayerResults>();
        ASSERT_NE(seen, nullptr);
        ASSERT_EQ(seen->layers.size(), 2U);
        for (const auto& name : config.inside) {
            const auto got = seen->of(name);
            ASSERT_NE(got, nullptr) << name;
            EXPECT_TRUE(got->is_held());
            const auto want = std::ranges::find(reference, name, &Hooked::layer);
            EXPECT_TRUE(agrees(*got->get_data().to_vector<float>(), *want)) << name;
        }
        EXPECT_EQ(seen->of("model.lm_head"), nullptr) << "not asked for";
        config.inside.clear();
        words.set_config(config);
        const auto again = words.apply_operation(Yantra::Datum<LayerTensor>(std::make_shared<Kakshya::TensorContainer>(*Kakshya::TensorData::from_values<float>(reference[0].values, reference[0].shape))));
        EXPECT_EQ(again.facets.get<Yantra::LayerResults>(), nullptr);
    }

    TEST_F(ModelLayersGpuTest, ALayerOfAStreamHasTheResultsOfEachRunAlone)
    {
        const std::string path = "tests/models/streams/smooth.pt2";
        const auto read = [&] { return *Yantra::read_exported_model(path, InferenceGraph::StateUse::Fresh, { "layers.0" }); };
        InferenceExecutionContext whole(read());
        std::vector<float> signal(size_t { 4 } * 64);
        for (size_t i = 0; i < signal.size(); ++i) {
            signal[i] = std::sin(0.37F * static_cast<float>(i));
        }
        whole.set(whole.graph().inputs().front(), { 1, 4, 64 }, signal);
        whole.record();
        const auto want = whole.read(whole.graph().named("layers.0").front());

        auto model = read();
        model.graph.stream(model.graph.inputs().front());
        ASSERT_GT(model.graph.streamed()->settings.context, 0U);
        InferenceExecutionContext parts(model);
        std::vector<std::vector<float>> lanes(8);
        for (size_t at = 0; at < 64; at += 16) {
            std::vector<float> part;
            for (size_t lane = 0; lane < 4; ++lane) {
                const auto from = signal.begin() + static_cast<long>(lane * 64 + at);
                part.insert(part.end(), from, from + 16);
            }
            for (size_t count = parts.advance(part, at == 48); count > 0; count = parts.advance(std::span<const float> {})) {
                parts.record();
                const auto got = parts.read(parts.graph().named("layers.0").front());
                ASSERT_EQ(got.size(), 8 * count);
                for (size_t lane = 0; lane < 8; ++lane) {
                    lanes[lane].insert(lanes[lane].end(), got.begin() + static_cast<long>(lane * count), got.begin() + static_cast<long>((lane + 1) * count));
                }
            }
        }
        for (size_t lane = 0; lane < 8; ++lane) {
            ASSERT_EQ(lanes[lane].size(), 64U);
            for (size_t i = 0; i < 64; ++i) {
                ASSERT_NEAR(lanes[lane][i], want[lane * 64 + i], 2.0e-6F) << lane << ", " << i;
            }
        }
    }

} // namespace
} // namespace MayaFlux::Test
