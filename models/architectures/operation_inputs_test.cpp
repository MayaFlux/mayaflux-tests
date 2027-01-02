#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include <fstream>

#include "../../support/vision_test_support.hpp"

#include "MayaFlux/Kakshya/Source/TextureContainer.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"
#include "MayaFlux/Yantra/ComputePipeline.hpp"
#include "MayaFlux/Yantra/Executors/DeviceData.hpp"
#include "MayaFlux/Yantra/Executors/PixelExchange.hpp"
#include "MayaFlux/Yantra/Inference/InferenceOperation.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationRegistry.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::SignalSourceContainer;
    using Kakshya::TensorContainer;
    using Kakshya::TensorData;
    using Yantra::ContainerInferenceOperation;
    using Yantra::Datum;
    using Yantra::InferenceConfig;
    using Yantra::InferenceExecutionContext;
    using Yantra::TensorInferenceOperation;
    using InputTensor = std::shared_ptr<TensorContainer>;
    using InputPicture = std::shared_ptr<SignalSourceContainer>;

    /** What the models of these tests take beside their data. */
    struct ModelInputs {
        std::vector<uint32_t> tokens {};
        std::optional<float> step {};
        InputTensor condition {};
        InputTensor keys {};
        InputTensor values {};
        InputPicture picture {};
        std::shared_ptr<Core::VKImage> image {};
    };

    /** What a model leaves of its other outputs. */
    struct ModelCache {
        InputTensor keys {};
        InputTensor values {};
    };

    struct InputsReference {
        std::vector<std::vector<uint64_t>> shapes;
        std::vector<std::vector<float>> values;
        size_t inputs { 0 };

        [[nodiscard]] InputTensor tensor(size_t at) const { return std::make_shared<TensorContainer>(*TensorData::from_values<float>(values[at], shapes[at])); }
        [[nodiscard]] std::vector<uint32_t> tokens(size_t at) const { return { values[at].begin(), values[at].end() }; }
    };

    std::vector<InputsReference> inputs_reference(const std::string& name)
    {
        const std::string path = "tests/models/architectures/" + name;
        std::ifstream shapes(path + ".txt");
        std::ifstream values(path + ".ref", std::ios::binary);
        std::vector<InputsReference> runs;
        for (std::string line; std::getline(shapes, line);) {
            std::istringstream words(line);
            std::string kind;
            words >> kind;
            if (kind == "run") {
                runs.emplace_back();
                continue;
            }
            auto& run = runs.back();
            run.inputs += kind == "in" ? 1 : 0;
            const auto& shape = run.shapes.emplace_back(std::istream_iterator<uint64_t>(words), std::istream_iterator<uint64_t> {});
            auto& held = run.values.emplace_back(std::accumulate(shape.begin(), shape.end(), uint64_t { 1 }, std::multiplies {}));
            values.read(reinterpret_cast<char*>(held.data()), static_cast<std::streamsize>(held.size() * sizeof(float)));
            EXPECT_TRUE(values.good());
        }
        return runs;
    }

    InferenceConfig architecture_config(const std::string& name) { return { {}, "tests/models/architectures/" + name + ".pt2" }; }

    std::vector<float> floats_in(const InputTensor& tensor) { return tensor ? tensor->get_data().to_vector<float>().value_or(std::vector<float> {}) : std::vector<float> {}; }

    void expect_values(const std::vector<float>& got, const std::vector<float>& want, float tolerance = 3.0e-5F)
    {
        ASSERT_FALSE(want.empty());
        ASSERT_EQ(got.size(), want.size());
        const float most = std::abs(*std::ranges::max_element(want, {}, [](float value) { return std::abs(value); }));
        for (size_t i = 0; i < want.size(); ++i) {
            ASSERT_NEAR(got[i], want[i], tolerance * most) << "element " << i;
        }
    }

    template <typename Run>
    std::string refusal_of(Run run)
    {
        try {
            run();
        } catch (const std::exception& e) {
            return e.what();
        }
        return "it was accepted";
    }

    class OperationInputsGpuTest : public Vision::VisionGpuFixture { };

    TEST_F(OperationInputsGpuTest, TokensBesideAPictureComeFromTheRecordOrAreHeld)
    {
        const auto run = inputs_reference("clip").front();
        TensorInferenceOperation match(architecture_config("clip"));
        match.feed(0, &ModelInputs::tokens);
        Datum<InputTensor> picture(run.tensor(1));
        EXPECT_NE(refusal_of([&] { std::ignore = match.apply_operation(picture); }).find("does not carry"), std::string::npos);
        picture.facets.set(ModelInputs {});
        EXPECT_NE(refusal_of([&] { std::ignore = match.apply_operation(picture); }).find("holds nothing"), std::string::npos);
        picture.facets.set(ModelInputs { .tokens = run.tokens(0) });
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(match.apply_operation(picture).data), run.values[2]));

        auto others = run.tokens(0);
        std::ranges::reverse(others);
        match.hold(ModelInputs { .tokens = others });
        const Datum<InputTensor> bare(run.tensor(1));
        const auto reversed = floats_in(match.apply_operation(bare).data);
        EXPECT_NE(reversed, run.values[2]);
        EXPECT_EQ(floats_in(match.apply_operation(bare).data), reversed) << "the tokens stay on the device";
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(match.apply_operation(picture).data), run.values[2]));
        match.hold(ModelInputs { .tokens = run.tokens(0) });
        for (int again = 0; again < 3; ++again) {
            ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(match.apply_operation(bare).data), run.values[2]));
        }

        auto halves = architecture_config("clip");
        halves.half_weights = true;
        match.set_config(halves);
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(match.apply_operation(bare).data), run.values[2], 2.0e-2F)) << "a model loaded again is given them again";
    }

    TEST_F(OperationInputsGpuTest, ThePictureMayBeTheDataOrAMember)
    {
        const auto run = inputs_reference("clip").front();
        std::vector<uint8_t> pixels(size_t { 96 } * 80 * 4);
        for (size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = static_cast<uint8_t>((i * 37 + i / 384 * 11) % 251);
        }
        const auto image = Portal::Graphics::TextureLoom::instance().create_2d(96, 80, Portal::Graphics::ImageFormat::RGBA8, pixels.data());
        const InputPicture picture = Kakshya::TextureContainer::holding(image);
        Yantra::PixelExchange exchange;
        TensorInferenceOperation by_hand(architecture_config("clip"));
        by_hand.feed(0, &ModelInputs::tokens);
        by_hand.hold(ModelInputs { .tokens = run.tokens(0) });
        const auto want = floats_in(by_hand.apply_operation(Datum<InputTensor>(exchange.tensor(image, { .width = 64, .height = 64 }))).data);
        ASSERT_FALSE(want.empty());

        ContainerInferenceOperation as_data(architecture_config("clip"));
        as_data.feed(0, &ModelInputs::tokens);
        as_data.hold(ModelInputs { .tokens = run.tokens(0) });
        ASSERT_TRUE(as_data.submit(Datum<InputPicture>(picture)));
        auto seen = as_data.collect();
        for (int attempt = 0; attempt < 5000 && !seen; ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            seen = as_data.collect();
        }
        ASSERT_TRUE(seen);
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(seen->data), want));

        Datum<InputTensor> tokens(run.tensor(0));
        tokens.facets.set(ModelInputs { .picture = picture, .image = image });
        TensorInferenceOperation as_container(architecture_config("clip"));
        as_container.feed(1, &ModelInputs::picture);
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(as_container.apply_operation(tokens).data), want));
        as_container.feed(1, &ModelInputs::image);
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(as_container.apply_operation(tokens).data), want));
    }

    TEST_F(OperationInputsGpuTest, NumbersTensorsAndListsAreWhatPyTorchTakesThemFor)
    {
        for (const auto& run : inputs_reference("dit")) {
            TensorInferenceOperation denoise(architecture_config("dit"));
            denoise.feed(1, &ModelInputs::step);
            denoise.hold(ModelInputs { .step = run.values[1].front() });
            ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(denoise.apply_operation(Datum<InputTensor>(run.tensor(0))).data), run.values[2]));
        }
        for (const auto& run : inputs_reference("diffusion_unet")) {
            TensorInferenceOperation denoise(architecture_config("diffusion_unet"));
            denoise.feed(1, &ModelInputs::step);
            denoise.feed(2, &ModelInputs::condition);
            denoise.hold(ModelInputs { .step = run.values[1].front(), .condition = Yantra::device_tensor(run.tensor(2)) });
            ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(denoise.apply_operation(Datum<InputTensor>(run.tensor(0))).data), run.values[3]));
        }
        TensorInferenceOperation translate(architecture_config("t5_seq2seq"));
        translate.feed(0, &ModelInputs::tokens);
        const auto runs = inputs_reference("t5_seq2seq");
        ASSERT_EQ(runs.size(), 2U);
        for (const auto& run : runs) {
            Datum<InputTensor> said(run.tensor(1));
            said.facets.set(ModelInputs { .tokens = run.tokens(0) });
            ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(translate.apply_operation(said).data), run.values[2]));
        }
    }

    TEST_F(OperationInputsGpuTest, FurtherOutputsGoOnAsARecordThatStaysOnTheDevice)
    {
        const auto run = inputs_reference("cached_attention_step").front();
        ASSERT_EQ(run.inputs, 3U);
        TensorInferenceOperation step(architecture_config("cached_attention_step"));
        step.feed(1, &ModelInputs::keys);
        step.feed(2, &ModelInputs::values);
        Datum<InputTensor> token(run.tensor(0));
        token.facets.set(ModelInputs { .keys = run.tensor(1), .values = run.tensor(2) });
        EXPECT_NE(refusal_of([&] { std::ignore = step.apply_operation(token); }).find("has 3 outputs"), std::string::npos);
        step.attach([](InferenceExecutionContext& context) {
            const auto& outputs = context.graph().outputs();
            return ModelCache { .keys = context.tensor(outputs[1]), .values = context.tensor(outputs[2]) };
        });
        EXPECT_TRUE(step.gives_record(typeid(ModelCache)));
        const auto answer = step.apply_operation(token);
        const auto* cache = answer.facets.get<ModelCache>();
        ASSERT_NE(cache, nullptr);
        EXPECT_TRUE(cache->keys->is_held());
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(answer.data), run.values[3]));
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(cache->keys), run.values[4]));
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(cache->values), run.values[5]));
    }

    TEST_F(OperationInputsGpuTest, OneModelsAnswerIsAnothersInputInAChainAndAsADependency)
    {
        const auto run = inputs_reference("diffusion_unet").front();
        const InferenceConfig encoding { {}, "tests/models/exported/encoder.pt2" };
        TensorInferenceOperation by_host(encoding);
        const auto encoded = floats_in(by_host.apply_operation(Datum<InputTensor>(run.tensor(2))).data);
        auto denoise = std::make_shared<TensorInferenceOperation>(architecture_config("diffusion_unet"));
        denoise->feed(1, &ModelInputs::step);
        denoise->feed(2, &ModelInputs::condition);
        Datum<InputTensor> alone(run.tensor(0));
        alone.facets.set(ModelInputs { .step = run.values[1].front(), .condition = std::make_shared<TensorContainer>(*TensorData::from_values<float>(encoded, run.shapes[2])) });
        const auto want = floats_in(denoise->apply_operation(alone).data);
        EXPECT_NE(want, run.values[3]) << "the encoded condition is another one";

        auto matrix = Yantra::ComputeMatrix::create();
        ASSERT_TRUE(matrix->add_operation("encoder", std::make_shared<TensorInferenceOperation>(encoding)));
        ASSERT_TRUE(matrix->add_operation("denoise", denoise));
        Datum<InputTensor> words(run.tensor(2));
        words.facets.set(ModelInputs { .step = run.values[1].front(), .values = run.tensor(0) });
        const uint64_t before = GpuDispatch::submissions_on(*backend());
        const auto chained = matrix->with(words)
                                 .then<TensorInferenceOperation>("encoder")
                                 .keep(&ModelInputs::condition)
                                 .take(&ModelInputs::values)
                                 .then<TensorInferenceOperation>("denoise")
                                 .get();
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(chained), want));
        EXPECT_EQ(GpuDispatch::submissions_on(*backend()) - before, 1U) << "both models go to the device together";

        struct Words {
            InputTensor tensor {};
        };
        auto encoder = std::make_shared<Yantra::ModelOperation<InputTensor, InputTensor>>(encoding, [](InferenceExecutionContext& context) { return context.tensor(context.graph().outputs().front()); });
        auto second = std::make_shared<TensorInferenceOperation>(encoding);
        second->add_dependency(encoder, &Words::tensor);
        const auto both = second->apply_operation(Datum<InputTensor>(run.tensor(2)));
        ASSERT_NE(both.facets.get<Words>(), nullptr);
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(both.facets.get<Words>()->tensor), encoded));
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(both.data), encoded));
    }

    TEST_F(OperationInputsGpuTest, APipelineGoesFromAPictureThroughModelsToNumbers)
    {
        std::vector<uint8_t> pixels(size_t { 120 } * 60 * 4);
        for (size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = static_cast<uint8_t>((i * 29 + i / 480 * 7) % 251);
        }
        const auto image = Portal::Graphics::TextureLoom::instance().create_2d(120, 60, Portal::Graphics::ImageFormat::RGBA8, pixels.data());
        const Datum<InputPicture> picture(Kakshya::TextureContainer::holding(image));
        const InferenceConfig shading { {}, "tests/models/exported/shade.pt2" };
        const auto summary = [](InferenceExecutionContext& context) {
            const auto values = context.read(context.graph().outputs().front());
            return Eigen::MatrixXd::Constant(1, 1, std::accumulate(values.begin(), values.end(), 0.0)).eval();
        };
        using Summary = Yantra::ModelOperation<InputPicture, Eigen::MatrixXd>;

        Yantra::PictureInferenceOperation shade(shading);
        Summary summed(shading, summary);
        const double want = summed.apply_operation(Datum<InputPicture>(shade.apply_operation(picture).data)).data(0, 0);

        Yantra::ComputationPipeline<InputPicture, Eigen::MatrixXd> pipeline;
        pipeline.create_operation<Yantra::PictureInferenceOperation>("shade", shading).create_operation<Summary>("summary", shading, summary);
        EXPECT_NE(want, 0.0);
        EXPECT_NEAR(pipeline.process(picture).data(0, 0), want, 1.0e-4 * std::abs(want));
    }

    TEST_F(OperationInputsGpuTest, ARunIsRefusedUnlessOneInputIsLeftForTheData)
    {
        const auto run = inputs_reference("clip").front();
        const Datum<InputTensor> picture(run.tensor(1));
        TensorInferenceOperation match(architecture_config("clip"));
        const auto open = refusal_of([&] { std::ignore = match.apply_operation(picture); });
        EXPECT_NE(open.find("Not fed: 0 of "), std::string::npos) << open;
        match.feed(0, &ModelInputs::tokens);
        match.feed(1, &ModelInputs::condition);
        EXPECT_NE(refusal_of([&] { std::ignore = match.apply_operation(picture); }).find("Not fed: none"), std::string::npos);
        match.feed(2, &ModelInputs::condition);
        EXPECT_NE(refusal_of([&] { std::ignore = match.apply_operation(picture); }).find("input 2 is fed"), std::string::npos);
    }

    /** clip.pt2 as a class of its own. */
    struct WordsAndPicture : TensorInferenceOperation {
        static InferenceConfig default_config() { return architecture_config("clip"); }

        explicit WordsAndPicture(InferenceConfig config = default_config())
            : TensorInferenceOperation(std::move(config))
        {
            feed(0, &ModelInputs::tokens);
        }
    };

    TEST_F(OperationInputsGpuTest, ARegistryAndAGrammarTakeItWhereItsRecordIs)
    {
        const auto run = inputs_reference("clip").front();
        Yantra::OperationRegistry registry;
        registry.add<WordsAndPicture>();
        const auto [binding, controls] = registry.entries().front().make();
        const std::any picture = Datum<InputTensor>(run.tensor(1));
        EXPECT_FALSE(binding.matcher(picture, {}));
        Yantra::ExecutionContext call;
        call.facets.set(ModelInputs { .tokens = run.tokens(0) });
        ASSERT_TRUE(binding.matcher(picture, call));
        ASSERT_NO_FATAL_FAILURE(expect_values(floats_in(std::any_cast<Datum<InputTensor>>(binding.executor(picture, call)).data), run.values[2]));
    }

} // namespace
} // namespace MayaFlux::Test
