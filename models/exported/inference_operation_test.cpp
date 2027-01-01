#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <filesystem>
#include <fstream>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/IO/Tensor/ExportedProgram.hpp"
#include "MayaFlux/Yantra/ComputeMatrix.hpp"
#include "MayaFlux/Yantra/Inference/InferenceOperation.hpp"
#include "MayaFlux/Yantra/Inference/WeightFile.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationRegistry.hpp"
#include "MayaFlux/Yantra/Transformers/MathematicalTransformer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    namespace fs = std::filesystem;

    using namespace GpuDispatch;
    using Kakshya::DataVariant;
    using Kakshya::TensorContainer;
    using Kakshya::TensorData;
    using Yantra::DataInferenceOperation;
    using Yantra::Datum;
    using Yantra::ExecutionContext;
    using Yantra::InferenceConfig;
    using Yantra::TensorInferenceOperation;
    using Data = std::vector<DataVariant>;
    using Shape = std::vector<uint64_t>;
    using Tensor = std::shared_ptr<TensorContainer>;

    InferenceConfig named(const std::string& name)
    {
        InferenceConfig config;
        config.model_path = "tests/models/exported/" + name + ".pt2";
        return config;
    }

    std::vector<float> reference(const std::string& name)
    {
        std::ifstream file("tests/models/exported/" + name, std::ios::binary);
        const std::vector<char> raw((std::istreambuf_iterator<char>(file)), {});
        std::vector<float> out(raw.size() / sizeof(float));
        std::memcpy(out.data(), raw.data(), out.size() * sizeof(float));
        return out;
    }

    Tensor tensor_of(const std::vector<float>& values, Shape shape)
    {
        return std::make_shared<TensorContainer>(*TensorData::from_values<float>(values, std::move(shape)));
    }

    void expect_reference(const Tensor& got, const std::string& name)
    {
        ASSERT_NE(got, nullptr);
        const auto values = *got->get_data().to_vector<float>();
        const auto want = reference(name + ".out");
        ASSERT_FALSE(want.empty());
        ASSERT_EQ(values.size(), want.size());
        for (size_t i = 0; i < want.size(); ++i) {
            ASSERT_NEAR(values[i], want[i], 2.0e-6F * std::max(1.0F, std::abs(want[i]))) << "element " << i;
        }
    }

    template <typename Run>
    void expect_reason(Run run, std::string_view reason)
    {
        try {
            run();
            FAIL() << "it was accepted";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string_view(e.what()).find(reason), std::string_view::npos) << e.what();
        }
    }

    using InferenceOperationGpuTest = GpuDispatchFixture<true>;

#define MAYAFLUX_OPERATION_GPU_TEST(Name)                                                                                                            \
    MAYAFLUX_TEST_WITH(TEST_F, InferenceOperationGpuTest, Name,                                                                                      \
        (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

    MAYAFLUX_OPERATION_GPU_TEST(AxesOfOneMayBeMissingOrExtraAndNoOthers)
    {
        TensorInferenceOperation operation(named("detector"));
        const auto in = reference("detector.in");
        for (const Shape& shape : { Shape { 1, 1, 400 }, Shape { 400 }, Shape { 1, 400 }, Shape { 1, 1, 400, 1 } }) {
            ASSERT_NO_FATAL_FAILURE(expect_reference(operation.apply_operation(Datum<Tensor>(tensor_of(in, shape))).data, "detector"));
        }
        expect_reason([&] { std::ignore = operation.apply_operation(Datum<Tensor>(tensor_of(in, { 2, 200 }))); }, "takes [1, 1, 0], 0 standing for any extent, and was given [2, 200]");
        ASSERT_NO_FATAL_FAILURE(expect_reference(operation.apply_operation(Datum<Tensor>(tensor_of(in, { 400 }))).data, "detector"));
    }

    MAYAFLUX_OPERATION_GPU_TEST(SamplesOfAnyElementTypeAreTakenAsChannels)
    {
        DataInferenceOperation operation(named("detector"));
        const auto in = reference("detector.in");
        ASSERT_NO_FATAL_FAILURE(expect_reference(operation.apply_operation(Datum<Data>(Data { in })).data, "detector"));
        ASSERT_NO_FATAL_FAILURE(expect_reference(operation.apply_operation(Datum<Data>(Data { std::vector<double>(in.begin(), in.end()) })).data, "detector"));
        expect_reason([&] { std::ignore = operation.apply_operation(Datum<Data>(Data { in, in })); }, "was given [2, 400]");
        expect_reason([&] { std::ignore = operation.apply_operation(Datum<Data>(Data { in, std::vector<float>(7) })); }, "not of one length");
    }

    MAYAFLUX_OPERATION_GPU_TEST(TokensAreTakenAsTheIntegersTheyAre)
    {
        const auto numbers = reference("language.in");
        const std::vector<int64_t> tokens(numbers.begin(), numbers.end());
        TensorInferenceOperation operation(named("language"));
        const auto tensor = std::make_shared<TensorContainer>(*TensorData::from_values<int64_t>(tokens, { 1, tokens.size() }));
        ASSERT_NO_FATAL_FAILURE(expect_reference(operation.apply_operation(Datum<Tensor>(tensor)).data, "language"));
    }

    MAYAFLUX_OPERATION_GPU_TEST(NamingAnotherFileLoadsItAndABadNameDoesNotStick)
    {
        TensorInferenceOperation operation;
        const Datum<Tensor> sound(tensor_of(reference("detector.in"), { 1, 1, 400 }));
        const Datum<Tensor> tokens(tensor_of(reference("encoder.in"), { 1, 9, 16 }));
        expect_reason([&] { std::ignore = operation.apply_operation(sound); }, "no model is named");
        operation.set_config(named("detector"));
        ASSERT_NO_FATAL_FAILURE(expect_reference(operation.apply_operation(sound).data, "detector"));
        operation.set_config(named("encoder"));
        ASSERT_NO_FATAL_FAILURE(expect_reference(operation.apply_operation(tokens).data, "encoder"));
        operation.set_config(named("nowhere"));
        expect_reason([&] { std::ignore = operation.apply_operation(tokens); }, "nowhere.pt2");
        operation.set_config(named("unknown"));
        expect_reason([&] { std::ignore = operation.apply_operation(tokens); }, "sinh.default");
        operation.set_config(named("detector"));
        ASSERT_NO_FATAL_FAILURE(expect_reference(operation.apply_operation(sound).data, "detector"));
    }

    MAYAFLUX_OPERATION_GPU_TEST(ItIsOfferedWithTheOtherModelsAndTakesWhatEachFormTakes)
    {
        auto registry = Yantra::make_default_registry();
        const auto offered = [&] { return std::ranges::find(registry.entries(), "InferenceOperation", &Yantra::OperationRegistry::Entry::name); };
        EXPECT_EQ(offered(), registry.entries().end());
        Yantra::add_model_operations(registry);
        const auto entry = offered();
        ASSERT_NE(entry, registry.entries().end());
        EXPECT_EQ(entry->inputs.size(), 3U);

        const auto [binding, settings] = entry->make();
        std::any_cast<std::shared_ptr<TensorInferenceOperation>>(binding.instance)->set_config(named("detector"));
        const auto in = reference("detector.in");
        for (const std::any& input : { std::any(Datum<Tensor>(tensor_of(in, { 400 }))), std::any(Datum<Data>(Data { in })) }) {
            ASSERT_TRUE(binding.matcher(input, ExecutionContext {}));
            const auto answer = binding.executor(input, ExecutionContext {});
            ASSERT_NO_FATAL_FAILURE(expect_reference(std::any_cast<const Datum<Tensor>&>(answer).data, "detector"));
        }
    }

    MAYAFLUX_OPERATION_GPU_TEST(AResultStaysOnTheDeviceAndIsNotWrittenOverByTheNextRun)
    {
        TensorInferenceOperation operation(named("detector"));
        const auto in = reference("detector.in");
        const auto first = operation.apply_operation(Datum<Tensor>(tensor_of(in, { 400 }))).data;
        const auto second = operation.apply_operation(Datum<Tensor>(tensor_of(std::vector<float>(400, 0.25F), { 400 }))).data;
        EXPECT_TRUE(first->is_held());
        EXPECT_NE(first->device_address(), second->device_address());
        operation.set_config(named("encoder"));
        std::ignore = operation.apply_operation(Datum<Tensor>(tensor_of(reference("encoder.in"), { 1, 9, 16 })));
        ASSERT_NO_FATAL_FAILURE(expect_reference(first, "detector"));
        EXPECT_NE(*second->get_data().to_vector<float>(), *first->get_data().to_vector<float>());
    }

    MAYAFLUX_OPERATION_GPU_TEST(AChainGoesOnFromWhatTheModelGives)
    {
        auto matrix = Yantra::ComputeMatrix::create();
        ASSERT_TRUE(matrix->add_operation("detector", std::make_shared<DataInferenceOperation>(named("detector"))));
        auto gain = std::make_shared<Yantra::MathematicalTransformer<Tensor>>();
        Yantra::MathematicalTransformerConfig config;
        config.operation = Yantra::MathematicalOperation::GAIN;
        config.gain_factor = 2.0;
        gain->set_config(config);
        ASSERT_TRUE(matrix->add_operation("gain", gain));

        const Tensor doubled = matrix->with(Datum<Data>(Data { reference("detector.in") }))
                                   .then<DataInferenceOperation, Tensor>("detector")
                                   .then<Yantra::MathematicalTransformer<Tensor>>("gain")
                                   .get();
        const auto want = reference("detector.out");
        const auto got = *doubled->get_data().to_vector<double>();
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < want.size(); ++i) {
            EXPECT_NEAR(got[i], 2.0 * want[i], 4.0e-6);
        }
    }

    MAYAFLUX_OPERATION_GPU_TEST(AChainOfModelsIsOneSubmissionUnlessOneIsGivenARecordingOfItsOwn)
    {
        const Datum<Tensor> in(tensor_of(reference("encoder.in"), { 1, 9, 16 }));
        TensorInferenceOperation by_host(named("encoder"));
        const auto once = *by_host.apply_operation(in).data->get_data().to_vector<float>();
        const auto want = *by_host.apply_operation(Datum<Tensor>(tensor_of(once, { 1, 9, 16 }))).data->get_data().to_vector<float>();

        TensorInferenceOperation first(named("encoder"));
        TensorInferenceOperation second(named("encoder"));
        const auto submissions_of_a_run = [&] {
            const uint64_t before = submissions_on(*backend());
            const auto got = *second.apply_operation(first.apply_operation(in)).data->get_data().to_vector<float>();
            EXPECT_EQ(got.size(), want.size());
            for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
                EXPECT_NEAR(got[i], want[i], 4.0e-6F * std::max(1.0F, std::abs(want[i]))) << "element " << i;
            }
            return submissions_on(*backend()) - before;
        };
        EXPECT_EQ(submissions_of_a_run(), 1U);
        EXPECT_EQ(submissions_of_a_run(), 1U);

        second.share_recording(std::make_shared<Yantra::GpuDispatchRecorder>(true));
        EXPECT_EQ(submissions_of_a_run(), 2U);
        const auto both = std::make_shared<Yantra::GpuDispatchRecorder>(true);
        first.share_recording(both);
        second.share_recording(both);
        EXPECT_EQ(submissions_of_a_run(), 1U);
        const auto graphics = std::make_shared<Yantra::GpuDispatchRecorder>(false);
        first.share_recording(graphics);
        second.share_recording(graphics);
        EXPECT_EQ(submissions_of_a_run(), 1U) << "both are loaded again for the other queue";
        first.share_recording(nullptr);
        second.share_recording(nullptr);
        EXPECT_EQ(submissions_of_a_run(), 1U);
    }

    TEST(ModelPathTest, ARelativePathIsFoundFromTheProjectRoot)
    {
        const std::string before = Config::project_root();
        const auto root = fs::temp_directory_path() / std::format("mayaflux_root_{}", ::testing::UnitTest::GetInstance()->random_seed());
        const std::string path = "only/under/the/root/model.pt2";
        fs::create_directories((root / path).parent_path());
        fs::copy_file("tests/models/exported/shared.pt2", root / path, fs::copy_options::overwrite_existing);

        const Yantra::OperationRegistry::Entry entry { .assets = { path } };
        EXPECT_THROW(std::ignore = Yantra::read_weight_file(path, "test"), std::runtime_error);
        EXPECT_EQ(entry.missing_assets().size(), 1U);
        Config::set_project_root(root.string());
        IO::ExportedProgramReader::register_with_registry();
        EXPECT_NO_THROW(std::ignore = Yantra::read_weight_file(path, "test"));
        EXPECT_TRUE(entry.missing_assets().empty());
        Config::set_project_root(before);

        for (const auto& name : { "model.pt2" }) {
            fs::remove((root / path).parent_path() / name);
        }
        for (auto folder = (root / path).parent_path(); folder != root.parent_path(); folder = folder.parent_path()) {
            fs::remove(folder);
        }
    }

} // namespace
} // namespace MayaFlux::Test
