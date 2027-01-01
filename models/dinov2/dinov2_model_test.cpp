#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <filesystem>
#include <fstream>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/IO/Tensor/SafetensorsFormat.hpp"
#include "MayaFlux/IO/Tensor/TorchFormat.hpp"
#include "MayaFlux/Yantra/Inference/Models/DinoV2Model.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    namespace fs = std::filesystem;

    using namespace GpuDispatch;
    using IO::SafetensorsReader;
    using IO::TorchCheckpointReader;
    using Kakshya::TensorSet;
    using Kinesis::Vision::label_count;
    using Kinesis::Vision::LabelVocabulary;
    using Yantra::DinoV2Model;

    const fs::path k_asset_directory = "data/tensors/dinov2_vits14";
    const fs::path k_fixture_directory = "tests/models/dinov2";
    constexpr uint32_t k_image_height = 112;
    constexpr uint32_t k_image_width = 168;
    constexpr uint32_t k_width = 384;
    constexpr float k_absolute_tolerance = 5.0e-3F;
    constexpr float k_relative_tolerance = 2.0e-3F;

    template <typename Reader>
    std::optional<TensorSet> read_set(const fs::path& path)
    {
        if (!fs::exists(path)) {
            return std::nullopt;
        }
        Reader reader;
        if (!reader.open(path.string())) {
            return std::nullopt;
        }
        return reader.read_tensors();
    }

    const std::optional<TensorSet>& dinov2_backbone()
    {
        static const std::optional<TensorSet> weights = read_set<SafetensorsReader>(k_asset_directory / "dinov2_vits14.safetensors");
        return weights;
    }

    const std::optional<TensorSet>& dinov2_head(LabelVocabulary vocabulary)
    {
        static const std::array<std::optional<TensorSet>, 3> heads {
            read_set<TorchCheckpointReader>(k_asset_directory / "dinov2_vits14_linear_head.pth"),
            read_set<TorchCheckpointReader>(k_asset_directory / "dinov2_vits14_ade20k_linear_head.pth"),
            read_set<TorchCheckpointReader>(k_asset_directory / "dinov2_vits14_voc2012_linear_head.pth"),
        };
        return heads[static_cast<size_t>(vocabulary)];
    }

    const std::optional<TensorSet>& dinov2_ms_head(LabelVocabulary vocabulary)
    {
        static const std::array<std::optional<TensorSet>, 2> heads {
            read_set<TorchCheckpointReader>(k_asset_directory / "dinov2_vits14_ade20k_ms_head.pth"),
            read_set<TorchCheckpointReader>(k_asset_directory / "dinov2_vits14_voc2012_ms_head.pth"),
        };
        return heads[static_cast<size_t>(vocabulary) - 1];
    }

    std::vector<float> dinov2_floats(const std::string& name)
    {
        std::ifstream file(k_fixture_directory / name, std::ios::binary | std::ios::ate);
        if (!file) {
            return {};
        }
        std::vector<float> out(static_cast<size_t>(file.tellg()) / sizeof(float));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
        return out;
    }

    const std::optional<TensorSet>& dinov2_depth_head()
    {
        static const std::optional<TensorSet> weights = read_set<TorchCheckpointReader>(k_asset_directory / "dinov2_vits14_nyu_linear_head.pth");
        return weights;
    }

    bool dinov2_depth_ready()
    {
        return dinov2_backbone() && dinov2_depth_head();
    }

    bool dinov2_ms_ready()
    {
        return dinov2_backbone() && dinov2_ms_head(LabelVocabulary::Ade20k) && dinov2_ms_head(LabelVocabulary::Voc2012);
    }

    bool dinov2_ready()
    {
        return dinov2_backbone() && dinov2_head(LabelVocabulary::ImageNet1k) && dinov2_head(LabelVocabulary::Ade20k)
            && dinov2_head(LabelVocabulary::Voc2012);
    }

    void attach_all(DinoV2Model& model)
    {
        for (const auto vocabulary : { LabelVocabulary::ImageNet1k, LabelVocabulary::Ade20k, LabelVocabulary::Voc2012 }) {
            model.attach_head(vocabulary, *dinov2_head(vocabulary));
        }
    }

    void expect_close(const std::vector<float>& got, const std::vector<float>& want, std::string_view what)
    {
        ASSERT_EQ(got.size(), want.size()) << what;
        for (size_t n = 0; n < want.size(); ++n) {
            ASSERT_NEAR(got[n], want[n], k_absolute_tolerance + k_relative_tolerance * std::abs(want[n])) << what << " at " << n;
        }
    }

    std::vector<float> top_left_crop(const std::vector<float>& planar, uint32_t height, uint32_t width)
    {
        std::vector<float> out;
        out.reserve(3ULL * height * width);
        for (uint32_t plane = 0; plane < 3; ++plane) {
            for (uint32_t y = 0; y < height; ++y) {
                const float* row = planar.data() + (static_cast<size_t>(plane) * k_image_height + y) * k_image_width;
                out.insert(out.end(), row, row + width);
            }
        }
        return out;
    }

    template <typename Fixture>
    class DinoV2ModelGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(DinoV2ModelGpuTest, HardwareOptions);

    MAYAFLUX_TEST_WITH(TEST, DinoV2ModelHostTest, TokensAcceptOnlyWholePatchesWithinTheTokenLimit, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        EXPECT_EQ(DinoV2Model::tokens(k_image_width, k_image_height), 97U);
        EXPECT_EQ(DinoV2Model::tokens(14, 14), 2U);
        EXPECT_EQ(DinoV2Model::tokens(k_image_width + 1, k_image_height), 0U);
        EXPECT_EQ(DinoV2Model::tokens(k_image_width, k_image_height - 1), 0U);
        EXPECT_EQ(DinoV2Model::tokens(0, 14), 0U);
        EXPECT_EQ(DinoV2Model::tokens(14, 0), 0U);
        EXPECT_EQ(DinoV2Model::tokens(14 * 49, 14 * 50), 2451U);
        EXPECT_EQ(DinoV2Model::tokens(14 * 50, 14 * 50), 0U);
        EXPECT_EQ(DinoV2Model::tokens(std::numeric_limits<uint32_t>::max() - 13, 14), 0U);
        EXPECT_EQ(DinoV2Model::grid_extent(15), 0U);
        EXPECT_EQ(DinoV2Model::grid_extent(28), 2U);
    }

    MAYAFLUX_TEST_WITH(TEST, DinoV2ModelHostTest, DiagnoseNamesWhatIsMissingOrWrongInTheBackbone, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets>() }))
    {
        const auto& weights = dinov2_backbone();
        if (!weights) {
            GTEST_SKIP() << "the DINOv2 weights are not present";
        }
        EXPECT_TRUE(DinoV2Model::diagnose(*weights).empty());

        for (const std::string_view dropped : { "embeddings.cls_token", "encoder.layer.11.layer_scale2.lambda1", "encoder.layer.5.mlp.fc1.weight", "layernorm.bias" }) {
            TensorSet damaged = *weights;
            std::erase_if(damaged.tensors, [&](const Kakshya::TensorData& tensor) { return tensor.spec().name == dropped; });
            ASSERT_EQ(damaged.tensors.size() + 1, weights->tensors.size()) << dropped;
            EXPECT_NE(DinoV2Model::diagnose(damaged).find(std::string(dropped)), std::string::npos) << dropped;
        }

        EXPECT_FALSE(DinoV2Model::diagnose(TensorSet {}).empty());
    }

    MAYAFLUX_TEST_WITH(TEST, DinoV2ModelHostTest, DiagnoseHeadRefusesAnotherWidthAndAnotherVocabulary, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets>() }))
    {
        if (!dinov2_ready()) {
            GTEST_SKIP() << "the DINOv2 weights are not present";
        }
        for (const auto vocabulary : { LabelVocabulary::ImageNet1k, LabelVocabulary::Ade20k, LabelVocabulary::Voc2012 }) {
            EXPECT_TRUE(DinoV2Model::diagnose_head(vocabulary, k_width, *dinov2_head(vocabulary)).empty()) << static_cast<int>(vocabulary);
            EXPECT_FALSE(DinoV2Model::diagnose_head(vocabulary, 768, *dinov2_head(vocabulary)).empty()) << static_cast<int>(vocabulary);
        }
        EXPECT_FALSE(DinoV2Model::diagnose_head(LabelVocabulary::Ade20k, k_width, *dinov2_head(LabelVocabulary::Voc2012)).empty());
        EXPECT_FALSE(DinoV2Model::diagnose_head(LabelVocabulary::Voc2012, k_width, *dinov2_head(LabelVocabulary::ImageNet1k)).empty());
        EXPECT_FALSE(DinoV2Model::diagnose_head(LabelVocabulary::ImageNet1k, k_width, *dinov2_head(LabelVocabulary::Ade20k)).empty());
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, TokensAndHeadScoresMatchTheOriginalReadingOnTheReferenceImage, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        const auto tokens = dinov2_floats("dinov2_reference_tokens.f32");
        if (!dinov2_ready() || image.empty() || tokens.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());
        attach_all(model);
        ASSERT_EQ(model.width(), k_width);

        const auto got = model.process(image, k_image_width, k_image_height);

        expect_close(got, tokens, "tokens");
        EXPECT_EQ(model.grid_width(), k_image_width / DinoV2Model::patch_size);
        EXPECT_EQ(model.grid_height(), k_image_height / DinoV2Model::patch_size);
        expect_close(model.class_scores(), dinov2_floats("dinov2_reference_imagenet.f32"), "imagenet");
        expect_close(model.patch_scores(LabelVocabulary::Ade20k), dinov2_floats("dinov2_reference_ade20k.f32"), "ade20k");
        expect_close(model.patch_scores(LabelVocabulary::Voc2012), dinov2_floats("dinov2_reference_voc2012.f32"), "voc2012");
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, AnImageOfAnotherSizeBetweenTwoRunsLeavesTheSecondUnchanged, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        if (!dinov2_ready() || image.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());

        const auto first = model.process(image, k_image_width, k_image_height);
        const auto smaller = model.process(top_left_crop(image, 56, 84), 84, 56);
        const auto taller = model.process(top_left_crop(image, 112, 56), 56, 112);
        const auto again = model.process(image, k_image_width, k_image_height);

        EXPECT_EQ(smaller.size(), static_cast<size_t>(DinoV2Model::tokens(84, 56)) * k_width);
        EXPECT_EQ(taller.size(), static_cast<size_t>(DinoV2Model::tokens(56, 112)) * k_width);
        ASSERT_EQ(again.size(), first.size());
        for (size_t n = 0; n < first.size(); ++n) {
            ASSERT_NEAR(again[n], first[n], 1.0e-5F) << n;
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, ASquareGridOtherThanTheLearnedOneStillResamplesThePositions, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        const auto want = dinov2_floats("dinov2_reference_square_tokens.f32");
        if (!dinov2_ready() || image.empty() || want.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());

        expect_close(model.process(top_left_crop(image, 112, 112), 112, 112), want, "square tokens");
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, AnImageThatIsNotWholePatchesOrHasTheWrongValueCountIsRefusedAndTheModelStillRuns, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        const auto tokens = dinov2_floats("dinov2_reference_tokens.f32");
        if (!dinov2_ready() || image.empty() || tokens.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());

        EXPECT_THROW(static_cast<void>(model.process(image, k_image_width + 1, k_image_height)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(model.process(std::span<const float>(image).first(image.size() - 1), k_image_width, k_image_height)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(model.process({}, 0, 0)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(model.input_buffer(14 * 50, 14 * 50)), std::invalid_argument);
        expect_close(model.process(image, k_image_width, k_image_height), tokens, "tokens after refusals");
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, ASecondSubmitIsRefusedWhileOneIsOutstandingAndCollectGivesWhatProcessGives, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        const auto tokens = dinov2_floats("dinov2_reference_tokens.f32");
        if (!dinov2_ready() || image.empty() || tokens.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());

        EXPECT_FALSE(model.collect().has_value());
        ASSERT_TRUE(model.submit(image, k_image_width, k_image_height));
        EXPECT_FALSE(model.submit(image, k_image_width, k_image_height));
        EXPECT_THROW(static_cast<void>(model.process(image, k_image_width, k_image_height)), std::logic_error);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!model.ready() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        const auto got = model.collect();
        ASSERT_TRUE(got.has_value());
        expect_close(*got, tokens, "collected tokens");
        EXPECT_FALSE(model.collect().has_value());
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, AnImageWrittenIntoTheInputBufferRunsAsOneThatIsGiven, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        const auto tokens = dinov2_floats("dinov2_reference_tokens.f32");
        if (!dinov2_ready() || image.empty() || tokens.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());
        Yantra::GpuResourceManager writer;
        writer.set_recording(model.recording());
        static_cast<void>(model.process(top_left_crop(image, 56, 84), 84, 56));
        writer.import_shared(0, 0, model.input_buffer(k_image_width, k_image_height), Yantra::GpuBufferBinding::ElementType::FLOAT32);
        writer.upload_shared_raw(0, 0, reinterpret_cast<const uint8_t*>(image.data()), image.size() * sizeof(float));
        ASSERT_TRUE(model.submit_image(k_image_width, k_image_height));
        while (!model.ready()) {
            std::this_thread::yield();
        }
        const auto got = model.collect();
        ASSERT_TRUE(got.has_value());
        expect_close(*got, tokens, "tokens of the input buffer");
        EXPECT_EQ(model.record(k_image_width, k_image_height), DinoV2Model::tokens(k_image_width, k_image_height));
        EXPECT_EQ(model.embedding().size(), 2U * k_width);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, ResultBuffersAreThereBeforeTheFirstRunForWhatIsAttached, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        const auto tokens = dinov2_floats("dinov2_reference_tokens.f32");
        if (!dinov2_ready() || !dinov2_depth_ready() || image.empty() || tokens.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());
        EXPECT_FALSE(model.score_buffer(LabelVocabulary::Ade20k));
        EXPECT_FALSE(model.depth_buffer());
        EXPECT_FALSE(model.departure_buffer());
        attach_all(model);
        model.attach_depth_head(*dinov2_depth_head(), 0.001F, 10.0F);
        model.learn_baseline(1);
        const auto depth = model.depth_buffer();
        const auto departures = model.departure_buffer();
        const auto scores = model.score_buffer(LabelVocabulary::ImageNet1k);
        EXPECT_TRUE(depth);
        EXPECT_TRUE(departures);
        EXPECT_TRUE(scores);
        EXPECT_TRUE(model.score_buffer(LabelVocabulary::Voc2012));
        EXPECT_TRUE(model.token_buffer());

        static_cast<void>(model.process(image, k_image_width, k_image_height));
        expect_close(model.process(image, k_image_width, k_image_height), tokens, "tokens after the buffers were asked for");
        EXPECT_GE(depth.info()->element_count, model.depth().size()) << "a buffer taken early did not follow the model";
        EXPECT_GE(departures.info()->element_count, model.departures().size());
        EXPECT_EQ(scores.address(), model.score_buffer(LabelVocabulary::ImageNet1k).address());
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, AHeadAttachedAfterARunScoresTheNextRunAndReplacingItChangesNothing, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        if (!dinov2_ready() || image.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());
        EXPECT_FALSE(model.has_head(LabelVocabulary::Ade20k));
        EXPECT_THROW(static_cast<void>(model.class_scores()), std::logic_error);
        EXPECT_THROW(static_cast<void>(model.patch_scores(LabelVocabulary::Ade20k)), std::logic_error);
        EXPECT_THROW(static_cast<void>(model.patch_scores(LabelVocabulary::ImageNet1k)), std::invalid_argument);

        static_cast<void>(model.process(image, k_image_width, k_image_height));
        EXPECT_THROW(static_cast<void>(model.patch_scores(LabelVocabulary::Ade20k)), std::logic_error);

        model.attach_head(LabelVocabulary::Ade20k, *dinov2_head(LabelVocabulary::Ade20k));
        ASSERT_TRUE(model.has_head(LabelVocabulary::Ade20k));
        static_cast<void>(model.process(image, k_image_width, k_image_height));
        const auto first = model.patch_scores(LabelVocabulary::Ade20k);
        ASSERT_EQ(first.size(), static_cast<size_t>(label_count(LabelVocabulary::Ade20k)) * (DinoV2Model::tokens(k_image_width, k_image_height) - 1));

        model.attach_head(LabelVocabulary::Ade20k, *dinov2_head(LabelVocabulary::Ade20k));
        static_cast<void>(model.process(image, k_image_width, k_image_height));
        const auto second = model.patch_scores(LabelVocabulary::Ade20k);
        ASSERT_EQ(second.size(), first.size());
        for (size_t n = 0; n < first.size(); ++n) {
            ASSERT_NEAR(second[n], first[n], 1.0e-5F) << n;
        }

        EXPECT_THROW(model.attach_head(LabelVocabulary::Voc2012, *dinov2_head(LabelVocabulary::Ade20k)), std::invalid_argument);
        EXPECT_FALSE(model.has_head(LabelVocabulary::Voc2012));
    }

    MAYAFLUX_TEST_WITH(TEST, DinoV2ModelHostTest, DiagnoseHeadAcceptsTheMultiScaleHeadsAtFourTimesTheWidthAndRefusesThemElsewhere, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets>() }))
    {
        if (!dinov2_ms_ready()) {
            GTEST_SKIP() << "the DINOv2 weights are not present";
        }
        for (const auto vocabulary : { LabelVocabulary::Ade20k, LabelVocabulary::Voc2012 }) {
            EXPECT_TRUE(DinoV2Model::diagnose_head(vocabulary, k_width, *dinov2_ms_head(vocabulary)).empty()) << static_cast<int>(vocabulary);
            EXPECT_FALSE(DinoV2Model::diagnose_head(vocabulary, 768, *dinov2_ms_head(vocabulary)).empty()) << static_cast<int>(vocabulary);
        }
        EXPECT_FALSE(DinoV2Model::diagnose_head(LabelVocabulary::Ade20k, k_width, *dinov2_ms_head(LabelVocabulary::Voc2012)).empty());
        EXPECT_FALSE(DinoV2Model::diagnose_head(LabelVocabulary::ImageNet1k, k_width, *dinov2_ms_head(LabelVocabulary::Ade20k)).empty());
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, MultiScaleHeadsMatchTheOriginalReadingAndRunBesideALinearHead, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        const auto tokens = dinov2_floats("dinov2_reference_tokens.f32");
        if (!dinov2_ready() || !dinov2_ms_ready() || image.empty() || tokens.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());
        model.attach_head(LabelVocabulary::Ade20k, *dinov2_ms_head(LabelVocabulary::Ade20k));
        model.attach_head(LabelVocabulary::Voc2012, *dinov2_ms_head(LabelVocabulary::Voc2012));
        model.attach_head(LabelVocabulary::ImageNet1k, *dinov2_head(LabelVocabulary::ImageNet1k));

        const auto got = model.process(image, k_image_width, k_image_height);

        expect_close(got, tokens, "tokens with stacked heads attached");
        expect_close(model.patch_scores(LabelVocabulary::Ade20k), dinov2_floats("dinov2_reference_ade20k_ms.f32"), "ade20k multi-scale");
        expect_close(model.patch_scores(LabelVocabulary::Voc2012), dinov2_floats("dinov2_reference_voc2012_ms.f32"), "voc2012 multi-scale");
        expect_close(model.class_scores(), dinov2_floats("dinov2_reference_imagenet.f32"), "imagenet beside multi-scale");

        model.attach_head(LabelVocabulary::Ade20k, *dinov2_head(LabelVocabulary::Ade20k));
        static_cast<void>(model.process(image, k_image_width, k_image_height));
        expect_close(model.patch_scores(LabelVocabulary::Ade20k), dinov2_floats("dinov2_reference_ade20k.f32"), "ade20k replaced by the linear head");
        expect_close(model.patch_scores(LabelVocabulary::Voc2012), dinov2_floats("dinov2_reference_voc2012_ms.f32"), "voc2012 still multi-scale");
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, AMultiScaleHeadAttachedAfterARunReadsTheStackOfTheNextRun, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        if (!dinov2_ms_ready() || image.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());
        static_cast<void>(model.process(image, k_image_width, k_image_height));
        static_cast<void>(model.process(top_left_crop(image, 56, 84), 84, 56));

        model.attach_head(LabelVocabulary::Voc2012, *dinov2_ms_head(LabelVocabulary::Voc2012));
        static_cast<void>(model.process(image, k_image_width, k_image_height));

        expect_close(model.patch_scores(LabelVocabulary::Voc2012), dinov2_floats("dinov2_reference_voc2012_ms.f32"), "voc2012 multi-scale after growth");
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, TheLearnedGridTakesThePositionTableAsItIsAndMatchesTheOriginalReading, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto want = dinov2_floats("dinov2_reference_grid37_tokens.f32");
        if (!dinov2_backbone() || want.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        constexpr uint32_t side = DinoV2Model::reference_grid * DinoV2Model::patch_size;
        constexpr std::array<float, 3> mean { 0.485F, 0.456F, 0.406F };
        constexpr std::array<float, 3> deviation { 0.229F, 0.224F, 0.225F };
        std::vector<float> image(3ULL * side * side);
        for (uint32_t c = 0; c < 3; ++c) {
            for (uint32_t y = 0; y < side; ++y) {
                for (uint32_t x = 0; x < side; ++x) {
                    const float value = static_cast<float>((x * 7U + y * 13U + c * 31U) % 256U) / 255.0F;
                    image[(static_cast<size_t>(c) * side + y) * side + x] = (value - mean[c]) / deviation[c];
                }
            }
        }
        DinoV2Model model(*dinov2_backbone());

        const auto got = model.process(image, side, side);

        ASSERT_EQ(got.size(), static_cast<size_t>(DinoV2Model::tokens(side, side)) * k_width);
        ASSERT_EQ(want.size(), 6U * k_width);
        constexpr std::array<size_t, 6> tokens { 0, 1, 37, 38, 700, 1369 };
        for (size_t row = 0; row < tokens.size(); ++row) {
            const std::vector<float> have(got.begin() + static_cast<std::ptrdiff_t>(tokens[row] * k_width), got.begin() + static_cast<std::ptrdiff_t>((tokens[row] + 1) * k_width));
            const std::vector<float> expected(want.begin() + static_cast<std::ptrdiff_t>(row * k_width), want.begin() + static_cast<std::ptrdiff_t>((row + 1) * k_width));
            expect_close(have, expected, "token of the learned grid");
        }
    }

    MAYAFLUX_TEST_WITH(TEST, DinoV2ModelHostTest, DiagnoseHeadFindsASegmentationHeadUnderAnyPrefixAndStillNamesWhatIsMissing, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets>() }))
    {
        if (!dinov2_ms_ready()) {
            GTEST_SKIP() << "the DINOv2 weights are not present";
        }
        const auto nested = [](const TensorSet& set, const std::string& prefix) {
            TensorSet renamed;
            for (const auto& tensor : set.tensors) {
                auto spec = tensor.spec();
                spec.name = prefix + spec.name;
                auto copy = Kakshya::TensorData::from_bytes(std::move(spec), tensor.storage());
                EXPECT_TRUE(copy.has_value());
                if (copy) {
                    renamed.tensors.push_back(std::move(*copy));
                }
            }
            return renamed;
        };
        for (const auto* prefix : { "state_dict.", "model.module.", "a.b.c." }) {
            EXPECT_TRUE(DinoV2Model::diagnose_head(LabelVocabulary::Ade20k, k_width, nested(*dinov2_head(LabelVocabulary::Ade20k), prefix)).empty()) << prefix;
            EXPECT_TRUE(DinoV2Model::diagnose_head(LabelVocabulary::Voc2012, k_width, nested(*dinov2_ms_head(LabelVocabulary::Voc2012), prefix)).empty()) << prefix;
        }

        auto broken = nested(*dinov2_head(LabelVocabulary::Ade20k), "model.module.");
        std::erase_if(broken.tensors, [](const auto& tensor) { return tensor.spec().name.ends_with("bn.running_var"); });
        const auto why = DinoV2Model::diagnose_head(LabelVocabulary::Ade20k, k_width, broken);
        EXPECT_FALSE(why.empty());
        EXPECT_NE(why.find("bn.running_var"), std::string::npos) << why;
    }

    MAYAFLUX_TEST_WITH(TEST, DinoV2ModelHostTest, DiagnoseDepthHeadRefusesAnotherWidthAMissingTensorAndAnotherHead, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets>() }))
    {
        if (!dinov2_depth_ready() || !dinov2_ready()) {
            GTEST_SKIP() << "the DINOv2 weights are not present";
        }
        EXPECT_TRUE(DinoV2Model::diagnose_depth_head(k_width, *dinov2_depth_head()).empty());
        EXPECT_FALSE(DinoV2Model::diagnose_depth_head(768, *dinov2_depth_head()).empty());
        EXPECT_FALSE(DinoV2Model::diagnose_depth_head(k_width, TensorSet {}).empty());
        EXPECT_FALSE(DinoV2Model::diagnose_depth_head(k_width, *dinov2_head(LabelVocabulary::Ade20k)).empty());

        TensorSet damaged = *dinov2_depth_head();
        std::erase_if(damaged.tensors, [](const auto& tensor) { return tensor.spec().name.ends_with("conv_depth.bias"); });
        const auto why = DinoV2Model::diagnose_depth_head(k_width, damaged);
        EXPECT_NE(why.find("conv_depth.bias"), std::string::npos) << why;
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, DepthMatchesTheOriginalReadingAndStaysInItsRange, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        const auto want = dinov2_floats("dinov2_reference_depth.f32");
        const auto tokens = dinov2_floats("dinov2_reference_tokens.f32");
        if (!dinov2_depth_ready() || image.empty() || want.empty() || tokens.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());
        model.attach_depth_head(*dinov2_depth_head(), 0.001F, 10.0F);

        expect_close(model.process(image, k_image_width, k_image_height), tokens, "tokens beside the depth head");
        const auto got = model.depth();

        expect_close(got, want, "depth");
        EXPECT_GE(*std::ranges::min_element(got), 0.001F);
        EXPECT_LE(*std::ranges::max_element(got), 10.0F);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, DepthIsRefusedWithoutAHeadARunOrARangeAndFollowsTheImageSize, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        if (!dinov2_depth_ready() || image.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());
        EXPECT_FALSE(model.has_depth_head());
        EXPECT_THROW(static_cast<void>(model.depth()), std::logic_error);
        EXPECT_THROW(model.attach_depth_head(*dinov2_depth_head(), 10.0F, 10.0F), std::invalid_argument);
        EXPECT_THROW(model.attach_depth_head(*dinov2_depth_head(), 0.001F, std::numeric_limits<float>::infinity()), std::invalid_argument);
        EXPECT_FALSE(model.has_depth_head());

        static_cast<void>(model.process(image, k_image_width, k_image_height));
        model.attach_depth_head(*dinov2_depth_head(), 0.001F, 10.0F);
        EXPECT_THROW(static_cast<void>(model.depth()), std::logic_error);

        constexpr size_t cells_per_patch = static_cast<size_t>(DinoV2Model::depth_upsample) * DinoV2Model::depth_upsample;
        static_cast<void>(model.process(top_left_crop(image, 56, 84), 84, 56));
        EXPECT_EQ(model.depth().size(), static_cast<size_t>(DinoV2Model::tokens(84, 56) - 1) * cells_per_patch);

        static_cast<void>(model.process(image, k_image_width, k_image_height));
        const auto full = model.depth();
        ASSERT_EQ(full.size(), static_cast<size_t>(DinoV2Model::tokens(k_image_width, k_image_height) - 1) * cells_per_patch);

        model.attach_depth_head(*dinov2_depth_head(), 0.001F, 20.0F);
        static_cast<void>(model.process(image, k_image_width, k_image_height));
        const auto farther = model.depth();
        for (size_t n = 0; n < full.size(); ++n) {
            ASSERT_NEAR((farther[n] - 0.001F) / (20.0F - 0.001F), (full[n] - 0.001F) / (10.0F - 0.001F), 1.0e-4F) << n;
        }
    }

    constexpr uint32_t k_columns = k_image_width / DinoV2Model::patch_size;
    constexpr uint32_t k_rows = k_image_height / DinoV2Model::patch_size;
    constexpr uint32_t k_patches = k_columns * k_rows;

    /** The reference image with a block of it, four patches by four from the top left, replaced by mid grey. */
    std::vector<float> with_a_block_covered(std::vector<float> image)
    {
        for (uint32_t plane = 0; plane < 3; ++plane) {
            for (uint32_t y = 0; y < 4 * DinoV2Model::patch_size; ++y) {
                float* row = image.data() + (static_cast<size_t>(plane) * k_image_height + y) * k_image_width;
                std::fill_n(row, 4 * DinoV2Model::patch_size, 0.0F);
            }
        }
        return image;
    }

    /** The unit direction of every patch of a run's tokens, token after token with the class token first. */
    std::vector<double> patch_directions(const std::vector<float>& tokens)
    {
        std::vector<double> out(static_cast<size_t>(k_patches) * k_width);
        for (uint32_t p = 0; p < k_patches; ++p) {
            const float* token = tokens.data() + static_cast<size_t>(p + 1) * k_width;
            double squared = 0.0;
            for (uint32_t c = 0; c < k_width; ++c) {
                squared += static_cast<double>(token[c]) * token[c];
            }
            for (uint32_t c = 0; c < k_width; ++c) {
                out[static_cast<size_t>(p) * k_width + c] = token[c] / std::sqrt(squared);
            }
        }
        return out;
    }

    /** What departures() should give for a frame against the sum of the baseline's patch directions. */
    std::vector<float> departures_by_host(const std::vector<double>& sum, const std::vector<double>& frame, int reach)
    {
        std::vector<float> out(k_patches);
        for (int y = 0; y < static_cast<int>(k_rows); ++y) {
            for (int x = 0; x < static_cast<int>(k_columns); ++x) {
                const size_t own = static_cast<size_t>(y) * k_columns + x;
                double best = -1.0;
                for (int v = std::max(y - reach, 0); v <= std::min(y + reach, static_cast<int>(k_rows) - 1); ++v) {
                    for (int u = std::max(x - reach, 0); u <= std::min(x + reach, static_cast<int>(k_columns) - 1); ++u) {
                        const size_t cell = static_cast<size_t>(v) * k_columns + u;
                        double dot = 0.0;
                        double squared = 0.0;
                        for (uint32_t c = 0; c < k_width; ++c) {
                            dot += frame[own * k_width + c] * sum[cell * k_width + c];
                            squared += sum[cell * k_width + c] * sum[cell * k_width + c];
                        }
                        best = std::max(best, dot / std::sqrt(squared));
                    }
                }
                out[own] = static_cast<float>(std::clamp(1.0 - best, 0.0, 2.0));
            }
        }
        return out;
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, DeparturesAreTheCosineDistanceFromTheAveragedBaselineWithinReach, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        if (!dinov2_ready() || image.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        const auto covered = with_a_block_covered(image);
        DinoV2Model model(*dinov2_backbone());
        const auto plain = patch_directions(model.process(image, k_image_width, k_image_height));
        const auto hidden = patch_directions(model.process(covered, k_image_width, k_image_height));
        auto sum = plain;
        for (size_t n = 0; n < sum.size(); ++n) {
            sum[n] += hidden[n];
        }

        for (const int reach : { 0, 1 }) {
            model.learn_baseline(2, 0, static_cast<uint32_t>(reach));
            static_cast<void>(model.process(image, k_image_width, k_image_height));
            EXPECT_TRUE(model.departures().empty());
            EXPECT_FALSE(model.has_baseline());
            static_cast<void>(model.process(covered, k_image_width, k_image_height));
            EXPECT_TRUE(model.departures().empty());
            ASSERT_TRUE(model.has_baseline());

            static_cast<void>(model.process(covered, k_image_width, k_image_height));
            const auto got = model.departures();
            expect_close(got, departures_by_host(sum, hidden, reach), reach == 0 ? "departures in place" : "departures with reach");
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, WhatChangedDepartsFartherThanWhatStayed, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        if (!dinov2_ready() || image.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());
        model.learn_baseline(1);
        static_cast<void>(model.process(image, k_image_width, k_image_height));

        static_cast<void>(model.process(image, k_image_width, k_image_height));
        const auto same = model.departures();
        ASSERT_EQ(same.size(), k_patches);
        EXPECT_LT(*std::ranges::max_element(same), 1.0e-3F);

        static_cast<void>(model.process(with_a_block_covered(image), k_image_width, k_image_height));
        const auto changed = model.departures();
        const float inside = changed[k_columns + 1];
        const float far_away = changed[(k_rows - 1) * k_columns + k_columns - 1];
        EXPECT_GT(inside, far_away);
        EXPECT_GT(inside, 0.05F);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, DinoV2ModelGpuTest, WarmupIsPassedOverAndAnotherGridStartsTheLearningAgain, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = dinov2_floats("dinov2_reference_image.f32");
        if (!dinov2_ready() || image.empty()) {
            GTEST_SKIP() << "the DINOv2 weights or the reference fixture are not present";
        }
        DinoV2Model model(*dinov2_backbone());
        EXPECT_THROW(model.learn_baseline(0), std::invalid_argument);
        EXPECT_THROW(model.learn_baseline(1, 0, DinoV2Model::max_baseline_reach + 1), std::invalid_argument);
        EXPECT_FALSE(model.learns_baseline());

        model.learn_baseline(1, 2);
        static_cast<void>(model.process(with_a_block_covered(image), k_image_width, k_image_height));
        static_cast<void>(model.process(with_a_block_covered(image), k_image_width, k_image_height));
        EXPECT_FALSE(model.has_baseline());
        static_cast<void>(model.process(image, k_image_width, k_image_height));
        ASSERT_TRUE(model.has_baseline());
        static_cast<void>(model.process(image, k_image_width, k_image_height));
        EXPECT_LT(std::ranges::max(model.departures()), 1.0e-3F);

        const auto smaller = top_left_crop(image, 56, 84);
        static_cast<void>(model.process(smaller, 84, 56));
        EXPECT_TRUE(model.departures().empty());
        ASSERT_TRUE(model.has_baseline());
        static_cast<void>(model.process(smaller, 84, 56));
        EXPECT_EQ(model.departures().size(), static_cast<size_t>(DinoV2Model::tokens(84, 56) - 1));

        ASSERT_TRUE(model.submit(image, k_image_width, k_image_height));
        EXPECT_THROW(model.forget_baseline(), std::logic_error);
        EXPECT_THROW(model.learn_baseline(1), std::logic_error);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!model.ready() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        static_cast<void>(model.collect());

        model.forget_baseline();
        EXPECT_FALSE(model.learns_baseline());
        static_cast<void>(model.process(image, k_image_width, k_image_height));
        EXPECT_TRUE(model.departures().empty());
    }

} // namespace
} // namespace MayaFlux::Test
