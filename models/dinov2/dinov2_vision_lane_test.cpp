#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <filesystem>

#include "../../support/vision_test_support.hpp"

#include "MayaFlux/IO/Tensor/SafetensorsFormat.hpp"
#include "MayaFlux/IO/Tensor/TorchFormat.hpp"
#include "MayaFlux/Yantra/Executors/Vision/DinoV2Model.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test::Vision {

namespace KV = MayaFlux::Kinesis::Vision;
using Yantra::DinoV2Model;
using Yantra::VisionAnalyzer;
using Yantra::VisionAnalyzerConfig;

namespace {

    namespace fs = std::filesystem;

    constexpr uint32_t k_frame_size = 112;
    constexpr uint32_t k_width = 384;
    const fs::path k_backbone = "data/tensors/dinov2_vits14/dinov2_vits14.safetensors";
    const fs::path k_classifier = "data/tensors/dinov2_vits14/dinov2_vits14_linear_head.pth";
    const fs::path k_voc_head = "data/tensors/dinov2_vits14/dinov2_vits14_voc2012_linear_head.pth";

    class DinoV2VisionLaneTest : public VisionGpuFixture { };

    bool lane_weights_present()
    {
        return fs::exists(k_backbone) && fs::exists(k_classifier) && fs::exists(k_voc_head)
        && fs::exists("data/tensors/dinov2_vits14/dinov2_vits14_voc2012_ms_head.pth");
    }

    template <typename Reader>
    Kakshya::TensorSet lane_tensors(const fs::path& path)
    {
        Reader reader;
        EXPECT_TRUE(reader.open(path.string()));
        auto tensors = reader.read_tensors();
        EXPECT_TRUE(tensors.has_value());
        return tensors ? std::move(*tensors) : Kakshya::TensorSet {};
    }

    ImageHandle lane_frame()
    {
        return pattern_frame(k_frame_size, [](uint32_t x, uint32_t y) {
            const float u = static_cast<float>(x) / k_frame_size;
            const float v = static_cast<float>(y) / k_frame_size;
            const bool disc = (u - 0.4F) * (u - 0.4F) + (v - 0.5F) * (v - 0.5F) < 0.04F;
            return disc ? glm::vec4 { 0.9F, 0.3F, 0.1F, 1.0F }
                        : glm::vec4 { u, v, 0.5F + 0.5F * std::sin(12.0F * (u + v)), 1.0F };
        });
    }

    std::vector<float> normalised_planes(const ImageHandle& frame)
    {
        const auto rgba = read_floats(frame);
        constexpr std::array<float, 3> mean { 0.485F, 0.456F, 0.406F };
        constexpr std::array<float, 3> deviation { 0.229F, 0.224F, 0.225F };
        const size_t texels = static_cast<size_t>(k_frame_size) * k_frame_size;
        std::vector<float> planes(3 * texels);
        for (size_t texel = 0; texel < texels; ++texel) {
            for (size_t channel = 0; channel < 3; ++channel) {
                planes[channel * texels + texel] = (rgba[texel * 4 + channel] - mean[channel]) / deviation[channel];
            }
        }
        return planes;
    }

    VisionAnalyzerConfig lane_config(const KV::VisionQuery& query)
    {
        auto config = analyzer_config(query);
        config.model_side = k_frame_size;
        return config;
    }

    KV::VisionQuery classify_and_embed(bool keep_patches = true)
    {
        KV::VisionQuery query;
        query.intents = KV::VisionIntent::Classify | KV::VisionIntent::Embed;
        query.classify = KV::ClassifyParams { .top_k = 3 };
        query.embed = KV::EmbedParams { .keep_patches = keep_patches };
        return query;
    }

    KV::VisionQuery class_mask_query(std::vector<uint32_t> classes, KV::VisionIntent also = KV::VisionIntent::NONE)
    {
        KV::VisionQuery query;
        query.intents = KV::VisionIntent::FindElements | also;
        KV::FindElementsParams find;
        find.segmentation.space = KV::SegmentationSpace::ClassMask;
        find.segmentation.method = KV::ThresholdParams { .value = 0.5F };
        find.segmentation.classes = { .vocabulary = KV::LabelVocabulary::Voc2012, .classes = std::move(classes) };
        query.find_elements = find;
        return query;
    }

    void expect_same_embedding(const KV::EmbedAnalysis& got, const std::vector<float>& want)
    {
        ASSERT_EQ(got.embedding.size(), want.size());
        for (size_t n = 0; n < want.size(); ++n) {
            ASSERT_NEAR(got.embedding[n], want[n], 5.0e-3F + 2.0e-3F * std::abs(want[n])) << n;
        }
    }

}

TEST_F(DinoV2VisionLaneTest, TheModelLaneAgreesWithTheModelRunOnTheSameFrame)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    const auto frame = lane_frame();
    DinoV2Model reference(lane_tensors<IO::SafetensorsReader>(k_backbone));
    reference.attach_head(KV::LabelVocabulary::ImageNet1k, lane_tensors<IO::TorchCheckpointReader>(k_classifier));
    static_cast<void>(reference.process(normalised_planes(frame), k_frame_size, k_frame_size));
    const auto scores = reference.class_scores();

    VisionAnalyzer analyzer(lane_config(classify_and_embed()));
    const auto analysis = analyzer.analyze_vision(frame);

    ASSERT_TRUE(analysis.embed.has_value());
    expect_same_embedding(*analysis.embed, reference.embedding());
    EXPECT_EQ(analysis.embed->width, k_width);
    EXPECT_EQ(analysis.embed->grid_w, k_frame_size / DinoV2Model::patch_size);
    EXPECT_EQ(analysis.embed->grid_h, k_frame_size / DinoV2Model::patch_size);
    EXPECT_NE(analysis.embed->patches, nullptr);

    ASSERT_TRUE(analysis.classify.has_value());
    ASSERT_EQ(analysis.classify->top.size(), 3U);
    EXPECT_EQ(analysis.classify->top[0].first, static_cast<uint32_t>(std::ranges::max_element(scores) - scores.begin()));
    float previous = 1.0F;
    float total = 0.0F;
    for (const auto& [label, probability] : analysis.classify->top) {
        EXPECT_LT(label, 1000U);
        EXPECT_LE(probability, previous);
        EXPECT_GT(probability, 0.0F);
        previous = probability;
        total += probability;
    }
    EXPECT_LE(total, 1.0F + 1.0e-4F);
}

TEST_F(DinoV2VisionLaneTest, EmbedWithoutKeepingPatchesHoldsNoDeviceBufferAndTopKBeyondTheVocabularyIsClamped)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    auto query = classify_and_embed(false);
    query.classify->top_k = 5000;
    VisionAnalyzer analyzer(lane_config(query));

    const auto analysis = analyzer.analyze_vision(lane_frame());

    ASSERT_TRUE(analysis.embed.has_value());
    EXPECT_EQ(analysis.embed->patches, nullptr);
    EXPECT_EQ(analysis.embed->embedding.size(), 2U * k_width);
    ASSERT_TRUE(analysis.classify.has_value());
    EXPECT_EQ(analysis.classify->top.size(), 1000U);
    query.classify->top_k = 0;
    VisionAnalyzer none(lane_config(query));
    const auto empty = none.analyze_vision(lane_frame());
    ASSERT_TRUE(empty.classify.has_value());
    EXPECT_TRUE(empty.classify->top.empty());
}

TEST_F(DinoV2VisionLaneTest, TheModelLaneRunsBesideAClassicalIntentAndRepeatedCallsAgree)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    KV::VisionQuery query;
    query.intents = KV::VisionIntent::DetectEdges | KV::VisionIntent::Embed;
    query.detect_edges = KV::DetectEdgesParams {};
    query.embed = KV::EmbedParams {};
    VisionAnalyzer analyzer(lane_config(query));
    const auto frame = lane_frame();

    const auto first = analyzer.analyze_vision(frame);
    const auto second = analyzer.analyze_vision(frame);

    ASSERT_NE(first.detect_edges, nullptr);
    ASSERT_TRUE(first.embed.has_value());
    ASSERT_TRUE(second.embed.has_value());
    EXPECT_FALSE(first.classify.has_value());
    expect_same_embedding(*second.embed, first.embed->embedding);
}

TEST_F(DinoV2VisionLaneTest, AClassifyRequestAfterAnEmbedRequestAttachesTheHeadAndKeepsTheBackbone)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    KV::VisionQuery embed_only;
    embed_only.intents = KV::VisionIntent::Embed;
    embed_only.embed = KV::EmbedParams {};
    VisionAnalyzer analyzer(lane_config(embed_only));
    const auto frame = lane_frame();

    const auto before = analyzer.analyze_vision(frame);
    EXPECT_FALSE(before.classify.has_value());

    auto config = analyzer.config<VisionAnalyzerConfig>();
    config.method = KV::VisionIntent::Embed | KV::VisionIntent::Classify;
    config.query.classify = KV::ClassifyParams {};
    analyzer.set_config(config);
    const auto after = analyzer.analyze_vision(frame);

    ASSERT_TRUE(after.classify.has_value());
    EXPECT_EQ(after.classify->top.size(), 5U);
    ASSERT_TRUE(before.embed.has_value());
    ASSERT_TRUE(after.embed.has_value());
    expect_same_embedding(*after.embed, before.embed->embedding);
}

TEST_F(DinoV2VisionLaneTest, MissingWeightsAreRefusedByNameAndTheClassicalIntentsStillRun)
{
    auto query = classify_and_embed();
    auto config = lane_config(query);
    config.weights_path = "data/tensors/dinov2_vits14/no_such_weights.safetensors";
    VisionAnalyzer analyzer(config);
    EXPECT_THROW(static_cast<void>(analyzer.analyze_vision(lane_frame())), std::runtime_error);

    KV::VisionQuery edges;
    edges.intents = KV::VisionIntent::DetectEdges;
    edges.detect_edges = KV::DetectEdgesParams {};
    VisionAnalyzer classical(lane_config(edges));
    const auto analysis = classical.analyze_vision(lane_frame());
    EXPECT_NE(analysis.detect_edges, nullptr);
    EXPECT_FALSE(analysis.embed.has_value());
    EXPECT_FALSE(analysis.classify.has_value());
}

TEST_F(DinoV2VisionLaneTest, SteppingTheAnalysisWithoutWaitingGivesTheBlockingResult)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    const auto frame = lane_frame();
    VisionAnalyzer blocking(lane_config(classify_and_embed()));
    const auto want = blocking.analyze_vision(frame);
    ASSERT_TRUE(want.embed.has_value());

    VisionAnalyzer stepped(lane_config(classify_and_embed()));
    std::optional<KV::VisionAnalysis> got;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (!got && std::chrono::steady_clock::now() < deadline) {
        got = stepped.advance(frame);
        std::this_thread::yield();
    }

    ASSERT_TRUE(got.has_value());
    ASSERT_TRUE(got->embed.has_value());
    expect_same_embedding(*got->embed, want.embed->embedding);
    ASSERT_TRUE(got->classify.has_value());
    EXPECT_EQ(got->classify->top[0].first, want.classify->top[0].first);
}

TEST_F(DinoV2VisionLaneTest, ResettingBetweenSteppedAnalysesLeavesTheNextOneComplete)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    const auto frame = lane_frame();
    VisionAnalyzer analyzer(lane_config(classify_and_embed()));

    static_cast<void>(analyzer.advance(frame));
    analyzer.reset();
    std::optional<KV::VisionAnalysis> got;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (!got && std::chrono::steady_clock::now() < deadline) {
        got = analyzer.advance(frame);
        std::this_thread::yield();
    }

    ASSERT_TRUE(got.has_value());
    EXPECT_TRUE(got->embed.has_value());
    EXPECT_TRUE(got->classify.has_value());
}

TEST_F(DinoV2VisionLaneTest, AClassMaskOfEveryClassIsOneElementAcrossTheFrame)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    VisionAnalyzer analyzer(lane_config(class_mask_query({})));

    const auto analysis = analyzer.analyze_vision(lane_frame());

    ASSERT_TRUE(analysis.find_elements.has_value());
    ASSERT_EQ(analysis.find_elements->boxes.size(), 1U);
    EXPECT_GT(analysis.find_elements->boxes[0].w, 0.95F);
    EXPECT_GT(analysis.find_elements->boxes[0].h, 0.95F);
    ASSERT_NE(analysis.class_map, nullptr);
}

TEST_F(DinoV2VisionLaneTest, AClassMaskOfNoClassIsEmptyWhetherTheIndexIsOutOfRangeOrNothingMatches)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    VisionAnalyzer analyzer(lane_config(class_mask_query({ 9999 })));

    const auto analysis = analyzer.analyze_vision(lane_frame());

    ASSERT_TRUE(analysis.find_elements.has_value());
    EXPECT_TRUE(analysis.find_elements->boxes.empty());
    EXPECT_TRUE(analysis.find_elements->contours.empty());
}

TEST_F(DinoV2VisionLaneTest, TheClassMapNamesTheClassTheHeadScoresHighestOnMostOfThePatches)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    const auto frame = lane_frame();
    DinoV2Model reference(lane_tensors<IO::SafetensorsReader>(k_backbone));
    reference.attach_head(KV::LabelVocabulary::Voc2012, lane_tensors<IO::TorchCheckpointReader>(k_voc_head));
    static_cast<void>(reference.process(normalised_planes(frame), k_frame_size, k_frame_size));
    const auto scores = reference.patch_scores(KV::LabelVocabulary::Voc2012);
    const uint32_t grid = k_frame_size / DinoV2Model::patch_size;
    const uint32_t cells = grid * grid;
    const uint32_t classes = KV::label_count(KV::LabelVocabulary::Voc2012);

    auto config = lane_config(class_mask_query({}));
    config.voc2012_head_path = k_voc_head.string();
    VisionAnalyzer analyzer(config);
    const auto analysis = analyzer.analyze_vision(frame);

    ASSERT_NE(analysis.class_map, nullptr);
    const auto map = read_floats(analysis.class_map);
    ASSERT_EQ(map.size(), static_cast<size_t>(k_frame_size) * k_frame_size * 4);
    uint32_t agreeing = 0;
    for (uint32_t cell = 0; cell < cells; ++cell) {
        uint32_t best = 0;
        for (uint32_t k = 1; k < classes; ++k) {
            if (scores[static_cast<size_t>(k) * cells + cell] > scores[static_cast<size_t>(best) * cells + cell])
                best = k;
        }
        const uint32_t x = (cell % grid) * DinoV2Model::patch_size + DinoV2Model::patch_size / 2 - 1;
        const uint32_t y = (cell / grid) * DinoV2Model::patch_size + DinoV2Model::patch_size / 2 - 1;
        const size_t at = (static_cast<size_t>(y) * k_frame_size + x) * 4;
        EXPECT_NEAR(map[at], 1.0F, 1.0e-3F);
        EXPECT_GT(map[at + 1], 1.0F / static_cast<float>(classes));
        EXPECT_LE(map[at + 1], 1.0F);
        if (static_cast<uint32_t>(std::lround(map[at + 2])) == best)
            ++agreeing;
    }
    EXPECT_GE(agreeing * 10, cells * 8);
}

TEST_F(DinoV2VisionLaneTest, AClassMaskRunsBesideAClassicalIntentAndTheModelStillAnswersClassify)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    auto query = class_mask_query({}, KV::VisionIntent::DetectEdges | KV::VisionIntent::Classify);
    query.detect_edges = KV::DetectEdgesParams {};
    query.classify = KV::ClassifyParams {};
    VisionAnalyzer analyzer(lane_config(query));
    const auto frame = lane_frame();

    const auto first = analyzer.analyze_vision(frame);
    const auto second = analyzer.analyze_vision(frame);

    ASSERT_TRUE(first.find_elements.has_value());
    ASSERT_TRUE(second.find_elements.has_value());
    EXPECT_EQ(first.find_elements->boxes.size(), second.find_elements->boxes.size());
    EXPECT_NE(first.detect_edges, nullptr);
    ASSERT_TRUE(first.classify.has_value());
    ASSERT_TRUE(second.classify.has_value());
    EXPECT_EQ(first.classify->top[0].first, second.classify->top[0].first);
}

TEST_F(DinoV2VisionLaneTest, AClassMaskOfTheImageNetVocabularyIsRefused)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    auto query = class_mask_query({});
    query.find_elements->segmentation.classes.vocabulary = KV::LabelVocabulary::ImageNet1k;
    VisionAnalyzer analyzer(lane_config(query));

    EXPECT_THROW(static_cast<void>(analyzer.analyze_vision(lane_frame())), std::invalid_argument);
}

} // namespace MayaFlux::Test::Vision
