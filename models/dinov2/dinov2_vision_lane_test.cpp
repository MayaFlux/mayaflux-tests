#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include <filesystem>

#include "../../support/vision_test_support.hpp"

#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/IO/Tensor/SafetensorsFormat.hpp"
#include "MayaFlux/IO/Tensor/TorchFormat.hpp"
#include "MayaFlux/Yantra/Executors/Vision/DinoV2Model.hpp"
#include "MayaFlux/Yantra/Extractors/VisionExtractor.hpp"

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
    const fs::path k_depth_head = "data/tensors/dinov2_vits14/dinov2_vits14_nyu_linear_head.pth";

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

    std::vector<float> depth_values(const std::shared_ptr<Kakshya::TextureContainer>& depth)
    {
        const auto& layers = depth->get_data();
        const auto* values = layers.empty() ? nullptr : std::get_if<std::vector<float>>(&layers.front());
        return values ? *values : std::vector<float> {};
    }

    KV::VisionQuery anomaly_query()
    {
        KV::VisionQuery query;
        query.intents = KV::VisionIntent::DetectAnomaly;
        query.detect_anomaly = KV::DetectAnomalyParams { .warmup_frames = 1, .baseline_frames = 2 };
        return query;
    }

    KV::VisionQuery depth_query()
    {
        KV::VisionQuery query;
        query.intents = KV::VisionIntent::EstimateDepth;
        query.estimate_depth = KV::EstimateDepthParams {};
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
        ASSERT_TRUE(got.embedding.has_value());
        EXPECT_EQ(got.embedding->spec().name, "embedding");
        EXPECT_EQ(got.embedding->spec().shape, (std::vector<uint64_t> { want.size() }));
        const auto values = got.embedding->to_vector<float>();
        ASSERT_TRUE(values.has_value());
        ASSERT_EQ(values->size(), want.size());
        for (size_t n = 0; n < want.size(); ++n) {
            ASSERT_NEAR((*values)[n], want[n], 5.0e-3F + 2.0e-3F * std::abs(want[n])) << n;
        }
    }

    std::vector<float> embedding_values(const KV::EmbedAnalysis& embed)
    {
        return embed.embedding ? embed.embedding->to_vector<float>().value_or(std::vector<float> {}) : std::vector<float> {};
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
    ASSERT_NE(analysis.embed->patches, nullptr);

    const uint64_t tokens = static_cast<uint64_t>(analysis.embed->grid_w) * analysis.embed->grid_h + 1;
    EXPECT_TRUE(analysis.embed->patches->is_held());
    const auto& patches = analysis.embed->patches->get_data();
    EXPECT_EQ(patches.spec().name, "patches");
    EXPECT_EQ(patches.spec().shape, (std::vector<uint64_t> { k_width, tokens }));
    const auto features = patches.to_vector<float>();
    ASSERT_TRUE(features.has_value());
    const auto class_token = embedding_values(*analysis.embed);
    for (uint32_t feature = 0; feature < k_width; ++feature) {
        ASSERT_NEAR((*features)[feature * tokens], class_token[feature], 5.0e-3F + 2.0e-3F * std::abs(class_token[feature])) << feature;
    }

    ASSERT_TRUE(analysis.classify.has_value());
    ASSERT_NE(analysis.classify->scores, nullptr);
    EXPECT_TRUE(analysis.classify->scores->is_held());
    const auto& held_scores = analysis.classify->scores->get_data();
    EXPECT_EQ(held_scores.spec().name, "class_scores");
    EXPECT_EQ(held_scores.spec().shape, (std::vector<uint64_t> { scores.size() }));
    const auto read_scores = held_scores.to_vector<float>();
    ASSERT_TRUE(read_scores.has_value());
    for (size_t n = 0; n < scores.size(); ++n) {
        ASSERT_NEAR((*read_scores)[n], scores[n], 5.0e-3F + 2.0e-3F * std::abs(scores[n])) << n;
    }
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
    ASSERT_TRUE(analysis.embed->embedding.has_value());
    EXPECT_EQ(analysis.embed->embedding->spec().shape, (std::vector<uint64_t> { 2ULL * k_width }));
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
    expect_same_embedding(*second.embed, embedding_values(*first.embed));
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
    expect_same_embedding(*after.embed, embedding_values(*before.embed));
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
    expect_same_embedding(*got->embed, embedding_values(*want.embed));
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

    ASSERT_TRUE(analysis.assembly);
    ASSERT_EQ(Kinesis::Vision::vision_boxes(analysis.assembly).size(), 1U);
    EXPECT_GT(Kinesis::Vision::vision_boxes(analysis.assembly)[0].width(), 0.95F);
    EXPECT_GT(Kinesis::Vision::vision_boxes(analysis.assembly)[0].height(), 0.95F);
    ASSERT_NE(analysis.class_map, nullptr);
}

TEST_F(DinoV2VisionLaneTest, AClassMaskOfNoClassIsEmptyWhetherTheIndexIsOutOfRangeOrNothingMatches)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    VisionAnalyzer analyzer(lane_config(class_mask_query({ 9999 })));

    const auto analysis = analyzer.analyze_vision(lane_frame());

    ASSERT_TRUE(analysis.assembly);
    EXPECT_TRUE(Kinesis::Vision::vision_boxes(analysis.assembly).empty());
    EXPECT_TRUE(Kinesis::Vision::vision_contours(analysis.assembly).empty());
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
    ASSERT_NE(analysis.class_scores, nullptr);
    EXPECT_TRUE(analysis.class_scores->is_held());
    const auto& held = analysis.class_scores->get_data();
    EXPECT_EQ(held.spec().name, "class_scores");
    EXPECT_EQ(held.spec().shape, (std::vector<uint64_t> { classes, static_cast<uint64_t>(cells) + 1 }));
    const auto rows = held.to_vector<float>();
    ASSERT_TRUE(rows.has_value());
    for (uint32_t k = 0; k < classes; ++k) {
        for (uint32_t cell = 0; cell < cells; ++cell) {
            const float want = scores[static_cast<size_t>(k) * cells + cell];
            ASSERT_NEAR((*rows)[static_cast<size_t>(k) * (cells + 1) + cell + 1], want, 5.0e-3F + 2.0e-3F * std::abs(want));
        }
    }

    const auto map = read_floats(analysis.class_map->to_image(0));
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

    ASSERT_TRUE(first.assembly);
    ASSERT_TRUE(second.assembly);
    EXPECT_EQ(Kinesis::Vision::vision_boxes(first.assembly).size(), Kinesis::Vision::vision_boxes(second.assembly).size());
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

TEST_F(DinoV2VisionLaneTest, ElementsOfAClassMaskCarryTheirMostFrequentClassAndItsMeanProbability)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    VisionAnalyzer analyzer(lane_config(class_mask_query({})));

    const auto analysis = analyzer.analyze_vision(lane_frame());

    ASSERT_TRUE(analysis.assembly);
    const auto boxes = Kinesis::Vision::vision_boxes(analysis.assembly);
    const auto class_ids = Kinesis::Vision::vision_box_values<uint32_t>(analysis.assembly, "class_id");
    const auto class_confidence = Kinesis::Vision::vision_box_values<float>(analysis.assembly, "class_confidence");
    ASSERT_EQ(boxes.size(), 1U);
    ASSERT_EQ(class_ids.size(), boxes.size());
    ASSERT_EQ(class_confidence.size(), boxes.size());
    ASSERT_NE(analysis.class_map, nullptr);

    const auto map = read_floats(analysis.class_map->to_image(0));
    const size_t texels = map.size() / 4;
    std::map<uint32_t, size_t> counts;
    double probability = 0.0;
    for (size_t texel = 0; texel < texels; ++texel) {
        ++counts[static_cast<uint32_t>(std::lround(map[texel * 4 + 2]))];
        probability += map[texel * 4 + 1];
    }
    const auto leader = std::ranges::max_element(counts, [](const auto& a, const auto& b) { return a.second < b.second; });
    ASSERT_NE(leader, counts.end());
    EXPECT_GT(counts[class_ids[0]], 0U);
    if (leader->second * 10 > texels * 6)
        EXPECT_EQ(class_ids[0], leader->first);
    EXPECT_NEAR(class_confidence[0], probability / static_cast<double>(texels), 2.0e-2);
    EXPECT_GT(class_confidence[0], 0.0F);
    EXPECT_LE(class_confidence[0], 1.0F);
}

TEST_F(DinoV2VisionLaneTest, AnElementsClassCanBePickedByLabelAndNoLabelPicksNothing)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    VisionAnalyzer analyzer(lane_config(class_mask_query({})));
    const auto analysis = analyzer.analyze_vision(lane_frame());
    ASSERT_TRUE(analysis.assembly);
    ASSERT_EQ(Kinesis::Vision::vision_box_values<uint32_t>(analysis.assembly, "class_id").size(), 1U);
    const uint32_t own = Kinesis::Vision::vision_box_values<uint32_t>(analysis.assembly, "class_id")[0];

    Yantra::VisionExtractor extractor;
    EXPECT_EQ(extractor.select_element(analysis, Yantra::ElementFocus { .criterion = Yantra::ElementCriterion::Label, .label = own }), 0U);
    EXPECT_FALSE(extractor.select_element(analysis, Yantra::ElementFocus { .criterion = Yantra::ElementCriterion::Label, .label = own + 1 }).has_value());
}

TEST_F(DinoV2VisionLaneTest, FramesOfAnotherShapeThroughOneAnalyzerEachGetTheirOwnGridAndClassMapAndTheFirstIsUnchangedAfterwards)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    constexpr uint32_t wide_width = 2 * k_frame_size;
    std::vector<float> pixels(static_cast<size_t>(wide_width) * k_frame_size * 4);
    for (uint32_t y = 0; y < k_frame_size; ++y) {
        for (uint32_t x = 0; x < wide_width; ++x) {
            const size_t at = (static_cast<size_t>(y) * wide_width + x) * 4;
            pixels[at] = static_cast<float>(x) / wide_width;
            pixels[at + 1] = static_cast<float>(y) / k_frame_size;
            pixels[at + 2] = 0.5F + 0.5F * std::sin(0.2F * static_cast<float>(x + y));
            pixels[at + 3] = 1.0F;
        }
    }
    const auto wide = rgba_image(wide_width, k_frame_size, pixels);
    const auto square = lane_frame();
    ASSERT_TRUE(wide && square);

    auto query = class_mask_query({});
    query.intents = query.intents | KV::VisionIntent::Embed;
    query.embed = KV::EmbedParams {};
    VisionAnalyzer analyzer(lane_config(query));

    const auto first = analyzer.analyze_vision(square);
    const auto other = analyzer.analyze_vision(wide);
    const auto again = analyzer.analyze_vision(square);

    ASSERT_TRUE(first.embed.has_value() && other.embed.has_value() && again.embed.has_value());
    EXPECT_EQ(first.embed->grid_w, 8U);
    EXPECT_EQ(first.embed->grid_h, 8U);
    EXPECT_EQ(other.embed->grid_w, 8U);
    EXPECT_EQ(other.embed->grid_h, 4U);
    ASSERT_NE(first.class_map, nullptr);
    ASSERT_NE(other.class_map, nullptr);
    EXPECT_EQ(first.class_map->to_image(0)->get_width(), k_frame_size);
    EXPECT_EQ(first.class_map->to_image(0)->get_height(), k_frame_size);
    EXPECT_EQ(other.class_map->to_image(0)->get_width(), k_frame_size);
    EXPECT_EQ(other.class_map->to_image(0)->get_height(), k_frame_size / 2);
    ASSERT_TRUE(other.assembly);
    EXPECT_EQ(Kinesis::Vision::vision_box_values<uint32_t>(other.assembly, "class_id").size(), Kinesis::Vision::vision_boxes(other.assembly).size());
    expect_same_embedding(*again.embed, embedding_values(*first.embed));
}

TEST_F(DinoV2VisionLaneTest, LabelClassesOfAnExecutorThatHasNotRunIsEmpty)
{
    Yantra::VisionGpuExecutor executor;
    const auto frame = lane_frame();
    ASSERT_TRUE(frame);
    EXPECT_TRUE(executor.label_classes(frame, 3, 21, k_frame_size, k_frame_size).empty());
    EXPECT_TRUE(executor.label_classes(frame, 0, 21, k_frame_size, k_frame_size).empty());
    EXPECT_TRUE(executor.label_classes(frame, 3, 0, k_frame_size, k_frame_size).empty());
    EXPECT_TRUE(executor.label_classes(nullptr, 3, 21, k_frame_size, k_frame_size).empty());
}

TEST_F(DinoV2VisionLaneTest, DepthComesAtTheModelsSizeAsTheModelItselfGivesIt)
{
    if (!lane_weights_present() || !fs::exists(k_depth_head)) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    const auto frame = lane_frame();
    DinoV2Model reference(lane_tensors<IO::SafetensorsReader>(k_backbone));
    reference.attach_depth_head(lane_tensors<IO::TorchCheckpointReader>(k_depth_head), 0.001F, 10.0F);
    static_cast<void>(reference.process(normalised_planes(frame), k_frame_size, k_frame_size));
    const auto cells = reference.depth();
    const auto [least, most] = std::ranges::minmax(cells);

    VisionAnalyzer analyzer(lane_config(depth_query()));
    const auto analysis = analyzer.analyze_vision(frame);

    ASSERT_NE(analysis.depth, nullptr);
    const auto image = analysis.depth->to_image(0);
    ASSERT_EQ(image->get_width(), k_frame_size);
    ASSERT_EQ(image->get_height(), k_frame_size);
    const auto map = depth_values(analysis.depth);
    ASSERT_EQ(map.size(), static_cast<size_t>(k_frame_size) * k_frame_size);
    for (const float value : map) {
        ASSERT_GE(value, least - 1.0e-3F);
        ASSERT_LE(value, most + 1.0e-3F);
    }
    const auto side = static_cast<size_t>(k_frame_size / DinoV2Model::patch_size) * DinoV2Model::depth_upsample;
    ASSERT_EQ(cells.size(), side * side);
    EXPECT_NEAR(map.front(), cells.front(), 1.0e-2F);
    EXPECT_NEAR(map.back(), cells.back(), 1.0e-2F);
}

TEST_F(DinoV2VisionLaneTest, DepthClassMaskAndClassifyShareRunAfterRunAndTheirResultsStayReadable)
{
    if (!lane_weights_present() || !fs::exists(k_depth_head)) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    auto query = class_mask_query({}, KV::VisionIntent::EstimateDepth | KV::VisionIntent::Classify | KV::VisionIntent::Embed);
    query.estimate_depth = KV::EstimateDepthParams {};
    query.classify = KV::ClassifyParams {};
    query.embed = KV::EmbedParams {};
    VisionAnalyzer analyzer(lane_config(query));
    const auto frame = lane_frame();

    const auto first = analyzer.analyze_vision(frame);
    ASSERT_NE(first.depth, nullptr);
    ASSERT_NE(first.class_map, nullptr);
    ASSERT_TRUE(first.classify.has_value());
    ASSERT_TRUE(first.embed.has_value());
    const auto depth = depth_values(first.depth);
    const auto classes = read_floats(first.class_map->to_image(0));
    const auto label = first.classify->top[0].first;
    const auto embedding = embedding_values(*first.embed);

    for (int run = 0; run < 3; ++run) {
        const auto again = analyzer.analyze_vision(frame);
        ASSERT_NE(again.depth, nullptr) << run;
        ASSERT_NE(again.class_map, nullptr) << run;
        const auto depth_again = depth_values(again.depth);
        const auto classes_again = read_floats(again.class_map->to_image(0));
        ASSERT_EQ(depth_again.size(), depth.size());
        ASSERT_EQ(classes_again.size(), classes.size());
        for (size_t n = 0; n < depth.size(); ++n) {
            ASSERT_NEAR(depth_again[n], depth[n], 1.0e-3F) << run << " at " << n;
        }
        for (size_t n = 0; n < classes.size(); ++n) {
            ASSERT_NEAR(classes_again[n], classes[n], 1.0e-3F) << run << " at " << n;
        }
        EXPECT_EQ(again.classify->top[0].first, label);
        const auto patches = again.embed->patches->get_data().to_vector<float>();
        ASSERT_TRUE(patches.has_value());
        const size_t tokens = patches->size() / k_width;
        for (size_t feature = 0; feature < k_width; ++feature) {
            ASSERT_NEAR((*patches)[feature * tokens], embedding[feature], 5.0e-3F + 2.0e-3F * std::abs(embedding[feature])) << run;
        }
    }
}

TEST_F(DinoV2VisionLaneTest, DepthStepsWithoutWaitingAndSurvivesAResetInFlight)
{
    if (!lane_weights_present() || !fs::exists(k_depth_head)) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    const auto frame = lane_frame();
    VisionAnalyzer analyzer(lane_config(depth_query()));

    static_cast<void>(analyzer.advance(frame));
    analyzer.reset();
    std::optional<KV::VisionAnalysis> got;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (!got && std::chrono::steady_clock::now() < deadline) {
        got = analyzer.advance(frame);
        std::this_thread::yield();
    }

    ASSERT_TRUE(got.has_value());
    ASSERT_NE(got->depth, nullptr);
    EXPECT_FALSE(got->classify.has_value());
}

TEST_F(DinoV2VisionLaneTest, AnomalyAppearsOnceTheBaselineIsLearnedAndIsLearnedAgainWhenAsked)
{
    if (!lane_weights_present()) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    VisionAnalyzer analyzer(lane_config(anomaly_query()));
    const auto frame = lane_frame();

    const auto learns_then_compares = [&] {
        for (int run = 0; run < 3; ++run) {
            const auto learning = analyzer.analyze_vision(frame);
            EXPECT_EQ(learning.anomaly, nullptr) << run;
            EXPECT_FALSE(learning.anomaly_peak.has_value()) << run;
        }
        const auto compared = analyzer.analyze_vision(frame);
        ASSERT_NE(compared.anomaly, nullptr);
        ASSERT_TRUE(compared.anomaly_peak.has_value());
        EXPECT_LT(*compared.anomaly_peak, 1.0e-3F);
        EXPECT_EQ(compared.anomaly->to_image(0)->get_width(), k_frame_size);
        const auto map = depth_values(compared.anomaly);
        ASSERT_EQ(map.size(), static_cast<size_t>(k_frame_size) * k_frame_size);
        EXPECT_LT(*std::ranges::max_element(map), 1.0e-3F);
    };

    learns_then_compares();
    analyzer.reset_baseline();
    learns_then_compares();
    analyzer.reset();
    learns_then_compares();
}

TEST_F(DinoV2VisionLaneTest, AnomalyRunsBesideDepthAndAClassMaskAndStepsWithoutWaiting)
{
    if (!lane_weights_present() || !fs::exists(k_depth_head)) {
        GTEST_SKIP() << "the DINOv2 weights are not present";
    }
    auto query = class_mask_query({}, KV::VisionIntent::DetectAnomaly | KV::VisionIntent::EstimateDepth);
    query.detect_anomaly = anomaly_query().detect_anomaly;
    query.estimate_depth = KV::EstimateDepthParams {};
    VisionAnalyzer analyzer(lane_config(query));
    const auto frame = lane_frame();

    const auto step = [&] {
        std::optional<KV::VisionAnalysis> got;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        while (!got && std::chrono::steady_clock::now() < deadline) {
            got = analyzer.advance(frame);
            std::this_thread::yield();
        }
        return got;
    };

    for (int run = 0; run < 3; ++run) {
        const auto learning = step();
        ASSERT_TRUE(learning.has_value()) << run;
        EXPECT_EQ(learning->anomaly, nullptr) << run;
        EXPECT_NE(learning->depth, nullptr) << run;
    }
    for (int run = 0; run < 3; ++run) {
        const auto compared = step();
        ASSERT_TRUE(compared.has_value()) << run;
        ASSERT_NE(compared->anomaly, nullptr) << run;
        ASSERT_NE(compared->depth, nullptr) << run;
        ASSERT_NE(compared->class_map, nullptr) << run;
        EXPECT_LT(*compared->anomaly_peak, 1.0e-3F) << run;
    }
}

} // namespace MayaFlux::Test::Vision
