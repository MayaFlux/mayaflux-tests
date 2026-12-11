#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/vision_test_support.hpp"

#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/Yantra/Executors/TextureExecutionContext.hpp"
#include "MayaFlux/Yantra/Workflows/Vision/VisionMatrix.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test::Vision {

namespace KV = MayaFlux::Kinesis::Vision;
using Yantra::GpuComputeConfig;
using Yantra::TextureExecutionContext;
using Yantra::VisionAnalyzer;
using Yantra::VisionAnalyzerConfig;
using Yantra::VisionGpuExecutor;
using Yantra::VisionExtractMode;
using Yantra::Vision::VisionMatrix;

namespace {

    Portal::Graphics::TextureLoom& ownership_loom()
    {
        return Portal::Graphics::get_texture_manager();
    }

    bool resident(const ImageHandle& image)
    {
        return image && image->is_initialized();
    }

    std::unique_ptr<TextureExecutionContext> ownership_context()
    {
        return std::make_unique<TextureExecutionContext>(
            GpuComputeConfig { .shader_path = "unused.comp" },
            Portal::Graphics::ImageFormat::RGBA8, TextureExecutionContext::OutputMode::IMAGE);
    }

    ImageHandle ownership_squares(uint32_t size)
    {
        return pattern_frame(size, [size](uint32_t x, uint32_t y) {
            const bool inside = x > size / 8 && x < size / 2 && y > size / 8 && y < size / 2;
            return inside ? glm::vec4 { 1.0F } : glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F };
        });
    }

} // namespace

class VisionImageOwnershipTest : public VisionGpuFixture { };

TEST_F(VisionImageOwnershipTest, AStagedImageStaysResidentUntilTheContextStagesAnother)
{
    const auto first = ownership_loom().create_2d(8, 8);
    const auto second = ownership_loom().create_2d(8, 8);
    auto context = ownership_context();

    context->stage_image(first);
    ownership_loom().release_image(first);
    EXPECT_TRUE(resident(first));

    context->stage_image(second);
    ownership_loom().release_image(second);
    EXPECT_FALSE(resident(first));
    EXPECT_TRUE(resident(second));

    context.reset();
    EXPECT_FALSE(resident(second));
}

TEST_F(VisionImageOwnershipTest, StagingTheSameImageAgainTakesNoSecondHold)
{
    const auto image = ownership_loom().create_2d(8, 8);
    auto context = ownership_context();

    context->stage_image(image);
    context->stage_image(image);
    ownership_loom().release_image(image);
    context.reset();

    EXPECT_FALSE(resident(image));
}

TEST_F(VisionImageOwnershipTest, ADestroyedContextReleasesItsOutputImages)
{
    auto context = ownership_context();

    context->prepare_output_image(8, 8);
    const auto small = context->get_output_image(0);
    context->prepare_output_image(16, 16);
    const auto large = context->get_output_image(0);
    ASSERT_TRUE(resident(small));
    ASSERT_TRUE(resident(large));
    ownership_loom().retain_image(large);

    context.reset();

    EXPECT_FALSE(resident(small));
    EXPECT_TRUE(resident(large));
    ownership_loom().release_image(large);
    EXPECT_FALSE(resident(large));
}

TEST_F(VisionImageOwnershipTest, AnExecutorReleasesItsFlowImagesOnANewFrameSizeAndWhenDestroyed)
{
    const auto sequence = KV::VisionSequence::Builder {}.rgba_to_gray().optical_flow_dense().build();
    auto executor = std::make_unique<VisionGpuExecutor>();

    const auto flow_at = [&](uint32_t size) {
        (void)executor->run(sequence, flow_frame(size, 0.0F, 0.0F, false), size, size);
        return executor->run(sequence, flow_frame(size, 2.0F, 1.0F, false), size, size).flow;
    };

    const auto small = flow_at(128);
    ASSERT_TRUE(resident(small));

    const auto large = flow_at(192);
    ASSERT_TRUE(resident(large));
    EXPECT_FALSE(resident(small));

    executor.reset();
    EXPECT_FALSE(resident(large));
}

TEST_F(VisionImageOwnershipTest, AnAnalysisHoldsItsResultImagesAfterTheAnalyzerIsGone)
{
    KV::VisionQuery query;
    query.intents = KV::VisionIntent::DetectEdges;
    query.detect_edges.emplace();
    auto analyzer = std::make_unique<VisionAnalyzer>(VisionAnalyzerConfig { .method = query.intents, .query = query });

    const auto frame = ownership_squares(64);
    auto analysis = analyzer->analyze_vision(frame);
    ASSERT_TRUE(analysis.detect_edges);
    const auto edges = analysis.detect_edges->to_image(0);
    ASSERT_TRUE(resident(edges));

    analyzer.reset();
    EXPECT_TRUE(resident(edges));

    analysis.detect_edges.reset();
    EXPECT_FALSE(resident(edges));
    EXPECT_TRUE(resident(frame));
}

TEST_F(VisionImageOwnershipTest, SteppedAnalysisKeepsWorkingAsTheFrameSizeChanges)
{
    KV::VisionQuery query;
    query.intents = KV::VisionIntent::FindElements;
    query.find_elements.emplace();
    VisionAnalyzer analyzer(VisionAnalyzerConfig { .method = query.intents, .query = query });

    for (const uint32_t size : { 64U, 128U, 64U, 128U }) {
        const auto frame = ownership_squares(size);
        std::optional<KV::VisionAnalysis> analysis;
        for (int polls = 0; polls < 100000 && !analysis; ++polls) {
            analysis = analyzer.advance(frame);
        }
        ownership_loom().release_image(frame);

        ASSERT_TRUE(analysis.has_value()) << "size " << size;
        ASSERT_TRUE(analysis->assembly) << "size " << size;
        EXPECT_EQ(Kinesis::Vision::vision_boxes(analysis->assembly).size(), 1U) << "size " << size;
        ASSERT_TRUE(analyzer.get_frame());
        EXPECT_TRUE(resident(analyzer.get_frame()->to_image(0)));
    }
}

TEST_F(VisionImageOwnershipTest, AnExtractorReleasesItsRegionCropsWhenDestroyed)
{
    const auto frame = ownership_squares(64);
    KV::VisionAnalysis analysis;
    analysis.assembly = Kinesis::Vision::make_vision_assembly();
    MayaFlux::Test::Vision::add_elements(*analysis.assembly,
        std::vector<Kinesis::AABB2D> { { .min = { 0.0F, 0.0F }, .max = { 1.0F, 1.0F } } }, {});

    ImageHandle first;
    ImageHandle second;
    {
        Yantra::VisionExtractor extractor;
        first = extractor.crop(frame, analysis, 0, 0);
        ASSERT_TRUE(resident(first));
        second = extractor.crop(first, analysis, 0, 0);
        ASSERT_TRUE(resident(second));
    }

    EXPECT_FALSE(resident(first));
    EXPECT_FALSE(resident(second));
    EXPECT_TRUE(resident(frame));
}

TEST_F(VisionImageOwnershipTest, AMatrixHoldsItsFrameAndExtractionUntilItIsDestroyed)
{
    auto matrix = VisionMatrix::create({ .intents = KV::VisionIntent::FindElements }, VisionExtractMode::Crops);
    const auto frame = ownership_squares(64);
    edit_config<Yantra::VisionExtractorConfig>(*matrix->extractor(), [](auto& c) {
        c.tile_width = 8;
        c.tile_height = 8;
    });

    matrix->execute(frame);
    ownership_loom().release_image(frame);
    EXPECT_TRUE(resident(matrix->frame()));

    matrix->extract(matrix->analysis(), frame);
    const auto extraction = matrix->extraction();
    ASSERT_TRUE(resident(extraction));

    matrix.reset();
    EXPECT_FALSE(resident(frame));
    EXPECT_FALSE(resident(extraction));
}

} // namespace MayaFlux::Test::Vision
