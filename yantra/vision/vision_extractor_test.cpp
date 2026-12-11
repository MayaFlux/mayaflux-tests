#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/vision_test_support.hpp"
#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/Yantra/Extractors/VisionExtractor.hpp"
#include "MayaFlux/Yantra/Workflows/Vision/VisionMatrix.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test::Vision {

namespace KV = MayaFlux::Kinesis::Vision;
using Yantra::VisionExtraction;
using Yantra::VisionExtractMode;
using Yantra::VisionExtractor;
using Yantra::VisionExtractorConfig;
using Yantra::VisionGpuExecutor;

namespace {

    using Fixture = VisionGpuFixture;

    bool color_close(glm::vec4 a, glm::vec4 b, float tolerance)
    {
        return std::abs(a.r - b.r) < tolerance && std::abs(a.g - b.g) < tolerance
            && std::abs(a.b - b.b) < tolerance && std::abs(a.a - b.a) < tolerance;
    }

    glm::vec4 read_pixel(const ImageHandle& image, uint32_t x, uint32_t y, uint32_t w)
    {
        Kakshya::TextureContainer readback(image, Portal::Graphics::ImageFormat::RGBA8);
        const auto pixels = readback.as_normalised_float(0);
        const size_t idx = (static_cast<size_t>(y) * w + x) * 4;
        if (idx + 3 >= pixels.size())
            return {};
        return { pixels[idx + 0], pixels[idx + 1], pixels[idx + 2], pixels[idx + 3] };
    }

    VisionExtractorConfig extractor_config(VisionExtractMode mode)
    {
        return VisionExtractorConfig { .method = mode };
    }

    using Assembly = std::shared_ptr<Kakshya::MeshAssemblyContainer>;
    using AssemblyIO = Yantra::Datum<Assembly>;
    using Container = std::shared_ptr<Kakshya::SignalSourceContainer>;

    Assembly elements_of(const std::vector<Kinesis::AABB2D>& boxes,
        const std::vector<KV::Contour>& contours = {},
        std::vector<Kakshya::SpatialAttribute> values = {})
    {
        auto assembly = Kinesis::Vision::make_vision_assembly();
        MayaFlux::Test::Vision::add_elements(*assembly, boxes, contours, std::move(values));
        return assembly;
    }

    Assembly keypoints_of(const std::vector<KV::Keypoint>& keypoints)
    {
        auto assembly = Kinesis::Vision::make_vision_assembly();
        Kinesis::Vision::add_vision_keypoints(*assembly, keypoints);
        return assembly;
    }

    template <typename T>
    Kakshya::SpatialAttribute per_box(std::string name, std::vector<T> values)
    {
        return { .name = std::move(name), .scope = Kakshya::SpatialScope::Uniform, .values = std::move(values) };
    }

    std::vector<Kakshya::SpatialAttribute> shape_values()
    {
        return {
            per_box<float>("compactness", { 0.5F, 0.9F, 0.7F }),
            per_box<float>("aspect_ratio", { 1.0F, 3.0F, 2.0F }),
            per_box<float>("neighbor_distance_px", { 10.0F, 5.0F, 20.0F }),
        };
    }

    AssemblyIO framed(const Container& container)
    {
        AssemblyIO input;
        input.set_container(container);
        return input;
    }

    struct ThreeElementScene {
        ImageHandle frame;
        KV::VisionAnalysis analysis;
        std::array<glm::vec4, 3> colors {
            { { 1.0F, 0.0F, 0.0F, 1.0F }, { 0.0F, 1.0F, 0.0F, 1.0F }, { 0.0F, 0.0F, 1.0F, 1.0F } }
        };
    };

    ThreeElementScene make_three_element_scene()
    {
        constexpr uint32_t size = 64;
        ThreeElementScene scene;

        const std::array<std::array<uint32_t, 4>, 3> rects { {
            { 8, 8, 16, 16 },
            { 32, 8, 48, 24 },
            { 16, 32, 48, 48 },
        } };

        scene.frame = pattern_frame(size, [&](uint32_t x, uint32_t y) {
            for (size_t i = 0; i < rects.size(); ++i) {
                if (x >= rects[i][0] && x < rects[i][2] && y >= rects[i][1] && y < rects[i][3])
                    return scene.colors[i];
            }
            return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F };
        });

        std::vector<Kinesis::AABB2D> boxes;
        for (size_t i = 0; i < rects.size(); ++i) {
            const auto fs = static_cast<float>(size);
            boxes.push_back({ .min = { static_cast<float>(rects[i][0]) / fs, static_cast<float>(rects[i][1]) / fs }, .max = { static_cast<float>(rects[i][0]) / fs + static_cast<float>(rects[i][2] - rects[i][0]) / fs, static_cast<float>(rects[i][1]) / fs + static_cast<float>(rects[i][3] - rects[i][1]) / fs } });
        }
        scene.analysis.assembly = elements_of(boxes);
        return scene;
    }

    std::shared_ptr<Kakshya::SignalSourceContainer> layer_stack(uint32_t size, const ImageHandle& layer0, const ImageHandle& layer1)
    {
        auto stack = std::make_shared<Kakshya::TextureContainer>(size, size, Portal::Graphics::ImageFormat::RGBA32F, 2);
        stack->from_image(layer0, 0);
        stack->from_image(layer1, 1);
        return stack;
    }

} // namespace

class VisionExtractorTest : public Fixture { };

TEST_F(VisionExtractorTest, CropReturnsTheFocusedRegionAtItsCentre)
{
    constexpr uint32_t size = 256;
    constexpr uint32_t out_size = 32;
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };
    const glm::vec4 red { 1.0F, 0.0F, 0.0F, 1.0F };

    const auto frame = solid_region_frame(size, region, red);
    ASSERT_TRUE(frame);

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ region });

    VisionExtractor extractor;
    const auto cropped = extractor.crop(frame, analysis, out_size, out_size);
    ASSERT_TRUE(cropped);

    EXPECT_TRUE(color_close(read_pixel(cropped, out_size / 2, out_size / 2, out_size), red, 0.05F));
}

TEST_F(VisionExtractorTest, SampleReportsMeanMinAndMaxOfTheRegion)
{
    constexpr uint32_t size = 256;
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };
    const glm::vec4 blue { 0.0F, 0.0F, 1.0F, 1.0F };

    const auto frame = solid_region_frame(size, region, blue);
    ASSERT_TRUE(frame);

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ region });

    VisionExtractor extractor;
    const auto result = extractor.sample(frame, analysis, size, size);

    EXPECT_TRUE(color_close(result.mean, blue, 0.05F));
    EXPECT_TRUE(color_close(result.min_val, blue, 0.05F));
    EXPECT_TRUE(color_close(result.max_val, blue, 0.05F));
}

TEST_F(VisionExtractorTest, PatchesHoldOneTilePerKeypointInOrder)
{
    constexpr uint32_t size = 256;
    constexpr uint32_t patch = 16;
    const std::array<glm::vec2, 3> centers { { { 0.2F, 0.2F }, { 0.5F, 0.5F }, { 0.8F, 0.8F } } };
    const std::array<glm::vec4, 3> colors { { { 1.0F, 0.0F, 0.0F, 1.0F }, { 0.0F, 1.0F, 0.0F, 1.0F }, { 0.0F, 0.0F, 1.0F, 1.0F } } };

    const auto frame = pattern_frame(size, [&](uint32_t x, uint32_t y) -> glm::vec4 {
        for (size_t i = 0; i < centers.size(); ++i) {
            const auto cx = static_cast<uint32_t>(centers[i].x * size);
            const auto cy = static_cast<uint32_t>(centers[i].y * size);
            if (x >= cx - patch / 2 && x < cx + patch / 2 && y >= cy - patch / 2 && y < cy + patch / 2)
                return colors[i];
        }
        return glm::vec4 { 0.0F };
    });
    ASSERT_TRUE(frame);

    std::vector<KV::Keypoint> keypoints;
    for (const auto& c : centers)
        keypoints.push_back({ .position = c, .response = 1.0F });

    KV::VisionAnalysis analysis;
    analysis.assembly = keypoints_of(keypoints);

    VisionExtractor extractor;
    const auto atlas = extractor.patches(frame, analysis, patch, patch, size, size);
    ASSERT_TRUE(atlas);

    for (size_t i = 0; i < centers.size(); ++i) {
        const auto px = static_cast<uint32_t>(i) * patch + patch / 2;
        EXPECT_TRUE(color_close(read_pixel(atlas, px, patch / 2, patch * static_cast<uint32_t>(centers.size())), colors[i], 0.05F))
            << "patch " << i;
    }
}

TEST_F(VisionExtractorTest, MaskKeepsOnlyTheTargetLabelsSilhouette)
{
    constexpr uint32_t W = 16;
    constexpr uint32_t H = 16;

    const auto image = pattern_frame(W, [](uint32_t x, uint32_t y) -> glm::vec4 {
        const bool square = x >= 1 && x <= 3 && y >= 1 && y <= 3;
        const bool block = x >= 8 && x <= 10 && y >= 8 && y <= 10;
        return square || block ? glm::vec4 { 1.0F } : glm::vec4 { 0.0F };
    });
    ASSERT_TRUE(image);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::FindElements;
    query.find_elements = KV::FindElementsParams {
        .components = { .export_label_buffer = true },
    };

    const auto sequences = KV::resolve(query);
    ASSERT_EQ(sequences.size(), 1U);

    VisionGpuExecutor executor;
    const auto result = executor.run(sequences[0].sequence, image, W, H);

    const auto contours = MayaFlux::Test::Vision::result_contours(result);
    ASSERT_NE(contours, nullptr);
    ASSERT_FALSE(contours->empty());

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({}, *contours);

    VisionExtractor extractor;
    const auto masked = extractor.mask(executor, image, analysis, W, H);
    ASSERT_TRUE(masked);

    Kakshya::TextureContainer readback(masked, Portal::Graphics::ImageFormat::RGBA32F);
    const auto pixels = readback.as_normalised_float(0);

    const auto alpha_at = [&](uint32_t x, uint32_t y) {
        return pixels[(static_cast<size_t>(y) * W + x) * 4 + 3];
    };

    EXPECT_GT(alpha_at(2, 2), 0.5F);
    EXPECT_LT(alpha_at(9, 9), 0.5F);

    uint32_t opaque = 0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            if (alpha_at(x, y) > 0.5F)
                ++opaque;
        }
    }
    EXPECT_EQ(opaque, 9U);
}

TEST_F(VisionExtractorTest, CropsLaysEveryBoxSideBySideInBoxOrder)
{
    auto scene = make_three_element_scene();
    ASSERT_TRUE(scene.frame);

    constexpr uint32_t tile = 8;
    VisionExtractor extractor;
    const auto atlas = extractor.crops(scene.frame, scene.analysis, tile, tile);
    ASSERT_TRUE(atlas);
    EXPECT_EQ(atlas->get_width(), tile * 3);

    for (uint32_t i = 0; i < 3; ++i) {
        EXPECT_TRUE(color_close(read_pixel(atlas, i * tile + tile / 2, tile / 2, tile * 3), scene.colors[i], 0.05F))
            << "tile " << i;
    }
}

TEST_F(VisionExtractorTest, SampleRegionsReportsEachBoxSeparately)
{
    auto scene = make_three_element_scene();
    ASSERT_TRUE(scene.frame);

    VisionExtractor extractor;
    const auto samples = extractor.sample_regions(scene.frame, scene.analysis, 64, 64);
    ASSERT_EQ(samples.size(), 3U);

    for (size_t i = 0; i < 3; ++i) {
        EXPECT_TRUE(color_close(samples[i].mean, scene.colors[i], 0.05F)) << "region " << i;
        EXPECT_TRUE(color_close(samples[i].min_val, scene.colors[i], 0.05F)) << "region " << i;
        EXPECT_TRUE(color_close(samples[i].max_val, scene.colors[i], 0.05F)) << "region " << i;
    }
}

TEST_F(VisionExtractorTest, SamplePointsReadsTheWindowUnderEachKeypoint)
{
    auto scene = make_three_element_scene();
    ASSERT_TRUE(scene.frame);

    KV::VisionAnalysis analysis;
    analysis.assembly = keypoints_of({
        { .position = { 12.0F / 64.0F, 12.0F / 64.0F }, .response = 1.0F },
        { .position = { 40.0F / 64.0F, 16.0F / 64.0F }, .response = 1.0F },
        { .position = { 4.0F / 64.0F, 60.0F / 64.0F }, .response = 1.0F },
    });

    VisionExtractor extractor;
    const auto means = extractor.sample_points(scene.frame, analysis, 1, 64, 64);
    ASSERT_EQ(means.size(), 3U);

    const glm::vec4 black { 0.0F, 0.0F, 0.0F, 1.0F };
    EXPECT_TRUE(color_close(means[0], scene.colors[0], 0.05F));
    EXPECT_TRUE(color_close(means[1], scene.colors[1], 0.05F));
    EXPECT_TRUE(color_close(means[2], black, 0.05F));
}

TEST_F(VisionExtractorTest, SilhouetteFillsTheOuterContourAndLeavesTheHoleEmpty)
{
    constexpr uint32_t size = 32;
    const auto frame = pattern_frame(size, [](uint32_t, uint32_t) { return glm::vec4 { 1.0F }; });
    ASSERT_TRUE(frame);

    const auto square = [](float lo, float hi) {
        return std::vector<glm::vec2> { { lo, lo }, { hi, lo }, { hi, hi }, { lo, hi } };
    };

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of(
        { { .min = { 0.1F, 0.1F }, .max = { 0.1F + 0.8F, 0.1F + 0.8F } } },
        {
            { .points = square(0.2F, 0.8F), .area = 0.0F, .perimeter = 0.0F, .label_id = 1 },
            { .points = square(0.4F, 0.6F), .area = 0.0F, .perimeter = 0.0F, .parent_label = 1, .label_id = 0 },
        });

    VisionExtractor extractor;
    const auto tile = extractor.silhouettes(frame, analysis, size, size);
    ASSERT_TRUE(tile);

    EXPECT_GT(read_pixel(tile, 8, 8, size).a, 0.9F);
    EXPECT_LT(read_pixel(tile, 16, 16, size).a, 0.1F);
    EXPECT_LT(read_pixel(tile, 1, 1, size).a, 0.1F);
    EXPECT_LT(read_pixel(tile, 30, 30, size).a, 0.1F);

    const auto single = extractor.silhouette(frame, analysis, size, size);
    ASSERT_TRUE(single);
    EXPECT_GT(read_pixel(single, 8, 8, size).a, 0.9F);
}

TEST_F(VisionExtractorTest, SelectElementRanksByEachCriterion)
{
    auto scene = make_three_element_scene();
    ASSERT_TRUE(scene.frame);

    scene.analysis.assembly = elements_of(
        {
            { .min = { 0.05F, 0.05F }, .max = { 0.05F + 0.1F, 0.05F + 0.1F } },
            { .min = { 0.4F, 0.4F }, .max = { 0.4F + 0.2F, 0.4F + 0.2F } },
            { .min = { 0.75F, 0.8F }, .max = { 0.75F + 0.2F, 0.8F + 0.2F } },
        },
        {
            { .area = 0.1F, .perimeter = 0.0F, .label_id = 1 },
            { .area = 0.3F, .perimeter = 0.0F, .label_id = 2 },
            { .area = 0.2F, .perimeter = 0.0F, .label_id = 3 },
        },
        shape_values());

    VisionExtractor extractor;
    const auto pick = [&](Yantra::ElementCriterion criterion, bool largest, glm::vec2 point = { 0.5F, 0.5F }) {
        const auto index = extractor.select_element(scene.analysis, { .criterion = criterion, .largest = largest, .point = point });
        return index ? static_cast<int>(*index) : -1;
    };

    EXPECT_EQ(pick(Yantra::ElementCriterion::Area, true), 1);
    EXPECT_EQ(pick(Yantra::ElementCriterion::Area, false), 0);
    EXPECT_EQ(pick(Yantra::ElementCriterion::Compactness, true), 1);
    EXPECT_EQ(pick(Yantra::ElementCriterion::AspectRatio, false), 0);
    EXPECT_EQ(pick(Yantra::ElementCriterion::Isolation, true), 2);
    EXPECT_EQ(pick(Yantra::ElementCriterion::Proximity, true, { 0.9F, 0.9F }), 2);
}

TEST_F(VisionExtractorTest, FocusedCropFollowsTheRankingNotTheIndex)
{
    auto scene = make_three_element_scene();
    ASSERT_TRUE(scene.frame);

    scene.analysis.assembly = elements_of(
        Kinesis::Vision::vision_boxes(scene.analysis.assembly),
        {
            { .area = 0.1F, .perimeter = 0.0F, .label_id = 1 },
            { .area = 0.3F, .perimeter = 0.0F, .label_id = 2 },
            { .area = 0.2F, .perimeter = 0.0F, .label_id = 3 },
        },
        shape_values());

    VisionExtractor extractor;
    edit_config<VisionExtractorConfig>(extractor, [](auto& c) {
        c.focus = Yantra::ElementFocus { .criterion = Yantra::ElementCriterion::Isolation, .largest = true };
    });
    const auto isolated = extractor.crop(scene.frame, scene.analysis, 8, 8);
    ASSERT_TRUE(isolated);
    const auto isolated_centre = read_pixel(isolated, 4, 4, 8);

    edit_config<VisionExtractorConfig>(extractor, [](auto& c) {
        c.focus = std::nullopt;
        c.element_index = 1;
    });
    const auto indexed = extractor.crop(scene.frame, scene.analysis, 8, 8);
    ASSERT_TRUE(indexed);
    const auto indexed_centre = read_pixel(indexed, 4, 4, 8);

    EXPECT_TRUE(color_close(isolated_centre, scene.colors[2], 0.05F));
    EXPECT_TRUE(color_close(indexed_centre, scene.colors[1], 0.05F));
}

TEST_F(VisionExtractorTest, EqualizeAndExposeScaleBrightnessFromTheMeasuredHistogram)
{
    constexpr uint32_t size = 16;
    const auto frame = pattern_frame(size, [](uint32_t x, uint32_t) {
        const float v = x < size / 2 ? 0.2F : 0.4F;
        return glm::vec4 { v, v, v, 1.0F };
    });
    ASSERT_TRUE(frame);

    KV::MeasureAppearanceAnalysis appearance;
    appearance.histogram[51] = size * size / 2;
    appearance.histogram[102] = size * size / 2;
    appearance.mean_brightness = 0.3F;

    KV::VisionAnalysis analysis;
    analysis.measure_appearance = appearance;

    VisionExtractor extractor;

    const auto equalized = extractor.equalize(frame, analysis, size, size);
    ASSERT_TRUE(equalized);
    EXPECT_LT(read_pixel(equalized, 3, 8, size).r, 0.03F);
    EXPECT_GT(read_pixel(equalized, 12, 8, size).r, 0.97F);

    const auto exposed = extractor.expose(frame, analysis, 0.6F, size, size);
    ASSERT_TRUE(exposed);
    EXPECT_LT(std::abs(read_pixel(exposed, 3, 8, size).r - 0.4F), 0.03F);
    EXPECT_LT(std::abs(read_pixel(exposed, 12, 8, size).r - 0.8F), 0.03F);

    EXPECT_EQ(extractor.equalize(frame, KV::VisionAnalysis {}, size, size), nullptr);
}

TEST_F(VisionExtractorTest, EdgesKeepTheSourceOnlyWhereAnEdgeWasDetected)
{
    constexpr uint32_t size = 32;
    const auto frame = pattern_frame(size, [](uint32_t, uint32_t) { return glm::vec4 { 1.0F, 0.0F, 0.0F, 1.0F }; });
    const auto edge_image = pattern_frame(size, [](uint32_t x, uint32_t) {
        const float v = x == 16 ? 1.0F : 0.0F;
        return glm::vec4 { v, v, v, 1.0F };
    });
    ASSERT_TRUE(frame);
    ASSERT_TRUE(edge_image);

    KV::VisionAnalysis analysis;
    analysis.detect_edges = Kakshya::TextureContainer::holding(edge_image);

    VisionExtractor extractor;
    const auto kept = extractor.edges(frame, analysis, size, size);
    ASSERT_TRUE(kept);

    EXPECT_TRUE(color_close(read_pixel(kept, 16, 10, size), { 1.0F, 0.0F, 0.0F, 1.0F }, 0.05F));
    EXPECT_LT(read_pixel(kept, 5, 10, size).a, 0.1F);
    EXPECT_EQ(extractor.edges(frame, KV::VisionAnalysis {}, size, size), nullptr);
}

TEST_F(VisionExtractorTest, MotionMaskKeepsFastConfidentPixelsAndGatesOnActivity)
{
    constexpr uint32_t size = 30;
    const auto frame = pattern_frame(size, [](uint32_t, uint32_t) { return glm::vec4 { 0.0F, 1.0F, 0.0F, 1.0F }; });
    const auto flow = pattern_frame(size, [](uint32_t x, uint32_t) {
        if (x < 10)
            return glm::vec4 { 3.0F, 0.0F, 1.0F, 0.0F };
        if (x < 20)
            return glm::vec4 { 0.1F, 0.0F, 1.0F, 0.0F };
        return glm::vec4 { 3.0F, 0.0F, 0.0F, 0.0F };
    });
    ASSERT_TRUE(frame);
    ASSERT_TRUE(flow);

    KV::VisionAnalysis analysis;
    analysis.estimate_motion = Kakshya::TextureContainer::holding(flow);
    analysis.motion_activity = 0.5F;

    VisionExtractor extractor;
    edit_config<VisionExtractorConfig>(extractor, [](auto& c) {
        c.min_speed = 1.0F;
        c.min_confidence = 0.5F;
        c.min_activity = 0.0F;
    });
    const auto moving = extractor.motion_mask(frame, analysis, size, size);
    ASSERT_TRUE(moving);

    EXPECT_TRUE(color_close(read_pixel(moving, 4, 10, size), { 0.0F, 1.0F, 0.0F, 1.0F }, 0.05F));
    EXPECT_LT(read_pixel(moving, 14, 10, size).a, 0.1F);
    EXPECT_LT(read_pixel(moving, 25, 10, size).a, 0.1F);

    edit_config<VisionExtractorConfig>(extractor, [](auto& c) { c.min_activity = 0.9F; });
    EXPECT_EQ(extractor.motion_mask(frame, analysis, size, size), nullptr);
    EXPECT_EQ(extractor.motion_mask(frame, KV::VisionAnalysis {}, size, size), nullptr);
}

TEST_F(VisionExtractorTest, AnnotateDrawsBoxesAndTrackArrowsInTheirColours)
{
    constexpr uint32_t size = 64;
    const auto frame = pattern_frame(size, [](uint32_t, uint32_t) { return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F }; });
    ASSERT_TRUE(frame);

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.5F, 0.25F + 0.5F } } });
    Kinesis::Vision::add_vision_tracks(*analysis.assembly,
        std::vector<KV::TrackResult> {
            { .position = { 0.9F, 0.1F }, .tracked = true, .previous = { 0.1F, 0.1F } },
            { .position = { 0.9F, 0.9F }, .tracked = false, .previous = { 0.1F, 0.9F } },
        });
    analysis.track_objects = KV::TrackObjectsAnalysis { .bounds = { .min = { 0.0F, 0.0F }, .max = { 0.0F, 0.0F } } };

    VisionExtractor extractor;
    const auto overlay = extractor.annotate(frame, analysis, size, size);
    ASSERT_TRUE(overlay);

    EXPECT_TRUE(color_close(read_pixel(overlay, 16, 32, size), { 1.0F, 1.0F, 0.0F, 1.0F }, 0.05F));
    EXPECT_TRUE(color_close(read_pixel(overlay, 32, 32, size), { 0.0F, 0.0F, 0.0F, 1.0F }, 0.05F));
    EXPECT_TRUE(color_close(read_pixel(overlay, 32, 6, size), { 0.0F, 1.0F, 0.0F, 1.0F }, 0.05F));
    EXPECT_TRUE(color_close(read_pixel(overlay, 32, 58, size), { 1.0F, 0.0F, 0.0F, 1.0F }, 0.05F));
}

TEST_F(VisionExtractorTest, OperationPathStoresTheCropInTheExtractionFacet)
{
    constexpr uint32_t size = 256;
    constexpr uint32_t out_size = 32;
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };
    const glm::vec4 green { 0.0F, 1.0F, 0.0F, 1.0F };

    const auto frame = solid_region_frame(size, region, green);
    ASSERT_TRUE(frame);

    auto container = std::make_shared<Kakshya::TextureContainer>(frame, Portal::Graphics::ImageFormat::RGBA32F);

    VisionExtractor extractor(extractor_config(VisionExtractMode::Crop));
    edit_config<VisionExtractorConfig>(extractor, [](auto& c) {
        c.output_width = out_size;
        c.output_height = out_size;
    });

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ region });

    auto input = framed(container);
    input.facets.set(analysis);

    const auto output = extractor.apply_operation(input);
    const auto* extraction = output.facets.get<VisionExtraction>();
    ASSERT_NE(extraction, nullptr);
    ASSERT_TRUE(extraction->image);
    EXPECT_TRUE(color_close(read_pixel(extraction->image, out_size / 2, out_size / 2, out_size), green, 0.05F));
}

TEST_F(VisionExtractorTest, OperationModesFillTheirOwnExtractionMembers)
{
    auto scene = make_three_element_scene();
    ASSERT_TRUE(scene.frame);

    auto container = std::make_shared<Kakshya::TextureContainer>(scene.frame, Portal::Graphics::ImageFormat::RGBA32F);

    auto input = framed(container);
    input.facets.set(scene.analysis);

    VisionExtractor crops_extractor(extractor_config(VisionExtractMode::Crops));
    edit_config<VisionExtractorConfig>(crops_extractor, [](auto& c) {
        c.tile_width = 8;
        c.tile_height = 8;
    });
    const auto crops_out = crops_extractor.apply_operation(input);
    const auto* crops = crops_out.facets.get<VisionExtraction>();
    ASSERT_NE(crops, nullptr);
    ASSERT_TRUE(crops->image);
    EXPECT_EQ(crops->image->get_width(), 24U);

    VisionExtractor regions_extractor(extractor_config(VisionExtractMode::SampleRegions));
    const auto regions_out = regions_extractor.apply_operation(input);
    const auto* regions = regions_out.facets.get<VisionExtraction>();
    ASSERT_NE(regions, nullptr);
    ASSERT_TRUE(regions->samples);
    EXPECT_EQ(regions->samples->size(), 3U);

    VisionExtractor select_extractor(extractor_config(VisionExtractMode::SelectElement));
    edit_config<VisionExtractorConfig>(select_extractor, [](auto& c) {
        c.focus = Yantra::ElementFocus { .criterion = Yantra::ElementCriterion::Proximity, .point = { 0.9F, 0.9F } };
    });
    const auto select_out = select_extractor.apply_operation(input);
    const auto* selected = select_out.facets.get<VisionExtraction>();
    ASSERT_NE(selected, nullptr);
    ASSERT_TRUE(selected->element);
    EXPECT_EQ(*selected->element, 2U);
}

TEST_F(VisionExtractorTest, CropFallsBackToTrackBoundsWithoutElements)
{
    constexpr uint32_t size = 256;
    constexpr uint32_t out_size = 32;
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };
    const glm::vec4 green { 0.0F, 1.0F, 0.0F, 1.0F };

    const auto frame = solid_region_frame(size, region, green);
    ASSERT_TRUE(frame);

    KV::VisionAnalysis analysis;
    analysis.track_objects = KV::TrackObjectsAnalysis { .bounds = region };

    VisionExtractor extractor;
    const auto cropped = extractor.crop(frame, analysis, out_size, out_size);
    ASSERT_TRUE(cropped);
    EXPECT_TRUE(color_close(read_pixel(cropped, out_size / 2, out_size / 2, out_size), green, 0.05F));
}

TEST_F(VisionExtractorTest, CropFallsBackToKeypointBoundsWithoutTracksOrElements)
{
    constexpr uint32_t size = 256;
    constexpr uint32_t out_size = 32;
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };
    const glm::vec4 green { 0.0F, 1.0F, 0.0F, 1.0F };

    const auto frame = solid_region_frame(size, region, green);
    ASSERT_TRUE(frame);

    KV::VisionAnalysis analysis;
    analysis.detect_features = KV::DetectFeaturesAnalysis { .bounds = region };

    VisionExtractor extractor;
    const auto cropped = extractor.crop(frame, analysis, out_size, out_size);
    ASSERT_TRUE(cropped);
    EXPECT_TRUE(color_close(read_pixel(cropped, out_size / 2, out_size / 2, out_size), green, 0.05F));
}

TEST_F(VisionExtractorTest, CropReturnsNothingWithoutAnyRegion)
{
    const auto frame = pattern_frame(64, [](uint32_t, uint32_t) { return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F }; });
    ASSERT_TRUE(frame);

    VisionExtractor extractor;
    EXPECT_FALSE(extractor.crop(frame, KV::VisionAnalysis {}, 8, 8));
}

TEST_F(VisionExtractorTest, CropFallsBackToTrackBoundsWhenTheElementIndexIsOutOfRange)
{
    constexpr uint32_t size = 256;
    constexpr uint32_t out_size = 32;
    const Kinesis::AABB2D box { .min = { 0.05F, 0.05F }, .max = { 0.05F + 0.2F, 0.05F + 0.2F } };
    const Kinesis::AABB2D track { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };
    const glm::vec4 green { 0.0F, 1.0F, 0.0F, 1.0F };

    const auto frame = solid_region_frame(size, track, green);
    ASSERT_TRUE(frame);

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ box });
    analysis.track_objects = KV::TrackObjectsAnalysis { .bounds = track };

    VisionExtractor extractor;
    edit_config<VisionExtractorConfig>(extractor, [](auto& c) { c.element_index = 5; });

    const auto cropped = extractor.crop(frame, analysis, out_size, out_size);
    ASSERT_TRUE(cropped);
    EXPECT_TRUE(color_close(read_pixel(cropped, out_size / 2, out_size / 2, out_size), green, 0.05F));
}

TEST_F(VisionExtractorTest, PatchesReturnNothingWithoutKeypointsOrTracks)
{
    const auto frame = pattern_frame(64, [](uint32_t, uint32_t) { return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F }; });
    ASSERT_TRUE(frame);

    VisionExtractor extractor;
    EXPECT_FALSE(extractor.patches(frame, KV::VisionAnalysis {}, 8, 8, 64, 64));

    KV::VisionAnalysis empty;
    empty.assembly = keypoints_of({});
    empty.detect_features = KV::DetectFeaturesAnalysis {};
    EXPECT_FALSE(extractor.patches(frame, empty, 8, 8, 64, 64));
}

TEST_F(VisionExtractorTest, SilhouettesReturnNothingWithoutElements)
{
    const auto frame = pattern_frame(32, [](uint32_t, uint32_t) { return glm::vec4 { 1.0F }; });
    ASSERT_TRUE(frame);

    VisionExtractor extractor;
    EXPECT_FALSE(extractor.silhouettes(frame, KV::VisionAnalysis {}, 32, 32));

    KV::VisionAnalysis empty;
    empty.assembly = elements_of({});
    EXPECT_FALSE(extractor.silhouettes(frame, empty, 32, 32));
}

TEST_F(VisionExtractorTest, SilhouetteReturnsNothingForAnOutOfRangeElementIndex)
{
    const auto frame = pattern_frame(32, [](uint32_t, uint32_t) { return glm::vec4 { 1.0F }; });
    ASSERT_TRUE(frame);

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ { .min = { 0.1F, 0.1F }, .max = { 0.1F + 0.8F, 0.1F + 0.8F } } });

    VisionExtractor extractor;
    edit_config<VisionExtractorConfig>(extractor, [](auto& c) { c.element_index = 5; });
    EXPECT_FALSE(extractor.silhouette(frame, analysis, 32, 32));
}

TEST_F(VisionExtractorTest, MaskReturnsNothingWithoutALabelledContour)
{
    constexpr uint32_t W = 16;
    constexpr uint32_t H = 16;
    const auto image = pattern_frame(W, [](uint32_t, uint32_t) { return glm::vec4 { 1.0F }; });
    ASSERT_TRUE(image);

    VisionGpuExecutor executor;
    VisionExtractor extractor;
    EXPECT_FALSE(extractor.mask(executor, image, KV::VisionAnalysis {}, W, H));

    KV::VisionAnalysis unlabelled;
    unlabelled.assembly = elements_of(
        { { .min = { 0.1F, 0.1F }, .max = { 0.1F + 0.5F, 0.1F + 0.5F } } },
        { { .area = 0.2F, .perimeter = 0.0F, .label_id = 0 } });
    EXPECT_FALSE(extractor.mask(executor, image, unlabelled, W, H));
}

TEST_F(VisionExtractorTest, SelectElementReturnsNothingWithoutBoxes)
{
    VisionExtractor extractor;
    EXPECT_FALSE(extractor.select_element(KV::VisionAnalysis {}, Yantra::ElementFocus {}).has_value());

    KV::VisionAnalysis empty;
    empty.assembly = elements_of({});
    EXPECT_FALSE(extractor.select_element(empty, Yantra::ElementFocus {}).has_value());
}

TEST_F(VisionExtractorTest, LabelFocusPicksTheLargestElementOfThatClassAndNothingWhenNoElementHasIt)
{
    KV::VisionAnalysis analysis;
    const std::vector<Kinesis::AABB2D> boxes {
        { .min = { 0.0F, 0.0F }, .max = { 0.2F, 0.2F } },
        { .min = { 0.3F, 0.0F }, .max = { 0.3F + 0.2F, 0.2F } },
        { .min = { 0.0F, 0.5F }, .max = { 0.2F, 0.5F + 0.2F } },
        { .min = { 0.5F, 0.5F }, .max = { 0.5F + 0.2F, 0.5F + 0.2F } },
    };
    const std::vector<KV::Contour> contours {
        { .area = 0.05F, .perimeter = 0.0F, .label_id = 1 },
        { .area = 0.30F, .perimeter = 0.0F, .label_id = 2 },
        { .area = 0.12F, .perimeter = 0.0F, .label_id = 3 },
        { .area = 0.40F, .perimeter = 0.0F, .label_id = 4 },
    };
    analysis.assembly = elements_of(boxes, contours,
        { per_box<uint32_t>("class_id", { 7, 3, 7, 5 }), per_box<float>("class_confidence", { 0.9F, 0.8F, 0.7F, 0.6F }) });
    VisionExtractor extractor;
    const auto pick = [&](uint32_t label, bool largest) {
        return extractor.select_element(analysis, Yantra::ElementFocus { .criterion = Yantra::ElementCriterion::Label, .largest = largest, .label = label });
    };

    EXPECT_EQ(pick(7, true), 2U);
    EXPECT_EQ(pick(7, false), 0U);
    EXPECT_EQ(pick(3, true), 1U);
    EXPECT_EQ(pick(5, false), 3U);
    EXPECT_FALSE(pick(9, true).has_value());
    EXPECT_FALSE(pick(0, true).has_value());

    analysis.assembly = elements_of(boxes, contours);
    EXPECT_FALSE(pick(7, true).has_value());
    EXPECT_EQ(extractor.select_element(analysis, Yantra::ElementFocus { .criterion = Yantra::ElementCriterion::Area }), 3U);
}

TEST_F(VisionExtractorTest, SampleRegionsAndPointsAreEmptyWithoutRegionsOrPoints)
{
    const auto frame = pattern_frame(64, [](uint32_t, uint32_t) { return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F }; });
    ASSERT_TRUE(frame);

    VisionExtractor extractor;
    EXPECT_TRUE(extractor.sample_regions(frame, KV::VisionAnalysis {}, 64, 64).empty());
    EXPECT_TRUE(extractor.sample_points(frame, KV::VisionAnalysis {}, 1, 64, 64).empty());
}

TEST_F(VisionExtractorTest, OperationWithoutAFrameOrContainerProducesNoExtraction)
{
    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ { .min = { 0.1F, 0.1F }, .max = { 0.1F + 0.5F, 0.1F + 0.5F } } });

    VisionExtractor extractor(extractor_config(VisionExtractMode::Crop));

    AssemblyIO input;
    input.facets.set(analysis);

    const auto output = extractor.apply_operation(input);
    EXPECT_EQ(output.facets.get<VisionExtraction>(), nullptr);
}

TEST_F(VisionExtractorTest, OperationWithoutAnAnalysisFacetProducesNoExtraction)
{
    const auto frame = pattern_frame(64, [](uint32_t, uint32_t) { return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F }; });
    ASSERT_TRUE(frame);

    VisionExtractor extractor(extractor_config(VisionExtractMode::Crop));

    auto input = framed(as_container(frame));

    const auto output = extractor.apply_operation(input);
    EXPECT_EQ(output.facets.get<VisionExtraction>(), nullptr);
}

class VisionExtractorFormatTest : public VisionExtractorTest, public ::testing::WithParamInterface<Kakshya::ImageFormat> { };

INSTANTIATE_TEST_SUITE_P(SixteenBit, VisionExtractorFormatTest,
    ::testing::Values(Kakshya::ImageFormat::R16, Kakshya::ImageFormat::DEPTH16), sixteen_bit_name);

TEST_P(VisionExtractorFormatTest, OperationSamplesACameraFrameInItsOwnFormat)
{
    if (!host_uploadable(GetParam()))
        GTEST_SKIP() << "This device has no host image copy for the format";

    constexpr uint32_t size = 32;
    const auto camera = depth_camera(size, GetParam());
    ASSERT_TRUE(camera);

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ { .min = { 9.0F / 32.0F, 9.0F / 32.0F }, .max = { 9.0F / 32.0F + 6.0F / 32.0F, 9.0F / 32.0F + 6.0F / 32.0F } } });

    VisionExtractor extractor(extractor_config(VisionExtractMode::SampleRegions));

    auto input = framed(camera);
    input.facets.set(analysis);

    const auto output = extractor.apply_operation(input);
    const auto* extraction = output.facets.get<VisionExtraction>();
    ASSERT_NE(extraction, nullptr);
    ASSERT_TRUE(extraction->samples.has_value());
    ASSERT_EQ(extraction->samples->size(), 1U);
    EXPECT_NEAR(extraction->samples->front().mean.r * 65535.0F, 1000.0F, 0.5F);
}

TEST_F(VisionExtractorTest, OperationWithAnImageFacetCropsTheSuppliedFrame)
{
    constexpr uint32_t size = 256;
    constexpr uint32_t out_size = 32;
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };
    const glm::vec4 green { 0.0F, 1.0F, 0.0F, 1.0F };

    const auto frame = solid_region_frame(size, region, green);
    ASSERT_TRUE(frame);

    VisionExtractor extractor(extractor_config(VisionExtractMode::Crop));
    edit_config<VisionExtractorConfig>(extractor, [](auto& c) {
        c.output_width = out_size;
        c.output_height = out_size;
    });

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ region });

    AssemblyIO input;
    input.set_container(Kakshya::TextureContainer::holding(frame));
    input.facets.set(analysis);

    const auto output = extractor.apply_operation(input);
    const auto* extraction = output.facets.get<VisionExtraction>();
    ASSERT_NE(extraction, nullptr);
    ASSERT_TRUE(extraction->image);
    EXPECT_TRUE(color_close(read_pixel(extraction->image, out_size / 2, out_size / 2, out_size), green, 0.05F));
}

TEST_F(VisionExtractorTest, OperationCropsTheStackLayerTheAnalysisNames)
{
    constexpr uint32_t size = 256;
    constexpr uint32_t out_size = 32;
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };
    const glm::vec4 red { 1.0F, 0.0F, 0.0F, 1.0F };

    const auto black = pattern_frame(size, [](uint32_t, uint32_t) { return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F }; });
    const auto marked = solid_region_frame(size, region, red);
    ASSERT_TRUE(black && marked);

    const auto stack = layer_stack(size, black, marked);

    VisionExtractor extractor(extractor_config(VisionExtractMode::Crop));
    edit_config<VisionExtractorConfig>(extractor, [](auto& c) {
        c.output_width = out_size;
        c.output_height = out_size;
    });

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ region });
    analysis.layer = 1U;

    auto input = framed(stack);
    input.facets.set(analysis);

    const auto output = extractor.apply_operation(input);
    const auto* extraction = output.facets.get<VisionExtraction>();
    ASSERT_NE(extraction, nullptr);
    ASSERT_TRUE(extraction->image);
    EXPECT_TRUE(color_close(read_pixel(extraction->image, out_size / 2, out_size / 2, out_size), red, 0.05F));
}

TEST_F(VisionExtractorTest, AnImageModeAnswersItsImageAsHeldData)
{
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };
    const auto frame = solid_region_frame(256, region, glm::vec4 { 0.0F, 1.0F, 0.0F, 1.0F });
    ASSERT_TRUE(frame);

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ region });
    analysis.layer = 0U;

    VisionExtractor extractor(extractor_config(VisionExtractMode::Crop));
    edit_config<VisionExtractorConfig>(extractor, [](auto& c) {
        c.output_width = 32;
        c.output_height = 32;
    });
    auto input = framed(as_container(frame));
    input.facets.set(analysis);

    const auto output = extractor.apply_operation(input);
    const auto held = std::dynamic_pointer_cast<Kakshya::TextureContainer>(output.data);
    ASSERT_TRUE(held);
    EXPECT_TRUE(held->is_held(0));
    EXPECT_EQ(held->to_image().get(), output.facets.get<VisionExtraction>()->image.get());
    EXPECT_EQ(output.get_container(), output.data);
    EXPECT_FALSE(output.facets.get<KV::VisionAnalysis>()->layer);
}

TEST_F(VisionExtractorTest, AValueModePassesTheDataOn)
{
    auto scene = make_three_element_scene();
    ASSERT_TRUE(scene.frame);
    const std::shared_ptr<Kakshya::SignalSourceContainer> container = as_container(scene.frame);

    VisionExtractor extractor(extractor_config(VisionExtractMode::SampleRegions));
    auto input = framed(container);
    input.facets.set(scene.analysis);

    const auto output = extractor.apply_operation(input);
    EXPECT_EQ(output.data, container);
    EXPECT_EQ(output.get_container(), container);
    ASSERT_TRUE(output.facets.get<VisionExtraction>()->samples);
}

TEST_F(VisionExtractorTest, AnImageModeWithNothingToMakeLeavesNoFrameBehind)
{
    const auto frame = pattern_frame(64, [](uint32_t, uint32_t) { return glm::vec4 { 1.0F }; });
    ASSERT_TRUE(frame);

    VisionExtractor extractor(extractor_config(VisionExtractMode::Crop));
    auto input = framed(as_container(frame));
    input.facets.set(KV::VisionAnalysis {});

    const auto output = extractor.apply_operation(input);
    EXPECT_FALSE(output.data);
    EXPECT_FALSE(output.get_container());
}

TEST_F(VisionExtractorTest, TheNextOperationReadsWhatTheExtractorMadeAndNotTheFrame)
{
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };
    const auto frame = solid_region_frame(256, region, glm::vec4 { 1.0F });
    ASSERT_TRUE(frame);

    KV::VisionAnalysis found;
    found.assembly = elements_of({ region });

    auto matrix = Yantra::Vision::VisionMatrix::create(
        { .intents = KV::VisionIntent::MeasureAppearance }, VisionExtractMode::Crop);
    edit_config<VisionExtractorConfig>(*matrix->extractor(), [](auto& c) {
        c.output_width = 32;
        c.output_height = 32;
    });

    auto from_container = framed(as_container(frame));
    from_container.facets.set(found);
    AssemblyIO from_held;
    from_held.set_container(Kakshya::TextureContainer::holding(frame));
    from_held.facets.set(found);

    for (const auto& input : { from_container, from_held }) {
        const auto output = matrix->with(input)
                                .then<Yantra::VisionExtractor, Container>("extract")
                                .then<Yantra::VisionAnalyzer, Assembly>("analyze")
                                .to_io();
        const auto* analysis = output.facets.get<KV::VisionAnalysis>();
        ASSERT_NE(analysis, nullptr);
        ASSERT_TRUE(analysis->measure_appearance);
        EXPECT_GT(analysis->measure_appearance->mean_brightness, 0.9F);
    }
}

TEST_F(VisionExtractorTest, FedItsOwnImageAnExtractorDoesNotDrawOverIt)
{
    const Kinesis::AABB2D whole { .min = { 0.0F, 0.0F }, .max = { 1.0F, 1.0F } };
    const Kinesis::AABB2D left { .min = { 0.0F, 0.0F }, .max = { 0.5F, 1.0F } };
    const auto frame = solid_region_frame(64, left, glm::vec4 { 1.0F, 0.0F, 0.0F, 1.0F });
    ASSERT_TRUE(frame);

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ whole });

    VisionExtractor extractor(extractor_config(VisionExtractMode::Crop));
    edit_config<VisionExtractorConfig>(extractor, [](auto& c) {
        c.output_width = 32;
        c.output_height = 32;
    });

    auto input = framed(as_container(frame));
    input.facets.set(analysis);
    auto first = extractor.apply_operation(input);
    const auto first_image = first.facets.get<VisionExtraction>()->image;
    ASSERT_TRUE(first_image);

    analysis.assembly = elements_of({ left });
    AssemblyIO fed;
    fed.facets = first.facets;
    fed.facets.set(analysis);
    const auto second = extractor.apply_operation(fed);
    const auto second_image = second.facets.get<VisionExtraction>()->image;
    ASSERT_TRUE(second_image);

    EXPECT_NE(second_image.get(), first_image.get());
    EXPECT_TRUE(color_close(read_pixel(first_image, 24, 16, 32), { 0.0F, 0.0F, 0.0F, 0.0F }, 0.05F));
    EXPECT_TRUE(color_close(read_pixel(second_image, 24, 16, 32), { 1.0F, 0.0F, 0.0F, 1.0F }, 0.05F));
}

TEST_F(VisionExtractorTest, RepeatedImagesOfOneSizeKeepOneContainer)
{
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.5F, 0.25F + 0.5F } };
    const auto frame = solid_region_frame(64, region, glm::vec4 { 1.0F });
    ASSERT_TRUE(frame);

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ region });

    VisionExtractor extractor(extractor_config(VisionExtractMode::Crop));
    const auto sized = [&extractor](uint32_t side) {
        edit_config<VisionExtractorConfig>(extractor, [side](auto& c) {
            c.output_width = side;
            c.output_height = side;
        });
    };
    auto input = framed(as_container(frame));
    input.facets.set(analysis);

    sized(16);
    const auto first = extractor.apply_operation(input).data;
    const auto again = extractor.apply_operation(input).data;
    sized(32);
    const auto larger = extractor.apply_operation(input).data;
    ASSERT_TRUE(first && again && larger);
    EXPECT_EQ(first, again);
    EXPECT_NE(first, larger);
}

TEST_F(VisionExtractorTest, ACropWithoutASizeTakesTheRegionsPixels)
{
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.5F } };
    const glm::vec4 green { 0.0F, 1.0F, 0.0F, 1.0F };
    const auto frame = solid_region_frame(256, region, green);
    ASSERT_TRUE(frame);

    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ region });

    VisionExtractor extractor;
    const auto both = extractor.crop(frame, analysis, 0, 0);
    ASSERT_TRUE(both);
    EXPECT_EQ(both->get_width(), 64U);
    EXPECT_EQ(both->get_height(), 128U);
    EXPECT_TRUE(color_close(read_pixel(both, 1, 1, 64), green, 0.05F));
    EXPECT_TRUE(color_close(read_pixel(both, 62, 126, 64), green, 0.05F));

    const auto tall = extractor.crop(frame, analysis, 16, 0);
    ASSERT_TRUE(tall);
    EXPECT_EQ(tall->get_width(), 16U);
    EXPECT_EQ(tall->get_height(), 128U);

    const auto wide = extractor.crop(frame, analysis, 0, 16);
    ASSERT_TRUE(wide);
    EXPECT_EQ(wide->get_width(), 64U);
    EXPECT_EQ(wide->get_height(), 16U);
}

TEST_F(VisionExtractorTest, ACropWithoutASizeStaysWithinTheFrameAndNeedsAnArea)
{
    const auto frame = pattern_frame(64, [](uint32_t, uint32_t) { return glm::vec4 { 1.0F }; });
    ASSERT_TRUE(frame);

    VisionExtractor extractor;
    const auto cropped = [&](const Kinesis::AABB2D& box) {
        KV::VisionAnalysis analysis;
        analysis.assembly = elements_of({ box });
        return extractor.crop(frame, analysis, 0, 0);
    };

    const auto oversized = cropped({ .min = { 0.5F, 0.0F }, .max = { 0.5F + 40.0F, 0.5F } });
    ASSERT_TRUE(oversized);
    EXPECT_EQ(oversized->get_width(), 64U);
    EXPECT_EQ(oversized->get_height(), 32U);

    const auto speck = cropped({ .min = { 0.5F, 0.5F }, .max = { 0.5F + 0.001F, 0.5F + 0.001F } });
    ASSERT_TRUE(speck);
    EXPECT_EQ(speck->get_width(), 1U);
    EXPECT_EQ(speck->get_height(), 1U);

    EXPECT_FALSE(cropped({ .min = { 0.5F, 0.5F }, .max = { 0.5F + 0.0F, 0.5F + 0.5F } }));
}

TEST_F(VisionExtractorTest, ARegionThatChangesSizeKeepsOnlyItsLatestImage)
{
    const auto frame = pattern_frame(64, [](uint32_t, uint32_t) { return glm::vec4 { 1.0F }; });
    ASSERT_TRUE(frame);

    VisionExtractor extractor;
    const auto cropped = [&](float side) {
        KV::VisionAnalysis analysis;
        analysis.assembly = elements_of({ { .min = { 0.0F, 0.0F }, .max = { side, side } } });
        return extractor.crop(frame, analysis, 0, 0);
    };

    const auto first = cropped(0.25F);
    ASSERT_TRUE(first);
    EXPECT_EQ(cropped(0.25F), first);

    const auto second = cropped(0.5F);
    ASSERT_TRUE(second);
    EXPECT_FALSE(first->is_initialized());

    Portal::Graphics::get_texture_manager().retain_image(second);
    ASSERT_TRUE(cropped(0.75F));
    EXPECT_TRUE(second->is_initialized());
    EXPECT_TRUE(color_close(read_pixel(second, 16, 16, 32), glm::vec4 { 1.0F }, 0.05F));
    Portal::Graphics::get_texture_manager().release_image(second);
}

TEST_F(VisionExtractorTest, ACropWithoutASizeNeverDrawsIntoItsSource)
{
    const Kinesis::AABB2D left { .min = { 0.0F, 0.0F }, .max = { 0.5F, 1.0F } };
    const glm::vec4 red { 1.0F, 0.0F, 0.0F, 1.0F };
    const auto frame = solid_region_frame(64, left, red);
    ASSERT_TRUE(frame);

    KV::VisionAnalysis whole;
    whole.assembly = elements_of({ { .min = { 0.0F, 0.0F }, .max = { 1.0F, 1.0F } } });
    KV::VisionAnalysis half;
    half.assembly = elements_of({ left });

    VisionExtractor extractor;
    const auto first = extractor.crop(frame, whole, 0, 0);
    ASSERT_TRUE(first);
    const auto second = extractor.crop(first, whole, 0, 0);
    ASSERT_TRUE(second);
    EXPECT_NE(first, second);
    EXPECT_TRUE(color_close(read_pixel(second, 16, 32, 64), red, 0.05F));

    const auto third = extractor.crop(second, half, 0, 0);
    ASSERT_TRUE(third);
    EXPECT_EQ(third->get_width(), 32U);
    EXPECT_TRUE(second->is_initialized());
    EXPECT_FALSE(first->is_initialized());
    EXPECT_TRUE(color_close(read_pixel(third, 30, 32, 32), red, 0.05F));
}

TEST_F(VisionExtractorTest, TheDefaultCropOperationAnswersTheRegion)
{
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };
    const auto frame = solid_region_frame(256, region, glm::vec4 { 1.0F });
    ASSERT_TRUE(frame);

    VisionExtractor extractor;
    auto input = framed(as_container(frame));
    KV::VisionAnalysis analysis;
    analysis.assembly = elements_of({ region });
    input.facets.set(analysis);

    const auto held = std::dynamic_pointer_cast<Kakshya::TextureContainer>(extractor.apply_operation(input).data);
    ASSERT_TRUE(held);
    EXPECT_EQ(held->get_width(), 64U);
    EXPECT_EQ(held->get_height(), 64U);
}

TEST_F(VisionExtractorTest, TheAssemblyGivenAsDataOutranksTheOneTheAnalysisRemembers)
{
    const Kinesis::AABB2D red_side { .min = { 0.0F, 0.0F }, .max = { 0.5F, 1.0F } };
    const Kinesis::AABB2D black_side { .min = { 0.5F, 0.0F }, .max = { 0.5F + 0.5F, 1.0F } };
    const auto frame = solid_region_frame(64, red_side, glm::vec4 { 1.0F, 0.0F, 0.0F, 1.0F });
    ASSERT_TRUE(frame);

    KV::VisionAnalysis stale;
    stale.assembly = elements_of({ black_side });

    VisionExtractor extractor(extractor_config(VisionExtractMode::SampleRegions));
    auto input = framed(as_container(frame));
    input.data = elements_of({ red_side });
    input.facets.set(stale);

    const auto output = extractor.apply_operation(input);
    const auto* extraction = output.facets.get<VisionExtraction>();
    ASSERT_NE(extraction, nullptr);
    ASSERT_TRUE(extraction->samples);
    ASSERT_EQ(extraction->samples->size(), 1U);
    EXPECT_NEAR(extraction->samples->front().mean.r, 1.0F, 0.05F);

    const auto* analysis = output.facets.get<KV::VisionAnalysis>();
    ASSERT_NE(analysis, nullptr);
    EXPECT_EQ(analysis->assembly, input.data);
}

TEST_F(VisionExtractorTest, AnAssemblyIsEnoughWithoutAnAnalysisFacet)
{
    const auto scene = make_three_element_scene();
    ASSERT_TRUE(scene.frame);

    VisionExtractor extractor(extractor_config(VisionExtractMode::SampleRegions));
    auto input = framed(as_container(scene.frame));
    input.data = scene.analysis.assembly;

    const auto output = extractor.apply_operation(input);
    const auto* extraction = output.facets.get<VisionExtraction>();
    ASSERT_NE(extraction, nullptr);
    ASSERT_TRUE(extraction->samples);
    EXPECT_EQ(extraction->samples->size(), 3U);
}

} // namespace MayaFlux::Test::Vision
