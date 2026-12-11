#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/vision_test_support.hpp"
#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test::Vision {

namespace KV = MayaFlux::Kinesis::Vision;
using Yantra::VisionAnalyzer;
using Yantra::VisionAnalyzerConfig;

namespace {

using Fixture = VisionGpuFixture;

KV::VisionQuery track_query()
{
    KV::VisionQuery query;
    query.intents = KV::VisionIntent::TrackObjects;
    query.track_objects = KV::TrackObjectsParams {
        .harris = { .sigma = 1.5F },
        .peaks = { .threshold = 0.05F, .nms_radius = 6 },
        .track = { .error_threshold = 0.2F },
    };
    return query;
}

bool element_pixel(uint32_t x, uint32_t y)
{
    const bool square = x >= 1 && x <= 3 && y >= 1 && y <= 3;
    const bool tall = x >= 8 && x <= 9 && y >= 1 && y <= 2;
    const bool bar = y == 3 && x >= 8 && x <= 10;
    const bool tip = x == 10 && y == 4;
    const bool small = x >= 13 && x <= 14 && y >= 13 && y <= 14;
    return square || tall || bar || tip || small;
}

ImageHandle element_frame()
{
    return pattern_frame(16, [](uint32_t x, uint32_t y) {
        return element_pixel(x, y) ? glm::vec4 { 1.0F } : glm::vec4 { 0.0F };
    });
}

ImageHandle step_frame(uint32_t size)
{
    return pattern_frame(size, [size](uint32_t x, uint32_t) {
        const float v = x < size / 2 ? 0.0F : 1.0F;
        return glm::vec4 { v, v, v, 1.0F };
    });
}

ImageHandle red_blue_frame()
{
    return pattern_frame(32, [](uint32_t x, uint32_t y) {
        if (x >= 4 && x < 12 && y >= 4 && y < 12)
            return glm::vec4 { 1.0F, 0.0F, 0.0F, 1.0F };
        if (x >= 20 && x < 28 && y >= 20 && y < 28)
            return glm::vec4 { 0.0F, 0.0F, 1.0F, 1.0F };
        return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F };
    });
}

} // namespace

class VisionAnalyzerTest : public Fixture { };

TEST_F(VisionAnalyzerTest, TrackVelocityMatchesTheShiftOfTheFrame)
{
    constexpr uint32_t size = 256;
    constexpr float dx = 3.0F;
    constexpr float dy = -2.0F;
    constexpr float tolerance_px = 1.0F;

    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, dx, dy);
    ASSERT_TRUE(frame0 && frame1);

    VisionAnalyzer analyzer(analyzer_config(track_query()));
    const auto seed = analyzer.analyze_vision(as_container(frame0), 0);
    EXPECT_TRUE(!seed.track_objects || Kinesis::Vision::vision_tracks(seed.assembly).empty());

    const auto analysis = analyzer.analyze_vision(as_container(frame1), 0);
    ASSERT_TRUE(analysis.track_objects.has_value());

    const auto& to = *analysis.track_objects;
    const auto tracks = Kinesis::Vision::vision_tracks(analysis.assembly);
    const auto fsize = static_cast<float>(size);
    EXPECT_NEAR(to.velocity.x * fsize, dx, tolerance_px);
    EXPECT_NEAR(to.velocity.y * fsize, dy, tolerance_px);
    EXPECT_GE(to.bounds.width(), 0.0F);
    EXPECT_GE(to.bounds.height(), 0.0F);
    EXPECT_GE(tracks.size(), 4U);
}

TEST_F(VisionAnalyzerTest, TrackSummaryMatchesTheHostReferenceAndLeavesLostTracksOutOfWhereTheSubjectIs)
{
    constexpr uint32_t size = 256;
    constexpr float dx = 3.0F;
    constexpr float dy = -2.0F;
    constexpr float tolerance = 0.05F;

    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, dx, dy);
    ASSERT_TRUE(frame0 && frame1);

    VisionAnalyzer analyzer(analyzer_config(track_query()));
    (void)analyzer.analyze_vision(as_container(frame0), 0);
    const auto analysis = analyzer.analyze_vision(as_container(frame1), 0);
    ASSERT_TRUE(analysis.track_objects.has_value());
    ASSERT_FALSE(Kinesis::Vision::vision_tracks(analysis.assembly).empty());

    const auto& to = *analysis.track_objects;
    const auto tracks = Kinesis::Vision::vision_tracks(analysis.assembly);
    const auto fsize = static_cast<float>(size);

    uint32_t expected_tracked = 0;
    uint32_t expected_lost = 0;
    float age_sum = 0.0F;
    uint32_t expected_max_age = 0;
    glm::vec2 position_sum { 0.0F };
    glm::vec2 velocity_sum { 0.0F };
    glm::vec2 low { 1.0F };
    glm::vec2 high { 0.0F };
    float speed_sum = 0.0F;
    for (const auto& t : tracks) {
        if (t.tracked) {
            ++expected_tracked;
            position_sum += t.position;
            velocity_sum += t.position - t.previous;
            low = glm::min(low, t.position);
            high = glm::max(high, t.position);
            speed_sum += glm::length((t.position - t.previous) * fsize);
        } else {
            ++expected_lost;
        }
        age_sum += static_cast<float>(t.age);
        expected_max_age = std::max(expected_max_age, t.age);
    }
    ASSERT_GT(expected_tracked, 0U);
    ASSERT_GT(expected_lost, 0U) << "the lost tracks are what the motion measures leave out";
    const float expected_mean_age = age_sum / static_cast<float>(tracks.size());
    const auto moving = static_cast<float>(expected_tracked);

    EXPECT_EQ(to.tracked_count, expected_tracked);
    EXPECT_EQ(to.lost_count, expected_lost);
    EXPECT_EQ(to.tracked_count + to.lost_count, tracks.size());
    EXPECT_NEAR(to.mean_age, expected_mean_age, tolerance);
    EXPECT_EQ(to.max_age, expected_max_age);

    EXPECT_NEAR(to.centroid.x, position_sum.x / moving, 1.0e-4F);
    EXPECT_NEAR(to.centroid.y, position_sum.y / moving, 1.0e-4F);
    EXPECT_NEAR(to.velocity.x, velocity_sum.x / moving, 1.0e-4F);
    EXPECT_NEAR(to.velocity.y, velocity_sum.y / moving, 1.0e-4F);
    EXPECT_NEAR(to.bounds.min.x, low.x, 1.0e-5F);
    EXPECT_NEAR(to.bounds.min.y, low.y, 1.0e-5F);
    EXPECT_NEAR(to.bounds.width(), high.x - low.x, 1.0e-5F);
    EXPECT_NEAR(to.bounds.height(), high.y - low.y, 1.0e-5F);
    EXPECT_NEAR(to.mean_speed_px, speed_sum / moving, tolerance);
    EXPECT_GE(to.mean_speed_px + tolerance, glm::length(glm::vec2 { to.velocity.x * fsize, to.velocity.y * fsize }));
}

TEST_F(VisionAnalyzerTest, FindElementsSortsContoursLargestFirstAndJoinsEachToABox)
{
    const auto image = element_frame();
    ASSERT_TRUE(image);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::FindElements;
    query.find_elements = KV::FindElementsParams {
        .contours = { .max_contours = 3 },
    };

    VisionAnalyzer analyzer(analyzer_config(query));
    const auto analysis = analyzer.analyze_vision(as_container(image), 0);
    ASSERT_TRUE(!Kinesis::Vision::vision_boxes(analysis.assembly).empty());

    const auto& contours = Kinesis::Vision::vision_contours(analysis.assembly);
    const auto& boxes = Kinesis::Vision::vision_boxes(analysis.assembly);
    EXPECT_EQ(contours.size(), 3U);

    for (size_t i = 1; i < contours.size(); ++i)
        EXPECT_LE(contours[i].area, contours[i - 1].area);

    EXPECT_FALSE(boxes.empty());
    for (const auto& c : contours) {
        ASSERT_GE(c.label_id, 1U);
        ASSERT_LE(c.label_id, boxes.size());
        EXPECT_LE(c.label_id, boxes.size());
    }
}

TEST_F(VisionAnalyzerTest, TheLabelMapStaysOnTheDeviceAsATensorUntilItIsAskedFor)
{
    constexpr uint32_t size = 64;
    const auto image = pattern_frame(size, [](uint32_t x, uint32_t y) {
        const bool square = x >= 5 && x < 15 && y >= 5 && y < 15;
        const bool elongated = x >= 20 && x < 50 && y >= 45 && y < 49;
        return (square || elongated) ? glm::vec4 { 1.0F } : glm::vec4 { 0.0F };
    });
    ASSERT_TRUE(image);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::FindElements;
    query.find_elements = KV::FindElementsParams { .components = { .export_label_buffer = true } };

    VisionAnalyzer analyzer(analyzer_config(query));
    const auto analysis = analyzer.analyze_vision(as_container(image), 0);

    ASSERT_NE(analysis.label_map, nullptr);
    EXPECT_TRUE(analysis.label_map->is_held());
    const auto& labels = analysis.label_map->get_data();
    EXPECT_EQ(labels.spec().name, "labels");
    EXPECT_EQ(labels.spec().shape, (std::vector<uint64_t> { size, size }));
    const auto values = labels.to_vector<uint32_t>();
    ASSERT_TRUE(values.has_value());

    const auto boxes = Kinesis::Vision::vision_boxes(analysis.assembly);
    ASSERT_EQ(boxes.size(), 2U);
    const auto inside = [&](size_t box, float x, float y) {
        const auto rect = boxes[box];
        return rect.contains({ x, y });
    };
    const float centre = (10.0F + 0.5F) / size;
    const size_t square = inside(0, centre, centre) ? 0U : 1U;
    EXPECT_EQ((*values)[10 * size + 10], square + 1U);
    EXPECT_EQ((*values)[47 * size + 30], (1U - square) + 1U);
    EXPECT_EQ((*values)[0], 0xFFFFFFFFU);

    KV::VisionQuery plain;
    plain.intents = KV::VisionIntent::FindElements;
    plain.find_elements = KV::FindElementsParams {};
    VisionAnalyzer without(analyzer_config(plain));
    EXPECT_EQ(without.analyze_vision(as_container(image), 0).label_map, nullptr);
}

TEST_F(VisionAnalyzerTest, ShapeDescriptorsSeparateASquareFromAnElongatedBlob)
{
    constexpr uint32_t size = 64;
    const auto image = pattern_frame(size, [](uint32_t x, uint32_t y) {
        const bool square = x >= 5 && x < 15 && y >= 5 && y < 15;
        const bool elongated = x >= 20 && x < 50 && y >= 45 && y < 49;
        return (square || elongated) ? glm::vec4 { 1.0F } : glm::vec4 { 0.0F };
    });
    ASSERT_TRUE(image);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::FindElements;
    query.find_elements = KV::FindElementsParams {};

    VisionAnalyzer analyzer(analyzer_config(query));
    const auto analysis = analyzer.analyze_vision(as_container(image), 0);
    ASSERT_TRUE(!Kinesis::Vision::vision_boxes(analysis.assembly).empty());
    ASSERT_EQ(Kinesis::Vision::vision_boxes(analysis.assembly).size(), 2U);

    const auto compactness = Kinesis::Vision::vision_box_values<float>(analysis.assembly, "compactness");
    const auto aspect = Kinesis::Vision::vision_box_values<float>(analysis.assembly, "aspect_ratio");
    const auto distance = Kinesis::Vision::vision_box_values<float>(analysis.assembly, "neighbor_distance_px");
    ASSERT_EQ(compactness.size(), 2U);
    ASSERT_EQ(aspect.size(), 2U);
    ASSERT_EQ(distance.size(), 2U);

    const size_t square_idx = aspect[0] <= aspect[1] ? 0 : 1;
    const size_t elongated_idx = 1 - square_idx;

    EXPECT_NEAR(aspect[square_idx], 1.0F, 0.3F);
    EXPECT_GT(aspect[elongated_idx], 3.0F);
    EXPECT_GT(compactness[square_idx], compactness[elongated_idx]);
    EXPECT_GT(distance[0], 0.0F);
    EXPECT_GT(distance[1], 0.0F);
}

TEST_F(VisionAnalyzerTest, TrackingAndMotionShareOneSequenceAndBothReport)
{
    constexpr uint32_t size = 256;
    constexpr float dx = 2.0F;
    constexpr float dy = 1.5F;

    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, dx, dy);
    ASSERT_TRUE(frame0 && frame1);

    KV::VisionQuery query = track_query();
    query.intents = KV::VisionIntent::TrackObjects | KV::VisionIntent::EstimateMotion;
    query.estimate_motion = KV::EstimateMotionParams {};

    VisionAnalyzer analyzer(analyzer_config(query));
    (void)analyzer.analyze_vision(as_container(frame0), 0);
    const auto analysis = analyzer.analyze_vision(as_container(frame1), 0);

    ASSERT_TRUE(analysis.track_objects.has_value());
    EXPECT_GE(Kinesis::Vision::vision_tracks(analysis.assembly).size(), 4U);

    const auto fsize = static_cast<float>(size);
    EXPECT_NEAR(analysis.track_objects->velocity.x * fsize, dx, 1.0F);
    EXPECT_NEAR(analysis.track_objects->velocity.y * fsize, dy, 1.0F);
    EXPECT_NE(analysis.estimate_motion, nullptr);
}

TEST_F(VisionAnalyzerTest, ContextFilterKeepsOnlyTracksInsideTheSubjectBounds)
{
    constexpr uint32_t size = 256;
    constexpr float dx = 2.0F;
    constexpr float dy = 1.0F;

    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, dx, dy);
    ASSERT_TRUE(frame0 && frame1);

    const auto query = track_query();

    VisionAnalyzer unfiltered(analyzer_config(query));
    (void)unfiltered.analyze_vision(as_container(frame0), 0);
    const auto all = unfiltered.analyze_vision(as_container(frame1), 0);
    ASSERT_TRUE(all.track_objects.has_value());
    ASSERT_FALSE(Kinesis::Vision::vision_tracks(all.assembly).empty());

    KV::VisionAnalysisContext context;
    context.track_objects = KV::TrackObjectsContext {
        .subject_bounds = Kinesis::AABB2D { .min = { 0.0F, 0.0F }, .max = { 0.5F, 0.5F } },
    };

    VisionAnalyzer filtered(analyzer_config(query));
    (void)filtered.analyze_vision(as_container(frame0), 0);
    edit_config<VisionAnalyzerConfig>(filtered, [&](auto& c) { c.context = context; });
    const auto some = filtered.analyze_vision(as_container(frame1), 0);
    ASSERT_TRUE(some.track_objects.has_value());

    const auto& bounds = *context.track_objects->subject_bounds;
    for (const auto& t : Kinesis::Vision::vision_tracks(some.assembly)) {
        EXPECT_GE(t.position.x, bounds.min.x);
        EXPECT_LE(t.position.x, bounds.min.x + bounds.width());
        EXPECT_GE(t.position.y, bounds.min.y);
        EXPECT_LE(t.position.y, bounds.min.y + bounds.height());
    }
    EXPECT_LE(Kinesis::Vision::vision_tracks(some.assembly).size(), Kinesis::Vision::vision_tracks(all.assembly).size());
}

TEST_F(VisionAnalyzerTest, DetectFeaturesCentroidBoundsAndResponseMatchTheHostReduction)
{
    constexpr uint32_t size = 256;
    constexpr float tolerance = 0.01F;

    const auto frame = wave_frame(size, 0.0F, 0.0F);
    ASSERT_TRUE(frame);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::DetectFeatures;
    query.detect_features = KV::DetectFeaturesParams {
        .harris = { .sigma = 1.5F },
        .peaks = { .threshold = 0.05F, .nms_radius = 6 },
    };

    VisionAnalyzer analyzer(analyzer_config(query));
    const auto analysis = analyzer.analyze_vision(as_container(frame), 0);
    ASSERT_TRUE(analysis.detect_features.has_value());
    ASSERT_FALSE(Kinesis::Vision::vision_keypoints(analysis.assembly).empty());

    const auto& kp = Kinesis::Vision::vision_keypoints(analysis.assembly);
    glm::vec2 sum { 0.0F, 0.0F };
    glm::vec2 mn { 1.0F, 1.0F };
    glm::vec2 mx { 0.0F, 0.0F };
    float response_sum = 0.0F;
    for (const auto& k : kp) {
        sum += k.position;
        mn = glm::min(mn, k.position);
        mx = glm::max(mx, k.position);
        response_sum += k.response;
    }
    const glm::vec2 expected_centroid = sum / static_cast<float>(kp.size());
    const float expected_mean_response = response_sum / static_cast<float>(kp.size());

    const auto& df = *analysis.detect_features;
    EXPECT_NEAR(df.centroid.x, expected_centroid.x, tolerance);
    EXPECT_NEAR(df.centroid.y, expected_centroid.y, tolerance);
    EXPECT_NEAR(df.bounds.min.x, mn.x, tolerance);
    EXPECT_NEAR(df.bounds.min.y, mn.y, tolerance);
    EXPECT_NEAR(df.bounds.width(), mx.x - mn.x, tolerance);
    EXPECT_NEAR(df.bounds.height(), mx.y - mn.y, tolerance);
    EXPECT_NEAR(df.mean_response, expected_mean_response, tolerance);
}

TEST_F(VisionAnalyzerTest, AnalyzeOnAnImageFillsTheSameFieldsAsAContainer)
{
    constexpr uint32_t size = 256;

    const auto frame = wave_frame(size, 0.0F, 0.0F);
    ASSERT_TRUE(frame);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::DetectFeatures;
    query.detect_features = KV::DetectFeaturesParams {
        .harris = { .sigma = 1.5F },
        .peaks = { .threshold = 0.05F, .nms_radius = 6 },
    };

    VisionAnalyzer analyzer(analyzer_config(query));
    const auto analysis = analyzer.analyze_vision(frame);
    ASSERT_TRUE(analysis.detect_features.has_value());
    EXPECT_FALSE(Kinesis::Vision::vision_keypoints(analysis.assembly).empty());
}

TEST_F(VisionAnalyzerTest, MeasureAppearanceCountsEveryPixelAndReadsTheSeamGradient)
{
    constexpr uint32_t size = 64;
    const auto image = step_frame(size);
    ASSERT_TRUE(image);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::MeasureAppearance;
    query.measure_appearance = KV::MeasureAppearanceParams {};

    VisionAnalyzer analyzer(analyzer_config(query));
    const auto analysis = analyzer.analyze_vision(as_container(image), 0);
    ASSERT_TRUE(analysis.measure_appearance.has_value());

    const auto& appearance = *analysis.measure_appearance;
    uint64_t histogram_total = 0;
    for (const auto count : appearance.histogram)
        histogram_total += count;

    EXPECT_EQ(histogram_total, static_cast<uint64_t>(size) * size);
    EXPECT_NEAR(appearance.mean_brightness, 0.5F, 0.05F);
    EXPECT_GT(glm::length(appearance.gradient.max_val - appearance.gradient.min_val), 0.01F);
}

TEST_F(VisionAnalyzerTest, MotionActivityIsNearZeroForARepeatedFrameAndHigherForAShift)
{
    constexpr uint32_t size = 128;
    constexpr float dx = 6.0F;
    constexpr float dy = 4.0F;

    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, dx, dy);
    ASSERT_TRUE(frame0 && frame1);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::EstimateMotion;
    query.estimate_motion = KV::EstimateMotionParams {};

    VisionAnalyzer analyzer(analyzer_config(query));
    (void)analyzer.analyze_vision(as_container(frame0), 0);
    (void)analyzer.analyze_vision(as_container(frame0), 0);
    const auto duplicate = analyzer.analyze_vision(as_container(frame1), 0);
    const auto moved = analyzer.analyze_vision(as_container(frame1), 0);

    ASSERT_TRUE(duplicate.motion_activity.has_value());
    ASSERT_TRUE(moved.motion_activity.has_value());
    EXPECT_GT(*moved.motion_activity, *duplicate.motion_activity);
}

TEST_F(VisionAnalyzerTest, AppearanceAndEdgesAreReportedTogetherOnTheSameFrame)
{
    constexpr uint32_t size = 64;
    const auto image = step_frame(size);
    ASSERT_TRUE(image);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::DetectEdges | KV::VisionIntent::MeasureAppearance;
    query.detect_edges = KV::DetectEdgesParams { .canny = { .sigma = 1.4F, .low_threshold = 0.1F, .high_threshold = 0.3F } };
    query.measure_appearance = KV::MeasureAppearanceParams {};

    VisionAnalyzer analyzer(analyzer_config(query));
    const auto analysis = analyzer.analyze_vision(as_container(image), 0);
    ASSERT_TRUE(analysis.measure_appearance.has_value());
    ASSERT_NE(analysis.detect_edges, nullptr);

    uint64_t total = 0;
    for (const auto count : analysis.measure_appearance->histogram)
        total += count;
    EXPECT_EQ(total, static_cast<uint64_t>(size) * size);
    EXPECT_NEAR(analysis.measure_appearance->mean_brightness, 0.5F, 0.05F);

    const auto edge_pixels = read_normalised(analysis.detect_edges->to_image(0));
    float edge_peak = 0.0F;
    for (uint32_t x = 30; x <= 33; ++x)
        edge_peak = std::max(edge_peak, red_at(edge_pixels, x, 32, size));
    EXPECT_GT(edge_peak, 0.5F);
    EXPECT_LT(red_at(edge_pixels, 5, 32, size), 0.5F);
}

TEST_F(VisionAnalyzerTest, FindElementsAndTrackingInSeparateLanesBothComplete)
{
    const auto image = element_frame();
    ASSERT_TRUE(image);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::FindElements | KV::VisionIntent::TrackObjects;
    query.find_elements = KV::FindElementsParams {};
    query.track_objects = KV::TrackObjectsParams {};

    VisionAnalyzer analyzer(analyzer_config(query));
    const auto analysis = analyzer.analyze_vision(as_container(image), 0);
    ASSERT_TRUE(!Kinesis::Vision::vision_boxes(analysis.assembly).empty());
    EXPECT_EQ(Kinesis::Vision::vision_boxes(analysis.assembly).size(), 3U);
}

TEST_F(VisionAnalyzerTest, TrackingInsideARegionFollowsTheShiftAndStaysNearTheRegion)
{
    constexpr uint32_t size = 256;
    constexpr float dx = 3.0F;
    constexpr float dy = -2.0F;
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.5F, 0.25F + 0.5F } };

    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, dx, dy);
    ASSERT_TRUE(frame0 && frame1);

    auto query = track_query();
    query.track_objects->region = region;

    VisionAnalyzer analyzer(analyzer_config(query));
    (void)analyzer.analyze_vision(as_container(frame0), 0);
    const auto analysis = analyzer.analyze_vision(as_container(frame1), 0);
    ASSERT_TRUE(analysis.track_objects.has_value());
    ASSERT_FALSE(Kinesis::Vision::vision_tracks(analysis.assembly).empty());

    const auto& to = *analysis.track_objects;
    const auto tracks = Kinesis::Vision::vision_tracks(analysis.assembly);
    const auto fsize = static_cast<float>(size);
    const float eps = 1.0F / fsize;
    const float moved_eps = (std::max(std::abs(dx), std::abs(dy)) + 1.0F) / fsize;
    const auto in_region = [&](const glm::vec2& p, float tolerance) {
        return p.x >= region.min.x - tolerance && p.x <= region.min.x + region.width() + tolerance
            && p.y >= region.min.y - tolerance && p.y <= region.min.y + region.height() + tolerance;
    };

    for (const auto& t : tracks) {
        EXPECT_TRUE(in_region(t.previous, eps));
        EXPECT_TRUE(in_region(t.position, moved_eps));
    }

    EXPECT_NEAR(to.velocity.x * fsize, dx, 1.0F);
    EXPECT_NEAR(to.velocity.y * fsize, dy, 1.0F);
    EXPECT_TRUE(in_region(to.centroid, moved_eps));
    EXPECT_TRUE(in_region({ to.bounds.min.x, to.bounds.min.y }, moved_eps));
    EXPECT_TRUE(in_region({ to.bounds.min.x + to.bounds.width(), to.bounds.min.y + to.bounds.height() }, moved_eps));
}

TEST_F(VisionAnalyzerTest, FeaturesInsideARegionStayInsideIt)
{
    constexpr uint32_t size = 256;
    const Kinesis::AABB2D region { .min = { 0.5F, 0.0F }, .max = { 0.5F + 0.5F, 0.5F } };

    const auto frame = wave_frame(size, 0.0F, 0.0F);
    ASSERT_TRUE(frame);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::DetectFeatures;
    query.detect_features = KV::DetectFeaturesParams {
        .harris = { .sigma = 1.5F },
        .peaks = { .threshold = 0.05F, .nms_radius = 6 },
        .region = region,
    };

    VisionAnalyzer analyzer(analyzer_config(query));
    const auto analysis = analyzer.analyze_vision(as_container(frame), 0);
    ASSERT_TRUE(analysis.detect_features.has_value());
    ASSERT_FALSE(Kinesis::Vision::vision_keypoints(analysis.assembly).empty());

    const auto& df = *analysis.detect_features;
    const float eps = 1.0F / static_cast<float>(size);
    const auto in_region = [&](const glm::vec2& p) {
        return p.x >= region.min.x - eps && p.x <= region.min.x + region.width() + eps
            && p.y >= region.min.y - eps && p.y <= region.min.y + region.height() + eps;
    };

    for (const auto& k : Kinesis::Vision::vision_keypoints(analysis.assembly))
        EXPECT_TRUE(in_region(k.position));
    EXPECT_TRUE(in_region(df.centroid));
    EXPECT_TRUE(in_region({ df.bounds.min.x, df.bounds.min.y }));
    EXPECT_TRUE(in_region({ df.bounds.min.x + df.bounds.width(), df.bounds.min.y + df.bounds.height() }));
}

TEST_F(VisionAnalyzerTest, ChangingTheRegionKeepsTheTracksAlreadyFollowed)
{
    constexpr uint32_t size = 256;
    constexpr float dx = 3.0F;
    constexpr float dy = -2.0F;
    const Kinesis::AABB2D region_a { .min = { 0.0F, 0.0F }, .max = { 0.5F, 0.5F } };
    const Kinesis::AABB2D region_b { .min = { 0.5F, 0.5F }, .max = { 0.5F + 0.5F, 0.5F + 0.5F } };

    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, dx, dy);
    const auto frame2 = wave_frame(size, 2.0F * dx, 2.0F * dy);
    ASSERT_TRUE(frame0 && frame1 && frame2);

    const auto make_query = [](const Kinesis::AABB2D& region) {
        auto query = track_query();
        query.track_objects->region = region;
        return query;
    };

    VisionAnalyzer analyzer(analyzer_config(make_query(region_a)));
    (void)analyzer.analyze_vision(as_container(frame0), 0);
    (void)analyzer.analyze_vision(as_container(frame1), 0);

    edit_config<VisionAnalyzerConfig>(analyzer, [&](auto& c) {
        c.query = make_query(region_b);
        c.method = c.query.intents;
    });
    const auto after = analyzer.analyze_vision(as_container(frame2), 0);
    ASSERT_TRUE(after.track_objects.has_value());
    ASSERT_FALSE(Kinesis::Vision::vision_tracks(after.assembly).empty());

    const auto& to = *after.track_objects;
    const auto fsize = static_cast<float>(size);
    EXPECT_NEAR(to.velocity.x * fsize, dx, 1.0F);
    EXPECT_NEAR(to.velocity.y * fsize, dy, 1.0F);
}

TEST_F(VisionAnalyzerTest, SeededRegionFindsTheSameFeaturesAsStandalone)
{
    constexpr uint32_t size = 256;
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.5F, 0.25F + 0.5F } };

    const auto frame = wave_frame(size, 0.0F, 0.0F);
    ASSERT_TRUE(frame);

    const auto harris = KV::HarrisParams { .sigma = 1.5F };
    const auto peaks = KV::ExtractPeaksParams { .threshold = 0.05F, .nms_radius = 6 };

    KV::VisionQuery alone;
    alone.intents = KV::VisionIntent::DetectFeatures;
    alone.detect_features = KV::DetectFeaturesParams { .harris = harris, .peaks = peaks, .region = region };
    VisionAnalyzer alone_analyzer(analyzer_config(alone));
    const auto standalone = alone_analyzer.analyze_vision(as_container(frame), 0);

    KV::VisionQuery both;
    both.intents = KV::VisionIntent::TrackObjects | KV::VisionIntent::DetectFeatures;
    both.track_objects = KV::TrackObjectsParams { .harris = harris, .peaks = peaks, .region = region };
    both.detect_features = KV::DetectFeaturesParams { .harris = harris, .peaks = peaks, .region = region };

    VisionAnalyzer both_analyzer(analyzer_config(both));
    const auto combined = both_analyzer.analyze_vision(as_container(frame), 0);

    ASSERT_TRUE(standalone.detect_features.has_value());
    ASSERT_TRUE(combined.detect_features.has_value());
    const auto a = Kinesis::Vision::vision_keypoints(standalone.assembly).size();
    const auto b = Kinesis::Vision::vision_keypoints(combined.assembly).size();
    EXPECT_GT(a, 0U);
    EXPECT_EQ(a, b);
}

TEST_F(VisionAnalyzerTest, RegionContextNarrowsTheTracksToTheSubject)
{
    constexpr uint32_t size = 256;
    constexpr float dx = 3.0F;
    constexpr float dy = -2.0F;
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.5F, 0.25F + 0.5F } };
    const Kinesis::AABB2D subject { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.25F, 0.25F + 0.25F } };

    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, dx, dy);
    ASSERT_TRUE(frame0 && frame1);

    auto query = track_query();
    query.track_objects->region = region;

    VisionAnalyzer unfiltered(analyzer_config(query));
    (void)unfiltered.analyze_vision(as_container(frame0), 0);
    const auto all = unfiltered.analyze_vision(as_container(frame1), 0);

    KV::VisionAnalysisContext context;
    context.track_objects = KV::TrackObjectsContext { .subject_bounds = subject };

    VisionAnalyzer filtered(analyzer_config(query, context));
    (void)filtered.analyze_vision(as_container(frame0), 0);
    const auto some = filtered.analyze_vision(as_container(frame1), 0);

    ASSERT_TRUE(all.track_objects.has_value());
    ASSERT_TRUE(some.track_objects.has_value());
    ASSERT_FALSE(Kinesis::Vision::vision_tracks(all.assembly).empty());

    const float eps = 1.0F / static_cast<float>(size);
    for (const auto& t : Kinesis::Vision::vision_tracks(some.assembly)) {
        EXPECT_GE(t.position.x, subject.min.x - eps);
        EXPECT_LE(t.position.x, subject.min.x + subject.width() + eps);
        EXPECT_GE(t.position.y, subject.min.y - eps);
        EXPECT_LE(t.position.y, subject.min.y + subject.height() + eps);
    }

    EXPECT_GT(Kinesis::Vision::vision_tracks(some.assembly).size(), 0U);
    EXPECT_LT(Kinesis::Vision::vision_tracks(some.assembly).size(), Kinesis::Vision::vision_tracks(all.assembly).size());
}

TEST_F(VisionAnalyzerTest, FlowInARegionStillCoversTheWholeFrame)
{
    constexpr uint32_t size = 256;
    const Kinesis::AABB2D region { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.5F, 0.25F + 0.5F } };

    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, 2.0F, 1.0F);
    ASSERT_TRUE(frame0 && frame1);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::TrackObjects | KV::VisionIntent::EstimateMotion;
    query.track_objects = KV::TrackObjectsParams {
        .harris = { .sigma = 1.5F },
        .peaks = { .threshold = 0.05F, .nms_radius = 6 },
        .track = { .error_threshold = 0.2F },
        .region = region,
    };
    query.estimate_motion = KV::EstimateMotionParams {};

    VisionAnalyzer analyzer(analyzer_config(query));
    (void)analyzer.analyze_vision(as_container(frame0), 0);
    const auto analysis = analyzer.analyze_vision(as_container(frame1), 0);

    ASSERT_NE(analysis.estimate_motion, nullptr);
    EXPECT_EQ(analysis.estimate_motion->to_image(0)->get_width(), size);
    EXPECT_EQ(analysis.estimate_motion->to_image(0)->get_height(), size);

    ASSERT_TRUE(analysis.track_objects.has_value());
    ASSERT_FALSE(Kinesis::Vision::vision_tracks(analysis.assembly).empty());

    const float margin = 8.0F / static_cast<float>(size);
    for (const auto& t : Kinesis::Vision::vision_tracks(analysis.assembly)) {
        EXPECT_GE(t.position.x, region.min.x - margin);
        EXPECT_LE(t.position.x, region.min.x + region.width() + margin);
        EXPECT_GE(t.position.y, region.min.y - margin);
        EXPECT_LE(t.position.y, region.min.y + region.height() + margin);
    }
}

TEST_F(VisionAnalyzerTest, SegmentationBandIsolatesTheSquareItSelects)
{
    const auto image = red_blue_frame();
    ASSERT_TRUE(image);

    const auto run_band = [&](float hue_lo, float hue_hi) -> std::optional<Kinesis::AABB2D> {
        KV::VisionQuery query;
        query.intents = KV::VisionIntent::FindElements;
        query.find_elements = KV::FindElementsParams {
            .segmentation = {
                .space = KV::SegmentationSpace::Hsv,
                .method = KV::ThresholdParams {
                    .value = 0.0F,
                    .channels = KV::ChannelMask::Ch0 | KV::ChannelMask::Ch1 | KV::ChannelMask::Ch2,
                    .bands = { { { .lo = hue_lo, .hi = hue_hi }, { .lo = 0.5F, .hi = 1.0F }, { .lo = 0.5F, .hi = 1.0F } } },
                },
            },
        };
        VisionAnalyzer analyzer(analyzer_config(query));
        const auto analysis = analyzer.analyze_vision(as_container(image), 0);
        if (Kinesis::Vision::vision_contours(analysis.assembly).size() != 1 || Kinesis::Vision::vision_boxes(analysis.assembly).size() != 1)
            return std::nullopt;
        return Kinesis::Vision::vision_boxes(analysis.assembly).front();
    };

    const auto matches = [](const std::optional<Kinesis::AABB2D>& box, float px) {
        if (!box)
            return false;
        const auto fs = 32.0F;
        return std::abs(box->min.x * fs - px) <= 1.0F && std::abs(box->min.y * fs - px) <= 1.0F
            && std::abs(box->width() * fs - 8.0F) <= 1.0F && std::abs(box->height() * fs - 8.0F) <= 1.0F;
    };

    EXPECT_TRUE(matches(run_band(0.95F, 0.05F), 4.0F));
    EXPECT_TRUE(matches(run_band(0.6F, 0.75F), 20.0F));
}

TEST_F(VisionAnalyzerTest, RgbaSegmentationFindsOnlyTheRedSquare)
{
    constexpr uint32_t size = 32;
    const auto image = pattern_frame(size, [](uint32_t x, uint32_t y) {
        if (x >= 4 && x < 12 && y >= 4 && y < 12)
            return glm::vec4 { 1.0F, 0.0F, 0.0F, 1.0F };
        if (x >= 20 && x < 28 && y >= 20 && y < 28)
            return glm::vec4 { 0.0F, 1.0F, 0.0F, 1.0F };
        return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F };
    });
    ASSERT_TRUE(image);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::FindElements;
    query.find_elements = KV::FindElementsParams {
        .segmentation = {
            .space = KV::SegmentationSpace::Rgba,
            .method = KV::ThresholdParams {
                .value = 0.0F,
                .channels = KV::ChannelMask::Ch0 | KV::ChannelMask::Ch1 | KV::ChannelMask::Ch2,
                .bands = { { { .lo = 0.5F, .hi = 1.0F }, { .lo = 0.0F, .hi = 0.2F }, { .lo = 0.0F, .hi = 0.2F } } },
            },
        },
    };

    VisionAnalyzer analyzer(analyzer_config(query));
    const auto analysis = analyzer.analyze_vision(as_container(image), 0);
    ASSERT_TRUE(!Kinesis::Vision::vision_boxes(analysis.assembly).empty());
    ASSERT_EQ(Kinesis::Vision::vision_boxes(analysis.assembly).size(), 1U);

    const auto box = Kinesis::Vision::vision_boxes(analysis.assembly).front();
    const auto fs = static_cast<float>(size);
    EXPECT_NEAR(box.min.x * fs, 4.0F, 1.0F);
    EXPECT_NEAR(box.min.y * fs, 4.0F, 1.0F);
}

class VisionAnalyzerFormatTest : public Fixture, public ::testing::WithParamInterface<Kakshya::ImageFormat> { };

INSTANTIATE_TEST_SUITE_P(SixteenBit, VisionAnalyzerFormatTest,
    ::testing::Values(Kakshya::ImageFormat::R16, Kakshya::ImageFormat::DEPTH16), sixteen_bit_name);

TEST_P(VisionAnalyzerFormatTest, CameraFrameIsReadInItsOwnFormat)
{
    if (!host_uploadable(GetParam()))
        GTEST_SKIP() << "This device has no host image copy for the format";

    constexpr uint32_t size = 32;
    const auto camera = depth_camera(size, GetParam());
    ASSERT_TRUE(camera);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::FindElements;
    query.find_elements = KV::FindElementsParams {
        .segmentation = {
            .space = KV::SegmentationSpace::Rgba,
            .method = depth_band(900.0F, 1100.0F),
        },
    };

    VisionAnalyzer analyzer(analyzer_config(query));
    const auto analysis = analyzer.analyze_vision(camera, 0);
    ASSERT_TRUE(!Kinesis::Vision::vision_boxes(analysis.assembly).empty());
    ASSERT_EQ(Kinesis::Vision::vision_boxes(analysis.assembly).size(), 1U);

    const auto box = Kinesis::Vision::vision_boxes(analysis.assembly).front();
    const auto fs = static_cast<float>(size);
    EXPECT_NEAR(box.min.x * fs, 8.0F, 1.0F);
    EXPECT_NEAR(box.min.y * fs, 8.0F, 1.0F);
    EXPECT_NEAR(box.width() * fs, 8.0F, 1.0F);
    EXPECT_NEAR(box.height() * fs, 8.0F, 1.0F);
}

TEST_F(VisionAnalyzerTest, AdvanceCompletesOneLanePerCallAndFillsTheSameResultAsAnalyze)
{
    constexpr uint32_t blob_size = 16;
    const auto blobs = pattern_frame(blob_size, [](uint32_t x, uint32_t y) {
        const bool a = x >= 1 && x <= 3 && y >= 1 && y <= 3;
        const bool b = x >= 8 && x <= 10 && y >= 8 && y <= 10;
        const bool c = x >= 13 && x <= 14 && y >= 13 && y <= 14;
        return (a || b || c) ? glm::vec4 { 1.0F } : glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F };
    });
    const auto black = pattern_frame(blob_size, [](uint32_t, uint32_t) { return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F }; });
    ASSERT_TRUE(blobs && black);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::FindElements | KV::VisionIntent::MeasureAppearance;
    query.find_elements = KV::FindElementsParams {};
    query.measure_appearance = KV::MeasureAppearanceParams {};

    VisionAnalyzer stepped(analyzer_config(query));
    const size_t lane_count = Kinesis::Vision::resolve(query).size();
    size_t lane_calls = 1;
    auto result = stepped.advance(blobs);
    while (!result && lane_calls < 16) {
        result = stepped.advance(black);
        ++lane_calls;
    }

    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(lane_calls, lane_count);
    ASSERT_TRUE(!Kinesis::Vision::vision_boxes(result->assembly).empty());
    EXPECT_EQ(Kinesis::Vision::vision_boxes(result->assembly).size(), 3U);
    ASSERT_TRUE(result->measure_appearance.has_value());

    uint64_t histogram_total = 0;
    for (const auto bin : result->measure_appearance->histogram)
        histogram_total += bin;
    EXPECT_EQ(histogram_total, static_cast<uint64_t>(blob_size) * blob_size);
}

TEST_F(VisionAnalyzerTest, AdvanceTrackingOnTheSecondFrameMatchesTheSynchronousResult)
{
    constexpr uint32_t wave_size = 256;
    const auto frame0 = wave_frame(wave_size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(wave_size, 3.0F, -2.0F);
    ASSERT_TRUE(frame0 && frame1);

    VisionAnalyzer stepped(analyzer_config(track_query()));
    const auto run_to_end = [&stepped](const ImageHandle& frame, size_t& calls) {
        calls = 0;
        std::optional<KV::VisionAnalysis> result;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!result && std::chrono::steady_clock::now() < deadline) {
            result = stepped.advance(frame);
            ++calls;
        }
        return result;
    };

    size_t first_calls = 0;
    size_t second_calls = 0;
    (void)run_to_end(frame0, first_calls);
    const auto stepped_second = run_to_end(frame1, second_calls);
    ASSERT_TRUE(stepped_second.has_value());

    VisionAnalyzer synchronous(analyzer_config(track_query()));
    (void)synchronous.analyze_vision(frame0);
    const auto sync_second = synchronous.analyze_vision(frame1);

    ASSERT_TRUE(stepped_second->track_objects.has_value());
    ASSERT_TRUE(sync_second.track_objects.has_value());
    const uint32_t stepped_tracked = stepped_second->track_objects->tracked_count;
    EXPECT_GT(stepped_tracked, 0U);
    EXPECT_EQ(stepped_tracked, sync_second.track_objects->tracked_count);
    EXPECT_GE(second_calls, 2U);
}

namespace {

KV::VisionQuery feature_query()
{
    KV::VisionQuery query;
    query.intents = KV::VisionIntent::DetectFeatures;
    query.detect_features = KV::DetectFeaturesParams {
        .harris = { .sigma = 1.5F },
        .peaks = { .threshold = 0.05F, .nms_radius = 6 },
    };
    return query;
}

std::shared_ptr<Kakshya::SignalSourceContainer> two_layer_stack(uint32_t size, const ImageHandle& layer0, const ImageHandle& layer1)
{
    auto stack = std::make_shared<Kakshya::TextureContainer>(size, size, Portal::Graphics::ImageFormat::RGBA32F, 2);
    stack->from_image(layer0, 0);
    stack->from_image(layer1, 1);
    return stack;
}

} // namespace

TEST_F(VisionAnalyzerTest, OperationOnAHeldImageFillsTheAnalysisFacetWhateverTheFrameIndex)
{
    const auto frame = wave_frame(256, 0.0F, 0.0F);
    ASSERT_TRUE(frame);

    auto config = analyzer_config(feature_query());
    config.frame_index = 3;
    VisionAnalyzer analyzer(std::move(config));
    const auto held = Kakshya::TextureContainer::holding(frame);
    ASSERT_TRUE(held);
    Yantra::ContainerIO input(held);

    const auto output = analyzer.apply_operation(input);
    const auto* analysis = output.facets.get<KV::VisionAnalysis>();
    ASSERT_NE(analysis, nullptr);
    ASSERT_TRUE(analysis->detect_features.has_value());
    EXPECT_FALSE(Kinesis::Vision::vision_keypoints(analysis->assembly).empty());
}

TEST_F(VisionAnalyzerTest, OperationAnswersTheAssemblyAndKeepsTheFrameContainer)
{
    const auto frame = wave_frame(256, 0.0F, 0.0F);
    ASSERT_TRUE(frame);
    const std::shared_ptr<Kakshya::SignalSourceContainer> container = as_container(frame);

    VisionAnalyzer analyzer(analyzer_config(feature_query()));
    const auto output = analyzer.apply_operation(Yantra::ContainerIO(container));
    const auto* analysis = output.facets.get<KV::VisionAnalysis>();
    ASSERT_NE(analysis, nullptr);
    ASSERT_TRUE(output.data);
    EXPECT_EQ(output.data, analysis->assembly);
    EXPECT_EQ(output.get_container(), container);
    EXPECT_FALSE(Kinesis::Vision::vision_keypoints(output.data).empty());
}

TEST_F(VisionAnalyzerTest, EveryAnalysisBuildsItsOwnAssembly)
{
    const auto frame = wave_frame(256, 0.0F, 0.0F);
    ASSERT_TRUE(frame);

    VisionAnalyzer analyzer(analyzer_config(feature_query()));
    const auto first = analyzer.analyze_vision(frame);
    const auto held = Kinesis::Vision::vision_keypoints(first.assembly).size();
    const auto second = analyzer.analyze_vision(frame);

    ASSERT_TRUE(first.assembly && second.assembly);
    EXPECT_NE(first.assembly, second.assembly);
    EXPECT_EQ(Kinesis::Vision::vision_keypoints(first.assembly).size(), held);
}

TEST_F(VisionAnalyzerTest, OperationWithAContainerAnalysesTheConfiguredFrameIndex)
{
    constexpr uint32_t size = 256;
    const auto black = pattern_frame(size, [](uint32_t, uint32_t) { return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F }; });
    const auto wave = wave_frame(size, 0.0F, 0.0F);
    ASSERT_TRUE(black && wave);

    const auto stack = two_layer_stack(size, black, wave);

    VisionAnalyzer analyzer(analyzer_config(feature_query()));
    edit_config<Yantra::VisionAnalyzerConfig>(analyzer, [](auto& c) { c.frame_index = 1; });

    const auto output = analyzer.apply_operation(Yantra::ContainerIO(stack));
    const auto* analysis = output.facets.get<KV::VisionAnalysis>();
    ASSERT_NE(analysis, nullptr);
    ASSERT_TRUE(analysis->layer.has_value());
    EXPECT_EQ(*analysis->layer, 1U);
    ASSERT_TRUE(analysis->detect_features.has_value());
    EXPECT_FALSE(Kinesis::Vision::vision_keypoints(analysis->assembly).empty());
}

TEST_F(VisionAnalyzerTest, AnalysisOfATextureLayerIsTaggedWithItsIndex)
{
    constexpr uint32_t size = 256;
    const auto black = pattern_frame(size, [](uint32_t, uint32_t) { return glm::vec4 { 0.0F, 0.0F, 0.0F, 1.0F }; });
    const auto wave = wave_frame(size, 0.0F, 0.0F);
    ASSERT_TRUE(black && wave);

    const auto stack = two_layer_stack(size, black, wave);

    VisionAnalyzer analyzer(analyzer_config(feature_query()));
    const auto blank = analyzer.analyze_vision(stack, 0);
    EXPECT_TRUE(blank.layer.has_value());
    EXPECT_EQ(blank.layer.value_or(99U), 0U);
    EXPECT_TRUE(!blank.detect_features || Kinesis::Vision::vision_keypoints(blank.assembly).empty());

    const auto textured = analyzer.analyze_vision(stack, 1);
    ASSERT_TRUE(textured.layer.has_value());
    EXPECT_EQ(*textured.layer, 1U);
    ASSERT_TRUE(textured.detect_features.has_value());
    EXPECT_FALSE(Kinesis::Vision::vision_keypoints(textured.assembly).empty());
}

TEST_F(VisionAnalyzerTest, ResetDropsTheTrackingStateSoTheNextFrameSeedsAgain)
{
    constexpr uint32_t size = 256;
    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, 3.0F, -2.0F);
    ASSERT_TRUE(frame0 && frame1);

    VisionAnalyzer analyzer(analyzer_config(track_query()));
    (void)analyzer.analyze_vision(as_container(frame0), 0);
    const auto before = analyzer.analyze_vision(as_container(frame1), 0);
    ASSERT_TRUE(before.track_objects.has_value());
    ASSERT_GT(before.track_objects->tracked_count, 0U);

    analyzer.reset();

    const auto after = analyzer.analyze_vision(as_container(frame1), 0);
    EXPECT_TRUE(!after.track_objects || Kinesis::Vision::vision_tracks(after.assembly).empty());
}

TEST_F(VisionAnalyzerTest, ResultsHoldOneEntryPerLaneAndTheExecutorAppearsAfterTheFirstCall)
{
    const auto image = element_frame();
    ASSERT_TRUE(image);

    KV::VisionQuery query;
    query.intents = KV::VisionIntent::FindElements | KV::VisionIntent::MeasureAppearance;
    query.find_elements = KV::FindElementsParams {};
    query.measure_appearance = KV::MeasureAppearanceParams {};
    const size_t lane_count = Kinesis::Vision::resolve(query).size();

    VisionAnalyzer analyzer(analyzer_config(query));
    EXPECT_EQ(analyzer.get_executor(), nullptr);

    (void)analyzer.analyze_vision(as_container(image), 0);

    EXPECT_NE(analyzer.get_executor(), nullptr);
    EXPECT_EQ(analyzer.get_results().size(), lane_count);
    const auto shared = analyzer.get_shared_results();
    ASSERT_NE(shared, nullptr);
    EXPECT_EQ(shared->size(), lane_count);
}

TEST_F(VisionAnalyzerTest, SubjectTrackIdKeepsOnlyThatTrack)
{
    constexpr uint32_t size = 256;
    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, 3.0F, -2.0F);
    ASSERT_TRUE(frame0 && frame1);

    const auto query = track_query();

    VisionAnalyzer unfiltered(analyzer_config(query));
    (void)unfiltered.analyze_vision(as_container(frame0), 0);
    const auto all = unfiltered.analyze_vision(as_container(frame1), 0);
    ASSERT_TRUE(all.track_objects.has_value());
    ASSERT_GE(Kinesis::Vision::vision_tracks(all.assembly).size(), 2U);

    const uint32_t subject = Kinesis::Vision::vision_tracks(all.assembly).front().id;

    KV::VisionAnalysisContext context;
    context.track_objects = KV::TrackObjectsContext { .subject_track_id = subject };

    VisionAnalyzer filtered(analyzer_config(query, context));
    (void)filtered.analyze_vision(as_container(frame0), 0);
    const auto one = filtered.analyze_vision(as_container(frame1), 0);
    ASSERT_TRUE(one.track_objects.has_value());

    ASSERT_EQ(Kinesis::Vision::vision_tracks(one.assembly).size(), 1U);
    EXPECT_EQ(Kinesis::Vision::vision_tracks(one.assembly).front().id, subject);
}

namespace {

void expect_same_tracks(const KV::TrackObjectsAnalysis& device, const KV::TrackObjectsAnalysis& host)
{
    EXPECT_EQ(device.tracked_count, host.tracked_count);
    EXPECT_EQ(device.lost_count, host.lost_count);
    EXPECT_EQ(device.max_age, host.max_age);
    EXPECT_NEAR(device.mean_age, host.mean_age, 1.0e-4F);
    EXPECT_NEAR(device.centroid.x, host.centroid.x, 1.0e-4F);
    EXPECT_NEAR(device.centroid.y, host.centroid.y, 1.0e-4F);
    EXPECT_NEAR(device.velocity.x, host.velocity.x, 1.0e-4F);
    EXPECT_NEAR(device.velocity.y, host.velocity.y, 1.0e-4F);
    EXPECT_NEAR(device.bounds.min.x, host.bounds.min.x, 1.0e-5F);
    EXPECT_NEAR(device.bounds.min.y, host.bounds.min.y, 1.0e-5F);
    EXPECT_NEAR(device.bounds.width(), host.bounds.width(), 1.0e-5F);
    EXPECT_NEAR(device.bounds.height(), host.bounds.height(), 1.0e-5F);
    EXPECT_NEAR(device.mean_speed_px, host.mean_speed_px, 1.0e-2F);
}

/** @brief The summary the tracks themselves give, over the tracked ones for everything but ages and counts. */
void expect_summary_of(const KV::TrackObjectsAnalysis& summary, const std::vector<KV::TrackResult>& tracks, float size)
{
    uint32_t tracked = 0;
    uint32_t max_age = 0;
    float ages = 0.0F;
    float speed = 0.0F;
    glm::vec2 positions { 0.0F };
    glm::vec2 moved { 0.0F };
    glm::vec2 low { 1.0F };
    glm::vec2 high { 0.0F };
    for (const auto& track : tracks) {
        max_age = std::max(max_age, track.age);
        ages += static_cast<float>(track.age);
        if (!track.tracked) {
            continue;
        }
        ++tracked;
        positions += track.position;
        moved += track.position - track.previous;
        speed += glm::length((track.position - track.previous) * size);
        low = glm::min(low, track.position);
        high = glm::max(high, track.position);
    }

    EXPECT_EQ(summary.tracked_count, tracked);
    EXPECT_EQ(summary.lost_count, tracks.size() - tracked);
    EXPECT_EQ(summary.max_age, max_age);
    EXPECT_NEAR(summary.mean_age, ages / static_cast<float>(tracks.size()), 1.0e-4F);
    if (tracked == 0) {
        return;
    }
    const auto count = static_cast<float>(tracked);
    EXPECT_NEAR(summary.centroid.x, positions.x / count, 1.0e-4F);
    EXPECT_NEAR(summary.centroid.y, positions.y / count, 1.0e-4F);
    EXPECT_NEAR(summary.velocity.x, moved.x / count, 1.0e-4F);
    EXPECT_NEAR(summary.velocity.y, moved.y / count, 1.0e-4F);
    EXPECT_NEAR(summary.bounds.min.x, low.x, 1.0e-5F);
    EXPECT_NEAR(summary.bounds.min.y, low.y, 1.0e-5F);
    EXPECT_NEAR(summary.bounds.max.x, high.x, 1.0e-5F);
    EXPECT_NEAR(summary.bounds.max.y, high.y, 1.0e-5F);
    EXPECT_NEAR(summary.mean_speed_px, speed / count, 1.0e-2F);
}

KV::VisionQuery exporting_track_query()
{
    auto query = track_query();
    query.track_objects->track.export_tracks = true;
    return query;
}

} // namespace

TEST_F(VisionAnalyzerTest, TheTrackSummaryReducedOnTheDeviceIsTheOneReducedOnTheHost)
{
    constexpr uint32_t size = 256;
    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, 3.0F, -2.0F);
    ASSERT_TRUE(frame0 && frame1);

    VisionAnalyzer host(analyzer_config(track_query()));
    (void)host.analyze_vision(as_container(frame0), 0);
    const auto on_host = host.analyze_vision(as_container(frame1), 0);
    ASSERT_TRUE(on_host.track_objects.has_value());
    EXPECT_EQ(on_host.track_export, nullptr);

    VisionAnalyzer device(analyzer_config(exporting_track_query()));
    (void)device.analyze_vision(as_container(frame0), 0);
    const auto on_device = device.analyze_vision(as_container(frame1), 0);
    ASSERT_TRUE(on_device.track_objects.has_value());
    EXPECT_GT(on_device.track_objects->tracked_count, 0U);

    expect_same_tracks(*on_device.track_objects, *on_host.track_objects);
}

TEST_F(VisionAnalyzerTest, TheSubjectFilterIsAppliedOnTheDeviceAsOnTheHost)
{
    constexpr uint32_t size = 256;
    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, 3.0F, -2.0F);
    const auto frame2 = wave_frame(size, 6.0F, -4.0F);
    ASSERT_TRUE(frame0 && frame1 && frame2);

    const Kinesis::AABB2D quadrant { .min = { 0.0F, 0.0F }, .max = { 0.6F, 0.6F } };
    for (const bool by_id : { true, false }) {
        VisionAnalyzer analyzer(analyzer_config(exporting_track_query()));
        (void)analyzer.analyze_vision(as_container(frame0), 0);
        const auto everyone = analyzer.analyze_vision(as_container(frame1), 0);
        const auto tracks = Kinesis::Vision::vision_tracks(everyone.assembly);
        ASSERT_GE(tracks.size(), 2U);

        KV::TrackObjectsContext chosen { .subject_bounds = quadrant };
        if (by_id) {
            const auto central = std::ranges::min_element(tracks, {}, [](const KV::TrackResult& track) {
                return track.tracked ? glm::distance(track.position, glm::vec2(0.5F)) : 2.0F;
            });
            ASSERT_TRUE(central->tracked);
            chosen = { .subject_track_id = central->id };
        }

        edit_config<VisionAnalyzerConfig>(analyzer, [&](auto& c) { c.context.track_objects = chosen; });
        const auto filtered = analyzer.analyze_vision(as_container(frame2), 0);
        ASSERT_TRUE(filtered.track_objects.has_value());
        ASSERT_NE(filtered.track_export, nullptr);

        const auto kept = Kinesis::Vision::vision_tracks(filtered.assembly);
        ASSERT_FALSE(kept.empty());
        EXPECT_LT(kept.size(), tracks.size());
        expect_summary_of(*filtered.track_objects, kept, static_cast<float>(size));
    }
}

TEST_F(VisionAnalyzerTest, TheTrackExportIsATensorWithItsCountInTheHeaderRow)
{
    constexpr uint32_t size = 256;
    const auto frame0 = wave_frame(size, 0.0F, 0.0F);
    const auto frame1 = wave_frame(size, 3.0F, -2.0F);
    ASSERT_TRUE(frame0 && frame1);

    VisionAnalyzer analyzer(analyzer_config(exporting_track_query()));
    (void)analyzer.analyze_vision(as_container(frame0), 0);
    const auto analysis = analyzer.analyze_vision(as_container(frame1), 0);

    ASSERT_NE(analysis.track_export, nullptr);
    EXPECT_TRUE(analysis.track_export->is_held());
    const auto& exported = analysis.track_export->get_data();
    EXPECT_EQ(exported.spec().name, "track_export");
    ASSERT_EQ(exported.spec().shape.size(), 2U);
    EXPECT_EQ(exported.spec().shape[1], 4U);

    const auto values = exported.to_vector<float>();
    ASSERT_TRUE(values.has_value());
    const auto tracks = Kinesis::Vision::vision_tracks(analysis.assembly);
    ASSERT_FALSE(tracks.empty());
    EXPECT_EQ(std::bit_cast<uint32_t>((*values)[0]), tracks.size());
    for (size_t i = 0; i < tracks.size(); ++i) {
        EXPECT_FLOAT_EQ((*values)[4 + 8 * i], tracks[i].position.x) << i;
        EXPECT_FLOAT_EQ((*values)[5 + 8 * i], tracks[i].position.y) << i;
        EXPECT_FLOAT_EQ((*values)[6 + 8 * i], tracks[i].previous.x) << i;
        EXPECT_EQ(std::bit_cast<uint32_t>((*values)[10 + 8 * i]), tracks[i].id) << i;
    }
}

TEST_F(VisionAnalyzerTest, TheKeypointSummaryAndExportComeFromTheDeviceToo)
{
    constexpr uint32_t size = 256;
    const auto frame = wave_frame(size, 0.0F, 0.0F);
    ASSERT_TRUE(frame);

    auto exporting = feature_query();
    exporting.detect_features->peaks.export_keypoints = true;
    const Kinesis::AABB2D quadrant { .min = { 0.0F, 0.0F }, .max = { 0.5F, 0.5F } };

    for (const bool filtered : { false, true }) {
        KV::VisionAnalysisContext context;
        if (filtered)
            context.detect_features_bounds = quadrant;

        VisionAnalyzer host(analyzer_config(feature_query(), context));
        const auto on_host = host.analyze_vision(as_container(frame), 0);
        EXPECT_EQ(on_host.keypoint_export, nullptr);

        VisionAnalyzer device(analyzer_config(exporting, context));
        const auto on_device = device.analyze_vision(as_container(frame), 0);

        ASSERT_TRUE(on_host.detect_features.has_value());
        ASSERT_TRUE(on_device.detect_features.has_value());
        ASSERT_FALSE(Kinesis::Vision::vision_keypoints(on_host.assembly).empty()) << filtered;
        EXPECT_NEAR(on_device.detect_features->centroid.x, on_host.detect_features->centroid.x, 1.0e-4F);
        EXPECT_NEAR(on_device.detect_features->centroid.y, on_host.detect_features->centroid.y, 1.0e-4F);
        EXPECT_NEAR(on_device.detect_features->mean_response, on_host.detect_features->mean_response, 1.0e-4F);
        EXPECT_NEAR(on_device.detect_features->bounds.min.x, on_host.detect_features->bounds.min.x, 1.0e-5F);
        EXPECT_NEAR(on_device.detect_features->bounds.width(), on_host.detect_features->bounds.width(), 1.0e-5F);

        ASSERT_NE(on_device.keypoint_export, nullptr);
        EXPECT_EQ(on_device.keypoint_export->get_data().spec().name, "keypoint_export");
        const auto values = on_device.keypoint_export->get_data().to_vector<float>();
        ASSERT_TRUE(values.has_value());
        EXPECT_GE(std::bit_cast<uint32_t>((*values)[0]), Kinesis::Vision::vision_keypoints(on_device.assembly).size());
    }
}

TEST_F(VisionAnalyzerTest, DetectFeaturesBoundsKeepsOnlyKeypointsInsideThem)
{
    constexpr uint32_t size = 256;
    const Kinesis::AABB2D quadrant { .min = { 0.0F, 0.0F }, .max = { 0.5F, 0.5F } };

    const auto frame = wave_frame(size, 0.0F, 0.0F);
    ASSERT_TRUE(frame);

    VisionAnalyzer unfiltered(analyzer_config(feature_query()));
    const auto all = unfiltered.analyze_vision(as_container(frame), 0);
    ASSERT_TRUE(all.detect_features.has_value());
    ASSERT_FALSE(Kinesis::Vision::vision_keypoints(all.assembly).empty());

    const bool some_outside = std::ranges::any_of(Kinesis::Vision::vision_keypoints(all.assembly), [&](const auto& k) {
        return k.position.x > quadrant.min.x + quadrant.width() || k.position.y > quadrant.min.y + quadrant.height();
    });
    ASSERT_TRUE(some_outside);

    KV::VisionAnalysisContext context;
    context.detect_features_bounds = quadrant;

    VisionAnalyzer filtered(analyzer_config(feature_query(), context));
    const auto some = filtered.analyze_vision(as_container(frame), 0);
    ASSERT_TRUE(some.detect_features.has_value());
    ASSERT_FALSE(Kinesis::Vision::vision_keypoints(some.assembly).empty());

    for (const auto& k : Kinesis::Vision::vision_keypoints(some.assembly)) {
        EXPECT_GE(k.position.x, quadrant.min.x);
        EXPECT_LE(k.position.x, quadrant.min.x + quadrant.width());
        EXPECT_GE(k.position.y, quadrant.min.y);
        EXPECT_LE(k.position.y, quadrant.min.y + quadrant.height());
    }
    EXPECT_LT(Kinesis::Vision::vision_keypoints(some.assembly).size(), Kinesis::Vision::vision_keypoints(all.assembly).size());
}

TEST_F(VisionAnalyzerTest, NullImageGivesAnEmptyAnalysis)
{
    VisionAnalyzer analyzer(analyzer_config(feature_query()));
    const auto analysis = analyzer.analyze_vision(ImageHandle {});

    EXPECT_FALSE(analysis.detect_features.has_value());
    EXPECT_FALSE(analysis.layer.has_value());
}

TEST_F(VisionAnalyzerTest, AnalyzerHoldsANullHandleUntilItIsFilled)
{
    const auto frame = wave_frame(256, 0.0F, 0.0F);
    ASSERT_TRUE(frame);

    VisionAnalyzer analyzer(analyzer_config(feature_query()));

    ImageHandle held;
    EXPECT_FALSE(analyzer.analyze_vision(held).detect_features.has_value());

    held = frame;
    const auto analysis = analyzer.analyze_vision(held);
    ASSERT_TRUE(analysis.detect_features.has_value());
    EXPECT_FALSE(Kinesis::Vision::vision_keypoints(analysis.assembly).empty());
}

} // namespace MayaFlux::Test::Vision
