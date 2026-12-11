#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Kinesis/Vision/ConnectedComponents.hpp"
#include "MayaFlux/Kinesis/Vision/Contours.hpp"
#include "MayaFlux/Kinesis/Vision/Harris.hpp"
#include "MayaFlux/Kinesis/Vision/OpticalFlow.hpp"
#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/Kinesis/Vision/VisionExecutor.hpp"
#include "MayaFlux/Portal/Graphics/GraphicsUtils.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    namespace KV = MayaFlux::Kinesis::Vision;

    constexpr uint32_t k_side = 16;

    /** Two blobs on a 16 by 16 mask: 3 by 3 at (2, 2) and 4 by 2 at (9, 10). */
    std::vector<float> two_blobs()
    {
        std::vector<float> mask(k_side * k_side, 0.0F);
        const auto fill = [&](uint32_t x0, uint32_t y0, uint32_t w, uint32_t h) {
            for (uint32_t y = y0; y < y0 + h; ++y) {
                for (uint32_t x = x0; x < x0 + w; ++x) {
                    mask[y * k_side + x] = 1.0F;
                }
            }
        };
        fill(2, 2, 3, 3);
        fill(9, 10, 4, 2);
        return mask;
    }

    std::vector<float> as_rgba(const std::vector<float>& gray)
    {
        std::vector<float> rgba;
        rgba.reserve(gray.size() * 4);
        for (const float value : gray) {
            rgba.insert(rgba.end(), { value, value, value, 1.0F });
        }
        return rgba;
    }

    /** A bright square with its left edge at @p left, on a dark 48 by 48 frame. */
    std::vector<float> square_at(uint32_t left)
    {
        constexpr uint32_t side = 48;
        std::vector<float> gray(side * side, 0.1F);
        for (uint32_t y = 14; y < 30; ++y) {
            for (uint32_t x = left; x < left + 16; ++x) {
                gray[y * side + x] = 0.9F;
            }
        }
        return gray;
    }

} // namespace

TEST(VisionCpuAlgorithmTest, ComponentsKeepTheirBoxesAsRectanglesInNormalisedCoordinates)
{
    const auto mask = two_blobs();
    const auto cc = KV::connected_components(mask, k_side, k_side);

    ASSERT_EQ(cc.count, 2U);
    ASSERT_EQ(cc.boxes.size(), 2U);
    EXPECT_EQ(cc.boxes[0].min, glm::vec2(2.0F, 2.0F) / 16.0F);
    EXPECT_EQ(cc.boxes[0].max, glm::vec2(5.0F, 5.0F) / 16.0F);
    EXPECT_EQ(cc.boxes[1].min, glm::vec2(9.0F, 10.0F) / 16.0F);
    EXPECT_EQ(cc.boxes[1].max, glm::vec2(13.0F, 12.0F) / 16.0F);
}

TEST(VisionCpuAlgorithmTest, ContoursComeBackAsOneCurvesFrame)
{
    const auto mask = two_blobs();
    const auto lines = KV::find_contours(mask, k_side, k_side);

    EXPECT_EQ(lines.topology, Portal::Graphics::PrimitiveTopology::LINE_STRIP);
    ASSERT_EQ(lines.vertex_counts_per_curve.size(), 2U);
    EXPECT_EQ(std::accumulate(lines.vertex_counts_per_curve.begin(), lines.vertex_counts_per_curve.end(), 0),
        static_cast<int32_t>(lines.vertices.size()));

    const auto contours = KV::contours_of(lines);
    ASSERT_EQ(contours.size(), 2U);
    EXPECT_GE(contours[0].points.size(), 3U);
    EXPECT_GT(contours[0].area, 0.0F);
    EXPECT_GT(contours[0].perimeter, 0.0F);
    EXPECT_EQ(contours[0].parent_label, KV::Contour::no_parent);
    EXPECT_EQ(contours[0].label_id + contours[1].label_id, 3U);
}

TEST(VisionCpuAlgorithmTest, AHoleHasNoLabelOfItsOwnAndNamesTheComponentAroundIt)
{
    std::vector<float> ring(k_side * k_side, 0.0F);
    for (uint32_t y = 3; y < 12; ++y) {
        for (uint32_t x = 3; x < 12; ++x) {
            ring[y * k_side + x] = (x >= 6 && x < 9 && y >= 6 && y < 9) ? 0.0F : 1.0F;
        }
    }
    const auto contours = KV::contours_of(KV::find_contours(ring, k_side, k_side));

    ASSERT_EQ(contours.size(), 2U);
    const auto outer = std::ranges::find_if(contours, [](const auto& c) { return c.parent_label == KV::Contour::no_parent; });
    const auto hole = std::ranges::find_if(contours, [](const auto& c) { return c.parent_label != KV::Contour::no_parent; });
    ASSERT_NE(outer, contours.end());
    ASSERT_NE(hole, contours.end());
    EXPECT_EQ(outer->label_id, 1U);
    EXPECT_EQ(hole->label_id, 0U);
    EXPECT_EQ(hole->parent_label, 1U);
}

TEST(VisionCpuAlgorithmTest, TheComponentsOverloadAndTheMaskOverloadAgreeAndALimitKeepsTheLargest)
{
    const auto mask = two_blobs();
    const auto cc = KV::connected_components(mask, k_side, k_side);

    const auto from_mask = KV::find_contours(mask, k_side, k_side);
    const auto from_components = KV::find_contours(cc, k_side, k_side);
    EXPECT_EQ(from_mask.vertex_counts_per_curve, from_components.vertex_counts_per_curve);

    const auto largest = KV::contours_of(KV::find_contours(cc, k_side, k_side, 0.0F, 1));
    const auto all = KV::contours_of(from_components);
    ASSERT_EQ(largest.size(), 1U);
    EXPECT_FLOAT_EQ(largest[0].area, std::max(all[0].area, all[1].area));
}

TEST(VisionCpuAlgorithmTest, NothingToTraceAnswersAnEmptyFrameNotAnError)
{
    const std::vector<float> blank(k_side * k_side, 0.0F);
    EXPECT_TRUE(KV::find_contours(blank, k_side, k_side).vertices.empty());
    EXPECT_TRUE(KV::find_contours(blank, 0, 0).vertices.empty());
    EXPECT_TRUE(KV::find_contours(KV::ComponentResult {}, k_side, k_side).vertex_counts_per_curve.empty());
}

TEST(VisionCpuAlgorithmTest, PeaksComeBackAsPointsStrongestFirstWithTheResponseOnTheVertex)
{
    std::vector<float> response(k_side * k_side, 0.0F);
    response[4 * k_side + 4] = 0.9F;
    response[4 * k_side + 5] = 0.3F;
    response[10 * k_side + 10] = 0.5F;
    response[12 * k_side + 2] = 0.05F;

    const auto points = KV::extract_peaks(response, k_side, k_side, 0.1F, 2);

    EXPECT_EQ(points.topology, Portal::Graphics::PrimitiveTopology::POINT_LIST);
    const auto keypoints = KV::keypoints_of(points);
    ASSERT_EQ(keypoints.size(), 2U);
    EXPECT_FLOAT_EQ(keypoints[0].response, 0.9F);
    EXPECT_EQ(keypoints[0].position, glm::vec2(4.5F, 4.5F) / 16.0F);
    EXPECT_FLOAT_EQ(keypoints[1].response, 0.5F);
    EXPECT_EQ(keypoints[1].position, glm::vec2(10.5F, 10.5F) / 16.0F);
}

TEST(VisionCpuAlgorithmTest, TrackedPointsComeBackWhereTheyWentAndWhereTheyWere)
{
    constexpr uint32_t side = 48;
    const auto before = square_at(12);
    const auto after = square_at(13);
    const std::vector<glm::vec2> corners { { 12.5F / side, 14.5F / side }, { 27.5F / side, 29.5F / side } };

    const auto points = KV::track_keypoints(before, after, side, side, corners);
    const auto tracks = KV::tracks_of(points);

    ASSERT_EQ(tracks.size(), corners.size());
    for (size_t i = 0; i < tracks.size(); ++i) {
        EXPECT_EQ(tracks[i].previous, corners[i]) << i;
        EXPECT_TRUE(tracks[i].tracked) << i;
        EXPECT_NEAR(tracks[i].position.x - corners[i].x, 1.0F / side, 0.6F / side) << i;
        EXPECT_NEAR(tracks[i].position.y - corners[i].y, 0.0F, 0.6F / side) << i;
    }
    EXPECT_TRUE(KV::tracks_of(KV::track_keypoints(before, after, side, side, {})).empty());
}

TEST(VisionCpuAlgorithmTest, TheExecutorLeavesComponentBoxesAndAnAssemblyOfContours)
{
    KV::VisionExecutor executor;
    const auto frame = as_rgba(two_blobs());

    const auto components = executor.run(KV::VisionSequence::Builder {}.rgba_to_gray().threshold({ .value = 0.5F }).connected_components().build(), frame, k_side, k_side);
    ASSERT_EQ(components.component_boxes.size(), 2U);
    EXPECT_EQ(components.component_boxes[0].min, glm::vec2(2.0F, 2.0F) / 16.0F);

    const auto traced = executor.run(KV::VisionSequence::Builder {}.rgba_to_gray().threshold({ .value = 0.5F }).connected_components().find_contours().build(), frame, k_side, k_side);
    const auto* found = std::get_if<std::shared_ptr<Kakshya::MeshAssemblyContainer>>(&traced.structured);
    ASSERT_NE(found, nullptr);
    EXPECT_TRUE(KV::has_vision_source(*found, "contours"));
    EXPECT_EQ(KV::vision_contours(*found).size(), 2U);
    EXPECT_EQ(traced.component_boxes.size(), 2U);
}

TEST(VisionCpuAlgorithmTest, TheExecutorTracksPeaksOfOneFrameIntoTheNext)
{
    constexpr uint32_t side = 48;
    KV::VisionExecutor executor;
    const auto sequence = KV::VisionSequence::Builder {}
                              .rgba_to_gray()
                              .harris_response()
                              .extract_peaks({ .threshold = 0.05F, .nms_radius = 3 })
                              .track_keypoints({ .error_threshold = 0.5F })
                              .build();

    const auto first = executor.run(sequence, as_rgba(square_at(12)), side, side);
    const auto* start = std::get_if<std::shared_ptr<Kakshya::MeshAssemblyContainer>>(&first.structured);
    ASSERT_NE(start, nullptr);
    EXPECT_TRUE(KV::has_vision_source(*start, "tracks"));
    EXPECT_TRUE(KV::vision_tracks(*start).empty());

    const auto second = executor.run(sequence, as_rgba(square_at(13)), side, side);
    const auto* moved = std::get_if<std::shared_ptr<Kakshya::MeshAssemblyContainer>>(&second.structured);
    ASSERT_NE(moved, nullptr);
    const auto tracks = KV::vision_tracks(*moved);
    ASSERT_FALSE(tracks.empty());
    size_t followed = 0;
    for (const auto& track : tracks) {
        if (!track.tracked) {
            continue;
        }
        ++followed;
        EXPECT_NEAR(track.position.x - track.previous.x, 1.0F / side, 0.7F / side);
    }
    EXPECT_GT(followed, 0U);
}

} // namespace MayaFlux::Test
