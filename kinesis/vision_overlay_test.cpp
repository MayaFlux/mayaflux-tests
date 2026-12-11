#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Kakshya/NDData/SpatialData.hpp"
#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/Kinesis/Vision/VisionOverlay.hpp"
#include "MayaFlux/Portal/Graphics/GraphicsUtils.hpp"
#include "../support/pose_test_support.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    namespace KV = MayaFlux::Kinesis::Vision;

    constexpr glm::vec4 k_yellow { 1.0F, 1.0F, 0.0F, 1.0F };
    constexpr glm::vec4 k_cyan { 0.0F, 1.0F, 1.0F, 1.0F };
    constexpr glm::vec4 k_green { 0.0F, 1.0F, 0.0F, 1.0F };
    constexpr glm::vec4 k_red { 1.0F, 0.0F, 0.0F, 1.0F };
    constexpr glm::vec4 k_magenta { 1.0F, 0.0F, 1.0F, 1.0F };
    constexpr glm::vec4 k_white { 1.0F, 1.0F, 1.0F, 1.0F };
    constexpr glm::vec4 k_orange { 1.0F, 0.5F, 0.0F, 1.0F };

    KV::VisionAnalysis analysis_of(const std::function<void(Kakshya::MeshAssemblyContainer&)>& fill)
    {
        KV::VisionAnalysis analysis;
        analysis.assembly = KV::make_vision_assembly();
        fill(*analysis.assembly);
        return analysis;
    }

    size_t segments_of(const Kakshya::SpatialData& lines)
    {
        return lines.vertices.size() / 2;
    }

    size_t segments_in(const Kakshya::SpatialData& lines, const glm::vec4& color)
    {
        size_t count = 0;
        for (size_t i = 0; i + 1 < lines.vertices.size(); i += 2) {
            count += lines.vertices[i].color == color && lines.vertices[i + 1].color == color ? 1U : 0U;
        }
        return count;
    }

    constexpr glm::uvec2 k_frame { 100, 50 };

} // namespace

TEST(VisionOverlayTest, AFrameThatFoundNothingHasNoSegmentsAndANullAssemblyIsTheSame)
{
    for (const auto& analysis : { analysis_of([](auto&) { }), KV::VisionAnalysis {} }) {
        const auto lines = KV::vision_overlay(analysis, k_frame);
        ASSERT_TRUE(lines);
        EXPECT_EQ(lines->topology, Portal::Graphics::PrimitiveTopology::LINE_LIST);
        EXPECT_TRUE(lines->vertices.empty());
        EXPECT_TRUE(lines->vertex_counts_per_curve.empty());
    }
}

TEST(VisionOverlayTest, EverySegmentIsTwoVerticesOfOneCurveWithItsColourListed)
{
    const auto analysis = analysis_of([](auto& assembly) {
        const std::vector<Kinesis::AABB2D> boxes { { .min = { 0.1F, 0.2F }, .max = { 0.5F, 0.6F } } };
        KV::add_vision_boxes(assembly, boxes);
    });
    const auto lines = KV::vision_overlay(analysis, k_frame);

    ASSERT_EQ(lines->vertices.size(), 8U);
    EXPECT_EQ(lines->vertex_counts_per_curve, std::vector<int32_t>(4, 2));
    ASSERT_EQ(lines->layout.attributes.size(), 1U);
    EXPECT_EQ(lines->layout.attributes[0].offset_in_vertex, offsetof(Kakshya::Vertex, color));
}

TEST(VisionOverlayTest, ABoxIsItsFourEdgesInImageCoordinates)
{
    const auto analysis = analysis_of([](auto& assembly) {
        const std::vector<Kinesis::AABB2D> boxes { { .min = { 0.1F, 0.2F }, .max = { 0.5F, 0.6F } } };
        KV::add_vision_boxes(assembly, boxes);
    });
    const auto lines = KV::vision_overlay(analysis, k_frame);

    ASSERT_EQ(segments_of(*lines), 4U);
    EXPECT_EQ(segments_in(*lines, k_yellow), 4U);
    glm::vec3 low { 1.0F };
    glm::vec3 high { 0.0F };
    for (const auto& vertex : lines->vertices) {
        low = glm::min(low, vertex.position);
        high = glm::max(high, vertex.position);
    }
    EXPECT_EQ(glm::vec2(low), glm::vec2(0.1F, 0.2F));
    EXPECT_EQ(glm::vec2(high), glm::vec2(0.5F, 0.6F));
}

TEST(VisionOverlayTest, AContourIsClosedBackOnItsFirstPoint)
{
    const auto analysis = analysis_of([](auto& assembly) {
        const std::vector<KV::Contour> contours { { .points = { { 0.1F, 0.1F }, { 0.4F, 0.1F }, { 0.4F, 0.4F } }, .area = 0.1F, .perimeter = 3.0F, .label_id = 1 } };
        KV::add_vision_contours(assembly, contours);
    });
    const auto lines = KV::vision_overlay(analysis, k_frame);

    ASSERT_EQ(segments_of(*lines), 3U);
    EXPECT_EQ(segments_in(*lines, k_cyan), 3U);
    EXPECT_EQ(glm::vec2(lines->vertices[4].position), glm::vec2(0.4F, 0.4F));
    EXPECT_EQ(glm::vec2(lines->vertices[5].position), glm::vec2(0.1F, 0.1F));
}

TEST(VisionOverlayTest, ATrackIsAnArrowAndACrossInTheColourOfWhetherItIsFollowed)
{
    auto analysis = analysis_of([](auto& assembly) {
        const std::vector<KV::TrackResult> tracks {
            { .position = { 0.5F, 0.5F }, .error = 0.0F, .tracked = true, .previous = { 0.4F, 0.5F }, .id = 1 },
            { .position = { 0.2F, 0.2F }, .error = 1.0F, .tracked = false, .previous = { 0.2F, 0.2F }, .id = 2 },
        };
        KV::add_vision_tracks(assembly, tracks);
    });
    auto lines = KV::vision_overlay(analysis, k_frame);

    EXPECT_EQ(segments_in(*lines, k_green), 3U);
    EXPECT_EQ(segments_in(*lines, k_red), 3U);
    EXPECT_EQ(segments_of(*lines), 6U);

    analysis.track_objects = KV::TrackObjectsAnalysis { .centroid = { 0.3F, 0.3F }, .bounds = { .min = { 0.1F, 0.1F }, .max = { 0.1F + 0.5F, 0.1F + 0.5F } } };
    lines = KV::vision_overlay(analysis, k_frame);
    EXPECT_EQ(segments_in(*lines, k_white), 6U);
}

TEST(VisionOverlayTest, ASummaryWithoutItsResultsDrawsNothing)
{
    KV::VisionAnalysis analysis;
    analysis.track_objects = KV::TrackObjectsAnalysis {};
    analysis.detect_features = KV::DetectFeaturesAnalysis {};
    EXPECT_TRUE(KV::vision_overlay(analysis, k_frame)->vertices.empty());
}

TEST(VisionOverlayTest, AKeypointIsACrossThreePixelsEachWay)
{
    auto analysis = analysis_of([](auto& assembly) {
        KV::add_vision_keypoints(assembly, std::vector<KV::Keypoint> { { .position = { 0.5F, 0.5F }, .response = 1.0F } });
    });
    auto lines = KV::vision_overlay(analysis, k_frame);

    ASSERT_EQ(segments_of(*lines), 2U);
    EXPECT_EQ(segments_in(*lines, k_magenta), 2U);
    EXPECT_FLOAT_EQ(lines->vertices[0].position.x, 0.5F - 3.0F / 100.0F);
    EXPECT_FLOAT_EQ(lines->vertices[1].position.x, 0.5F + 3.0F / 100.0F);
    EXPECT_FLOAT_EQ(lines->vertices[2].position.y, 0.5F - 3.0F / 50.0F);

    analysis.detect_features = KV::DetectFeaturesAnalysis { .bounds = { .min = { 0.1F, 0.1F }, .max = { 0.1F + 0.2F, 0.1F + 0.2F } } };
    lines = KV::vision_overlay(analysis, k_frame);
    EXPECT_EQ(segments_in(*lines, k_white), 4U);
}

TEST(VisionOverlayTest, OnlyVisibleJointsAndTheBonesBetweenThemAreDrawn)
{
    const auto analysis = analysis_of([](auto& assembly) {
        People::Pose pose { .id = 1 };
        for (size_t joint = 0; joint < KV::joint_count; ++joint) {
            pose.joints[joint] = { .position = { 0.05F * static_cast<float>(joint), 0.5F }, .confidence = 0.9F, .visible = false };
        }
        pose.joints[5].visible = true;
        pose.joints[6].visible = true;
        KV::add_vision_poses(assembly, People::people_of({ pose }));
    });
    const auto lines = KV::vision_overlay(analysis, k_frame);

    EXPECT_EQ(segments_in(*lines, k_orange), 1U + 2U * 2U);
    EXPECT_EQ(segments_of(*lines), 5U);
}

TEST(VisionOverlayTest, TheColoursAreTheCallersToChange)
{
    const auto analysis = analysis_of([](auto& assembly) {
        const std::vector<Kinesis::AABB2D> boxes { { .min = { 0.1F, 0.2F }, .max = { 0.5F, 0.6F } } };
        KV::add_vision_boxes(assembly, boxes);
        KV::add_vision_keypoints(assembly, std::vector<KV::Keypoint> { { .position = { 0.5F, 0.5F }, .response = 1.0F } });
    });
    const glm::vec4 blue { 0.0F, 0.0F, 1.0F, 0.5F };
    const auto lines = KV::vision_overlay(analysis, k_frame, { .boxes = blue });

    EXPECT_EQ(segments_in(*lines, blue), 4U);
    EXPECT_EQ(segments_in(*lines, k_magenta), 2U);
    EXPECT_EQ(segments_in(*lines, k_yellow), 0U);
}

TEST(VisionOverlayTest, AFrameWithNoPixelsDoesNotDivideByZero)
{
    const auto analysis = analysis_of([](auto& assembly) {
        KV::add_vision_keypoints(assembly, std::vector<KV::Keypoint> { { .position = { 0.5F, 0.5F }, .response = 1.0F } });
    });
    const auto lines = KV::vision_overlay(analysis, { 0, 0 });
    for (const auto& vertex : lines->vertices) {
        EXPECT_TRUE(std::isfinite(vertex.position.x));
        EXPECT_TRUE(std::isfinite(vertex.position.y));
    }
}

TEST(VisionOverlayTest, AWholeBodyHandIsJoinedAsWellAsCrossed)
{
    People::Pose pose { .id = 1 };
    pose.joints.resize(MayaFlux::Kinesis::Vision::wholebody_joint_count);
    pose.joints[91] = { .position = { 0.2F, 0.2F }, .confidence = 0.9F, .visible = true };
    pose.joints[92] = { .position = { 0.4F, 0.4F }, .confidence = 0.9F, .visible = true };

    KV::VisionAnalysis analysis;
    analysis.assembly = KV::make_vision_assembly();
    KV::add_vision_poses(*analysis.assembly, People::people_of({ pose }));

    const auto lines = KV::vision_overlay(analysis, { 100, 100 });
    ASSERT_EQ(lines->vertices.size(), 10U);
    EXPECT_FLOAT_EQ(lines->vertices[0].position.x, 0.2F);
    EXPECT_FLOAT_EQ(lines->vertices[1].position.x, 0.4F);
}

} // namespace MayaFlux::Test
