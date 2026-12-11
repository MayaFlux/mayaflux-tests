#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Yantra/Analyzers/VisionAssembly.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    namespace KV = MayaFlux::Kinesis::Vision;
    using Assembly = std::shared_ptr<Kakshya::MeshAssemblyContainer>;

    KV::Contour traced(std::vector<glm::vec2> points, uint32_t label, uint32_t parent = KV::Contour::no_parent)
    {
        return { .points = std::move(points), .area = static_cast<float>(label), .perimeter = 2.0F, .parent_label = parent, .label_id = label };
    }

    KV::Pose person(uint32_t id, std::initializer_list<size_t> visible)
    {
        KV::Pose pose { .id = id, .box = { .x = 0.1F, .y = 0.2F, .w = 0.3F, .h = 0.4F } };
        for (size_t joint = 0; joint < KV::joint_count; ++joint) {
            pose.joints[joint] = { .position = { 0.01F * static_cast<float>(joint), 0.5F }, .confidence = 0.2F, .visible = false };
        }
        for (const size_t joint : visible) {
            pose.joints[joint].visible = true;
        }
        return pose;
    }

    size_t bone_vertices(const Assembly& assembly)
    {
        size_t count = 0;
        for (const auto& source : assembly->get_data().sources) {
            if (source.name == "bones") {
                count += std::get<Kakshya::SpatialData>(source.geometry).vertices.size();
            }
        }
        return count;
    }

}

TEST(VisionAssemblyTest, ContoursTooShortToCloseDoNotShiftTheOnesAfterThem)
{
    const auto assembly = Yantra::make_vision_assembly();
    const std::vector<KV::Contour> contours {
        traced({}, 1),
        traced({ { 0.5F, 0.5F } }, 2),
        traced({ { 0.1F, 0.1F }, { 0.2F, 0.1F }, { 0.2F, 0.2F } }, 0, 2),
    };
    Yantra::add_vision_elements(*assembly, {}, contours);

    const auto read = Yantra::vision_contours(assembly);
    ASSERT_EQ(read.size(), 3U);
    EXPECT_TRUE(read[0].points.empty());
    ASSERT_EQ(read[1].points.size(), 1U);
    ASSERT_EQ(read[2].points.size(), 3U);
    EXPECT_EQ(read[2].points[0], glm::vec2(0.1F, 0.1F));
    EXPECT_EQ(read[2].points[2], glm::vec2(0.2F, 0.2F));
    EXPECT_EQ(read[0].parent_label, KV::Contour::no_parent);
    EXPECT_EQ(read[2].parent_label, 2U);
    EXPECT_EQ(read[2].label_id, 0U);
}

TEST(VisionAssemblyTest, ContoursSurviveWhenThereAreNoBoxes)
{
    const auto assembly = Yantra::make_vision_assembly();
    Yantra::add_vision_elements(*assembly, {}, std::vector { traced({ { 0.0F, 0.0F }, { 1.0F, 1.0F } }, 1) });

    EXPECT_TRUE(Yantra::vision_boxes(assembly).empty());
    EXPECT_EQ(Yantra::vision_contours(assembly).size(), 1U);
}

TEST(VisionAssemblyTest, BoxesKeepTheirOrderAndAreNumberedFromOne)
{
    const auto assembly = Yantra::make_vision_assembly();
    const std::vector<KV::BoundingBox> boxes {
        { .x = 0.5F, .y = 0.25F, .w = 0.25F, .h = 0.5F },
        { .x = 0.0F, .y = 0.0F, .w = 0.0F, .h = 0.0F },
        { .x = 0.125F, .y = 0.75F, .w = 0.5F, .h = 0.25F },
    };
    Yantra::add_vision_elements(*assembly, boxes, {});

    const auto read = Yantra::vision_boxes(assembly);
    ASSERT_EQ(read.size(), boxes.size());
    for (size_t i = 0; i < boxes.size(); ++i) {
        EXPECT_FLOAT_EQ(read[i].x, boxes[i].x) << i;
        EXPECT_FLOAT_EQ(read[i].y, boxes[i].y) << i;
        EXPECT_FLOAT_EQ(read[i].w, boxes[i].w) << i;
        EXPECT_FLOAT_EQ(read[i].h, boxes[i].h) << i;
        EXPECT_EQ(read[i].label_id, i + 1) << i;
    }
}

TEST(VisionAssemblyTest, BoxValuesAreGivenOnlyUnderTheirNameAndType)
{
    const auto assembly = Yantra::make_vision_assembly();
    Yantra::add_vision_elements(*assembly, std::vector<KV::BoundingBox> { { .w = 1.0F, .h = 1.0F } }, {},
        { { .name = "class_id", .scope = Kakshya::SpatialScope::Uniform, .values = std::vector<uint32_t> { 7 } } });

    EXPECT_EQ(Yantra::vision_box_values<uint32_t>(assembly, "class_id"), std::vector<uint32_t> { 7 });
    EXPECT_TRUE(Yantra::vision_box_values<float>(assembly, "class_id").empty());
    EXPECT_TRUE(Yantra::vision_box_values<float>(assembly, "compactness").empty());
}

TEST(VisionAssemblyTest, ATrackKeepsWhereItWasAndWhetherItWasLost)
{
    const auto assembly = Yantra::make_vision_assembly();
    Yantra::add_vision_tracks(*assembly,
        std::vector<KV::TrackResult> {
            { .position = { 0.5F, 0.25F }, .error = 0.75F, .tracked = false, .previous = { 0.25F, 0.75F }, .id = 41, .age = 9 },
        });

    const auto read = Yantra::vision_tracks(assembly);
    ASSERT_EQ(read.size(), 1U);
    EXPECT_FLOAT_EQ(read[0].previous.x, 0.25F);
    EXPECT_FLOAT_EQ(read[0].previous.y, 0.75F);
    EXPECT_FALSE(read[0].tracked);
    EXPECT_FLOAT_EQ(read[0].error, 0.75F);
    EXPECT_EQ(read[0].id, 41U);
    EXPECT_EQ(read[0].age, 9U);
}

TEST(VisionAssemblyTest, ABoneNeedsBothItsEndsAndHiddenJointsAreStillHeld)
{
    const auto assembly = Yantra::make_vision_assembly();
    Yantra::add_vision_poses(*assembly, std::vector { person(3, { 5, 7 }), person(8, {}) });

    EXPECT_EQ(bone_vertices(assembly), 2U);

    const auto read = Yantra::vision_poses(assembly);
    ASSERT_EQ(read.size(), 2U);
    EXPECT_EQ(read[0].id, 3U);
    EXPECT_EQ(read[1].id, 8U);
    EXPECT_FLOAT_EQ(read[0].box.h, 0.4F);
    EXPECT_TRUE(read[0].joints[5].visible);
    EXPECT_FALSE(read[0].joints[6].visible);
    EXPECT_FLOAT_EQ(read[0].joints[6].position.x, 0.06F);
    EXPECT_FLOAT_EQ(read[0].joints[6].confidence, 0.2F);
}

TEST(VisionAssemblyTest, DroppingThePeopleKeepsTheRestAndLeavesTheOriginalAlone)
{
    const auto assembly = Yantra::make_vision_assembly();
    Yantra::add_vision_keypoints(*assembly, std::vector<KV::Keypoint> { { .position = { 0.5F, 0.5F }, .response = 3.0F } });
    Yantra::add_vision_poses(*assembly, std::vector { person(1, { 0 }) });

    const auto stripped = Yantra::without_vision_poses(assembly);
    ASSERT_NE(stripped, assembly);
    EXPECT_TRUE(Yantra::vision_poses(stripped).empty());
    ASSERT_EQ(Yantra::vision_keypoints(stripped).size(), 1U);
    EXPECT_FLOAT_EQ(Yantra::vision_keypoints(stripped)[0].response, 3.0F);
    EXPECT_EQ(Yantra::vision_poses(assembly).size(), 1U);

    Yantra::add_vision_poses(*stripped, std::vector { person(2, { 0 }) });
    ASSERT_EQ(Yantra::vision_poses(stripped).size(), 1U);
    EXPECT_EQ(Yantra::vision_poses(stripped)[0].id, 2U);
}

TEST(VisionAssemblyTest, ACopyWithoutPeopleIsStillItsOwn)
{
    const auto assembly = Yantra::make_vision_assembly();
    const auto copy = Yantra::without_vision_poses(assembly);
    ASSERT_NE(copy, assembly);

    Yantra::add_vision_poses(*copy, std::vector { person(1, {}) });
    EXPECT_TRUE(Yantra::vision_poses(assembly).empty());
}

TEST(VisionAssemblyTest, EveryRowLandsOnTheFrameThroughTheRootTransform)
{
    const auto assembly = Yantra::make_vision_assembly();
    Yantra::add_vision_keypoints(*assembly, {});
    Yantra::add_vision_poses(*assembly, std::vector { person(1, { 0, 1 }) });

    const auto world = assembly->world_transforms();
    ASSERT_GT(world.size(), 3U);
    for (const auto& placement : world) {
        EXPECT_EQ(glm::vec2(placement * glm::vec4(0.0F, 0.0F, 0.0F, 1.0F)), glm::vec2(-1.0F, 1.0F));
        EXPECT_EQ(glm::vec2(placement * glm::vec4(1.0F, 1.0F, 0.0F, 1.0F)), glm::vec2(1.0F, -1.0F));
    }
}

TEST(VisionAssemblyTest, ANullAssemblyReadsAsEmpty)
{
    const Assembly none;
    EXPECT_TRUE(Yantra::vision_boxes(none).empty());
    EXPECT_TRUE(Yantra::vision_contours(none).empty());
    EXPECT_TRUE(Yantra::vision_keypoints(none).empty());
    EXPECT_TRUE(Yantra::vision_tracks(none).empty());
    EXPECT_TRUE(Yantra::vision_poses(none).empty());
    EXPECT_TRUE(Yantra::vision_box_values<float>(none, "compactness").empty());
    EXPECT_NE(Yantra::without_vision_poses(none), nullptr);
}

} // namespace MayaFlux::Test
