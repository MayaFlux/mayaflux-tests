#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Kakshya/Semantic/MeshAssemblyAccess.hpp"
#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "../../support/pose_test_support.hpp"
#include "../../support/vision_test_support.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    namespace KV = MayaFlux::Kinesis::Vision;
    using Assembly = std::shared_ptr<Kakshya::MeshAssemblyContainer>;

    KV::Contour traced(std::vector<glm::vec2> points, uint32_t label, uint32_t parent = KV::Contour::no_parent)
    {
        return { .points = std::move(points), .area = static_cast<float>(label), .perimeter = 2.0F, .parent_label = parent, .label_id = label };
    }

    People::Pose person(uint32_t id, std::initializer_list<size_t> visible)
    {
        People::Pose pose { .id = id, .box = { .min = { 0.1F, 0.2F }, .max = { 0.1F + 0.3F, 0.2F + 0.4F } } };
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
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    const std::vector<KV::Contour> contours {
        traced({}, 1),
        traced({ { 0.5F, 0.5F } }, 2),
        traced({ { 0.1F, 0.1F }, { 0.2F, 0.1F }, { 0.2F, 0.2F } }, 0, 2),
    };
    MayaFlux::Test::Vision::add_elements(*assembly, {}, contours);

    const auto read = Kinesis::Vision::vision_contours(assembly);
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
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    MayaFlux::Test::Vision::add_elements(*assembly, {}, std::vector { traced({ { 0.0F, 0.0F }, { 1.0F, 1.0F } }, 1) });

    EXPECT_TRUE(Kinesis::Vision::vision_boxes(assembly).empty());
    EXPECT_EQ(Kinesis::Vision::vision_contours(assembly).size(), 1U);
}

TEST(VisionAssemblyTest, BoxesKeepTheirOrder)
{
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    const std::vector<Kinesis::AABB2D> boxes {
        { .min = { 0.5F, 0.25F }, .max = { 0.5F + 0.25F, 0.25F + 0.5F } },
        { .min = { 0.0F, 0.0F }, .max = { 0.0F, 0.0F } },
        { .min = { 0.125F, 0.75F }, .max = { 0.125F + 0.5F, 0.75F + 0.25F } },
    };
    MayaFlux::Test::Vision::add_elements(*assembly, boxes, {});

    const auto read = Kinesis::Vision::vision_boxes(assembly);
    ASSERT_EQ(read.size(), boxes.size());
    for (size_t i = 0; i < boxes.size(); ++i) {
        EXPECT_FLOAT_EQ(read[i].min.x, boxes[i].min.x) << i;
        EXPECT_FLOAT_EQ(read[i].min.y, boxes[i].min.y) << i;
        EXPECT_FLOAT_EQ(read[i].width(), boxes[i].width()) << i;
        EXPECT_FLOAT_EQ(read[i].height(), boxes[i].height()) << i;
    }
}

TEST(VisionAssemblyTest, BoxValuesAreGivenOnlyUnderTheirNameAndType)
{
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    MayaFlux::Test::Vision::add_elements(*assembly, std::vector<Kinesis::AABB2D> { { .min = { 0.0F, 0.0F }, .max = { 1.0F, 1.0F } } }, {},
        { { .name = "class_id", .scope = Kakshya::SpatialScope::Uniform, .values = std::vector<uint32_t> { 7 } } });

    EXPECT_EQ(Kinesis::Vision::vision_box_values<uint32_t>(assembly, "class_id"), std::vector<uint32_t> { 7 });
    EXPECT_TRUE(Kinesis::Vision::vision_box_values<float>(assembly, "class_id").empty());
    EXPECT_TRUE(Kinesis::Vision::vision_box_values<float>(assembly, "compactness").empty());
}

TEST(VisionAssemblyTest, ATrackKeepsWhereItWasAndWhetherItWasLost)
{
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    Kinesis::Vision::add_vision_tracks(*assembly,
        std::vector<KV::TrackResult> {
            { .position = { 0.5F, 0.25F }, .error = 0.75F, .tracked = false, .previous = { 0.25F, 0.75F }, .id = 41, .age = 9 },
        });

    const auto read = Kinesis::Vision::vision_tracks(assembly);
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
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    Kinesis::Vision::add_vision_poses(*assembly, People::people_of({ person(3, { 5, 7 }), person(8, {}) }));

    EXPECT_EQ(bone_vertices(assembly), 2U);

    const auto read = People::poses_in(assembly);
    ASSERT_EQ(read.size(), 2U);
    EXPECT_EQ(read[0].id, 3U);
    EXPECT_EQ(read[1].id, 8U);
    EXPECT_FLOAT_EQ(read[0].box.height(), 0.4F);
    EXPECT_TRUE(read[0].joints[5].visible);
    EXPECT_FALSE(read[0].joints[6].visible);
    EXPECT_FLOAT_EQ(read[0].joints[6].position.x, 0.06F);
    EXPECT_FLOAT_EQ(read[0].joints[6].confidence, 0.2F);
}

TEST(VisionAssemblyTest, DroppingThePeopleKeepsTheRestAndLeavesTheOriginalAlone)
{
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    Kinesis::Vision::add_vision_keypoints(*assembly, std::vector<KV::Keypoint> { { .position = { 0.5F, 0.5F }, .response = 3.0F } });
    Kinesis::Vision::add_vision_poses(*assembly, People::people_of({ person(1, { 0 }) }));

    const auto stripped = Kinesis::Vision::without_vision_poses(assembly);
    ASSERT_NE(stripped, assembly);
    EXPECT_TRUE(Kinesis::Vision::vision_poses(stripped).empty());
    ASSERT_EQ(Kinesis::Vision::vision_keypoints(stripped).size(), 1U);
    EXPECT_FLOAT_EQ(Kinesis::Vision::vision_keypoints(stripped)[0].response, 3.0F);
    EXPECT_EQ(Kinesis::Vision::vision_poses(assembly).size(), 1U);

    Kinesis::Vision::add_vision_poses(*stripped, People::people_of({ person(2, { 0 }) }));
    ASSERT_EQ(Kinesis::Vision::vision_poses(stripped).size(), 1U);
    EXPECT_EQ(People::poses_in(stripped)[0].id, 2U);
}

TEST(VisionAssemblyTest, ACopyWithoutPeopleIsStillItsOwn)
{
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    const auto copy = Kinesis::Vision::without_vision_poses(assembly);
    ASSERT_NE(copy, assembly);

    Kinesis::Vision::add_vision_poses(*copy, People::people_of({ person(1, {}) }));
    EXPECT_TRUE(Kinesis::Vision::vision_poses(assembly).empty());
}

TEST(VisionAssemblyTest, EveryRowThatShowsSomethingLandsOnTheFrameThroughTheRootTransform)
{
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    Kinesis::Vision::add_vision_keypoints(*assembly, {});
    Kinesis::Vision::add_vision_poses(*assembly, People::people_of({ person(1, { 0, 1 }) }));

    const auto world = assembly->world_transforms();
    size_t shown = 0;
    for (size_t row = 0; row < world.size(); ++row) {
        const auto placement = assembly->placement(row);
        ASSERT_TRUE(placement);
        if (!placement->source) {
            continue;
        }
        ++shown;
        EXPECT_EQ(glm::vec2(world[row] * glm::vec4(0.0F, 0.0F, 0.0F, 1.0F)), glm::vec2(-1.0F, 1.0F)) << row;
        EXPECT_EQ(glm::vec2(world[row] * glm::vec4(1.0F, 1.0F, 0.0F, 1.0F)), glm::vec2(1.0F, -1.0F)) << row;
    }
    EXPECT_EQ(shown, 3U);
}

TEST(VisionAssemblyTest, ASourceThatRanAndFoundNothingIsNotAbsent)
{
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    EXPECT_FALSE(Kinesis::Vision::has_vision_source(assembly, "tracks"));

    Kinesis::Vision::add_vision_tracks(*assembly, {});
    EXPECT_TRUE(Kinesis::Vision::has_vision_source(assembly, "tracks"));
    EXPECT_TRUE(Kinesis::Vision::vision_tracks(assembly).empty());
    EXPECT_FALSE(Kinesis::Vision::has_vision_source(assembly, "keypoints"));
    EXPECT_FALSE(Kinesis::Vision::has_vision_source(Assembly {}, "tracks"));
}

TEST(VisionAssemblyTest, BoxesComeBackAsTheRectanglesTheyWereGiven)
{
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    const std::vector<Kinesis::AABB2D> rects {
        { .min = { 0.25F, 0.5F }, .max = { 0.5F, 1.0F } },
        { .min = { 0.0F, 0.0F }, .max = { 0.125F, 0.125F } },
    };
    Kinesis::Vision::add_vision_boxes(*assembly, rects);

    const auto read = Kinesis::Vision::vision_boxes(assembly);
    ASSERT_EQ(read.size(), rects.size());
    for (size_t i = 0; i < rects.size(); ++i) {
        EXPECT_EQ(read[i].min, rects[i].min) << i;
        EXPECT_EQ(read[i].max, rects[i].max) << i;
    }

    const auto none = Kinesis::Vision::make_vision_assembly();
    Kinesis::Vision::add_vision_boxes(*none, {});
    EXPECT_FALSE(Kinesis::Vision::has_vision_source(none, "boxes"));
}

TEST(VisionAssemblyTest, SourcesAddedFromAnotherAssemblyKeepTheirDataAndShowUnderTheFrame)
{
    const auto from = Kinesis::Vision::make_vision_assembly();
    Kinesis::Vision::add_vision_keypoints(*from, std::vector<KV::Keypoint> { { .position = { 0.5F, 0.5F }, .response = 3.0F } });
    Kinesis::Vision::add_vision_tracks(*from, {});

    const auto into = Kinesis::Vision::make_vision_assembly();
    Kinesis::Vision::add_vision_sources(*into, from);
    Kinesis::Vision::add_vision_sources(*into, Assembly {});

    ASSERT_EQ(Kinesis::Vision::vision_keypoints(into).size(), 1U);
    EXPECT_FLOAT_EQ(Kinesis::Vision::vision_keypoints(into)[0].response, 3.0F);
    EXPECT_TRUE(Kinesis::Vision::has_vision_source(into, "tracks"));
    EXPECT_EQ(into->get_data().sources.size(), 2U);

    for (const auto& placement : into->world_transforms()) {
        EXPECT_EQ(glm::vec2(placement * glm::vec4(0.0F, 0.0F, 0.0F, 1.0F)), glm::vec2(-1.0F, 1.0F));
    }
    EXPECT_EQ(from->get_data().sources.size(), 2U);
}

TEST(VisionAssemblyTest, ASourceIsTheFrameItWasWrittenAsAndKeepsTheAssemblyAlive)
{
    auto assembly = Kinesis::Vision::make_vision_assembly();
    Kinesis::Vision::add_vision_keypoints(*assembly, std::vector<KV::Keypoint> { { .position = { 0.25F, 0.75F }, .response = 2.0F } });
    Kinesis::Vision::add_vision_tracks(*assembly, {});

    auto frame = Kinesis::Vision::vision_source(assembly, "keypoints");
    ASSERT_TRUE(frame);
    EXPECT_EQ(frame->topology, Portal::Graphics::PrimitiveTopology::POINT_LIST);
    ASSERT_EQ(frame->vertices.size(), 1U);
    EXPECT_EQ(glm::vec2(frame->vertices[0].position), glm::vec2(0.25F, 0.75F));
    EXPECT_EQ(frame.get(), Kinesis::Vision::vision_source(assembly, "keypoints").get());

    auto empty = Kinesis::Vision::vision_source(assembly, "tracks");
    ASSERT_TRUE(empty);
    EXPECT_TRUE(empty->vertices.empty());
    empty.reset();

    EXPECT_FALSE(Kinesis::Vision::vision_source(assembly, "contours"));
    EXPECT_FALSE(Kinesis::Vision::vision_source(assembly, "boxes"));
    EXPECT_FALSE(Kinesis::Vision::vision_source(Assembly {}, "keypoints"));

    const std::weak_ptr<Kakshya::MeshAssemblyContainer> watch = assembly;
    assembly.reset();
    EXPECT_FALSE(watch.expired());
    EXPECT_EQ(frame->vertices.size(), 1U);
    frame.reset();
    EXPECT_TRUE(watch.expired());
}

TEST(VisionAssemblyTest, WhatAStepLeftInAResultReadsAsItDoesInTheAssemblyAndNothingForAStepThatDidNotRun)
{
    KV::VisionResult result;
    EXPECT_TRUE(Kinesis::Vision::vision_keypoints(result).empty());
    EXPECT_TRUE(Kinesis::Vision::vision_contours(result).empty());
    EXPECT_TRUE(Kinesis::Vision::vision_tracks(result).empty());
    EXPECT_FALSE(Kinesis::Vision::vision_source(result, "keypoints"));

    auto assembly = Kinesis::Vision::make_vision_assembly();
    Kinesis::Vision::add_vision_tracks(*assembly, std::vector<KV::TrackResult> { { .position = { 0.5F, 0.5F }, .error = 0.0F, .tracked = true, .previous = { 0.4F, 0.5F }, .id = 9 } });
    result.structured = assembly;

    const auto tracks = Kinesis::Vision::vision_tracks(result);
    ASSERT_EQ(tracks.size(), 1U);
    EXPECT_EQ(tracks[0].id, 9U);
    EXPECT_EQ(tracks[0].position, glm::vec2(0.5F, 0.5F));
    EXPECT_TRUE(Kinesis::Vision::vision_keypoints(result).empty());
    EXPECT_TRUE(Kinesis::Vision::vision_source(result, "tracks"));
}

TEST(VisionAssemblyTest, TheImageToViewMatrixIsTheOneTheFrameRowCarries)
{
    const auto to_view = Kinesis::Vision::vision_image_to_view();
    EXPECT_EQ(glm::vec2(to_view * glm::vec4(0.0F, 0.0F, 0.0F, 1.0F)), glm::vec2(-1.0F, 1.0F));
    EXPECT_EQ(glm::vec2(to_view * glm::vec4(1.0F, 1.0F, 0.0F, 1.0F)), glm::vec2(1.0F, -1.0F));

    const auto assembly = Kinesis::Vision::make_vision_assembly();
    const auto world = Kakshya::MeshAssemblyAccess(*assembly).world(0);
    ASSERT_TRUE(world);
    EXPECT_EQ(*world, to_view);
}

TEST(VisionAssemblyTest, ANullAssemblyReadsAsEmpty)
{
    const Assembly none;
    EXPECT_TRUE(Kinesis::Vision::vision_boxes(none).empty());
    EXPECT_TRUE(Kinesis::Vision::vision_contours(none).empty());
    EXPECT_TRUE(Kinesis::Vision::vision_keypoints(none).empty());
    EXPECT_TRUE(Kinesis::Vision::vision_tracks(none).empty());
    EXPECT_TRUE(Kinesis::Vision::vision_poses(none).empty());
    EXPECT_TRUE(Kinesis::Vision::vision_box_values<float>(none, "compactness").empty());
    EXPECT_NE(Kinesis::Vision::without_vision_poses(none), nullptr);
}

TEST(VisionAssemblyTest, AWholeBodyKeepsAllItsPointsAndItsHandBonesNeedBothEnds)
{
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    auto whole = person(1, { 5, 7 });
    whole.joints.resize(Kinesis::Vision::wholebody_joint_count);
    for (const size_t joint : { 91U, 92U, 132U }) {
        whole.joints[joint] = { .position = { 0.5F, 0.25F }, .confidence = 0.8F, .visible = true };
    }
    Kinesis::Vision::add_vision_poses(*assembly, People::people_of({ whole, person(2, { 5, 7 }) }));

    EXPECT_EQ(bone_vertices(assembly), 6U);

    const auto read = People::poses_in(assembly);
    ASSERT_EQ(read.size(), 2U);
    ASSERT_EQ(read[0].joints.size(), Kinesis::Vision::wholebody_joint_count);
    ASSERT_EQ(read[1].joints.size(), Kinesis::Vision::joint_count);
    EXPECT_TRUE(read[0].joints[132].visible);
    EXPECT_FLOAT_EQ(read[0].joints[132].position.y, 0.25F);
}

TEST(VisionAssemblyTest, APersonIsNamedJointRowsUnderTheirParentsListedAsASkeleton)
{
    const auto assembly = Kinesis::Vision::make_vision_assembly();
    auto whole = person(1, { 9 });
    whole.joints.resize(Kinesis::Vision::wholebody_joint_count);
    whole.joints[91] = { .position = { 0.75F, 0.25F }, .confidence = 0.8F, .visible = true };
    Kinesis::Vision::add_vision_poses(*assembly, People::people_of({ whole, person(2, {}) }));

    const auto* first = assembly->skeleton(0);
    const auto* second = assembly->skeleton(1);
    ASSERT_TRUE(first && second);
    ASSERT_EQ(first->size(), Kinesis::Vision::wholebody_joint_count);
    ASSERT_EQ(second->size(), Kinesis::Vision::joint_count);

    const Kakshya::MeshAssemblyAccess access(*assembly);
    const auto root = access.row((*first)[91]);
    ASSERT_TRUE(root);
    EXPECT_EQ(root->placement.name, "L_Hand_0");
    EXPECT_EQ(root->placement.parent, (*first)[9]);

    const auto world = assembly->world_transforms();
    const glm::vec2 landed(world[(*first)[91]] * glm::vec4(0.0F, 0.0F, 0.0F, 1.0F));
    EXPECT_NEAR(landed.x, 0.5F, 1e-5F);
    EXPECT_NEAR(landed.y, 0.5F, 1e-5F);
}

} // namespace MayaFlux::Test
