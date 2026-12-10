#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Vision/PoseFollow.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    using Kinesis::Vision::box_overlap;
    using Kinesis::Vision::BoundingBox;
    using Kinesis::Vision::CropRect;
    using Kinesis::Vision::Joint;
    using Kinesis::Vision::joint_bounds;
    using Kinesis::Vision::joint_count;
    using Kinesis::Vision::pose_crop;
    using Kinesis::Vision::pose_to_frame;
    using Kinesis::Vision::PoseFollower;
    using Kinesis::Vision::search_windows;

    using Body = std::array<Joint, joint_count>;

    constexpr glm::uvec2 k_wide { 1920, 1080 };

    /** Joints spread from one corner of a box to the other, so that their bounds are the box. */
    Body body_in(const BoundingBox& box, bool visible = true, float confidence = 0.9F)
    {
        Body body {};
        for (size_t i = 0; i < joint_count; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(joint_count - 1);
            body[i] = { .position = { box.x + t * box.w, box.y + t * box.h }, .confidence = confidence, .visible = visible };
        }
        return body;
    }

    const BoundingBox k_left { .x = 0.1F, .y = 0.2F, .w = 0.2F, .h = 0.5F };
    const BoundingBox k_right { .x = 0.6F, .y = 0.2F, .w = 0.2F, .h = 0.5F };

    void expect_box(const BoundingBox& got, const BoundingBox& want)
    {
        EXPECT_NEAR(got.x, want.x, 1e-6F);
        EXPECT_NEAR(got.y, want.y, 1e-6F);
        EXPECT_NEAR(got.w, want.w, 1e-6F);
        EXPECT_NEAR(got.h, want.h, 1e-6F);
    }

    TEST(PoseGeometry, WideFrameIsSearchedInThreeWindows)
    {
        const auto windows = search_windows(k_wide);
        ASSERT_EQ(windows.size(), 3U);
        EXPECT_NEAR(windows[0].w, 0.421875F, 1e-6F);
        EXPECT_FLOAT_EQ(windows[0].h, 1.0F);
        EXPECT_NEAR(windows[0].x, 0.0F, 1e-6F);
        EXPECT_NEAR(windows[1].x, 0.2890625F, 1e-6F);
        EXPECT_NEAR(windows[2].x + windows[2].w, 1.0F, 1e-6F);
    }

    TEST(PoseGeometry, PortraitAndEmptyFramesAreOneWindow)
    {
        for (const glm::uvec2 frame : { glm::uvec2 { 1080, 1920 }, glm::uvec2 { 0, 0 }, glm::uvec2 { 1920, 0 } }) {
            const auto windows = search_windows(frame);
            ASSERT_EQ(windows.size(), 1U);
            EXPECT_FLOAT_EQ(windows[0].w, 1.0F);
            EXPECT_FLOAT_EQ(windows[0].h, 1.0F);
        }
    }

    TEST(PoseGeometry, CropIsWidenedToThreeByFourThenPadded)
    {
        const auto crop = pose_crop({ .x = 0.25F, .y = 0.25F, .w = 0.5F, .h = 0.5F }, { 400, 400 });
        EXPECT_NEAR(crop.centre.x, 200.0F, 1e-3F);
        EXPECT_NEAR(crop.centre.y, 200.0F, 1e-3F);
        EXPECT_NEAR(crop.size.x, 250.0F, 1e-3F);
        EXPECT_NEAR(crop.size.y, 333.3333F, 1e-3F);
    }

    TEST(PoseGeometry, CornerCellsMapToCropCorners)
    {
        const CropRect crop { .centre = { 200.0F, 200.0F }, .size = { 250.0F, 333.3333F } };
        const auto first = pose_to_frame(crop, { 0.0F, 0.0F }, { 400, 400 });
        const auto last = pose_to_frame(crop, { 47.0F, 63.0F }, { 400, 400 });
        EXPECT_NEAR(first.x, 0.1875F, 1e-5F);
        EXPECT_NEAR(first.y, 0.083333F, 1e-5F);
        EXPECT_NEAR(last.x, 0.8125F, 1e-5F);
        EXPECT_NEAR(last.y, 0.916667F, 1e-5F);
    }

    TEST(PoseGeometry, BoundsGrowByTheMarginAndNeedAnArea)
    {
        const std::array<Joint, 3> joints {
            Joint { { 0.2F, 0.2F }, 1.0F, true },
            Joint { { 0.4F, 0.6F }, 1.0F, true },
            Joint { { 0.9F, 0.9F }, 0.0F, false },
        };
        const auto bounds = joint_bounds(joints, 0.1F);
        ASSERT_TRUE(bounds);
        expect_box(*bounds, { .x = 0.18F, .y = 0.16F, .w = 0.24F, .h = 0.48F });
        EXPECT_FALSE(joint_bounds(std::span(joints).first(1), 0.1F));
        EXPECT_FALSE(joint_bounds(std::span<const Joint> {}, 0.1F));
    }

    TEST(PoseGeometry, OverlapOfDegenerateAndDisjointBoxesIsZero)
    {
        EXPECT_FLOAT_EQ(box_overlap(k_left, k_left), 1.0F);
        EXPECT_FLOAT_EQ(box_overlap(k_left, k_right), 0.0F);
        EXPECT_FLOAT_EQ(box_overlap(k_left, { .x = 0.1F, .y = 0.2F, .w = 0.0F, .h = 0.5F }), 0.0F);
    }

    TEST(PoseFollow, EmptyRoomCyclesWindowsAndSpendsNoIds)
    {
        PoseFollower follower;
        const auto windows = search_windows(k_wide);
        for (const size_t expected : { 0U, 1U, 2U, 0U }) {
            const auto chosen = follower.choose({}, {}, k_wide, 1);
            ASSERT_EQ(chosen.size(), 1U);
            expect_box(chosen[0].box, windows[expected]);
            const std::array<Body, 1> nobody { body_in(chosen[0].box, false) };
            EXPECT_TRUE(follower.accept(chosen, nobody, 4, 0.1F).empty());
        }
        const auto chosen = follower.choose({}, {}, k_wide, 1);
        const std::array<Body, 1> someone { body_in(k_left) };
        const auto poses = follower.accept(chosen, someone, 4, 0.1F);
        ASSERT_EQ(poses.size(), 1U);
        EXPECT_EQ(poses[0].id, 1U);
    }

    TEST(PoseFollow, NamedBoxesAllRunAndBeatOfferedAndFollowed)
    {
        PoseFollower follower;
        const std::array named { k_left, k_right };
        const std::array offered { BoundingBox { .x = 0.4F, .y = 0.4F, .w = 0.1F, .h = 0.1F } };
        const auto chosen = follower.choose(named, offered, k_wide, 1);
        ASSERT_EQ(chosen.size(), 2U);
        expect_box(chosen[0].box, k_left);
        expect_box(chosen[1].box, k_right);
        EXPECT_TRUE(chosen[0].named);
    }

    TEST(PoseFollow, OfferedIsCutToMaxPeopleAndBeatsFollowed)
    {
        PoseFollower follower;
        const std::array offered { k_left, k_right };
        auto chosen = follower.choose({}, offered, k_wide, 1);
        ASSERT_EQ(chosen.size(), 1U);
        const std::array<Body, 1> found { body_in(k_left) };
        ASSERT_EQ(follower.accept(chosen, found, 4, 0.1F).size(), 1U);

        const std::array moved { k_right };
        chosen = follower.choose({}, moved, k_wide, 1);
        ASSERT_EQ(chosen.size(), 1U);
        expect_box(chosen[0].box, k_right);
        EXPECT_EQ(chosen[0].id, 0U);
    }

    TEST(PoseFollow, FollowedBoxIsTheJointsBoundsAndKeepsItsId)
    {
        PoseFollower follower;
        auto chosen = follower.choose({}, {}, k_wide, 1);
        const std::array<Body, 1> found { body_in(k_left) };
        const auto first = follower.accept(chosen, found, 4, 0.1F);
        ASSERT_EQ(first.size(), 1U);

        chosen = follower.choose({}, {}, k_wide, 1);
        ASSERT_EQ(chosen.size(), 1U);
        EXPECT_EQ(chosen[0].id, first[0].id);
        EXPECT_NEAR(chosen[0].box.x, 0.08F, 1e-6F);
        EXPECT_NEAR(chosen[0].box.h, 0.6F, 1e-6F);
        const auto second = follower.accept(chosen, found, 4, 0.1F);
        ASSERT_EQ(second.size(), 1U);
        EXPECT_EQ(second[0].id, first[0].id);
        expect_box(second[0].box, chosen[0].box);
    }

    TEST(PoseFollow, TooFewVisibleJointsDropsThePersonAndSearchesAgain)
    {
        PoseFollower follower;
        auto chosen = follower.choose({}, {}, k_wide, 1);
        std::array<Body, 1> found { body_in(k_left) };
        ASSERT_EQ(follower.accept(chosen, found, 4, 0.1F).size(), 1U);

        chosen = follower.choose({}, {}, k_wide, 1);
        for (size_t i = 3; i < joint_count; ++i) {
            found[0][i].visible = false;
        }
        EXPECT_TRUE(follower.accept(chosen, found, 4, 0.1F).empty());

        chosen = follower.choose({}, {}, k_wide, 1);
        ASSERT_EQ(chosen.size(), 1U);
        EXPECT_EQ(chosen[0].id, 0U);
        expect_box(chosen[0].box, search_windows(k_wide)[1]);
    }

    TEST(PoseFollow, TwoFollowedPeopleOnOneBodyBecomeTheMoreConfidentOne)
    {
        PoseFollower follower;
        const std::array offered { k_left, k_right };
        const auto chosen = follower.choose({}, offered, k_wide, 2);
        const std::array<Body, 2> found { body_in(k_left, true, 0.5F), body_in(k_left, true, 0.8F) };
        const auto poses = follower.accept(chosen, found, 4, 0.1F);
        ASSERT_EQ(poses.size(), 1U);
        EXPECT_FLOAT_EQ(poses[0].joints[0].confidence, 0.8F);
        EXPECT_EQ(follower.choose({}, {}, k_wide, 2).size(), 1U);
    }

    TEST(PoseFollow, NanEmptyAndOutsideBoxesFallThroughToTheSearch)
    {
        PoseFollower follower;
        const std::array named {
            BoundingBox { .x = std::numeric_limits<float>::quiet_NaN(), .y = 0.0F, .w = 0.5F, .h = 0.5F },
            BoundingBox { .x = 0.2F, .y = 0.2F, .w = 0.0F, .h = 0.5F },
            BoundingBox { .x = 1.5F, .y = 0.0F, .w = 0.5F, .h = 0.5F },
            BoundingBox { .x = -0.9F, .y = 0.0F, .w = 0.5F, .h = 0.5F },
        };
        const auto chosen = follower.choose(named, named, k_wide, 4);
        ASSERT_EQ(chosen.size(), 1U);
        expect_box(chosen[0].box, search_windows(k_wide)[0]);
    }

    TEST(PoseFollow, MaxPeopleZeroRunsOnlyNamedBoxes)
    {
        PoseFollower follower;
        EXPECT_TRUE(follower.choose({}, {}, k_wide, 0).empty());
        const std::array offered { k_left };
        EXPECT_TRUE(follower.choose({}, offered, k_wide, 0).empty());
        EXPECT_EQ(follower.choose(offered, {}, k_wide, 0).size(), 1U);
    }

    TEST(PoseFollow, FrameSizeChangeForgetsPeople)
    {
        PoseFollower follower;
        auto chosen = follower.choose({}, {}, k_wide, 1);
        const std::array<Body, 1> found { body_in(k_left) };
        ASSERT_EQ(follower.accept(chosen, found, 4, 0.1F).size(), 1U);

        chosen = follower.choose({}, {}, { 640, 480 }, 1);
        ASSERT_EQ(chosen.size(), 1U);
        EXPECT_EQ(chosen[0].id, 0U);
        expect_box(chosen[0].box, search_windows({ 640, 480 })[0]);
    }

    TEST(PoseFollow, ResetRestartsIds)
    {
        PoseFollower follower;
        const std::array<Body, 1> found { body_in(k_left) };
        ASSERT_EQ(follower.accept(follower.choose({}, {}, k_wide, 1), found, 4, 0.1F)[0].id, 1U);
        follower.reset();
        EXPECT_EQ(follower.accept(follower.choose({}, {}, k_wide, 1), found, 4, 0.1F)[0].id, 1U);
    }

}

} // namespace MayaFlux::Test
