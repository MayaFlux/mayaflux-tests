#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Vision/PoseFollow.hpp"
#include "../support/pose_test_support.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    using Kinesis::AABB2D;
    using Kinesis::Vision::CropRect;
    using People::Joint;
    using People::Pose;
    using People::person_of;
    using Kinesis::Vision::joint_bounds;
    using Kinesis::Vision::joint_count;
    using Kinesis::Vision::pose_crop;
    using Kinesis::Vision::pose_to_frame;
    using Kinesis::Vision::PoseFollower;
    using Kinesis::Vision::search_windows;

    using Body = Kakshya::SpatialData;

    constexpr glm::uvec2 k_wide { 1920, 1080 };

    /** Joints spread from one corner of a box to the other, so that their bounds are the box. */
    Body body_in(const AABB2D& box, bool visible = true, float confidence = 0.9F)
    {
        Pose body {};
        for (size_t i = 0; i < joint_count; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(joint_count - 1);
            body.joints[i] = { .position = box.min + t * (box.max - box.min), .confidence = confidence, .visible = visible };
        }
        return person_of(body);
    }

    std::vector<Pose> accept(PoseFollower& follower, std::span<const Kinesis::Vision::PoseCandidate> chosen,
        std::span<const Body> found, uint32_t min_joints, float margin)
    {
        return People::poses_in(follower.accept(chosen, found, min_joints, margin));
    }

    const AABB2D k_left { .min = { 0.1F, 0.2F }, .max = { 0.1F + 0.2F, 0.2F + 0.5F } };
    const AABB2D k_right { .min = { 0.6F, 0.2F }, .max = { 0.6F + 0.2F, 0.2F + 0.5F } };

    void expect_box(const AABB2D& got, const AABB2D& want)
    {
        EXPECT_NEAR(got.min.x, want.min.x, 1e-6F);
        EXPECT_NEAR(got.min.y, want.min.y, 1e-6F);
        EXPECT_NEAR(got.width(), want.width(), 1e-6F);
        EXPECT_NEAR(got.height(), want.height(), 1e-6F);
    }

    TEST(PoseGeometry, WideFrameIsSearchedInThreeWindows)
    {
        const auto windows = search_windows(k_wide);
        ASSERT_EQ(windows.size(), 3U);
        EXPECT_NEAR(windows[0].width(), 0.421875F, 1e-6F);
        EXPECT_FLOAT_EQ(windows[0].height(), 1.0F);
        EXPECT_NEAR(windows[0].min.x, 0.0F, 1e-6F);
        EXPECT_NEAR(windows[1].min.x, 0.2890625F, 1e-6F);
        EXPECT_NEAR(windows[2].min.x + windows[2].width(), 1.0F, 1e-6F);
    }

    TEST(PoseGeometry, PortraitAndEmptyFramesAreOneWindow)
    {
        for (const glm::uvec2 frame : { glm::uvec2 { 1080, 1920 }, glm::uvec2 { 0, 0 }, glm::uvec2 { 1920, 0 } }) {
            const auto windows = search_windows(frame);
            ASSERT_EQ(windows.size(), 1U);
            EXPECT_FLOAT_EQ(windows[0].width(), 1.0F);
            EXPECT_FLOAT_EQ(windows[0].height(), 1.0F);
        }
    }

    TEST(PoseGeometry, CropIsWidenedToThreeByFourThenPadded)
    {
        const auto crop = pose_crop({ .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.5F, 0.25F + 0.5F } }, { 400, 400 });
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
        const Pose three { .joints = {
                               Joint { { 0.2F, 0.2F }, 1.0F, true },
                               Joint { { 0.4F, 0.6F }, 1.0F, true },
                               Joint { { 0.9F, 0.9F }, 0.0F, false },
                           } };
        const auto bounds = joint_bounds(person_of(three), 0.1F);
        ASSERT_TRUE(bounds);
        expect_box(*bounds, { .min = { 0.18F, 0.16F }, .max = { 0.18F + 0.24F, 0.16F + 0.48F } });
        EXPECT_FALSE(joint_bounds(person_of({ .joints = { three.joints.front() } }), 0.1F));
        EXPECT_FALSE(joint_bounds(person_of({ .joints = {} }), 0.1F));
    }

    TEST(PoseGeometry, OverlapOfDegenerateAndDisjointBoxesIsZero)
    {
        EXPECT_FLOAT_EQ(k_left.intersection_over_union(k_left), 1.0F);
        EXPECT_FLOAT_EQ(k_left.intersection_over_union(k_right), 0.0F);
        EXPECT_FLOAT_EQ(k_left.intersection_over_union({ .min = { 0.1F, 0.2F }, .max = { 0.1F + 0.0F, 0.2F + 0.5F } }), 0.0F);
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
            EXPECT_TRUE(accept(follower, chosen, nobody, 4, 0.1F).empty());
        }
        const auto chosen = follower.choose({}, {}, k_wide, 1);
        const std::array<Body, 1> someone { body_in(k_left) };
        const auto poses = accept(follower, chosen, someone, 4, 0.1F);
        ASSERT_EQ(poses.size(), 1U);
        EXPECT_EQ(poses[0].id, 1U);
    }

    TEST(PoseFollow, NamedBoxesAllRunAndBeatOfferedAndFollowed)
    {
        PoseFollower follower;
        const std::array named { k_left, k_right };
        const std::array offered { AABB2D { .min = { 0.4F, 0.4F }, .max = { 0.4F + 0.1F, 0.4F + 0.1F } } };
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
        ASSERT_EQ(accept(follower, chosen, found, 4, 0.1F).size(), 1U);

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
        const auto first = accept(follower, chosen, found, 4, 0.1F);
        ASSERT_EQ(first.size(), 1U);

        chosen = follower.choose({}, {}, k_wide, 1);
        ASSERT_EQ(chosen.size(), 1U);
        EXPECT_EQ(chosen[0].id, first[0].id);
        EXPECT_NEAR(chosen[0].box.min.x, 0.08F, 1e-6F);
        EXPECT_NEAR(chosen[0].box.height(), 0.6F, 1e-6F);
        const auto second = accept(follower, chosen, found, 4, 0.1F);
        ASSERT_EQ(second.size(), 1U);
        EXPECT_EQ(second[0].id, first[0].id);
        expect_box(second[0].box, chosen[0].box);
    }

    TEST(PoseFollow, AFaceAloneIsNobodyUntilAJointBelowItIsSeen)
    {
        Pose face = People::pose_of(body_in(k_left));
        for (size_t i = Kinesis::Vision::face_joint_count; i < joint_count; ++i) {
            face.joints[i].visible = false;
        }
        Pose bust = face;
        bust.joints[Kinesis::Vision::face_joint_count].visible = true;
        const auto people = [](const Pose& pose, uint32_t min_joints) {
            PoseFollower follower;
            const auto chosen = follower.choose({}, {}, k_wide, 1);
            const std::array<Body, 1> found { person_of(pose) };
            return accept(follower, chosen, found, min_joints, 0.1F).size();
        };
        EXPECT_EQ(people(face, 1), 0U);
        EXPECT_EQ(people(face, 5), 0U);
        EXPECT_EQ(people(bust, 6), 1U);
        EXPECT_EQ(people(bust, 7), 0U);
        EXPECT_EQ(people(face, 0), 1U) << "none needed takes every box";
    }

    TEST(PoseFollow, TooFewVisibleJointsDropsThePersonAndSearchesAgain)
    {
        PoseFollower follower;
        auto chosen = follower.choose({}, {}, k_wide, 1);
        std::array<Body, 1> found { body_in(k_left) };
        ASSERT_EQ(accept(follower, chosen, found, 4, 0.1F).size(), 1U);

        chosen = follower.choose({}, {}, k_wide, 1);
        Pose three = People::pose_of(found[0]);
        for (size_t i = 3; i < joint_count; ++i) {
            three.joints[i].visible = false;
        }
        found[0] = person_of(three);
        EXPECT_TRUE(accept(follower, chosen, found, 4, 0.1F).empty());

        chosen = follower.choose({}, {}, k_wide, 1);
        ASSERT_EQ(chosen.size(), 1U);
        EXPECT_EQ(chosen[0].id, 0U);
        expect_box(chosen[0].box, search_windows(k_wide)[1]);
    }

    TEST(PoseFollow, AFaceAndHandsWithoutABodyAreNobody)
    {
        PoseFollower follower;
        const auto chosen = follower.choose({}, {}, k_wide, 1);

        Pose headless { .joints = std::vector<Joint>(MayaFlux::Kinesis::Vision::wholebody_joint_count) };
        for (size_t i = joint_count; i < headless.joints.size(); ++i) {
            headless.joints[i] = { .position = { 0.4F + 0.001F * static_cast<float>(i), 0.5F }, .confidence = 0.9F, .visible = true };
        }
        const std::array<Body, 1> found { person_of(headless) };
        EXPECT_TRUE(accept(follower, chosen, found, 4, 0.1F).empty());
    }

    TEST(PoseFollow, TwoFollowedPeopleOnOneBodyBecomeTheMoreConfidentOne)
    {
        PoseFollower follower;
        const std::array offered { k_left, k_right };
        const auto chosen = follower.choose({}, offered, k_wide, 2);
        const std::array<Body, 2> found { body_in(k_left, true, 0.5F), body_in(k_left, true, 0.8F) };
        const auto poses = accept(follower, chosen, found, 4, 0.1F);
        ASSERT_EQ(poses.size(), 1U);
        EXPECT_FLOAT_EQ(poses[0].joints[0].confidence, 0.8F);
        EXPECT_EQ(follower.choose({}, {}, k_wide, 2).size(), 1U);
    }

    TEST(PoseFollow, NanEmptyAndOutsideBoxesFallThroughToTheSearch)
    {
        PoseFollower follower;
        const std::array named {
            AABB2D { .min = { std::numeric_limits<float>::quiet_NaN(), 0.0F }, .max = { std::numeric_limits<float>::quiet_NaN() + 0.5F, 0.5F } },
            AABB2D { .min = { 0.2F, 0.2F }, .max = { 0.2F + 0.0F, 0.2F + 0.5F } },
            AABB2D { .min = { 1.5F, 0.0F }, .max = { 1.5F + 0.5F, 0.5F } },
            AABB2D { .min = { -0.9F, 0.0F }, .max = { -0.9F + 0.5F, 0.5F } },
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
        ASSERT_EQ(accept(follower, chosen, found, 4, 0.1F).size(), 1U);

        chosen = follower.choose({}, {}, { 640, 480 }, 1);
        ASSERT_EQ(chosen.size(), 1U);
        EXPECT_EQ(chosen[0].id, 0U);
        expect_box(chosen[0].box, search_windows({ 640, 480 })[0]);
    }

    TEST(PoseFollow, ResetRestartsIds)
    {
        PoseFollower follower;
        const std::array<Body, 1> found { body_in(k_left) };
        ASSERT_EQ(accept(follower, follower.choose({}, {}, k_wide, 1), found, 4, 0.1F)[0].id, 1U);
        follower.reset();
        EXPECT_EQ(accept(follower, follower.choose({}, {}, k_wide, 1), found, 4, 0.1F)[0].id, 1U);
    }

}

} // namespace MayaFlux::Test
