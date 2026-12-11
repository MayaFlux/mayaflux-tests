#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Kakshya/NDData/CompositeDescribe.hpp"
#include "MayaFlux/Yantra/Analyzers/PoseMotionAnalyzer.hpp"
#include "MayaFlux/Yantra/ComputeMatrix.hpp"
#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationRegistry.hpp"
#include "../../support/pose_test_support.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    using Kinesis::Vision::angle_count;
    using Kinesis::Vision::joint_count;
    using People::Pose;
    using Kinesis::Vision::PoseAnalysis;
    using Kinesis::Vision::VisionAnalysis;
    using Yantra::PoseMotionAnalyzer;
    using Yantra::PoseMotionAnalyzerConfig;

    constexpr glm::uvec2 k_frame { 1920, 1080 };
    constexpr size_t k_wrist = 9;
    constexpr size_t k_shoulder = 5;
    constexpr size_t k_elbow = 7;
    constexpr size_t k_left_elbow = 0;

    PoseMotionAnalyzerConfig smoothed(uint32_t window = 5)
    {
        PoseMotionAnalyzerConfig config;
        config.window = window;
        return config;
    }

    /** A pose with the left arm bent at a right angle, every joint visible. */
    Pose standing(uint32_t id = 1)
    {
        Pose pose { .id = id };
        for (size_t j = 0; j < joint_count; ++j) {
            pose.joints[j] = { .position = { 0.3F + 0.01F * static_cast<float>(j), 0.5F }, .confidence = 0.9F, .visible = true };
        }
        const glm::vec2 extent { k_frame };
        pose.joints[k_elbow].position = glm::vec2 { 960.0F, 540.0F } / extent;
        pose.joints[k_shoulder].position = glm::vec2 { 960.0F, 440.0F } / extent;
        pose.joints[k_wrist].position = glm::vec2 { 1060.0F, 540.0F } / extent;
        return pose;
    }

    VisionAnalysis holding(std::vector<Pose> poses)
    {
        VisionAnalysis analysis;
        analysis.assembly = Kinesis::Vision::make_vision_assembly();
        Kinesis::Vision::add_vision_poses(*analysis.assembly, People::people_of(poses));
        analysis.pose = PoseAnalysis { .frame_size = k_frame };
        return analysis;
    }

    TEST(PoseMotion, FirstSightHasAnglesButNoVelocity)
    {
        PoseMotionAnalyzer motion(smoothed());
        const auto out = motion.analyze_motion(holding({ standing() }));
        ASSERT_EQ(out.pose->motion.size(), 1U);
        for (const auto& velocity : out.pose->motion[0].velocity) {
            EXPECT_FALSE(velocity);
        }
        ASSERT_TRUE(out.pose->motion[0].angle[k_left_elbow]);
        EXPECT_NEAR(std::abs(*out.pose->motion[0].angle[k_left_elbow]), 1.5708F, 1e-3F);
        EXPECT_FALSE(out.pose->motion[0].angle_rate[k_left_elbow]);
    }

    TEST(PoseMotion, StillJointReadsStillFromTheSecondFrame)
    {
        PoseMotionAnalyzer motion(smoothed());
        static_cast<void>(motion.analyze_motion(holding({ standing() })));
        for (int frame = 0; frame < 3; ++frame) {
            const auto out = motion.analyze_motion(holding({ standing() }));
            ASSERT_TRUE(out.pose->motion[0].velocity[k_wrist]);
            EXPECT_NEAR(out.pose->motion[0].velocity[k_wrist]->x, 0.0F, 1e-4F) << "frame " << frame;
            EXPECT_NEAR(out.pose->motion[0].velocity[k_wrist]->y, 0.0F, 1e-4F) << "frame " << frame;
        }
    }

    TEST(PoseMotion, ConstantMoveGivesConstantVelocity)
    {
        PoseMotionAnalyzer motion(smoothed());
        auto pose = standing();
        VisionAnalysis out;
        for (int frame = 0; frame < 8; ++frame) {
            out = motion.analyze_motion(holding({ pose }));
            pose.joints[k_wrist].position.x += 0.01F;
        }
        ASSERT_TRUE(out.pose->motion[0].velocity[k_wrist]);
        EXPECT_NEAR(out.pose->motion[0].velocity[k_wrist]->x, 0.01F, 0.001F);
        EXPECT_NEAR(out.pose->motion[0].velocity[k_wrist]->y, 0.0F, 1e-4F);
    }

    TEST(PoseMotion, RateTakesTheShortWayAcrossTheWrap)
    {
        PoseMotionAnalyzer motion(smoothed(1));
        const auto bent = [](float angle) {
            auto pose = standing();
            const glm::vec2 extent { k_frame };
            pose.joints[k_elbow].position = glm::vec2 { 960.0F, 540.0F } / extent;
            pose.joints[k_shoulder].position = glm::vec2 { 1060.0F, 540.0F } / extent;
            pose.joints[k_wrist].position = (glm::vec2 { 960.0F, 540.0F } + 100.0F * glm::vec2 { std::cos(angle), std::sin(angle) }) / extent;
            return pose;
        };
        const auto first = motion.analyze_motion(holding({ bent(3.10F) }));
        EXPECT_NEAR(*first.pose->motion[0].angle[k_left_elbow], 3.10F, 1e-3F);
        const auto second = motion.analyze_motion(holding({ bent(-3.10F) }));
        ASSERT_TRUE(second.pose->motion[0].angle_rate[k_left_elbow]);
        EXPECT_NEAR(*second.pose->motion[0].angle_rate[k_left_elbow], 0.0832F, 0.005F);
    }

    TEST(PoseMotion, HiddenJointHasNoMotionAndStartsAgain)
    {
        PoseMotionAnalyzer motion(smoothed());
        auto pose = standing();
        static_cast<void>(motion.analyze_motion(holding({ pose })));
        pose.joints[k_wrist].visible = false;
        auto out = motion.analyze_motion(holding({ pose }));
        EXPECT_FALSE(out.pose->motion[0].velocity[k_wrist]);
        EXPECT_FALSE(out.pose->motion[0].angle[k_left_elbow]);

        pose.joints[k_wrist].visible = true;
        pose.joints[k_wrist].position.x += 0.4F;
        out = motion.analyze_motion(holding({ pose }));
        EXPECT_FALSE(out.pose->motion[0].velocity[k_wrist]);
        EXPECT_TRUE(out.pose->motion[0].angle[k_left_elbow]);
        EXPECT_FALSE(out.pose->motion[0].angle_rate[k_left_elbow]);
    }

    TEST(PoseMotion, NewIdStartsFreshAndAVanishedOneIsForgotten)
    {
        PoseMotionAnalyzer motion(smoothed());
        static_cast<void>(motion.analyze_motion(holding({ standing(1) })));
        auto out = motion.analyze_motion(holding({ standing(2) }));
        EXPECT_FALSE(out.pose->motion[0].velocity[k_wrist]);
        out = motion.analyze_motion(holding({ standing(1), standing(2) }));
        ASSERT_EQ(out.pose->motion.size(), 2U);
        EXPECT_FALSE(out.pose->motion[0].velocity[k_wrist]);
        EXPECT_TRUE(out.pose->motion[1].velocity[k_wrist]);
    }

    TEST(PoseMotion, MotionIsPerFrameWhateverTheTimeBetweenCalls)
    {
        const auto run = [](std::chrono::milliseconds wait) {
            PoseMotionAnalyzer motion(smoothed(1));
            auto pose = standing();
            VisionAnalysis out;
            for (int frame = 0; frame < 4; ++frame) {
                out = motion.analyze_motion(holding({ pose }));
                pose.joints[k_wrist].position.x += 0.01F;
                std::this_thread::sleep_for(wait);
            }
            return out;
        };
        const auto quick = run(std::chrono::milliseconds { 0 });
        const auto slow = run(std::chrono::milliseconds { 30 });
        ASSERT_TRUE(quick.pose->motion[0].velocity[k_wrist]);
        ASSERT_TRUE(slow.pose->motion[0].velocity[k_wrist]);
        EXPECT_EQ(*quick.pose->motion[0].velocity[k_wrist], *slow.pose->motion[0].velocity[k_wrist]);
        EXPECT_NEAR(slow.pose->motion[0].velocity[k_wrist]->x, 0.01F, 0.001F);
    }

    TEST(PoseMotion, MotionComesOutOfAChainAsRecordsOnePerPerson)
    {
        PoseMotionAnalyzer motion(smoothed(1));
        auto pose = standing();
        static_cast<void>(motion.analyze_motion(holding({ pose, standing(2) })));
        pose.joints[k_wrist].position.x += 0.02F;
        const auto analysis = motion.analyze_motion(holding({ pose, standing(2) }));

        Yantra::DataIO input { std::vector<Kakshya::DataVariant> {} };
        input.facets.set(analysis);
        auto chain = std::make_shared<Yantra::ComputeMatrix>()->with(input);
        const auto records = chain.take(&VisionAnalysis::pose, &PoseAnalysis::motion);

        ASSERT_EQ(records.get().size(), 2U);
        std::string failed;
        Kinesis::Vision::PoseMotion back;
        ASSERT_TRUE(Kakshya::overlay_described(*records.get().at(0), back, failed)) << failed;
        ASSERT_TRUE(back.velocity[k_wrist]);
        EXPECT_NEAR(back.velocity[k_wrist]->x, 0.02F, 0.002F);
        EXPECT_EQ(back.angle[k_left_elbow], analysis.pose->motion[0].angle[k_left_elbow]);
    }

    TEST(PoseMotion, AHandOfAWholeBodyMovesAndIdsKeepTheirOwnJointCount)
    {
        constexpr size_t fingertip = 132;
        PoseMotionAnalyzer motion(smoothed(1));
        auto whole = standing(1);
        whole.joints.resize(Kinesis::Vision::wholebody_joint_count);
        whole.joints[fingertip] = { .position = { 0.5F, 0.5F }, .confidence = 0.9F, .visible = true };

        static_cast<void>(motion.analyze_motion(holding({ whole, standing(2) })));
        whole.joints[fingertip].position.x += 0.01F;
        const auto out = motion.analyze_motion(holding({ whole, standing(2) }));

        ASSERT_EQ(out.pose->motion.size(), 2U);
        ASSERT_EQ(out.pose->motion[0].velocity.size(), Kinesis::Vision::wholebody_joint_count);
        ASSERT_EQ(out.pose->motion[1].velocity.size(), joint_count);
        ASSERT_TRUE(out.pose->motion[0].velocity[fingertip]);
        EXPECT_NEAR(out.pose->motion[0].velocity[fingertip]->x, 0.01F, 0.001F);

        const auto shrunk = motion.analyze_motion(holding({ standing(1) }));
        EXPECT_EQ(shrunk.pose->motion[0].velocity.size(), joint_count);
    }

    TEST(PoseMotion, AFingerBendsAtEachOfItsJointsAndAHiddenTipTakesOnlyItsOwnAngle)
    {
        constexpr size_t index_finger = Kinesis::Vision::angle_count + 3;
        PoseMotionAnalyzer motion(smoothed(1));
        auto whole = standing(1);
        whole.joints.resize(Kinesis::Vision::wholebody_joint_count);
        const auto place = [&](size_t joint, float x, float y) {
            whole.joints[joint] = { .position = glm::vec2 { x, y } / glm::vec2 { k_frame }, .confidence = 0.9F, .visible = true };
        };
        place(91, 500.0F, 500.0F);
        place(96, 500.0F, 450.0F);
        place(97, 500.0F, 420.0F);
        place(98, 530.0F, 420.0F);
        place(99, 560.0F, 420.0F);

        const auto first = motion.analyze_motion(holding({ whole, standing(2) }));
        const auto& angle = first.pose->motion[0].angle;
        ASSERT_EQ(angle.size(), Kinesis::Vision::wholebody_angle_count);
        EXPECT_EQ(first.pose->motion[1].angle.size(), Kinesis::Vision::angle_count);
        ASSERT_TRUE(angle[index_finger] && angle[index_finger + 1] && angle[index_finger + 2]);
        EXPECT_NEAR(std::abs(*angle[index_finger]), std::numbers::pi_v<float>, 1e-3F);
        EXPECT_NEAR(std::abs(*angle[index_finger + 1]), std::numbers::pi_v<float> / 2.0F, 1e-3F);
        EXPECT_NEAR(std::abs(*angle[index_finger + 2]), std::numbers::pi_v<float>, 1e-3F);

        whole.joints[99].visible = false;
        const auto second = motion.analyze_motion(holding({ whole }));
        EXPECT_TRUE(second.pose->motion[0].angle[index_finger]);
        EXPECT_TRUE(second.pose->motion[0].angle[index_finger + 1]);
        EXPECT_FALSE(second.pose->motion[0].angle[index_finger + 2]);
        ASSERT_TRUE(second.pose->motion[0].angle_rate[index_finger + 1]);
        EXPECT_NEAR(*second.pose->motion[0].angle_rate[index_finger + 1], 0.0F, 1e-3F);
    }

    TEST(PoseMotion, NoPoseAndNoPeopleAreLeftAlone)
    {
        PoseMotionAnalyzer motion(smoothed());
        EXPECT_FALSE(motion.analyze_motion({}).pose);
        const auto out = motion.analyze_motion(holding({}));
        ASSERT_TRUE(out.pose);
        EXPECT_TRUE(out.pose->motion.empty());
    }

    TEST(PoseMotion, IsInTheDefaultRegistry)
    {
        const auto registry = Yantra::make_default_registry();
        EXPECT_EQ(std::ranges::count_if(registry.entries(), [](const auto& entry) {
            return entry.name.find("PoseMotionAnalyzer") != std::string::npos;
        }),
            1);
    }

}

} // namespace MayaFlux::Test
