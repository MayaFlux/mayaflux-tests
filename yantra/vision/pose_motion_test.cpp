#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Yantra/Analyzers/PoseMotionAnalyzer.hpp"
#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationRegistry.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    using Kinesis::Vision::angle_count;
    using Kinesis::Vision::joint_count;
    using Kinesis::Vision::Pose;
    using Kinesis::Vision::PoseAnalysis;
    using Kinesis::Vision::VisionAnalysis;
    using Yantra::PoseMotionAnalyzer;
    using Yantra::PoseMotionAnalyzerConfig;

    constexpr glm::uvec2 k_frame { 1920, 1080 };
    constexpr size_t k_wrist = 9;
    constexpr size_t k_shoulder = 5;
    constexpr size_t k_elbow = 7;
    constexpr size_t k_left_elbow = 0;

    PoseMotionAnalyzerConfig every(double seconds, uint32_t window = 5)
    {
        PoseMotionAnalyzerConfig config;
        config.frame_interval = seconds;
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
        Kinesis::Vision::add_vision_poses(*analysis.assembly, poses);
        analysis.pose = PoseAnalysis { .frame_size = k_frame };
        return analysis;
    }

    TEST(PoseMotion, FirstSightHasAnglesButNoVelocity)
    {
        PoseMotionAnalyzer motion(every(0.1));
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
        PoseMotionAnalyzer motion(every(0.1));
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
        PoseMotionAnalyzer motion(every(0.1));
        auto pose = standing();
        VisionAnalysis out;
        for (int frame = 0; frame < 8; ++frame) {
            out = motion.analyze_motion(holding({ pose }));
            pose.joints[k_wrist].position.x += 0.01F;
        }
        ASSERT_TRUE(out.pose->motion[0].velocity[k_wrist]);
        EXPECT_NEAR(out.pose->motion[0].velocity[k_wrist]->x, 0.1F, 0.01F);
        EXPECT_NEAR(out.pose->motion[0].velocity[k_wrist]->y, 0.0F, 1e-4F);
    }

    TEST(PoseMotion, RateTakesTheShortWayAcrossTheWrap)
    {
        PoseMotionAnalyzer motion(every(0.1, 1));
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
        EXPECT_NEAR(*second.pose->motion[0].angle_rate[k_left_elbow], 0.832F, 0.05F);
    }

    TEST(PoseMotion, HiddenJointHasNoMotionAndStartsAgain)
    {
        PoseMotionAnalyzer motion(every(0.1));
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
        PoseMotionAnalyzer motion(every(0.1));
        static_cast<void>(motion.analyze_motion(holding({ standing(1) })));
        auto out = motion.analyze_motion(holding({ standing(2) }));
        EXPECT_FALSE(out.pose->motion[0].velocity[k_wrist]);
        out = motion.analyze_motion(holding({ standing(1), standing(2) }));
        ASSERT_EQ(out.pose->motion.size(), 2U);
        EXPECT_FALSE(out.pose->motion[0].velocity[k_wrist]);
        EXPECT_TRUE(out.pose->motion[1].velocity[k_wrist]);
    }

    TEST(PoseMotion, NegativeIntervalMeasuresNoMotion)
    {
        PoseMotionAnalyzer motion(every(-1.0));
        static_cast<void>(motion.analyze_motion(holding({ standing() })));
        const auto out = motion.analyze_motion(holding({ standing() }));
        EXPECT_FALSE(out.pose->motion[0].velocity[k_wrist]);
        EXPECT_FALSE(out.pose->motion[0].angle_rate[k_left_elbow]);
        EXPECT_TRUE(out.pose->motion[0].angle[k_left_elbow]);
    }

    TEST(PoseMotion, NoPoseAndNoPeopleAreLeftAlone)
    {
        PoseMotionAnalyzer motion(every(0.1));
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
