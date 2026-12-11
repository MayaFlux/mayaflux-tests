#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../../support/vision_test_support.hpp"
#include "vitpose_support.hpp"

#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/Yantra/Workflows/Vision/VisionMatrix.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vitpose_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test::Vision {

namespace KV = MayaFlux::Kinesis::Vision;
using Yantra::PoseAnalyzer;
using Yantra::PoseAnalyzerConfig;
using Yantra::Vision::VisionMatrix;

namespace {

    class PoseMatrixTest : public VisionGpuFixture {
    protected:
        void SetUp() override
        {
            if (!VitPose::present()) {
                GTEST_SKIP() << "the ViTPose weights are not present";
            }
            VisionGpuFixture::SetUp();
        }

        static ImageHandle frame()
        {
            return rgba_image(VitPose::k_frame_w, VitPose::k_frame_h, VitPose::frame_rgba());
        }

        static std::shared_ptr<VisionMatrix> posing()
        {
            PoseAnalyzerConfig config;
            config.boxes = { VitPose::box(0) };
            auto matrix = VisionMatrix::create({});
            matrix->create_operation<PoseAnalyzer>("pose", config);
            return matrix;
        }
    };

    std::optional<KV::VisionAnalysis> step_to_end(VisionMatrix& matrix, const ImageHandle& image)
    {
        auto result = matrix.advance(image);
        while (!result) {
            std::this_thread::yield();
            result = matrix.advance(image);
        }
        return result;
    }

    TEST_F(PoseMatrixTest, PoseOnlyMatrixRunsBlockingAndStepped)
    {
        auto matrix = posing();
        const auto image = frame();
        const auto blocking = matrix->analyze(image);
        ASSERT_TRUE(blocking.pose);
        ASSERT_EQ(Kinesis::Vision::vision_poses(blocking.assembly).size(), 1U);

        matrix->reset();
        const auto stepped = step_to_end(*matrix, image);
        ASSERT_TRUE(stepped->pose);
        ASSERT_EQ(Kinesis::Vision::vision_poses(stepped->assembly).size(), 1U);
        for (size_t j = 0; j < KV::joint_count; ++j) {
            EXPECT_NEAR(Kinesis::Vision::vision_poses(stepped->assembly)[0].joints[j].position.x, Kinesis::Vision::vision_poses(blocking.assembly)[0].joints[j].position.x, 1e-5F);
            EXPECT_NEAR(Kinesis::Vision::vision_poses(stepped->assembly)[0].joints[j].position.y, Kinesis::Vision::vision_poses(blocking.assembly)[0].joints[j].position.y, 1e-5F);
        }
    }

    TEST_F(PoseMatrixTest, AStepKeepsTheFrameItStartedOn)
    {
        auto matrix = posing();
        const auto person = frame();
        const auto empty = solid_region_frame(480, {}, glm::vec4(0.0F));
        EXPECT_FALSE(matrix->advance(person));
        const auto got = step_to_end(*matrix, empty);
        ASSERT_TRUE(got->pose);
        EXPECT_EQ(got->pose->frame_size, (glm::uvec2 { VitPose::k_frame_w, VitPose::k_frame_h }));
        EXPECT_EQ(Kinesis::Vision::vision_poses(got->assembly).size(), 1U);
    }

    TEST_F(PoseMatrixTest, ResetMidStepDropsTheRun)
    {
        auto matrix = posing();
        const auto image = frame();
        EXPECT_FALSE(matrix->advance(image));
        matrix->reset();
        EXPECT_FALSE(matrix->get_operation<PoseAnalyzer>("pose")->busy());
        const auto got = step_to_end(*matrix, image);
        ASSERT_TRUE(got->pose);
        EXPECT_EQ(Kinesis::Vision::vision_poses(got->assembly).size(), 1U);
        EXPECT_EQ(Kinesis::Vision::vision_poses(got->assembly)[0].id, 1U);
    }

    TEST_F(PoseMatrixTest, ExecuteKeepsThePoseWithItsAnalysis)
    {
        auto matrix = posing();
        matrix->execute(frame());
        ASSERT_TRUE(matrix->analysis().pose);
        EXPECT_EQ(Kinesis::Vision::vision_poses(matrix->analysis().assembly).size(), 1U);
    }

}

} // namespace MayaFlux::Test::Vision
