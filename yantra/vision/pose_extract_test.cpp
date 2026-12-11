#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../../support/vision_test_support.hpp"

#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/Yantra/Extractors/VisionExtractor.hpp"
#include "../../support/pose_test_support.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test::Vision {

namespace KV = MayaFlux::Kinesis::Vision;
using Yantra::VisionExtractor;
using Yantra::VisionExtractorConfig;

namespace {

    class PoseExtractTest : public VisionGpuFixture { };

    constexpr uint32_t k_size = 64;

    ImageHandle black()
    {
        return solid_region_frame(k_size, {}, glm::vec4(0.0F));
    }

    ImageHandle white()
    {
        return solid_region_frame(k_size, { .min = { 0.0F, 0.0F }, .max = { 1.0F, 1.0F } }, glm::vec4(1.0F));
    }

    People::Pose hidden_pose(uint32_t id)
    {
        People::Pose pose { .id = id, .box = { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.5F, 0.25F + 0.5F } } };
        for (auto& joint : pose.joints) {
            joint = { .position = { 0.5F, 0.9F }, .confidence = 0.0F, .visible = false };
        }
        return pose;
    }

    void show(People::Pose& pose, size_t joint, float x, float y)
    {
        pose.joints[joint] = { .position = { x, y }, .confidence = 0.9F, .visible = true };
    }

    KV::VisionAnalysis holding(std::vector<People::Pose> poses)
    {
        KV::VisionAnalysis analysis;
        analysis.assembly = Kinesis::Vision::make_vision_assembly();
        Kinesis::Vision::add_vision_poses(*analysis.assembly, People::people_of(poses));
        analysis.pose = KV::PoseAnalysis { .frame_size = { k_size, k_size } };
        return analysis;
    }

    VisionExtractorConfig picking(std::vector<uint32_t> joints)
    {
        VisionExtractorConfig config;
        config.joints = std::move(joints);
        return config;
    }

    float red_of(const ImageHandle& image, uint32_t x, uint32_t y)
    {
        Kakshya::TextureContainer readback(image, Portal::Graphics::ImageFormat::RGBA8);
        const auto pixels = readback.as_normalised_float(0);
        const size_t at = (static_cast<size_t>(y) * image->get_width() + x) * 4;
        return at < pixels.size() ? pixels[at] : -1.0F;
    }

    TEST_F(PoseExtractTest, AnnotateDrawsBonesBetweenVisibleJointsOnly)
    {
        auto pose = hidden_pose(1);
        show(pose, 5, 0.25F, 0.25F);
        show(pose, 6, 0.75F, 0.25F);
        show(pose, 7, 0.25F, 0.75F);

        VisionExtractor extractor;
        const auto image = extractor.annotate(black(), holding({ pose }), k_size, k_size);
        ASSERT_TRUE(image);
        EXPECT_GT(red_of(image, 32, 16), 0.5F);
        EXPECT_GT(red_of(image, 16, 32), 0.5F);
        EXPECT_LT(red_of(image, 48, 48), 0.1F);
        EXPECT_LT(red_of(image, 32, 58), 0.1F);
    }

    TEST_F(PoseExtractTest, PatchesAndSamplesTakeSelectedJointsOfEveryPoseInOrder)
    {
        auto first = hidden_pose(1);
        auto second = hidden_pose(2);
        show(first, 9, 0.25F, 0.25F);
        show(second, 10, 0.75F, 0.75F);
        const auto source = solid_region_frame(k_size, { .min = { 0.0F, 0.0F }, .max = { 0.5F, 0.5F } }, glm::vec4(1.0F));
        const auto analysis = holding({ first, second });

        VisionExtractor extractor(picking({ 10, 9, 99 }));
        const auto samples = extractor.sample_points(source, analysis, 1, k_size, k_size);
        ASSERT_EQ(samples.size(), 4U);
        EXPECT_LT(samples[0].r, 0.1F);
        EXPECT_GT(samples[1].r, 0.9F);
        EXPECT_LT(samples[2].r, 0.1F);
        EXPECT_LT(samples[3].r, 0.1F);

        const auto atlas = extractor.patches(source, analysis, 8, 8, k_size, k_size);
        ASSERT_TRUE(atlas);
        EXPECT_EQ(atlas->get_width(), 32U);
        EXPECT_EQ(atlas->get_height(), 8U);
    }

    TEST_F(PoseExtractTest, CropBoundsTheSelectedJointsAndOneJointGivesNothing)
    {
        auto pose = hidden_pose(1);
        show(pose, 9, 0.1F, 0.1F);
        pose.joints[10].position = { 0.4F, 0.4F };
        const auto analysis = holding({ pose });

        VisionExtractor both(picking({ 9, 10 }));
        const auto cropped = both.crop(white(), analysis, 16, 16);
        ASSERT_TRUE(cropped);
        EXPECT_EQ(cropped->get_width(), 16U);

        VisionExtractor one(picking({ 9 }));
        EXPECT_FALSE(one.crop(white(), analysis, 16, 16));
        EXPECT_FALSE(both.crop(white(), holding({}), 16, 16));
    }

    TEST_F(PoseExtractTest, IndicesThatNameNoJointAreAsNonePicked)
    {
        auto pose = hidden_pose(1);
        const auto analysis = holding({ pose });
        VisionExtractor extractor(picking({ 17, 99 }));
        const auto cropped = extractor.crop(white(), analysis, 16, 16);
        ASSERT_TRUE(cropped);
        EXPECT_EQ(cropped->get_width(), 16U);
        EXPECT_TRUE(extractor.sample_points(white(), analysis, 1, k_size, k_size).empty());

        auto with_keypoints = holding({ pose });
        with_keypoints.detect_features.emplace();
        Kinesis::Vision::add_vision_keypoints(*with_keypoints.assembly,
            std::vector<KV::Keypoint> { { .position = { 0.5F, 0.5F }, .response = 1.0F } });
        EXPECT_EQ(extractor.sample_points(white(), with_keypoints, 1, k_size, k_size).size(), 1U);
    }

    TEST_F(PoseExtractTest, WithNoJointsThePoseBoxIsTheLastFallbackAndIsClippedToTheFrame)
    {
        auto pose = hidden_pose(1);
        pose.box = { .min = { -0.5F, -0.5F }, .max = { -0.5F + 0.75F, -0.5F + 0.75F } };
        const auto source = solid_region_frame(k_size, { .min = { 0.0F, 0.0F }, .max = { 0.25F, 0.25F } }, glm::vec4(1.0F));

        VisionExtractor extractor;
        const auto sample = extractor.sample(source, holding({ pose }), k_size, k_size);
        EXPECT_NEAR(sample.mean.r, 1.0F, 1e-3F);

        auto outside = pose;
        outside.box = { .min = { 2.0F, 2.0F }, .max = { 2.0F + 0.5F, 2.0F + 0.5F } };
        EXPECT_FALSE(extractor.crop(source, holding({ outside }), 8, 8));

        auto with_keypoints = holding({ pose });
        with_keypoints.detect_features.emplace();
        with_keypoints.detect_features->bounds = { .min = { 0.5F, 0.5F }, .max = { 0.5F + 0.25F, 0.5F + 0.25F } };
        EXPECT_NEAR(extractor.sample(source, with_keypoints, k_size, k_size).mean.r, 0.0F, 1e-3F);
    }

}

} // namespace MayaFlux::Test::Vision
