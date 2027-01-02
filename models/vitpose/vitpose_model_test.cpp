#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../../support/gpu_dispatch_test_support.hpp"
#include "vitpose_support.hpp"

#include "MayaFlux/Yantra/Inference/WeightFile.hpp"
#include "MayaFlux/Kakshya/Semantic/TensorContainer.hpp"
#include "MayaFlux/Yantra/Inference/Models/VitPoseModel.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vitpose_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace VitPose;
    using Yantra::VitPoseModel;

    class VitPoseModelGpuTest : public GpuDispatch::GpuDispatchFixture<true> { };

    std::vector<float> crops(std::initializer_list<size_t> indices)
    {
        std::vector<float> out;
        for (const size_t index : indices) {
            const auto planes = crop_planes(index);
            out.insert(out.end(), planes.begin(), planes.end());
        }
        return out;
    }

    std::vector<VitPoseModel::Joints> run(VitPoseModel& model, const std::vector<float>& pixels, uint32_t people)
    {
        EXPECT_TRUE(model.submit(pixels, people));
        while (!model.ready()) {
            std::this_thread::yield();
        }
        return model.collect().value_or(std::vector<VitPoseModel::Joints> {});
    }

    TEST(VitPoseReference, HostCropMatchesTheTorchReading)
    {
        const auto want = vitpose_fixture("vitpose_reference_input.f32");
        ASSERT_FALSE(want.empty());
        size_t at = 0;
        for (size_t index = 0; index < k_boxes; ++index) {
            const auto planes = crop_planes(index);
            float worst = 0.0F;
            for (size_t i = 0; i < planes.size(); i += k_sample_step, ++at) {
                worst = std::max(worst, std::abs(planes[i] - want[at]));
            }
            EXPECT_LT(worst, 1e-5F) << "box " << index;
        }
        EXPECT_EQ(at, want.size());
    }

    TEST_F(VitPoseModelGpuTest, HeatmapsMatchTheTorchReading)
    {
        const auto want = vitpose_fixture("vitpose_reference_heatmaps.f32");
        if (!vitpose_present() || want.empty()) {
            GTEST_SKIP() << "the ViTPose weights or the reference fixture are not present";
        }
        VitPoseModel model(weights().value());
        size_t at = 0;
        for (size_t index = 0; index < k_boxes; ++index) {
            ASSERT_EQ(run(model, crops({ index }), 1).size(), 1U);
            const auto maps = model.heatmaps(0);
            ASSERT_EQ(maps.size(), k_map_floats);
            float worst = 0.0F;
            for (size_t i = 0; i < maps.size(); i += k_sample_step, ++at) {
                ASSERT_LT(at, want.size());
                worst = std::max(worst, std::abs(maps[i] - want[at]));
            }
            EXPECT_LT(worst, 1e-3F) << "box " << index;
        }
        EXPECT_EQ(at, want.size());
    }

    TEST_F(VitPoseModelGpuTest, StableJointsMatchTheTorchReading)
    {
        const auto want = vitpose_fixture("vitpose_reference_joints.f32");
        if (!vitpose_present() || want.empty()) {
            GTEST_SKIP() << "the ViTPose weights or the reference fixture are not present";
        }
        ASSERT_EQ(want.size(), k_boxes * 17 * 4);
        VitPoseModel model(weights().value());
        size_t compared = 0;
        for (size_t index = 0; index < k_boxes; ++index) {
            const auto people = run(model, crops({ index }), 1);
            ASSERT_EQ(people.size(), 1U);
            for (size_t joint = 0; joint < 17; ++joint) {
                const float* reference = want.data() + (index * 17 + joint) * 4;
                if (reference[3] == 0.0F) {
                    continue;
                }
                ++compared;
                EXPECT_NEAR(people[0][joint].x, reference[0], 0.05F) << "box " << index << " joint " << joint;
                EXPECT_NEAR(people[0][joint].y, reference[1], 0.05F) << "box " << index << " joint " << joint;
                EXPECT_NEAR(people[0][joint].z, reference[2], 1e-3F) << "box " << index << " joint " << joint;
            }
        }
        EXPECT_GT(compared, 20U);
    }

    TEST_F(VitPoseModelGpuTest, TwoPeopleGiveWhatEachGivesAlone)
    {
        if (!vitpose_present()) {
            GTEST_SKIP() << "the ViTPose weights are not present";
        }
        VitPoseModel model(weights().value());
        const auto first = run(model, crops({ 0 }), 1);
        const auto second = run(model, crops({ 1 }), 1);
        const auto both = run(model, crops({ 0, 1 }), 2);
        ASSERT_EQ(both.size(), 2U);
        ASSERT_EQ(first.size(), 1U);
        ASSERT_EQ(second.size(), 1U);
        for (size_t joint = 0; joint < 17; ++joint) {
            for (glm::length_t axis = 0; axis < 3; ++axis) {
                EXPECT_NEAR(both[0][joint][axis], first[0][joint][axis], 1e-5F) << "joint " << joint;
                EXPECT_NEAR(both[1][joint][axis], second[0][joint][axis], 1e-5F) << "joint " << joint;
            }
        }
        EXPECT_THROW(static_cast<void>(model.heatmaps(2)), std::out_of_range);
        EXPECT_THROW(static_cast<void>(model.heatmap_tensor(2)), std::out_of_range);
        const auto alone = model.heatmap_tensor(1);
        ASSERT_NE(alone, nullptr);
        EXPECT_EQ(alone->spec().shape.front(), 1U);
        EXPECT_EQ(*alone->get_data().to_vector<float>(), model.heatmaps(1));
    }

    TEST_F(VitPoseModelGpuTest, WholeBodyStableJointsMatchTheTorchReading)
    {
        const auto want = vitpose_fixture("vitpose_reference_wholebody_joints.f32");
        if (!vitpose_present() || want.empty() || !fs::exists(k_wholebody_head)) {
            GTEST_SKIP() << "the ViTPose weights, the whole body head or the reference fixture are not present";
        }
        constexpr size_t joints = Kinesis::Vision::wholebody_joint_count;
        ASSERT_EQ(want.size(), k_boxes * joints * 4);

        const auto head = Yantra::read_weight_file(k_wholebody_head.string(), "VitPoseModelGpuTest");
        VitPoseModel model(weights().value(), &head);
        ASSERT_EQ(model.joint_count(), joints);

        const auto people = run(model, crops({ 0, 1 }), 2);
        ASSERT_EQ(people.size(), 2U);
        ASSERT_EQ(people[1].size(), joints);
        ASSERT_EQ(model.heatmaps(1).size(), joints * 64 * 48);

        size_t compared = 0;
        for (size_t index = 0; index < k_boxes; ++index) {
            for (size_t joint = 0; joint < joints; ++joint) {
                const float* reference = want.data() + (index * joints + joint) * 4;
                if (reference[3] == 0.0F) {
                    continue;
                }
                ++compared;
                EXPECT_NEAR(people[index][joint].x, reference[0], 0.05F) << "box " << index << " joint " << joint;
                EXPECT_NEAR(people[index][joint].y, reference[1], 0.05F) << "box " << index << " joint " << joint;
                EXPECT_NEAR(people[index][joint].z, reference[2], 1e-3F) << "box " << index << " joint " << joint;
            }
        }
        EXPECT_GT(compared, 40U);
    }

    TEST_F(VitPoseModelGpuTest, NoPeopleCompletesWithNothing)
    {
        if (!vitpose_present()) {
            GTEST_SKIP() << "the ViTPose weights are not present";
        }
        VitPoseModel model(weights().value());
        ASSERT_TRUE(model.submit({}, 0));
        EXPECT_TRUE(model.ready());
        const auto people = model.collect();
        ASSERT_TRUE(people);
        EXPECT_TRUE(people->empty());
        EXPECT_FALSE(model.collect());
        EXPECT_THROW(static_cast<void>(model.heatmaps(0)), std::out_of_range);
    }

    TEST_F(VitPoseModelGpuTest, SecondSubmitIsRefusedUntilCollected)
    {
        if (!vitpose_present()) {
            GTEST_SKIP() << "the ViTPose weights are not present";
        }
        VitPoseModel model(weights().value());
        const auto pixels = crops({ 0 });
        ASSERT_TRUE(model.submit(pixels, 1));
        EXPECT_FALSE(model.submit(pixels, 1));
        while (!model.ready()) {
            std::this_thread::yield();
        }
        EXPECT_FALSE(model.submit(pixels, 1));
        ASSERT_TRUE(model.collect());
        EXPECT_TRUE(model.submit(pixels, 1));
    }

    TEST_F(VitPoseModelGpuTest, WrongPixelCountThrows)
    {
        if (!vitpose_present()) {
            GTEST_SKIP() << "the ViTPose weights are not present";
        }
        VitPoseModel model(weights().value());
        const auto pixels = crops({ 0 });
        EXPECT_THROW(static_cast<void>(model.submit(pixels, 2)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(model.submit(std::span(pixels).first(10), 1)), std::invalid_argument);
        EXPECT_TRUE(model.submit(pixels, 1));
    }

    TEST(VitPoseDiagnose, NamesAMissingTensorAndRefusesAnotherNetwork)
    {
        if (!vitpose_present()) {
            GTEST_SKIP() << "the ViTPose weights are not present";
        }
        auto broken = weights().value();
        std::erase_if(broken.tensors, [](const auto& tensor) { return tensor.spec().name == "head.deconv2.weight"; });
        EXPECT_NE(VitPoseModel::diagnose(broken).find("head.deconv2.weight"), std::string::npos);
        EXPECT_THROW(VitPoseModel model(broken), std::invalid_argument);
        EXPECT_FALSE(VitPoseModel::diagnose(Kakshya::TensorSet {}).empty());
        EXPECT_TRUE(VitPoseModel::diagnose(weights().value()).empty());
    }

}

} // namespace MayaFlux::Test
