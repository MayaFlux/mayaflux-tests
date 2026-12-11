#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../../support/vision_test_support.hpp"
#include "vitpose_support.hpp"

#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/Yantra/Analyzers/PoseAnalyzer.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationRegistry.hpp"
#include "MayaFlux/Yantra/Workflows/Vision/VisionMatrix.hpp"
#include "../../support/pose_test_support.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vitpose_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test::Vision {

namespace KV = MayaFlux::Kinesis::Vision;
using Yantra::PoseAnalyzer;
using Yantra::PoseAnalyzerConfig;

namespace {

    class PoseAnalyzerGpuTest : public VisionGpuFixture {
    protected:
        void SetUp() override
        {
            if (!VitPose::vitpose_present()) {
                GTEST_SKIP() << "the ViTPose weights are not present";
            }
            VisionGpuFixture::SetUp();
        }

        static ImageHandle frame()
        {
            return rgba_image(VitPose::k_frame_w, VitPose::k_frame_h, VitPose::frame_rgba());
        }
    };

    PoseAnalyzerConfig named(size_t index)
    {
        PoseAnalyzerConfig config;
        config.boxes = { VitPose::box(index) };
        return config;
    }

    std::vector<People::Pose> poses_of(const KV::VisionAnalysis& analysis)
    {
        return People::poses_in(analysis.assembly);
    }

    void expect_same(const std::vector<People::Pose>& a, const std::vector<People::Pose>& b, float tolerance)
    {
        ASSERT_EQ(a.size(), b.size());
        for (size_t p = 0; p < a.size(); ++p) {
            for (size_t j = 0; j < KV::joint_count; ++j) {
                EXPECT_NEAR(a[p].joints[j].position.x, b[p].joints[j].position.x, tolerance) << "joint " << j;
                EXPECT_NEAR(a[p].joints[j].position.y, b[p].joints[j].position.y, tolerance) << "joint " << j;
            }
        }
    }

    std::optional<KV::VisionAnalysis> step_to_end(PoseAnalyzer& analyzer, const ImageHandle& image)
    {
        auto result = analyzer.advance(image);
        while (!result) {
            std::this_thread::yield();
            result = analyzer.advance(image);
        }
        return result;
    }

    TEST_F(PoseAnalyzerGpuTest, NamedBoxGivesOnePoseWithThatBox)
    {
        PoseAnalyzer analyzer(named(0));
        const auto analysis = analyzer.analyze_pose(frame());
        ASSERT_TRUE(analysis.pose);
        EXPECT_EQ(analysis.pose->frame_size, (glm::uvec2 { VitPose::k_frame_w, VitPose::k_frame_h }));
        ASSERT_EQ(People::poses_in(analysis.assembly).size(), 1U);
        const auto pose = People::poses_in(analysis.assembly).front();
        EXPECT_EQ(pose.id, 1U);
        EXPECT_FLOAT_EQ(pose.box.min.x, VitPose::box(0).min.x);
        EXPECT_FLOAT_EQ(pose.box.height(), VitPose::box(0).height());
        EXPECT_GE(std::ranges::count_if(pose.joints, [](const auto& joint) { return joint.visible; }), 10);
        EXPECT_TRUE(analysis.pose->motion.empty());

        ASSERT_NE(analysis.pose->heatmaps, nullptr);
        EXPECT_TRUE(analysis.pose->heatmaps->is_held());
        const auto& maps = analysis.pose->heatmaps->get_data();
        EXPECT_EQ(maps.spec().name, "heatmaps");
        EXPECT_EQ(maps.spec().shape, (std::vector<uint64_t> { 1, KV::joint_count, Yantra::VitPoseModel::heatmap_height, Yantra::VitPoseModel::heatmap_width }));
        const auto values = maps.to_vector<float>();
        ASSERT_TRUE(values.has_value());
        const size_t cells = static_cast<size_t>(Yantra::VitPoseModel::heatmap_height) * Yantra::VitPoseModel::heatmap_width;
        for (size_t joint = 0; joint < KV::joint_count; ++joint) {
            if (!pose.joints[joint].visible) {
                continue;
            }
            const auto peak = *std::max_element(values->begin() + static_cast<std::ptrdiff_t>(joint * cells),
                values->begin() + static_cast<std::ptrdiff_t>((joint + 1) * cells));
            EXPECT_GT(peak, 0.0F) << joint;
        }
    }

    TEST_F(PoseAnalyzerGpuTest, JointsMatchTheModelsOwnCoordinatesThroughTheCropShader)
    {
        const auto reference = VitPose::vitpose_fixture("vitpose_reference_joints.f32");
        ASSERT_EQ(reference.size(), VitPose::k_boxes * KV::joint_count * 4);

        Yantra::VitPoseModel model(VitPose::weights().value());
        const auto pixels = VitPose::crop_planes(1);
        ASSERT_TRUE(model.submit(pixels, 1));
        while (!model.ready()) {
            std::this_thread::yield();
        }
        const auto direct = model.collect();
        ASSERT_TRUE(direct);
        ASSERT_EQ(direct->size(), 1U);

        auto config = named(1);
        config.min_confidence = 0.0F;
        config.min_joints = 0;
        PoseAnalyzer analyzer(config);
        const auto poses = poses_of(analyzer.analyze_pose(frame()));
        ASSERT_EQ(poses.size(), 1U);

        const glm::uvec2 size { VitPose::k_frame_w, VitPose::k_frame_h };
        const auto crop = KV::pose_crop(VitPose::box(1), size);
        size_t compared = 0;
        for (size_t j = 0; j < KV::joint_count; ++j) {
            if (reference[(KV::joint_count + j) * 4 + 3] == 0.0F) {
                continue;
            }
            ++compared;
            const auto want = KV::pose_to_frame(crop, { (*direct)[0][j].x, (*direct)[0][j].y }, size);
            EXPECT_NEAR(poses[0].joints[j].position.x, want.x, 0.005F) << "joint " << j;
            EXPECT_NEAR(poses[0].joints[j].position.y, want.y, 0.005F) << "joint " << j;
        }
        EXPECT_GT(compared, 10U);
    }

    TEST_F(PoseAnalyzerGpuTest, FindsAPersonWithNoBoxAndFollowsThem)
    {
        PoseAnalyzer analyzer;
        const auto image = frame();
        const auto first = poses_of(analyzer.analyze_pose(image));
        ASSERT_EQ(first.size(), 1U);
        EXPECT_NEAR(first[0].joints[0].position.x, 240.0F / 640.0F, 0.04F);
        EXPECT_NEAR(first[0].joints[0].position.y, 102.0F / 480.0F, 0.04F);

        const auto second = poses_of(analyzer.analyze_pose(image));
        ASSERT_EQ(second.size(), 1U);
        EXPECT_EQ(second[0].id, first[0].id);
        EXPECT_LT(second[0].box.area(), first[0].box.area());
        EXPECT_NEAR(second[0].joints[0].position.x, first[0].joints[0].position.x, 0.03F);
    }

    TEST_F(PoseAnalyzerGpuTest, UnreachableConfidenceReportsNobody)
    {
        auto config = named(0);
        config.min_confidence = 2.0F;
        PoseAnalyzer analyzer(config);
        const auto analysis = analyzer.analyze_pose(frame());
        ASSERT_TRUE(analysis.pose);
        EXPECT_TRUE(People::poses_in(analysis.assembly).empty());
    }

    TEST_F(PoseAnalyzerGpuTest, ElementsAreUsedOnlyWhenAskedAndTheLargestFirst)
    {
        KV::VisionAnalysis found;
        found.assembly = Kinesis::Vision::make_vision_assembly();
        MayaFlux::Test::Vision::add_elements(*found.assembly,
            std::vector<Kinesis::AABB2D> { { .min = { 0.7F, 0.7F }, .max = { 0.7F + 0.1F, 0.7F + 0.1F } }, VitPose::box(0) }, {});

        PoseAnalyzer ignoring;
        const auto searched = poses_of(ignoring.analyze_pose(frame(), found));
        ASSERT_EQ(searched.size(), 1U);
        EXPECT_FLOAT_EQ(searched[0].box.min.x, 0.0F);
        EXPECT_FLOAT_EQ(searched[0].box.height(), 1.0F);

        PoseAnalyzerConfig config;
        config.from_analysis = true;
        PoseAnalyzer taking(config);
        const auto analysis = taking.analyze_pose(frame(), found);
        ASSERT_EQ(poses_of(analysis).size(), 1U);
        EXPECT_FLOAT_EQ(poses_of(analysis)[0].box.min.x, VitPose::box(0).min.x);
        EXPECT_EQ(Kinesis::Vision::vision_boxes(analysis.assembly).size(), 2U);
    }

    TEST_F(PoseAnalyzerGpuTest, ChainMergesWithTheAnalyzersFacetFromAContainer)
    {
        KV::VisionQuery query;
        query.intents = KV::VisionIntent::FindElements;
        auto matrix = Yantra::Vision::VisionMatrix::create(query);
        matrix->create_operation<PoseAnalyzer>("pose", named(0));

        const std::shared_ptr<Kakshya::SignalSourceContainer> container = as_container(frame());
        const auto out = matrix->with(Yantra::ContainerIO { container, container })
                             .then<Yantra::VisionAnalyzer, std::shared_ptr<Kakshya::MeshAssemblyContainer>>("analyze")
                             .then<PoseAnalyzer>("pose")
                             .to_io();
        const auto* analysis = out.facets.get<KV::VisionAnalysis>();
        ASSERT_NE(analysis, nullptr);
        EXPECT_FALSE(Kinesis::Vision::vision_boxes(analysis->assembly).empty());
        PoseAnalyzer direct(named(0));
        expect_same(poses_of(*analysis), poses_of(direct.analyze_pose(frame())), 0.005F);
    }

    TEST_F(PoseAnalyzerGpuTest, NullImageLeavesTheAnalysisAlone)
    {
        PoseAnalyzer analyzer(named(0));
        EXPECT_FALSE(analyzer.analyze_pose(nullptr).pose);
        const auto stepped = analyzer.advance(nullptr);
        ASSERT_TRUE(stepped);
        EXPECT_FALSE(stepped->pose);
        EXPECT_FALSE(analyzer.busy());
    }

    TEST_F(PoseAnalyzerGpuTest, AdvanceGivesWhatAnalyzeGives)
    {
        PoseAnalyzer blocking(named(0));
        PoseAnalyzer stepping(named(0));
        const auto image = frame();
        const auto want = poses_of(blocking.analyze_pose(image));
        EXPECT_FALSE(stepping.advance(image));
        EXPECT_TRUE(stepping.busy());
        const auto got = step_to_end(stepping, image);
        EXPECT_FALSE(stepping.busy());
        expect_same(poses_of(*got), want, 1e-5F);
    }

    TEST_F(PoseAnalyzerGpuTest, ConfigEditedInFlightAppliesToTheNextRun)
    {
        PoseAnalyzer analyzer(named(0));
        const auto image = frame();
        EXPECT_FALSE(analyzer.advance(image));
        edit_config<PoseAnalyzerConfig>(analyzer, [](auto& c) {
            c.boxes = { VitPose::box(1) };
            c.min_confidence = 2.0F;
        });
        const auto first = step_to_end(analyzer, image);
        ASSERT_EQ(poses_of(*first).size(), 1U);
        EXPECT_FLOAT_EQ(poses_of(*first)[0].box.min.x, VitPose::box(0).min.x);
        EXPECT_TRUE(poses_of(analyzer.analyze_pose(image)).empty());
    }

    TEST_F(PoseAnalyzerGpuTest, ResetAndDestructionInFlightDoNotCrashAndResetRestartsIds)
    {
        const auto image = frame();
        {
            PoseAnalyzer analyzer(named(0));
            EXPECT_EQ(poses_of(analyzer.analyze_pose(image)).at(0).id, 1U);
            edit_config<PoseAnalyzerConfig>(analyzer, [](auto& c) { c.boxes = { VitPose::box(1) }; });
            EXPECT_EQ(poses_of(analyzer.analyze_pose(image)).at(0).id, 2U);
            EXPECT_FALSE(analyzer.advance(image));
            analyzer.reset();
            EXPECT_FALSE(analyzer.busy());
            EXPECT_EQ(poses_of(analyzer.analyze_pose(image)).at(0).id, 1U);
            EXPECT_FALSE(analyzer.advance(image));
        }
        PoseAnalyzer again(named(0));
        EXPECT_EQ(poses_of(again.analyze_pose(image)).size(), 1U);
    }

    TEST_F(PoseAnalyzerGpuTest, MaxPeopleZeroWithNoNamedBoxRunsNothing)
    {
        PoseAnalyzerConfig config;
        config.max_people = 0;
        PoseAnalyzer analyzer(config);
        const auto stepped = analyzer.advance(frame());
        ASSERT_TRUE(stepped);
        ASSERT_TRUE(stepped->pose);
        EXPECT_TRUE(People::poses_in(stepped->assembly).empty());
        EXPECT_FALSE(analyzer.busy());
    }

    TEST_F(PoseAnalyzerGpuTest, MissingWeightsThrowNamingThePath)
    {
        PoseAnalyzerConfig config;
        config.weights_path = "no/such/pose.safetensors";
        PoseAnalyzer analyzer(config);
        try {
            static_cast<void>(analyzer.analyze_pose(frame()));
            FAIL() << "no weights, no error";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("no/such/pose.safetensors"), std::string::npos);
        }
        EXPECT_FALSE(analyzer.busy());
    }

    TEST(PoseRegistration, IsAModelOperationNotADefaultOne)
    {
        const auto named_pose = [](const Yantra::OperationRegistry& registry) {
            return std::ranges::count_if(registry.entries(), [](const auto& entry) {
                return entry.name.find("PoseAnalyzer") != std::string::npos;
            });
        };
        auto registry = Yantra::make_default_registry();
        EXPECT_EQ(named_pose(registry), 0);
        Yantra::add_model_operations(registry);
        EXPECT_EQ(named_pose(registry), 1);
    }

}

} // namespace MayaFlux::Test::Vision
