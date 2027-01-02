#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Kakshya/Semantic/TensorContainer.hpp"

#include "../../support/gpu_dispatch_test_support.hpp"
#include "trackon2_support.hpp"

#include "MayaFlux/Yantra/Inference/Models/DinoV2Model.hpp"
#include "MayaFlux/Yantra/Inference/Models/TrackOnModel.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::trackon_weights, ::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace TrackOn;
    using Kakshya::TensorSet;
    using Kinesis::Vision::TrackResult;
    using Yantra::DinoV2Model;
    using Yantra::TrackOnModel;

    class TrackOnModelGpuTest : public GpuDispatch::GpuDispatchFixture<true> { };

    std::vector<TrackResult> step(TrackOnModel& model, uint32_t frame)
    {
        EXPECT_TRUE(model.submit(clip_planes(frame)));
        while (!model.ready()) {
            std::this_thread::yield();
        }
        return model.collect().value_or(std::vector<TrackResult> {});
    }

    std::vector<std::vector<TrackResult>> run_clip(TrackOnModel& model)
    {
        std::vector<std::vector<TrackResult>> out;
        model.add_points(normalised_points(0, k_early));
        for (uint32_t frame = 0; frame < k_frames; ++frame) {
            if (frame == k_late_frame) {
                model.add_points(normalised_points(k_early, k_points - k_early));
            }
            out.push_back(step(model, frame));
        }
        return out;
    }

    TEST_F(TrackOnModelGpuTest, FeaturePlanesMatchTheTorchReading)
    {
        const auto want = trackon_fixture("trackon2_reference_features.f32");
        if (!trackon_present() || want.empty()) {
            GTEST_SKIP() << "the Track-On2 weights or the reference fixture are not present";
        }
        DinoV2Model trunk(*backbone());
        TrackOnModel model(trunk, *checkpoint());
        model.add_points(normalised_points(0, 1));
        static_cast<void>(step(model, 0));

        size_t at = 0;
        for (uint32_t plane = 0; plane < TrackOnModel::feature_planes; ++plane) {
            const auto values = model.features(plane);
            float worst = 0.0F;
            for (size_t i = 0; i < values.size(); i += k_feature_step, ++at) {
                ASSERT_LT(at, want.size());
                worst = std::max(worst, std::abs(values[i] - want[at]) - 2.0e-3F * std::abs(want[at]));
            }
            EXPECT_LT(worst, 1.0e-2F) << "plane " << plane;
        }
        EXPECT_EQ(at, want.size());
    }

    TEST_F(TrackOnModelGpuTest, EveryFeaturePlaneIsATensorHeldOnTheDeviceThatReadsAsFeaturesDoes)
    {
        if (!trackon_present()) {
            GTEST_SKIP() << "the Track-On2 weights are not present";
        }
        DinoV2Model trunk(*backbone());
        TrackOnModel model(trunk, *checkpoint());
        EXPECT_EQ(model.feature_plane(0), nullptr);

        model.add_points(normalised_points(0, 1));
        static_cast<void>(step(model, 0));

        for (uint32_t plane = 0; plane < TrackOnModel::feature_planes; ++plane) {
            const auto held = model.feature_plane(plane);
            ASSERT_NE(held, nullptr) << plane;
            EXPECT_TRUE(held->is_held()) << plane;
            const auto& spec = held->get_data().spec();
            EXPECT_EQ(spec.name, "features_" + std::to_string(plane));
            ASSERT_EQ(spec.shape.size(), 3U) << plane;
            EXPECT_EQ(spec.shape[0], 256U) << plane;

            const auto values = held->get_data().to_vector<float>();
            ASSERT_TRUE(values.has_value()) << plane;
            EXPECT_EQ(*values, model.features(plane)) << plane;
        }
        EXPECT_THROW(static_cast<void>(model.feature_plane(TrackOnModel::feature_planes)), std::invalid_argument);

        const auto kept = model.feature_plane(3);
        EXPECT_NE(kept->device_work(), nullptr) << "another model can take it where it lies";
        const auto before = model.features(3);
        static_cast<void>(step(model, 1));
        EXPECT_NE(model.features(3), before);
        EXPECT_EQ(*kept->get_data().to_vector<float>(), before) << "the next frame writes elsewhere";
    }

    TEST_F(TrackOnModelGpuTest, TracksThroughAHiddenFrameAndALateJoinAsTheTorchReadingDoes)
    {
        const auto want = trackon_fixture("trackon2_reference_tracks.f32");
        if (!trackon_present() || want.empty()) {
            GTEST_SKIP() << "the Track-On2 weights or the reference fixture are not present";
        }
        DinoV2Model trunk(*backbone());
        TrackOnModel model(trunk, *checkpoint());
        const auto frames = run_clip(model);
        for (uint32_t frame = 0; frame < k_frames; ++frame) {
            expect_frame(frames[frame], want, frame);
        }

        EXPECT_FALSE(frames[k_hidden_frame][0].tracked);
        EXPECT_TRUE(frames[k_hidden_frame + 1][0].tracked);
        EXPECT_EQ(frames[k_hidden_frame + 1][0].age, k_hidden_frame);
        EXPECT_EQ(frames[0][0].previous, frames[0][0].position);
        EXPECT_EQ(frames[1][0].previous, frames[0][0].position);
        EXPECT_EQ(frames[k_hidden_frame][0].previous, frames[k_hidden_frame][0].position) << "a guess is not a motion";
        EXPECT_EQ(frames[k_hidden_frame + 1][0].previous, frames[k_hidden_frame + 1][0].position) << "nor is the way back from one";
        EXPECT_EQ(frames[k_late_frame][k_early].previous, frames[k_late_frame][k_early].position);
        EXPECT_EQ(frames[k_late_frame][k_early].age, 0U);
    }

    TEST_F(TrackOnModelGpuTest, TheBackboneMayGoOnceTheTrackerIsMade)
    {
        const auto want = trackon_fixture("trackon2_reference_tracks.f32");
        if (!trackon_present() || want.empty()) {
            GTEST_SKIP() << "the Track-On2 weights or the reference fixture are not present";
        }
        auto trunk = std::make_unique<DinoV2Model>(*backbone());
        TrackOnModel model(*trunk, *checkpoint());
        trunk.reset();
        GpuDispatch::flush_retired_resources();
        model.add_points(normalised_points(0, k_early));
        expect_frame(step(model, 0), want, 0);
    }

    TEST_F(TrackOnModelGpuTest, SupportPointsAreTrackedAsTheTorchReadingTracksThemAndNeverReturned)
    {
        const auto want = trackon_fixture("trackon2_reference_support.f32");
        if (!trackon_present() || want.empty()) {
            GTEST_SKIP() << "the Track-On2 weights or the reference fixture are not present";
        }
        ASSERT_EQ(want.size(), static_cast<size_t>(k_frames) * k_early * 3);
        DinoV2Model trunk(*backbone());
        TrackOnModel model(trunk, *checkpoint());
        model.set_support_grid(4);
        model.add_points(normalised_points(0, k_early));
        EXPECT_EQ(model.point_count(), k_early);
        for (uint32_t frame = 0; frame < k_frames; ++frame) {
            const auto tracks = step(model, frame);
            ASSERT_EQ(tracks.size(), k_early) << frame;
            for (size_t n = 0; n < k_early; ++n) {
                const float* row = want.data() + (static_cast<size_t>(frame) * k_early + n) * 3;
                EXPECT_NEAR(tracks[n].position.x * k_width, row[0] * k_width, 0.25F) << frame << " " << n;
                EXPECT_NEAR(tracks[n].position.y * k_height, row[1] * k_height, 0.25F) << frame << " " << n;
                EXPECT_NEAR(1.0F - tracks[n].error, row[2], 0.05F) << frame << " " << n;
                EXPECT_EQ(tracks[n].id, n + 1);
            }
        }
        EXPECT_EQ(model.point_count(), k_early);
    }

    TEST_F(TrackOnModelGpuTest, SupportPointsTakeNothingFromTheLimitAndAreChosenBeforeAnyPoint)
    {
        if (!trackon_present()) {
            GTEST_SKIP() << "the Track-On2 weights are not present";
        }
        DinoV2Model trunk(*backbone());
        TrackOnModel model(trunk, *checkpoint());
        EXPECT_THROW(model.set_support_grid(TrackOnModel::max_support_side + 1), std::invalid_argument);
        model.set_support_grid(TrackOnModel::max_support_side);
        const std::vector<glm::vec2> full(TrackOnModel::max_points, glm::vec2 { 0.5F, 0.5F });
        model.add_points(full);
        EXPECT_THROW(model.set_support_grid(0), std::logic_error);
        EXPECT_THROW(model.add_points(std::vector<glm::vec2> { { 0.1F, 0.1F } }), std::invalid_argument);

        EXPECT_EQ(step(model, 0).size(), TrackOnModel::max_points);
        EXPECT_EQ(step(model, 1).size(), TrackOnModel::max_points);

        model.reset();
        EXPECT_NO_THROW(model.set_support_grid(1));
        model.add_points(normalised_points(0, 2));
        const auto tracks = step(model, 0);
        ASSERT_EQ(tracks.size(), 2U);
        EXPECT_EQ(tracks[1].id, 2U);
        EXPECT_EQ(tracks[1].age, 0U);
    }

    TEST_F(TrackOnModelGpuTest, AfterAResetNothingOfTheEarlierClipIsRemembered)
    {
        if (!trackon_present()) {
            GTEST_SKIP() << "the Track-On2 weights are not present";
        }
        DinoV2Model trunk(*backbone());
        TrackOnModel model(trunk, *checkpoint());
        const auto first = run_clip(model);

        ASSERT_TRUE(model.submit(clip_planes(0)));
        model.reset();
        EXPECT_EQ(model.point_count(), 0U);
        EXPECT_TRUE(model.ready());
        EXPECT_FALSE(model.collect().has_value());

        const auto second = run_clip(model);
        for (uint32_t frame = 0; frame < k_frames; ++frame) {
            ASSERT_EQ(first[frame].size(), second[frame].size());
            for (size_t n = 0; n < first[frame].size(); ++n) {
                EXPECT_NEAR(first[frame][n].position.x, second[frame][n].position.x, 1.0e-5F) << frame << " " << n;
                EXPECT_NEAR(first[frame][n].position.y, second[frame][n].position.y, 1.0e-5F) << frame << " " << n;
                EXPECT_NEAR(first[frame][n].error, second[frame][n].error, 1.0e-4F) << frame << " " << n;
                EXPECT_EQ(first[frame][n].age, second[frame][n].age);
            }
        }
    }

    TEST_F(TrackOnModelGpuTest, RefusesWhatItCannotRunAndKeepsItsPoints)
    {
        if (!trackon_present()) {
            GTEST_SKIP() << "the Track-On2 weights are not present";
        }
        DinoV2Model trunk(*backbone());
        TrackOnModel model(trunk, *checkpoint());

        EXPECT_FALSE(model.collect().has_value());
        EXPECT_THROW(static_cast<void>(model.features(0)), std::logic_error);
        EXPECT_THROW(static_cast<void>(model.features(TrackOnModel::feature_planes)), std::invalid_argument);

        ASSERT_TRUE(model.submit(clip_planes(0)));
        const auto nothing = model.collect();
        ASSERT_TRUE(nothing.has_value());
        EXPECT_TRUE(nothing->empty());

        const std::vector<glm::vec2> too_many(TrackOnModel::max_points + 1, glm::vec2 { 0.5F, 0.5F });
        EXPECT_THROW(model.add_points(too_many), std::invalid_argument);
        EXPECT_EQ(model.point_count(), 0U);

        EXPECT_THROW(static_cast<void>(model.submit(std::vector<float>(17, 0.0F))), std::invalid_argument);

        model.add_points(normalised_points(0, 2));
        ASSERT_TRUE(model.submit(clip_planes(0)));
        EXPECT_FALSE(model.submit(clip_planes(1)));
        model.add_points(normalised_points(2, 1));
        while (!model.ready()) {
            std::this_thread::yield();
        }
        const auto tracks = model.collect();
        ASSERT_TRUE(tracks.has_value());
        EXPECT_EQ(tracks->size(), 2U);
        EXPECT_EQ(model.point_count(), 3U);
        EXPECT_EQ(step(model, 1).size(), 3U);
    }

    TEST_F(TrackOnModelGpuTest, ACheckpointMissingATensorOrOfAnotherShapeIsNamed)
    {
        if (!trackon_present()) {
            GTEST_SKIP() << "the Track-On2 weights are not present";
        }
        const auto& weights = *checkpoint();
        EXPECT_TRUE(TrackOnModel::diagnose(weights).empty());
        for (const std::string_view dropped : { "t_embedding", "backbone.vit_encoder.interactions.2.injector.gamma",
                 "memory_attention.2.mha.in_proj_weight", "backbone.vit_encoder.interactions.3.extra_extractors.1.ffn.fc2.bias" }) {
            TensorSet damaged = weights;
            std::erase_if(damaged.tensors, [&](const Kakshya::TensorData& tensor) { return tensor.spec().name == dropped; });
            ASSERT_EQ(damaged.tensors.size() + 1, weights.tensors.size()) << dropped;
            EXPECT_NE(TrackOnModel::diagnose(damaged).find(std::string(dropped)), std::string::npos) << dropped;
        }
        EXPECT_FALSE(TrackOnModel::diagnose(*backbone()).empty());
        EXPECT_FALSE(TrackOnModel::diagnose(TensorSet {}).empty());
    }

}
} // namespace MayaFlux::Test
