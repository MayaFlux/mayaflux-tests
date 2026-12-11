#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Kakshya/Semantic/TensorContainer.hpp"

#include "../../support/vision_test_support.hpp"
#include "trackon2_support.hpp"

#include <random>

#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/Yantra/Workflows/Vision/VisionMatrix.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::trackon_weights, ::MayaFlux::Test::Meta::Capability::dinov2_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test::Vision {

namespace KV = MayaFlux::Kinesis::Vision;
using Yantra::VisionAnalyzer;

namespace {

    class TrackOnVisionLaneTest : public VisionGpuFixture { };

    ImageHandle clip_image(uint32_t t)
    {
        const auto width = static_cast<uint32_t>(TrackOn::k_width);
        const auto height = static_cast<uint32_t>(TrackOn::k_height);
        std::vector<float> pixels(static_cast<size_t>(width) * height * 4);
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                const auto rgb = TrackOn::clip_pixel(t, x, y);
                const size_t at = (static_cast<size_t>(y) * width + x) * 4;
                std::copy_n(rgb.begin(), 3, pixels.begin() + static_cast<std::ptrdiff_t>(at));
                pixels[at + 3] = 1.0F;
            }
        }
        return rgba_image(width, height, pixels);
    }

    KV::VisionQuery appearance(std::vector<glm::vec2> points)
    {
        KV::VisionQuery query;
        query.intents = KV::VisionIntent::TrackObjects;
        query.track_objects = KV::TrackObjectsParams { .appearance = KV::AppearanceTrackParams { .points = std::move(points), .support_grid = 0 } };
        return query;
    }

    std::vector<KV::TrackResult> tracks_of(const KV::VisionAnalysis& analysis)
    {
        return Kinesis::Vision::vision_tracks(analysis.assembly);
    }

    /** A frame that shows nothing of the clip, as a camera may deliver before it settles. */
    ImageHandle noise_image(uint32_t seed)
    {
        const auto width = static_cast<uint32_t>(TrackOn::k_width);
        const auto height = static_cast<uint32_t>(TrackOn::k_height);
        std::mt19937 engine(seed);
        std::uniform_real_distribution<float> draw(0.0F, 1.0F);
        std::vector<float> pixels(static_cast<size_t>(width) * height * 4, 1.0F);
        for (size_t i = 0; i < pixels.size(); ++i) {
            if (i % 4 != 3) {
                pixels[i] = draw(engine);
            }
        }
        return rgba_image(width, height, pixels);
    }

    KV::VisionQuery detected(uint32_t confirm_after)
    {
        auto query = appearance({});
        query.track_objects->appearance->support_grid = KV::AppearanceTrackParams {}.support_grid;
        query.track_objects->peaks = { .threshold = 0.05F, .nms_radius = 24 };
        query.track_objects->appearance->confirm_after = confirm_after;
        return query;
    }

    size_t visible_in(const std::vector<KV::TrackResult>& tracks)
    {
        return static_cast<size_t>(std::ranges::count_if(tracks, [](const auto& track) { return track.tracked; }));
    }

}

TEST_F(TrackOnVisionLaneTest, TheLaneTracksAFrameImageAsTheTorchReadingDoesAndAppendedPointsJoin)
{
    const auto want = TrackOn::trackon_fixture("trackon2_reference_tracks.f32");
    if (!TrackOn::trackon_present() || want.empty()) {
        GTEST_SKIP() << "the Track-On2 weights or the reference fixture are not present";
    }
    VisionAnalyzer analyzer(analyzer_config(appearance(TrackOn::normalised_points(0, TrackOn::k_early))));
    for (uint32_t frame = 0; frame < TrackOn::k_frames; ++frame) {
        if (frame == TrackOn::k_late_frame) {
            analyzer.set_config(analyzer_config(appearance(TrackOn::normalised_points(0, TrackOn::k_points))));
        }
        const auto analysis = analyzer.analyze_vision(clip_image(frame));
        EXPECT_FALSE(analysis.detect_features.has_value());
        TrackOn::expect_frame(tracks_of(analysis), want, frame);
    }
}

TEST_F(TrackOnVisionLaneTest, ChangingTheSupportGridStartsAgainAndTheLaneFollowsTheReadingThatHasIt)
{
    const auto want = TrackOn::trackon_fixture("trackon2_reference_support.f32");
    if (!TrackOn::trackon_present() || want.empty()) {
        GTEST_SKIP() << "the Track-On2 weights or the reference fixture are not present";
    }
    VisionAnalyzer analyzer(analyzer_config(appearance(TrackOn::normalised_points(0, TrackOn::k_early))));
    static_cast<void>(analyzer.analyze_vision(clip_image(0)));
    static_cast<void>(analyzer.analyze_vision(clip_image(0)));

    auto query = appearance(TrackOn::normalised_points(0, TrackOn::k_early));
    query.track_objects->appearance->support_grid = 4;
    analyzer.set_config(analyzer_config(query));
    for (uint32_t frame = 0; frame < TrackOn::k_frames; ++frame) {
        const auto tracks = tracks_of(analyzer.analyze_vision(clip_image(frame)));
        ASSERT_EQ(tracks.size(), TrackOn::k_early) << frame;
        for (size_t n = 0; n < tracks.size(); ++n) {
            const float* row = want.data() + (static_cast<size_t>(frame) * TrackOn::k_early + n) * 3;
            EXPECT_NEAR(tracks[n].position.x * TrackOn::k_width, row[0] * TrackOn::k_width, 0.25F) << frame << " " << n;
            EXPECT_NEAR(tracks[n].position.y * TrackOn::k_height, row[1] * TrackOn::k_height, 0.25F) << frame << " " << n;
            EXPECT_NEAR(1.0F - tracks[n].error, row[2], 0.05F) << frame << " " << n;
        }
    }
}

TEST_F(TrackOnVisionLaneTest, AListThatDoesNotExtendTheOldOneStartsAgainAndSoDoesReset)
{
    if (!TrackOn::trackon_present()) {
        GTEST_SKIP() << "the Track-On2 weights are not present";
    }
    const auto frame = clip_image(0);
    VisionAnalyzer analyzer(analyzer_config(appearance(TrackOn::normalised_points(0, 3))));
    static_cast<void>(analyzer.analyze_vision(frame));
    auto again = tracks_of(analyzer.analyze_vision(frame));
    ASSERT_EQ(again.size(), 3U);
    EXPECT_EQ(again[0].age, 1U);

    analyzer.set_config(analyzer_config(appearance(TrackOn::normalised_points(3, 2))));
    const auto replaced = tracks_of(analyzer.analyze_vision(frame));
    ASSERT_EQ(replaced.size(), 2U);
    EXPECT_EQ(replaced[0].id, 1U);
    EXPECT_EQ(replaced[0].age, 0U);
    EXPECT_NEAR(replaced[0].position.x * TrackOn::k_width, TrackOn::k_pixels[3].x, 2.0F);

    analyzer.reset();
    const auto after = tracks_of(analyzer.analyze_vision(frame));
    ASSERT_EQ(after.size(), 2U);
    EXPECT_EQ(after[0].age, 0U);
}

TEST_F(TrackOnVisionLaneTest, WithoutPointsItFollowsDetectedKeypointsAndReportsNoDetection)
{
    if (!TrackOn::trackon_present()) {
        GTEST_SKIP() << "the Track-On2 weights are not present";
    }
    VisionAnalyzer analyzer(analyzer_config(appearance({})));
    const auto first = tracks_of(analyzer.analyze_vision(clip_image(0)));
    ASSERT_FALSE(first.empty());
    ASSERT_LE(first.size(), 256U);

    const auto second = analyzer.analyze_vision(clip_image(1));
    EXPECT_FALSE(second.detect_features.has_value());
    const auto moved = tracks_of(second);
    ASSERT_EQ(moved.size(), first.size());

    size_t followed = 0;
    for (size_t n = 0; n < moved.size(); ++n) {
        const auto shift = moved[n].position - first[n].position;
        followed += std::abs(shift.x * TrackOn::k_width - 7.0F) < 2.0F && std::abs(shift.y * TrackOn::k_height - 4.0F) < 2.0F ? 1 : 0;
    }
    EXPECT_GT(followed, moved.size() / 2) << followed << " of " << moved.size();
}

TEST_F(TrackOnVisionLaneTest, SteppedAnalysisGivesWhatABlockingOneGives)
{
    if (!TrackOn::trackon_present()) {
        GTEST_SKIP() << "the Track-On2 weights are not present";
    }
    const auto points = TrackOn::normalised_points(0, 4);
    VisionAnalyzer blocking(analyzer_config(appearance(points)));
    VisionAnalyzer stepped(analyzer_config(appearance(points)));

    for (uint32_t t = 0; t < 2; ++t) {
        const auto frame = clip_image(t);
        const auto want = tracks_of(blocking.analyze_vision(frame));
        std::optional<KV::VisionAnalysis> got;
        while (!(got = stepped.advance(frame))) {
            std::this_thread::yield();
        }
        const auto tracks = tracks_of(*got);
        ASSERT_EQ(tracks.size(), want.size());
        for (size_t n = 0; n < tracks.size(); ++n) {
            EXPECT_NEAR(tracks[n].position.x, want[n].position.x, 1.0e-5F);
            EXPECT_NEAR(tracks[n].position.y, want[n].position.y, 1.0e-5F);
        }
    }
}

TEST_F(TrackOnVisionLaneTest, ClassifyAndEmbedJoiningMidClipShareTheInputWithoutDisturbingEitherLane)
{
    const auto want = TrackOn::trackon_fixture("trackon2_reference_tracks.f32");
    if (!TrackOn::trackon_present() || want.empty()
        || !std::filesystem::exists("data/tensors/dinov2_vits14/dinov2_vits14_linear_head.pth")) {
        GTEST_SKIP() << "the Track-On2 weights, the classifier head or the reference fixture are not present";
    }
    auto both = [](std::vector<glm::vec2> points) {
        auto query = appearance(std::move(points));
        query.intents = KV::VisionIntent::TrackObjects | KV::VisionIntent::Classify | KV::VisionIntent::Embed;
        query.classify = KV::ClassifyParams { .top_k = 3 };
        query.embed = KV::EmbedParams {};
        return query;
    };
    KV::VisionQuery alone;
    alone.intents = KV::VisionIntent::Classify | KV::VisionIntent::Embed;
    alone.classify = KV::ClassifyParams { .top_k = 3 };
    alone.embed = KV::EmbedParams {};

    VisionAnalyzer analyzer(analyzer_config(appearance(TrackOn::normalised_points(0, TrackOn::k_early))));
    VisionAnalyzer reference(analyzer_config(alone));

    for (uint32_t frame = 0; frame < TrackOn::k_frames; ++frame) {
        const bool joined = frame >= TrackOn::k_late_frame;
        if (frame == TrackOn::k_late_frame) {
            analyzer.set_config(analyzer_config(both(TrackOn::normalised_points(0, TrackOn::k_points))));
        }
        const auto image = clip_image(frame);
        const auto analysis = analyzer.analyze_vision(image);
        TrackOn::expect_frame(tracks_of(analysis), want, frame);
        if (!joined) {
            continue;
        }
        const auto expected = reference.analyze_vision(image);
        ASSERT_TRUE(analysis.classify.has_value() && expected.classify.has_value());
        ASSERT_EQ(analysis.classify->top.size(), expected.classify->top.size());
        for (size_t n = 0; n < expected.classify->top.size(); ++n) {
            EXPECT_EQ(analysis.classify->top[n].first, expected.classify->top[n].first) << "frame " << frame;
            EXPECT_NEAR(analysis.classify->top[n].second, expected.classify->top[n].second, 1.0e-4F);
        }
        ASSERT_TRUE(analysis.embed && analysis.embed->embedding && expected.embed && expected.embed->embedding);
        const auto got = analysis.embed->embedding->to_vector<float>();
        const auto should = expected.embed->embedding->to_vector<float>();
        ASSERT_TRUE(got && should);
        EXPECT_LT(max_abs_diff(*got, *should), 1.0e-4F) << "frame " << frame;
    }
}

TEST_F(TrackOnVisionLaneTest, NamingPointsAfterDetectionStartsAgainFromTheNamedOnes)
{
    if (!TrackOn::trackon_present()) {
        GTEST_SKIP() << "the Track-On2 weights are not present";
    }
    const auto frame = clip_image(0);
    VisionAnalyzer analyzer(analyzer_config(appearance({})));
    ASSERT_GT(tracks_of(analyzer.analyze_vision(frame)).size(), 2U);

    analyzer.set_config(analyzer_config(appearance(TrackOn::normalised_points(1, 2))));
    const auto named = tracks_of(analyzer.analyze_vision(frame));
    ASSERT_EQ(named.size(), 2U);
    EXPECT_EQ(named[0].age, 0U);
    EXPECT_NEAR(named[0].position.x * TrackOn::k_width, TrackOn::k_pixels[1].x, 2.0F);

    analyzer.set_config(analyzer_config(appearance({})));
    EXPECT_GT(tracks_of(analyzer.analyze_vision(frame)).size(), 2U);
}

TEST_F(TrackOnVisionLaneTest, SteppingDetectedPointsKeepsTheirIdentitiesOnceDetectionStopsRunning)
{
    if (!TrackOn::trackon_present()) {
        GTEST_SKIP() << "the Track-On2 weights are not present";
    }
    VisionAnalyzer analyzer(analyzer_config(appearance({})));
    size_t count = 0;
    for (uint32_t t = 0; t < 4; ++t) {
        const auto frame = clip_image(t);
        std::optional<KV::VisionAnalysis> got;
        while (!(got = analyzer.advance(frame))) {
            std::this_thread::yield();
        }
        EXPECT_FALSE(got->detect_features.has_value()) << t;
        const auto tracks = tracks_of(*got);
        if (t == 0) {
            count = tracks.size();
            ASSERT_GT(count, 0U);
        }
        ASSERT_EQ(tracks.size(), count) << t;
        EXPECT_EQ(tracks.back().id, count) << t;
    }
}

TEST_F(TrackOnVisionLaneTest, TheMatrixFindsTheTrackerLaneAndNotTheDetectionThatSeedsIt)
{
    if (!TrackOn::trackon_present()) {
        GTEST_SKIP() << "the Track-On2 weights are not present";
    }
    auto query = appearance({});
    auto matrix = Yantra::Vision::VisionMatrix::create(query);
    matrix->execute(clip_image(0));

    const auto tracked = matrix->result(KV::VisionIntent::TrackObjects);
    ASSERT_TRUE(tracked);
    const auto* held = std::get_if<std::shared_ptr<Kakshya::MeshAssemblyContainer>>(&tracked->structured);
    ASSERT_NE(held, nullptr);
    EXPECT_TRUE(Kinesis::Vision::has_vision_source(*held, "tracks"));
    EXPECT_FALSE(matrix->result(KV::VisionIntent::DetectFeatures));
}

TEST_F(TrackOnVisionLaneTest, PointsDetectedOnAFrameThatIsNotTheSceneArePickedAgainAfterTheirTrial)
{
    if (!TrackOn::trackon_present()) {
        GTEST_SKIP() << "the Track-On2 weights are not present";
    }
    constexpr uint32_t trial = 4;
    const auto scene = clip_image(0);
    VisionAnalyzer analyzer(analyzer_config(detected(trial)));
    static_cast<void>(analyzer.analyze_vision(noise_image(1)));

    for (uint32_t n = 1; n < trial; ++n) {
        const auto tracks = tracks_of(analyzer.analyze_vision(scene));
        ASSERT_FALSE(tracks.empty()) << n;
        EXPECT_LT(visible_in(tracks) * 2, tracks.size()) << "points picked on noise should not be found in the scene";
    }
    static_cast<void>(analyzer.analyze_vision(scene));
    const auto again = tracks_of(analyzer.analyze_vision(scene));
    ASSERT_FALSE(again.empty());
    EXPECT_GT(visible_in(again) * 2, again.size());
    EXPECT_EQ(again.front().id, 1U);
}

TEST_F(TrackOnVisionLaneTest, APickThatHeldItsTrialIsKeptThroughALaterTotalOcclusion)
{
    if (!TrackOn::trackon_present()) {
        GTEST_SKIP() << "the Track-On2 weights are not present";
    }
    constexpr uint32_t trial = 3;
    const auto scene = clip_image(0);
    VisionAnalyzer analyzer(analyzer_config(detected(trial)));
    std::vector<KV::TrackResult> held;
    for (uint32_t n = 0; n <= trial; ++n) {
        held = tracks_of(analyzer.analyze_vision(scene));
    }
    ASSERT_FALSE(held.empty());
    ASSERT_GT(visible_in(held) * 2, held.size());

    for (uint32_t n = 0; n < 3 * trial; ++n) {
        ASSERT_EQ(tracks_of(analyzer.analyze_vision(noise_image(10 + n))).size(), held.size()) << n;
    }
    const auto back = tracks_of(analyzer.analyze_vision(scene));
    ASSERT_EQ(back.size(), held.size());
    EXPECT_GT(visible_in(back) * 2, back.size());
    EXPECT_GE(back.front().age, held.front().age);
}

TEST_F(TrackOnVisionLaneTest, NamedPointsAndADetectionWithNoTrialAreNeverPickedAgain)
{
    if (!TrackOn::trackon_present()) {
        GTEST_SKIP() << "the Track-On2 weights are not present";
    }
    const auto scene = clip_image(0);

    VisionAnalyzer kept(analyzer_config(detected(0)));
    const size_t picked = tracks_of(kept.analyze_vision(noise_image(1))).size();
    ASSERT_GT(picked, 0U);

    auto query = appearance(TrackOn::normalised_points(0, 3));
    query.track_objects->appearance->confirm_after = 2;
    VisionAnalyzer named(analyzer_config(query));
    static_cast<void>(named.analyze_vision(noise_image(2)));

    std::vector<KV::TrackResult> from_noise;
    std::vector<KV::TrackResult> from_names;
    for (uint32_t n = 0; n < 6; ++n) {
        from_noise = tracks_of(kept.analyze_vision(scene));
        from_names = tracks_of(named.analyze_vision(scene));
    }
    EXPECT_EQ(from_noise.size(), picked);
    EXPECT_LT(visible_in(from_noise) * 2, from_noise.size());
    ASSERT_EQ(from_names.size(), 3U);
    EXPECT_LT(visible_in(from_names), 2U);
}

TEST_F(TrackOnVisionLaneTest, TheFeaturePlanesOfTheLatestFrameAreInTheAnalysisAndOnlyForTheAppearanceTracker)
{
    if (!TrackOn::trackon_present()) {
        GTEST_SKIP() << "the Track-On2 weights are not present";
    }
    VisionAnalyzer analyzer(analyzer_config(appearance({ { 0.5F, 0.5F } })));
    const auto analysis = analyzer.analyze_vision(clip_image(0));

    ASSERT_EQ(analysis.track_features.size(), 5U);
    for (size_t plane = 0; plane < analysis.track_features.size(); ++plane) {
        ASSERT_NE(analysis.track_features[plane], nullptr) << plane;
        const auto& spec = analysis.track_features[plane]->get_data().spec();
        EXPECT_EQ(spec.name, "features_" + std::to_string(plane));
        ASSERT_EQ(spec.shape.size(), 3U) << plane;
        EXPECT_EQ(spec.shape[0], 256U) << plane;
    }
    EXPECT_GT(analysis.track_features[0]->get_data().spec().shape[1], analysis.track_features[3]->get_data().spec().shape[1]);

    KV::VisionQuery classical;
    classical.intents = KV::VisionIntent::TrackObjects;
    classical.track_objects = KV::TrackObjectsParams {};
    VisionAnalyzer plain(analyzer_config(classical));
    EXPECT_TRUE(plain.analyze_vision(clip_image(0)).track_features.empty());
}

} // namespace MayaFlux::Test::Vision
