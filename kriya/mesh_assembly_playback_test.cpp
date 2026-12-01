#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyMotionFrames.hpp"
#include "MayaFlux/Kriya/MotionReflow.hpp"

#include <glm/gtc/matrix_transform.hpp>

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::MeshAssemblyContainer;
    using Kakshya::MeshAssemblyLens;
    using Kakshya::MeshAssemblyLocals;
    using Kakshya::MeshAssemblyMotionFrames;

    /** Row 0 a parent, row 1 a camera under it. Nothing keyed until a test says so. */
    struct StillCamera {
        std::shared_ptr<MeshAssemblyContainer> assembly = std::make_shared<MeshAssemblyContainer>();
        size_t lens {};

        StillCamera()
        {
            lens = assembly->add_source({ .geometry = MeshAssemblyLens { .near = 0.5 }, .name = "lens" });
            const auto root = assembly->add_placement({ .name = "root" }).value();
            std::ignore = assembly->add_placement({ .name = "eye", .parent = root, .source = lens });
        }

        /** The parent shown from 0, hidden from 1. */
        void key_visibility() const
        {
            auto keys = Kinesis::TimedValues<float>::create(
                { .times = Kinesis::TimeSampling::acyclic({ 0.0, 1.0 }).value(),
                    .values = { 1.0F, 0.0F },
                    .default_mode = Kinesis::KeyInterpolation::Step });
            Kakshya::MeshAssemblyVisibility visibility;
            visibility.entries.push_back({ .row = 0, .visible = true, .keys = std::move(keys) });
            Facets facets;
            facets.set(std::move(visibility));
            assembly->set_facets(std::move(facets));
        }

        /** Near planes 1, 2 and 3 at half second steps. */
        [[nodiscard]] bool key_lens() const
        {
            std::vector<MeshAssemblyLens> lenses { { .near = 1.0 }, { .near = 2.0 }, { .near = 3.0 } };
            return assembly->set_lens_frames(lens,
                Kakshya::ResidentFrames<MeshAssemblyLens>::create(
                    Kinesis::TimeSampling::acyclic({ 0.0, 0.5, 1.0 }).value(), std::move(lenses)));
        }
    };

    TEST(MeshAssemblyPlaybackTest, NothingKeyedHasNoFrames)
    {
        const StillCamera still;

        EXPECT_EQ(MeshAssemblyMotionFrames::create(still.assembly, 0), nullptr);
    }

    TEST(MeshAssemblyPlaybackTest, KeyedVisibilityPlaysWithoutAMotion)
    {
        const StillCamera still;
        still.key_visibility();

        const auto frames = MeshAssemblyMotionFrames::create(still.assembly, 0);

        ASSERT_NE(frames, nullptr);
        EXPECT_DOUBLE_EQ(frames->extent().first, 0.0);
        EXPECT_DOUBLE_EQ(frames->extent().second, 2.0);
        EXPECT_EQ(frames->sample(0.5)->hidden, (std::vector<uint8_t> { 0, 0 }));
        EXPECT_EQ(frames->sample(1.5)->hidden, (std::vector<uint8_t> { 1, 1 }));
        EXPECT_EQ(frames->sample(1.5)->matrices.size(), 2U);
        EXPECT_EQ(MeshAssemblyMotionFrames::create(still.assembly, 1), nullptr);
    }

    TEST(MeshAssemblyPlaybackTest, VisibilityKeyedPastAMotionLengthensItsRange)
    {
        const StillCamera still;
        still.key_visibility();
        auto rise = Kinesis::TimedValues<glm::vec3>::create(
            { .times = Kinesis::TimeSampling::acyclic({ 0.0, 0.25 }).value(),
                .values = { glm::vec3(0.0F), glm::vec3(0.0F, 1.0F, 0.0F) } });
        ASSERT_TRUE(still.assembly->add_motion({ .name = "rise", .channels = { { .row = 0, .translation = rise } } }).has_value());

        const auto frames = MeshAssemblyMotionFrames::create(still.assembly, 0);

        ASSERT_NE(frames, nullptr);
        EXPECT_DOUBLE_EQ(frames->extent().second, 2.0);
        EXPECT_NEAR(frames->sample(1.5)->world[0][3].y, 1.0F, 1e-5F);
    }

    TEST(MeshAssemblyPlaybackTest, ALensIsTheFrameAtOrBeforeTheTime)
    {
        const StillCamera still;
        ASSERT_TRUE(still.key_lens());

        const auto frames = MeshAssemblyMotionFrames::create(still.assembly, 0);

        ASSERT_NE(frames, nullptr);
        EXPECT_DOUBLE_EQ(frames->extent().second, 1.5);
        const auto between = frames->sample(0.75);
        ASSERT_EQ(between->lenses.size(), 1U);
        EXPECT_EQ(between->lenses[0].first, 1U);
        EXPECT_DOUBLE_EQ(between->lenses[0].second.near, 2.0);
        EXPECT_DOUBLE_EQ(frames->sample(1.25)->lenses[0].second.near, 3.0);
    }

    TEST(MeshAssemblyPlaybackTest, AnEditKeepsWhatIsHiddenAndEveryLens)
    {
        const StillCamera still;
        still.key_visibility();
        ASSERT_TRUE(still.key_lens());
        const auto frames = MeshAssemblyMotionFrames::create(still.assembly, 0);
        ASSERT_NE(frames, nullptr);
        const auto edit = Kriya::placement_edit(still.assembly,
            [](std::span<glm::mat4> locals, const Kriya::FrameContext&) {
                locals[0] = glm::translate(glm::mat4(1.0F), glm::vec3(4.0F, 0.0F, 0.0F));
            });

        const auto edited = edit.transform_fn()(Kriya::FrameContext {}, frames->sample(1.5));

        ASSERT_NE(edited, nullptr);
        EXPECT_NEAR(edited->world[1][3].x, 4.0F, 1e-5F);
        EXPECT_EQ(edited->hidden, (std::vector<uint8_t> { 1, 1 }));
        ASSERT_EQ(edited->lenses.size(), 1U);
        EXPECT_DOUBLE_EQ(edited->lenses[0].second.near, 3.0);
    }

    TEST(MeshAssemblyPlaybackTest, AViewpointSinkLeavesScaleOutAndTakesTheFramesLens)
    {
        const StillCamera still;
        const auto view = std::make_shared<Memory::OwnedCell<Kinesis::Viewpoint>>(Kinesis::Viewpoint {});
        const auto driver = view->join();
        ASSERT_TRUE(view->hand_to(driver));
        const auto sink = Kriya::viewpoint_sink(view, driver, 1, still.assembly);
        const glm::mat4 placed = glm::scale(
            glm::translate(glm::mat4(1.0F), glm::vec3(1.0F, 2.0F, 3.0F)), glm::vec3(5.0F));
        auto frame = std::make_shared<MeshAssemblyLocals>();
        frame->world = { glm::mat4(1.0F), placed };
        frame->lenses = { { 1, MeshAssemblyLens { .near = 7.0 } } };

        sink(frame, Kriya::FrameContext {});

        const auto taken = view->read();
        EXPECT_NEAR(glm::length(glm::vec3(taken.first[0])), 1.0F, 1e-5F);
        EXPECT_NEAR(taken.first[3].y, 2.0F, 1e-5F);
        EXPECT_DOUBLE_EQ(taken.second.near, 7.0);
    }

}
}
