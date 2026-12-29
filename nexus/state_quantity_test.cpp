#include "gtest/gtest.h"
#include "../support/concurrent_support.hpp"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Nexus/Controls.hpp"
#include "MayaFlux/Transitive/Facet/State.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Nexus::PlacementControls;
    using Nexus::Quantity;

    class StateQuantityTest : public ::testing::Test {
    protected:
        void SetUp() override { MayaFlux::internal::cleanup_persistent_store(); }
        void TearDown() override { MayaFlux::internal::cleanup_persistent_store(); }
    };

}

TEST_F(StateQuantityTest, OneInAnUnnamedStateReadsWhatItWasGivenOrWhatItWasTold)
{
    struct {
        Quantity reach = 2;
        Quantity colour;
    }& lamp = MayaFlux::state();

    EXPECT_EQ(lamp.reach.read(), 2.0);
    EXPECT_EQ(lamp.reach.read<float>(), 2.0F);
    EXPECT_EQ(lamp.colour.read(glm::vec3(1.0F)), glm::vec3(1.0F));
    lamp.colour = glm::vec3(0.0F, 1.0F, 0.0F);
    EXPECT_EQ(lamp.colour.read(glm::vec3(1.0F)), glm::vec3(0.0F, 1.0F, 0.0F));
}

TEST_F(StateQuantityTest, TakingAwayTheValueGoesBackToWhatItIsTold)
{
    auto& place = MayaFlux::state<PlacementControls>();
    place.position = glm::vec3(3.0F);
    ASSERT_EQ(place.position.read<glm::vec3>(), glm::vec3(3.0F));

    place.position.assign(Quantity::unset());

    EXPECT_FALSE(place.position.has_value());
    EXPECT_EQ(place.position.read(glm::vec3(7.0F)), glm::vec3(7.0F));
}

TEST_F(StateQuantityTest, AnEditorListsThemInTheirOwnTypesAndWritesThem)
{
    auto& place = MayaFlux::state<PlacementControls>();
    place.position = glm::vec3(1.0F, 2.0F, 3.0F);

    const auto trees = MayaFlux::described_states();
    ASSERT_EQ(trees.size(), 1U);
    ASSERT_EQ(trees[0].values.size(), 2U);
    const auto* position = trees[0].values[0].as<glm::vec3>();
    ASSERT_NE(position, nullptr);
    EXPECT_EQ(position->read(), glm::vec3(1.0F, 2.0F, 3.0F));

    position->write(glm::vec3(4.0F));

    EXPECT_EQ(place.position.read<glm::vec3>(), glm::vec3(4.0F));
}

TEST_F(StateQuantityTest, ReadingDoesNotSpendAPendingChange)
{
    Quantity radius = 1.5;

    EXPECT_EQ(radius.read(), 1.5);
    EXPECT_TRUE(radius.due());
    EXPECT_EQ(radius.pending(), 1.5);
    EXPECT_FALSE(radius.due());
    EXPECT_EQ(radius.read(), 1.5);
}

TEST_F(StateQuantityTest, AVectorAssignedFromManyThreadsIsNeverReadHalfWritten)
{
    auto& place = MayaFlux::state<PlacementControls>();
    place.position = glm::vec3(0.0F);
    std::atomic<int> torn { 0 };

    run_threads_together(8, [&](size_t t) {
        for (int i = 0; i < 5000; ++i) {
            if (t < 4) {
                place.position.assign(glm::vec3(static_cast<float>(i)));
            } else if (const auto seen = place.position.read<glm::vec3>(); seen.x != seen.y || seen.y != seen.z) {
                ++torn;
            }
        }
    });

    EXPECT_EQ(torn.load(), 0);
}

}
