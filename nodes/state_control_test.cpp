#include "gtest/gtest.h"
#include "../support/concurrent_support.hpp"
#include "../support/test_metadata.hpp"

#include "network_controls_struct.hpp"

#include "MayaFlux/Nodes/Conduit/Constant.hpp"
#include "MayaFlux/Transitive/Facet/State.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Nodes::Network::Control;

    enum class StateControlMode : uint8_t {
        Still,
        Moving
    };

    /** @brief A node whose next output is what it is told. */
    std::shared_ptr<Nodes::Constant> told(double value)
    {
        auto node = std::make_shared<Nodes::Constant>(value);
        (void)node->process_sample(0.0);
        return node;
    }

    void tell(const std::shared_ptr<Nodes::Constant>& node, double value)
    {
        node->set_constant(value);
        (void)node->process_sample(0.0);
    }

    class StateControlTest : public ::testing::Test {
    protected:
        void SetUp() override { MayaFlux::internal::cleanup_persistent_store(); }
        void TearDown() override { MayaFlux::internal::cleanup_persistent_store(); }

        [[nodiscard]] static AccessorTree listed()
        {
            auto trees = MayaFlux::described_states();
            EXPECT_EQ(trees.size(), 1U);
            return trees.empty() ? AccessorTree {} : trees.front();
        }
    };

}

TEST_F(StateControlTest, AnEmptyOneAnswersWhatItWasTold)
{
    Control empty;

    EXPECT_EQ(empty.read(), 0.0);
    EXPECT_EQ(empty.read(0.7), 0.7);
    EXPECT_EQ(empty.read(glm::vec3(1.0F)), glm::vec3(1.0F));
}

TEST_F(StateControlTest, ANumberOfAnyKindReadsAsAnyOtherAndAVectorOnlyAsItsWidth)
{
    Control number = 0.5F;
    EXPECT_EQ(number.read(), 0.5);
    EXPECT_EQ(number.read<float>(), 0.5F);

    number = 7;
    EXPECT_EQ(number.read<int>(), 7);
    EXPECT_EQ(number.read(), 7.0);

    Control vector = glm::vec3(1.0F, 2.0F, 3.0F);
    EXPECT_EQ(vector.read<glm::vec3>(), glm::vec3(1.0F, 2.0F, 3.0F));
    EXPECT_EQ(vector.read(9.0), 9.0);
    EXPECT_EQ(vector.read(glm::vec2(4.0F)), glm::vec2(4.0F));

    Control mode = StateControlMode::Moving;
    EXPECT_EQ(mode.read<StateControlMode>(), StateControlMode::Moving);
}

TEST_F(StateControlTest, ANodeIsReadAsItLastRanWithNothingRefreshingIt)
{
    auto& probe = MayaFlux::state<RewriteProbeControls>();
    const auto node = told(0.25);
    probe.gain = node;

    EXPECT_EQ(probe.gain.read(), 0.25);
    tell(node, 0.75);
    EXPECT_EQ(probe.gain.read(), 0.75);
    EXPECT_EQ(MayaFlux::state<RewriteProbeControls>().gain.read<float>(), 0.75F);
}

TEST_F(StateControlTest, ANumberTakesOverFromANodeAndANodeFromANumber)
{
    struct {
        Control level = 1.0;
    }& mix = MayaFlux::state();
    const auto node = told(0.25);

    EXPECT_EQ(mix.level.read(), 1.0);
    mix.level = node;
    EXPECT_EQ(mix.level.read(), 0.25);
    mix.level = 3.0;
    tell(node, 0.9);
    EXPECT_EQ(mix.level.read(), 3.0);
    mix.level.assign(node);
    EXPECT_EQ(mix.level.read(), 0.9);
}

TEST_F(StateControlTest, AFunctionIsAskedOnEveryRead)
{
    int asked = 0;
    Control counted = Control::reading<double>([&asked] { return static_cast<double>(++asked); });

    const double first = counted.read();
    EXPECT_EQ(counted.read(), first + 1.0);
    EXPECT_EQ(counted.read(), first + 2.0);
}

TEST_F(StateControlTest, AnEditorSeesWhatTheNodeGivesAndCannotCutItOff)
{
    auto& probe = MayaFlux::state<RewriteProbeControls>();
    const auto node = told(0.25);
    probe.gain = node;

    const auto tree = listed();
    ASSERT_EQ(tree.values.size(), 1U);
    ASSERT_NE(tree.values[0].as<double>(), nullptr);
    EXPECT_EQ(tree.values[0].as<double>()->read(), 0.25);
    tell(node, 0.5);
    EXPECT_EQ(tree.values[0].text(), "0.5");

    tree.values[0].parse("9");

    EXPECT_TRUE(probe.gain.sourced());
    EXPECT_EQ(probe.gain.read(), 0.5);
}

TEST_F(StateControlTest, AnEditorWritesAPlainOneInItsOwnType)
{
    auto& probe = MayaFlux::state<ControlsProbeOperatorControls>();
    probe.gain = 1.0;
    probe.tilt = true;
    probe.direction = glm::vec3(0.0F);

    const auto tree = listed();
    ASSERT_EQ(tree.values.size(), 3U);
    ASSERT_NE(tree.values[1].as<bool>(), nullptr);
    ASSERT_NE(tree.values[2].as<glm::vec3>(), nullptr);

    EXPECT_TRUE(tree.values[0].parse("2.5"));
    tree.values[1].as<bool>()->write(false);
    tree.values[2].as<glm::vec3>()->write(glm::vec3(1.0F, 2.0F, 3.0F));

    EXPECT_EQ(probe.gain.read(), 2.5);
    EXPECT_FALSE(probe.tilt.read<bool>(true));
    EXPECT_EQ(probe.direction.read<glm::vec3>(), glm::vec3(1.0F, 2.0F, 3.0F));
}

TEST_F(StateControlTest, AVectorAssignedFromManyThreadsIsNeverReadHalfWritten)
{
    auto& probe = MayaFlux::state<ControlsProbeOperatorControls>();
    probe.direction = glm::vec3(0.0F);
    std::atomic<int> torn { 0 };

    run_threads_together(8, [&](size_t t) {
        for (int i = 0; i < 5000; ++i) {
            if (t < 4) {
                probe.direction.assign(glm::vec3(static_cast<float>(i)));
            } else if (const auto seen = probe.direction.read<glm::vec3>(); seen.x != seen.y || seen.y != seen.z) {
                ++torn;
            }
        }
    });

    EXPECT_EQ(torn.load(), 0);
}

}
