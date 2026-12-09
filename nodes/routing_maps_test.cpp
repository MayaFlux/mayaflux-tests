#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Tendency/TimeMap.hpp"
#include "MayaFlux/Nodes/Conduit/Constant.hpp"
#include "MayaFlux/Nodes/Network/NodeNetwork.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Nodes::ChannelWeights;
    using Nodes::Constant;
    using Nodes::NodeGraphManager;
    using Nodes::ProcessingToken;
    using Nodes::RoutingState;
    using Nodes::Network::NodeNetwork;
    using Nodes::Network::OutputMode;

    constexpr double k_rate = 48000.0;
    constexpr uint32_t k_block = 512;
    constexpr auto k_audio = ProcessingToken::AUDIO_RATE;

    /** Seconds of a whole number of blocks. */
    double blocks(double count)
    {
        return count * k_block / k_rate;
    }

    class SteadyNetwork : public NodeNetwork {
    public:
        explicit SteadyNetwork(double level)
            : m_level(level)
        {
            set_output_mode(OutputMode::AUDIO_SINK);
        }

        void process_batch(unsigned int num_samples) override { m_last_audio_buffer.assign(num_samples, m_level); }

        [[nodiscard]] size_t get_node_count() const override { return 1; }

    private:
        double m_level;
    };

    class RoutingMapsNodeTest : public ::testing::Test {
    protected:
        NodeGraphManager manager { static_cast<uint32_t>(k_rate), k_block, 60 };
        std::shared_ptr<Constant> node = std::make_shared<Constant>(1.0);

        void SetUp() override
        {
            manager.add_to_root(node, k_audio, 0);
            manager.get_root_node(k_audio, 0).process_sample();
        }

        /** One block of a channel's root, after the block's routing update, as the audio callback runs them. */
        std::vector<double> play_block(uint32_t channel)
        {
            manager.update_routing_states_for_cycle(k_audio);
            std::vector<double> out(k_block);
            for (auto& sample : out) {
                sample = manager.get_root_node(k_audio, channel).process_sample();
            }
            manager.cleanup_completed_routing(k_audio);
            return out;
        }

        /** One block of several channels, sample by sample across them, as the audio callback runs them. */
        std::vector<std::vector<double>> play_blocks(const std::vector<uint32_t>& channels)
        {
            manager.update_routing_states_for_cycle(k_audio);
            std::vector<std::vector<double>> out(channels.size(), std::vector<double>(k_block));
            for (uint32_t i = 0; i < k_block; ++i) {
                for (size_t c = 0; c < channels.size(); ++c) {
                    out[c][i] = manager.get_root_node(k_audio, channels[c]).process_sample();
                }
            }
            manager.cleanup_completed_routing(k_audio);
            return out;
        }
    };

    TEST_F(RoutingMapsNodeTest, EachSampleRampsTowardTheMapAtTheBlocksEndWithNoStep)
    {
        manager.route_node_to_channels(node, ChannelWeights { { 0, Kinesis::TimeMaps::linear(1.0, 0.0, blocks(4)) } }, blocks(4),
            false, k_audio);

        const auto first = play_block(0);
        const auto second = play_block(0);

        EXPECT_DOUBLE_EQ(first.front(), 1.0);
        for (size_t i = 1; i < first.size(); ++i) {
            ASSERT_LT(first[i], first[i - 1]) << "sample " << i;
        }
        EXPECT_NEAR(second.front(), 0.75, 1e-12) << "the next block starts where the last one was heading";
        EXPECT_NEAR(second.front() - first.back(), first[1] - first[0], 1e-12) << "one step across the block boundary";
    }

    TEST_F(RoutingMapsNodeTest, EverySampleReadsTheMapAtEachSampleExactly)
    {
        const Kinesis::TimeMap wobble { .fn = [](const double& t) { return 0.5 + 0.5 * std::sin(2.0 * std::numbers::pi * 300.0 * t); } };
        manager.route_node_to_channels(node, ChannelWeights { { 0, wobble } }, std::numeric_limits<double>::infinity(), true, k_audio);

        const auto first = play_block(0);
        const auto second = play_block(0);

        for (uint32_t i = 0; i < k_block; ++i) {
            ASSERT_DOUBLE_EQ(first[i], wobble(static_cast<double>(i) / k_rate)) << "sample " << i;
            ASSERT_DOUBLE_EQ(second[i], wobble(static_cast<double>(k_block + i) / k_rate)) << "sample " << k_block + i;
        }
    }

    TEST_F(RoutingMapsNodeTest, ChannelsARouteDoesNotNameKeepTheirGain)
    {
        manager.route_node_to_channels(node, ChannelWeights { { 1, Kinesis::TimeMaps::linear(0.0, 0.5, blocks(2)) } }, blocks(2),
            false, k_audio);

        const auto played = play_blocks({ 0, 1 });

        EXPECT_TRUE(std::ranges::all_of(played[0], [](double v) { return v == 1.0; })) << "channel 0 untouched";
        EXPECT_DOUBLE_EQ(played[1].front(), 0.0);
        EXPECT_GT(played[1].back(), 0.2);
    }

    TEST_F(RoutingMapsNodeTest, ARetargetMidFadeStartsFromWhereTheGainIs)
    {
        manager.route_node_to_channels(node, { 1 }, 4 * k_block, k_audio);
        play_blocks({ 0, 1 });
        const auto before = play_blocks({ 0, 1 });

        manager.route_node_to_channels(node, { 0 }, 4 * k_block, k_audio);
        const auto after = play_blocks({ 0, 1 });

        EXPECT_NEAR(after[0].front(), 0.5, 1e-12);
        EXPECT_NEAR(after[1].front(), 0.5, 1e-12);
        EXPECT_NEAR(after[0].front() - before[0].back(), before[0][1] - before[0][0], 1e-12) << "no jump on channel 0";
        EXPECT_GT(after[0].back(), after[0].front()) << "and it turns back toward channel 0";
    }

    TEST_F(RoutingMapsNodeTest, GainsAreHeldWhereTheRouteEndedAndAChannelAtZeroIsLeft)
    {
        manager.route_node_to_channels(node,
            ChannelWeights { { 0, Kinesis::TimeMaps::linear(1.0, 0.3, blocks(1)) }, { 1, Kinesis::TimeMaps::linear(0.0, 0.0, blocks(1)) } },
            blocks(1), false, k_audio);
        play_blocks({ 0, 1 });
        manager.get_root_node(k_audio, 1).process_sample();

        EXPECT_EQ(node->get_routing_state().phase, RoutingState::HELD);
        EXPECT_FALSE((node->get_channel_mask().load() >> 1) & 1U) << "channel 1, held at 0, is left";

        const auto later = play_block(0);
        EXPECT_TRUE(std::ranges::all_of(later, [](double v) { return std::abs(v - 0.3) < 1e-12; }));
    }

    TEST_F(RoutingMapsNodeTest, AMoveThatEndsWholeNeedsNoRoutingAfterwards)
    {
        manager.route_node_to_channels(node, { 1 }, k_block, k_audio);
        play_blocks({ 0, 1 });
        manager.get_root_node(k_audio, 0).process_sample();

        EXPECT_EQ(node->get_routing_state().phase, RoutingState::NONE);
        EXPECT_FALSE(node->needs_channel_routing());
        EXPECT_EQ(node->get_channel_mask().load(), 0b10U);
    }

    TEST_F(RoutingMapsNodeTest, AMapThatGivesNoNumberKeepsTheLastGain)
    {
        manager.route_node_to_channels(node,
            ChannelWeights { { 0, Kinesis::TimeMap { .fn = [](const double& t) { return t < 1e-9 ? 0.4 : std::numeric_limits<double>::quiet_NaN(); } } } },
            std::numeric_limits<double>::infinity(), false, k_audio);

        const auto played = play_block(0);

        EXPECT_TRUE(std::ranges::all_of(played, [](double v) { return std::abs(v - 0.4) < 1e-12; }));
    }

    TEST_F(RoutingMapsNodeTest, ChannelsBeyondTheRouteReachAreLeftOut)
    {
        manager.route_node_to_channels(node, ChannelWeights { { 40, Kinesis::TimeMaps::linear(0.0, 1.0, 1.0) } }, 1.0, false, k_audio);
        play_block(0);

        EXPECT_EQ(node->get_channel_mask().load(), 0b1U);
    }

    TEST(RoutingMapsNetworkTest, ANetworksBatchRampsAcrossTheBlockAndIsSkippedWhereSilent)
    {
        NodeGraphManager manager { static_cast<uint32_t>(k_rate), k_block, 60 };
        auto network = std::make_shared<SteadyNetwork>(1.0);
        network->add_channel_usage(0);
        manager.add_network(network, k_audio);
        manager.route_network_to_channels(network,
            ChannelWeights { { 0, Kinesis::TimeMaps::linear(0.0, 1.0, blocks(2)) }, { 1, Kinesis::TimeMaps::linear(0.0, 0.0, blocks(2)) } },
            blocks(2), false, k_audio);

        manager.update_routing_states_for_cycle(k_audio);
        const auto zero = manager.process_audio_networks(k_audio, k_block, 0);
        const auto one = manager.process_audio_networks(k_audio, k_block, 1);

        ASSERT_EQ(zero.size(), 1U);
        EXPECT_DOUBLE_EQ(zero[0].front(), 0.0);
        EXPECT_NEAR(zero[0].back(), 0.5 * (k_block - 1.0) / k_block, 1e-12);
        EXPECT_TRUE(one.empty()) << "a channel held silent all block is not added";
    }

}
}
