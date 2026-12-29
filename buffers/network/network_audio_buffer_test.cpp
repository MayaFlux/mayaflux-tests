#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Buffers/Network/NetworkAudioBuffer.hpp"
#include "MayaFlux/Nodes/Network/NodeNetwork.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::AudioBuffer;
    using Buffers::NetworkAudioBuffer;
    using Nodes::NodeGraphManager;
    using Nodes::ProcessingToken;
    using Nodes::Network::NodeNetwork;
    using Nodes::Network::OutputMode;

    constexpr uint32_t k_block = 512;

    /** Counts its samples, so a block that is lost, repeated or late shows in the numbers. */
    class RampNetwork : public NodeNetwork {
    public:
        explicit RampNetwork(OutputMode mode, std::initializer_list<uint32_t> channels = {})
        {
            set_output_mode(mode);
            for (const uint32_t channel : channels)
                add_channel_usage(channel);
        }

        void process_batch(unsigned int num_samples) override
        {
            ++batches;
            m_last_audio_buffer.resize(num_samples);
            for (auto& sample : m_last_audio_buffer)
                sample = m_next++;
        }

        [[nodiscard]] size_t get_node_count() const override { return 1; }

        int batches {};

    private:
        double m_next {};
    };

    std::vector<double> ramp_block(int block)
    {
        std::vector<double> out(k_block);
        std::iota(out.begin(), out.end(), static_cast<double>(block) * k_block);
        return out;
    }

    /** One audio block as the subsystem runs it: for each channel its buffers, then its networks. */
    class NetworkAudioBufferTest : public ::testing::TestWithParam<OutputMode> {
    protected:
        std::shared_ptr<RampNetwork> registered(std::initializer_list<uint32_t> channels)
        {
            auto network = std::make_shared<RampNetwork>(GetParam(), channels);
            manager.add_network(network, ProcessingToken::AUDIO_RATE);
            return network;
        }

        std::shared_ptr<AudioBuffer> listen(const std::shared_ptr<RampNetwork>& network, uint32_t channel)
        {
            auto buffer = std::make_shared<NetworkAudioBuffer>(channel, k_block, network);
            buffer->setup_processors(Buffers::ProcessingToken::AUDIO_BACKEND);
            channels[channel].push_back(buffer);
            return buffer;
        }

        void run_block()
        {
            for (uint32_t channel = 0; channel < channels.size(); ++channel) {
                for (const auto& buffer : channels[channel])
                    buffer->process_default();
                manager.process_audio_networks(ProcessingToken::AUDIO_RATE, k_block, channel);
            }
        }

        NodeGraphManager manager;
        std::array<std::vector<std::shared_ptr<AudioBuffer>>, 2> channels;
    };

    TEST_P(NetworkAudioBufferTest, ANetworkOnOneChannelIsHeardWhole)
    {
        const auto network = registered({ 0 });
        const auto buffer = listen(network, 0);

        for (int block = 0; block < 6; ++block) {
            run_block();
            EXPECT_EQ(network->batches, block + 1);
            EXPECT_EQ(buffer->get_data(), ramp_block(block)) << "block " << block;
            EXPECT_EQ(network->get_audio_buffer(), ramp_block(block)) << "block " << block;
        }
    }

    TEST_P(NetworkAudioBufferTest, ANetworkOnTwoChannelsIsHeardWholeFromEither)
    {
        for (const uint32_t side : { 0U, 1U }) {
            SCOPED_TRACE(side);
            channels = {};
            const auto network = registered({ 0, 1 });
            const auto buffer = listen(network, side);

            for (int block = 0; block < 6; ++block) {
                run_block();
                EXPECT_EQ(network->batches, block + 1);
                EXPECT_EQ(buffer->get_data(), ramp_block(block)) << "block " << block;
            }
        }
    }

    TEST_P(NetworkAudioBufferTest, ANetworkNoGraphRunsIsDrivenOnceABlock)
    {
        const auto network = std::make_shared<RampNetwork>(GetParam());
        const auto buffer = listen(network, 0);

        for (int block = 0; block < 6; ++block) {
            run_block();
            EXPECT_EQ(network->batches, block + 1);
            EXPECT_EQ(buffer->get_data(), ramp_block(block)) << "block " << block;
        }
    }

    TEST_P(NetworkAudioBufferTest, BuffersOnTwoChannelsOfANetworkNoGraphRunsHearTheSameBlocks)
    {
        const auto network = std::make_shared<RampNetwork>(GetParam());
        const auto left = listen(network, 0);
        const auto right = listen(network, 1);

        for (int block = 0; block < 6; ++block) {
            run_block();
            EXPECT_EQ(network->batches, block + 1);
            EXPECT_EQ(left->get_data(), ramp_block(block)) << "block " << block;
            EXPECT_EQ(right->get_data(), ramp_block(block)) << "block " << block;
        }
    }

    TEST_P(NetworkAudioBufferTest, ABufferReadAgainInItsBlockDoesNotMoveATwoChannelNetworkOn)
    {
        const auto network = registered({ 0, 1 });
        const auto buffer = listen(network, 0);
        channels[0].push_back(buffer);

        for (int block = 0; block < 6; ++block) {
            run_block();
            EXPECT_EQ(network->batches, block + 1);
            EXPECT_EQ(buffer->get_data(), ramp_block(block)) << "block " << block;
        }
    }

    class NetworkAudioCloneTest : public NetworkAudioBufferTest { };

    TEST_P(NetworkAudioCloneTest, ABufferSpreadOverTwoChannelsKeepsTheNetworksPace)
    {
        for (const bool in_graph : { true, false }) {
            SCOPED_TRACE(in_graph);
            channels = {};
            const auto network = in_graph ? registered({ 0 }) : std::make_shared<RampNetwork>(GetParam());
            const auto left = listen(network, 0);
            const auto right = left->clone_to(1U);
            ASSERT_EQ(right->get_default_processor(), left->get_default_processor());
            channels[1].push_back(right);

            for (int block = 0; block < 3; ++block)
                run_block();

            double heard_left = left->get_data().back();
            double heard_right = right->get_data().back();
            for (int block = 0; block < 5; ++block) {
                const int before = network->batches;
                run_block();
                EXPECT_EQ(network->batches, before + 1);
                EXPECT_EQ(left->get_data().front(), heard_left + 1.0) << "block " << block;
                EXPECT_EQ(right->get_data().front(), heard_right + 1.0) << "block " << block;
                heard_left = left->get_data().back();
                heard_right = right->get_data().back();
            }
        }
    }

    INSTANTIATE_TEST_SUITE_P(Modes, NetworkAudioBufferTest,
        ::testing::Values(OutputMode::AUDIO_COMPUTE, OutputMode::AUDIO_SINK),
        [](const auto& info) { return info.param == OutputMode::AUDIO_COMPUTE ? "Compute" : "Sink"; });
    INSTANTIATE_TEST_SUITE_P(Modes, NetworkAudioCloneTest,
        ::testing::Values(OutputMode::AUDIO_COMPUTE, OutputMode::AUDIO_SINK),
        [](const auto& info) { return info.param == OutputMode::AUDIO_COMPUTE ? "Compute" : "Sink"; });

} // namespace
} // namespace MayaFlux::Test
