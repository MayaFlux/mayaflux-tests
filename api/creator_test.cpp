#include "gtest/gtest.h"
#include "../support/registered_rates.hpp"
#include "../support/test_metadata.hpp"

#include "../support/audio_container.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/VKBuffer.hpp"
#include "MayaFlux/IO/IOManager.hpp"
#include "MayaFlux/Nodes/Generators/Sine.hpp"
#include "MayaFlux/Nodes/Network/ModalNetwork.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"

#include "MayaFlux/MayaFlux.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::audio_output, ::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::AudioBuffer;
    using Buffers::ProcessingToken;
    using Nodes::Generator::Sine;
    using Nodes::Network::ModalNetwork;
    using Nodes::Network::OutputMode;

    constexpr unsigned int k_rate = 48000;
    constexpr unsigned int k_block = 512;
    constexpr uint32_t k_channels = 4;

    using PerChannel = std::array<size_t, k_channels>;

    /** A channel the unit does not have yet holds nothing: a device may open fewer than k_channels. */
    PerChannel held(ProcessingToken token)
    {
        const auto manager = MayaFlux::get_buffer_manager();
        PerChannel out {};
        for (uint32_t ch = 0; ch < std::min(k_channels, manager->get_num_channels(token)); ++ch) {
            out[ch] = manager->get_buffers(token, ch).size();
        }
        return out;
    }

    PerChannel added_since(const PerChannel& before, ProcessingToken token)
    {
        auto out = held(token);
        for (uint32_t ch = 0; ch < k_channels; ++ch) {
            out[ch] -= before[ch];
        }
        return out;
    }

    std::shared_ptr<AudioBuffer> newest_on(ProcessingToken token, uint32_t channel)
    {
        const auto& buffers = MayaFlux::get_buffer_manager()->get_buffers(token, channel);
        return buffers.empty() ? nullptr : buffers.back();
    }

    class ApiCreatorTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            MayaFlux::End();
            MayaFlux::Init(k_rate, k_block, k_channels, 0);
            backend_before = held(ProcessingToken::AUDIO_BACKEND);
            parallel_before = held(ProcessingToken::AUDIO_PARALLEL);
        }

        void TearDown() override { MayaFlux::End(); }

        [[nodiscard]] PerChannel backend_added() const
        {
            return added_since(backend_before, ProcessingToken::AUDIO_BACKEND);
        }

        [[nodiscard]] PerChannel parallel_added() const
        {
            return added_since(parallel_before, ProcessingToken::AUDIO_PARALLEL);
        }

        PerChannel backend_before {};
        PerChannel parallel_before {};
    };

}

// Networks

TEST_F(ApiCreatorTest, ANetworkIsMadeAtTheRegisteredSampleRate)
{
    const RegisteredRates registered(44100);

    EXPECT_EQ(vega.WaveguideNetwork(Nodes::Network::WaveguideNetwork::WaveguideType::STRING, 110.0)->get_sample_rate(), 44100U);
    EXPECT_EQ(vega.DuctNetwork(0.6, 0.0075)->get_sample_rate(), 44100U);
    EXPECT_EQ(vega.DuctNetwork(0.6, 0.0075, 32000.0)->get_sample_rate(), 32000U);
}

// Audio buffers

TEST_F(ApiCreatorTest, AChannelListPutsTheBufferOnExactlyThoseChannels)
{
    const auto buffer = std::make_shared<AudioBuffer>() | Audio[{ 2, 3 }];

    EXPECT_EQ(backend_added(), (PerChannel { 0, 0, 1, 1 }));
    EXPECT_EQ(parallel_added(), (PerChannel { 0, 0, 0, 0 }));
    EXPECT_EQ(newest_on(ProcessingToken::AUDIO_BACKEND, 2), buffer);
    ASSERT_NE(newest_on(ProcessingToken::AUDIO_BACKEND, 3), nullptr);
    EXPECT_EQ(newest_on(ProcessingToken::AUDIO_BACKEND, 3)->get_channel_id(), 3U);
}

TEST_F(ApiCreatorTest, TheFirstListedChannelKeepsTheBufferItself)
{
    const auto buffer = std::make_shared<AudioBuffer>() | Audio[{ 3, 1 }];

    EXPECT_EQ(backend_added(), (PerChannel { 0, 1, 0, 1 }));
    EXPECT_EQ(newest_on(ProcessingToken::AUDIO_BACKEND, 3), buffer);
    EXPECT_NE(newest_on(ProcessingToken::AUDIO_BACKEND, 1), buffer);
}

TEST_F(ApiCreatorTest, ACloneStartsWithTheSamplesOfTheOriginal)
{
    auto buffer = std::make_shared<AudioBuffer>();
    for (size_t i = 0; i < buffer->get_data().size(); ++i) {
        buffer->get_data()[i] = static_cast<double>(i);
    }

    buffer | Audio[{ 0, 2 }];

    const auto clone = newest_on(ProcessingToken::AUDIO_BACKEND, 2);
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->get_data(), buffer->get_data());
}

TEST_F(ApiCreatorTest, AnAudioParallelListStaysInTheParallelUnit)
{
    std::make_shared<AudioBuffer>() | AudioParallel[{ 1, 2 }];

    EXPECT_EQ(parallel_added(), (PerChannel { 0, 1, 1, 0 }));
    EXPECT_EQ(backend_added(), (PerChannel { 0, 0, 0, 0 }));
}

TEST_F(ApiCreatorTest, AListedChannelPastTheStreamIsAddedWhereverItSitsInTheList)
{
    std::make_shared<AudioBuffer>() | Audio[{ 1, 5 }];
    const auto leading = std::make_shared<AudioBuffer>() | Audio[{ 6, 2 }];

    EXPECT_EQ(backend_added(), (PerChannel { 0, 1, 1, 0 }));
    EXPECT_TRUE(MayaFlux::get_buffer_manager()->get_buffers(ProcessingToken::AUDIO_BACKEND, 4).empty());
    ASSERT_NE(newest_on(ProcessingToken::AUDIO_BACKEND, 5), nullptr);
    EXPECT_EQ(newest_on(ProcessingToken::AUDIO_BACKEND, 5)->get_channel_id(), 5U);
    EXPECT_EQ(newest_on(ProcessingToken::AUDIO_BACKEND, 6), leading);
}

TEST_F(ApiCreatorTest, AnAudioParallelChannelPastTheStreamIsAddedToTheParallelUnit)
{
    std::make_shared<AudioBuffer>() | AudioParallel[{ 0, 4 }];

    EXPECT_EQ(parallel_added(), (PerChannel { 1, 0, 0, 0 }));
    EXPECT_NE(newest_on(ProcessingToken::AUDIO_PARALLEL, 4), nullptr);
    EXPECT_EQ(backend_added(), (PerChannel { 0, 0, 0, 0 }));
}

TEST_F(ApiCreatorTest, AnEmptyChannelListPutsTheBufferNowhere)
{
    std::make_shared<AudioBuffer>() | CreationContext(Domain::AUDIO, std::vector<uint32_t> {});

    EXPECT_EQ(backend_added(), (PerChannel { 0, 0, 0, 0 }));
    EXPECT_EQ(parallel_added(), (PerChannel { 0, 0, 0, 0 }));
}

TEST_F(ApiCreatorTest, WithoutASubscriptTheBuffersOwnChannelIsUsed)
{
    std::make_shared<AudioBuffer>(2) | Audio;

    EXPECT_EQ(backend_added(), (PerChannel { 0, 0, 1, 0 }));
}

// Graphics buffers

TEST_F(ApiCreatorTest, AGraphicsBufferStaysOutOfTheAudioUnits)
{
    const auto buffer = std::make_shared<Buffers::VKBuffer>(
                            256, Buffers::VKBuffer::Usage::VERTEX, Kakshya::DataModality::VERTICES_3D)
        | Graphics;

    const auto& registered = MayaFlux::get_buffer_manager()->get_graphics_buffers(ProcessingToken::GRAPHICS_BACKEND);
    EXPECT_NE(std::ranges::find(registered, buffer), registered.end());
    EXPECT_EQ(backend_added(), (PerChannel { 0, 0, 0, 0 }));
    EXPECT_EQ(parallel_added(), (PerChannel { 0, 0, 0, 0 }));
}

// Nodes

TEST_F(ApiCreatorTest, ANodeIsPlacedOnEveryListedChannelAndNoOther)
{
    const auto node = std::make_shared<Sine>(440.0F) | Audio[{ 1, 3 }];

    EXPECT_EQ(node->get_channel_mask().load(), (1U << 1) | (1U << 3));
}

TEST_F(ApiCreatorTest, APipeWithoutASubscriptKeepsTheChannelsANodeHas)
{
    const auto node = std::make_shared<Sine>(440.0F) | Audio[2];

    node | Audio;

    EXPECT_EQ(node->get_channel_mask().load(), 1U << 2);
}

TEST_F(ApiCreatorTest, ANodeWithNoChannelGoesToTheFirst)
{
    const auto node = std::make_shared<Sine>(440.0F) | Audio;

    EXPECT_EQ(node->get_channel_mask().load(), 1U);
}

TEST_F(ApiCreatorTest, AnEmptyChannelListPutsANodeNowhere)
{
    const auto node = std::make_shared<Sine>(440.0F) | CreationContext(Domain::AUDIO, std::vector<uint32_t> {});

    EXPECT_EQ(node->get_channel_mask().load(), 0U);
}

// Networks

TEST_F(ApiCreatorTest, AnAudioNetworkGivenAnEmptyChannelListGoesToTheFirst)
{
    const auto network = std::make_shared<ModalNetwork>(4, 220.0)
        | CreationContext(Domain::AUDIO, std::vector<uint32_t> {});

    EXPECT_EQ(network->get_channel_mask(), 1U);
}

TEST_F(ApiCreatorTest, AnAudioNetworkIsMadeASinkOnTheListedChannels)
{
    auto network = std::make_shared<ModalNetwork>(4, 220.0);
    network->set_output_mode(OutputMode::NONE);

    network | Audio[{ 1, 2 }];

    EXPECT_EQ(network->get_output_mode(), OutputMode::AUDIO_SINK);
    EXPECT_EQ(network->get_channel_mask(), (1U << 1) | (1U << 2));
    EXPECT_EQ(MayaFlux::get_node_graph_manager()->get_network_count(Nodes::ProcessingToken::AUDIO_RATE), 1U);
}

TEST_F(ApiCreatorTest, AComputeNetworkKeepsItsOutputMode)
{
    auto network = std::make_shared<ModalNetwork>(4, 220.0);
    network->set_output_mode(OutputMode::AUDIO_COMPUTE);

    network | Audio[0];

    EXPECT_EQ(network->get_output_mode(), OutputMode::AUDIO_COMPUTE);
}

TEST_F(ApiCreatorTest, AGraphicsNetworkIsBoundForGraphicsOnly)
{
    auto network = std::make_shared<ModalNetwork>(4, 220.0);

    network | Graphics;

    const auto manager = MayaFlux::get_node_graph_manager();
    EXPECT_EQ(network->get_output_mode(), OutputMode::GRAPHICS_BIND);
    EXPECT_EQ(manager->get_network_count(Nodes::ProcessingToken::VISUAL_RATE), 1U);
    EXPECT_EQ(manager->get_network_count(Nodes::ProcessingToken::AUDIO_RATE), 0U);
}

// Sound containers

TEST_F(ApiCreatorTest, PipingASoundContainerTwiceHooksItOnce)
{
    const auto container = make_audio_container({ std::vector<double>(k_block, 0.25), std::vector<double>(k_block, 0.5) });
    const auto io = MayaFlux::get_io_manager();

    container | Audio;
    const auto first = io->get_audio_buffers(container);
    container | Audio;

    ASSERT_EQ(first.size(), 2U);
    EXPECT_EQ(io->get_audio_buffers(container), first);
    EXPECT_EQ(backend_added(), (PerChannel { 1, 1, 0, 0 }));
}

TEST_F(ApiCreatorTest, ASoundContainerIsNotHookedByTheGraphicsDomain)
{
    const auto container = make_audio_container(std::vector<double>(k_block, 0.25));

    container | Graphics;

    EXPECT_TRUE(MayaFlux::get_io_manager()->get_audio_buffers(container).empty());
    EXPECT_EQ(backend_added(), (PerChannel { 0, 0, 0, 0 }));
}

}
