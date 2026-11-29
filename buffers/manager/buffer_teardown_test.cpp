#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../../support/vulkan_test_support.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/BufferProcessingChain.hpp"
#include "MayaFlux/Buffers/BufferProcessor.hpp"
#include "MayaFlux/Buffers/Managers/BufferAccessControl.hpp"
#include "MayaFlux/Buffers/Managers/BufferProcessingControl.hpp"
#include "MayaFlux/Buffers/Managers/BufferSupplyMixing.hpp"
#include "MayaFlux/Buffers/Managers/TokenUnitManager.hpp"
#include "MayaFlux/Buffers/VKBuffer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    constexpr uint32_t BUFFER_TEARDOWN_UNIT_SIZE = 512;
    constexpr uint32_t BUFFER_TEARDOWN_CHANNELS = 2;
    constexpr int BUFFER_TEARDOWN_CHILDREN = 5;

    class TeardownProbe final : public Buffers::BufferProcessor {
    public:
        TeardownProbe() { set_processing_token(Buffers::AUDIO_BACKEND); }

        void processing_function(const std::shared_ptr<Buffers::Buffer>&) override { }
    };

    std::vector<std::shared_ptr<Buffers::AudioBuffer>> attach_audio(
        Buffers::BufferAccessControl& access, uint32_t channel)
    {
        std::vector<std::shared_ptr<Buffers::AudioBuffer>> attached;
        for (int i = 0; i < BUFFER_TEARDOWN_CHILDREN; ++i) {
            auto buffer = std::make_shared<Buffers::AudioBuffer>();
            access.add_buffer(buffer, Buffers::AUDIO_BACKEND, channel);
            std::ranges::fill(buffer->get_data(), 0.5);
            attached.push_back(std::move(buffer));
        }
        return attached;
    }

    std::shared_ptr<Buffers::VKBuffer> make_storage()
    {
        return std::make_shared<Buffers::VKBuffer>(
            256, Buffers::VKBuffer::Usage::STORAGE_BDA, Kakshya::DataModality::UNKNOWN);
    }

    class BufferTeardownTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            units = std::make_unique<Buffers::TokenUnitManager>(
                Buffers::AUDIO_BACKEND, Buffers::GRAPHICS_BACKEND, BUFFER_TEARDOWN_UNIT_SIZE);
            access = std::make_unique<Buffers::BufferAccessControl>(*units);
            access->ensure_audio_channels(Buffers::AUDIO_BACKEND, BUFFER_TEARDOWN_CHANNELS);
        }

        std::unique_ptr<Buffers::TokenUnitManager> units;
        std::unique_ptr<Buffers::BufferAccessControl> access;
    };

    TEST_F(BufferTeardownTest, EveryAudioChildOfEveryChannelIsClearedAndRemoved)
    {
        auto left = attach_audio(*access, 0);
        const auto right = attach_audio(*access, 1);
        left.insert(left.end(), right.begin(), right.end());

        access->terminate_active_buffers();

        EXPECT_TRUE(access->get_audio_buffers(Buffers::AUDIO_BACKEND, 0).empty());
        EXPECT_TRUE(access->get_audio_buffers(Buffers::AUDIO_BACKEND, 1).empty());
        for (const auto& buffer : left) {
            EXPECT_EQ(buffer->get_data().front(), 0.0);
        }
    }

    TEST_F(BufferTeardownTest, RootsAndChainsStayTheSameObjects)
    {
        attach_audio(*access, 0);
        const auto root = access->get_root_audio_buffer(Buffers::AUDIO_BACKEND, 0);
        const auto chain = access->get_audio_processing_chain(Buffers::AUDIO_BACKEND, 0);

        access->terminate_active_buffers();

        EXPECT_EQ(access->get_root_audio_buffer(Buffers::AUDIO_BACKEND, 0), root);
        EXPECT_EQ(access->get_audio_processing_chain(Buffers::AUDIO_BACKEND, 0), chain);
        EXPECT_EQ(access->get_num_audio_out_channels(Buffers::AUDIO_BACKEND), BUFFER_TEARDOWN_CHANNELS);
    }

    TEST_F(BufferTeardownTest, TerminatingAStandaloneAccessControlTwiceIsHarmless)
    {
        attach_audio(*access, 0);
        access->terminate_active_buffers();

        EXPECT_NO_THROW(access->terminate_active_buffers());
        EXPECT_TRUE(access->get_audio_buffers(Buffers::AUDIO_BACKEND, 0).empty());
    }

    TEST_F(BufferTeardownTest, AnotherAccessControlOnTheSameUnitsSeesThemEmptyAndUsable)
    {
        const auto attached = attach_audio(*access, 0);
        Buffers::BufferAccessControl other(*units);

        access->terminate_active_buffers();

        EXPECT_TRUE(other.get_audio_buffers(Buffers::AUDIO_BACKEND, 0).empty());
        EXPECT_NO_THROW(other.remove_buffer(attached.front(), Buffers::AUDIO_BACKEND, 0));
        EXPECT_NO_THROW(other.terminate_active_buffers());
    }

    TEST_F(BufferTeardownTest, ProcessingAndMixingOnTheSameUnitsToleratePostTerminationCalls)
    {
        Buffers::BufferProcessingControl processing(*units, *access);
        Buffers::BufferSupplyMixing mixing(*units, *access);
        const auto attached = attach_audio(*access, 0);
        const auto probe = std::make_shared<TeardownProbe>();
        std::vector<double> interleaved(size_t { BUFFER_TEARDOWN_UNIT_SIZE } * BUFFER_TEARDOWN_CHANNELS, 1.0);

        access->terminate_active_buffers();

        EXPECT_NO_THROW(processing.add_processor(probe, Buffers::AUDIO_BACKEND, 0));
        EXPECT_NO_THROW(processing.remove_processor_from_channel(probe, Buffers::AUDIO_BACKEND, 0));
        EXPECT_NO_THROW(mixing.remove_supplied_audio_buffer(attached.front(), Buffers::AUDIO_BACKEND, 1));
        EXPECT_NO_THROW(mixing.fill_audio_interleaved(
            interleaved.data(), BUFFER_TEARDOWN_UNIT_SIZE, Buffers::AUDIO_BACKEND, BUFFER_TEARDOWN_CHANNELS));
        EXPECT_EQ(interleaved.front(), 0.0);
    }

    TEST_F(BufferTeardownTest, ABufferAddedAfterTerminationIsAttachedAgain)
    {
        access->terminate_active_buffers();
        const auto buffer = std::make_shared<Buffers::AudioBuffer>();

        access->add_buffer(buffer, Buffers::AUDIO_BACKEND, 0);

        EXPECT_EQ(access->get_audio_buffers(Buffers::AUDIO_BACKEND, 0),
            (std::vector<std::shared_ptr<Buffers::AudioBuffer>> { buffer }));
    }

    TEST_F(BufferTeardownTest, TheManagerCanBeQueriedAndEmptiedAgainAfterTermination)
    {
        Buffers::BufferManager manager;
        const auto buffer = std::make_shared<Buffers::AudioBuffer>();
        manager.add_buffer(buffer, Buffers::AUDIO_BACKEND, 0);

        manager.terminate_active_buffers();

        EXPECT_TRUE(manager.get_buffers(Buffers::AUDIO_BACKEND, 0).empty());
        EXPECT_NO_THROW(manager.remove_buffer(buffer, Buffers::AUDIO_BACKEND, 0));
        EXPECT_NO_THROW(manager.terminate_active_buffers());
    }

    class BufferTeardownDeviceTest : public VulkanDeviceTest {
    protected:
        void SetUp() override
        {
            VulkanDeviceTest::SetUp();
            if (IsSkipped())
                return;
            units = std::make_unique<Buffers::TokenUnitManager>(
                Buffers::AUDIO_BACKEND, Buffers::GRAPHICS_BACKEND, BUFFER_TEARDOWN_UNIT_SIZE);
            access = std::make_unique<Buffers::BufferAccessControl>(*units);
        }

        void TearDown() override
        {
            if (access)
                access->terminate_active_buffers();
        }

        std::vector<std::shared_ptr<Buffers::VKBuffer>> attach_graphics()
        {
            std::vector<std::shared_ptr<Buffers::VKBuffer>> attached;
            for (int i = 0; i < BUFFER_TEARDOWN_CHILDREN; ++i) {
                auto buffer = make_storage();
                access->add_buffer(buffer, Buffers::GRAPHICS_BACKEND);
                attached.push_back(std::move(buffer));
            }
            return attached;
        }

        std::unique_ptr<Buffers::TokenUnitManager> units;
        std::unique_ptr<Buffers::BufferAccessControl> access;
    };

    MAYAFLUX_TEST_WITH(TEST_F, BufferTeardownDeviceTest, EveryGraphicsChildIsRemovedAndReleased, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto attached = attach_graphics();
        const auto root = access->get_root_graphics_buffer(Buffers::GRAPHICS_BACKEND);

        access->terminate_active_buffers();

        EXPECT_TRUE(access->get_graphics_buffers(Buffers::GRAPHICS_BACKEND).empty());
        EXPECT_EQ(access->get_root_graphics_buffer(Buffers::GRAPHICS_BACKEND), root);
        for (const auto& buffer : attached) {
            EXPECT_FALSE(buffer->is_initialized());
        }
    }

    MAYAFLUX_TEST_WITH(TEST_F, BufferTeardownDeviceTest, RemovingAReleasedGraphicsBufferThroughAnotherControlIsHarmless, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto attached = attach_graphics();
        Buffers::BufferAccessControl other(*units);

        access->terminate_active_buffers();

        EXPECT_NO_THROW(other.remove_buffer(attached.front(), Buffers::GRAPHICS_BACKEND));
        EXPECT_NO_THROW(access->remove_buffer(attached.back(), Buffers::GRAPHICS_BACKEND));
        EXPECT_NO_THROW(access->terminate_active_buffers());
    }

    MAYAFLUX_TEST_WITH(TEST_F, BufferTeardownDeviceTest, AGraphicsBufferAddedAfterTerminationIsInitializedAgain, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto attached = attach_graphics();
        access->terminate_active_buffers();

        access->add_buffer(attached.front(), Buffers::GRAPHICS_BACKEND);

        EXPECT_TRUE(attached.front()->is_initialized());
        EXPECT_EQ(access->get_graphics_buffers(Buffers::GRAPHICS_BACKEND).size(), 1U);
    }

}
}
