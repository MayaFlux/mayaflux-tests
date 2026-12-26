#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/Processors/AudioOutputAccessProcessor.hpp"
#include "MayaFlux/Kakshya/Source/AudioOutputContainer.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/AudioBackendService.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::AudioOutputContainer;
    using Kakshya::OrganizationStrategy;

    constexpr size_t k_block = 8;
    constexpr size_t k_channels = 2;

    class AudioOutputAccessProcessorTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            m_service.get_output_snapshot = [this] { return std::span<const double>(m_snapshot); };
            Registry::BackendRegistry::instance().register_service<Registry::Service::AudioBackendService>(
                [this]() -> void* { return &m_service; });
        }

        void TearDown() override
        {
            Registry::BackendRegistry::instance().unregister_service<Registry::Service::AudioBackendService>();
        }

        /** @brief Snapshot of @p samples values numbered from 1. */
        void offer(size_t samples)
        {
            m_snapshot.resize(samples);
            for (size_t i = 0; i < samples; ++i) {
                m_snapshot[i] = static_cast<double>(i + 1);
            }
            m_snapshot.shrink_to_fit();
        }

        static std::shared_ptr<AudioOutputContainer> make_container(OrganizationStrategy organization)
        {
            Core::GlobalStreamInfo info;
            info.sample_rate = 48000;
            info.buffer_size = static_cast<uint32_t>(k_block);
            info.output.channels = static_cast<uint32_t>(k_channels);
            auto container = std::make_shared<AudioOutputContainer>(info);
            container->get_structure().organization = organization;
            container->create_default_processor();
            return container;
        }

        static std::vector<double> samples_of(const std::vector<Kakshya::DataVariant>& data, size_t index)
        {
            return std::get<std::vector<double>>(data.at(index));
        }

    private:
        Registry::Service::AudioBackendService m_service;
        std::vector<double> m_snapshot;
    };

    TEST_F(AudioOutputAccessProcessorTest, ASnapshotShorterThanTheBlockGivesOnlyItsOwnFrames)
    {
        const auto container = make_container(OrganizationStrategy::PLANAR);
        offer(3 * k_channels);

        container->process_default();

        EXPECT_EQ(container->get_num_frames(), 3U);
        EXPECT_EQ(samples_of(container->get_processed_data(), 0), (std::vector<double> { 1, 3, 5 }));
        EXPECT_EQ(samples_of(container->get_processed_data(), 1), (std::vector<double> { 2, 4, 6 }));
        EXPECT_EQ(samples_of(container->get_data(), 1), (std::vector<double> { 2, 4, 6 }));
    }

    TEST_F(AudioOutputAccessProcessorTest, ARaggedLastFrameIsLeftOut)
    {
        const auto container = make_container(OrganizationStrategy::PLANAR);
        offer(3 * k_channels + 1);

        container->process_default();

        EXPECT_EQ(container->get_num_frames(), 3U);
        EXPECT_EQ(samples_of(container->get_data(), 0), (std::vector<double> { 1, 3, 5 }));
    }

    TEST_F(AudioOutputAccessProcessorTest, ASnapshotWithoutOneWholeFrameAddsNothing)
    {
        const auto container = make_container(OrganizationStrategy::PLANAR);
        offer(k_channels - 1);

        container->process_default();

        EXPECT_EQ(container->get_num_frames(), 0U);
        EXPECT_TRUE(samples_of(container->get_data(), 0).empty());
    }

    TEST_F(AudioOutputAccessProcessorTest, TheHistoryStaysInStepWithTheFrameCountAcrossUnevenSnapshots)
    {
        const auto container = make_container(OrganizationStrategy::PLANAR);

        for (const size_t frames : { size_t { 3 }, k_block, size_t { 1 } }) {
            offer(frames * k_channels);
            container->process_default();
        }

        EXPECT_EQ(container->get_num_frames(), k_block + 4U);
        EXPECT_EQ(samples_of(container->get_data(), 0).size(), k_block + 4U);
        EXPECT_EQ(samples_of(container->get_data(), 1).size(), k_block + 4U);
    }

    TEST_F(AudioOutputAccessProcessorTest, AnInterleavedSnapshotLongerThanTheBlockIsKeptAndCountedWhole)
    {
        const auto container = make_container(OrganizationStrategy::INTERLEAVED);
        offer((k_block + 5) * k_channels);

        container->process_default();

        EXPECT_EQ(container->get_num_frames(), k_block + 5U);
        EXPECT_EQ(samples_of(container->get_data(), 0).size(), (k_block + 5) * k_channels);
        EXPECT_EQ(samples_of(container->get_data(), 0).back(), static_cast<double>((k_block + 5) * k_channels));
    }

    TEST_F(AudioOutputAccessProcessorTest, APlanarSnapshotLongerThanTheBlockLosesNoFrame)
    {
        const auto container = make_container(OrganizationStrategy::PLANAR);
        offer((k_block + 5) * k_channels);

        container->process_default();

        EXPECT_EQ(container->get_num_frames(), k_block + 5U);
        EXPECT_EQ(samples_of(container->get_data(), 1).size(), k_block + 5U);
        EXPECT_EQ(samples_of(container->get_data(), 1).back(), static_cast<double>((k_block + 5) * k_channels));
    }

    TEST_F(AudioOutputAccessProcessorTest, AShortInterleavedSnapshotCountsOnlyWhatItHeld)
    {
        const auto container = make_container(OrganizationStrategy::INTERLEAVED);
        offer(3 * k_channels + 1);

        container->process_default();

        EXPECT_EQ(container->get_num_frames(), 3U);
        EXPECT_EQ(samples_of(container->get_data(), 0).size(), 3U * k_channels);
    }

}
}
