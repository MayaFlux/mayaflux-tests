#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Kriya/Earshot.hpp"
#include "MayaFlux/Kriya/SamplingPipeline.hpp"

#include "MayaFlux/MayaFlux.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::audio_output, ::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))

namespace MayaFlux::Test {
namespace {

    class ApiRigsLifetimeTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            MayaFlux::End();
            MayaFlux::Init(48000, 512, 2, 0);
            MayaFlux::Start();
        }

        void TearDown() override { MayaFlux::End(); }

        template <typename Condition>
        [[nodiscard]] static bool comes(const Condition& condition)
        {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!condition() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            return condition();
        }

        [[nodiscard]] static std::shared_ptr<Kriya::SamplingPipeline> looping_sampler()
        {
            auto sampler = MayaFlux::create_sampler_from_stream(MayaFlux::create_ring(1.0, 1), 0);
            sampler->load(0, sampler->slice_from_stream());
            sampler->play_continuous(0);
            return sampler;
        }
    };

    TEST_F(ApiRigsLifetimeTest, ALoopNobodyHoldsPlaysUntilEnd)
    {
        const std::weak_ptr<Kriya::SamplingPipeline> sampler = looping_sampler();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        ASSERT_FALSE(sampler.expired());

        MayaFlux::End();

        EXPECT_TRUE(sampler.expired());
    }

    TEST_F(ApiRigsLifetimeTest, AStoppedSamplerStaysWhileHeldAndThenGoes)
    {
        auto sampler = looping_sampler();
        const std::weak_ptr<Kriya::SamplingPipeline> watched = sampler;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        sampler->stop();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        EXPECT_TRUE(sampler->pipeline().is_running());

        sampler.reset();
        EXPECT_TRUE(comes([&] { return watched.expired(); }));
    }

    TEST_F(ApiRigsLifetimeTest, AOneShotNobodyHoldsPlaysOutAndGoes)
    {
        std::weak_ptr<Kriya::SamplingPipeline> watched;
        {
            const auto sampler = MayaFlux::create_sampler_from_stream(MayaFlux::create_ring(0.5, 1), 0);
            sampler->play(0, sampler->slice_from_stream().with_looping(false));
            watched = sampler;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        EXPECT_FALSE(watched.expired());

        EXPECT_TRUE(comes([&] { return watched.expired(); }));
    }

    TEST_F(ApiRigsLifetimeTest, AnEarshotNobodyHoldsListensUntilStopped)
    {
        const auto heard = std::make_shared<std::atomic<int>>(0);
        std::weak_ptr<Kriya::Earshot> watched;
        {
            const auto source = vega.AudioBuffer() | Audio[0];
            const auto ears = MayaFlux::create_earshot(source);
            ears->on_heard([heard](const std::shared_ptr<Kakshya::DynamicSoundStream>&, const Kakshya::RegionGroup&) { ++*heard; });
            ears->start();
            watched = ears;
        }
        const int before = heard->load();
        EXPECT_TRUE(comes([&] { return heard->load() > before + 2; }));

        auto ears = watched.lock();
        ASSERT_NE(ears, nullptr);
        ears->stop();
        ears.reset();

        EXPECT_TRUE(comes([&] { return watched.expired(); }));
    }

}
}
