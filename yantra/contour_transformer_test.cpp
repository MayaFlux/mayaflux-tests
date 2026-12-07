#include "MayaFlux/Yantra/Workflows/Granular/ContourTransformer.hpp"
#include "../support/audio_container.hpp"

#include <gtest/gtest.h>
#include "../support/test_metadata.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::Granular::ContourQuantity;
    using Yantra::Granular::ContourTransformer;
    using Yantra::Granular::ContourTransformerConfig;
    using Grains = Yantra::Datum<Kakshya::RegionGroup>;

    constexpr size_t k_half = 24000;

    /** A tone, @p first loud over the first half and @p second over the second. */
    std::vector<double> two_levels(double first, double second, double period = 64.0)
    {
        std::vector<double> data(2 * k_half);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = (i < k_half ? first : second) * std::sin(2.0 * std::numbers::pi * static_cast<double>(i) / period);
        }
        return data;
    }

    Kakshya::RegionGroup grains_of(const std::vector<std::pair<uint64_t, uint64_t>>& stretches)
    {
        Kakshya::RegionGroup group("grains");
        for (const auto& [first, end] : stretches) {
            group.add_region(Kakshya::Region::audio_span(first, end - 1, 0, 0));
        }
        return group;
    }

    std::vector<double> channel(const Yantra::Datum<std::vector<Kakshya::DataVariant>>& answer, size_t index = 0)
    {
        return std::get<std::vector<double>>(answer.data.at(index));
    }

    double level(const std::vector<double>& samples, size_t first, size_t end)
    {
        double squares = 0.0;
        for (size_t i = first; i < end; ++i) {
            squares += samples[i] * samples[i];
        }
        return std::sqrt(squares / static_cast<double>(end - first));
    }

    ContourTransformerConfig moving_level()
    {
        ContourTransformerConfig config;
        config.quantity = ContourQuantity::LEVEL;
        return config;
    }

    const std::vector<std::pair<uint64_t, uint64_t>> k_swapped { { k_half, 2 * k_half }, { 0, k_half } };

    TEST(ContourTransformerLevelTest, SwappedGrainsSwapTheLevelsAndKeepTheSamplesWhereTheyAre)
    {
        const auto source = two_levels(0.6, 0.15);
        const auto container = make_audio_container(source);

        const auto moved = channel(ContourTransformer(moving_level()).apply_operation(Grains { grains_of(k_swapped), container }));

        ASSERT_EQ(moved.size(), source.size());
        EXPECT_NEAR(level(moved, 4000, 20000), level(source, 28000, 44000), 0.02 * level(source, 28000, 44000));
        EXPECT_NEAR(level(moved, 28000, 44000), level(source, 4000, 20000), 0.02 * level(source, 4000, 20000));
        EXPECT_GT(moved[16] * source[16], 0.0) << "the first half still holds its own samples, only quieter";
    }

    TEST(ContourTransformerLevelTest, GrainsInTheirOwnOrderLeaveTheSoundAsItIs)
    {
        const auto source = two_levels(0.6, 0.15);
        const auto container = make_audio_container(source);

        const auto moved = channel(ContourTransformer(moving_level()).apply_operation(
            Grains { grains_of({ { 0, k_half }, { k_half, 2 * k_half } }), container }));

        ASSERT_EQ(moved.size(), source.size());
        for (size_t i = 0; i < source.size(); i += 97) {
            EXPECT_NEAR(moved[i], source[i], 1e-12) << "frame " << i;
        }
    }

    TEST(ContourTransformerLevelTest, FramesPastTheGrainsAreLeftAsTheyAre)
    {
        const auto source = two_levels(0.6, 0.15);
        const auto container = make_audio_container(source);

        const auto moved = channel(ContourTransformer(moving_level()).apply_operation(
            Grains { grains_of({ { k_half, 2 * k_half } }), container }));

        EXPECT_NEAR(level(moved, 4000, 20000), level(source, 28000, 44000), 0.02 * level(source, 28000, 44000));
        for (size_t i = k_half + 2048; i < source.size(); i += 97) {
            EXPECT_DOUBLE_EQ(moved[i], source[i]) << "frame " << i;
        }
    }

    TEST(ContourTransformerLevelTest, NearSilenceIsRaisedNoMoreThanTheMostGain)
    {
        const auto source = two_levels(0.6, 0.0006);
        const auto container = make_audio_container(source);

        const auto moved = channel(ContourTransformer(moving_level()).apply_operation(Grains { grains_of(k_swapped), container }));

        EXPECT_NEAR(level(moved, 28000, 44000), 8.0 * level(source, 28000, 44000), 0.02 * 8.0 * level(source, 28000, 44000));
    }

    TEST(ContourTransformerLevelTest, EveryChannelOfAnInterleavedSoundFollowsTheMeasuredOne)
    {
        const auto measured = two_levels(0.6, 0.15);
        const auto steady = two_levels(0.3, 0.3, 50.0);
        const auto container = make_audio_container(std::vector<std::vector<double>> { measured, steady }, 48000,
            Kakshya::OrganizationStrategy::INTERLEAVED);

        const auto answer = ContourTransformer(moving_level()).apply_operation(Grains { grains_of(k_swapped), container });

        ASSERT_EQ(answer.data.size(), 2U);
        const auto other = channel(answer, 1);
        ASSERT_EQ(other.size(), steady.size());
        EXPECT_NEAR(level(other, 4000, 20000) / level(steady, 4000, 20000), 0.25, 0.01);
        EXPECT_NEAR(level(other, 28000, 44000) / level(steady, 28000, 44000), 4.0, 0.08);
    }

    TEST(ContourTransformerEdgeTest, GrainsWithoutTheirSoundOrAMissingChannelAreNotTransformed)
    {
        ContourTransformer transformer(moving_level());
        EXPECT_TRUE(transformer.apply_operation(Grains { grains_of(k_swapped) }).data.empty())
            << "grains without their sound fail validation and nothing is transformed";

        auto elsewhere = moving_level();
        elsewhere.channel = 3;
        const auto container = make_audio_container(two_levels(0.6, 0.15));
        EXPECT_THROW(static_cast<void>(ContourTransformer(elsewhere).apply_operation(Grains { grains_of(k_swapped), container })),
            std::runtime_error);
    }

    TEST(ContourTransformerEdgeTest, SettingsThatCannotMoveAreRefused)
    {
        auto hopless = moving_level();
        hopless.hop_size = 0;
        EXPECT_THROW(ContourTransformer { hopless }, std::invalid_argument);

        auto gainless = moving_level();
        gainless.most_gain = 0.0;
        EXPECT_THROW(ContourTransformer { gainless }, std::invalid_argument);
    }

}
}
