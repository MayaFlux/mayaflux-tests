#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/ComputeGrammar.hpp"
#include "MayaFlux/Yantra/Transformers/GpuSpectralTransformer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Yantra::GpuSpectralTransformer;
    using Yantra::SpectralOperation;
    using Yantra::SpectralTransformer;
    using Yantra::SpectralTransformerConfig;
    using SpectralDatum = Yantra::Datum<std::vector<Kakshya::DataVariant>>;

    constexpr std::array<SpectralOperation, 8> k_spectral_members {
        SpectralOperation::FREQUENCY_SHIFT, SpectralOperation::PITCH_SHIFT, SpectralOperation::SPECTRAL_FILTER,
        SpectralOperation::HARMONIC_ENHANCE, SpectralOperation::SPECTRAL_GATE,
        SpectralOperation::INVERT, SpectralOperation::TIME_STRETCH, SpectralOperation::SELECTION_GAIN
    };

    std::vector<double> spectral_noise(size_t count, uint64_t seed)
    {
        std::mt19937_64 engine(seed);
        std::uniform_real_distribution<double> distribution(-0.5, 0.5);
        std::vector<double> out(count);
        for (auto& value : out) {
            value = distribution(engine);
        }
        return out;
    }

    SpectralDatum spectral_input(size_t count, uint64_t seed)
    {
        return SpectralDatum { std::vector<Kakshya::DataVariant> {
            spectral_noise(count, seed), spectral_noise(count, seed + 1) } };
    }

    SpectralTransformerConfig spectral_settings(SpectralOperation operation, uint32_t window, uint32_t hop, double ratio = 1.5)
    {
        SpectralTransformerConfig config;
        config.operation = operation;
        config.window_size = window;
        config.hop_size = hop;
        config.shift_hz = 700.0;
        config.pitch_ratio = ratio;
        config.stretch_factor = ratio;
        config.low_freq = 900.0;
        config.high_freq = 7000.0;
        config.enhancement_factor = 3.0;
        config.threshold = 8.0;
        config.selection_first = 1500.0;
        config.selection_end = 3800.0;
        config.inside_gain = 0.2;
        config.outside_gain = 0.9;
        config.feather_samples = 300.0;
        config.feather_hz = 500.0;
        return config;
    }

    const std::vector<double>& spectral_channel(const SpectralDatum& datum, size_t channel)
    {
        return std::get<std::vector<double>>(datum.data.at(channel));
    }

    void expect_same_audio(const SpectralDatum& got, const SpectralDatum& want)
    {
        ASSERT_EQ(got.data.size(), want.data.size());
        for (size_t c = 0; c < want.data.size(); ++c) {
            const auto& g = spectral_channel(got, c);
            const auto& w = spectral_channel(want, c);
            ASSERT_EQ(g.size(), w.size()) << "channel " << c;
            size_t wrong = 0;
            size_t first = w.size();
            for (size_t i = 0; i < w.size(); ++i) {
                if (!(std::abs(g[i] - w[i]) <= 1.0e-8)) {
                    first = std::min(first, i);
                    ++wrong;
                }
            }
            EXPECT_EQ(wrong, 0U) << "channel " << c << ": " << wrong << " of " << w.size() << " differ, the first at " << first;
        }
    }

    void expect_matches_cpu(const SpectralTransformerConfig& config, const SpectralDatum& input)
    {
        SCOPED_TRACE(::testing::Message() << "operation " << static_cast<int>(static_cast<SpectralOperation>(config.operation))
                                          << " window " << config.window_size << " hop " << config.hop_size
                                          << " ratio " << config.pitch_ratio);
        SpectralTransformer<> cpu(config);
        GpuSpectralTransformer<> gpu(config);
        expect_same_audio(gpu.apply_operation(input), cpu.apply_operation(input));
    }

    template <typename Fixture>
    class GpuSpectralTransformerTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(GpuSpectralTransformerTest, HardwareOptions);

    TYPED_TEST(GpuSpectralTransformerTest, EveryMemberMatchesTheCpuAcrossWindowAndHopRelations)
    {
        const auto input = spectral_input(5000, 201);
        for (const auto operation : k_spectral_members) {
            for (const auto& [window, hop] : std::vector<std::pair<uint32_t, uint32_t>> {
                     { 512, 128 }, { 256, 256 }, { 128, 200 }, { 1024, 300 } }) {
                expect_matches_cpu(spectral_settings(operation, window, hop), input);
            }
        }
    }

    TYPED_TEST(GpuSpectralTransformerTest, AChannelShorterThanOneWindowMatchesTheCpu)
    {
        const auto input = spectral_input(300, 202);
        for (const auto operation : k_spectral_members) {
            expect_matches_cpu(spectral_settings(operation, 1024, 256), input);
        }
    }

    TYPED_TEST(GpuSpectralTransformerTest, PitchRatiosAboveBelowAndAtOneMatchTheCpu)
    {
        const auto input = spectral_input(6000, 203);
        for (const double ratio : { 0.5, 0.75, 1.0, 1.3, 2.0 }) {
            expect_matches_cpu(spectral_settings(SpectralOperation::PITCH_SHIFT, 512, 128, ratio), input);
        }
    }

    TYPED_TEST(GpuSpectralTransformerTest, FrequencyShiftsBothWaysAndPastNyquistMatchTheCpu)
    {
        const auto input = spectral_input(6000, 211);
        for (const double shift : { -23000.0, -900.0, 0.0, 5.5, 900.0, 23000.0 }) {
            auto config = spectral_settings(SpectralOperation::FREQUENCY_SHIFT, 512, 128);
            config.shift_hz = shift;
            expect_matches_cpu(config, input);
        }
    }

    TYPED_TEST(GpuSpectralTransformerTest, AChannelTakenInSeveralBatchesHasNoSeam)
    {
        const auto input = spectral_input(140000, 204);
        for (const auto operation : { SpectralOperation::SPECTRAL_FILTER, SpectralOperation::SPECTRAL_GATE,
                 SpectralOperation::PITCH_SHIFT, SpectralOperation::FREQUENCY_SHIFT, SpectralOperation::INVERT,
                 SpectralOperation::TIME_STRETCH, SpectralOperation::SELECTION_GAIN }) {
            expect_matches_cpu(spectral_settings(operation, 64, 16), input);
        }
    }

    TYPED_TEST(GpuSpectralTransformerTest, OneInstanceFollowsChangesOfOperationWindowAndLength)
    {
        GpuSpectralTransformer<> gpu;
        for (const auto& config : { spectral_settings(SpectralOperation::SPECTRAL_FILTER, 512, 128),
                 spectral_settings(SpectralOperation::SPECTRAL_GATE, 512, 128),
                 spectral_settings(SpectralOperation::PITCH_SHIFT, 512, 128),
                 spectral_settings(SpectralOperation::HARMONIC_ENHANCE, 512, 128),
                 spectral_settings(SpectralOperation::SPECTRAL_GATE, 512, 128),
                 spectral_settings(SpectralOperation::HARMONIC_ENHANCE, 256, 64),
                 spectral_settings(SpectralOperation::SPECTRAL_GATE, 1024, 512),
                 spectral_settings(SpectralOperation::SPECTRAL_FILTER, 512, 128) }) {
            for (const size_t length : { size_t { 4000 }, size_t { 900 } }) {
                const auto input = spectral_input(length, 205 + length);
                gpu.set_config(config);
                SpectralTransformer<> cpu(config);
                expect_same_audio(gpu.apply_operation(input), cpu.apply_operation(input));
            }
        }
    }

    TYPED_TEST(GpuSpectralTransformerTest, AnEmptyChannelStaysEmptyBesideAFullOne)
    {
        const SpectralDatum input { std::vector<Kakshya::DataVariant> { spectral_noise(2000, 206), std::vector<double> {} } };
        for (const auto operation : k_spectral_members) {
            expect_matches_cpu(spectral_settings(operation, 256, 64), input);
        }
    }

    TYPED_TEST(GpuSpectralTransformerTest, TheInPlaceStrategyWritesWhereTheCpuWrites)
    {
        auto config = spectral_settings(SpectralOperation::SPECTRAL_FILTER, 512, 128);
        config.strategy = Yantra::TransformationStrategy::IN_PLACE;
        const auto for_gpu = spectral_input(3000, 207);
        const auto for_cpu = spectral_input(3000, 207);

        GpuSpectralTransformer<> gpu(config);
        SpectralTransformer<> cpu(config);
        const auto from_gpu = gpu.apply_operation(for_gpu);
        const auto from_cpu = cpu.apply_operation(for_cpu);

        expect_same_audio(from_gpu, from_cpu);
        expect_same_audio(for_gpu, for_cpu);
    }

    TYPED_TEST(GpuSpectralTransformerTest, FitnessPassesTheCpuOnlyForLongChannels)
    {
        EXPECT_LT(GpuSpectralTransformer<>::fitness(spectral_input(100, 208)), 1.0F);
        EXPECT_GT(GpuSpectralTransformer<>::fitness(spectral_input(20000, 208)), 1.0F);
    }

    TYPED_TEST(GpuSpectralTransformerTest, AGrammarGivesAWindowTheDeviceCannotRunToTheCpu)
    {
        const auto config = spectral_settings(SpectralOperation::SPECTRAL_FILTER, 4096, 1024);
        const auto input = spectral_input(20000, 209);

        const auto grammar = Yantra::ComputationGrammar::Builder()
                                 .rule(SpectralOperation::SPECTRAL_FILTER, config)
                                 .build();
        SpectralTransformer<> cpu(config);
        expect_same_audio(grammar->process(input), cpu.apply_operation(input));

        const auto pinned = Yantra::ComputationGrammar::Builder()
                                .rule(SpectralOperation::SPECTRAL_FILTER, config)
                                .on(Yantra::targets::vulkan)
                                .build();
        EXPECT_THROW(static_cast<void>(pinned->process(input)), std::runtime_error);
    }

    TYPED_TEST(GpuSpectralTransformerTest, AGrammarPinnedToVulkanRunsEveryMember)
    {
        const auto input = spectral_input(5000, 210);
        for (const auto operation : k_spectral_members) {
            const auto config = spectral_settings(operation, 512, 128);
            const auto pinned = Yantra::ComputationGrammar::Builder()
                                    .rule(operation, config)
                                    .on(Yantra::targets::vulkan)
                                    .build();
            SpectralTransformer<> cpu(config);
            expect_same_audio(pinned->process(input), cpu.apply_operation(input));
        }
    }

    MAYAFLUX_TEST_WITH(TEST, GpuSpectralTransformerDeclineTest, DeclinesOnlyWhatTheDeviceCannotRun, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        const auto runs = [](uint32_t window, uint32_t hop, double ratio = 1.5,
                              SpectralOperation operation = SpectralOperation::PITCH_SHIFT) {
            return GpuSpectralTransformer<>::runs_on_device(spectral_settings(operation, window, hop, ratio));
        };

        EXPECT_TRUE(runs(2, 1));
        EXPECT_TRUE(runs(2048, 512));
        EXPECT_FALSE(runs(0, 128));
        EXPECT_FALSE(runs(1, 128));
        EXPECT_FALSE(runs(1000, 128));
        EXPECT_FALSE(runs(4096, 128));
        EXPECT_FALSE(runs(512, 0));
        EXPECT_FALSE(runs(512, GpuSpectralTransformer<>::max_hop + 1));
        EXPECT_FALSE(runs(512, 128, 0.0));
        EXPECT_FALSE(runs(512, 128, -1.0));
        EXPECT_FALSE(runs(512, 128, std::numeric_limits<double>::quiet_NaN()));
        EXPECT_FALSE(runs(512, 1, 0.4));
        EXPECT_TRUE(runs(512, 1, 0.4, SpectralOperation::SPECTRAL_FILTER));

        GpuSpectralTransformer<> transformer(spectral_settings(SpectralOperation::SPECTRAL_FILTER, 512, 128));
        const SpectralDatum not_a_number { std::vector<Kakshya::DataVariant> {
            std::vector<double> { 0.0, std::numeric_limits<double>::quiet_NaN() } } };
        EXPECT_TRUE(transformer.validate_input(spectral_input(16, 211)));
        EXPECT_FALSE(transformer.validate_input(not_a_number));
    }

    MAYAFLUX_TEST_WITH(TEST, GpuSpectralTransformerRegistryTest, IsAVulkanCandidateBesideTheCpuForEveryMember, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        const auto registry = Yantra::make_default_registry();
        for (const auto operation : k_spectral_members) {
            const auto found = registry.resolve(Yantra::ComputationSignature(operation), nullptr);
            ASSERT_EQ(found.size(), 2U);
            EXPECT_EQ(found[0].target, Yantra::targets::cpu);
            EXPECT_EQ(found[1].target, Yantra::targets::vulkan);
        }
    }

} // namespace
} // namespace MayaFlux::Test
