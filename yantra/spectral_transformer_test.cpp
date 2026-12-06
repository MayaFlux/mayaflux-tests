#include "MayaFlux/Kinesis/Discrete/Spectral.hpp"
#include "MayaFlux/Yantra/Transformers/SpectralTransformer.hpp"
#include "transformer_helpers.hpp"

#include <gtest/gtest.h>
#include "../support/test_metadata.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::SpectralOperation;
    using Yantra::SpectralTransformer;
    using Yantra::SpectralTransformerConfig;
    namespace D = Kinesis::Discrete;

    constexpr std::size_t k_spectral_transformer_samples = 4096;
    constexpr double k_sample_rate = 48000.0;

    const char* operation_name(SpectralOperation op)
    {
        switch (op) {
        case SpectralOperation::FREQUENCY_SHIFT:
            return "FrequencyShift";
        case SpectralOperation::PITCH_SHIFT:
            return "PitchShift";
        case SpectralOperation::SPECTRAL_FILTER:
            return "SpectralFilter";
        case SpectralOperation::HARMONIC_ENHANCE:
            return "HarmonicEnhance";
        case SpectralOperation::SPECTRAL_GATE:
            return "SpectralGate";
        case SpectralOperation::INVERT:
            return "Invert";
        case SpectralOperation::TIME_STRETCH:
            return "TimeStretch";
        case SpectralOperation::SELECTION_GAIN:
            return "SelectionGain";
        }
        return "Unknown";
    }

    SpectralTransformerConfig config_for(SpectralOperation op)
    {
        SpectralTransformerConfig cfg;
        cfg.operation = op;
        cfg.shift_hz = 200.0;
        cfg.pitch_ratio = 2.0;
        cfg.stretch_factor = 1.5;
        cfg.low_freq = 200.0;
        cfg.high_freq = 4000.0;
        cfg.enhancement_factor = 2.0;
        cfg.threshold = -30.0;
        cfg.selection_first = 512.0;
        cfg.selection_end = 2500.0;
        cfg.inside_gain = 0.25;
        cfg.outside_gain = 1.0;
        cfg.feather_samples = 256.0;
        cfg.feather_hz = 300.0;
        cfg.sample_rate = k_sample_rate;
        return cfg;
    }

    std::vector<double> kinesis_expectation(const SpectralTransformerConfig& cfg, std::span<const double> src)
    {
        const auto window = cfg.window_size;
        const auto hop = cfg.hop_size;
        switch (static_cast<SpectralOperation>(cfg.operation)) {
        case SpectralOperation::FREQUENCY_SHIFT:
            return D::frequency_shift(src, cfg.shift_hz, cfg.sample_rate, window, hop);
        case SpectralOperation::INVERT:
            return D::spectral_invert(src, window, hop);
        case SpectralOperation::TIME_STRETCH:
            return D::phase_vocoder_stretch(src, cfg.stretch_factor, window, hop);
        case SpectralOperation::PITCH_SHIFT:
            return D::pitch_shift(src, cfg.pitch_ratio, window, hop);
        case SpectralOperation::SPECTRAL_FILTER:
            return D::spectral_filter(src, cfg.low_freq, cfg.high_freq, cfg.sample_rate, window, hop);
        case SpectralOperation::HARMONIC_ENHANCE:
            return D::harmonic_enhance(src, cfg.enhancement_factor, window, hop);
        case SpectralOperation::SPECTRAL_GATE:
            return D::spectral_gate(src, cfg.threshold, window, hop);
        case SpectralOperation::SELECTION_GAIN:
            return D::select_gain(src, Yantra::selection_of(cfg), cfg.inside_gain, cfg.outside_gain, cfg.sample_rate, window, hop);
        }
        return {};
    }

    Yantra::Datum<std::vector<Kakshya::DataVariant>> spectral_transformer_two_channel_input()
    {
        return to_datum({ sine_samples(k_spectral_transformer_samples, 440.0, k_sample_rate, 0.5), sine_samples(k_spectral_transformer_samples, 3000.0, k_sample_rate, 0.25) });
    }

    class SpectralOperationTest : public ::testing::TestWithParam<SpectralOperation> {
    };

    INSTANTIATE_TEST_SUITE_P(Operations, SpectralOperationTest,
        ::testing::Values(
            SpectralOperation::FREQUENCY_SHIFT,
            SpectralOperation::PITCH_SHIFT,
            SpectralOperation::SPECTRAL_FILTER,
            SpectralOperation::HARMONIC_ENHANCE,
            SpectralOperation::SPECTRAL_GATE,
            SpectralOperation::INVERT,
            SpectralOperation::TIME_STRETCH,
            SpectralOperation::SELECTION_GAIN),
        [](const ::testing::TestParamInfo<SpectralOperation>& info) {
            return std::string(operation_name(info.param));
        });

    TEST_P(SpectralOperationTest, PreservesChannelCountAndSampleCount)
    {
        auto cfg = config_for(GetParam());
        cfg.stretch_factor = 1.0;
        SpectralTransformer<> transformer(cfg);

        const auto result = transformer.apply_operation(spectral_transformer_two_channel_input());

        ASSERT_EQ(result.data.size(), 2U);
        EXPECT_EQ(channel_samples(result, 0).size(), k_spectral_transformer_samples);
        EXPECT_EQ(channel_samples(result, 1).size(), k_spectral_transformer_samples);
    }

    TEST_P(SpectralOperationTest, EveryOutputSampleIsFinite)
    {
        SpectralTransformer<> transformer(config_for(GetParam()));

        const auto result = transformer.apply_operation(spectral_transformer_two_channel_input());

        for (std::size_t ch = 0; ch < 2; ++ch) {
            for (double sample : channel_samples(result, ch)) {
                EXPECT_TRUE(std::isfinite(sample)) << "Channel " << ch;
            }
        }
    }

    TEST_P(SpectralOperationTest, MatchesTheKinesisCallWithItsSettings)
    {
        const auto cfg = config_for(GetParam());
        SpectralTransformer<> transformer(cfg);

        const auto input = spectral_transformer_two_channel_input();
        const auto result = transformer.apply_operation(input);

        for (std::size_t ch = 0; ch < 2; ++ch) {
            const auto expected = kinesis_expectation(cfg, channel_samples(input, ch));
            const auto out = channel_samples(result, ch);
            ASSERT_EQ(out.size(), expected.size()) << "Channel " << ch;
            for (std::size_t i = 0; i < expected.size(); ++i) {
                EXPECT_NEAR(out[i], expected[i], 1e-9) << "Channel " << ch << " sample " << i;
            }
        }
    }

    class SpectralTransformerTest : public ::testing::Test {
    };

    TEST_F(SpectralTransformerTest, AFrequencyShiftMovesAToneByHertzAndNotByRatio)
    {
        constexpr std::size_t count = 16384;
        const double tone = 64.0 * k_sample_rate / 1024.0;
        const double moved = 20.0 * k_sample_rate / 1024.0;
        const auto source = sine_samples(count, tone, k_sample_rate, 0.5);
        const auto out = D::frequency_shift(source, moved, k_sample_rate, 1024, 256);

        const auto energy_at = [&](double frequency) {
            std::complex<double> sum {};
            for (std::size_t n = 2048; n < count - 2048; ++n) {
                sum += out[n] * std::polar(1.0, -2.0 * std::numbers::pi * frequency * static_cast<double>(n) / k_sample_rate);
            }
            return std::abs(sum) / static_cast<double>(count - 4096);
        };

        EXPECT_NEAR(energy_at(tone + moved), 0.25, 0.01);
        EXPECT_LT(energy_at(tone), 0.005);
        EXPECT_LT(energy_at(tone - moved), 0.005);
    }

    TEST_F(SpectralTransformerTest, AFrequencyShiftPastNyquistIsRemovedAndNotFolded)
    {
        const auto source = sine_samples(8192, 20000.0, k_sample_rate, 0.5);
        const auto out = D::frequency_shift(source, 10000.0, k_sample_rate, 1024, 256);
        ASSERT_EQ(out.size(), source.size());
        for (std::size_t i = 1024; i < out.size() - 1024; ++i) {
            EXPECT_LT(std::abs(out[i]), 1.0e-6) << "Sample " << i;
        }
    }

    TEST_F(SpectralTransformerTest, DefaultsAreTheStandardWindow)
    {
        SpectralTransformer<> transformer;

        EXPECT_EQ(transformer.config<SpectralTransformerConfig>().window_size, 1024U);
        EXPECT_EQ(transformer.config<SpectralTransformerConfig>().hop_size, 512U);
    }

    TEST_F(SpectralTransformerTest, SetConfigReplacesTheOperation)
    {
        SpectralTransformerConfig gate;
        gate.operation = SpectralOperation::SPECTRAL_GATE;
        gate.threshold = -30.0;
        SpectralTransformer<> transformer(gate);

        SpectralTransformerConfig filter;
        filter.operation = SpectralOperation::SPECTRAL_FILTER;
        filter.low_freq = 200.0;
        filter.high_freq = 4000.0;
        filter.sample_rate = k_sample_rate;
        transformer.set_config(filter);

        const auto input = spectral_transformer_two_channel_input();
        const auto result = transformer.apply_operation(input);

        const auto expected = D::spectral_filter(channel_samples(input, 0), 200.0, 4000.0, k_sample_rate, 1024, 512);
        const auto out = channel_samples(result, 0);
        ASSERT_EQ(out.size(), expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(out[i], expected[i], 1e-9) << "Sample " << i;
        }
    }

    TEST_F(SpectralTransformerTest, ConfigReadBackKeepsPitchRatio)
    {
        SpectralTransformerConfig cfg;
        cfg.pitch_ratio = 1.5;
        SpectralTransformer<> transformer(cfg);

        EXPECT_EQ(transformer.config<SpectralTransformerConfig>().pitch_ratio, 1.5);
    }

    TEST(SpectralSelectionTransformerTest, ASpectralRegionSetsTheSelectionThroughTheSettingsWindow)
    {
        SpectralTransformerConfig base;
        base.sample_rate = 48000.0;
        base.window_size = 1024;
        base.inside_gain = 0.5;

        const auto cfg = Yantra::with_selection(base, Kakshya::Region::spectral_span(100, 900, 10, 20));

        EXPECT_EQ(static_cast<SpectralOperation>(cfg.operation), SpectralOperation::SELECTION_GAIN);
        EXPECT_DOUBLE_EQ(cfg.selection_first, 100.0);
        EXPECT_DOUBLE_EQ(cfg.selection_end, 900.0);
        EXPECT_DOUBLE_EQ(cfg.low_freq, 10.0 * 48000.0 / 1024.0);
        EXPECT_DOUBLE_EQ(cfg.high_freq, 20.0 * 48000.0 / 1024.0);
        EXPECT_DOUBLE_EQ(cfg.inside_gain, 0.5);
    }

    TEST(SpectralSelectionTransformerTest, TheSameRegionMeansTheSameBinAtAnotherWindow)
    {
        SpectralTransformerConfig coarse;
        coarse.window_size = 512;
        SpectralTransformerConfig fine;
        fine.window_size = 2048;
        const auto region = Kakshya::Region::spectral_span(0, 1000, 8, 16);

        const auto low = Yantra::with_selection(coarse, region);
        const auto high = Yantra::with_selection(fine, region);

        EXPECT_NEAR(low.low_freq, 4.0 * high.low_freq, 1e-9);
    }

    TEST(SpectralSelectionTransformerTest, ARegionWithoutBinsIsRefused)
    {
        EXPECT_THROW(static_cast<void>(Yantra::with_selection({}, Kakshya::Region::time_span(0, 100))), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(Yantra::with_selection({}, Kakshya::Region())), std::invalid_argument);
    }

    TEST(SpectralSelectionTransformerTest, AHoleInTheBandOfOneToneLeavesTheOtherToneAlone)
    {
        auto cfg = config_for(SpectralOperation::SELECTION_GAIN);
        cfg.low_freq = 2500.0;
        cfg.high_freq = 3500.0;
        cfg.selection_first = 0.0;
        cfg.selection_end = static_cast<double>(k_spectral_transformer_samples);
        cfg.inside_gain = 0.0;
        cfg.feather_samples = 0.0;
        cfg.feather_hz = 0.0;
        SpectralTransformer<> transformer(cfg);

        const auto input = spectral_transformer_two_channel_input();
        const auto result = transformer.apply_operation(input);

        const auto kept = channel_samples(result, 0);
        const auto original = channel_samples(input, 0);
        const auto removed = channel_samples(result, 1);
        for (std::size_t i = 0; i < k_spectral_transformer_samples; ++i) {
            EXPECT_NEAR(kept[i], original[i], 1e-3) << i;
            EXPECT_NEAR(removed[i], 0.0, 1e-3) << i;
        }
    }

}
}
