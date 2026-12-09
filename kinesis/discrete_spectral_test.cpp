#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Discrete/Spectral.hpp"

#include <cmath>
#include <complex>
#include <numbers>
#include <random>
#include <vector>

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    namespace D = Kinesis::Discrete;

    constexpr double k_sample_rate = 8000.0;
    constexpr double k_discrete_spectral_tol = 1e-6;

    std::vector<double> discrete_spectral_sine(size_t n, double freq_hz, double amplitude = 1.0)
    {
        std::vector<double> data(n);
        for (size_t i = 0; i < n; ++i) {
            data[i] = amplitude * std::sin(2.0 * std::numbers::pi * freq_hz * static_cast<double>(i) / k_sample_rate);
        }
        return data;
    }

    double rms(const std::vector<double>& data, size_t from, size_t to)
    {
        double sum = 0.0;
        for (size_t i = from; i < to; ++i) {
            sum += data[i] * data[i];
        }
        return std::sqrt(sum / static_cast<double>(to - from));
    }

    size_t zero_crossings(const std::vector<double>& data)
    {
        size_t count = 0;
        for (size_t i = 1; i < data.size(); ++i) {
            if ((data[i - 1] < 0.0) != (data[i] < 0.0)) {
                ++count;
            }
        }
        return count;
    }

    TEST(KinesisSpectralEngineTest, ProcessorRunsOncePerFrameWithIndexInOrder)
    {
        constexpr size_t n = 512;
        constexpr uint32_t window = 64;
        constexpr uint32_t hop = 32;
        const auto src = discrete_spectral_sine(n, 1000.0);

        std::vector<size_t> seen;
        (void)D::apply_spectral(src, window, hop,
            [&seen](std::vector<std::complex<double>>&, size_t f) { seen.push_back(f); });

        const size_t expected_frames = (n - window) / hop + 1;
        ASSERT_EQ(seen.size(), expected_frames);
        for (size_t f = 0; f < seen.size(); ++f) {
            EXPECT_EQ(seen[f], f);
        }
    }

    TEST(KinesisSpectralEngineTest, ShortInputGetsOneFrameAndKeepsItsLength)
    {
        const auto src = discrete_spectral_sine(10, 1000.0);
        size_t calls = 0;
        const auto out = D::apply_spectral(src, 64, 16,
            [&calls](std::vector<std::complex<double>>&, size_t) { ++calls; });

        EXPECT_EQ(calls, 1U);
        EXPECT_EQ(out.size(), src.size());
    }

    TEST(KinesisSpectralEngineTest, EmptyInputGivesEmptyOutput)
    {
        const auto out = D::apply_spectral(std::span<const double> {}, 64, 16,
            [](std::vector<std::complex<double>>&, size_t) { });
        EXPECT_TRUE(out.empty());
    }

    TEST(KinesisSpectralEngineTest, IdentityProcessorReconstructsTheInterior)
    {
        constexpr uint32_t window = 64;
        const auto src = discrete_spectral_sine(512, 440.0, 0.8);

        const auto out = D::apply_spectral(src, window, 16,
            [](std::vector<std::complex<double>>&, size_t) { });

        for (size_t i = window; i + window < src.size(); ++i) {
            EXPECT_NEAR(out[i], src[i], k_discrete_spectral_tol) << "index " << i;
        }
    }

    TEST(KinesisSpectralEngineTest, GateAboveEverythingSilencesOutput)
    {
        const auto src = discrete_spectral_sine(512, 440.0);
        const auto out = D::spectral_gate(src, 300.0, 64, 16);

        for (double v : out) {
            EXPECT_NEAR(v, 0.0, k_discrete_spectral_tol);
        }
    }

    TEST(KinesisSpectralTransformTest, FilterRemovesToneOutsideBand)
    {
        constexpr size_t n = 4096;
        constexpr uint32_t window = 512;
        const auto src = discrete_spectral_sine(n, 1000.0);

        const auto out = D::spectral_filter(src, 2000.0, 4000.0, k_sample_rate, window, 128);

        const double in_rms = rms(src, window, n - window);
        const double out_rms = rms(out, window, n - window);
        EXPECT_LT(out_rms, 0.05 * in_rms);
    }

    TEST(KinesisSpectralTransformTest, FilterKeepsToneInsideBand)
    {
        constexpr size_t n = 4096;
        constexpr uint32_t window = 512;
        const auto src = discrete_spectral_sine(n, 1000.0);

        const auto out = D::spectral_filter(src, 500.0, 1500.0, k_sample_rate, window, 128);

        const double in_rms = rms(src, window, n - window);
        const double out_rms = rms(out, window, n - window);
        EXPECT_NEAR(out_rms / in_rms, 1.0, 0.05);
    }

    TEST(KinesisSpectralTransformTest, InvertKeepsToneLevel)
    {
        const auto src = discrete_spectral_sine(4096, 440.0, 0.5);
        const auto out = D::spectral_invert(src, 512, 128);

        const double in_rms = rms(src, 512, src.size() - 512);
        const double out_rms = rms(out, 512, src.size() - 512);
        EXPECT_NEAR(out_rms / in_rms, 1.0, 0.05);
    }

    TEST(KinesisSpectralTransformTest, UnitEnhancementIsIdentityInTheInterior)
    {
        const auto src = discrete_spectral_sine(512, 440.0, 0.5);
        const auto out = D::harmonic_enhance(src, 1.0, 64, 16);

        for (size_t i = 64; i + 64 < src.size(); ++i) {
            EXPECT_NEAR(out[i], src[i], k_discrete_spectral_tol) << "index " << i;
        }
    }

    TEST(KinesisSpectralPhaseVocoderTest, UnitStretchIsCopy)
    {
        const auto src = discrete_spectral_sine(2048, 300.0);
        const auto out = D::phase_vocoder_stretch(src, 1.0, 256, 64);
        EXPECT_EQ(out, src);
    }

    TEST(KinesisSpectralPhaseVocoderTest, OutputLengthFollowsStretchFactor)
    {
        const auto src = discrete_spectral_sine(2048, 300.0);
        EXPECT_EQ(D::phase_vocoder_stretch(src, 2.0, 256, 64).size(), 4096U);
        EXPECT_EQ(D::phase_vocoder_stretch(src, 0.5, 256, 64).size(), 1024U);
        EXPECT_TRUE(D::phase_vocoder_stretch(src, 0.0, 256, 64).empty());
    }

    TEST(KinesisSpectralPhaseVocoderTest, StretchKeepsConstantSignalConstant)
    {
        constexpr size_t n = 2048;
        constexpr uint32_t window = 256;
        const std::vector<double> src(n, 0.5);

        const auto out = D::phase_vocoder_stretch(src, 2.0, window, 64);

        for (size_t i = window; i + 2 * static_cast<size_t>(window) < out.size(); ++i) {
            EXPECT_NEAR(out[i], 0.5, 1e-3) << "index " << i;
        }
    }

    TEST(KinesisSpectralPhaseVocoderTest, PitchShiftZeroIsCopy)
    {
        const auto src = discrete_spectral_sine(2048, 300.0);
        EXPECT_EQ(D::pitch_shift(src, 1.0, 256, 64), src);
    }

    TEST(KinesisSpectralPhaseVocoderTest, PitchShiftOctaveDoublesFrequency)
    {
        const auto src = discrete_spectral_sine(8000, 100.0);
        const auto out = D::pitch_shift(src, 2.0, 512, 128);

        ASSERT_EQ(out.size(), src.size());
        const double ratio = static_cast<double>(zero_crossings(out))
            / static_cast<double>(zero_crossings(src));
        EXPECT_NEAR(ratio, 2.0, 0.1);
    }

    TEST(KinesisSpectralProjectionTest, AnImpulseHasUnitPowerInEveryBin)
    {
        constexpr uint32_t window = 32;
        constexpr size_t bins = window / 2 + 1;
        std::vector<double> impulse(window, 0.0);
        impulse[0] = 1.0;
        const std::vector<double> ones(bins, 1.0);

        const auto out = D::spectral_projection(impulse, window, window, ones);

        ASSERT_EQ(out.size(), 1U);
        EXPECT_NEAR(out[0], static_cast<double>(bins), 1e-9);
    }

    TEST(KinesisSpectralProjectionTest, ASingleBinRowReadsThePowerOfATonePlacedInThatBin)
    {
        constexpr uint32_t window = 64;
        constexpr size_t bins = window / 2 + 1;
        constexpr size_t tone_bin = 5;
        std::vector<double> tone(window);
        for (size_t n = 0; n < window; ++n) {
            tone[n] = std::cos(2.0 * std::numbers::pi * tone_bin * static_cast<double>(n) / window);
        }
        std::vector<double> weights(2 * bins, 0.0);
        weights[tone_bin] = 1.0;
        weights[bins + 7] = 1.0;

        const auto out = D::spectral_projection(tone, window, window, weights);

        ASSERT_EQ(out.size(), 2U);
        EXPECT_NEAR(out[0], std::pow(window / 2.0, 2.0), 1e-6);
        EXPECT_NEAR(out[1], 0.0, 1e-6);
    }

    TEST(KinesisSpectralProjectionTest, FramesAreWholeAndRowsFollowEachFrame)
    {
        constexpr uint32_t window = 64;
        constexpr size_t bins = window / 2 + 1;
        const std::vector<double> signal = discrete_spectral_sine(300, 500.0);
        const std::vector<double> weights(3 * bins, 1.0);

        const auto out = D::spectral_projection(signal, window, 32, weights);

        EXPECT_EQ(out.size(), 8U * 3U);
        for (size_t frame = 0; frame < 8; ++frame) {
            EXPECT_DOUBLE_EQ(out[frame * 3], out[frame * 3 + 1]);
            EXPECT_DOUBLE_EQ(out[frame * 3], out[frame * 3 + 2]);
        }
    }

    TEST(KinesisSpectralProjectionTest, TheTaperIsAppliedBeforeTheTransform)
    {
        constexpr uint32_t window = 32;
        constexpr size_t bins = window / 2 + 1;
        const std::vector<double> constant(window, 1.0);
        std::vector<double> taper(window, 0.0);
        taper[0] = 1.0;
        const std::vector<double> ones(bins, 1.0);

        const auto out = D::spectral_projection(constant, window, window, ones, taper);

        ASSERT_EQ(out.size(), 1U);
        EXPECT_NEAR(out[0], static_cast<double>(bins), 1e-9);
    }

    TEST(KinesisSpectralProjectionTest, ArgumentsThatDoNotFitReturnNothing)
    {
        const std::vector<double> signal(128, 1.0);
        const std::vector<double> ones(17, 1.0);
        const std::vector<double> ragged(20, 1.0);
        const std::vector<double> short_taper(8, 1.0);

        EXPECT_TRUE(D::spectral_projection(signal, 32, 0, ones).empty());
        EXPECT_TRUE(D::spectral_projection(signal, 1, 8, ones).empty());
        EXPECT_TRUE(D::spectral_projection(signal, 32, 8, {}).empty());
        EXPECT_TRUE(D::spectral_projection(signal, 32, 8, ragged).empty());
        EXPECT_TRUE(D::spectral_projection(signal, 32, 8, ones, short_taper).empty());
    }

    TEST(KinesisSpectralProjectionTest, ASignalShorterThanOneFrameHasNoFrames)
    {
        const std::vector<double> signal(16, 1.0);
        const std::vector<double> ones(17, 1.0);

        EXPECT_TRUE(D::spectral_projection(signal, 32, 8, ones).empty());
    }

    TEST(KinesisSpectralSelectionTest, TheWeightIsOneOnBothEdgesAndFallsMonotonicallyToZeroAtTheFeather)
    {
        const D::SpectralSelection selection { .first = 100.0, .end = 200.0, .low_hz = 500.0, .high_hz = 900.0,
            .feather_samples = 40.0, .feather_hz = 100.0 };

        EXPECT_DOUBLE_EQ(D::selection_weight(selection, 100.0, 500.0), 1.0);
        EXPECT_DOUBLE_EQ(D::selection_weight(selection, 200.0, 900.0), 1.0);
        EXPECT_DOUBLE_EQ(D::selection_weight(selection, 140.0, 700.0), 1.0);
        EXPECT_DOUBLE_EQ(D::selection_weight(selection, 60.0, 700.0), 0.0);
        EXPECT_DOUBLE_EQ(D::selection_weight(selection, 150.0, 1000.0), 0.0);
        EXPECT_NEAR(D::selection_weight(selection, 80.0, 700.0), 0.5, 1e-12);
        double previous = 1.0;
        for (double x = 100.0; x >= 60.0; x -= 1.0) {
            const double w = D::selection_weight(selection, x, 700.0);
            EXPECT_LE(w, previous + 1e-15);
            previous = w;
        }
    }

    TEST(KinesisSpectralSelectionTest, HardEdgesHaveNoFall)
    {
        const D::SpectralSelection selection { .first = 10.0, .end = 20.0, .low_hz = 100.0, .high_hz = 200.0 };

        EXPECT_DOUBLE_EQ(D::selection_weight(selection, 9.999, 150.0), 0.0);
        EXPECT_DOUBLE_EQ(D::selection_weight(selection, 15.0, 200.001), 0.0);
        EXPECT_DOUBLE_EQ(D::selection_weight(selection, 15.0, 150.0), 1.0);
    }

    TEST(KinesisSpectralSelectionTest, TheGainsOfAWindowMirrorAboutNyquistAndBlendInsideToOutside)
    {
        const D::SpectralSelection selection { .first = 0.0, .end = 1000.0, .low_hz = 1000.0, .high_hz = 2000.0 };
        const auto gains = D::selection_gains(selection, 0.25, 1.5, 500.0, 8000.0, 64);

        ASSERT_EQ(gains.size(), 64U);
        for (size_t k = 1; k < 64; ++k) {
            EXPECT_DOUBLE_EQ(gains[k], gains[64 - k]) << k;
        }
        EXPECT_DOUBLE_EQ(gains[0], 1.5);
        EXPECT_DOUBLE_EQ(gains[10], 0.25);
        EXPECT_DOUBLE_EQ(gains[32], 1.5);

        const auto later = D::selection_gains(selection, 0.25, 1.5, 2000.0, 8000.0, 64);
        EXPECT_DOUBLE_EQ(later[10], 1.5);
    }

    TEST(KinesisSpectralSelectionTest, ASumOfTonesIsContinuedAsItselfAtBothEnds)
    {
        const size_t size = 3000;
        const size_t pad = 512;
        const auto tones = [](size_t length, long first) {
            std::vector<double> out(length);
            for (size_t i = 0; i < length; ++i) {
                const double t = static_cast<double>(static_cast<long>(i) + first) / k_sample_rate;
                out[i] = 0.5 * std::sin(2.0 * std::numbers::pi * 440.0 * t + 0.3) + 0.25 * std::sin(2.0 * std::numbers::pi * 3000.0 * t + 1.1);
            }
            return out;
        };
        const auto src = tones(size, 0);
        const auto truth = tones(size + 2 * pad, -static_cast<long>(pad));

        const auto out = D::autoregressive_extension(src, pad);

        ASSERT_EQ(out.size(), truth.size());
        for (size_t i = 0; i < out.size(); ++i) {
            EXPECT_NEAR(out[i], truth[i], 1e-5) << i;
        }
    }

    TEST(KinesisSpectralSelectionTest, ExtensionKeepsTheSignalAndStaysFiniteAndBoundedForAnythingItIsGiven)
    {
        std::mt19937_64 engine(7);
        std::uniform_real_distribution<double> noise(-1.0, 1.0);
        std::vector<double> noisy(2000);
        for (auto& v : noisy) {
            v = noise(engine);
        }
        std::vector<double> stepped(2000, 0.0);
        std::fill(stepped.begin() + 1000, stepped.end(), 1.0);
        std::vector<double> pulsed(2000, 0.0);
        pulsed[1999] = 1.0;
        const std::vector<double>& random = noisy;
        const std::vector<double>& step = stepped;
        const std::vector<double>& impulse = pulsed;
        const std::vector<double> silence(2000, 0.0);
        const std::vector<double> constant(2000, 0.75);

        for (const std::vector<double>* signal : { &random, &step, &impulse, &silence, &constant }) {
            const auto out = D::autoregressive_extension(*signal, 1024);
            ASSERT_EQ(out.size(), signal->size() + 2048);
            EXPECT_TRUE(std::equal(signal->begin(), signal->end(), out.begin() + 1024));
            for (const double v : out) {
                ASSERT_TRUE(std::isfinite(v));
                ASSERT_LE(std::abs(v), 4.0);
            }
        }
        for (const double v : D::autoregressive_extension(silence, 64)) {
            EXPECT_EQ(v, 0.0);
        }
        for (const double v : D::autoregressive_extension(constant, 64)) {
            EXPECT_NEAR(v, 0.75, 1e-6);
        }
    }

    TEST(KinesisSpectralSelectionTest, ExtensionOfNothingOrAlmostNothingHoldsTheEndSampleAndPadZeroChangesNothing)
    {
        EXPECT_TRUE(D::autoregressive_extension({}, 8).empty());
        EXPECT_EQ(D::autoregressive_extension(std::vector<double> { 5.0 }, 3), std::vector<double>(7, 5.0));
        EXPECT_EQ(D::autoregressive_extension(std::vector<double> { 1.0, 2.0, 3.0 }, 2),
            (std::vector<double> { 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0 }));
        const std::vector<double> src { 1.0, -2.0, 0.5, 4.0, -1.0, 3.0 };
        EXPECT_EQ(D::autoregressive_extension(src, 0), src);
    }

    TEST(KinesisSpectralSelectionTest, AToneAndAnotherBandRemovedLeavesTheToneExactAtBothEnds)
    {
        auto src = discrete_spectral_sine(4096, 440.0, 0.5);
        const auto high = discrete_spectral_sine(4096, 3000.0, 0.25);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] += high[i];
        }
        const D::SpectralSelection selection { .first = 0.0, .end = 4095.0, .low_hz = 2500.0, .high_hz = 3500.0 };

        const auto out = D::select_gain(src, selection, 0.0, 1.0, k_sample_rate, 1024, 512);
        const auto low = discrete_spectral_sine(4096, 440.0, 0.5);

        for (size_t i = 0; i < 4096; ++i) {
            EXPECT_NEAR(out[i], low[i], 1e-3) << i;
        }
    }

    TEST(KinesisSpectralSelectionTest, EqualGainsGiveTheSignalBackIncludingItsFirstAndLastSamples)
    {
        const auto src = discrete_spectral_sine(3000, 700.0, 0.8);
        const D::SpectralSelection selection { .first = 500.0, .end = 900.0, .low_hz = 300.0, .high_hz = 1200.0,
            .feather_samples = 50.0, .feather_hz = 100.0 };

        const auto out = D::select_gain(src, selection, 1.0, 1.0, k_sample_rate, 512, 128);

        ASSERT_EQ(out.size(), src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            EXPECT_NEAR(out[i], src[i], k_discrete_spectral_tol) << i;
        }
    }

    TEST(KinesisSpectralSelectionTest, ASelectionOverAllOfTheSignalScalesItsEdgesLikeItsMiddle)
    {
        const auto src = discrete_spectral_sine(2048, 600.0);
        const D::SpectralSelection all { .first = -1000.0, .end = 5000.0, .low_hz = 0.0, .high_hz = k_sample_rate / 2.0 };

        const auto out = D::select_gain(src, all, 0.5, 1.0, k_sample_rate, 512, 128);

        for (size_t i = 0; i < src.size(); ++i) {
            EXPECT_NEAR(out[i], 0.5 * src[i], k_discrete_spectral_tol) << i;
        }
    }

    TEST(KinesisSpectralSelectionTest, AHoleSilencesItsBandAndSpanAndLeavesTheRestOfTheTone)
    {
        const auto src = discrete_spectral_sine(8192, 1000.0);
        const D::SpectralSelection selection { .first = 2048.0, .end = 4096.0, .low_hz = 800.0, .high_hz = 1200.0 };

        const auto out = D::select_gain(src, selection, 0.0, 1.0, k_sample_rate, 512, 128);

        EXPECT_LT(rms(out, 2560, 3584), 0.02);
        EXPECT_NEAR(rms(out, 512, 1536), rms(src, 512, 1536), 0.01);
        EXPECT_NEAR(rms(out, 6144, 7168), rms(src, 6144, 7168), 0.01);
    }

    TEST(KinesisSpectralSelectionTest, KeepingOnlyABandRemovesATonePlacedOutsideIt)
    {
        auto src = discrete_spectral_sine(4096, 1000.0);
        const auto high = discrete_spectral_sine(4096, 3000.0);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] += high[i];
        }
        const D::SpectralSelection selection { .first = -100.0, .end = 5000.0, .low_hz = 2500.0, .high_hz = 3500.0 };

        const auto out = D::select_gain(src, selection, 1.0, 0.0, k_sample_rate, 512, 128);
        const auto expected = D::spectral_filter(src, 2500.0, 3500.0, k_sample_rate, 512, 128);

        EXPECT_NEAR(rms(out, 1024, 3072), rms(high, 1024, 3072), 0.01);
        for (size_t i = 1024; i < 3072; ++i) {
            EXPECT_NEAR(out[i], expected[i], 1e-6) << i;
        }
    }

    TEST(KinesisSpectralSelectionTest, ASelectionOutsideTheSignalChangesNothingWhenTheOutsideGainIsOne)
    {
        const auto src = discrete_spectral_sine(2048, 900.0);
        const D::SpectralSelection selection { .first = 10000.0, .end = 20000.0, .low_hz = 0.0, .high_hz = 4000.0 };

        const auto out = D::select_gain(src, selection, 0.0, 1.0, k_sample_rate, 256, 64);

        for (size_t i = 0; i < src.size(); ++i) {
            EXPECT_NEAR(out[i], src[i], k_discrete_spectral_tol) << i;
        }
    }

    TEST(KinesisSpectralSelectionTest, SignalsShorterThanAWindowAndEmptyOnesKeepTheirLength)
    {
        const D::SpectralSelection selection { .first = 0.0, .end = 50.0, .low_hz = 0.0, .high_hz = 1000.0 };

        EXPECT_TRUE(D::select_gain({}, selection, 0.0, 1.0, k_sample_rate, 256, 64).empty());
        for (const size_t length : { size_t { 1 }, size_t { 2 }, size_t { 37 }, size_t { 255 } }) {
            const auto out = D::select_gain(discrete_spectral_sine(length, 500.0), selection, 0.5, 1.0, k_sample_rate, 256, 64);
            ASSERT_EQ(out.size(), length);
            for (const double v : out) {
                EXPECT_TRUE(std::isfinite(v));
            }
        }
    }

    namespace {

        std::vector<double> spectral_frames_laid(const std::vector<double>& signal, uint32_t window, uint32_t hop, double weight, size_t copies = 1)
        {
            std::vector<double> out(signal.size(), 0.0);
            std::vector<double> norm(signal.size(), 0.0);
            const auto frames = D::spectral_frames(signal, window, hop);
            for (size_t copy = 0; copy < copies; ++copy) {
                for (size_t f = 0; f < frames.size(); ++f) {
                    D::accumulate_spectrum(out, norm, frames[f], f * hop, weight, window);
                }
            }
            D::normalise_overlap(out, norm);
            return out;
        }

    }

    TEST(KinesisSpectralFramesTest, FramesBeginAtEveryHopWhileASampleLiesThereAndHoldTheTailAndAShortSignalIsOne)
    {
        EXPECT_EQ(D::spectral_frames(discrete_spectral_sine(1000, 440.0), 256, 64).size(), 16U);
        EXPECT_EQ(D::spectral_frames(discrete_spectral_sine(1000, 440.0), 256, 64).front().size(), 129U);
        EXPECT_EQ(D::spectral_frames(discrete_spectral_sine(10, 440.0), 256, 64).size(), 1U);
        EXPECT_TRUE(D::spectral_frames(std::vector<double> {}, 256, 64).empty());
    }

    TEST(KinesisSpectralFramesTest, FramesLaidWhereTheyWereTakenGiveTheSignalBackAwayFromItsEnds)
    {
        const auto signal = discrete_spectral_sine(4096, 700.0);
        const auto back = spectral_frames_laid(signal, 256, 64, 1.0);
        for (size_t i = 256; i + 256 < signal.size(); ++i) {
            EXPECT_NEAR(back[i], signal[i], 1e-9) << i;
        }
    }

    TEST(KinesisSpectralFramesTest, AWeightScalesTheSamplesAndFramesLaidTwiceOverAreAveragedNotSummed)
    {
        const auto signal = discrete_spectral_sine(4096, 700.0);
        const auto half = spectral_frames_laid(signal, 256, 64, 0.5);
        const auto twice = spectral_frames_laid(signal, 256, 64, 1.0, 2);
        for (size_t i = 256; i + 256 < signal.size(); i += 7) {
            EXPECT_NEAR(half[i], 0.5 * signal[i], 1e-9) << i;
            EXPECT_NEAR(twice[i], signal[i], 1e-9) << i;
        }
    }

    TEST(KinesisSpectralFramesTest, WhatLiesPastTheEndIsLeftOutAndAWrongSizeOrWindowIsRefused)
    {
        std::vector<double> out(100, 0.0);
        std::vector<double> norm(100, 0.0);
        const auto frame = D::spectral_frames(discrete_spectral_sine(256, 440.0), 256, 64).front();

        EXPECT_NO_THROW(D::accumulate_spectrum(out, norm, frame, 1000, 1.0, 256));
        EXPECT_NO_THROW(D::accumulate_spectrum(out, norm, frame, 90, 1.0, 256));
        EXPECT_THROW(D::accumulate_spectrum(out, norm, std::span<const std::complex<double>>(frame).first(10), 0, 1.0, 256), std::invalid_argument);
        std::vector<double> short_norm(50, 0.0);
        EXPECT_THROW(D::accumulate_spectrum(out, short_norm, frame, 0, 1.0, 256), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(D::spectral_frames(discrete_spectral_sine(256, 440.0), 100, 64)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(D::spectral_frames(discrete_spectral_sine(256, 440.0), 256, 0)), std::invalid_argument);
    }

} // namespace
} // namespace MayaFlux::Test
