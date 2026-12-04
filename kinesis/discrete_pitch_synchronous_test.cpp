#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include <random>

#include "MayaFlux/Kinesis/Discrete/Transform.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kinesis::Discrete::pitch_synchronous_overlap_add;

    constexpr double k_psola_rate = 48000.0;

    /** Pulses at the pitch, each ringing at one fixed resonance. */
    std::vector<double> vowel(double pitch, double resonance, size_t count = 48000)
    {
        std::vector<double> out(count, 0.0);
        const double period = k_psola_rate / pitch;
        for (double start = 0.0; start < static_cast<double>(count); start += period) {
            const auto first = static_cast<size_t>(std::llround(start));
            for (size_t i = 0; i < 400 && first + i < count; ++i) {
                const double t = static_cast<double>(i) / k_psola_rate;
                out[first + i] += 0.5 * std::exp(-t * 600.0) * std::sin(2.0 * std::numbers::pi * resonance * t);
            }
        }
        return out;
    }

    double amplitude_at(std::span<const double> signal, double frequency)
    {
        std::complex<double> sum {};
        const size_t skip = signal.size() / 8;
        for (size_t n = skip; n < signal.size() - skip; ++n) {
            sum += signal[n] * std::polar(1.0, -2.0 * std::numbers::pi * frequency * static_cast<double>(n) / k_psola_rate);
        }
        return std::abs(sum) / static_cast<double>(signal.size() - 2 * skip);
    }

    const std::vector<size_t> k_ends { 0, 48000 };

    TEST(PitchSynchronousTest, ARatioAndFactorOfOneGiveTheSourceBack)
    {
        std::mt19937_64 engine(5);
        std::uniform_real_distribution<double> noise(-1.0, 1.0);
        std::vector<double> source(20000);
        for (auto& sample : source)
            sample = noise(engine);

        for (const double pitch : { 0.0, 73.0, 440.0 }) {
            const std::vector<double> frequencies { pitch, pitch };
            const auto out = pitch_synchronous_overlap_add(source, k_ends, frequencies, k_psola_rate, 1.0, 1.0);
            ASSERT_EQ(out.size(), source.size());
            for (size_t i = 0; i < source.size(); ++i)
                ASSERT_NEAR(out[i], source[i], 1.0e-12) << "pitch " << pitch << " sample " << i;
        }
    }

    TEST(PitchSynchronousTest, ThePitchMovesAndTheResonanceStays)
    {
        const auto source = vowel(120.0, 1440.0);
        const std::vector<double> frequencies { 120.0, 120.0 };
        const auto out = pitch_synchronous_overlap_add(source, k_ends, frequencies, k_psola_rate, 1.5, 1.0);

        EXPECT_GT(amplitude_at(out, 180.0 * 8), 4.0 * amplitude_at(out, 120.0 * 11));
        EXPECT_GT(amplitude_at(out, 1440.0), 4.0 * amplitude_at(out, 2160.0));
    }

    TEST(PitchSynchronousTest, ATargetMovesOnlyPitchedStretchesThatAskForOne)
    {
        const auto source = vowel(120.0, 1440.0);
        const std::vector<double> frequencies { 120.0, 120.0 };
        const auto by_ratio = pitch_synchronous_overlap_add(source, k_ends, frequencies, k_psola_rate, 1.5, 1.0);

        const std::vector<double> wanted { 180.0, 180.0 };
        EXPECT_EQ(pitch_synchronous_overlap_add(source, k_ends, frequencies, k_psola_rate, 1.0, 1.0, wanted), by_ratio);

        const std::vector<double> none { 0.0, 0.0 };
        EXPECT_EQ(pitch_synchronous_overlap_add(source, k_ends, frequencies, k_psola_rate, 1.5, 1.0, none), by_ratio);

        const std::vector<double> unpitched { 0.0, 0.0 };
        EXPECT_EQ(pitch_synchronous_overlap_add(source, k_ends, unpitched, k_psola_rate, 1.0, 1.0, wanted),
            pitch_synchronous_overlap_add(source, k_ends, unpitched, k_psola_rate, 1.0, 1.0));
    }

    TEST(PitchSynchronousTest, StretchingKeepsThePitchAndChangesTheLength)
    {
        const auto source = vowel(150.0, 900.0);
        const std::vector<double> frequencies { 150.0, 150.0 };
        for (const double factor : { 0.5, 2.0 }) {
            const auto out = pitch_synchronous_overlap_add(source, k_ends, frequencies, k_psola_rate, 1.0, factor);
            ASSERT_EQ(out.size(), static_cast<size_t>(48000 * factor));
            EXPECT_GT(amplitude_at(out, 900.0), 4.0 * amplitude_at(out, 975.0)) << factor;
        }
    }

    TEST(PitchSynchronousTest, WhatCannotBeRunGivesNothingAndAnEmptyContourIsUnpitched)
    {
        const std::vector<double> source(1000, 0.25);
        EXPECT_TRUE(pitch_synchronous_overlap_add({}, {}, {}, k_psola_rate, 1.0).empty());
        EXPECT_TRUE(pitch_synchronous_overlap_add(source, {}, {}, k_psola_rate, 0.0).empty());
        EXPECT_TRUE(pitch_synchronous_overlap_add(source, {}, {}, k_psola_rate, 1.0, -1.0).empty());
        EXPECT_TRUE(pitch_synchronous_overlap_add(source, {}, {}, 0.0, 1.0).empty());
        const auto out = pitch_synchronous_overlap_add(source, {}, {}, k_psola_rate, 2.0);
        ASSERT_EQ(out.size(), source.size());
        for (const double sample : out)
            EXPECT_NEAR(sample, 0.25, 1.0e-12);
    }

} // namespace
} // namespace MayaFlux::Test
