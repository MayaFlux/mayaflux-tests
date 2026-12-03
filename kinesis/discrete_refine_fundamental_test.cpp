#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include <random>

#include "MayaFlux/Kinesis/Discrete/Analysis.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kinesis::Discrete::refine_fundamental;

    constexpr double k_refine_rate = 16000.0;

    std::vector<double> partials(double fundamental, std::initializer_list<int> harmonics, size_t count = 8192)
    {
        std::vector<double> out(count, 0.0);
        for (const int k : harmonics)
            for (size_t i = 0; i < count; ++i)
                out[i] += 0.2 / k * std::sin(2.0 * std::numbers::pi * k * fundamental * static_cast<double>(i) / k_refine_rate + k);
        return out;
    }

    double cents(double got, double want)
    {
        return std::abs(1200.0 * std::log2(got / want));
    }

    TEST(RefineFundamentalTest, FrequenciesBetweenAnyGridAreMeasuredFromEstimatesEitherSide)
    {
        for (const double truth : { 61.7, 103.31, 227.9, 446.2, 887.77, 1763.4 }) {
            const auto signal = partials(truth, { 1, 2, 3, 4, 5 });
            for (const double offset : { -45.0, -7.0, 0.0, 12.0, 45.0 }) {
                const double estimate = truth * std::pow(2.0, offset / 1200.0);
                EXPECT_LT(cents(refine_fundamental(signal, 4096, estimate, k_refine_rate), truth), 1.5) << truth << " from " << offset;
            }
        }
    }

    TEST(RefineFundamentalTest, TheSameSoundAtAnotherRateIsMeasuredAsClosely)
    {
        for (const double rate : { 44100.0, 48000.0, 96000.0 }) {
            for (const double truth : { 61.7, 227.9, 887.77 }) {
                std::vector<double> signal(static_cast<size_t>(rate / 2));
                for (size_t i = 0; i < signal.size(); ++i) {
                    for (int k = 1; k <= 5; ++k)
                        signal[i] += 0.2 / k * std::sin(2.0 * std::numbers::pi * k * truth * static_cast<double>(i) / rate + k);
                }
                const double got = refine_fundamental(signal, signal.size() / 2, truth * 1.01, rate);
                EXPECT_LT(cents(got, truth), 1.5) << truth << " at " << rate;
            }
        }
    }

    TEST(RefineFundamentalTest, AMissingFundamentalIsMeasuredFromItsHarmonics)
    {
        const auto signal = partials(146.3, { 2, 3, 4, 5 });
        EXPECT_LT(cents(refine_fundamental(signal, 4096, 148.0, k_refine_rate), 146.3), 1.0);
    }

    TEST(RefineFundamentalTest, SmallStepsInTheTruthGiveSmallStepsInTheResult)
    {
        double previous = 0.0;
        for (int step = 0; step <= 60; ++step) {
            const double truth = 330.0 * std::pow(2.0, step / 1200.0);
            const double got = refine_fundamental(partials(truth, { 1, 2, 3 }), 4096, 335.0, k_refine_rate);
            if (step > 0)
                EXPECT_NEAR(1200.0 * std::log2(got / previous), 1.0, 0.25) << step;
            previous = got;
        }
    }

    TEST(RefineFundamentalTest, AnEstimateWithNothingNearItIsReturnedAsItWas)
    {
        const auto tone = partials(1000.0, { 1 });
        EXPECT_DOUBLE_EQ(refine_fundamental(std::vector<double>(4096, 0.0), 2048, 220.0, k_refine_rate), 220.0);
        EXPECT_DOUBLE_EQ(refine_fundamental(tone, 4096, 1300.0, k_refine_rate, 1), 1300.0);
        EXPECT_DOUBLE_EQ(refine_fundamental({}, 0, 220.0, k_refine_rate), 220.0);
        EXPECT_DOUBLE_EQ(refine_fundamental(tone, 4096, 0.0, k_refine_rate), 0.0);
        EXPECT_DOUBLE_EQ(refine_fundamental(tone, 4096, -5.0, k_refine_rate), -5.0);
    }

    TEST(RefineFundamentalTest, ACentreAtOrPastTheEndsStaysWithinReach)
    {
        const auto signal = partials(250.0, { 1, 2 }, 3000);
        for (const size_t centre : { size_t { 0 }, size_t { 2999 }, size_t { 100000 } }) {
            const double got = refine_fundamental(signal, centre, 252.0, k_refine_rate);
            EXPECT_TRUE(std::isfinite(got));
            EXPECT_LE(cents(got, 252.0), 60.0) << centre;
        }
    }

    TEST(RefineFundamentalTest, NoiseNeverCarriesTheResultBeyondItsReach)
    {
        std::mt19937 engine(5);
        std::normal_distribution<double> draw(0.0, 0.3);
        std::vector<double> noise(8192);
        for (auto& value : noise)
            value = draw(engine);
        for (const double estimate : { 50.0, 200.0, 900.0, 2000.0 })
            EXPECT_LE(cents(refine_fundamental(noise, 4096, estimate, k_refine_rate), estimate), 60.0) << estimate;
    }

} // namespace
} // namespace MayaFlux::Test
