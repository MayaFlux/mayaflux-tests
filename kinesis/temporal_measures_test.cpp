#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/TemporalMeasures.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

TEST(TemporalMeasuresTest, NoTimeBetweenSamplesGivesNoRate)
{
    const std::vector<double> values { 0.0, 1.0, 0.0, 1.0 };
    EXPECT_DOUBLE_EQ(Kinesis::roughness(values, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(Kinesis::roughness(values, 0.5), 2.0);
    EXPECT_DOUBLE_EQ(Kinesis::threshold_crossing_rate(values, 0.5, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(Kinesis::roughness(std::span<const double> {}, 0.5), 0.0);
    EXPECT_DOUBLE_EQ(Kinesis::excursion({}), 0.0);
}

TEST(TemporalMeasuresTest, AValueOnTheThresholdIsAboveIt)
{
    const std::vector<double> values { 0.0, 1.0, 0.999, 1.0 };
    EXPECT_DOUBLE_EQ(Kinesis::time_above(values, 1.0, 0.5), 1.0);
    EXPECT_DOUBLE_EQ(Kinesis::threshold_crossing_rate(values, 1.0, 1.0), 1.0);
}

TEST(TemporalMeasuresTest, APeriodIsReportedOnlyWhereTheWindowCanHoldIt)
{
    std::vector<double> wave(100);
    for (size_t i = 0; i < wave.size(); ++i) {
        wave[i] = std::sin(2.0 * std::numbers::pi * static_cast<double>(i) / 10.0);
    }
    const auto found = Kinesis::estimate_period(wave, 0.1, 0.5, 2.0);
    EXPECT_NEAR(found.period, 1.0, 1e-9);
    EXPECT_GT(found.strength, 0.8);

    const std::vector<double> flat(64, 3.0);
    EXPECT_DOUBLE_EQ(Kinesis::estimate_period(flat, 1.0, 2.0, 16.0).strength, 0.0);
    EXPECT_DOUBLE_EQ(Kinesis::estimate_period(std::span(wave).first(6), 1.0, 4.0, 6.0).strength, 0.0);
    EXPECT_DOUBLE_EQ(Kinesis::estimate_period(wave, 0.1, 2.0, 0.5).strength, 0.0);
}

} // namespace MayaFlux::Test
