#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Covariation.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    std::vector<double> chirp(size_t count, double rate)
    {
        std::vector<double> out(count);
        for (size_t i = 0; i < count; ++i) {
            out[i] = std::sin(rate * static_cast<double>(i * i));
        }
        return out;
    }

}

TEST(CovariationTest, ALagSearchNeverRestsOnAFewSamples)
{
    const auto a = chirp(8, 0.37);
    const auto b = chirp(8, 1.13);
    EXPECT_LE(std::abs(Kinesis::relation_lag(a, b, 100).lag), 4);
}

TEST(CovariationTest, ADelayedCopyIsFoundWhereItSits)
{
    const auto a = chirp(40, 0.37);
    std::vector<double> b(40, 0.5);
    std::copy_n(a.begin(), 37, b.begin() + 3);

    const auto found = Kinesis::relation_lag(a, b, 32);
    EXPECT_EQ(found.lag, 3);
    EXPECT_NEAR(found.strength, 1.0, 1e-12);
}

TEST(CovariationTest, AShortStreamIsFoundDeepInALongOne)
{
    const auto a = chirp(40, 0.37);
    const std::vector<double> b(a.begin() + 20, a.begin() + 28);

    const auto found = Kinesis::relation_lag(a, b, 32);
    EXPECT_EQ(found.lag, -20);
    EXPECT_NEAR(found.strength, 1.0, 1e-12);
}

TEST(CovariationTest, TooLittleToCompareRelatesNothing)
{
    const std::vector<double> one { 1.0 };
    const std::vector<double> flat(8, 2.0);
    const auto moving = chirp(8, 0.37);

    EXPECT_DOUBLE_EQ(Kinesis::relation_lag(one, one, 4).strength, 0.0);
    EXPECT_DOUBLE_EQ(Kinesis::correlation(flat, moving), 0.0);
    EXPECT_DOUBLE_EQ(Kinesis::correlation(moving, chirp(7, 0.37)), 0.0);
    const std::array<std::span<const double>, 1> single { std::span<const double>(moving) };
    EXPECT_DOUBLE_EQ(Kinesis::coherence(single), 0.0);
}

TEST(CovariationTest, ClosingStreamsApproachAtTheRateTheGapShrinks)
{
    const std::vector<double> a { 0.0, 1.0, 2.0, 3.0 };
    const std::vector<double> b { 9.0, 7.0, 5.0, 3.0 };
    EXPECT_NEAR(Kinesis::approach_rate(a, b, 0.5), -6.0, 1e-12);
    EXPECT_DOUBLE_EQ(Kinesis::approach_rate(a, b, 0.0), 0.0);
}

} // namespace MayaFlux::Test
