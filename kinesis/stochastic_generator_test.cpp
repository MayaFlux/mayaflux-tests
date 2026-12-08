#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Stochastic/Stochastic.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kinesis::Stochastic::Algorithm;
    using Kinesis::Stochastic::Stochastic;
    using Kinesis::Stochastic::StochasticSettings;

    struct AlgorithmCase {
        const char* name;
        Algorithm algorithm;
    };

    const std::vector<AlgorithmCase> k_algorithms {
        { "Uniform", Algorithm::UNIFORM }, { "Normal", Algorithm::NORMAL }, { "Exponential", Algorithm::EXPONENTIAL },
        { "Poisson", Algorithm::POISSON }, { "Perlin", Algorithm::PERLIN }, { "Gendy", Algorithm::GENDY },
        { "Brownian", Algorithm::BROWNIAN }, { "Pink", Algorithm::PINK }, { "Blue", Algorithm::BLUE }
    };

    double mean_of(const std::vector<double>& values)
    {
        return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
    }

    double deviation_of(const std::vector<double>& values)
    {
        const double mean = mean_of(values);
        double sum = 0.0;
        for (const double v : values) {
            sum += (v - mean) * (v - mean);
        }
        return std::sqrt(sum / static_cast<double>(values.size()));
    }

    double lag_one_correlation(const std::vector<double>& values)
    {
        const double mean = mean_of(values);
        double together = 0.0;
        double alone = 0.0;
        for (size_t i = 0; i + 1 < values.size(); ++i) {
            together += (values[i] - mean) * (values[i + 1] - mean);
        }
        for (const double v : values) {
            alone += (v - mean) * (v - mean);
        }
        return together / alone;
    }

    class StochasticGeneratorAlgorithmTest : public ::testing::TestWithParam<AlgorithmCase> { };

    TEST_P(StochasticGeneratorAlgorithmTest, AFillIsExactlyAsManySingleDrawsWhereverTheBufferStands)
    {
        for (const size_t before : { size_t { 0 }, size_t { 1 }, size_t { 2 }, size_t { 3 }, size_t { 5 } }) {
            Stochastic filled(GetParam().algorithm, 41);
            Stochastic single(GetParam().algorithm, 41);
            for (size_t i = 0; i < before; ++i) {
                ASSERT_EQ(filled(-2.0, 3.0), single(-2.0, 3.0));
            }
            for (const size_t length : { size_t { 1 }, size_t { 3 }, size_t { 4 }, size_t { 17 }, size_t { 2048 } }) {
                std::vector<double> block(length);
                filled.fill(block, -2.0, 3.0);
                for (size_t i = 0; i < length; ++i) {
                    ASSERT_EQ(block[i], single(-2.0, 3.0)) << "after " << before << ", block of " << length << ", draw " << i;
                }
            }
        }
    }

    TEST_P(StochasticGeneratorAlgorithmTest, EveryDrawLiesInTheRangeAndAPointRangeGivesItsPoint)
    {
        Stochastic generator(GetParam().algorithm, 3);
        std::vector<double> block(20000);
        generator.fill(block, -0.25, 0.75);
        for (const double v : block) {
            ASSERT_TRUE(v >= -0.25 && v <= 0.75) << v;
        }
        Stochastic point(GetParam().algorithm, 3);
        for (int i = 0; i < 64; ++i) {
            ASSERT_EQ(point(1.5, 1.5), 1.5);
        }
        EXPECT_THROW(static_cast<void>(point(1.0, 0.0)), std::invalid_argument);
    }

    TEST_P(StochasticGeneratorAlgorithmTest, ASeedRepeatsAndACopyContinuesAsTheOriginal)
    {
        Stochastic a(GetParam().algorithm, 9);
        Stochastic b(GetParam().algorithm, 9);
        Stochastic other(GetParam().algorithm, 10);
        const auto first = a.batch(0.0, 1.0, 300);
        EXPECT_EQ(first, b.batch(0.0, 1.0, 300));
        EXPECT_NE(first, other.batch(0.0, 1.0, 300));

        Stochastic copy = a;
        EXPECT_EQ(a.batch(0.0, 1.0, 300), copy.batch(0.0, 1.0, 300));
    }

    INSTANTIATE_TEST_SUITE_P(Algorithms, StochasticGeneratorAlgorithmTest, ::testing::ValuesIn(k_algorithms),
        [](const ::testing::TestParamInfo<AlgorithmCase>& info) { return std::string(info.param.name); });

    TEST(StochasticGeneratorDistributionTest, UniformHasTheMomentsOfAFlatDraw)
    {
        Stochastic generator(Algorithm::UNIFORM, 1);
        const auto values = generator.batch(0.0, 1.0, 400000);
        EXPECT_NEAR(mean_of(values), 0.5, 0.002);
        EXPECT_NEAR(deviation_of(values), std::sqrt(1.0 / 12.0), 0.002);
    }

    TEST(StochasticGeneratorDistributionTest, NormalIsCentredWithItsSpreadAndItsTails)
    {
        Stochastic wide(Algorithm::NORMAL, 2);
        wide.set_settings({ .spread = 16.0 });
        const auto values = wide.batch(-8.0, 8.0, 400000);
        EXPECT_NEAR(mean_of(values), 0.0, 0.006);
        EXPECT_NEAR(deviation_of(values), 1.0, 0.006);
        const auto within = [&](double k) {
            return static_cast<double>(std::ranges::count_if(values, [k](double v) { return std::abs(v) < k; }))
                / static_cast<double>(values.size());
        };
        EXPECT_NEAR(within(1.0), 0.682689, 0.003);
        EXPECT_NEAR(within(2.0), 0.954500, 0.002);
        EXPECT_NEAR(within(3.0), 0.997300, 0.0006);
        EXPECT_GT(std::ranges::count_if(values, [](double v) { return std::abs(v) > 3.7; }), 0)
            << "draws beyond the ziggurat's base edge come from its tail";
    }

    TEST(StochasticGeneratorDistributionTest, ATruncatedNormalIsDrawnAgainRatherThanPiledAtTheEnds)
    {
        Stochastic generator(Algorithm::NORMAL, 4);
        const auto values = generator.batch(0.0, 1.0, 200000);
        const auto at_ends = std::ranges::count_if(values, [](double v) { return v == 0.0 || v == 1.0; });
        EXPECT_EQ(at_ends, 0);
        EXPECT_NEAR(deviation_of(values), 0.25 * 0.8796, 0.002) << "a normal of deviation a quarter of the range, cut at two deviations";
    }

    TEST(StochasticGeneratorDistributionTest, ExponentialHasItsMeanFromTheBottomOfTheRange)
    {
        Stochastic generator(Algorithm::EXPONENTIAL, 5);
        generator.set_settings({ .spread = 40.0 });
        const auto values = generator.batch(1.0, 41.0, 400000);
        EXPECT_NEAR(mean_of(values), 2.0, 0.01);
        EXPECT_NEAR(deviation_of(values), 1.0, 0.01);
    }

    TEST(StochasticGeneratorDistributionTest, PoissonHasItsMeanAndVarianceInBothRegimes)
    {
        for (const double mean : { 4.0, 120.0 }) {
            Stochastic generator(Algorithm::POISSON, 6);
            generator.set_settings({ .mean = mean });
            const auto values = generator.batch(10.0, 10.0 + 20.0 * mean, 200000);
            EXPECT_NEAR(mean_of(values), 10.0 + mean, 0.01 * mean) << "mean " << mean;
            EXPECT_NEAR(deviation_of(values) * deviation_of(values), mean, 0.03 * mean) << "mean " << mean;
            EXPECT_TRUE(std::ranges::all_of(values, [](double v) { return v == std::floor(v); }));
        }
    }

    TEST(StochasticGeneratorProcessTest, BrownianStepsNoFurtherThanItsStepAndStaysInRange)
    {
        Stochastic walker(Algorithm::BROWNIAN, 7);
        walker.set_settings({ .step = 0.05 });
        const auto path = walker.batch(-1.0, 1.0, 50000);
        for (size_t i = 1; i < path.size(); ++i) {
            ASSERT_LE(std::abs(path[i] - path[i - 1]), 0.1 + 1e-12);
        }
        EXPECT_GT(lag_one_correlation(path), 0.95);
    }

    TEST(StochasticGeneratorProcessTest, PinkHoldsTogetherWhiteDoesNotAndBlueAlternates)
    {
        Stochastic white(Algorithm::UNIFORM, 8);
        Stochastic pink(Algorithm::PINK, 8);
        Stochastic blue(Algorithm::BLUE, 8);
        EXPECT_NEAR(lag_one_correlation(white.batch(-1.0, 1.0, 100000)), 0.0, 0.02);
        EXPECT_GT(lag_one_correlation(pink.batch(-1.0, 1.0, 100000)), 0.5);
        EXPECT_LT(lag_one_correlation(blue.batch(-1.0, 1.0, 100000)), -0.2);
    }

    TEST(StochasticGeneratorProcessTest, GendyMovesSmoothlyBetweenBreakpointsAndChangesFromCycleToCycle)
    {
        Stochastic gendy(Algorithm::GENDY, 9);
        gendy.set_settings({ .breakpoints = 6, .amplitude_step = 0.2, .shortest = 20, .longest = 40 });
        const auto wave = gendy.batch(-1.0, 1.0, 20000);
        for (size_t i = 1; i < wave.size(); ++i) {
            ASSERT_LE(std::abs(wave[i] - wave[i - 1]), 2.0 / 20.0 + 1e-12) << "at most the full range over the shortest breakpoint";
        }
        const std::vector<double> early(wave.begin(), wave.begin() + 200);
        const std::vector<double> late(wave.begin() + 10000, wave.begin() + 10200);
        EXPECT_NE(early, late);
    }

    TEST(StochasticGeneratorProcessTest, PerlinIsAFieldFixedByTheSeedAndContinuous)
    {
        const Stochastic a(Algorithm::PERLIN, 11);
        const Stochastic b(Algorithm::PERLIN, 11);
        const Stochastic other(Algorithm::PERLIN, 12);
        double largest = 0.0;
        double differs = 0.0;
        for (int i = 0; i < 2000; ++i) {
            const double x = 0.37 * i;
            const double y = 0.11 * i;
            const double here = a.at(x, y, 0.5);
            ASSERT_EQ(here, b.at(x, y, 0.5));
            ASSERT_TRUE(here >= -1.0 && here <= 1.0);
            largest = std::max(largest, std::abs(a.at(x + 1e-5, y, 0.5) - here));
            differs = std::max(differs, std::abs(other.at(x, y, 0.5) - here));
        }
        EXPECT_LT(largest, 1e-3);
        EXPECT_GT(differs, 0.1);

        Stochastic slow(Algorithm::PERLIN, 11);
        slow.set_settings({ .rate = 0.001 });
        EXPECT_GT(lag_one_correlation(slow.batch(-1.0, 1.0, 20000)), 0.99);
    }

    TEST(StochasticGeneratorProcessTest, ResettingStartsAProcessAgainWhileTheStreamGoesOn)
    {
        Stochastic walker(Algorithm::BROWNIAN, 13);
        const double first = walker(-1.0, 1.0);
        walker.reset_state();
        EXPECT_NE(walker(-1.0, 1.0), first) << "the walk starts from the middle again with later draws";
        Stochastic restarted(Algorithm::BROWNIAN, 13);
        EXPECT_EQ(restarted(-1.0, 1.0), first);
    }

    TEST(StochasticGeneratorIndexTest, IndicesStayInRangeAndAShuffleIsASeededPermutation)
    {
        Stochastic generator(Algorithm::UNIFORM, 14);
        EXPECT_EQ(generator.index(0), 0U);
        std::vector<size_t> counts(7, 0);
        for (int i = 0; i < 70000; ++i) {
            const size_t picked = generator.index(7);
            ASSERT_LT(picked, 7U);
            ++counts[picked];
        }
        for (const size_t c : counts) {
            EXPECT_NEAR(static_cast<double>(c), 10000.0, 400.0);
        }

        std::vector<int> order(50);
        std::iota(order.begin(), order.end(), 0);
        auto again = order;
        Stochastic one(Algorithm::UNIFORM, 15);
        Stochastic two(Algorithm::UNIFORM, 15);
        one.shuffle(std::span<int>(order));
        two.shuffle(std::span<int>(again));
        EXPECT_EQ(order, again);
        auto sorted = order;
        std::ranges::sort(sorted);
        std::vector<int> identity(50);
        std::iota(identity.begin(), identity.end(), 0);
        EXPECT_EQ(sorted, identity);
        EXPECT_NE(order, identity);
    }

    TEST(StochasticGeneratorSettingsTest, SettingsThatCannotDrawAreRefused)
    {
        Stochastic generator;
        EXPECT_THROW(generator.set_settings({ .spread = 0.0 }), std::invalid_argument);
        EXPECT_THROW(generator.set_settings({ .rows = 0 }), std::invalid_argument);
        EXPECT_THROW(generator.set_settings({ .rows = 33 }), std::invalid_argument);
        EXPECT_THROW(generator.set_settings({ .breakpoints = 1 }), std::invalid_argument);
        EXPECT_THROW(generator.set_settings({ .shortest = 10, .longest = 5 }), std::invalid_argument);
        EXPECT_THROW(generator.set_settings({ .step = -1.0 }), std::invalid_argument);
    }

}
}
