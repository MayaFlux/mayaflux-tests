#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Scalar.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    TEST(KinesisScalarMapTest, MapsLinearlyBetweenTheRanges)
    {
        EXPECT_DOUBLE_EQ(Kinesis::map(0.0, 0.0, 10.0, 0.0, 100.0), 0.0);
        EXPECT_DOUBLE_EQ(Kinesis::map(5.0, 0.0, 10.0, 0.0, 100.0), 50.0);
        EXPECT_DOUBLE_EQ(Kinesis::map(10.0, 0.0, 10.0, 0.0, 100.0), 100.0);
    }

    TEST(KinesisScalarMapTest, ExtrapolatesBeyondTheInputRange)
    {
        EXPECT_DOUBLE_EQ(Kinesis::map(15.0, 0.0, 10.0, 0.0, 100.0), 150.0);
        EXPECT_DOUBLE_EQ(Kinesis::map(-5.0, 0.0, 10.0, 0.0, 100.0), -50.0);
    }

    TEST(KinesisScalarMapTest, ReversedOutputRangeInverts)
    {
        EXPECT_DOUBLE_EQ(Kinesis::map(2.5, 0.0, 10.0, 10.0, 0.0), 7.5);
    }

    TEST(KinesisScalarMapTest, AnEmptyInputRangeGivesTheOutputStart)
    {
        EXPECT_DOUBLE_EQ(Kinesis::map(3.0, 5.0, 5.0, 2.0, 9.0), 2.0);
    }

    TEST(KinesisScalarMapTest, ClampedMappingStaysInsideTheOutputRange)
    {
        EXPECT_DOUBLE_EQ(Kinesis::map_clamped(5.0, 0.0, 10.0, 0.0, 100.0), 50.0);
        EXPECT_DOUBLE_EQ(Kinesis::map_clamped(15.0, 0.0, 10.0, 0.0, 100.0), 100.0);
        EXPECT_DOUBLE_EQ(Kinesis::map_clamped(-5.0, 0.0, 10.0, 0.0, 100.0), 0.0);
    }

    TEST(KinesisScalarMapTest, ClampedMappingToAReversedRangeClampsToItsBounds)
    {
        EXPECT_DOUBLE_EQ(Kinesis::map_clamped(15.0, 0.0, 10.0, 10.0, 0.0), 0.0);
        EXPECT_DOUBLE_EQ(Kinesis::map_clamped(-5.0, 0.0, 10.0, 10.0, 0.0), 10.0);
    }

    TEST(KinesisScalarWrapTest, ValuesInsideTheRangeAreUnchanged)
    {
        EXPECT_DOUBLE_EQ(Kinesis::wrap(5.0, 0.0, 10.0), 5.0);
        EXPECT_DOUBLE_EQ(Kinesis::wrap(0.0, 0.0, 10.0), 0.0);
    }

    TEST(KinesisScalarWrapTest, TheUpperBoundIsExclusive)
    {
        EXPECT_DOUBLE_EQ(Kinesis::wrap(10.0, 0.0, 10.0), 0.0);
    }

    TEST(KinesisScalarWrapTest, WrapsAboveAndBelowTheRange)
    {
        EXPECT_DOUBLE_EQ(Kinesis::wrap(12.0, 0.0, 10.0), 2.0);
        EXPECT_DOUBLE_EQ(Kinesis::wrap(35.0, 0.0, 10.0), 5.0);
        EXPECT_DOUBLE_EQ(Kinesis::wrap(-1.0, 0.0, 10.0), 9.0);
        EXPECT_DOUBLE_EQ(Kinesis::wrap(-23.0, 0.0, 10.0), 7.0);
    }

    TEST(KinesisScalarWrapTest, WrapsRelativeToAnOffsetRange)
    {
        EXPECT_DOUBLE_EQ(Kinesis::wrap(25.0, 10.0, 20.0), 15.0);
        EXPECT_DOUBLE_EQ(Kinesis::wrap(5.0, 10.0, 20.0), 15.0);
    }

    TEST(KinesisScalarWrapTest, ANonPositiveRangeGivesTheLowerBound)
    {
        EXPECT_DOUBLE_EQ(Kinesis::wrap(3.0, 5.0, 5.0), 5.0);
        EXPECT_DOUBLE_EQ(Kinesis::wrap(3.0, 5.0, 2.0), 5.0);
    }

    TEST(KinesisScalarPingPongTest, ValuesInsideTheRangeAreUnchanged)
    {
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(0.0, 0.0, 10.0), 0.0);
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(5.0, 0.0, 10.0), 5.0);
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(10.0, 0.0, 10.0), 10.0);
    }

    TEST(KinesisScalarPingPongTest, ReflectsAtBothBounds)
    {
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(12.0, 0.0, 10.0), 8.0);
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(20.0, 0.0, 10.0), 0.0);
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(25.0, 0.0, 10.0), 5.0);
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(-3.0, 0.0, 10.0), 3.0);
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(-10.0, 0.0, 10.0), 10.0);
    }

    TEST(KinesisScalarPingPongTest, ReflectsWithinAnOffsetRange)
    {
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(13.0, 10.0, 20.0), 13.0);
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(23.0, 10.0, 20.0), 17.0);
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(5.0, 10.0, 20.0), 15.0);
    }

    TEST(KinesisScalarPingPongTest, ANonPositiveRangeGivesTheLowerBound)
    {
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(3.0, 5.0, 5.0), 5.0);
        EXPECT_DOUBLE_EQ(Kinesis::ping_pong(3.0, 5.0, 2.0), 5.0);
    }

    TEST(KinesisScalarSoftLimitTest, IsTheIdentityUpToTheThreshold)
    {
        EXPECT_DOUBLE_EQ(Kinesis::soft_limit(0.0), 0.0);
        EXPECT_DOUBLE_EQ(Kinesis::soft_limit(0.5), 0.5);
        EXPECT_DOUBLE_EQ(Kinesis::soft_limit(-0.5), -0.5);
        EXPECT_DOUBLE_EQ(Kinesis::soft_limit(0.95), 0.95);
    }

    TEST(KinesisScalarSoftLimitTest, KeepsTheSignAndIsOddInput)
    {
        EXPECT_DOUBLE_EQ(Kinesis::soft_limit(-2.0), -Kinesis::soft_limit(2.0));
        EXPECT_LT(Kinesis::soft_limit(-2.0), 0.0);
    }

    TEST(KinesisScalarSoftLimitTest, IsMonotonicAndNeverExceedsTheCeiling)
    {
        double previous = Kinesis::soft_limit(0.0);
        for (int step = 1; step <= 400; ++step) {
            const double x = step * 0.05;
            const double y = Kinesis::soft_limit(x);
            EXPECT_GE(y, previous) << "input " << x;
            EXPECT_LE(y, 1.0) << "input " << x;
            previous = y;
        }
    }

    TEST(KinesisScalarSoftLimitTest, HonoursAnExplicitThresholdAndCeiling)
    {
        const double limited = Kinesis::soft_limit(0.4, 0.3, 0.5);
        EXPECT_GT(limited, 0.3);
        EXPECT_LT(limited, 0.5);
        EXPECT_DOUBLE_EQ(Kinesis::soft_limit(0.2, 0.3, 0.5), 0.2);
    }

    TEST(KinesisScalarCyclicWeightsTest, TheSquaresSumToOneWhereverThePositionLies)
    {
        std::array<double, 5> weights {};
        for (int step = -40; step <= 40; ++step) {
            const double position = step * 0.0371;
            Kinesis::cyclic_weights(position, weights);
            double squares = 0.0;
            for (const double weight : weights) {
                EXPECT_GE(weight, 0.0) << "position " << position;
                squares += weight * weight;
            }
            EXPECT_NEAR(squares, 1.0, 1e-12) << "position " << position;
        }
    }

    TEST(KinesisScalarCyclicWeightsTest, APositionOnAPointWeighsItAlone)
    {
        std::array<double, 4> weights {};
        for (size_t k = 0; k < weights.size(); ++k) {
            Kinesis::cyclic_weights(static_cast<double>(k) / 4.0, weights);
            for (size_t i = 0; i < weights.size(); ++i) {
                EXPECT_NEAR(weights[i], i == k ? 1.0 : 0.0, 1e-12) << "point " << k;
            }
        }
    }

    TEST(KinesisScalarCyclicWeightsTest, TheCycleClosesSoWholeTurnsAreTheSamePlace)
    {
        std::array<double, 3> once {};
        std::array<double, 3> turned {};
        std::array<double, 3> back {};
        Kinesis::cyclic_weights(0.4, once);
        Kinesis::cyclic_weights(3.4, turned);
        Kinesis::cyclic_weights(-1.6, back);
        for (size_t i = 0; i < once.size(); ++i) {
            EXPECT_NEAR(turned[i], once[i], 1e-9);
            EXPECT_NEAR(back[i], once[i], 1e-9);
        }

        Kinesis::cyclic_weights(1.0, once);
        EXPECT_NEAR(once[0], 1.0, 1e-12);
    }

    TEST(KinesisScalarCyclicWeightsTest, BetweenTheLastPointAndTheFirstOnlyThoseTwoAreWeighted)
    {
        std::array<double, 4> weights {};
        Kinesis::cyclic_weights(0.875, weights);
        EXPECT_NEAR(weights[3], std::sqrt(0.5), 1e-12);
        EXPECT_NEAR(weights[0], std::sqrt(0.5), 1e-12);
        EXPECT_EQ(weights[1], 0.0);
        EXPECT_EQ(weights[2], 0.0);
    }

    TEST(KinesisScalarCyclicPlaceTest, GivesBackThePlaceCyclicWeightsWeighed)
    {
        for (const size_t points : { size_t { 3 }, size_t { 4 }, size_t { 7 }, size_t { 16 } }) {
            std::vector<double> weights(points);
            for (int step = 0; step < 200; ++step) {
                const double position = step / 200.0;
                Kinesis::cyclic_weights(position, weights);
                EXPECT_NEAR(Kinesis::cyclic_place(weights), position, 1e-9) << points << " points, place " << position;
            }
        }
    }

    TEST(KinesisScalarCyclicPlaceTest, ThePairThatCrossesTheClosingOfTheCycleIsFoundToo)
    {
        std::array<double, 5> weights {};
        for (const double position : { 0.9, 0.95, 0.99, 0.0, 0.01 }) {
            Kinesis::cyclic_weights(position, weights);
            EXPECT_NEAR(Kinesis::cyclic_place(weights), position, 1e-9) << position;
        }
    }

    TEST(KinesisScalarCyclicPlaceTest, TwoPointsCannotTellASideSoTheLesserPlaceIsGiven)
    {
        std::array<double, 2> weights {};
        Kinesis::cyclic_weights(0.1, weights);
        EXPECT_NEAR(Kinesis::cyclic_place(weights), 0.1, 1e-9);
        Kinesis::cyclic_weights(0.9, weights);
        EXPECT_NEAR(Kinesis::cyclic_place(weights), 0.1, 1e-9);
    }

    TEST(KinesisScalarCyclicPlaceTest, NoWeighingPlacesNothingAndASinglePointIsAtZero)
    {
        EXPECT_EQ(Kinesis::cyclic_place(std::span<const double> {}), 0.0);
        std::array<double, 1> one { 1.0 };
        EXPECT_EQ(Kinesis::cyclic_place(one), 0.0);
        std::array<double, 4> silent {};
        EXPECT_EQ(Kinesis::cyclic_place(silent), 0.0);
    }

    TEST(KinesisScalarCyclicWeightsTest, EarlierContentsAreOverwritten)
    {
        std::array<double, 3> weights { 7.0, 7.0, 7.0 };
        Kinesis::cyclic_weights(0.0, weights);
        EXPECT_EQ(weights[0], 1.0);
        EXPECT_EQ(weights[1], 0.0);
        EXPECT_EQ(weights[2], 0.0);
    }

    TEST(KinesisScalarCyclicWeightsTest, OnePointTakesTheWholeWeightAndNoneIsLeftAlone)
    {
        std::array<double, 1> one { 0.0 };
        Kinesis::cyclic_weights(0.37, one);
        EXPECT_EQ(one[0], 1.0);
        Kinesis::cyclic_weights(0.37, std::span<double> {});
    }

    TEST(KinesisScalarCyclicWeightsTest, ANonFinitePositionPlacesNothing)
    {
        std::array<double, 3> weights { 1.0, 1.0, 1.0 };
        Kinesis::cyclic_weights(std::numeric_limits<double>::quiet_NaN(), weights);
        EXPECT_EQ(weights, (std::array<double, 3> { 0.0, 0.0, 0.0 }));
        weights = { 1.0, 1.0, 1.0 };
        Kinesis::cyclic_weights(std::numeric_limits<double>::infinity(), weights);
        EXPECT_EQ(weights, (std::array<double, 3> { 0.0, 0.0, 0.0 }));
    }

} // namespace
} // namespace MayaFlux::Test
