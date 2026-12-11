#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/FeatureExtent.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    Eigen::MatrixXd rows(const std::vector<std::vector<double>>& points)
    {
        Eigen::MatrixXd out(static_cast<Eigen::Index>(points.size()), static_cast<Eigen::Index>(points.empty() ? 0 : points.front().size()));
        for (size_t r = 0; r < points.size(); ++r) {
            for (size_t c = 0; c < points[r].size(); ++c) {
                out(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = points[r][c];
            }
        }
        return out;
    }

    TEST(KinesisKMeansTest, SeparateBlobsAreTheirOwnClustersNumberedByFirstAppearance)
    {
        const auto points = rows({ { 10.0, 10.1 }, { 0.0, 0.1 }, { 10.2, 9.9 }, { 0.1, 0.0 }, { -0.1, 0.05 }, { 9.8, 10.0 } });
        EXPECT_EQ(Kinesis::k_means(points, 2), (std::vector<uint32_t> { 0, 1, 0, 1, 1, 0 }));
    }

    TEST(KinesisKMeansTest, FewerDistinctPointsThanAskedMakeFewerClusters)
    {
        const auto same = rows({ { 1.0 }, { 1.0 }, { 1.0 } });
        EXPECT_EQ(Kinesis::k_means(same, 3), (std::vector<uint32_t> { 0, 0, 0 }));

        const auto two = rows({ { 1.0 }, { 5.0 }, { 1.0 }, { 5.0 } });
        EXPECT_EQ(Kinesis::k_means(two, 4), (std::vector<uint32_t> { 0, 1, 0, 1 }));
    }

    TEST(KinesisKMeansTest, NoPointsOrNoClustersGiveNothingToSplit)
    {
        EXPECT_TRUE(Kinesis::k_means(Eigen::MatrixXd(0, 2), 3).empty());
        EXPECT_EQ(Kinesis::k_means(rows({ { 1.0 }, { 9.0 } }), 0), (std::vector<uint32_t> { 0, 0 }));
        EXPECT_EQ(Kinesis::k_means(rows({ { 1.0 }, { 9.0 } }), 1), (std::vector<uint32_t> { 0, 0 }));
    }

    TEST(KinesisKMeansTest, AMiddlePointGoesToTheNearerCentreAndTheResultRepeats)
    {
        const auto points = rows({ { 0.0 }, { 1.0 }, { 2.0 }, { 10.0 }, { 11.0 }, { 4.0 } });
        const auto once = Kinesis::k_means(points, 2);
        EXPECT_EQ(once, (std::vector<uint32_t> { 0, 0, 0, 1, 1, 0 }));
        EXPECT_EQ(Kinesis::k_means(points, 2), once);
    }

}

namespace {

    constexpr double k_turn = 2.0 * std::numbers::pi;

    std::vector<Eigen::VectorXd> samples_of(std::initializer_list<double> values)
    {
        std::vector<Eigen::VectorXd> out;
        for (const double value : values) {
            out.push_back(Eigen::VectorXd::Constant(1, value));
        }
        return out;
    }

    Eigen::VectorXd one(double value)
    {
        return Eigen::VectorXd::Constant(1, value);
    }

}

TEST(FeatureExtentTest, ADemonstrationAcrossTheSeamCentresOnTheSeam)
{
    const auto samples = samples_of({ 3.1, -3.1 });
    const Kinesis::FeatureMetric metric { .weights = one(1.0), .periods = one(k_turn) };
    const auto extent = Kinesis::fit_ellipsoid(samples, 2.0, 0.5, one(k_turn));

    EXPECT_DOUBLE_EQ(Kinesis::membership(extent, one(std::numbers::pi), metric), 1.0);
    EXPECT_DOUBLE_EQ(Kinesis::membership(extent, one(-std::numbers::pi), metric), 1.0);
    EXPECT_DOUBLE_EQ(Kinesis::membership(extent, one(0.0), metric), 0.0);
}

TEST(FeatureExtentTest, ABoxFittedAcrossTheSeamDoesNotCoverTheRestOfTheCircle)
{
    const auto samples = samples_of({ 3.1, -3.1 });
    const Kinesis::FeatureMetric metric { .weights = one(1.0), .periods = one(k_turn) };
    const auto extent = Kinesis::fit_box(samples, 1.0, 0.15, one(k_turn));

    EXPECT_DOUBLE_EQ(Kinesis::membership(extent, one(std::numbers::pi), metric), 1.0);
    EXPECT_DOUBLE_EQ(Kinesis::membership(extent, one(-3.12), metric), 1.0);
    EXPECT_DOUBLE_EQ(Kinesis::membership(extent, one(0.0), metric), 0.0);
    EXPECT_DOUBLE_EQ(Kinesis::membership(extent, one(2.0), metric), 0.0);
}

TEST(FeatureExtentTest, SpreadOnAWrappingAxisIsMeasuredRoundTheCircle)
{
    const auto samples = samples_of({ 3.1, -3.1 });
    EXPECT_GT(Kinesis::fit_metric(samples, one(k_turn)).weights(0), 20.0);
    EXPECT_LT(Kinesis::fit_metric(samples).weights(0), 1.0);
}

TEST(FeatureExtentTest, AnExtentFittedFromNothingHoldsNothing)
{
    const std::vector<Eigen::VectorXd> nothing;
    const auto metric = Kinesis::FeatureMetric::uniform(2);
    const Eigen::VectorXd point = Eigen::VectorXd::Zero(2);

    EXPECT_DOUBLE_EQ(Kinesis::membership(Kinesis::fit_box(nothing), point, metric), 0.0);
    EXPECT_DOUBLE_EQ(Kinesis::membership(Kinesis::fit_ellipsoid(nothing), point, metric), 0.0);
}

TEST(FeatureExtentTest, TheAxisFurthestOutGovernsABox)
{
    const Kinesis::BoxExtent soft { .lower = Eigen::Vector2d(0.0, 0.0), .upper = Eigen::Vector2d(1.0, 1.0), .softness = Eigen::Vector2d(1.0, 1.0) };
    const Kinesis::BoxExtent hard { .lower = soft.lower, .upper = soft.upper, .softness = {} };
    const auto metric = Kinesis::FeatureMetric::uniform(2);

    EXPECT_NEAR(Kinesis::membership(soft, Eigen::Vector2d(0.5, 1.5), metric), 0.5, 1e-12);
    EXPECT_DOUBLE_EQ(Kinesis::membership(soft, Eigen::Vector2d(0.5, 3.0), metric), 0.0);
    EXPECT_DOUBLE_EQ(Kinesis::membership(hard, Eigen::Vector2d(0.5, 1.0001), metric), 0.0);
}

TEST(FeatureExtentTest, AnAxisThatNeverVariedStaysFinite)
{
    const auto extent = Kinesis::fit_ellipsoid(samples_of({ 0.0, 0.0, 0.0 }));
    const auto metric = Kinesis::FeatureMetric::uniform(1);

    EXPECT_DOUBLE_EQ(Kinesis::membership(extent, one(0.0), metric), 1.0);
    EXPECT_DOUBLE_EQ(Kinesis::membership(extent, one(0.1), metric), 0.0);
}

TEST(FeatureExtentTest, ALatchHoldsBetweenItsLevelsAndForgetsOnReset)
{
    Kinesis::ThresholdLatch latch(0.8, 0.2);

    EXPECT_FALSE(latch.update(0.79));
    EXPECT_TRUE(latch.update(0.8));
    EXPECT_TRUE(latch.update(0.5));
    EXPECT_FALSE(latch.update(0.2));
    EXPECT_FALSE(latch.update(0.5));
    EXPECT_TRUE(latch.update(1.0));
    latch.reset();
    EXPECT_FALSE(latch.engaged());
    EXPECT_FALSE(latch.update(0.5));
}

}
