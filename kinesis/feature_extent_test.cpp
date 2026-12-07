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
}
