#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Spatial/Partition.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    using Kinesis::AABB2D;
    using Kinesis::BoxPartition;
    using Kinesis::Extent;

    const AABB2D k_box { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };

    std::vector<AABB2D> divide(const BoxPartition& partition, const std::vector<Extent>& parts, const AABB2D& box = k_box)
    {
        std::vector<AABB2D> boxes(parts.size());
        partition.divide(box, parts, boxes);
        return boxes;
    }

    void expect_box(const AABB2D& box, glm::vec2 min, glm::vec2 max)
    {
        EXPECT_NEAR(box.min.x, min.x, 1e-5F);
        EXPECT_NEAR(box.min.y, min.y, 1e-5F);
        EXPECT_NEAR(box.max.x, max.x, 1e-5F);
        EXPECT_NEAR(box.max.y, max.y, 1e-5F);
    }

}

TEST(AxisPartitionTest, FixedSizesComeFirstAndSharesDivideTheRest)
{
    const auto boxes = divide(Kinesis::axis_partition(1, 0.1F, true),
        { { .length = { 0.F, 0.2F } }, { .weight = { 0.F, 1.F } }, { .weight = { 0.F, 3.F } } });

    expect_box(boxes[0], { -1.F, 0.8F }, { 1.F, 1.F });
    expect_box(boxes[1], { -1.F, 0.3F }, { 1.F, 0.7F });
    expect_box(boxes[2], { -1.F, -1.F }, { 1.F, 0.2F });
}

TEST(AxisPartitionTest, ChildrenThatDoNotFitKeepTheirSizesAndRunPastTheEnd)
{
    const auto boxes = divide(Kinesis::axis_partition(1, 0.F, true),
        { { .length = { 0.F, 1.5F } }, { .length = { 0.F, 1.5F } }, { .weight = { 0.F, 1.F } } });

    expect_box(boxes[1], { -1.F, -2.F }, { 1.F, -0.5F });
    EXPECT_FLOAT_EQ(boxes[2].height(), 0.F);
}

TEST(AxisPartitionTest, AClaimedCrossSizeIsKeptUnlessItAlsoClaimsAShare)
{
    const auto boxes = divide(Kinesis::axis_partition(0),
        { { .length = { 0.5F, 0.25F } }, { .length = { 0.5F, 0.25F }, .weight = { 0.F, 1.F } } });

    expect_box(boxes[0], { -1.F, 0.75F }, { -0.5F, 1.F });
    expect_box(boxes[1], { -0.5F, -1.F }, { 0.F, 1.F });
}

TEST(AxisPartitionTest, ColumnsAddAlongAndTakeTheWidestAcross)
{
    const std::vector<Extent> parts { { .length = { 0.2F, 0.3F } }, { .length = { 0.5F, 0.1F } } };

    const Extent need = Kinesis::axis_partition(1, 0.05F, true).measure(parts);

    EXPECT_NEAR(need.length.x, 0.5F, 1e-6F);
    EXPECT_NEAR(need.length.y, 0.45F, 1e-6F);
    EXPECT_EQ(Kinesis::axis_partition(1, 0.05F, true).measure({}).length.y, 0.F);
}

TEST(GridPartitionTest, RowsTakeTheTallestClaimAndEmptyRowsShareWhatIsLeft)
{
    const auto boxes = divide(Kinesis::grid_partition(2),
        { { .length = { 0.F, 0.5F } }, { .length = { 0.F, 0.25F } }, {}, {}, {} });

    expect_box(boxes[1], { 0.F, 0.5F }, { 1.F, 1.F });
    expect_box(boxes[2], { -1.F, -0.25F }, { 0.F, 0.5F });
    expect_box(boxes[4], { -1.F, -1.F }, { 0.F, -0.25F });
    EXPECT_EQ(divide(Kinesis::grid_partition(0), { {}, {} }).size(), 2U);
}

TEST(EllipticPartitionTest, CentresAreEquallySpacedFromTheStartAngle)
{
    const Extent dot { .length = { 0.2F, 0.2F } };
    const auto boxes = divide(Kinesis::elliptic_partition(0.5F, glm::half_pi<float>()), { dot, dot, dot, dot });

    EXPECT_NEAR(boxes[0].center().y, 0.5F, 1e-5F);
    EXPECT_NEAR(boxes[1].center().x, -0.5F, 1e-5F);
    EXPECT_NEAR(boxes[2].center().y, -0.5F, 1e-5F);
    EXPECT_NEAR(boxes[3].width(), 0.2F, 1e-5F);
}

TEST(ShrunkPartitionTest, AMarginWiderThanTheAreaLeavesNoRoomAndNoInversion)
{
    const auto inner = Kinesis::shrunk_partition(Kinesis::coincident_partition(), { 0.25F, 5.F });

    const auto boxes = divide(inner, { {} });

    expect_box(boxes[0], { -0.75F, 4.F }, { 0.75F, 4.F });
}

TEST(AxisPartitionTest, AscendingYStartsAtTheMinimumAndDescendingXAtTheMaximum)
{
    const std::vector<Extent> parts { { .length = { 0.5F, 0.5F } }, { .length = { 0.5F, 0.5F } } };

    const auto up = divide(Kinesis::axis_partition(1), parts);
    const auto left = divide(Kinesis::axis_partition(0, 0.F, true), parts);

    expect_box(up[0], { -1.F, -1.F }, { -0.5F, -0.5F });
    expect_box(up[1], { -1.F, -0.5F }, { -0.5F, 0.F });
    expect_box(left[0], { 0.5F, 0.5F }, { 1.F, 1.F });
    expect_box(left[1], { 0.F, 0.5F }, { 0.5F, 1.F });
}

}
