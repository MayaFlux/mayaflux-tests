#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/PathShape.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    glm::vec2 along(float degrees)
    {
        const float radians = glm::radians(degrees);
        return { std::cos(radians), std::sin(radians) };
    }

    std::vector<glm::vec2> straight(float degrees)
    {
        std::vector<glm::vec2> out;
        for (int i = 0; i < 4; ++i) {
            out.push_back(along(degrees) * static_cast<float>(i));
        }
        return out;
    }

}

TEST(PathShapeTest, RestingOnAPointDoesNotTurnThePath)
{
    const glm::vec2 a { 0.0F };
    const glm::vec2 b = a + along(170.0F);
    const glm::vec2 c = b + along(-170.0F);

    const std::vector<glm::vec2> moving { a, b, c };
    const std::vector<glm::vec2> resting { a, a, b, b, b, c, c };

    EXPECT_NEAR(Kinesis::signed_turning(moving), glm::radians(20.0F), 1e-4F);
    EXPECT_NEAR(Kinesis::signed_turning(resting), glm::radians(20.0F), 1e-4F);
}

TEST(PathShapeTest, APathThatNeverMovesHasNotTurned)
{
    const std::vector<glm::vec2> still(5, glm::vec2 { 0.25F, 0.5F });
    EXPECT_FLOAT_EQ(Kinesis::signed_turning(still), 0.0F);
}

TEST(PathShapeTest, ProfilesEitherSideOfTheHeadingSeamAreNeighbours)
{
    const auto above = Kinesis::turning_profile(straight(179.0F), 8, false);
    const auto below = Kinesis::turning_profile(straight(-179.0F), 8, false);

    EXPECT_NEAR(Kinesis::profile_distance(above, below), glm::radians(2.0F), 1e-3F);
    EXPECT_NEAR(Kinesis::profile_distance(below, above), glm::radians(2.0F), 1e-3F);
}

TEST(PathShapeTest, ProfilesOfDifferentLengthsDoNotCompare)
{
    const auto short_one = Kinesis::turning_profile(straight(0.0F), 8);
    const auto long_one = Kinesis::turning_profile(straight(0.0F), 9);
    EXPECT_TRUE(std::isinf(Kinesis::profile_distance(short_one, long_one)));
}

TEST(PathShapeTest, ResamplingSurvivesDegeneratePaths)
{
    const std::vector<glm::vec2> still(3, glm::vec2 { 1.0F, 1.0F });
    const auto copies = Kinesis::resample_uniform(still, 5);
    ASSERT_EQ(copies.size(), 5U);
    EXPECT_EQ(copies.back(), still.front());

    EXPECT_EQ(Kinesis::resample_uniform({}, 0).size(), 2U);
}

TEST(PathShapeTest, ARetracedPathEnclosesNothing)
{
    const std::vector<glm::vec2> back { { 0.0F, 0.0F }, { 1.0F, 0.0F }, { 2.0F, 0.0F }, { 1.0F, 0.0F } };
    EXPECT_FLOAT_EQ(Kinesis::signed_area(back), 0.0F);
}

TEST(PathShapeTest, WarpingForgivesTempoAndABandCanRefuse)
{
    const std::vector<float> fast { 0.0F, 1.0F, 2.0F };
    const std::vector<float> slow { 0.0F, 0.0F, 1.0F, 1.0F, 2.0F, 2.0F };
    const std::function<float(const float&, const float&)> gap = [](const float& a, const float& b) { return std::abs(a - b); };

    EXPECT_FLOAT_EQ(Kinesis::dtw_cost<float>(fast, slow, gap), 0.0F);
    EXPECT_TRUE(std::isinf(Kinesis::dtw_cost<float>({}, slow, gap)));

    const std::vector<float> two { 0.0F, 1.0F };
    const std::vector<float> ten(10, 0.0F);
    EXPECT_TRUE(std::isinf(Kinesis::dtw_cost<float>(two, ten, gap, 1)));
    EXPECT_FALSE(std::isinf(Kinesis::dtw_cost<float>(two, ten, gap)));
}

} // namespace MayaFlux::Test
