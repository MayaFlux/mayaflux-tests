#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>

#include "MayaFlux/Nexus/Pheme/FieldTargets.hpp"
#include "MayaFlux/Nexus/Pheme/Influence.hpp"
#include "MayaFlux/Nexus/Pheme/Perception.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Nexus::Influence;
    using Nexus::InfluenceBlock;
    using Nexus::InfluenceContext;
    using Nexus::Perception;
    using Nexus::PerceptionContext;

    TEST(NexusInfluenceTest, ProducerRunsOncePerInvokeAndEveryTargetGetsTheValue)
    {
        int produced {};
        Influence<int> influence([&produced](const InfluenceContext&) { return ++produced; });

        std::vector<int> first;
        std::vector<int> second;
        influence.add_target([&first](const int& v) { first.push_back(v); });
        influence.add_target([&second](const int& v) { second.push_back(v); });

        influence.invoke({});
        influence.invoke({});

        EXPECT_EQ(produced, 2);
        EXPECT_EQ(first, (std::vector<int> { 1, 2 }));
        EXPECT_EQ(second, (std::vector<int> { 1, 2 }));
    }

    TEST(NexusForwardedFieldTest, TheFieldAnswersZeroUntilAnInfluenceSuppliesOne)
    {
        auto [field, set] = Nexus::forwarded_field<Kinesis::SpatialField>();
        const Kinesis::SpatialField held = field;
        float scale = 2.0F;
        Influence<Kinesis::SpatialField> wave([&scale](const InfluenceContext&) {
            return Kinesis::SpatialField { .fn = [s = scale](const glm::vec3& p) { return s * p.x; } };
        });
        wave.add_target(set);

        EXPECT_EQ(held({ 3.0F, 0.0F, 0.0F }), 0.0F);

        wave.invoke({});
        EXPECT_EQ(held({ 3.0F, 0.0F, 0.0F }), 6.0F);

        scale = 5.0F;
        wave.invoke({});
        EXPECT_EQ(held({ 3.0F, 0.0F, 0.0F }), 15.0F);
    }

    TEST(NexusInfluenceTest, TargetsRunInInsertionOrder)
    {
        Influence<int> influence([](const InfluenceContext&) { return 0; });
        std::vector<int> order;
        for (int i = 0; i < 4; ++i) {
            influence.add_target([&order, i](const int&) { order.push_back(i); });
        }

        influence.invoke({});

        EXPECT_EQ(order, (std::vector<int> { 0, 1, 2, 3 }));
    }

    TEST(NexusInfluenceTest, AddTargetChainsAndCountsTargets)
    {
        Influence<int> influence([](const InfluenceContext&) { return 0; });
        EXPECT_EQ(influence.target_count(), 0U);

        influence.add_target([](const int&) { }).add_target([](const int&) { });
        EXPECT_EQ(influence.target_count(), 2U);

        influence.clear_targets();
        EXPECT_EQ(influence.target_count(), 0U);
    }

    TEST(NexusInfluenceTest, ClearedTargetsStopReceivingButProducerStillRuns)
    {
        int produced {};
        int received {};
        Influence<int> influence([&produced](const InfluenceContext&) { return ++produced; });
        influence.add_target([&received](const int&) { ++received; });

        influence.invoke({});
        influence.clear_targets();
        influence.invoke({});

        EXPECT_EQ(produced, 2);
        EXPECT_EQ(received, 1);
    }

    TEST(NexusInfluenceTest, EmptyProducerInvokesNothing)
    {
        Influence<int> influence(nullptr);
        int received {};
        influence.add_target([&received](const int&) { ++received; });

        influence.invoke({});

        EXPECT_EQ(received, 0);
    }

    TEST(NexusInfluenceTest, ProducerReadsTheContext)
    {
        Influence<glm::vec3> influence([](const InfluenceContext& ctx) { return ctx.position * ctx.intensity; });
        glm::vec3 received {};
        influence.add_target([&received](const glm::vec3& v) { received = v; });

        InfluenceContext ctx;
        ctx.position = { 1.0F, 2.0F, 3.0F };
        ctx.intensity = 2.0F;
        influence.invoke(ctx);

        EXPECT_EQ(received, glm::vec3(2.0F, 4.0F, 6.0F));
    }

    TEST(NexusInfluenceBlockTest, FromFillsDefaultsWhereTheContextHasNone)
    {
        InfluenceContext ctx;
        ctx.position = { 1.0F, 2.0F, 3.0F };
        ctx.intensity = 0.25F;
        ctx.radius = 4.0F;

        const InfluenceBlock block = InfluenceBlock::from(ctx);

        EXPECT_EQ(block.position, ctx.position);
        EXPECT_FLOAT_EQ(block.intensity, 0.25F);
        EXPECT_FLOAT_EQ(block.radius, 4.0F);
        EXPECT_EQ(block.color, glm::vec3(1.0F));
        EXPECT_FLOAT_EQ(block.size, 1.0F);
    }

    TEST(NexusInfluenceBlockTest, FromCarriesColorAndSizeWhenSet)
    {
        InfluenceContext ctx;
        ctx.color = glm::vec3(0.1F, 0.2F, 0.3F);
        ctx.size = 7.0F;

        const InfluenceBlock block = InfluenceBlock::from(ctx);

        EXPECT_EQ(block.color, glm::vec3(0.1F, 0.2F, 0.3F));
        EXPECT_FLOAT_EQ(block.size, 7.0F);
    }

    TEST(NexusInfluenceBlockTest, LayoutMatchesTheShaderBlock)
    {
        EXPECT_EQ(sizeof(InfluenceBlock), 128U);
        EXPECT_EQ(alignof(InfluenceBlock), 16U);
        EXPECT_EQ(offsetof(InfluenceBlock, reflected), 96U);
        EXPECT_EQ(offsetof(InfluenceBlock, isotropic), 112U);
        EXPECT_EQ(InfluenceBlock::from(Nexus::InfluenceContext {}).reflected.x, -1.0F);
        EXPECT_EQ(offsetof(InfluenceBlock, position), 0U);
        EXPECT_EQ(offsetof(InfluenceBlock, intensity), 12U);
        EXPECT_EQ(offsetof(InfluenceBlock, color), 16U);
        EXPECT_EQ(offsetof(InfluenceBlock, radius), 28U);
        EXPECT_EQ(offsetof(InfluenceBlock, size), 32U);
        EXPECT_EQ(offsetof(InfluenceBlock, shape), 36U);
        EXPECT_EQ(offsetof(InfluenceBlock, extent), 40U);
        EXPECT_EQ(offsetof(InfluenceBlock, direction), 48U);
        EXPECT_EQ(offsetof(InfluenceBlock, cone_inner), 60U);
        EXPECT_EQ(offsetof(InfluenceBlock, attenuation), 64U);
        EXPECT_EQ(offsetof(InfluenceBlock, cone_outer), 76U);
        EXPECT_EQ(offsetof(InfluenceBlock, right), 80U);
    }

    TEST(NexusInfluenceBlockTest, ShapeAndExtentTurnWithTheOrientation)
    {
        InfluenceContext ctx;
        ctx.shape = Nexus::SourceShape::Tube;
        ctx.extent = glm::vec2(0.1F, 2.0F);
        ctx.orientation = glm::angleAxis(glm::half_pi<float>(), glm::vec3(0.0F, 1.0F, 0.0F));

        const InfluenceBlock block = InfluenceBlock::from(ctx);

        EXPECT_EQ(block.shape, static_cast<uint32_t>(Nexus::SourceShape::Tube));
        EXPECT_EQ(block.extent, glm::vec2(0.1F, 2.0F));
        EXPECT_NEAR(block.right.z, -1.0F, 1.0e-6F);
        EXPECT_NEAR(block.direction.x, -1.0F, 1.0e-6F);
        EXPECT_EQ(InfluenceBlock::from(InfluenceContext {}).shape, 0U);
    }

    TEST(NexusInfluenceBlockTest, WithoutAConeOrAttenuationTheBlockFallsByTheInverseSquare)
    {
        const InfluenceBlock block = InfluenceBlock::from(InfluenceContext {});

        EXPECT_EQ(block.direction, glm::vec3(0.0F, 0.0F, -1.0F));
        EXPECT_EQ(block.attenuation, glm::vec3(0.0F, 0.0F, 1.0F));
        EXPECT_EQ(InfluenceBlock {}.attenuation, block.attenuation);
        EXPECT_FLOAT_EQ(block.cone_outer, 0.0F);
    }

    TEST(NexusInfluenceBlockTest, FromTakesTheDirectionFromTheOrientationAndCarriesTheCone)
    {
        InfluenceContext ctx;
        ctx.orientation = glm::angleAxis(glm::half_pi<float>(), glm::vec3(0.0F, 1.0F, 0.0F));
        ctx.cone = glm::vec2(0.2F, 0.4F);
        ctx.attenuation = glm::vec3(0.0F, 0.0F, 1.0F);

        const InfluenceBlock block = InfluenceBlock::from(ctx);

        EXPECT_NEAR(block.direction.x, -1.0F, 1e-5F);
        EXPECT_NEAR(block.direction.z, 0.0F, 1e-5F);
        EXPECT_FLOAT_EQ(block.cone_inner, 0.2F);
        EXPECT_FLOAT_EQ(block.cone_outer, 0.4F);
        EXPECT_EQ(block.attenuation, glm::vec3(0.0F, 0.0F, 1.0F));
    }

    TEST(NexusPerceptionTest, SourceRunsOncePerInvokeAndEveryTargetGetsTheValue)
    {
        int sensed {};
        Perception<int> perception([&sensed](const PerceptionContext&) { return ++sensed; });

        std::vector<int> first;
        std::vector<int> second;
        perception.add_target([&first](const int& v) { first.push_back(v); });
        perception.add_target([&second](const int& v) { second.push_back(v); });

        perception.invoke({});
        perception.invoke({});

        EXPECT_EQ(sensed, 2);
        EXPECT_EQ(first, (std::vector<int> { 1, 2 }));
        EXPECT_EQ(second, (std::vector<int> { 1, 2 }));
    }

    TEST(NexusPerceptionTest, TargetsRunInInsertionOrder)
    {
        Perception<int> perception([](const PerceptionContext&) { return 0; });
        std::vector<int> order;
        for (int i = 0; i < 4; ++i) {
            perception.add_target([&order, i](const int&) { order.push_back(i); });
        }

        perception.invoke({});

        EXPECT_EQ(order, (std::vector<int> { 0, 1, 2, 3 }));
    }

    TEST(NexusPerceptionTest, AddTargetChainsAndCountsTargets)
    {
        Perception<int> perception([](const PerceptionContext&) { return 0; });
        EXPECT_EQ(perception.target_count(), 0U);

        perception.add_target([](const int&) { }).add_target([](const int&) { });
        EXPECT_EQ(perception.target_count(), 2U);

        perception.clear_targets();
        EXPECT_EQ(perception.target_count(), 0U);
    }

    TEST(NexusPerceptionTest, EmptySourceInvokesNothing)
    {
        Perception<int> perception(nullptr);
        int received {};
        perception.add_target([&received](const int&) { ++received; });

        perception.invoke({});

        EXPECT_EQ(received, 0);
    }

    TEST(NexusPerceptionTest, SourceReadsNeighboursFromTheContext)
    {
        Perception<size_t> perception([](const PerceptionContext& ctx) { return ctx.spatial_results.size(); });
        size_t received {};
        perception.add_target([&received](const size_t& n) { received = n; });

        const std::vector<Kinesis::QueryResult> neighbours {
            { .id = 1, .distance_sq = 0.5F },
            { .id = 2, .distance_sq = 1.5F },
            { .id = 3, .distance_sq = 2.5F },
        };
        PerceptionContext ctx;
        ctx.spatial_results = neighbours;
        perception.invoke(ctx);

        EXPECT_EQ(received, 3U);
    }

    TEST(NexusPerceptionTest, ContextDefaultsHaveNoNeighboursAndUnitRadius)
    {
        const PerceptionContext ctx;

        EXPECT_TRUE(ctx.spatial_results.empty());
        EXPECT_FLOAT_EQ(ctx.radius, 1.0F);
        EXPECT_FALSE(ctx.orientation.has_value());
    }

}
}
