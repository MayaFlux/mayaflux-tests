#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Nodes/Graphics/SDFNode.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    using Nodes::MeshVertex;
    using Nodes::GpuSync::SDFNode;

    constexpr float k_radius = 1.0F;
    constexpr float k_extent = 1.5F;
    constexpr uint32_t k_cells = 10;

    Kinesis::SpatialField sphere()
    {
        return { .fn = [](const glm::vec3& p) { return glm::length(p) - k_radius; } };
    }

    Kinesis::SpatialField everywhere_outside()
    {
        return { .fn = [](const glm::vec3&) { return 1.0F; } };
    }

    std::vector<glm::vec3> positions_of(const SDFNode& node)
    {
        const auto bytes = node.get_vertex_data();
        std::vector<glm::vec3> positions(bytes.size() / sizeof(MeshVertex));
        for (size_t i = 0; i < positions.size(); ++i) {
            MeshVertex vertex;
            std::memcpy(&vertex, bytes.data() + i * sizeof(MeshVertex), sizeof(MeshVertex));
            positions[i] = vertex.position;
        }
        return positions;
    }

    std::vector<uint32_t> welded(const std::vector<glm::vec3>& positions)
    {
        std::vector<glm::vec3> unique;
        std::vector<uint32_t> ids;
        for (const auto& position : positions) {
            const auto found = std::ranges::find_if(unique,
                [&](const glm::vec3& other) { return glm::distance(position, other) < 1e-4F; });
            ids.push_back(static_cast<uint32_t>(found - unique.begin()));
            if (found == unique.end())
                unique.push_back(position);
        }
        return ids;
    }

    void expect_nothing_held(const SDFNode& node)
    {
        EXPECT_EQ(node.get_vertex_count(), 0U);
        EXPECT_TRUE(node.get_vertex_data().empty());
        EXPECT_EQ(node.get_index_count(), 0U);
        ASSERT_TRUE(node.get_vertex_layout().has_value());
        EXPECT_EQ(node.get_vertex_layout()->vertex_count, 0U);
    }

    class SDFNodeTest : public ::testing::Test {
    protected:
        SDFNode node { sphere(), glm::vec3(-k_extent), glm::vec3(k_extent), k_cells, k_cells, k_cells };
    };

}

TEST_F(SDFNodeTest, ASphereGivesAClosedSurfaceAtItsRadius)
{
    const auto positions = positions_of(node);
    ASSERT_FALSE(positions.empty());
    for (const auto& position : positions) {
        ASSERT_NEAR(glm::length(position), k_radius, 0.03F);
    }

    const auto ids = welded(positions);
    const auto indices = node.get_index_data();
    ASSERT_EQ(indices.size() % 3, 0U);

    std::map<std::pair<uint32_t, uint32_t>, int> edges;
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        for (size_t side = 0; side < 3; ++side) {
            const uint32_t a = ids.at(indices[i + side]);
            const uint32_t b = ids.at(indices[i + (side + 1) % 3]);
            ++edges[std::minmax(a, b)];
        }
    }

    for (const auto& [edge, uses] : edges) {
        EXPECT_EQ(uses, 2) << "edge " << edge.first << "-" << edge.second;
    }
}

TEST_F(SDFNodeTest, AnIsoLevelWithNoCrossingsClearsWhatWasUploaded)
{
    ASSERT_GT(node.get_vertex_count(), 0U);
    node.clear_gpu_update_flag();

    node.set_iso_level(-10.0F);
    node.compute_frame();

    expect_nothing_held(node);
    EXPECT_TRUE(node.needs_gpu_update());
}

TEST_F(SDFNodeTest, EveryWayOfLosingTheSurfaceClearsIt)
{
    node.set_field(everywhere_outside());
    node.compute_frame();
    expect_nothing_held(node);

    node.set_field(sphere());
    node.compute_frame();
    ASSERT_GT(node.get_vertex_count(), 0U);

    node.set_bounds(glm::vec3(5.0F), glm::vec3(6.0F));
    node.compute_frame();
    expect_nothing_held(node);

    node.set_bounds(glm::vec3(-k_extent), glm::vec3(k_extent));
    node.compute_frame();
    ASSERT_GT(node.get_vertex_count(), 0U);

    node.set_resolution(1, 1, 1);
    node.compute_frame();
    expect_nothing_held(node);
}

TEST_F(SDFNodeTest, TheSurfaceReturnsUnchangedAfterItWasLost)
{
    const auto before = positions_of(node);

    node.set_iso_level(-10.0F);
    node.compute_frame();
    node.set_iso_level(0.0F);
    node.compute_frame();

    EXPECT_EQ(positions_of(node), before);
    EXPECT_EQ(node.get_vertex_layout()->vertex_count, before.size());
}

TEST(SDFNodeConstructionTest, AFieldWithNoCrossingsHoldsNothing)
{
    SDFNode node { everywhere_outside(), glm::vec3(-1.0F), glm::vec3(1.0F), 4, 4, 4 };

    expect_nothing_held(node);
    EXPECT_NO_THROW(node.compute_frame());
    expect_nothing_held(node);
}

TEST(SDFNodeConstructionTest, ZeroResolutionIsTakenAsOneCell)
{
    const SDFNode node { Kinesis::SpatialField { .fn = [](const glm::vec3& p) { return p.z; } },
        glm::vec3(-1.0F), glm::vec3(1.0F), 0, 0, 0 };

    const auto positions = positions_of(node);
    ASSERT_EQ(positions.size(), 6U);
    for (const auto& position : positions) {
        EXPECT_NEAR(position.z, 0.0F, 1e-6F);
    }
}

TEST(SDFNodeEvaluationTest, OnlyASetterCausesTheFieldToBeReadAgain)
{
    auto reads = std::make_shared<size_t>(0);
    SDFNode node {
        Kinesis::SpatialField { .fn = [reads](const glm::vec3& p) {
            ++*reads;
            return glm::length(p) - k_radius;
        } },
        glm::vec3(-k_extent), glm::vec3(k_extent), 4, 4, 4
    };
    const size_t per_build = *reads;
    ASSERT_GT(per_build, 0U);

    node.compute_frame();
    node.compute_frame();
    EXPECT_EQ(*reads, per_build);

    node.set_iso_level(-10.0F);
    EXPECT_EQ(*reads, per_build);
    node.compute_frame();
    node.compute_frame();
    EXPECT_EQ(*reads, 2 * per_build);
}

}
