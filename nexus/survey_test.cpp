#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"


#include <glm/gtc/matrix_transform.hpp>

#include "../buffers/compute/volume_grid_fixture.hpp"
#include "../support/nexus_support.hpp"

#include "MayaFlux/Nexus/Pheme/Attachment.hpp"
#include "MayaFlux/Buffers/Geometry/MeshBuffer.hpp"
#include "MayaFlux/Buffers/Geometry/GeometryBuffer.hpp"
#include "MayaFlux/Buffers/Network/InstanceNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Network/MeshNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Network/NetworkGeometryBuffer.hpp"
#include "MayaFlux/Buffers/Network/RecordedGeometryBuffer.hpp"
#include "MayaFlux/Kakshya/NDData/MeshSkin.hpp"
#include "MayaFlux/Kakshya/NDData/VertexFormats.hpp"
#include "MayaFlux/Nexus/Pheme/Survey.hpp"
#include "MayaFlux/Nodes/Graphics/MeshWriterNode.hpp"
#include "MayaFlux/Nodes/Graphics/PointCollectionNode.hpp"
#include "MayaFlux/Nodes/Network/InstanceNetwork.hpp"
#include "MayaFlux/Nodes/Network/MeshNetwork.hpp"
#include "MayaFlux/Nodes/Network/Operators/PhysicsOperator.hpp"
#include "MayaFlux/Nodes/Network/ParticleNetwork.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Nodes::Network::InstanceNetwork;
    using Nodes::Network::MeshNetwork;
    using Nodes::Network::ParticleNetwork;
    using Nodes::Network::PhysicsOperator;

    std::shared_ptr<Nodes::GpuSync::MeshWriterNode> quad_node(const glm::vec3& centre)
    {
        std::vector<Nodes::MeshVertex> vertices(4);
        vertices[0].position = centre + glm::vec3(-0.2F, -0.2F, 0.0F);
        vertices[1].position = centre + glm::vec3(0.2F, -0.2F, 0.0F);
        vertices[2].position = centre + glm::vec3(0.2F, 0.2F, 0.0F);
        vertices[3].position = centre + glm::vec3(-0.2F, 0.2F, 0.0F);
        const std::vector<uint32_t> indices { 0, 1, 2, 0, 2, 3 };
        auto node = std::make_shared<Nodes::GpuSync::MeshWriterNode>(vertices.size());
        node->set_mesh(vertices, indices);
        node->compute_frame();
        return node;
    }

    // =========================================================================
    // Geometry nodes
    // =========================================================================

    class NexusSurveyNodeBufferTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            node = std::make_shared<Nodes::GpuSync::PointCollectionNode>(std::vector<Kakshya::PointVertex> {
                { .position = { 0.0F, 0.0F, 0.0F } },
                { .position = { 4.0F, 0.0F, 0.0F } },
                { .position = { 0.0F, 4.0F, 0.0F } },
                { .position = { 0.0F, 0.0F, 4.0F } },
            });
            node->compute_frame();
            buffer = std::make_shared<Buffers::GeometryBuffer>(node);
        }

        std::shared_ptr<Nodes::GpuSync::PointCollectionNode> node;
        std::shared_ptr<Buffers::GeometryBuffer> buffer;
    };

    TEST_F(NexusSurveyNodeBufferTest, AnchorOfAPointNodeIsTheVertexMean)
    {
        const auto anchor = Nexus::read_anchor(buffer, std::nullopt);

        ASSERT_TRUE(anchor.has_value());
        expect_near(*anchor, { 1.0F, 1.0F, 1.0F });
    }

    TEST_F(NexusSurveyNodeBufferTest, AnchorAtAnIndexIsThatPoint)
    {
        const auto anchor = Nexus::read_anchor(buffer, 2U);

        ASSERT_TRUE(anchor.has_value());
        expect_near(*anchor, { 0.0F, 4.0F, 0.0F });
    }

    TEST_F(NexusSurveyNodeBufferTest, AnchorAtAnIndexBeyondThePointsCannotBeRead)
    {
        EXPECT_FALSE(Nexus::read_anchor(buffer, 4U).has_value());
    }

    TEST_F(NexusSurveyNodeBufferTest, BoundsOfAPointNodeCoverEveryPoint)
    {
        const auto bounds = Nexus::read_bounds(buffer);

        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->min, { 0.0F, 0.0F, 0.0F });
        expect_near(bounds->max, { 4.0F, 4.0F, 4.0F });
    }

    TEST_F(NexusSurveyNodeBufferTest, ACollectionIsIgnoredForAPointNode)
    {
        const auto bounds = Nexus::read_bounds(buffer, 7U);

        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->max, { 4.0F, 4.0F, 4.0F });
    }

    TEST_F(NexusSurveyNodeBufferTest, AnEmptyPointNodeCannotBeRead)
    {
        const auto empty = std::make_shared<Buffers::GeometryBuffer>(
            std::make_shared<Nodes::GpuSync::PointCollectionNode>(std::vector<Kakshya::PointVertex> {}));

        EXPECT_FALSE(Nexus::read_anchor(empty, std::nullopt).has_value());
        EXPECT_FALSE(Nexus::read_bounds(empty).has_value());
    }

    TEST_F(NexusSurveyNodeBufferTest, AMeshWriterNodeIsReadAsAMesh)
    {
        const auto mesh = std::make_shared<Buffers::GeometryBuffer>(quad_node({ 1.0F, 2.0F, 3.0F }));

        const auto anchor = Nexus::read_anchor(mesh, std::nullopt);
        const auto bounds = Nexus::read_bounds(mesh);

        ASSERT_TRUE(anchor.has_value());
        ASSERT_TRUE(bounds.has_value());
        expect_near(*anchor, { 1.0F, 2.0F, 3.0F });
        expect_near(bounds->min, { 0.8F, 1.8F, 3.0F });
        expect_near(bounds->max, { 1.2F, 2.2F, 3.0F });
    }

    // =========================================================================
    // Network geometry
    // =========================================================================

    class NexusSurveyNetworkBufferTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            auto particles = std::make_shared<ParticleNetwork>(
                1, glm::vec3(100.0F, 0.0F, 0.0F), glm::vec3(100.0F, 0.0F, 0.0F), Kinesis::SpatialDistribution::RANDOM_VOLUME);
            auto* physics = particles->create_operator<PhysicsOperator>();
            physics->initialize_collections({
                { { .position = { 0.0F, 0.0F, 0.0F } }, { .position = { 2.0F, 0.0F, 0.0F } } },
                { { .position = { 10.0F, 0.0F, 0.0F } }, { .position = { 12.0F, 4.0F, 0.0F } } },
            });
            buffer = std::make_shared<Buffers::NetworkGeometryBuffer>(particles);
        }

        std::shared_ptr<Buffers::NetworkGeometryBuffer> buffer;
    };

    TEST_F(NexusSurveyNetworkBufferTest, BoundsOfANetworkCoverEveryCollection)
    {
        const auto bounds = Nexus::read_bounds(buffer);

        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->min, { 0.0F, 0.0F, 0.0F });
        expect_near(bounds->max, { 100.0F, 4.0F, 0.0F });
    }

    TEST_F(NexusSurveyNetworkBufferTest, BoundsOfACollectionCoverOnlyItsVertices)
    {
        const auto seeded = Nexus::read_bounds(buffer, 0U);
        const auto first = Nexus::read_bounds(buffer, 1U);
        const auto second = Nexus::read_bounds(buffer, 2U);

        ASSERT_TRUE(seeded.has_value());
        ASSERT_TRUE(first.has_value());
        ASSERT_TRUE(second.has_value());
        expect_near(seeded->min, { 100.0F, 0.0F, 0.0F });
        expect_near(seeded->max, { 100.0F, 0.0F, 0.0F });
        expect_near(first->min, { 0.0F, 0.0F, 0.0F });
        expect_near(first->max, { 2.0F, 0.0F, 0.0F });
        expect_near(second->min, { 10.0F, 0.0F, 0.0F });
        expect_near(second->max, { 12.0F, 4.0F, 0.0F });
    }

    TEST_F(NexusSurveyNetworkBufferTest, ACollectionThatDoesNotExistHasNoBounds)
    {
        EXPECT_FALSE(Nexus::read_bounds(buffer, 3U).has_value());
    }

    TEST_F(NexusSurveyNetworkBufferTest, AnchorOfANetworkIsTheMeanOfEveryVertex)
    {
        const auto anchor = Nexus::read_anchor(buffer, std::nullopt);

        ASSERT_TRUE(anchor.has_value());
        expect_near(*anchor, { 24.8F, 0.8F, 0.0F });
    }

    TEST_F(NexusSurveyNetworkBufferTest, AnchorAtAnIndexFollowsTheCollectionOrder)
    {
        const auto first = Nexus::read_anchor(buffer, 2U);
        const auto second = Nexus::read_anchor(buffer, 3U);

        ASSERT_TRUE(first.has_value());
        ASSERT_TRUE(second.has_value());
        expect_near(*first, { 2.0F, 0.0F, 0.0F });
        expect_near(*second, { 10.0F, 0.0F, 0.0F });
    }

    TEST_F(NexusSurveyNetworkBufferTest, AnchorAtAnIndexBeyondTheVerticesCannotBeRead)
    {
        EXPECT_FALSE(Nexus::read_anchor(buffer, 5U).has_value());
    }

    // =========================================================================
    // Mesh network
    // =========================================================================

    TEST(NexusSurveyMeshNetworkTest, AMeshNetworkIsReadAsOneMesh)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("near", quad_node({ 0.0F, 0.0F, 0.0F }));
        network->add_slot("far", quad_node({ 10.0F, 0.0F, 0.0F }));
        const auto buffer = std::make_shared<Buffers::MeshNetworkBuffer>(network);

        const auto bounds = Nexus::read_bounds(buffer);
        const auto anchor = Nexus::read_anchor(buffer, std::nullopt);

        ASSERT_TRUE(bounds.has_value());
        ASSERT_TRUE(anchor.has_value());
        expect_near(bounds->min, { -0.2F, -0.2F, 0.0F });
        expect_near(bounds->max, { 10.2F, 0.2F, 0.0F });
        expect_near(*anchor, { 5.0F, 0.0F, 0.0F });
    }

    TEST(NexusSurveyMeshNetworkTest, ASlotIsReadWhereItsTransformPutsIt)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("moved", quad_node({ 0.0F, 0.0F, 0.0F }));
        network->get_slot(0).local_transform = glm::translate(glm::mat4(1.0F), { 10.0F, 0.0F, 0.0F });
        const auto buffer = std::make_shared<Buffers::MeshNetworkBuffer>(network);

        const auto bounds = Nexus::read_bounds(buffer);
        const auto anchor = Nexus::read_anchor(buffer, std::nullopt);

        ASSERT_TRUE(bounds.has_value());
        ASSERT_TRUE(anchor.has_value());
        expect_near(bounds->min, { 9.8F, -0.2F, 0.0F });
        expect_near(bounds->max, { 10.2F, 0.2F, 0.0F });
        expect_near(*anchor, { 10.0F, 0.0F, 0.0F });
    }

    TEST(NexusSurveyMeshNetworkTest, AChildSlotIsReadThroughItsParentsTransform)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("parent", quad_node({ 0.0F, 0.0F, 0.0F }));
        network->add_slot("child", quad_node({ 0.0F, 0.0F, 0.0F }), 0U);
        network->get_slot(0).local_transform = glm::translate(glm::mat4(1.0F), { 5.0F, 0.0F, 0.0F });
        network->get_slot(1).local_transform = glm::translate(glm::mat4(1.0F), { 0.0F, 3.0F, 0.0F });
        const auto buffer = std::make_shared<Buffers::MeshNetworkBuffer>(network);

        const auto bounds = Nexus::read_bounds(buffer);
        const auto anchor = Nexus::read_anchor(buffer, std::nullopt);

        ASSERT_TRUE(bounds.has_value());
        ASSERT_TRUE(anchor.has_value());
        expect_near(bounds->min, { 4.8F, -0.2F, 0.0F });
        expect_near(bounds->max, { 5.2F, 3.2F, 0.0F });
        expect_near(*anchor, { 5.0F, 1.5F, 0.0F });
    }

    TEST(NexusSurveyMeshNetworkTest, ARotatedSlotIsBoundedByItsRotatedGeometry)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("turned", quad_node({ 4.0F, 0.0F, 0.0F }));
        network->get_slot(0).local_transform = glm::rotate(glm::mat4(1.0F), glm::radians(90.0F), glm::vec3(0.0F, 0.0F, 1.0F));
        const auto buffer = std::make_shared<Buffers::MeshNetworkBuffer>(network);

        const auto bounds = Nexus::read_bounds(buffer);

        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->min, { -0.2F, 3.8F, 0.0F });
        expect_near(bounds->max, { 0.2F, 4.2F, 0.0F });
    }

    // =========================================================================
    // Instance network
    // =========================================================================

    class NexusSurveyInstanceBufferTest : public ::testing::Test {
    protected:
        uint32_t add(const glm::mat4& transform)
        {
            const uint32_t slot = network->add_slot("slot_" + std::to_string(network->slot_count()), quad_node({ 0.0F, 0.0F, 0.0F }));
            network->get_slot(slot).transform = transform;
            return slot;
        }

        [[nodiscard]] std::shared_ptr<Buffers::InstanceNetworkBuffer> buffer() const
        {
            return std::make_shared<Buffers::InstanceNetworkBuffer>(network);
        }

        std::shared_ptr<InstanceNetwork> network = std::make_shared<InstanceNetwork>();
    };

    TEST_F(NexusSurveyInstanceBufferTest, BoundsOfOneInstanceFollowItsTransform)
    {
        add(glm::translate(glm::mat4(1.0F), { 10.0F, 0.0F, 0.0F }));

        const auto bounds = Nexus::read_bounds(buffer());

        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->min, { 9.8F, -0.2F, 0.0F });
        expect_near(bounds->max, { 10.2F, 0.2F, 0.0F });
    }

    TEST_F(NexusSurveyInstanceBufferTest, BoundsOfSeveralInstancesAreTheirUnion)
    {
        add(glm::translate(glm::mat4(1.0F), { 10.0F, 0.0F, 0.0F }));
        add(glm::translate(glm::mat4(1.0F), { -10.0F, 5.0F, 0.0F }));

        const auto bounds = Nexus::read_bounds(buffer());

        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->min, { -10.2F, -0.2F, 0.0F });
        expect_near(bounds->max, { 10.2F, 5.2F, 0.0F });
    }

    TEST_F(NexusSurveyInstanceBufferTest, AScaledInstanceIsBoundedByItsScaledCorners)
    {
        add(glm::scale(glm::mat4(1.0F), { 5.0F, 5.0F, 5.0F }));

        const auto bounds = Nexus::read_bounds(buffer());

        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->min, { -1.0F, -1.0F, 0.0F });
        expect_near(bounds->max, { 1.0F, 1.0F, 0.0F });
    }

    TEST_F(NexusSurveyInstanceBufferTest, AnchorOfInstancesIsTheCentreOfTheirBounds)
    {
        add(glm::translate(glm::mat4(1.0F), { 10.0F, 0.0F, 0.0F }));
        add(glm::translate(glm::mat4(1.0F), { 0.0F, 4.0F, 0.0F }));

        const auto anchor = Nexus::read_anchor(buffer(), std::nullopt);

        ASSERT_TRUE(anchor.has_value());
        expect_near(*anchor, { 5.0F, 2.0F, 0.0F });
    }

    TEST_F(NexusSurveyInstanceBufferTest, AnIndexedAnchorOfInstancesCannotBeRead)
    {
        add(glm::mat4(1.0F));

        EXPECT_FALSE(Nexus::read_anchor(buffer(), 0U).has_value());
    }

    TEST_F(NexusSurveyInstanceBufferTest, AnInstanceNetworkWithoutSlotsCannotBeRead)
    {
        EXPECT_FALSE(Nexus::read_bounds(buffer()).has_value());
        EXPECT_FALSE(Nexus::read_anchor(buffer(), std::nullopt).has_value());
    }

    // =========================================================================
    // Volume grid
    // =========================================================================

    class NexusSurveyVolumeTest : public VolumeGridDeviceFixture { };

    MAYAFLUX_TEST_WITH(TEST_F, NexusSurveyVolumeTest, BoundsOfAVolumeAreItsLatticeBounds, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto volume = attach({ scalar_decl("density") }, unit_cell_lattice());

        const auto bounds = Nexus::read_bounds(volume);

        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->min, { 0.0F, 0.0F, 0.0F });
        expect_near(bounds->max, { 4.0F, 4.0F, 4.0F });
    }

    MAYAFLUX_TEST_WITH(TEST_F, NexusSurveyVolumeTest, AVolumeHasNoAnchor, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto volume = attach({ scalar_decl("density") }, unit_cell_lattice());

        EXPECT_FALSE(Nexus::read_anchor(volume, std::nullopt).has_value());
    }


    // =========================================================================
    // Recorded geometry
    // =========================================================================

    std::shared_ptr<const Kakshya::SpatialData> recorded_points(std::vector<glm::vec3> positions)
    {
        auto frame = std::make_shared<Kakshya::SpatialData>();
        frame->topology = Portal::Graphics::PrimitiveTopology::POINT_LIST;
        frame->vertices = positions
            | std::views::transform([](const glm::vec3& p) { return Kakshya::Vertex { .position = p }; })
            | std::ranges::to<std::vector>();
        return frame;
    }

    TEST(NexusSurveyRecordedTest, ARecordedStreamHasNoBoundsBeforeItsFirstFrame)
    {
        const auto buffer = std::make_shared<Buffers::RecordedGeometryBuffer>(
            8, Portal::Graphics::PrimitiveTopology::POINT_LIST, Kinesis::SamplerBounds {});

        EXPECT_FALSE(Nexus::read_bounds(buffer).has_value());
        EXPECT_FALSE(Nexus::read_anchor(buffer, std::nullopt).has_value());
    }

    TEST(NexusSurveyRecordedTest, TheBoundsAndAnchorComeFromTheFrameItShowsNow)
    {
        const auto buffer = std::make_shared<Buffers::RecordedGeometryBuffer>(
            8, Portal::Graphics::PrimitiveTopology::POINT_LIST, Kinesis::SamplerBounds {});

        buffer->write_frame(recorded_points({ { 0.0F, 0.0F, 0.0F }, { 4.0F, 2.0F, 0.0F } }));

        const auto bounds = Nexus::read_bounds(buffer);
        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->min, { 0.0F, 0.0F, 0.0F });
        expect_near(bounds->max, { 4.0F, 2.0F, 0.0F });
        const auto anchor = Nexus::read_anchor(buffer, std::nullopt);
        ASSERT_TRUE(anchor.has_value());
        expect_near(*anchor, { 2.0F, 1.0F, 0.0F });
        const auto second = Nexus::read_anchor(buffer, 1U);
        ASSERT_TRUE(second.has_value());
        expect_near(*second, { 4.0F, 2.0F, 0.0F });

        buffer->write_frame(recorded_points({ { 10.0F, 10.0F, 10.0F } }));

        const auto moved = Nexus::read_bounds(buffer);
        ASSERT_TRUE(moved.has_value());
        expect_near(moved->min, { 10.0F, 10.0F, 10.0F });
    }

    TEST(NexusSurveyRecordedTest, OnlyTheVerticesTheBufferDrawsCount)
    {
        const auto buffer = std::make_shared<Buffers::RecordedGeometryBuffer>(
            2, Portal::Graphics::PrimitiveTopology::POINT_LIST, Kinesis::SamplerBounds {});

        buffer->write_frame(recorded_points({ { 0.0F, 0.0F, 0.0F }, { 1.0F, 0.0F, 0.0F }, { 50.0F, 0.0F, 0.0F } }));

        const auto bounds = Nexus::read_bounds(buffer);
        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->max, { 1.0F, 0.0F, 0.0F });
    }


    // =========================================================================
    // One slot
    // =========================================================================

    std::shared_ptr<Buffers::MeshNetworkBuffer> two_slot_mesh_buffer()
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("near", quad_node({ 0.0F, 0.0F, 0.0F }));
        network->add_slot("far", quad_node({ 0.0F, 3.0F, 0.0F }));
        network->get_slot(1).local_transform = glm::translate(glm::mat4(1.0F), { 10.0F, 0.0F, 0.0F });
        network->process_batch(1);
        return std::make_shared<Buffers::MeshNetworkBuffer>(network);
    }

    TEST(NexusSurveySlotTest, AMeshSlotIsBoundedInItsOwnCoordinates)
    {
        const auto bounds = Nexus::read_bounds(two_slot_mesh_buffer(), 1U);

        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->min, { -0.2F, 2.8F, 0.0F });
        expect_near(bounds->max, { 0.2F, 3.2F, 0.0F });
    }

    TEST(NexusSurveySlotTest, AMeshSlotAnchorsAtItsOwnCentreAndVertices)
    {
        const auto buffer = two_slot_mesh_buffer();

        const auto centre = Nexus::read_anchor(buffer, std::nullopt, 1U);
        const auto corner = Nexus::read_anchor(buffer, 2U, 1U);

        ASSERT_TRUE(centre.has_value());
        ASSERT_TRUE(corner.has_value());
        expect_near(*centre, { 0.0F, 3.0F, 0.0F });
        expect_near(*corner, { 0.2F, 3.2F, 0.0F });
        EXPECT_FALSE(Nexus::read_anchor(buffer, 4U, 1U).has_value());
    }

    TEST(NexusSurveySlotTest, TheSlotPlacementTakesItsReadingWhereTheSlotDraws)
    {
        const auto buffer = two_slot_mesh_buffer();
        const auto anchor = Nexus::read_anchor(buffer, std::nullopt, 1U);
        ASSERT_TRUE(anchor.has_value());

        const glm::vec3 drawn = glm::vec3(Nexus::read_placement(buffer, 1U) * glm::vec4(*anchor, 1.0F));

        expect_near(drawn, { 10.0F, 3.0F, 0.0F });
        EXPECT_EQ(Nexus::read_placement(buffer), glm::mat4(1.0F));
    }

    TEST(NexusSurveySlotTest, AChildSlotIsPlacedThroughItsParent)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("parent", quad_node({ 0.0F, 0.0F, 0.0F }));
        network->add_slot("child", quad_node({ 0.0F, 0.0F, 0.0F }), 0U);
        network->get_slot(0).local_transform = glm::translate(glm::mat4(1.0F), { 5.0F, 0.0F, 0.0F });
        network->get_slot(1).local_transform = glm::translate(glm::mat4(1.0F), { 0.0F, 3.0F, 0.0F });
        network->process_batch(1);
        const auto buffer = std::make_shared<Buffers::MeshNetworkBuffer>(network);

        expect_near(glm::vec3(Nexus::read_placement(buffer, 1U)[3]), { 5.0F, 3.0F, 0.0F });
    }

    TEST(NexusSurveySlotTest, AMeshSlotOutOfRangeCannotBeRead)
    {
        const auto buffer = two_slot_mesh_buffer();

        EXPECT_FALSE(Nexus::read_bounds(buffer, 2U).has_value());
        EXPECT_FALSE(Nexus::read_anchor(buffer, std::nullopt, 2U).has_value());
        EXPECT_EQ(Nexus::read_placement(buffer, 2U), glm::mat4(1.0F));
    }

    TEST(NexusSurveySlotTest, AJointSlotHasAPlacementButNothingToRead)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("joint", nullptr);
        network->add_slot("mesh", quad_node({ 0.0F, 0.0F, 0.0F }), 0U);
        network->get_slot(0).local_transform = glm::translate(glm::mat4(1.0F), { 0.0F, 0.0F, 7.0F });
        network->process_batch(1);
        const auto buffer = std::make_shared<Buffers::MeshNetworkBuffer>(network);

        EXPECT_FALSE(Nexus::read_bounds(buffer, 0U).has_value());
        EXPECT_FALSE(Nexus::read_anchor(buffer, std::nullopt, 0U).has_value());
        expect_near(glm::vec3(Nexus::read_placement(buffer, 0U)[3]), { 0.0F, 0.0F, 7.0F });
    }

    TEST_F(NexusSurveyInstanceBufferTest, OneInstanceIsReadInTheTemplatesCoordinates)
    {
        add(glm::translate(glm::mat4(1.0F), { 10.0F, 0.0F, 0.0F }));
        add(glm::translate(glm::mat4(1.0F), { -10.0F, 5.0F, 0.0F }));
        const auto instances = buffer();

        const auto bounds = Nexus::read_bounds(instances, 1U);
        const auto centre = Nexus::read_anchor(instances, std::nullopt, 1U);
        const auto corner = Nexus::read_anchor(instances, 2U, 1U);

        ASSERT_TRUE(bounds.has_value());
        ASSERT_TRUE(centre.has_value());
        ASSERT_TRUE(corner.has_value());
        expect_near(bounds->min, { -0.2F, -0.2F, 0.0F });
        expect_near(bounds->max, { 0.2F, 0.2F, 0.0F });
        expect_near(*centre, { 0.0F, 0.0F, 0.0F });
        expect_near(*corner, { 0.2F, 0.2F, 0.0F });
        expect_near(glm::vec3(Nexus::read_placement(instances, 1U)[3]), { -10.0F, 5.0F, 0.0F });
    }

    TEST_F(NexusSurveyInstanceBufferTest, AnInstanceOutOfRangeCannotBeRead)
    {
        add(glm::mat4(1.0F));
        const auto instances = buffer();

        EXPECT_FALSE(Nexus::read_bounds(instances, 1U).has_value());
        EXPECT_FALSE(Nexus::read_anchor(instances, std::nullopt, 1U).has_value());
        EXPECT_FALSE(Nexus::read_anchor(instances, 0U, 1U).has_value());
    }

    TEST_F(NexusSurveyInstanceBufferTest, ASkinnedInstanceCoversItsJointsWithoutItsTransform)
    {
        const uint32_t slot = add(glm::translate(glm::mat4(1.0F), { 10.0F, 0.0F, 0.0F }));
        auto skin = std::make_shared<Kakshya::MeshSkin>();
        skin->inverse_bind = { glm::mat4(1.0F) };
        network->get_slot(slot).skin = skin;
        network->get_slot(slot).palette = { glm::translate(glm::mat4(1.0F), { 0.0F, 5.0F, 0.0F }) };

        const auto bounds = Nexus::read_bounds(buffer(), slot);

        ASSERT_TRUE(bounds.has_value());
        expect_near(bounds->min, { -0.2F, -0.2F, 0.0F });
        expect_near(bounds->max, { 0.2F, 5.2F, 0.0F });
    }

    TEST_F(NexusSurveyInstanceBufferTest, ATrackedSkinnedInstanceMovesWithItsPalette)
    {
        const uint32_t slot = add(glm::translate(glm::mat4(1.0F), { 10.0F, 0.0F, 0.0F }));
        auto skin = std::make_shared<Kakshya::MeshSkin>();
        skin->inverse_bind = { glm::mat4(1.0F) };
        skin->add_vertices(4, { { 0U, 0.5F } });
        network->get_slot(slot).skin = skin;
        const auto instances = buffer();
        const auto anchor = Nexus::track_anchor(instances, slot);

        const auto bound = anchor();
        network->get_slot(slot).palette = { glm::translate(glm::mat4(1.0F), { 0.0F, 4.0F, 0.0F }) };
        const auto posed = anchor();

        ASSERT_TRUE(bound.has_value());
        ASSERT_TRUE(posed.has_value());
        expect_near(*bound, { 0.0F, 0.0F, 0.0F });
        expect_near(*posed, { 0.0F, 2.0F, 0.0F });
    }

    TEST_F(NexusSurveyInstanceBufferTest, ATrackedMorphedInstanceMovesWithItsWeights)
    {
        const uint32_t slot = add(glm::mat4(1.0F));
        const auto node = quad_node({ 0.0F, 0.0F, 0.0F });
        auto target = node->get_mesh_vertices();
        for (auto& vertex : target) {
            vertex.position.z += 4.0F;
        }
        network->get_slot(0).node = node;
        network->get_slot(0).morphs = std::make_shared<const Kakshya::MeshMorphTargets>(
            Kakshya::MeshMorphTargets { { "lift", target } });
        const auto instances = buffer();
        const auto anchor = Nexus::track_anchor(instances, slot);

        const auto unweighted = anchor();
        network->get_slot(slot).morph_weights = { 0.5F };
        const auto weighted = anchor();

        ASSERT_TRUE(unweighted.has_value());
        ASSERT_TRUE(weighted.has_value());
        expect_near(*unweighted, { 0.0F, 0.0F, 0.0F });
        expect_near(*weighted, { 0.0F, 0.0F, 2.0F });
    }

    TEST(NexusSurveySlotTest, ATrackedMorphedMeshSlotStartsFromTheTargetsOwnWeights)
    {
        auto network = std::make_shared<MeshNetwork>();
        const auto node = quad_node({ 0.0F, 0.0F, 0.0F });
        auto target = node->get_mesh_vertices();
        for (auto& vertex : target) {
            vertex.position.z += 4.0F;
            vertex.weight = 0.25F;
        }
        network->add_slot("face", node);
        network->get_slot(0).morphs = std::make_shared<const Kakshya::MeshMorphTargets>(
            Kakshya::MeshMorphTargets { { "lift", target } });
        network->process_batch(1);
        const auto buffer = std::make_shared<Buffers::MeshNetworkBuffer>(network);
        const auto anchor = Nexus::track_anchor(buffer, 0U);

        const auto own = anchor();
        network->get_slot(0).morph_weights = { 1.0F };
        const auto driven = anchor();

        ASSERT_TRUE(own.has_value());
        ASSERT_TRUE(driven.has_value());
        expect_near(*own, { 0.0F, 0.0F, 1.0F });
        expect_near(*driven, { 0.0F, 0.0F, 4.0F });
    }

    TEST_F(NexusSurveyInstanceBufferTest, ATrackedUnskinnedInstanceKeepsItsAnchor)
    {
        const uint32_t slot = add(glm::translate(glm::mat4(1.0F), { 10.0F, 0.0F, 0.0F }));
        const auto instances = buffer();
        const auto anchor = Nexus::track_anchor(instances, slot);

        const auto read = anchor();

        ASSERT_TRUE(read.has_value());
        expect_near(*read, { 0.0F, 0.0F, 0.0F });
    }

    TEST_F(NexusSurveyInstanceBufferTest, AMorphedInstanceIsBoundedWithItsTargetsApplied)
    {
        const uint32_t rest = add(glm::mat4(1.0F));
        const uint32_t raised = add(glm::translate(glm::mat4(1.0F), { 10.0F, 0.0F, 0.0F }));
        const auto node = quad_node({ 0.0F, 0.0F, 0.0F });
        auto target = node->get_mesh_vertices();
        for (auto& vertex : target) {
            vertex.position.y += 4.0F;
        }
        auto morphs = std::make_shared<Kakshya::MeshMorphTargets>();
        morphs->emplace_back("raise", target);
        network->get_slot(rest).morphs = morphs;
        network->get_slot(raised).morph_weights = { 0.5F };

        const auto shaped = Nexus::read_bounds(buffer(), raised);
        const auto unshaped = Nexus::read_bounds(buffer(), rest);
        const auto whole = Nexus::read_bounds(buffer());

        ASSERT_TRUE(shaped.has_value());
        ASSERT_TRUE(unshaped.has_value());
        ASSERT_TRUE(whole.has_value());
        expect_near(shaped->min, { -0.2F, 1.8F, 0.0F });
        expect_near(shaped->max, { 0.2F, 2.2F, 0.0F });
        expect_near(unshaped->min, { -0.2F, -0.2F, 0.0F });
        expect_near(unshaped->max, { 0.2F, 0.2F, 0.0F });
        expect_near(whole->min, { -0.2F, -0.2F, 0.0F });
        expect_near(whole->max, { 10.2F, 2.2F, 0.0F });
    }

    TEST(NexusSurveySlotTest, ASlotMeansNothingToABufferWithoutSlots)
    {
        auto node = std::make_shared<Nodes::GpuSync::PointCollectionNode>(std::vector<Kakshya::PointVertex> {
            { .position = { 0.0F, 0.0F, 0.0F } },
            { .position = { 4.0F, 0.0F, 0.0F } },
        });
        node->compute_frame();
        const auto buffer = std::make_shared<Buffers::GeometryBuffer>(node);

        const auto anchor = Nexus::read_anchor(buffer, std::nullopt, 3U);

        ASSERT_TRUE(anchor.has_value());
        expect_near(*anchor, { 2.0F, 0.0F, 0.0F });
        EXPECT_EQ(Nexus::read_placement(buffer, 3U), glm::mat4(1.0F));
    }

    TEST(NexusSurveySlotTest, AnAttachmentAnchorsAtTheSlotItNames)
    {
        const auto buffer = two_slot_mesh_buffer();

        const auto attachment = Nexus::make_attachment(buffer, Nexus::AttachConfig { .slot = 1U }, std::nullopt);

        expect_near(attachment.anchor, { 0.0F, 3.0F, 0.0F });
    }

    TEST(NexusSurveySlotTest, AnAttachmentStandsWhereItsSlotDrawsAndFollowsIt)
    {
        const auto buffer = two_slot_mesh_buffer();
        const auto network = buffer->get_network();
        auto attachment = Nexus::make_attachment(buffer, Nexus::AttachConfig { .slot = 1U }, std::nullopt);
        expect_near(attachment.applied, { 10.0F, 3.0F, 0.0F });

        network->get_slot(1).local_transform = glm::translate(glm::mat4(1.0F), { 0.0F, 0.0F, 7.0F });
        network->process_batch(1);
        std::optional<glm::vec3> position = attachment.applied;
        Nexus::follow_attachment(attachment, position, std::nullopt);

        expect_near(*position, { 0.0F, 3.0F, 7.0F });
        expect_near(attachment.config.offset, { 0.0F, 0.0F, 0.0F });
    }

    TEST(NexusSurveySlotTest, AnAttachmentWithoutASlotCountsTheSlotTransformsOnce)
    {
        const auto buffer = two_slot_mesh_buffer();

        const auto attachment = Nexus::make_attachment(buffer, {}, std::nullopt);

        expect_near(attachment.applied, { 5.0F, 1.5F, 0.0F });
    }

    TEST_F(NexusSurveyInstanceBufferTest, AnAttachmentFollowsTheInstanceItNamesAndNoOther)
    {
        add(glm::mat4(1.0F));
        add(glm::translate(glm::mat4(1.0F), { -10.0F, 5.0F, 0.0F }));
        const auto instances = buffer();
        auto attachment = Nexus::make_attachment(instances, Nexus::AttachConfig { .index = 2U, .slot = 1U }, std::nullopt);
        expect_near(attachment.applied, { -9.8F, 5.2F, 0.0F });

        network->get_slot(0).transform = glm::translate(glm::mat4(1.0F), { 50.0F, 0.0F, 0.0F });
        network->get_slot(1).transform = glm::scale(glm::mat4(1.0F), glm::vec3(10.0F));
        std::optional<glm::vec3> position = attachment.applied;
        Nexus::follow_attachment(attachment, position, std::nullopt);

        expect_near(*position, { 2.0F, 2.0F, 0.0F });
    }

    TEST(NexusSurveyDeformedTest, ASkinnedMeshBufferAnchorsUnderItsPalette)
    {
        const auto buffer = std::make_shared<Buffers::MeshBuffer>(triangle_mesh());
        auto skin = std::make_shared<Kakshya::MeshSkin>();
        skin->inverse_bind = { glm::mat4(1.0F) };
        skin->add_vertices(3, { { 0U, 1.0F } });
        buffer->set_skin(skin, { glm::translate(glm::mat4(1.0F), { 0.0F, 0.0F, 2.0F }) });

        const auto anchor = Nexus::track_anchor(buffer)();

        ASSERT_TRUE(anchor.has_value());
        expect_near(*anchor, { 4.0F / 3.0F, 4.0F / 3.0F, 2.0F });
    }

    TEST(NexusSurveyDeformedTest, AnIndexedVertexIsTrackedUnderItsOwnJointAlone)
    {
        const auto buffer = std::make_shared<Buffers::MeshBuffer>(triangle_mesh());
        auto skin = std::make_shared<Kakshya::MeshSkin>();
        skin->inverse_bind = { glm::mat4(1.0F), glm::mat4(1.0F) };
        skin->add_vertices(2, { { 0U, 1.0F } });
        skin->add_vertices(1, { { 0U, 0.5F }, { 1U, 0.5F } });
        buffer->set_skin(skin, { glm::mat4(1.0F), glm::translate(glm::mat4(1.0F), { 0.0F, 0.0F, 2.0F }) });

        const auto still = Nexus::track_anchor(buffer, std::nullopt, 1U)();
        const auto blended = Nexus::track_anchor(buffer, std::nullopt, 2U)();

        ASSERT_TRUE(still.has_value());
        ASSERT_TRUE(blended.has_value());
        expect_near(*still, { 4.0F, 0.0F, 0.0F });
        expect_near(*blended, { 0.0F, 4.0F, 1.0F });
        EXPECT_FALSE(Nexus::track_anchor(buffer, std::nullopt, 3U)().has_value());
    }

    TEST(NexusSurveyDeformedTest, ASkinnedSlotIsBoundedWhereItsPaletteAndTheSlotPutIt)
    {
        const auto network = std::make_shared<MeshNetwork>();
        network->add_slot("still", quad_node({ 0.0F, 0.0F, 0.0F }));
        network->add_slot("moved", quad_node({ 0.0F, 0.0F, 0.0F }));
        auto skin = std::make_shared<Kakshya::MeshSkin>();
        skin->inverse_bind = { glm::mat4(1.0F) };
        skin->add_vertices(4, { { 0U, 0.5F } });
        network->get_slot(1).skin = skin;
        network->get_slot(1).palette = { glm::translate(glm::mat4(1.0F), { 0.0F, 0.0F, 6.0F }) };
        network->get_slot(1).local_transform = glm::translate(glm::mat4(1.0F), { 10.0F, 0.0F, 0.0F });
        network->process_batch(1);
        const auto buffer = std::make_shared<Buffers::MeshNetworkBuffer>(network);

        const auto whole = Nexus::read_bounds(buffer);
        const auto slot = Nexus::read_bounds(buffer, 1U);

        ASSERT_TRUE(whole.has_value());
        ASSERT_TRUE(slot.has_value());
        const float lift = buffer->get_slot_palette(1).empty() ? 0.0F : 3.0F;
        expect_near(whole->min, { -0.2F, -0.2F, 0.0F });
        expect_near(whole->max, { 10.2F, 0.2F, lift });
        expect_near(slot->min, { -0.2F, -0.2F, lift });
    }

    TEST(NexusSurveyDeformedTest, MorphTargetsMoveTheAnchorByTheirWeightsBeforeTheSkin)
    {
        const auto buffer = std::make_shared<Buffers::MeshBuffer>(triangle_mesh());
        std::vector<Kakshya::MeshVertex> shape(3);
        shape[0].position = { 0.0F, 0.0F, 4.0F };
        shape[1].position = { 4.0F, 0.0F, 4.0F };
        shape[2].position = { 0.0F, 4.0F, 4.0F };
        for (auto& vertex : shape) {
            vertex.weight = 0.5F;
        }
        auto skin = std::make_shared<Kakshya::MeshSkin>();
        skin->inverse_bind = { glm::mat4(1.0F) };
        skin->add_vertices(3, { { 0U, 1.0F } });
        buffer->set_skin(skin, { glm::scale(glm::mat4(1.0F), glm::vec3(2.0F)) });
        buffer->set_morphs(std::make_shared<const Kakshya::MeshMorphTargets>(
            Kakshya::MeshMorphTargets { { "lift", shape } }));

        const auto anchor = Nexus::track_anchor(buffer)();

        ASSERT_TRUE(anchor.has_value());
        expect_near(*anchor, { 8.0F / 3.0F, 8.0F / 3.0F, 4.0F });
    }


}
}
