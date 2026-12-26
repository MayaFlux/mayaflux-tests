#include "network_buffer_fixture.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/NDData/VertexFormats.hpp"
#include "MayaFlux/Nodes/Network/Operators/FieldOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/PathOperator.hpp"
#include "MayaFlux/Nodes/Network/PointCloudNetwork.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::NetworkGeometryBuffer;
    using Nodes::Network::ParticleNetwork;
    using Nodes::Network::PathOperator;
    using Nodes::Network::PhysicsOperator;
    using Nodes::Network::PointCloudNetwork;
    using Portal::Graphics::PolygonMode;
    using Portal::Graphics::PrimitiveTopology;
    using Portal::Graphics::RenderConfig;

    std::shared_ptr<ParticleNetwork> physics_particles(size_t count)
    {
        auto particles = std::make_shared<ParticleNetwork>(
            count, glm::vec3(-1.0F), glm::vec3(1.0F), Kinesis::SpatialDistribution::RANDOM_VOLUME);
        particles->create_operator<PhysicsOperator>();
        return particles;
    }

    constexpr size_t k_point_bytes = sizeof(Kakshya::PointVertex);

    // Sizing and construction (no device needed)

    TEST(NetworkGeometryBufferSizingTest, NullNetworkIsRejected)
    {
        EXPECT_ANY_THROW(NetworkGeometryBuffer(nullptr));
    }

    TEST(NetworkGeometryBufferSizingTest, OperatorLayoutSizesTheBufferTimesTheOverAllocateFactor)
    {
        const NetworkGeometryBuffer exact(physics_particles(100), "exact", 1.0F);
        const NetworkGeometryBuffer doubled(physics_particles(100), "doubled", 2.0F);

        EXPECT_EQ(exact.get_size_bytes(), 100 * k_point_bytes);
        EXPECT_EQ(doubled.get_size_bytes(), 200 * k_point_bytes);
    }

    TEST(NetworkGeometryBufferSizingTest, VertexCountComesFromThePrimaryOperator)
    {
        const NetworkGeometryBuffer buffer(physics_particles(64));
        EXPECT_EQ(buffer.get_vertex_count(), 64U);
    }

    TEST(NetworkGeometryBufferSizingTest, EmptyNetworkGetsTheMinimumSize)
    {
        const NetworkGeometryBuffer buffer(std::make_shared<PointCloudNetwork>());
        EXPECT_EQ(buffer.get_size_bytes(), 4096U);
        EXPECT_EQ(buffer.get_vertex_count(), 0U);
    }

    TEST(NetworkGeometryBufferSizingTest, BindingNameAndNetworkAreKept)
    {
        auto particles = physics_particles(8);
        const NetworkGeometryBuffer buffer(particles, "swarm");

        EXPECT_EQ(buffer.get_binding_name(), "swarm");
        EXPECT_EQ(buffer.get_network(), particles);
    }

    // Processor wiring

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, SetupProcessorsBindsTheNetworkUnderItsName, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(32));

        const auto processor = buffer->get_processor();
        ASSERT_NE(processor, nullptr);
        EXPECT_EQ(processor->get_binding_count(), 1U);
        EXPECT_TRUE(processor->has_binding(buffer->get_binding_name()));
        EXPECT_EQ(buffer->get_default_processor(), processor);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, UpdateNetworkRespectsTheNetworkEnabledFlag, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        auto particles = physics_particles(16);
        attach(particles);

        EXPECT_NO_THROW(buffer->update_network(4));
        particles->set_enabled(false);
        EXPECT_NO_THROW(buffer->update_network(4));
    }

    // Auxiliary state fields

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, DeclareStateRejectsEmptyNamesZeroSizesAndDuplicates, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));

        EXPECT_FALSE(buffer->declare_state("", 4, 4));
        EXPECT_FALSE(buffer->declare_state("no_elements", 0, 4));
        EXPECT_FALSE(buffer->declare_state("no_stride", 4, 0));
        EXPECT_TRUE(buffer->declare_state("field", 4, 4));
        EXPECT_FALSE(buffer->declare_state("field", 8, 4));
        EXPECT_EQ(buffer->get_state_bytes("field"), 16U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, UndeclaredStateResolvesToNothing, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));

        EXPECT_FALSE(buffer->has_state("missing"));
        EXPECT_EQ(buffer->get_state_bytes("missing"), 0U);
        EXPECT_FALSE(buffer->read_state_handle("missing"));
        EXPECT_FALSE(buffer->write_state_handle("missing"));
        EXPECT_FALSE(buffer->read_state_slot("missing").buffer);
        EXPECT_FALSE(buffer->write_state_slot("missing").buffer);
        EXPECT_NO_THROW(buffer->swap_state("missing"));
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, SingleSlotStateReadsAndWritesTheSameHandleAndIgnoresSwap, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        ASSERT_TRUE(buffer->declare_state("single", 4, 4, false));

        const auto handle = buffer->read_state_handle("single");
        EXPECT_TRUE(handle);
        EXPECT_EQ(handle, buffer->write_state_handle("single"));

        buffer->swap_state("single");
        EXPECT_EQ(handle, buffer->read_state_handle("single"));
        EXPECT_EQ(handle, buffer->write_state_handle("single"));
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, DoubleBufferedStateExchangesReadAndWriteOnSwap, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        ASSERT_TRUE(buffer->declare_state("ping", 4, 4, true));

        const auto read_before = buffer->read_state_handle("ping");
        const auto write_before = buffer->write_state_handle("ping");
        EXPECT_NE(read_before, write_before);

        buffer->swap_state("ping");
        EXPECT_EQ(buffer->read_state_handle("ping"), write_before);
        EXPECT_EQ(buffer->write_state_handle("ping"), read_before);

        buffer->swap_state("ping");
        EXPECT_EQ(buffer->read_state_handle("ping"), read_before);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, StateFieldsKeepIndependentStorage, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        ASSERT_TRUE(buffer->declare_state("first", 4, sizeof(uint32_t), false));
        ASSERT_TRUE(buffer->declare_state("second", 4, sizeof(uint32_t), false));

        write_state<uint32_t>("first", { 1, 2, 3, 4 });
        write_state<uint32_t>("second", { 9, 8, 7, 6 });

        EXPECT_EQ(read_state<uint32_t>("first"), (std::vector<uint32_t> { 1, 2, 3, 4 }));
        EXPECT_EQ(read_state<uint32_t>("second"), (std::vector<uint32_t> { 9, 8, 7, 6 }));
    }

    // Cluster ids

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, EnsureClusterIdsDeclaresOneZeroedEntryPerVertex, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(48));

        ASSERT_TRUE(buffer->ensure_cluster_ids());

        EXPECT_TRUE(buffer->has_state("hash_cluster_id"));
        EXPECT_EQ(buffer->get_state_bytes("hash_cluster_id"), 48 * sizeof(uint32_t));
        EXPECT_EQ(read_state<uint32_t>("hash_cluster_id"), std::vector<uint32_t>(48, 0U));
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, ClusterIdsAreUploadedAgainWhenThePathsChange, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        std::vector<Kakshya::LineVertex> line(4);
        for (size_t i = 0; i < line.size(); ++i) {
            line[i].position = { static_cast<float>(i) * 0.25F, 0.0F, 0.0F };
        }
        auto cloud = std::make_shared<PointCloudNetwork>(
            line.size(), glm::vec3(-1.0F), glm::vec3(1.0F), Kinesis::SpatialDistribution::RANDOM_VOLUME);
        cloud->initialize();
        auto* paths = cloud->create_operator<PathOperator>();
        paths->add_path(line, Kinesis::InterpolationMode::LINEAR);
        attach(cloud);
        ASSERT_TRUE(buffer->ensure_cluster_ids());
        const auto before = paths->build_cluster_ids();
        ASSERT_EQ(buffer->get_state_bytes("hash_cluster_id"), before.size() * sizeof(uint32_t));

        paths->add_path(line, Kinesis::InterpolationMode::LINEAR);
        ASSERT_TRUE(buffer->ensure_cluster_ids());

        const auto after = paths->build_cluster_ids();
        ASSERT_GT(after.size(), before.size());
        EXPECT_NE(after.back(), before.back());
        ASSERT_GE(buffer->get_state_bytes("hash_cluster_id"), after.size() * sizeof(uint32_t));

        auto held = read_state<uint32_t>("hash_cluster_id");
        held.resize(after.size());
        EXPECT_EQ(held, after);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, ClusterIdsThatHaveNotChangedAreNotUploadedAgain, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        auto cloud = std::make_shared<PointCloudNetwork>(
            8, glm::vec3(-1.0F), glm::vec3(1.0F), Kinesis::SpatialDistribution::RANDOM_VOLUME);
        cloud->initialize();
        auto* paths = cloud->create_operator<PathOperator>();
        attach(cloud);
        ASSERT_TRUE(buffer->ensure_cluster_ids());
        const size_t entries = buffer->get_state_bytes("hash_cluster_id") / sizeof(uint32_t);
        write_state("hash_cluster_id", std::vector<uint32_t>(entries, 5U));
        const size_t before = paths->get_vertex_count();

        std::vector<Kakshya::LineVertex> shorter(5);
        for (size_t i = 0; i < shorter.size(); ++i) {
            shorter[i].position = { static_cast<float>(i) * 0.1F, 0.0F, 0.0F };
        }
        paths->initialize(shorter);
        ASSERT_LT(paths->get_vertex_count(), before);
        ASSERT_TRUE(buffer->ensure_cluster_ids());

        EXPECT_EQ(read_state<uint32_t>("hash_cluster_id"), std::vector<uint32_t>(entries, 5U));
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, ClusterIdsAnotherCallerFilledAreLeftAlone, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        ASSERT_TRUE(buffer->declare_state("hash_cluster_id", 16, sizeof(uint32_t), false));
        write_state("hash_cluster_id", std::vector<uint32_t>(16, 7U));

        EXPECT_TRUE(buffer->ensure_cluster_ids());

        EXPECT_EQ(read_state<uint32_t>("hash_cluster_id"), std::vector<uint32_t>(16, 7U));
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, EnsureClusterIdsIsIdempotent, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(48));
        ASSERT_TRUE(buffer->ensure_cluster_ids());
        const auto handle = buffer->read_state_handle("hash_cluster_id");

        EXPECT_TRUE(buffer->ensure_cluster_ids());
        EXPECT_EQ(buffer->read_state_handle("hash_cluster_id"), handle);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, EnsureClusterIdsFailsWithoutAGraphicsOperator, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(std::make_shared<PointCloudNetwork>());

        EXPECT_FALSE(buffer->ensure_cluster_ids());
        EXPECT_FALSE(buffer->has_state("hash_cluster_id"));
    }

    // Render configuration

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, PointTopologyGetsThePointShaders, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render();

        const auto config = buffer->get_render_config();
        EXPECT_EQ(config.vertex_shader, "point.vert.spv");
        EXPECT_EQ(config.fragment_shader, "point.frag.spv");
        EXPECT_TRUE(config.geometry_shader.empty());
        ASSERT_NE(buffer->get_render_processor(), nullptr);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, LineTopologyGetsTheLineShadersAndGeometryStage, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render(RenderConfig { .topology = PrimitiveTopology::LINE_LIST });

        const bool has_geometry_stage = Portal::Graphics::get_shader_foundry()
                                            .get_physical_device()
                                            .getFeatures()
                                            .geometryShader;

        const auto config = buffer->get_render_config();
        EXPECT_EQ(config.vertex_shader, "line.vert.spv");
        EXPECT_EQ(config.fragment_shader, "line.frag.spv");
        EXPECT_EQ(config.geometry_shader, has_geometry_stage ? "line.geom.spv" : "");
        EXPECT_EQ(buffer->get_render_processor()->is_triangulate(), !has_geometry_stage);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, TriangulatedLinesDropTheGeometryStage, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render(RenderConfig { .topology = PrimitiveTopology::LINE_LIST, .triangulate = true });

        const auto config = buffer->get_render_config();
        EXPECT_EQ(config.vertex_shader, "line.vert.spv");
        EXPECT_TRUE(config.geometry_shader.empty());
        EXPECT_TRUE(buffer->get_render_processor()->is_triangulate());
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, TriangleTopologyGetsTheTriangleShaders, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render(RenderConfig { .topology = PrimitiveTopology::TRIANGLE_LIST });

        const auto config = buffer->get_render_config();
        EXPECT_EQ(config.vertex_shader, "triangle.vert.spv");
        EXPECT_EQ(config.fragment_shader, "triangle.frag.spv");
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, MilledPointModeStopsUsingTheVertexExtent, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render(RenderConfig { .polygon_mode = PolygonMode::POINT, .triangulate = true });

        const auto processor = buffer->get_render_processor();
        ASSERT_NE(processor, nullptr);
        EXPECT_TRUE(processor->is_triangulate());
        EXPECT_FALSE(processor->get_mill_spec().use_vertex_extent);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, SetupRenderingAddsTheRenderProcessorAfterTheNetworkProcessor, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render();

        const auto& processors = buffer->get_processing_chain()->get_processors(buffer);
        const auto render_at = std::ranges::find(processors, buffer->get_render_processor());
        ASSERT_NE(render_at, processors.end());
        EXPECT_EQ(render_at, processors.end() - 1);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, RenderRunsAreHandedToThePrimaryProcessor, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render(RenderConfig { .polygon_mode = PolygonMode::POINT, .triangulate = true });

        buffer->update_render_runs({
            { .topology = PrimitiveTopology::LINE_LIST, .vertex_offset = 0, .vertex_count = 4 },
            { .topology = PrimitiveTopology::TRIANGLE_LIST, .vertex_offset = 4, .vertex_count = 3 },
        });

        const auto& runs = buffer->get_render_processor()->get_runs();
        ASSERT_EQ(runs.size(), 2U);
        EXPECT_EQ(runs[0].topology, PrimitiveTopology::POINT_LIST);
        EXPECT_EQ(runs[1].topology, PrimitiveTopology::TRIANGLE_LIST);
        EXPECT_EQ(runs[1].vertex_offset, 4U);
        EXPECT_EQ(runs[1].vertex_count, 3U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, UpdateRenderRunsBeforeRenderingIsInert, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        EXPECT_NO_THROW(buffer->update_render_runs({ { .vertex_count = 4 } }));
        EXPECT_EQ(buffer->get_render_processor(), nullptr);
    }

    // Chain render processors

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, ChainRenderProcessorsAreAddressedByIndexAndBoundsChecked, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render();

        buffer->add_chain_operator_rendering(RenderConfig { .target_window = window });

        EXPECT_NE(buffer->get_chain_render_processor(0), nullptr);
        EXPECT_NE(buffer->get_chain_render_processor(0), buffer->get_render_processor());
        EXPECT_EQ(buffer->get_chain_render_processor(1), nullptr);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, ChainRangeIndexZeroTargetsThePrimaryProcessorAndTheRestTargetChainEntries, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render(RenderConfig { .polygon_mode = PolygonMode::POINT, .triangulate = true });
        buffer->add_chain_operator_rendering(RenderConfig { .target_window = window, .triangulate = true });

        buffer->update_chain_render_range(
            0, 0, 8, std::nullopt,
            { { .topology = PrimitiveTopology::TRIANGLE_LIST, .vertex_offset = 0, .vertex_count = 8 } });
        buffer->update_chain_render_range(
            1, 8, 4, std::nullopt,
            { { .topology = PrimitiveTopology::LINE_LIST, .vertex_offset = 8, .vertex_count = 4 } });

        const auto& primary_runs = buffer->get_render_processor()->get_runs();
        ASSERT_EQ(primary_runs.size(), 1U);
        EXPECT_EQ(primary_runs[0].vertex_count, 8U);

        const auto& chain_runs = buffer->get_chain_render_processor(0)->get_runs();
        ASSERT_EQ(chain_runs.size(), 1U);
        EXPECT_EQ(chain_runs[0].vertex_offset, 8U);
        EXPECT_EQ(chain_runs[0].vertex_count, 4U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, ChainRangeOutOfBoundsAndBeforeRenderingAreInert, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));

        EXPECT_NO_THROW(buffer->update_chain_render_range(0, 0, 4, std::nullopt));
        EXPECT_NO_THROW(buffer->update_chain_render_range(3, 0, 4, std::nullopt));
    }

    std::shared_ptr<PointCloudNetwork> extent_cloud()
    {
        auto cloud = std::make_shared<PointCloudNetwork>();
        cloud->create_operator<Nodes::Network::FieldOperator>()->initialize(
            std::vector<Kakshya::PointVertex>(8, { .position = glm::vec3(0.0F), .size = 0.5F }));
        cloud->set_unit_extents(true);
        return cloud;
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, ACloudOfExtentsIsMilledAtItsOwnSizes, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(extent_cloud());

        render();

        EXPECT_EQ(buffer->get_render_config().unit_extents, std::optional<bool> { true });
        EXPECT_TRUE(buffer->get_render_config().triangulate);
        EXPECT_EQ(buffer->get_render_processor()->get_mill_spec().width_scale, 1.0F);
        EXPECT_EQ(buffer->get_render_processor()->get_mill_spec().point_scale, 1.0F);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, AConfigThatRefusesExtentsDrawsACloudAsBefore, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(extent_cloud());
        RenderConfig config;
        config.unit_extents = false;

        render(config);

        const Portal::Graphics::MillSpec plain;
        EXPECT_EQ(buffer->get_render_config().unit_extents, std::optional<bool> { false });
        EXPECT_EQ(buffer->get_render_processor()->get_mill_spec().width_scale, plain.width_scale);
        EXPECT_EQ(buffer->get_render_processor()->get_mill_spec().point_scale, plain.point_scale);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, AChainProcessorGivenExtentsIsMilledAtItsVerticesSizes, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render();
        RenderConfig config { .target_window = window };
        config.unit_extents = true;

        buffer->add_chain_operator_rendering(config);

        const auto chain = buffer->get_chain_render_processor(0);
        ASSERT_NE(chain, nullptr);
        EXPECT_EQ(chain->get_mill_spec().width_scale, 1.0F);
        EXPECT_EQ(chain->get_mill_spec().point_scale, 1.0F);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, AChainProcessorWithoutExtentsKeepsTheMillScales, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render();

        buffer->add_chain_operator_rendering(RenderConfig { .target_window = window, .triangulate = true });

        const Portal::Graphics::MillSpec plain;
        const auto chain = buffer->get_chain_render_processor(0);
        ASSERT_NE(chain, nullptr);
        EXPECT_EQ(chain->get_mill_spec().width_scale, plain.width_scale);
        EXPECT_EQ(chain->get_mill_spec().point_scale, plain.point_scale);
    }

    MAYAFLUX_TEST_WITH(TEST_F, NetworkBufferDeviceTest, AMilledPointChainStopsUsingTheVertexExtent, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        attach(physics_particles(16));
        render();

        buffer->add_chain_operator_rendering(
            RenderConfig { .target_window = window, .polygon_mode = PolygonMode::POINT, .triangulate = true });

        const auto chain = buffer->get_chain_render_processor(0);
        ASSERT_NE(chain, nullptr);
        EXPECT_FALSE(chain->get_mill_spec().use_vertex_extent);
    }

} // namespace
} // namespace MayaFlux::Test
