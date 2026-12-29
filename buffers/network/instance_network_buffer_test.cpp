#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/log_capture.hpp"


#include "../../support/layer_draw_support.hpp"
#include "../../support/native_window_test_support.hpp"
#include "../../support/scripted_window.hpp"
#include "../../support/vulkan_test_support.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include "MayaFlux/Buffers/BufferProcessingChain.hpp"
#include "MayaFlux/Buffers/Network/InstanceNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Root/RootGraphicsBuffer.hpp"
#include "MayaFlux/Buffers/Shaders/RenderProcessor.hpp"
#include "MayaFlux/Kakshya/NDData/MeshSkin.hpp"
#include "MayaFlux/Nodes/Graphics/GeometryLeafNode.hpp"
#include "MayaFlux/Nodes/Graphics/LineSegmentsNode.hpp"
#include "MayaFlux/Nodes/Graphics/MeshWriterNode.hpp"
#include "MayaFlux/Nodes/Graphics/PointCollectionNode.hpp"
#include "MayaFlux/Nexus/Pheme/FieldTargets.hpp"
#include "MayaFlux/Nodes/Network/InstanceNetwork.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"
#include "MayaFlux/Portal/Graphics/RenderFlow.hpp"
#include "MayaFlux/Portal/Graphics/ShaderFoundry.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/BufferService.hpp"
#include "MayaFlux/Registry/Service/DisplayService.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

using Buffers::InstanceNetworkBuffer;
using Buffers::ProcessingToken;
using Nodes::GpuSync::GeometryLeafNode;
using Nodes::GpuSync::MeshWriterNode;
using Nodes::Network::InstanceNetwork;

std::shared_ptr<GeometryLeafNode> point_template()
{
    Nodes::Vertex point {};
    point.position = { 0.0F, 0.0F, 0.0F };
    point.color = { 1.0F, 0.0F, 0.0F, 1.0F };
    auto node = std::make_shared<GeometryLeafNode>(std::vector<Nodes::Vertex> { point });
    node->set_primitive_topology(Portal::Graphics::PrimitiveTopology::POINT_LIST);
    node->compute_frame();
    return node;
}

std::shared_ptr<MeshWriterNode> indexed_quad_template()
{
    std::vector<Nodes::MeshVertex> vertices(4);
    vertices[0].position = { -0.2F, -0.2F, 0.0F };
    vertices[1].position = { 0.2F, -0.2F, 0.0F };
    vertices[2].position = { 0.2F, 0.2F, 0.0F };
    vertices[3].position = { -0.2F, 0.2F, 0.0F };
    const std::vector<uint32_t> indices { 0, 1, 2, 0, 2, 3 };
    auto node = std::make_shared<MeshWriterNode>(vertices.size());
    node->set_mesh(vertices, indices);
    node->compute_frame();
    return node;
}

/** A quad whose node holds its mesh and has not computed it yet. */
std::shared_ptr<MeshWriterNode> uncomputed_quad_template()
{
    const auto computed = indexed_quad_template();
    auto node = std::make_shared<MeshWriterNode>(64);
    node->set_mesh(computed->get_mesh_vertices(), std::vector<uint32_t> { 0, 1, 2, 0, 2, 3 });
    return node;
}

void* vulkan_handle(vk::Buffer buffer)
{
    return static_cast<void*>(static_cast<VkBuffer>(buffer));
}

class InstanceNetworkBufferDeviceTest : public VulkanDeviceTest {
protected:
    static void SetUpTestSuite()
    {
        VulkanDeviceTest::SetUpTestSuite();
        if (!vulkan_unavailable_reason().empty())
            return;
        auto borrowed = std::shared_ptr<Core::VulkanBackend>(&backend(), [](Core::VulkanBackend*) { });
        auto& foundry = Portal::Graphics::get_shader_foundry();
        foundry.shutdown();
        s_foundry_ready = foundry.initialize(borrowed);
    }

    static void TearDownTestSuite()
    {
        if (s_foundry_ready)
            Portal::Graphics::get_shader_foundry().shutdown();
        s_foundry_ready = false;
        VulkanDeviceTest::TearDownTestSuite();
    }

    void SetUp() override
    {
        VulkanDeviceTest::SetUp();
        if (IsSkipped())
            return;
        ASSERT_TRUE(s_foundry_ready);
        service = Registry::BackendRegistry::instance()
                      .get_service<Registry::Service::BufferService>();
        ASSERT_NE(service, nullptr);
    }

    void TearDown() override
    {
        if (buffer) {
            if (auto render = buffer->get_render_processor()) {
                if (auto chain = buffer->get_processing_chain())
                    chain->remove_processor_anywhere(render, buffer);
            }
            buffer->set_default_processor(nullptr);
            if (buffer->is_initialized() && service)
                service->destroy_buffer(buffer);
        }
        buffer.reset();
        network.reset();
        window.reset();
    }

    void attach(std::shared_ptr<InstanceNetwork> value)
    {
        network = std::move(value);
        buffer = std::make_shared<InstanceNetworkBuffer>(network);
        service->initialize_buffer(buffer);
        ASSERT_TRUE(buffer->is_initialized());
        buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
        ASSERT_NE(buffer->get_ssbo_processor(), nullptr);
        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->setup_rendering(InstanceNetworkBuffer::RenderConfig {
            .target_window = window, .triangulate = true });
        buffer->process_default();
    }

    std::vector<uint8_t> read_raw_buffer(vk::Buffer source, size_t byte_count)
    {
        RawVulkanBuffer destination(
            backend(), byte_count, vk::BufferUsageFlagBits::eTransferDst, true);
        service->copy_buffer(
            vulkan_handle(source), vulkan_handle(destination.buffer()), byte_count, 0, 0);
        const auto* data = static_cast<const uint8_t*>(destination.mapped());
        return { data, data + byte_count };
    }

    static inline bool s_foundry_ready {};
    Registry::Service::BufferService* service {};
    std::shared_ptr<InstanceNetwork> network;
    std::shared_ptr<InstanceNetworkBuffer> buffer;
    std::shared_ptr<ScriptedWindow> window;
};

TEST_F(InstanceNetworkBufferDeviceTest, ProcessorUploadsEachTransformAndSetsTheInstanceCount)
{
    auto net = std::make_shared<InstanceNetwork>();
    auto shape = point_template();
    net->add_slot("left", shape);
    net->add_slot("right", shape);
    net->get_slot(0).transform[3] = glm::vec4(-0.5F, 0.0F, 0.0F, 1.0F);
    net->get_slot(1).transform[3] = glm::vec4(0.5F, 0.0F, 0.0F, 1.0F);
    attach(net);

    const auto render = buffer->get_render_processor();
    ASSERT_NE(render, nullptr);
    EXPECT_EQ(render->get_instance_count(), 2U);
    EXPECT_EQ(render->get_config().shader_path, "instance_point.vert.spv");

    const auto transform_ssbo = buffer->get_ssbo_processor()->get_transform_ssbo();
    ASSERT_NE(transform_ssbo, nullptr);
    const auto actual = read_raw_buffer(transform_ssbo->get_buffer(), 2 * sizeof(glm::mat4));
    const std::array<glm::mat4, 2> expected {
        net->get_slot(0).transform, net->get_slot(1).transform
    };
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size()), 0);

    net->get_slot(1).transform[3] = glm::vec4(0.25F, 0.5F, 0.0F, 1.0F);
    net->get_slot(1).dirty = true;
    buffer->process_default();

    const auto updated = read_raw_buffer(transform_ssbo->get_buffer(), 2 * sizeof(glm::mat4));
    const std::array<glm::mat4, 2> expected_updated {
        net->get_slot(0).transform, net->get_slot(1).transform
    };
    EXPECT_EQ(std::memcmp(updated.data(), expected_updated.data(), updated.size()), 0);
    EXPECT_EQ(render->get_instance_count(), 2U);
}

TEST_F(InstanceNetworkBufferDeviceTest, ACycleBeforeRenderingIsSetUpDoesNotLoseTheInstanceCount)
{
    network = std::make_shared<InstanceNetwork>();
    const auto shape = point_template();
    for (int i = 0; i < 5; ++i)
        network->add_slot("", shape);

    buffer = std::make_shared<InstanceNetworkBuffer>(network);
    service->initialize_buffer(buffer);
    buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
    buffer->process_default();
    ASSERT_TRUE(std::ranges::none_of(network->slots(), [](const auto& slot) { return slot.dirty; }));

    window = std::make_shared<ScriptedWindow>(320, 240);
    buffer->setup_rendering(InstanceNetworkBuffer::RenderConfig {
        .target_window = window, .triangulate = true });
    EXPECT_EQ(buffer->get_render_processor()->get_instance_count(), 5U);
    buffer->process_default();
    EXPECT_EQ(buffer->get_render_processor()->get_instance_count(), 5U);

    network->add_slot("late", shape);
    buffer->process_default();
    EXPECT_EQ(buffer->get_render_processor()->get_instance_count(), 6U);
}

TEST_F(InstanceNetworkBufferDeviceTest, AStillTemplateIsNotUploadedAgain)
{
    auto net = std::make_shared<InstanceNetwork>();
    const auto shape = indexed_quad_template();
    net->add_slot("left", shape);
    net->add_slot("right", shape);
    attach(net);
    std::ignore = buffer->take_content_dirty();

    net->process_batch(1);
    buffer->process_default();
    EXPECT_FALSE(buffer->take_content_dirty());

    auto vertices = shape->get_mesh_vertices();
    vertices[2].position.x = 0.75F;
    shape->set_mesh_vertices(vertices);
    net->process_batch(1);
    buffer->process_default();
    EXPECT_TRUE(buffer->take_content_dirty());

    const size_t bytes = vertices.size() * sizeof(Nodes::MeshVertex);
    const auto uploaded = read_raw_buffer(buffer->get_buffer(), bytes);
    EXPECT_EQ(std::memcmp(uploaded.data(), vertices.data(), bytes), 0);
}

TEST_F(InstanceNetworkBufferDeviceTest, NetworksSharingATemplateEachFollowItsChanges)
{
    const auto shape = indexed_quad_template();
    const auto network_of = [&shape] {
        auto net = std::make_shared<InstanceNetwork>();
        net->add_slot("only", shape);
        return net;
    };
    attach(network_of());
    const auto first = buffer;
    const auto first_render = buffer->get_render_processor();
    const auto first_window = window;
    attach(network_of());
    const auto second = buffer;

    const std::vector<uint32_t> turned { 2, 1, 0, 3, 2, 0 };
    auto vertices = shape->get_mesh_vertices();
    vertices[0].position.y = -0.9F;
    shape->set_mesh(vertices, turned);
    shape->compute_frame();

    const size_t bytes = vertices.size() * sizeof(Nodes::MeshVertex);
    for (const auto& shown : { first, second }) {
        shown->process_default();
        const auto uploaded = read_raw_buffer(shown->get_buffer(), bytes);
        EXPECT_EQ(std::memcmp(uploaded.data(), vertices.data(), bytes), 0);
        const auto indices = read_raw_buffer(shown->get_index_buffer(), turned.size() * sizeof(uint32_t));
        EXPECT_EQ(std::memcmp(indices.data(), turned.data(), indices.size()), 0);
    }

    first->get_processing_chain()->remove_processor_anywhere(first_render, first);
    first->set_default_processor(nullptr);
    service->destroy_buffer(first);
}

/** A node that writes its record in place and says no more than that it is dirty. */
class InPlaceNode : public GeometryLeafNode {
public:
    using GeometryLeafNode::GeometryLeafNode;

    void move_to(float x)
    {
        std::memcpy(m_vertex_buffer.data() + offsetof(Nodes::Vertex, position), &x, sizeof(x));
        m_vertex_data_dirty = true;
    }
};

TEST_F(InstanceNetworkBufferDeviceTest, ATemplateWrittenInPlaceIsUploaded)
{
    auto shape = std::make_shared<InPlaceNode>(std::vector<Nodes::Vertex> { Nodes::Vertex {} });
    shape->set_primitive_topology(Portal::Graphics::PrimitiveTopology::POINT_LIST);
    shape->compute_frame();
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("only", shape);
    attach(net);

    for (const float x : { 0.5F, -0.25F, 0.5F }) {
        shape->move_to(x);
        buffer->process_default();
        const auto uploaded = read_raw_buffer(buffer->get_buffer(), sizeof(Nodes::Vertex));
        EXPECT_EQ(std::memcmp(uploaded.data(), shape->get_vertex_data().data(), uploaded.size()), 0) << x;
    }
}

TEST_F(InstanceNetworkBufferDeviceTest, ATemplateMayGrowShrinkAndComeBack)
{
    const auto quads = [](uint32_t count, float shift) {
        std::pair<std::vector<Nodes::MeshVertex>, std::vector<uint32_t>> out;
        for (uint32_t q = 0; q < count; ++q) {
            for (const auto corner : { glm::vec2(0, 0), glm::vec2(1, 0), glm::vec2(1, 1), glm::vec2(0, 1) }) {
                Nodes::MeshVertex vertex {};
                vertex.position = { corner.x + shift, corner.y + static_cast<float>(q), 0.0F };
                out.first.push_back(vertex);
            }
            for (const uint32_t i : { 0U, 1U, 2U, 0U, 2U, 3U })
                out.second.push_back(q * 4 + i);
        }
        return out;
    };

    const auto shape = indexed_quad_template();
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("only", shape);
    attach(net);

    for (const auto& [count, shift] : { std::pair { 40U, 0.0F }, std::pair { 1U, 2.0F }, std::pair { 40U, 0.0F }, std::pair { 40U, 1.0F } }) {
        SCOPED_TRACE(count);
        const auto [vertices, indices] = quads(count, shift);
        shape->clear_mesh();
        net->process_batch(1);
        buffer->process_default();
        shape->set_mesh(vertices, indices);
        net->process_batch(1);
        buffer->process_default();

        const auto records = read_raw_buffer(buffer->get_buffer(), vertices.size() * sizeof(Nodes::MeshVertex));
        EXPECT_EQ(std::memcmp(records.data(), vertices.data(), records.size()), 0);
        ASSERT_EQ(buffer->get_index_buffer_size(), indices.size() * sizeof(uint32_t));
        const auto drawn = read_raw_buffer(buffer->get_index_buffer(), buffer->get_index_buffer_size());
        EXPECT_EQ(std::memcmp(drawn.data(), indices.data(), drawn.size()), 0);
    }
}

TEST_F(InstanceNetworkBufferDeviceTest, AProcessorAttachedAgainFillsItsNewIndexBuffer)
{
    const auto shape = indexed_quad_template();
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("only", shape);
    attach(net);

    const auto processor = buffer->get_ssbo_processor();
    buffer->set_default_processor(nullptr);
    buffer->set_default_processor(processor);
    buffer->process_default();

    const auto expected = shape->get_index_data();
    ASSERT_EQ(buffer->get_index_buffer_size(), expected.size_bytes());
    const auto actual = read_raw_buffer(buffer->get_index_buffer(), expected.size_bytes());
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size()), 0);
}

TEST_F(InstanceNetworkBufferDeviceTest, ProcessorUploadsEachSlotsPayloadAndRewritesItWhenDirty)
{
    auto net = std::make_shared<InstanceNetwork>();
    auto shape = point_template();
    net->add_slot("left", shape);
    net->add_slot("right", shape);
    net->get_slot(0).tint = glm::vec3(1.0F, 0.5F, 0.25F);
    net->get_slot(0).scalar = 2.0F;
    net->get_slot(1).texture = 3U;
    attach(net);

    const auto payload_ssbo = buffer->get_ssbo_processor()->get_payload_ssbo();
    ASSERT_NE(payload_ssbo, nullptr);

    const auto read_payload = [&]() {
        std::array<Buffers::InstancePayload, 2> payload;
        const auto bytes = read_raw_buffer(payload_ssbo->get_buffer(), sizeof(payload));
        std::memcpy(payload.data(), bytes.data(), bytes.size());
        return payload;
    };

    auto payload = read_payload();
    EXPECT_EQ(payload[0].tint, glm::vec3(1.0F, 0.5F, 0.25F));
    EXPECT_EQ(payload[0].scalar, 2.0F);
    EXPECT_EQ(payload[0].texture, 0U);
    EXPECT_EQ(payload[1].tint, glm::vec3(1.0F));
    EXPECT_EQ(payload[1].scalar, 1.0F);
    EXPECT_EQ(payload[1].texture, 3U);

    net->get_slot(1).tint = glm::vec3(0.0F, 1.0F, 0.0F);
    net->get_slot(1).scalar = 4.0F;
    net->get_slot(1).dirty = true;
    buffer->process_default();

    payload = read_payload();
    EXPECT_EQ(payload[1].tint, glm::vec3(0.0F, 1.0F, 0.0F));
    EXPECT_EQ(payload[1].scalar, 4.0F);
    EXPECT_EQ(payload[0].scalar, 2.0F);
}

TEST_F(InstanceNetworkBufferDeviceTest, TheRenderPipelineDeclaresThePayloadBinding)
{
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("only", point_template());
    attach(net);

    const auto render = buffer->get_render_processor();
    ASSERT_NE(render, nullptr);
    const auto& bindings = render->get_config().bindings;
    const auto payload = bindings.find("instancePayload");
    ASSERT_NE(payload, bindings.end());
    EXPECT_EQ(payload->second.set, 0U);
    EXPECT_EQ(payload->second.binding, 8U);
    EXPECT_EQ(payload->second.type, vk::DescriptorType::eStorageBuffer);
}

TEST_F(InstanceNetworkBufferDeviceTest, InstanceTexturesBecomeATextureArrayAheadOfAnyAdditionalTexture)
{
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("left", indexed_quad_template());
    network = net;
    buffer = std::make_shared<InstanceNetworkBuffer>(network);
    service->initialize_buffer(buffer);
    ASSERT_TRUE(buffer->is_initialized());
    buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
    buffer->bind_instance_textures({ nullptr, nullptr, nullptr });
    ASSERT_TRUE(buffer->has_instance_textures());
    window = std::make_shared<ScriptedWindow>(320, 240);
    buffer->setup_rendering(InstanceNetworkBuffer::RenderConfig {
        .target_window = window,
        .additional_textures = { { .name = "extra", .image = nullptr } } });

    const auto render = buffer->get_render_processor();
    ASSERT_NE(render, nullptr);
    const auto& bindings = render->get_config().bindings;
    const auto array = bindings.find("diffuseTex");
    ASSERT_NE(array, bindings.end());
    EXPECT_EQ(array->second.binding, 2U);
    EXPECT_EQ(array->second.count, 3U);
    const auto extra = bindings.find("extra");
    ASSERT_NE(extra, bindings.end());
    EXPECT_EQ(extra->second.binding, 5U);
}

TEST_F(InstanceNetworkBufferDeviceTest, InstanceTexturesAreIgnoredForAPointTemplate)
{
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("only", point_template());
    network = net;
    buffer = std::make_shared<InstanceNetworkBuffer>(network);
    service->initialize_buffer(buffer);
    ASSERT_TRUE(buffer->is_initialized());
    buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
    buffer->bind_instance_textures({ nullptr });
    window = std::make_shared<ScriptedWindow>(320, 240);
    buffer->setup_rendering(InstanceNetworkBuffer::RenderConfig { .target_window = window });

    const auto render = buffer->get_render_processor();
    ASSERT_NE(render, nullptr);
    EXPECT_EQ(render->get_config().bindings.find("diffuseTex"), render->get_config().bindings.end());
}

TEST_F(InstanceNetworkBufferDeviceTest, IndexedTemplateKeepsItsIndexStreamForInstancedMilling)
{
    auto net = std::make_shared<InstanceNetwork>();
    auto shape = indexed_quad_template();
    net->add_slot("left", shape);
    net->add_slot("right", shape);
    attach(net);

    const auto render = buffer->get_render_processor();
    ASSERT_NE(render, nullptr);
    EXPECT_TRUE(render->is_triangulate());
    EXPECT_EQ(render->get_config().shader_path, "instance.vert.spv");
    ASSERT_TRUE(buffer->has_index_buffer());
    EXPECT_EQ(buffer->get_index_buffer_size(), 6U * sizeof(uint32_t));

    const auto actual = read_raw_buffer(buffer->get_index_buffer(), 6U * sizeof(uint32_t));
    const std::array<uint32_t, 6> expected { 0, 1, 2, 0, 2, 3 };
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size()), 0);
}

TEST_F(InstanceNetworkBufferDeviceTest, TriangulatedRenderingEnablesBillboardInstances)
{
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("only", point_template());
    attach(net);

    const auto render = buffer->get_render_processor();
    ASSERT_NE(render, nullptr);
    EXPECT_TRUE(render->is_triangulate());
    EXPECT_TRUE(render->get_mill_spec().billboard_instances);
}

TEST_F(InstanceNetworkBufferDeviceTest, NativeRenderingLeavesBillboardInstancesOff)
{
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("only", point_template());
    network = net;
    buffer = std::make_shared<InstanceNetworkBuffer>(network);
    service->initialize_buffer(buffer);
    ASSERT_TRUE(buffer->is_initialized());
    buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
    window = std::make_shared<ScriptedWindow>(320, 240);
    buffer->setup_rendering(InstanceNetworkBuffer::RenderConfig { .target_window = window });

    const auto render = buffer->get_render_processor();
    ASSERT_NE(render, nullptr);
    if (render->is_triangulate())
        GTEST_SKIP() << "device cannot draw this topology natively";
    EXPECT_FALSE(render->get_mill_spec().billboard_instances);
}

TEST_F(InstanceNetworkBufferDeviceTest, NonIndexedTemplateUploadsNoIndexStream)
{
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("only", point_template());
    attach(net);

    EXPECT_FALSE(buffer->has_index_buffer());
    EXPECT_EQ(buffer->get_index_buffer_size(), 0U);
}

TEST_F(InstanceNetworkBufferDeviceTest, ATemplateWithoutIndicesIsDrawnWithTheCountItHasNow)
{
    const auto shape = point_template();
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("only", shape);
    attach(net);
    ASSERT_TRUE(buffer->get_vertex_layout().has_value());
    const auto stride = buffer->get_vertex_layout()->stride_bytes;

    for (const uint32_t count : { 5U, 2U, 300U, 1U }) {
        shape->set_geometry(std::vector<Nodes::Vertex>(count));
        shape->compute_frame();
        buffer->process_default();

        EXPECT_EQ(buffer->get_vertex_layout()->vertex_count, count);
        EXPECT_EQ(buffer->get_vertex_layout()->stride_bytes, stride);
        EXPECT_FALSE(buffer->has_index_buffer());
    }
}

TEST_F(InstanceNetworkBufferDeviceTest, ATemplateThatHasNotComputedIsNotReadAsItsPreallocatedBlock)
{
    const auto shape = uncomputed_quad_template();
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("only", shape);
    attach(net);

    const auto layout = buffer->get_vertex_layout();
    ASSERT_TRUE(layout.has_value());
    EXPECT_EQ(layout->vertex_count, 4U);

    const size_t bytes = 4 * sizeof(Nodes::MeshVertex);
    const auto uploaded = read_raw_buffer(buffer->get_buffer(), bytes);
    EXPECT_EQ(std::memcmp(uploaded.data(), shape->get_mesh_vertices().data(), bytes), 0);
}

TEST_F(InstanceNetworkBufferDeviceTest, ATemplateWithNoMeshYetStillGetsItsLayoutAtSetup)
{
    auto net = std::make_shared<InstanceNetwork>();
    net->add_slot("only", std::make_shared<MeshWriterNode>(8));
    attach(net);

    EXPECT_TRUE(buffer->get_vertex_layout().has_value());
}

class InstanceNetworkLayerTest : public InstanceNetworkBufferDeviceTest {
protected:
    void SetUp() override
    {
        InstanceNetworkBufferDeviceTest::SetUp();
        if (IsSkipped())
            return;
        LayerDraw::start_drawing(backend());
        table = LayerDraw::red_green_none();
        ASSERT_NE(table, nullptr);
    }

    void TearDown() override
    {
        root.reset();
        InstanceNetworkBufferDeviceTest::TearDown();
        table.reset();
        target.reset();
        LayerDraw::stop_drawing();
    }

    /** Two instances of a white square, left showing entry 1 and right entry 0. */
    void make_pair(const std::shared_ptr<Nodes::GpuSync::GeometryWriterNode>& shape = indexed_quad_template(),
        const std::shared_ptr<const Kakshya::MeshSkin>& skin = nullptr)
    {
        network = std::make_shared<InstanceNetwork>();
        network->add_slot("left", shape);
        network->add_slot("right", shape);
        network->get_slot(0).transform[3] = glm::vec4(-0.5F, 0.0F, 0.0F, 1.0F);
        network->get_slot(1).transform[3] = glm::vec4(0.5F, 0.0F, 0.0F, 1.0F);
        network->get_slot(0).texture = 1U;
        network->get_slot(1).texture = 0U;
        for (uint32_t slot = 0; skin && slot < 2; ++slot) {
            network->get_slot(slot).skin = skin;
            network->get_slot(slot).palette.assign(skin->joint_count(), glm::mat4(1.0F));
        }

        buffer = std::make_shared<InstanceNetworkBuffer>(network);
        service->initialize_buffer(buffer);
        ASSERT_TRUE(buffer->is_initialized());
        buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
    }

    void set_up_rendering(const std::string& fragment = {})
    {
        target = LayerDraw::square_target();
        InstanceNetworkBuffer::RenderConfig config;
        config.target_images = { target };
        config.fragment_shader = fragment;
        buffer->setup_rendering(config);
    }

    std::vector<uint8_t> draw()
    {
        if (!root) {
            root = std::make_shared<Buffers::RootGraphicsBuffer>();
            root->initialize();
            root->add_child_buffer(buffer);
        }
        return LayerDraw::draw_cycle(root, target);
    }

    static std::array<uint8_t, 4> left_of(const std::vector<uint8_t>& pixels)
    {
        return LayerDraw::texel_at(pixels, LayerDraw::k_extent / 4, LayerDraw::k_extent / 2);
    }

    static std::array<uint8_t, 4> right_of(const std::vector<uint8_t>& pixels)
    {
        return LayerDraw::texel_at(pixels, 3 * LayerDraw::k_extent / 4, LayerDraw::k_extent / 2);
    }

    std::shared_ptr<Buffers::LayerTable> table;
    std::shared_ptr<Portal::Graphics::ImageTarget> target;
    std::shared_ptr<Buffers::RootGraphicsBuffer> root;
};

class InstanceNetworkLayerShaderTest
    : public InstanceNetworkLayerTest,
      public ::testing::WithParamInterface<std::pair<const char*, const char*>> { };

TEST_P(InstanceNetworkLayerShaderTest, ATableReplacesTheBuiltInShaderWithItsLayeredOne)
{
    const auto [named, used] = GetParam();
    make_pair();
    buffer->set_layer_table(table);

    set_up_rendering(named);

    EXPECT_EQ(buffer->get_render_config().fragment_shader, used);
}

INSTANTIATE_TEST_SUITE_P(NamedFragments, InstanceNetworkLayerShaderTest,
    ::testing::Values(
        std::pair { "", "instance_layered.frag.spv" },
        std::pair { "triangle.frag.spv", "instance_layered.frag.spv" },
        std::pair { "instance_textured.frag.spv", "instance_layered.frag.spv" },
        std::pair { "instance_lit.frag.spv", "instance_layered_lit.frag.spv" },
        std::pair { "instance_textured_lit.frag.spv", "instance_layered_lit.frag.spv" },
        std::pair { "point.frag.spv", "point.frag.spv" }));

TEST_F(InstanceNetworkLayerTest, ATableDeclaresItsBindingsInPlaceOfInstanceTextures)
{
    make_pair();
    buffer->bind_instance_textures({ LayerDraw::texel_image({ 9, 9, 9, 255 }) });
    buffer->set_layer_table(table);

    set_up_rendering();

    EXPECT_EQ(buffer->get_layer_table(), table);
    const auto& config = buffer->get_render_processor()->get_config();
    LayerDraw::expect_table_declared(config, *table);
    EXPECT_FALSE(config.bindings.contains("diffuseTex"));
}

TEST_F(InstanceNetworkLayerTest, APointTemplateDrawsFromTheTable)
{
    make_pair(point_template());
    buffer->set_layer_table(table);

    set_up_rendering();

    const auto& config = buffer->get_render_processor()->get_config();
    EXPECT_EQ(config.shader_path, "instance_point_line_layered.vert.spv");
    LayerDraw::expect_table_declared(config, *table);
}

TEST_F(InstanceNetworkLayerTest, ATableGivenAfterRenderingIsSetUpIsNotTaken)
{
    make_pair();
    set_up_rendering();

    buffer->set_layer_table(table);

    EXPECT_EQ(buffer->get_layer_table(), nullptr);
    EXPECT_FALSE(LayerDraw::reads_records_of(buffer->get_render_processor()->get_config(), *table));
}

TEST_F(InstanceNetworkLayerTest, EachInstanceDrawsTheImageOfItsTextureEntry)
{
    make_pair();
    buffer->set_layer_table(table);
    set_up_rendering();

    const auto pixels = draw();

    EXPECT_EQ(left_of(pixels), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
    EXPECT_EQ(right_of(pixels), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
}

TEST_F(InstanceNetworkLayerTest, EveryInstanceIsDrawnWhenACycleRanBeforeRenderingWasSetUp)
{
    make_pair();
    buffer->process_default();
    buffer->process_default();
    buffer->set_layer_table(table);
    set_up_rendering();

    const auto pixels = draw();

    EXPECT_EQ(left_of(pixels), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
    EXPECT_EQ(right_of(pixels), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
}

TEST_F(InstanceNetworkLayerTest, AStillTemplateKeepsDrawingAndAChangedOneIsRedrawn)
{
    const auto shape = indexed_quad_template();
    make_pair(shape);
    buffer->set_layer_table(table);
    set_up_rendering();

    const auto first = draw();
    std::ignore = draw();
    EXPECT_EQ(draw(), first);

    auto vertices = shape->get_mesh_vertices();
    for (auto& vertex : vertices)
        vertex.position.y += 0.7F;
    shape->set_mesh_vertices(vertices);
    network->process_batch(1);
    const auto moved = draw();

    EXPECT_EQ(left_of(moved)[1], 0U);
    EXPECT_EQ(right_of(moved)[0], 0U);
}

TEST_F(InstanceNetworkLayerTest, ADirtySlotDrawsItsNewEntryOnTheNextCycle)
{
    make_pair();
    buffer->set_layer_table(table);
    set_up_rendering();
    std::ignore = draw();

    network->get_slot(0).texture = 0U;
    network->get_slot(0).dirty = true;
    const auto pixels = draw();

    EXPECT_EQ(left_of(pixels), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
}

TEST_F(InstanceNetworkLayerTest, TheTintMultipliesTheImageAndColorsAnEntryWithoutOne)
{
    make_pair();
    network->get_slot(0).tint = { 1.0F, 0.5F, 1.0F };
    network->get_slot(1).tint = { 0.0F, 0.0F, 1.0F };
    network->get_slot(1).texture = 2U;
    buffer->set_layer_table(table);
    set_up_rendering();

    const auto pixels = draw();

    EXPECT_EQ(left_of(pixels)[0], 0U);
    EXPECT_NEAR(left_of(pixels)[1], 128, 1);
    EXPECT_EQ(right_of(pixels), (std::array<uint8_t, 4> { 0, 0, 255, 255 }));
}

/** Whether the draw is milled. */
TEST_F(InstanceNetworkLayerTest, ASkinFitsATemplateThatHadNotComputedAtSetup)
{
    Kakshya::MeshSkin skin;
    skin.inverse_bind.assign(1, glm::mat4(1.0F));
    const std::vector<std::pair<uint32_t, float>> influences { { 0U, 1.0F } };
    for (int v = 0; v < 4; ++v) {
        skin.add_vertex(influences);
    }

    LogCapture::install();
    LogCapture::clear();
    make_pair(uncomputed_quad_template(), std::make_shared<const Kakshya::MeshSkin>(std::move(skin)));
    EXPECT_FALSE(LogCapture::contains("the skin does not cover"));

    network->get_slot(0).palette.front() = glm::translate(glm::mat4(1.0F), glm::vec3(0.0F, 0.6F, 0.0F));
    network->process_batch(1);
    buffer->set_layer_table(table);
    set_up_rendering();
    const auto pixels = draw();

    EXPECT_EQ(left_of(pixels)[1], 0U);
    EXPECT_EQ(right_of(pixels), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
}

class InstanceNetworkSkinTest
    : public InstanceNetworkLayerTest,
      public ::testing::WithParamInterface<bool> {
protected:
    void SetUp() override
    {
        InstanceNetworkLayerTest::SetUp();
        if (IsSkipped())
            return;
        Portal::Graphics::get_compute_press().shutdown();
        ASSERT_TRUE(Portal::Graphics::get_compute_press().initialize());
    }

    void TearDown() override
    {
        InstanceNetworkLayerTest::TearDown();
        Portal::Graphics::get_compute_press().shutdown();
    }

    /** The two squares, every vertex following the joints by equal weights. */
    void make_skinned_pair(size_t joints, Kakshya::MeshSkinBlend blend = Kakshya::MeshSkinBlend::Linear,
        float dual_share = 0.0F)
    {
        Kakshya::MeshSkin skin;
        skin.inverse_bind.assign(joints, glm::mat4(1.0F));
        skin.blend = blend;
        std::vector<std::pair<uint32_t, float>> influences;
        for (uint32_t joint = 0; joint < joints; ++joint) {
            influences.emplace_back(joint, 1.0F / static_cast<float>(joints));
        }
        for (int v = 0; v < 4; ++v) {
            skin.add_vertex(influences);
        }
        if (blend == Kakshya::MeshSkinBlend::Mixed) {
            skin.dual_shares.assign(4, dual_share);
        }
        make_pair(indexed_quad_template(), std::make_shared<const Kakshya::MeshSkin>(std::move(skin)));
    }

    std::vector<uint8_t> draw_skinned()
    {
        target = LayerDraw::square_target();
        InstanceNetworkBuffer::RenderConfig config;
        config.target_images = { target };
        config.triangulate = GetParam();
        buffer->set_layer_table(table);
        buffer->setup_rendering(config);
        return draw();
    }

    static std::array<uint8_t, 4> beside_left(const std::vector<uint8_t>& pixels)
    {
        return LayerDraw::texel_at(pixels, LayerDraw::k_extent / 4 + 4, LayerDraw::k_extent / 2);
    }

    const glm::mat4 turn = glm::rotate(glm::mat4(1.0F), glm::radians(150.0F), glm::vec3(0.0F, 0.0F, 1.0F));
};

TEST_P(InstanceNetworkSkinTest, EveryInfluenceMovesAnInstanceByItsOwnPalette)
{
    constexpr size_t k_joints = 6;
    make_skinned_pair(k_joints);
    network->get_slot(0).palette.back() = glm::translate(glm::mat4(1.0F), glm::vec3(0.0F, 0.6F * k_joints, 0.0F));

    const auto pixels = draw_skinned();

    EXPECT_EQ(left_of(pixels)[1], 0U);
    EXPECT_EQ(LayerDraw::texel_at(pixels, LayerDraw::k_extent / 4, LayerDraw::k_extent / 5),
        (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
    EXPECT_EQ(right_of(pixels), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
}

TEST_P(InstanceNetworkSkinTest, SummedMatricesShrinkATwist)
{
    make_skinned_pair(2);
    network->get_slot(0).palette[1] = turn;

    const auto pixels = draw_skinned();

    EXPECT_EQ(left_of(pixels)[1], 255U);
    EXPECT_EQ(beside_left(pixels)[1], 0U);
}

TEST_P(InstanceNetworkSkinTest, DualQuaternionsKeepTheSizeOfATwist)
{
    make_skinned_pair(2, Kakshya::MeshSkinBlend::DualQuaternion);
    network->get_slot(0).palette[1] = turn;

    const auto pixels = draw_skinned();

    EXPECT_EQ(beside_left(pixels)[1], 255U);
}

TEST_P(InstanceNetworkSkinTest, AMixedSkinWithNoShareShrinksATwistAsSummedMatricesDo)
{
    make_skinned_pair(2, Kakshya::MeshSkinBlend::Mixed, 0.0F);
    network->get_slot(0).palette[1] = turn;

    const auto pixels = draw_skinned();

    EXPECT_EQ(left_of(pixels)[1], 255U);
    EXPECT_EQ(beside_left(pixels)[1], 0U);
    EXPECT_EQ(right_of(pixels), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
}

TEST_P(InstanceNetworkSkinTest, AMixedSkinOfFullShareKeepsTheSizeOfATwist)
{
    make_skinned_pair(2, Kakshya::MeshSkinBlend::Mixed, 1.0F);
    network->get_slot(0).palette[1] = turn;

    const auto pixels = draw_skinned();

    EXPECT_EQ(beside_left(pixels)[1], 255U);
    EXPECT_EQ(right_of(pixels), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
}

INSTANTIATE_TEST_SUITE_P(Milling, InstanceNetworkSkinTest, ::testing::Bool());

class InstanceNetworkUvSetTest
    : public InstanceNetworkLayerTest,
      public ::testing::WithParamInterface<bool> {
protected:
    void SetUp() override
    {
        InstanceNetworkLayerTest::SetUp();
        if (IsSkipped())
            return;
        Portal::Graphics::get_compute_press().shutdown();
        ASSERT_TRUE(Portal::Graphics::get_compute_press().initialize());
    }

    void TearDown() override
    {
        InstanceNetworkLayerTest::TearDown();
        Portal::Graphics::get_compute_press().shutdown();
    }
};

TEST_P(InstanceNetworkUvSetTest, EveryInstanceReadsAMapThroughTheSetsOfTheTemplate)
{
    make_pair();
    table = LayerDraw::red_green_through_set(3);
    ASSERT_NE(table, nullptr);
    network->get_slot(0).texture = 0U;
    network->get_slot(0).vertex_sets = LayerDraw::green_third_set(4);
    buffer->set_layer_table(table);
    target = LayerDraw::square_target();
    InstanceNetworkBuffer::RenderConfig config;
    config.target_images = { target };
    config.triangulate = GetParam();
    buffer->setup_rendering(config);

    const auto pixels = draw();

    EXPECT_EQ(left_of(pixels), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
    EXPECT_EQ(right_of(pixels), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
}

INSTANTIATE_TEST_SUITE_P(Milling, InstanceNetworkUvSetTest, ::testing::Bool());

TEST_F(InstanceNetworkLayerTest, TheLitLayeredShaderLightsTheImageOfTheEntry)
{
    make_pair();
    buffer->set_layer_table(table);
    set_up_rendering("instance_lit.frag.spv");
    Nexus::InfluenceBlock influence;
    influence.position = { 0.5F, 0.0F, 0.5F };
    influence.color = { 1.0F, 1.0F, 1.0F };
    influence.radius = 5.0F;
    Nexus::bind_influence_block(buffer->get_render_processor())(influence);

    const auto right = right_of(draw());

    EXPECT_GT(right[0], 120U);
    EXPECT_GT(right[0], right[1] + 60);
}

/** Two instances of a black surface that gives off green, one at a scalar of zero. */
class InstanceNetworkSurfaceGlowTest
    : public InstanceNetworkLayerTest,
      public ::testing::WithParamInterface<std::pair<const char*, bool>> { };

TEST_P(InstanceNetworkSurfaceGlowTest, EmissionFollowsTheInstanceScalarUnlessUnlit)
{
    const auto [fragment, unlit] = GetParam();
    auto values = LayerDraw::surface_values();
    values[0] = { 0.0F, 0.0F, 0.0F, 1.0F };
    values[1] = { 0.0F, 0.5F, 0.0F, 0.5F };
    values[2] = { 0.0F, 1.0F, 0.0F, 0.0F };
    values[15] = { 1.0F, 1.0F, unlit ? 1.0F : 0.0F, 0.0F };
    make_pair();
    table = Buffers::LayerTable::create({ { LayerDraw::surface_images(), values } });
    ASSERT_NE(table, nullptr);
    network->get_slot(0).texture = 0U;
    network->get_slot(0).scalar = 0.0F;
    network->get_slot(1).scalar = 1.0F;
    buffer->set_layer_table(table);
    set_up_rendering(fragment);
    if (!std::string_view(fragment).empty()) {
        Nexus::InfluenceBlock dark;
        dark.radius = 0.0F;
        Nexus::bind_influence_block(buffer->get_render_processor())(dark);
    }

    const auto pixels = draw();

    EXPECT_EQ(left_of(pixels)[1], 0U);
    if (unlit) {
        EXPECT_EQ(right_of(pixels)[1], 0U);
    } else {
        EXPECT_GT(right_of(pixels)[1], 60U);
    }
}

INSTANTIATE_TEST_SUITE_P(Surfaces, InstanceNetworkSurfaceGlowTest,
    ::testing::Values(std::pair { "", false }, std::pair { "", true },
        std::pair { "instance_lit.frag.spv", false }, std::pair { "instance_lit.frag.spv", true }));

/** One white point, drawn as a point or milled, or one white line along u. */
enum class SparseShape : uint8_t {
    Points,
    MilledPoints,
    Lines
};

class InstanceNetworkSparseTest
    : public InstanceNetworkLayerTest,
      public ::testing::WithParamInterface<SparseShape> {
protected:
    void SetUp() override
    {
        InstanceNetworkLayerTest::SetUp();
        if (IsSkipped())
            return;
        Portal::Graphics::get_compute_press().shutdown();
        ASSERT_TRUE(Portal::Graphics::get_compute_press().initialize());
    }

    void TearDown() override
    {
        InstanceNetworkLayerTest::TearDown();
        Portal::Graphics::get_compute_press().shutdown();
    }

    static bool lines() { return GetParam() == SparseShape::Lines; }

    /** Two instances of the shape. The point takes u, and the line runs from zero to one. */
    void set_up(const std::shared_ptr<Buffers::LayerTable>& from, float u = 0.5F)
    {
        std::shared_ptr<Nodes::GpuSync::GeometryWriterNode> shape;
        if (lines()) {
            auto segments = std::make_shared<Nodes::GpuSync::LineSegmentsNode>(2);
            segments->add_line(
                { .position = { -0.2F, 0.0F, 0.0F }, .color = glm::vec4(1.0F), .thickness = 4.0F, .uv = { 0.0F, 0.5F } },
                { .position = { 0.2F, 0.0F, 0.0F }, .color = glm::vec4(1.0F), .thickness = 4.0F, .uv = { 1.0F, 0.5F } });
            shape = segments;
        } else {
            shape = std::make_shared<Nodes::GpuSync::PointCollectionNode>(std::vector<Kakshya::PointVertex> {
                { .position = glm::vec3(0.0F), .color = glm::vec4(1.0F), .size = 40.0F, .uv = { u, 0.5F } } });
        }
        shape->compute_frame();
        make_pair(shape);
        buffer->set_layer_table(from);
        target = LayerDraw::square_target();
        InstanceNetworkBuffer::RenderConfig config;
        config.target_images = { target };
        config.triangulate = GetParam() == SparseShape::MilledPoints;
        buffer->setup_rendering(config);
        if (lines()) {
            Kinesis::ViewTransform view;
            view.view[3][2] = 0.5F;
            buffer->get_render_processor()->set_view_transform(view, false, Portal::Graphics::CullMode::NONE);
        }
    }

    /** The texel a number of texels along a line from the left instance's middle. */
    static std::array<uint8_t, 4> along_left(const std::vector<uint8_t>& pixels, int texels)
    {
        return LayerDraw::texel_at(pixels,
            static_cast<uint32_t>(static_cast<int>(LayerDraw::k_extent / 4) + texels), LayerDraw::k_extent / 2);
    }
};

TEST_P(InstanceNetworkSparseTest, ALineIsAlwaysMilledAndAPointOnlyWhenAsked)
{
    set_up(table);

    EXPECT_EQ(buffer->get_render_processor()->is_triangulate(), GetParam() != SparseShape::Points);
}

TEST_P(InstanceNetworkSparseTest, EveryInstanceShowsTheImageOfItsEntry)
{
    set_up(table);

    const auto pixels = draw();

    EXPECT_EQ(left_of(pixels), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
    EXPECT_EQ(right_of(pixels), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
}

TEST_P(InstanceNetworkSparseTest, AMapIsSampledAtTheCoordinatesOfTheSourceVertex)
{
    const auto halves = LayerDraw::red_green_through_set(0);
    ASSERT_NE(halves, nullptr);
    if (lines()) {
        set_up(halves);
        network->get_slot(0).texture = 0U;
        network->get_slot(0).dirty = true;

        const auto pixels = draw();

        EXPECT_EQ(along_left(pixels, -5), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
        EXPECT_EQ(along_left(pixels, 4), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
        return;
    }
    set_up(halves, 0.75F);
    network->get_slot(0).texture = 0U;
    network->get_slot(0).dirty = true;

    EXPECT_EQ(left_of(draw()), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
}

TEST_P(InstanceNetworkSparseTest, AMaskedEntryBelowItsCutoffDrawsNothing)
{
    auto values = LayerDraw::surface_values();
    values[0] = { 1.0F, 1.0F, 1.0F, 0.2F };
    values[1] = { 0.0F, 0.0F, 0.0F, 0.5F };
    values[2] = { 0.0F, 1.0F, 1.0F, 0.0F };
    const auto masked = Buffers::LayerTable::create({ { LayerDraw::surface_images(), values },
        { LayerDraw::surface_images(), LayerDraw::surface_values() } });
    ASSERT_NE(masked, nullptr);
    set_up(masked);

    const auto pixels = draw();

    EXPECT_EQ(left_of(pixels), (std::array<uint8_t, 4> { 255, 255, 255, 255 }));
    EXPECT_EQ(right_of(pixels)[0], 0U);
}

TEST_P(InstanceNetworkSparseTest, TheTintOfAnInstanceAndTheEmissionOfItsEntryShowWithoutLight)
{
    auto values = LayerDraw::surface_values();
    values[0] = { 0.0F, 0.0F, 0.0F, 1.0F };
    values[1] = { 0.0F, 0.5F, 0.0F, 0.5F };
    const auto glowing = Buffers::LayerTable::create({ { LayerDraw::surface_images(), values },
        { LayerDraw::surface_images(), LayerDraw::surface_values() } });
    ASSERT_NE(glowing, nullptr);
    set_up(glowing);
    network->get_slot(0).tint = { 0.0F, 0.0F, 1.0F };
    network->get_slot(0).dirty = true;

    const auto pixels = draw();

    EXPECT_EQ(left_of(pixels), (std::array<uint8_t, 4> { 0, 0, 255, 255 }));
    EXPECT_GT(right_of(pixels)[1], 60U);
    EXPECT_EQ(right_of(pixels)[0], 0U);
}

INSTANTIATE_TEST_SUITE_P(Shapes, InstanceNetworkSparseTest,
    ::testing::Values(SparseShape::Points, SparseShape::MilledPoints, SparseShape::Lines));

TEST_F(InstanceNetworkLayerTest, ATemplateOfExtentsIsMilledAtItsOwnSizes)
{
    make_pair(point_template());
    network->set_unit_extents(true);

    set_up_rendering();

    EXPECT_EQ(buffer->get_render_config().unit_extents, std::optional<bool> { true });
    EXPECT_TRUE(buffer->get_render_processor()->is_triangulate());
    const auto& spec = buffer->get_render_processor()->get_mill_spec();
    EXPECT_EQ(spec.point_scale, 1.0F);
    EXPECT_EQ(spec.width_scale, 1.0F);
    EXPECT_TRUE(spec.billboard_instances);
}

#if defined(MAYAFLUX_TEST_NATIVE_WINDOWS)

class InstanceNetworkBufferPresentationTest : public PresentingVulkanTest {
protected:
    void SetUp() override
    {
        PresentingVulkanTest::SetUp();
        if (IsSkipped())
            return;

        Portal::Graphics::get_render_flow().shutdown();
        Portal::Graphics::get_compute_press().shutdown();
        Portal::Graphics::get_shader_foundry().shutdown();
        auto borrowed = std::shared_ptr<Core::VulkanBackend>(&backend(), [](Core::VulkanBackend*) { });
        ASSERT_TRUE(Portal::Graphics::get_shader_foundry().initialize(borrowed));
        foundry_ready = true;
        ASSERT_TRUE(Portal::Graphics::get_compute_press().initialize());
        compute_ready = true;
        ASSERT_TRUE(Portal::Graphics::get_render_flow().initialize());
        flow_ready = true;

        window = make_window();
        ASSERT_NE(window, nullptr);
        ASSERT_TRUE(backend().register_window(window));
        service = Registry::BackendRegistry::instance()
                      .get_service<Registry::Service::BufferService>();
        ASSERT_NE(service, nullptr);

        network = std::make_shared<InstanceNetwork>();
        auto shape = point_template();
        network->add_slot("front", shape);
        network->add_slot("rotated", shape);
        network->get_slot(0).transform[3] = glm::vec4(-0.5F, 0.0F, 0.0F, 1.0F);
        network->get_slot(1).transform = glm::mat4(1.0F);
        network->get_slot(1).transform[1] = glm::vec4(0.0F, 0.0F, 1.0F, 0.0F);
        network->get_slot(1).transform[2] = glm::vec4(0.0F, -1.0F, 0.0F, 0.0F);
        network->get_slot(1).transform[3] = glm::vec4(0.5F, 0.0F, 0.0F, 1.0F);

        buffer = std::make_shared<InstanceNetworkBuffer>(network);
        service->initialize_buffer(buffer);
        ASSERT_TRUE(buffer->is_initialized());
        buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
        buffer->setup_rendering(InstanceNetworkBuffer::RenderConfig {
            .target_window = window, .triangulate = true });
        auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        auto mill_spec = render->get_mill_spec();
        mill_spec.point_scale = 0.4F;
        mill_spec.use_vertex_extent = false;
        render->set_mill_spec(mill_spec);

        root = std::make_shared<Buffers::RootGraphicsBuffer>();
        root->initialize();
        root->add_child_buffer(buffer);
    }

    void TearDown() override
    {
        if (buffer) {
            if (auto render = buffer->get_render_processor()) {
                if (auto chain = buffer->get_processing_chain())
                    chain->remove_processor_anywhere(render, buffer);
            }
            buffer->set_default_processor(nullptr);
        }
        root.reset();
        if (buffer && buffer->is_initialized() && service)
            service->destroy_buffer(buffer);
        buffer.reset();
        network.reset();
        if (flow_ready)
            Portal::Graphics::get_render_flow().shutdown();
        if (compute_ready)
            Portal::Graphics::get_compute_press().shutdown();
        if (foundry_ready)
            Portal::Graphics::get_shader_foundry().shutdown();
        PresentingVulkanTest::TearDown();
    }

    uint8_t red_at(float x, float y)
    {
        auto* display = Registry::BackendRegistry::instance()
                            .get_service<Registry::Service::DisplayService>();
        EXPECT_NE(display, nullptr);
        if (!display)
            return 0;
        uint32_t width = 0;
        uint32_t height = 0;
        display->get_swapchain_extent(window, width, height);
        std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 4);
        EXPECT_TRUE(display->readback_swapchain_region(
            window, pixels.data(), 0, 0, width, height, pixels.size()));
        const auto px = std::min(static_cast<uint32_t>((x + 1.0F) * 0.5F * width), width - 1);
        const auto py = std::min(static_cast<uint32_t>((1.0F - y) * 0.5F * height), height - 1);
        return pixels[(static_cast<size_t>(py) * width + px) * 4 + 2];
    }

    std::shared_ptr<Core::Window> window;
    std::shared_ptr<InstanceNetwork> network;
    std::shared_ptr<InstanceNetworkBuffer> buffer;
    std::shared_ptr<Buffers::RootGraphicsBuffer> root;
    Registry::Service::BufferService* service {};
    bool foundry_ready {};
    bool compute_ready {};
    bool flow_ready {};
};

MAYAFLUX_TEST_WITH(TEST_F, InstanceNetworkBufferPresentationTest, RotatedInstanceKeepsItsMilledPointFacingTheView, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
{
    root->process_default();
    Buffers::PresentProcessor presenter;
    presenter.processing_function(root);

    const auto render = buffer->get_render_processor();
    ASSERT_NE(render, nullptr);
    EXPECT_EQ(render->get_instance_count(), 2U);
    EXPECT_EQ(render->milled_vertex_count(), 6U);
    EXPECT_GT(red_at(-0.5F, 0.08F), 200U);
    EXPECT_GT(red_at(0.5F, 0.08F), 200U);
}

MAYAFLUX_TEST_WITH(TEST_F, InstanceNetworkBufferPresentationTest, WorldPlaneHoldsARotatedInstanceEdgeOn, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
{
    const auto render = buffer->get_render_processor();
    ASSERT_NE(render, nullptr);
    auto mill_spec = render->get_mill_spec();
    mill_spec.ribbon = Portal::Graphics::MillSpec::Ribbon::WorldPlane;
    render->set_mill_spec(mill_spec);

    root->process_default();
    Buffers::PresentProcessor presenter;
    presenter.processing_function(root);

    EXPECT_GT(red_at(-0.5F, 0.08F), 200U);
    EXPECT_EQ(red_at(0.5F, 0.08F), 0U);
}

#endif

} // namespace
} // namespace MayaFlux::Test
