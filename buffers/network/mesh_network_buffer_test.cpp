#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"


#include "../../support/layer_draw_support.hpp"
#include "../../support/native_window_test_support.hpp"
#include "../../support/scripted_window.hpp"
#include "../../support/vulkan_test_support.hpp"

#include "MayaFlux/Nexus/Pheme/InfluenceList.hpp"
#include "MayaFlux/Buffers/BufferProcessingChain.hpp"
#include "MayaFlux/Buffers/Geometry/MeshBuffer.hpp"
#include "MayaFlux/Buffers/Network/MeshNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Root/RootGraphicsBuffer.hpp"
#include "MayaFlux/Buffers/Shaders/RenderProcessor.hpp"
#include "MayaFlux/Buffers/Shaders/VertexFieldProcessor.hpp"
#include "MayaFlux/Buffers/Staging/StagingUtils.hpp"
#include "MayaFlux/Buffers/Textures/LayerTable.hpp"
#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/Kinesis/Tendency/DualField.hpp"
#include "MayaFlux/Kinesis/Tendency/ShaderCompat.hpp"
#include "MayaFlux/Kakshya/NDData/MeshSkin.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"
#include "MayaFlux/Kriya/Realization/MeshAssemblyRealization.hpp"
#include "MayaFlux/Nexus/Pheme/FieldTargets.hpp"
#include "MayaFlux/Nexus/Pheme/Survey.hpp"
#include "MayaFlux/Nodes/Graphics/MeshWriterNode.hpp"
#include "MayaFlux/Nodes/Network/MeshNetwork.hpp"
#include "MayaFlux/Nodes/Network/Operators/GpuFieldOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/MeshFieldOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/MeshTransformOperator.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"
#include "MayaFlux/Portal/Graphics/ImageTarget.hpp"
#include "MayaFlux/Portal/Graphics/RenderFlow.hpp"
#include "MayaFlux/Portal/Graphics/SamplerForge.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"
#include "MayaFlux/Portal/Graphics/ShaderFoundry.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/BufferService.hpp"
#include "MayaFlux/Registry/Service/DisplayService.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::MeshNetworkBuffer;
    using Buffers::ProcessingToken;
    using Nodes::MeshVertex;
    using Nodes::GpuSync::MeshWriterNode;
    using Kinesis::FieldTarget;
    using Nodes::Network::GpuFieldOperator;
    using Nodes::Network::MeshPartPlacement;
    using Nodes::Network::MeshNetwork;

    namespace fields {

        using namespace MayaFlux::ShaderCompat;

        const auto shift_x = MF_FIELD(shift_x, [](vec3 p) -> vec3 {
            return p * 0.0f + vec3(0.25f, 0.0f, 0.0f);
        });

    } // namespace fields

    MeshVertex vertex(
        glm::vec3 position,
        glm::vec3 color,
        float weight,
        glm::vec2 uv,
        glm::vec3 normal,
        glm::vec3 tangent)
    {
        MeshVertex result;
        result.position = position;
        result.color = glm::vec4(color, 1.0F);
        result.weight = weight;
        result.uv = uv;
        result.normal = normal;
        result.tangent = glm::vec4(tangent, 1.0F);
        return result;
    }

    std::shared_ptr<MeshWriterNode> make_mesh(
        std::vector<MeshVertex> vertices,
        std::vector<uint32_t> indices)
    {
        auto node = std::make_shared<MeshWriterNode>(vertices.size());
        node->set_mesh(vertices, indices);
        node->compute_frame();
        return node;
    }

    std::vector<MeshVertex> triangle(float weight, glm::vec3 color)
    {
        return {
            vertex({ -0.25F, -0.25F, 0.0F }, color, weight, { 0.0F, 0.0F }, { 0.0F, 0.0F, 1.0F }, { 1.0F, 0.0F, 0.0F }),
            vertex({ 0.25F, -0.25F, 0.0F }, color, weight, { 1.0F, 0.0F }, { 0.0F, 0.0F, 1.0F }, { 1.0F, 0.0F, 0.0F }),
            vertex({ 0.0F, 0.25F, 0.0F }, color, weight, { 0.5F, 1.0F }, { 0.0F, 0.0F, 1.0F }, { 1.0F, 0.0F, 0.0F })
        };
    }

    std::vector<uint8_t> bytes_of(std::span<const MeshVertex> vertices)
    {
        const auto* begin = reinterpret_cast<const uint8_t*>(vertices.data());
        return { begin, begin + vertices.size_bytes() };
    }

    std::vector<uint32_t> indices_from_bytes(const std::vector<uint8_t>& bytes)
    {
        std::vector<uint32_t> indices(bytes.size() / sizeof(uint32_t));
        std::memcpy(indices.data(), bytes.data(), bytes.size());
        return indices;
    }

    void* mesh_network_buffer_vulkan_handle(vk::Buffer buffer)
    {
        return static_cast<void*>(static_cast<VkBuffer>(buffer));
    }

    class MeshNetworkBufferDeviceTest : public VulkanDeviceTest {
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
            if (s_foundry_ready) {
                Portal::Graphics::get_compute_press().shutdown();
                s_compute_ready = Portal::Graphics::get_compute_press().initialize();
            }
        }

        static void TearDownTestSuite()
        {
            if (s_compute_ready)
                Portal::Graphics::get_compute_press().shutdown();
            if (s_foundry_ready)
                Portal::Graphics::get_shader_foundry().shutdown();
            s_compute_ready = false;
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

        void attach(std::shared_ptr<MeshNetwork> value)
        {
            network = std::move(value);
            buffer = std::make_shared<MeshNetworkBuffer>(network);
            service->initialize_buffer(buffer);
            ASSERT_TRUE(buffer->is_initialized());
            buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
            ASSERT_NE(buffer->get_mesh_processor(), nullptr);
            buffer->process_default();
        }

        void process_dirty_network()
        {
            for (auto& slot : network->slots())
                slot.dirty = true;
            buffer->process_default();
        }

        std::vector<uint8_t> read_vertices(size_t byte_count)
        {
            std::vector<uint8_t> bytes(buffer->get_size_bytes());
            Buffers::download_from_gpu(buffer, bytes.data(), bytes.size());
            bytes.resize(byte_count);
            return bytes;
        }

        std::vector<uint8_t> read_raw_buffer(vk::Buffer source, size_t byte_count, size_t source_offset = 0)
        {
            RawVulkanBuffer destination(
                backend(), byte_count, vk::BufferUsageFlagBits::eTransferDst, true);
            service->copy_buffer(
                mesh_network_buffer_vulkan_handle(source), mesh_network_buffer_vulkan_handle(destination.buffer()), byte_count, source_offset, 0);
            const auto* data = static_cast<const uint8_t*>(destination.mapped());
            return { data, data + byte_count };
        }

        std::vector<uint8_t> read_index_bytes(size_t byte_count)
        {
            return read_raw_buffer(buffer->get_index_buffer(), byte_count);
        }

        [[nodiscard]] bool has_field_pass() const
        {
            const auto processors = buffer->get_processing_chain()->get_processors(buffer);
            return std::ranges::any_of(processors, [](const auto& processor) {
                return std::dynamic_pointer_cast<Buffers::VertexFieldProcessor>(processor) != nullptr;
            });
        }

        void setup_rendering()
        {
            window = std::make_shared<ScriptedWindow>(320, 240);
            buffer->setup_rendering(MeshNetworkBuffer::RenderConfig { .target_window = window });
        }

        static inline bool s_foundry_ready {};
        static inline bool s_compute_ready {};
        Registry::Service::BufferService* service {};
        std::shared_ptr<MeshNetwork> network;
        std::shared_ptr<MeshNetworkBuffer> buffer;
        std::shared_ptr<ScriptedWindow> window;
    };

    class MeshTextureHoldTest : public MeshNetworkBufferDeviceTest {
    protected:
        void SetUp() override
        {
            MeshNetworkBufferDeviceTest::SetUp();
            if (IsSkipped())
                return;
            auto borrowed = std::shared_ptr<Core::VulkanBackend>(&backend(), [](Core::VulkanBackend*) { });
            loom().shutdown();
            ASSERT_TRUE(loom().initialize(borrowed));
        }

        void TearDown() override
        {
            loom().shutdown();
            MeshNetworkBufferDeviceTest::TearDown();
        }

        static Portal::Graphics::TextureLoom& loom() { return Portal::Graphics::get_texture_manager(); }

        static std::shared_ptr<Core::VKImage> held_texture()
        {
            auto image = loom().create_2d(2, 2);
            EXPECT_TRUE(image && image->is_initialized());
            return image;
        }
    };

    TEST_F(MeshTextureHoldTest, ANetworkHoldsASlotTextureUntilItEnds)
    {
        auto net = std::make_shared<MeshNetwork>();
        const auto slot = net->add_slot("a", nullptr);
        const auto image = held_texture();

        net->set_slot_texture(slot, image);
        loom().release_image(image);
        EXPECT_TRUE(image->is_initialized());
        EXPECT_EQ(net->get_slot(slot).diffuse_texture, image);

        net.reset();
        EXPECT_FALSE(image->is_initialized());
    }

    TEST_F(MeshTextureHoldTest, ReplacingASlotTextureReleasesTheOldOne)
    {
        auto net = std::make_shared<MeshNetwork>();
        const auto slot = net->add_slot("a", nullptr);
        const auto old_image = held_texture();
        const auto new_image = held_texture();

        net->set_slot_texture(slot, old_image);
        loom().release_image(old_image);
        net->set_slot_texture(slot, new_image);
        loom().release_image(new_image);

        EXPECT_FALSE(old_image->is_initialized());
        EXPECT_TRUE(new_image->is_initialized());
        net.reset();
        EXPECT_FALSE(new_image->is_initialized());
    }

    TEST_F(MeshTextureHoldTest, ClearingASlotTextureReleasesIt)
    {
        auto net = std::make_shared<MeshNetwork>();
        const auto slot = net->add_slot("a", nullptr);
        const auto image = held_texture();

        net->set_slot_texture(slot, image);
        loom().release_image(image);
        net->set_slot_texture(slot, nullptr);

        EXPECT_FALSE(image->is_initialized());
        EXPECT_EQ(net->get_slot(slot).diffuse_texture, nullptr);
    }

    TEST_F(MeshTextureHoldTest, SlotsSharingATextureKeepItUntilTheLastSlotLetsGo)
    {
        auto net = std::make_shared<MeshNetwork>();
        const auto first = net->add_slot("a", nullptr);
        const auto second = net->add_slot("b", nullptr);
        const auto image = held_texture();

        net->set_slot_texture(first, image);
        net->set_slot_texture(second, image);
        loom().release_image(image);

        net->set_slot_texture(first, nullptr);
        EXPECT_TRUE(image->is_initialized());
        net->set_slot_texture(second, nullptr);
        EXPECT_FALSE(image->is_initialized());
    }

    TEST_F(MeshTextureHoldTest, ANetworkBufferHoldsItsDiffuseTextureUntilItIsReplacedOrEnds)
    {
        auto net = std::make_shared<MeshNetwork>();
        net->add_slot("a", std::make_shared<MeshWriterNode>(4));
        auto owner = std::make_shared<MeshNetworkBuffer>(net);
        const auto first = held_texture();
        const auto second = held_texture();

        owner->bind_diffuse_texture(first);
        loom().release_image(first);
        EXPECT_TRUE(first->is_initialized());

        owner->bind_diffuse_texture(second);
        loom().release_image(second);
        EXPECT_FALSE(first->is_initialized());
        EXPECT_TRUE(second->is_initialized());

        owner.reset();
        EXPECT_FALSE(second->is_initialized());
    }

    TEST_F(MeshTextureHoldTest, BindingTheSameTextureAgainKeepsItResident)
    {
        auto net = std::make_shared<MeshNetwork>();
        net->add_slot("a", std::make_shared<MeshWriterNode>(4));
        auto owner = std::make_shared<MeshNetworkBuffer>(net);
        const auto image = held_texture();

        owner->bind_diffuse_texture(image);
        owner->bind_diffuse_texture(image);
        loom().release_image(image);

        EXPECT_TRUE(image->is_initialized());
        owner.reset();
        EXPECT_FALSE(image->is_initialized());
    }

    TEST_F(MeshTextureHoldTest, AMeshBufferHoldsItsDiffuseTextureUntilItIsReplacedOrEnds)
    {
        auto owner = std::make_shared<Buffers::MeshBuffer>(std::make_shared<MeshWriterNode>(4));
        const auto first = held_texture();
        const auto second = held_texture();

        owner->bind_diffuse_texture(first);
        loom().release_image(first);
        EXPECT_TRUE(first->is_initialized());

        owner->bind_diffuse_texture(second);
        loom().release_image(second);
        EXPECT_FALSE(first->is_initialized());
        EXPECT_TRUE(second->is_initialized());

        owner.reset();
        EXPECT_FALSE(second->is_initialized());
    }

    TEST_F(MeshTextureHoldTest, TwoMeshBuffersSharingATextureClearItWhenTheLastOneEnds)
    {
        auto first = std::make_shared<Buffers::MeshBuffer>(std::make_shared<MeshWriterNode>(4));
        auto second = std::make_shared<Buffers::MeshBuffer>(std::make_shared<MeshWriterNode>(4));
        const auto image = held_texture();

        first->bind_diffuse_texture(image);
        second->bind_diffuse_texture(image);
        loom().release_image(image);

        first.reset();
        EXPECT_TRUE(image->is_initialized());
        second.reset();
        EXPECT_FALSE(image->is_initialized());
    }

    TEST_F(MeshNetworkBufferDeviceTest, UploadsEveryVertexAttributeAndRebasesEachSlotsIndices)
    {
        auto first_vertices = std::vector<MeshVertex> {
            vertex({ 1, 2, 3 }, { 0.1F, 0.2F, 0.3F }, 0.125F, { 0.2F, 0.4F }, { 0, 0, 1 }, { 1, 0, 0 }),
            vertex({ 4, 5, 6 }, { 0.4F, 0.5F, 0.6F }, 0.25F, { 0.6F, 0.8F }, { 0, 1, 0 }, { 0, 1, 0 }),
            vertex({ 7, 8, 9 }, { 0.7F, 0.8F, 0.9F }, 0.5F, { 1.0F, 0.3F }, { 1, 0, 0 }, { 0, 0, 1 })
        };
        auto second_vertices = std::vector<MeshVertex> {
            vertex({ -1, -2, -3 }, { 0.9F, 0.2F, 0.1F }, 0.625F, { 0.1F, 0.9F }, { 0, -1, 0 }, { -1, 0, 0 }),
            vertex({ -4, -5, -6 }, { 0.6F, 0.5F, 0.4F }, 0.75F, { 0.7F, 0.2F }, { -1, 0, 0 }, { 0, -1, 0 }),
            vertex({ -7, -8, -9 }, { 0.3F, 0.8F, 0.7F }, 1.0F, { 0.4F, 0.6F }, { 0, 0, -1 }, { 0, 0, -1 })
        };

        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("front", make_mesh(first_vertices, { 2, 0, 1 }));
        network->add_slot("back", make_mesh(second_vertices, { 1, 2, 0 }));
        attach(network);

        std::vector<MeshVertex> expected_vertices = first_vertices;
        expected_vertices.insert(expected_vertices.end(), second_vertices.begin(), second_vertices.end());
        EXPECT_EQ(read_vertices(expected_vertices.size() * sizeof(MeshVertex)), bytes_of(expected_vertices));
        EXPECT_EQ(indices_from_bytes(read_index_bytes(6U * sizeof(uint32_t))),
            (std::vector<uint32_t> { 2, 0, 1, 4, 5, 3 }));

        const auto layout = buffer->get_vertex_layout();
        ASSERT_TRUE(layout.has_value());
        EXPECT_EQ(layout->stride_bytes, sizeof(MeshVertex));
        EXPECT_EQ(layout->vertex_count, 6U);
        EXPECT_FLOAT_EQ(expected_vertices[0].weight, 0.125F);
        EXPECT_FLOAT_EQ(expected_vertices[3].weight, 0.625F);
    }

    TEST_F(MeshNetworkBufferDeviceTest, InitialAttachUploadsAndPublishesTheTransformAndVertexSlotSsboData)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("root", make_mesh(triangle(0.2F, { 1, 0, 0 }), { 0, 1, 2 }));
        network->add_slot("child", make_mesh(triangle(0.8F, { 0, 1, 0 }), { 0, 1, 2 }), 0U);
        network->get_slot(0).local_transform[3] = glm::vec4(-0.5F, 0.25F, 0.0F, 1.0F);
        network->get_slot(1).local_transform[3] = glm::vec4(1.0F, -0.5F, 0.0F, 1.0F);
        network->process_batch(1);
        attach(network);

        const auto& bindings = buffer->get_engine_context().ssbo_bindings;
        ASSERT_EQ(bindings.size(), 2U);
        const auto models = std::ranges::find_if(bindings, [](const auto& binding) {
            return binding.binding == 1;
        });
        const auto slots = std::ranges::find_if(bindings, [](const auto& binding) {
            return binding.binding == 2;
        });
        ASSERT_NE(models, bindings.end());
        ASSERT_NE(slots, bindings.end());

        std::array<glm::mat4, 2> uploaded_models;
        const auto model_bytes = read_raw_buffer(models->buffer_info.buffer, models->buffer_info.range);
        ASSERT_EQ(model_bytes.size(), sizeof(uploaded_models));
        std::memcpy(uploaded_models.data(), model_bytes.data(), model_bytes.size());
        EXPECT_FLOAT_EQ(uploaded_models[0][3].x, -0.5F);
        EXPECT_FLOAT_EQ(uploaded_models[0][3].y, 0.25F);
        EXPECT_FLOAT_EQ(uploaded_models[1][3].x, 0.5F);
        EXPECT_FLOAT_EQ(uploaded_models[1][3].y, -0.25F);

        const auto slot_bytes = read_raw_buffer(slots->buffer_info.buffer, slots->buffer_info.range);
        EXPECT_EQ(indices_from_bytes(slot_bytes), (std::vector<uint32_t> { 0, 0, 0, 1, 1, 1 }));
    }

    TEST_F(MeshNetworkBufferDeviceTest, ProcessedNetworkFieldsReachVertexAndTransformSsboUploads)
    {
        auto root_mesh = make_mesh(triangle(0.1F, { 1, 0, 0 }), { 0, 1, 2 });
        auto child_mesh = make_mesh(triangle(0.2F, { 0, 1, 0 }), { 0, 1, 2 });
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("root", root_mesh);
        network->add_slot("child", child_mesh, 0U);
        network->get_slot(1).local_transform[3] = glm::vec4(0.5F, 1.0F, 0.0F, 1.0F);

        auto transforms = network->create_operator<Nodes::Network::MeshTransformOperator>();
        transforms->bind(0, [](float) {
            glm::mat4 transform(1.0F);
            transform[3] = glm::vec4(2.0F, 0.0F, 0.0F, 1.0F);
            return transform;
        });
        auto fields = network->get_operator_chain()->emplace<Nodes::Network::MeshFieldOperator>();
        fields->bind(0, Kinesis::FieldTarget::SCALAR,
            Kinesis::SpatialField { .fn = [](const glm::vec3&) { return 0.25F; } });
        fields->bind(1, Kinesis::FieldTarget::SCALAR,
            Kinesis::SpatialField { .fn = [](const glm::vec3&) { return 0.75F; } });
        fields->bind(1, Kinesis::FieldTarget::POSITION,
            Kinesis::VectorField { .fn = [](const glm::vec3&) { return glm::vec3(0.0F, 0.25F, 0.0F); } });

        attach(network);
        network->process_batch(1);
        buffer->process_default();

        const auto& bindings = buffer->get_engine_context().ssbo_bindings;
        ASSERT_EQ(bindings.size(), 2U);
        const auto model_binding = std::ranges::find_if(bindings, [](const auto& binding) {
            return binding.set == 0 && binding.binding == 1;
        });
        const auto slot_binding = std::ranges::find_if(bindings, [](const auto& binding) {
            return binding.set == 0 && binding.binding == 2;
        });
        ASSERT_NE(model_binding, bindings.end());
        ASSERT_NE(slot_binding, bindings.end());
        EXPECT_EQ(model_binding->type, vk::DescriptorType::eStorageBuffer);
        EXPECT_EQ(model_binding->buffer_info.range, 2U * sizeof(glm::mat4));
        EXPECT_EQ(slot_binding->type, vk::DescriptorType::eStorageBuffer);
        EXPECT_EQ(slot_binding->buffer_info.range, 6U * sizeof(uint32_t));

        std::vector<glm::mat4> models(2);
        const auto model_bytes = read_raw_buffer(model_binding->buffer_info.buffer, model_binding->buffer_info.range);
        ASSERT_EQ(model_bytes.size(), models.size() * sizeof(glm::mat4));
        std::memcpy(models.data(), model_bytes.data(), model_bytes.size());
        EXPECT_FLOAT_EQ(models[0][3].x, 2.0F);
        EXPECT_FLOAT_EQ(models[0][3].y, 0.0F);
        EXPECT_FLOAT_EQ(models[1][3].x, 2.5F);
        EXPECT_FLOAT_EQ(models[1][3].y, 1.0F);

        const auto slot_bytes = read_raw_buffer(slot_binding->buffer_info.buffer, slot_binding->buffer_info.range);
        EXPECT_EQ(indices_from_bytes(slot_bytes), (std::vector<uint32_t> { 0, 0, 0, 1, 1, 1 }));

        std::vector<MeshVertex> uploaded(6);
        const auto vertex_bytes = read_vertices(uploaded.size() * sizeof(MeshVertex));
        std::memcpy(uploaded.data(), vertex_bytes.data(), vertex_bytes.size());
        for (size_t i = 0; i < 3; ++i)
            EXPECT_FLOAT_EQ(uploaded[i].weight, 0.25F);
        for (size_t i = 3; i < 6; ++i) {
            EXPECT_FLOAT_EQ(uploaded[i].weight, 0.75F);
            EXPECT_FLOAT_EQ(uploaded[i].position.y, triangle(0.2F, { 0, 1, 0 })[i - 3].position.y + 0.25F);
        }
    }

    TEST_F(MeshNetworkBufferDeviceTest, ASlotMeshThatShrinksDrawsOnlyItsOwnIndices)
    {
        auto network = std::make_shared<MeshNetwork>();
        auto node = make_mesh(triangle(0.2F, { 1, 1, 1 }), { 0, 1, 2 });
        std::vector<MeshVertex> two = triangle(0.2F, { 1, 1, 1 });
        const auto second = triangle(0.4F, { 0, 1, 0 });
        two.insert(two.end(), second.begin(), second.end());
        node->set_mesh(two, std::vector<uint32_t> { 0, 1, 2, 3, 4, 5 });
        node->compute_frame();
        network->add_slot("only", node);
        attach(network);
        ASSERT_EQ(buffer->get_index_buffer_size(), 6 * sizeof(uint32_t));

        node->set_mesh(triangle(0.2F, { 1, 1, 1 }), std::vector<uint32_t> { 0, 1, 2 });
        node->compute_frame();
        buffer->process_default();

        EXPECT_EQ(buffer->get_index_buffer_size(), 3 * sizeof(uint32_t));
    }

    TEST_F(MeshNetworkBufferDeviceTest, AGpuFieldDisplacesTheRestGeometryEveryCycleWithoutAccumulating)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("only", make_mesh(triangle(0.2F, { 1, 0, 0 }), { 0, 1, 2 }));
        auto field_op = network->get_operator_chain()->emplace<GpuFieldOperator>(
            Kakshya::VertexLayout::for_meshes(sizeof(MeshVertex)));
        field_op->bind(FieldTarget::POSITION, fields::shift_x);
        attach(network);
        setup_rendering();
        ASSERT_TRUE(has_field_pass());

        for (int cycle = 0; cycle < 3; ++cycle) {
            buffer->process_default();
            buffer->get_processing_chain()->process(buffer);
        }

        const auto rest = triangle(0.2F, { 1, 0, 0 });
        std::vector<MeshVertex> uploaded(rest.size());
        const auto bytes = read_vertices(uploaded.size() * sizeof(MeshVertex));
        std::memcpy(uploaded.data(), bytes.data(), bytes.size());
        for (size_t i = 0; i < rest.size(); ++i) {
            EXPECT_NEAR(uploaded[i].position.x, rest[i].position.x + 0.25F, 1e-5F) << "vertex " << i;
            EXPECT_EQ(uploaded[i].position.y, rest[i].position.y) << "vertex " << i;
        }
    }

    TEST_F(MeshNetworkBufferDeviceTest, SurveyReadsOneFieldDrivenSlotFromItsOwnRecords)
    {
        auto second = triangle(0.2F, { 0, 1, 0 });
        for (auto& v : second)
            v.position.y += 2.0F;

        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("first", make_mesh(triangle(0.2F, { 1, 0, 0 }), { 0, 1, 2 }));
        network->add_slot("second", make_mesh(second, { 0, 1, 2 }));
        network->get_slot(1).local_transform[3] = glm::vec4(10.0F, 0.0F, 0.0F, 1.0F);
        network->process_batch(1);
        auto field_op = network->get_operator_chain()->emplace<GpuFieldOperator>(
            Kakshya::VertexLayout::for_meshes(sizeof(MeshVertex)));
        field_op->bind(FieldTarget::POSITION, fields::shift_x);
        attach(network);
        setup_rendering();
        ASSERT_TRUE(has_field_pass());
        buffer->process_default();
        buffer->get_processing_chain()->process(buffer);

        const auto slot = Nexus::read_bounds(buffer, 1U);
        const auto corner = Nexus::read_anchor(buffer, 2U, 1U);
        const auto whole = Nexus::read_bounds(buffer);

        ASSERT_TRUE(slot.has_value());
        ASSERT_TRUE(corner.has_value());
        ASSERT_TRUE(whole.has_value());
        EXPECT_NEAR(slot->min.x, 0.0F, 1e-5F);
        EXPECT_NEAR(slot->max.x, 0.5F, 1e-5F);
        EXPECT_NEAR(slot->min.y, 1.75F, 1e-5F);
        EXPECT_NEAR(slot->max.y, 2.25F, 1e-5F);
        EXPECT_NEAR(corner->x, 0.25F, 1e-5F);
        EXPECT_NEAR(corner->y, 2.25F, 1e-5F);
        EXPECT_NEAR(whole->min.x, 0.0F, 1e-5F);
        EXPECT_NEAR(whole->max.x, 10.5F, 1e-5F);
    }

    TEST_F(MeshNetworkBufferDeviceTest, AFieldOperatorWithTheWrongLayoutSizeWiresNoPass)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("only", make_mesh(triangle(0.2F, { 1, 0, 0 }), { 0, 1, 2 }));
        auto field_op = network->get_operator_chain()->emplace<GpuFieldOperator>(
            Kakshya::VertexLayout::for_meshes(sizeof(MeshVertex) + 2 * sizeof(float)));
        field_op->bind(FieldTarget::POSITION, fields::shift_x);
        attach(network);
        setup_rendering();
        EXPECT_FALSE(has_field_pass());

        buffer->process_default();
        buffer->get_processing_chain()->process(buffer);

        const auto rest = triangle(0.2F, { 1, 0, 0 });
        std::vector<MeshVertex> uploaded(rest.size());
        const auto bytes = read_vertices(uploaded.size() * sizeof(MeshVertex));
        std::memcpy(uploaded.data(), bytes.data(), bytes.size());
        for (size_t i = 0; i < rest.size(); ++i)
            EXPECT_EQ(uploaded[i].position.x, rest[i].position.x) << "vertex " << i;
    }

    TEST_F(MeshNetworkBufferDeviceTest, ATransformChangeRepublishesOnlyTheModelMatrices)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("first", make_mesh(triangle(0.2F, { 1, 0, 0 }), { 0, 1, 2 }));
        network->add_slot("second", make_mesh(triangle(0.8F, { 0, 1, 0 }), { 0, 1, 2 }));
        attach(network);

        const std::vector<uint8_t> sentinel(6U * sizeof(MeshVertex), 0xAB);
        Buffers::upload_to_gpu(sentinel.data(), sentinel.size(), buffer);
        ASSERT_EQ(read_vertices(sentinel.size()), sentinel);

        network->get_slot(1).local_transform[3] = glm::vec4(3.0F, 0.0F, 0.0F, 1.0F);
        network->get_slot(1).dirty = true;
        network->process_batch(1);
        buffer->process_default();

        EXPECT_EQ(read_vertices(sentinel.size()), sentinel);

        const auto& bindings = buffer->get_engine_context().ssbo_bindings;
        const auto models = std::ranges::find_if(bindings, [](const auto& binding) {
            return binding.binding == 1;
        });
        ASSERT_NE(models, bindings.end());
        std::array<glm::mat4, 2> uploaded;
        const auto bytes = read_raw_buffer(
            models->buffer_info.buffer, sizeof(uploaded), models->buffer_info.offset);
        std::memcpy(uploaded.data(), bytes.data(), bytes.size());
        EXPECT_FLOAT_EQ(uploaded[0][3].x, 0.0F);
        EXPECT_FLOAT_EQ(uploaded[1][3].x, 3.0F);
    }

    TEST_F(MeshNetworkBufferDeviceTest, ADirtyFlagWithNothingChangedUploadsNothing)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("first", make_mesh(triangle(0.2F, { 1, 0, 0 }), { 0, 1, 2 }));
        attach(network);

        const std::vector<uint8_t> sentinel(3U * sizeof(MeshVertex), 0xCD);
        Buffers::upload_to_gpu(sentinel.data(), sentinel.size(), buffer);

        process_dirty_network();

        EXPECT_EQ(read_vertices(sentinel.size()), sentinel);
    }

    TEST_F(MeshNetworkBufferDeviceTest, ATransformChangeAlongsideAGeometryChangeUploadsBoth)
    {
        auto node = make_mesh(triangle(0.2F, { 1, 0, 0 }), { 0, 1, 2 });
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("editable", node);
        attach(network);

        auto replacement = triangle(0.9F, { 0, 0, 1 });
        node->set_mesh(replacement, std::array<uint32_t, 3> { 0, 1, 2 });
        node->compute_frame();
        network->get_slot(0).local_transform[3] = glm::vec4(2.0F, 0.0F, 0.0F, 1.0F);
        network->get_slot(0).dirty = true;
        network->process_batch(1);
        buffer->process_default();

        EXPECT_EQ(read_vertices(3U * sizeof(MeshVertex)), bytes_of(replacement));
        const auto& bindings = buffer->get_engine_context().ssbo_bindings;
        const auto models = std::ranges::find_if(bindings, [](const auto& binding) {
            return binding.binding == 1;
        });
        ASSERT_NE(models, bindings.end());
        glm::mat4 uploaded;
        const auto bytes = read_raw_buffer(
            models->buffer_info.buffer, sizeof(uploaded), models->buffer_info.offset);
        std::memcpy(&uploaded, bytes.data(), bytes.size());
        EXPECT_FLOAT_EQ(uploaded[3].x, 2.0F);
    }

    TEST_F(MeshNetworkBufferDeviceTest, ChangingTheMillingLayoutAfterAttachUploadsTheGeometryAgain)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("first", make_mesh(triangle(0.2F, { 1, 0, 0 }), { 0, 1, 2 }));
        attach(network);

        const std::vector<uint8_t> sentinel(3U * sizeof(MeshVertex), 0xEF);
        Buffers::upload_to_gpu(sentinel.data(), sentinel.size(), buffer);
        buffer->get_mesh_processor()->set_milling_slot_attribute(true);
        buffer->process_default();

        EXPECT_NE(read_vertices(sentinel.size()), sentinel);
    }

    TEST_F(MeshNetworkBufferDeviceTest, AddingALargeSlotGrowsBothGpuStreamsAndRebasesItsIndices)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("initial", make_mesh(triangle(0.2F, { 1, 1, 1 }), { 0, 1, 2 }));
        attach(network);
        const auto old_vertex_capacity = buffer->get_size_bytes();
        const auto old_index_capacity = buffer->get_index_buffer_size();

        std::vector<MeshVertex> added_vertices(36);
        std::vector<uint32_t> added_indices(36);
        for (uint32_t i = 0; i < added_vertices.size(); ++i) {
            const auto f = static_cast<float>(i);
            added_vertices[i] = vertex({ f, f + 1.0F, -f }, { 0.2F, 0.4F, 0.6F }, f / 36.0F,
                { f / 36.0F, 1.0F - f / 36.0F }, { 0, 0, 1 }, { 1, 0, 0 });
            added_indices[i] = i;
        }
        network->add_slot("large", make_mesh(added_vertices, added_indices));
        buffer->process_default();

        EXPECT_GT(buffer->get_size_bytes(), old_vertex_capacity);
        EXPECT_GT(buffer->get_index_buffer_size(), old_index_capacity);

        std::vector<MeshVertex> expected_vertices = triangle(0.2F, { 1, 1, 1 });
        expected_vertices.insert(expected_vertices.end(), added_vertices.begin(), added_vertices.end());
        EXPECT_EQ(read_vertices(expected_vertices.size() * sizeof(MeshVertex)), bytes_of(expected_vertices));

        std::vector<uint32_t> expected_indices { 0, 1, 2 };
        for (uint32_t i = 0; i < added_indices.size(); ++i)
            expected_indices.push_back(i + 3);
        EXPECT_EQ(indices_from_bytes(read_index_bytes(expected_indices.size() * sizeof(uint32_t))), expected_indices);

        const auto& bindings = buffer->get_engine_context().ssbo_bindings;
        const auto slot_binding = std::ranges::find_if(bindings, [](const auto& binding) {
            return binding.binding == 2;
        });
        ASSERT_NE(slot_binding, bindings.end());
        const size_t slot_map_size = expected_vertices.size() * sizeof(uint32_t);
        EXPECT_GE(slot_binding->buffer_info.range, slot_map_size);
        const auto slot_bytes = read_raw_buffer(slot_binding->buffer_info.buffer, slot_map_size);
        std::vector<uint32_t> expected_slots { 0, 0, 0 };
        expected_slots.insert(expected_slots.end(), added_vertices.size(), 1U);
        EXPECT_EQ(indices_from_bytes(slot_bytes), expected_slots);
    }

    TEST_F(MeshNetworkBufferDeviceTest, DirtySlotGeometryReplacesUploadedVerticesAndIndices)
    {
        auto original = triangle(0.2F, { 1, 0, 0 });
        auto node = make_mesh(original, { 0, 1, 2 });
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("editable", node);
        network->add_slot("retained", make_mesh(triangle(0.8F, { 0, 1, 0 }), { 0, 1, 2 }));
        attach(network);

        auto replacement = triangle(0.6F, { 0, 0, 1 });
        for (auto& item : replacement)
            item.position.x += 0.4F;
        const std::array<uint32_t, 3> replacement_indices { 2, 1, 0 };
        node->set_mesh(replacement, replacement_indices);
        node->compute_frame();
        buffer->process_default();

        std::vector<MeshVertex> expected_vertices = replacement;
        const auto retained = triangle(0.8F, { 0, 1, 0 });
        expected_vertices.insert(expected_vertices.end(), retained.begin(), retained.end());
        EXPECT_EQ(read_vertices(expected_vertices.size() * sizeof(MeshVertex)), bytes_of(expected_vertices));
        EXPECT_EQ(indices_from_bytes(read_index_bytes(6U * sizeof(uint32_t))),
            (std::vector<uint32_t> { 2, 1, 0, 3, 4, 5 }));
    }

    TEST_F(MeshNetworkBufferDeviceTest, RenderProcessorUsesMeshNetworkVertexInputsAndEngineDescriptorBindings)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("one", make_mesh(triangle(0.3F, { 1, 0, 0 }), { 0, 1, 2 }));
        network->add_slot("two", make_mesh(triangle(0.8F, { 0, 1, 0 }), { 0, 1, 2 }));
        attach(network);
        setup_rendering();

        const auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        EXPECT_EQ(render->get_config().shader_path, "mesh_network.vert.spv");

        const auto& bindings = render->get_config().bindings;
        const auto model = bindings.find("modelMatrices");
        const auto slot = bindings.find("slotIndices");
        ASSERT_NE(model, bindings.end());
        ASSERT_NE(slot, bindings.end());
        EXPECT_EQ(model->second.set, 0U);
        EXPECT_EQ(model->second.binding, 1U);
        EXPECT_EQ(model->second.type, vk::DescriptorType::eStorageBuffer);
        EXPECT_EQ(slot->second.set, 0U);
        EXPECT_EQ(slot->second.binding, 2U);
        EXPECT_EQ(slot->second.type, vk::DescriptorType::eStorageBuffer);

        process_dirty_network();
    }

    TEST_F(MeshNetworkBufferDeviceTest, MillingUsesAnExplicitExtendedLayoutAndUploadsSlotIdentityWithEachVertex)
    {
        auto network = std::make_shared<MeshNetwork>();
        const auto first = triangle(0.3F, { 1, 0, 0 });
        const auto second = triangle(0.8F, { 0, 1, 0 });
        network->add_slot("first", make_mesh(first, { 0, 1, 2 }));
        network->add_slot("second", make_mesh(second, { 0, 1, 2 }));
        attach(network);

        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig {
            .target_window = window,
            .polygon_mode = Portal::Graphics::PolygonMode::LINE,
            .triangulate = true });
        buffer->process_default();

        const auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        EXPECT_TRUE(render->is_triangulate());
        EXPECT_EQ(render->get_config().shader_path, "mesh_network.vert.spv");
        const auto& bindings = render->get_config().bindings;
        EXPECT_NE(bindings.find("modelMatrices"), bindings.end());
        const auto slot = bindings.find("slotIndices");
        ASSERT_NE(slot, bindings.end());
        EXPECT_EQ(slot->second.set, 0U);
        EXPECT_EQ(slot->second.binding, 2U);
        EXPECT_EQ(slot->second.type, vk::DescriptorType::eStorageBuffer);

        const auto layout = buffer->get_vertex_layout();
        ASSERT_TRUE(layout.has_value());
        EXPECT_EQ(layout->stride_bytes, sizeof(MeshVertex) + 2 * sizeof(float));
        ASSERT_EQ(layout->attributes.size(), 9U);
        EXPECT_EQ(layout->attributes[6].offset_in_vertex, offsetof(MeshVertex, group));
        EXPECT_EQ(layout->attributes[7].offset_in_vertex, sizeof(MeshVertex));
        EXPECT_EQ(layout->attributes[8].offset_in_vertex, sizeof(MeshVertex) + sizeof(float));
        EXPECT_EQ(layout->vertex_count, 6U);

        struct MilledSourceVertex {
            MeshVertex mesh;
            float slot_low;
            float slot_high;
        };
        static_assert(sizeof(MilledSourceVertex) == sizeof(MeshVertex) + 2 * sizeof(float));
        const auto bytes = read_vertices(6U * sizeof(MilledSourceVertex));
        std::vector<MilledSourceVertex> uploaded(6);
        std::memcpy(uploaded.data(), bytes.data(), bytes.size());
        for (size_t i = 0; i < 3; ++i) {
            EXPECT_EQ(std::memcmp(&uploaded[i].mesh, &first[i], sizeof(MeshVertex)), 0);
            EXPECT_FLOAT_EQ(uploaded[i].slot_low, 0.0F);
            EXPECT_FLOAT_EQ(uploaded[i].slot_high, 0.0F);
            EXPECT_EQ(std::memcmp(&uploaded[i + 3].mesh, &second[i], sizeof(MeshVertex)), 0);
            EXPECT_FLOAT_EQ(uploaded[i + 3].slot_low, 1.0F);
            EXPECT_FLOAT_EQ(uploaded[i + 3].slot_high, 0.0F);
        }
    }

    TEST_F(MeshNetworkBufferDeviceTest, DefaultTextureBindingRegistersTheNetworkSamplerSlot)
    {
        auto network = std::make_shared<MeshNetwork>();
        network->add_slot("textured", make_mesh(triangle(0.3F, { 1, 1, 1 }), { 0, 1, 2 }));
        attach(network);

        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig {
            .target_window = window,
            .default_texture_binding = "albedoMap" });

        const auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        const auto& config = render->get_config();
        EXPECT_EQ(config.shader_path, "mesh_network.vert.spv");
        const auto sampler = config.bindings.find("albedoMap");
        ASSERT_NE(sampler, config.bindings.end());
        EXPECT_EQ(sampler->second.set, 0U);
        EXPECT_EQ(sampler->second.binding, 3U);
        EXPECT_EQ(sampler->second.type, vk::DescriptorType::eCombinedImageSampler);
    }

    /** A realized skinned triangle whose one joint sits away from where it was bound. */
    class MeshNetworkRestPoseTest
        : public MeshNetworkBufferDeviceTest,
          public ::testing::WithParamInterface<MeshPartPlacement> { };

    TEST_P(MeshNetworkRestPoseTest, ASkinWithoutAMotionIsDrawnInTheAssemblysPose)
    {
        const glm::vec3 raised(0.0F, 0.5F, 0.0F);
        auto assembly = std::make_shared<Kakshya::MeshAssemblyContainer>();
        Kakshya::MeshSkin skin;
        skin.inverse_bind = { glm::mat4(1.0F) };
        skin.add_vertices(3, { { 0U, 1.0F } });
        Kakshya::MeshAssemblySource source {
            .geometry = *make_mesh(triangle(0.2F, glm::vec3(1.0F)), { 0, 1, 2 })->get_mesh_data(),
            .name = "tri"
        };
        source.facets.set(std::make_shared<const Kakshya::MeshSkin>(std::move(skin)));
        const auto held = assembly->add_source(std::move(source));
        const auto joint = assembly->add_placement({ .name = "joint",
            .local = glm::translate(glm::mat4(1.0F), raised) });
        ASSERT_TRUE(joint.has_value());
        const auto skeleton = assembly->add_skeleton({ *joint });
        ASSERT_TRUE(skeleton.has_value());
        ASSERT_TRUE(assembly->add_placement({ .name = "body", .source = held, .skeleton = *skeleton }).has_value());
        Kriya::MeshAssemblyRealizeOptions options;
        options.placement = [](const auto&) { return GetParam(); };
        const auto realized = Kriya::MeshAssemblyRealization::create(assembly, options);
        ASSERT_NE(realized, nullptr);
        const auto& part = realized->parts().front();
        const auto slot = static_cast<uint32_t>(part.rows.size() - 1);

        network = part.network;
        buffer = part.network_buffer;
        network->process_batch(1);
        service->initialize_buffer(buffer);
        buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig { .target_window = window });
        auto root = std::make_shared<Buffers::RootGraphicsBuffer>();
        root->initialize();
        root->add_child_buffer(buffer);
        root->process_default();

        const auto palette = buffer->get_slot_palette(slot);
        ASSERT_EQ(palette.size(), 1U);
        EXPECT_EQ(glm::vec3(palette[0][3]), raised);
        const auto& rest = network->get_slot(slot).node->get_mesh_vertices();
        const auto bytes = read_vertices(rest.size() * sizeof(Kakshya::MeshVertex));
        for (size_t v = 0; v < rest.size(); ++v) {
            Kakshya::MeshVertex drawn;
            std::memcpy(&drawn, bytes.data() + v * sizeof(drawn), sizeof(drawn));
            EXPECT_NEAR(drawn.position.x, rest[v].position.x + raised.x, 1e-5F) << v;
            EXPECT_NEAR(drawn.position.y, rest[v].position.y + raised.y, 1e-5F) << v;
        }
    }

    TEST_P(MeshNetworkRestPoseTest, NewGeometryAndThenANewPaletteAreEachSkinnedOnTheCycleAfterThem)
    {
        const glm::vec3 raised(0.0F, 0.5F, 0.0F);
        const glm::vec3 shift(0.25F, 0.0F, 0.0F);
        const glm::vec3 lifted(0.0F, 0.0F, 1.5F);
        auto assembly = std::make_shared<Kakshya::MeshAssemblyContainer>();
        Kakshya::MeshSkin skin;
        skin.inverse_bind = { glm::mat4(1.0F) };
        skin.add_vertices(3, { { 0U, 1.0F } });
        Kakshya::MeshAssemblySource source {
            .geometry = *make_mesh(triangle(0.2F, glm::vec3(1.0F)), { 0, 1, 2 })->get_mesh_data(),
            .name = "tri"
        };
        source.facets.set(std::make_shared<const Kakshya::MeshSkin>(std::move(skin)));
        const auto held = assembly->add_source(std::move(source));
        const auto joint = assembly->add_placement({ .name = "joint",
            .local = glm::translate(glm::mat4(1.0F), raised) });
        ASSERT_TRUE(joint.has_value());
        const auto skeleton = assembly->add_skeleton({ *joint });
        ASSERT_TRUE(skeleton.has_value());
        ASSERT_TRUE(assembly->add_placement({ .name = "body", .source = held, .skeleton = *skeleton }).has_value());
        Kriya::MeshAssemblyRealizeOptions options;
        options.placement = [](const auto&) { return GetParam(); };
        const auto realized = Kriya::MeshAssemblyRealization::create(assembly, options);
        ASSERT_NE(realized, nullptr);
        const auto& part = realized->parts().front();
        const auto slot = static_cast<uint32_t>(part.rows.size() - 1);

        network = part.network;
        buffer = part.network_buffer;
        network->process_batch(1);
        service->initialize_buffer(buffer);
        buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig { .target_window = window });
        auto root = std::make_shared<Buffers::RootGraphicsBuffer>();
        root->initialize();
        root->add_child_buffer(buffer);
        root->process_default();

        const auto expect_drawn = [&](const std::vector<Kakshya::MeshVertex>& rest, const glm::vec3& by, const char* when) {
            const auto bytes = read_vertices(rest.size() * sizeof(Kakshya::MeshVertex));
            for (size_t v = 0; v < rest.size(); ++v) {
                Kakshya::MeshVertex drawn;
                std::memcpy(&drawn, bytes.data() + v * sizeof(drawn), sizeof(drawn));
                EXPECT_NEAR(glm::length(drawn.position - (rest[v].position + by)), 0.0F, 1e-5F) << when << ", vertex " << v;
            }
        };

        const auto first = network->get_slot(slot).node->get_mesh_vertices();
        expect_drawn(first, raised, "as realized");

        auto moved = first;
        for (auto& vertex : moved) {
            vertex.position += shift;
        }
        network->get_slot(slot).node->set_mesh_vertices(moved);
        root->process_default();
        expect_drawn(moved, raised, "after new geometry");

        ASSERT_TRUE(buffer->set_slot_palette(slot, { glm::translate(glm::mat4(1.0F), lifted) }));
        root->process_default();
        expect_drawn(moved, lifted, "after a new palette");
    }

    /** A skinned subdivision surface, whose finer mesh is made on the device from the deformed coarse one. */
    class MeshNetworkSubdivisionTest : public MeshNetworkBufferDeviceTest { };

    TEST_F(MeshNetworkSubdivisionTest, ASkinnedCoarseMeshIsRefinedAfterItMoves)
    {
        const glm::mat4 moved = glm::rotate(glm::translate(glm::mat4(1.0F), glm::vec3(0.0F, 0.5F, 0.0F)),
            0.7F, glm::vec3(0.0F, 0.0F, 1.0F));
        const std::vector<glm::vec3> corners {
            { 0.0F, 0.0F, 0.0F }, { 0.4F, 0.0F, 0.0F }, { 0.4F, 0.4F, 0.0F }, { 0.0F, 0.4F, 0.0F },
            { 0.0F, 0.0F, 0.4F }, { 0.4F, 0.0F, 0.4F }, { 0.4F, 0.4F, 0.4F }, { 0.0F, 0.4F, 0.4F }
        };
        auto cube = Kakshya::MeshData::from_positions(corners,
            Kakshya::FaceList { .sizes = { 4, 4, 4, 4, 4, 4 },
                .corners = { 0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 3, 7, 6, 2, 0, 4, 7, 3, 1, 2, 6, 5 } });
        ASSERT_TRUE(cube.has_value());

        auto assembly = std::make_shared<Kakshya::MeshAssemblyContainer>();
        Kakshya::MeshSkin skin;
        skin.inverse_bind = { glm::mat4(1.0F) };
        skin.add_vertices(corners.size(), { { 0U, 1.0F } });
        Kakshya::MeshAssemblySource source { .geometry = std::move(*cube), .name = "cube" };
        source.facets.set(std::make_shared<const Kakshya::MeshSkin>(std::move(skin)));
        source.facets.set(Kakshya::MeshAssemblySubdivision {});
        const auto held = assembly->add_source(std::move(source));
        const auto joint = assembly->add_placement({ .name = "joint", .local = moved });
        const auto skeleton = assembly->add_skeleton({ *joint });
        ASSERT_TRUE(assembly->add_placement({ .name = "body", .source = held, .skeleton = *skeleton }).has_value());

        Kriya::MeshAssemblyRealizeOptions options;
        options.partition = [](const auto&, size_t) { return Kakshya::MeshAssemblyPartKey { .key = 0, .instanced = true }; };
        const auto realized = Kriya::MeshAssemblyRealization::create(assembly, options);
        ASSERT_NE(realized, nullptr);
        const auto& part = realized->parts().front();
        ASSERT_EQ(part.instances, nullptr) << "a deformed subdivision surface needs vertices of its own";
        network = part.network;
        buffer = part.network_buffer;
        network->process_batch(1);
        service->initialize_buffer(buffer);
        buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig { .target_window = window });
        auto root = std::make_shared<Buffers::RootGraphicsBuffer>();
        root->initialize();
        root->add_child_buffer(buffer);
        root->process_default();

        const auto& rest = network->get_slot(0).node->get_mesh_vertices();
        ASSERT_EQ(rest.size(), 98U);
        const auto bytes = read_vertices(rest.size() * sizeof(Kakshya::MeshVertex));
        for (size_t v = 0; v < rest.size(); ++v) {
            Kakshya::MeshVertex drawn;
            std::memcpy(&drawn, bytes.data() + v * sizeof(drawn), sizeof(drawn));
            const auto position = glm::vec3(moved * glm::vec4(rest[v].position, 1.0F));
            const auto normal = glm::mat3(moved) * rest[v].normal;
            for (glm::length_t c = 0; c < 3; ++c) {
                EXPECT_NEAR(drawn.position[c], position[c], 1e-5F) << v;
                EXPECT_NEAR(drawn.normal[c], normal[c], 1e-4F) << v;
            }
            EXPECT_NEAR(glm::dot(drawn.normal, glm::vec3(drawn.tangent)), 0.0F, 1e-4F) << v;
        }
    }

    INSTANTIATE_TEST_SUITE_P(Placements, MeshNetworkRestPoseTest,
        ::testing::Values(MeshPartPlacement::Flat, MeshPartPlacement::Chained));

    class MeshNetworkLayerTest : public MeshNetworkBufferDeviceTest {
    protected:
        void SetUp() override
        {
            MeshNetworkBufferDeviceTest::SetUp();
            if (IsSkipped())
                return;
            auto borrowed = std::shared_ptr<Core::VulkanBackend>(&backend(), [](Core::VulkanBackend*) { });
            loom().shutdown();
            Portal::Graphics::SamplerForge::instance().shutdown();
            Portal::Graphics::get_render_flow().shutdown();
            ASSERT_TRUE(loom().initialize(borrowed));
            ASSERT_TRUE(Portal::Graphics::SamplerForge::instance().initialize(borrowed));
            ASSERT_TRUE(Portal::Graphics::get_render_flow().initialize());
        }

        void TearDown() override
        {
            root.reset();
            MeshNetworkBufferDeviceTest::TearDown();
            table.reset();
            target.reset();
            Portal::Graphics::get_render_flow().shutdown();
            Portal::Graphics::SamplerForge::instance().shutdown();
            loom().shutdown();
        }

        static Portal::Graphics::TextureLoom& loom() { return Portal::Graphics::get_texture_manager(); }

        static std::shared_ptr<Core::VKImage> solid(std::array<uint8_t, 4> color)
        {
            auto image = loom().create_2d(1, 1, Portal::Graphics::ImageFormat::RGBA8, color.data());
            EXPECT_NE(image, nullptr);
            return image;
        }

        /** A joint ahead of two triangles, left then right, each on its own table entry. */
        void attach_joint_and_two_meshes(const glm::vec3& color = glm::vec3(1.0F))
        {
            auto net = std::make_shared<MeshNetwork>();
            net->add_slot("joint", nullptr);
            net->add_slot("left", make_mesh(triangle(0.2F, color), { 0, 1, 2 }), 0U);
            net->add_slot("right", make_mesh(triangle(0.8F, color), { 0, 1, 2 }), 0U);
            net->get_slot(1).local_transform[3] = glm::vec4(-0.5F, 0.0F, 0.0F, 1.0F);
            net->get_slot(2).local_transform[3] = glm::vec4(0.5F, 0.0F, 0.0F, 1.0F);
            net->process_batch(1);

            table = Buffers::LayerTable::create({
                { { solid({ 255, 0, 0, 255 }) }, {} },
                { { solid({ 0, 255, 0, 255 }) }, {} },
                { { nullptr }, {} },
            });
            ASSERT_NE(table, nullptr);
            net->set_slot_entry(1, 1);
            net->set_slot_entry(2, 0);
            attach(net);
        }

        [[nodiscard]] const Portal::Graphics::DescriptorBindingInfo* engine_binding(uint32_t binding) const
        {
            const auto& bindings = buffer->get_engine_context().ssbo_bindings;
            const auto found = std::ranges::find_if(bindings, [binding](const auto& held) {
                return held.set == 0 && held.binding == binding;
            });
            return found != bindings.end() ? &*found : nullptr;
        }

        std::vector<uint32_t> uploaded_entries()
        {
            const auto* binding = engine_binding(Buffers::LayerTable::k_entries_binding);
            if (!binding) {
                ADD_FAILURE() << "no entries binding";
                return {};
            }
            return indices_from_bytes(read_raw_buffer(
                binding->buffer_info.buffer, binding->buffer_info.range, binding->buffer_info.offset));
        }

        /** Draw one cycle into a 64 pixel square target and read it back. */
        std::vector<uint8_t> draw(const std::string& fragment = {}, bool milled = false)
        {
            target = loom().create_image_target({ .width = 64, .height = 64, .depth = true });
            EXPECT_NE(target, nullptr);

            MeshNetworkBuffer::RenderConfig config;
            config.target_images = { target };
            config.fragment_shader = fragment;
            config.triangulate = milled;
            buffer->set_layer_table(table);
            buffer->setup_rendering(config);
            if (lit_by) {
                Nexus::bind_influence_block(buffer->get_render_processor())(*lit_by);
            }

            root = std::make_shared<Buffers::RootGraphicsBuffer>();
            root->initialize();
            root->add_child_buffer(buffer);
            root->process_default();
            Buffers::PresentProcessor presenter;
            presenter.processing_function(root);

            std::vector<uint8_t> pixels(64U * 64U * 4U);
            loom().download_data(target->image(), pixels.data(), pixels.size());
            return pixels;
        }

        static std::array<uint8_t, 4> at(const std::vector<uint8_t>& pixels, uint32_t x, uint32_t y)
        {
            const size_t offset = (static_cast<size_t>(y) * 64U + x) * 4U;
            return { pixels[offset], pixels[offset + 1], pixels[offset + 2], pixels[offset + 3] };
        }

        std::shared_ptr<Buffers::LayerTable> table;
        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::shared_ptr<Buffers::RootGraphicsBuffer> root;
        std::optional<Nexus::InfluenceBlock> lit_by;
    };

    TEST_F(MeshNetworkLayerTest, ATableDeclaresItsBindingsAndTakesTheLayeredShader)
    {
        attach_joint_and_two_meshes();
        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->set_layer_table(table);
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig { .target_window = window });

        const auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        EXPECT_EQ(buffer->get_layer_table(), table);

        LayerDraw::expect_table_declared(render->get_config(), *table);
        const auto& bindings = render->get_config().bindings;
        ASSERT_TRUE(bindings.contains("slotEntries"));
        EXPECT_EQ(bindings.at("slotEntries").binding, Buffers::LayerTable::k_entries_binding);
        EXPECT_FALSE(bindings.contains("diffuseTex"));
    }

    TEST_F(MeshNetworkLayerTest, ATableReplacesSlotTextures)
    {
        attach_joint_and_two_meshes();
        network->set_slot_texture(1, solid({ 9, 9, 9, 255 }));
        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->set_layer_table(table);
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig { .target_window = window });

        EXPECT_FALSE(buffer->get_render_processor()->get_config().bindings.contains("diffuseTex"));
    }

    TEST_F(MeshNetworkLayerTest, EntriesFollowTheSlotsThatHaveGeometry)
    {
        attach_joint_and_two_meshes();
        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->set_layer_table(table);
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig { .target_window = window });

        EXPECT_EQ(uploaded_entries(), (std::vector<uint32_t> { 1, 0 }));
    }

    TEST_F(MeshNetworkLayerTest, AssigningASlotAnotherEntryUploadsItOnTheNextCycle)
    {
        attach_joint_and_two_meshes();
        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->set_layer_table(table);
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig { .target_window = window });

        network->set_slot_entry(2, 2);
        EXPECT_EQ(uploaded_entries(), (std::vector<uint32_t> { 1, 0 }));
        buffer->process_default();

        EXPECT_EQ(uploaded_entries(), (std::vector<uint32_t> { 1, 2 }));
    }

    class MeshNetworkUvSetTest
        : public MeshNetworkLayerTest,
          public ::testing::WithParamInterface<bool> { };

    TEST_P(MeshNetworkUvSetTest, EachSlotReadsAMapThroughItsOwnSets)
    {
        attach_joint_and_two_meshes();
        table = LayerDraw::red_green_through_set(3);
        ASSERT_NE(table, nullptr);
        network->set_slot_entry(1, 0);
        auto red = std::make_shared<Kakshya::MeshAssemblyVertexSets>();
        red->uvs.assign(3, std::vector<glm::vec2>(3, { 0.25F, 0.5F }));
        network->get_slot(1).vertex_sets = red;
        network->get_slot(2).vertex_sets = LayerDraw::green_third_set(3);

        const auto pixels = draw({}, GetParam());

        EXPECT_EQ(at(pixels, 16, 32), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
        EXPECT_EQ(at(pixels, 48, 32), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
    }

    INSTANTIATE_TEST_SUITE_P(Milling, MeshNetworkUvSetTest, ::testing::Bool());

    TEST_F(MeshNetworkLayerTest, ATableGivenAfterRenderingIsSetUpIsNotTaken)
    {
        attach_joint_and_two_meshes();
        setup_rendering();

        buffer->set_layer_table(table);

        EXPECT_EQ(buffer->get_layer_table(), nullptr);
        EXPECT_FALSE(LayerDraw::reads_records_of(buffer->get_render_processor()->get_config(), *table));
        EXPECT_EQ(engine_binding(Buffers::LayerTable::k_entries_binding), nullptr);
    }

    TEST_F(MeshNetworkLayerTest, EachSlotDrawsTheImageOfItsOwnEntry)
    {
        attach_joint_and_two_meshes();

        const auto pixels = draw();

        const auto left = at(pixels, 16, 32);
        EXPECT_EQ(left[0], 0U);
        EXPECT_EQ(left[1], 255U);
        const auto right = at(pixels, 48, 32);
        EXPECT_EQ(right[0], 255U);
        EXPECT_EQ(right[1], 0U);
    }

    /** Two slots of a black surface that gives off green, in the dark. */
    class MeshNetworkSurfaceGlowTest
        : public MeshNetworkLayerTest,
          public ::testing::WithParamInterface<std::pair<const char*, bool>> { };

    TEST_P(MeshNetworkSurfaceGlowTest, EverySlotGivesOffItsEmissionUnlessUnlit)
    {
        const auto [fragment, unlit] = GetParam();
        auto values = LayerDraw::surface_values();
        values[0] = { 0.0F, 0.0F, 0.0F, 1.0F };
        values[1] = { 0.0F, 0.5F, 0.0F, 0.5F };
        values[2] = { 0.0F, 1.0F, 0.0F, 0.0F };
        values[15] = { 1.0F, 1.0F, unlit ? 1.0F : 0.0F, 0.0F };
        attach_joint_and_two_meshes();
        table = Buffers::LayerTable::create({ { LayerDraw::surface_images(), values } });
        ASSERT_NE(table, nullptr);
        network->set_slot_entry(1, 0);
        if (!std::string_view(fragment).empty()) {
            lit_by.emplace();
            lit_by->radius = 0.0F;
        }

        const auto pixels = draw(fragment);

        for (const uint32_t x : { 16U, 48U }) {
            if (unlit) {
                EXPECT_EQ(at(pixels, x, 32)[1], 0U) << x;
            } else {
                EXPECT_GT(at(pixels, x, 32)[1], 60U) << x;
            }
        }
    }

    INSTANTIATE_TEST_SUITE_P(Surfaces, MeshNetworkSurfaceGlowTest,
        ::testing::Values(std::pair { "", false }, std::pair { "", true },
            std::pair { "mesh_network_lit.frag.spv", false }, std::pair { "mesh_network_lit.frag.spv", true }));

    TEST_F(MeshNetworkLayerTest, ANetworksTableDrawsABufferGivenNone)
    {
        attach_joint_and_two_meshes();
        network->set_layer_table(table);
        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig { .target_window = window });

        EXPECT_EQ(buffer->get_layer_table(), table);
        EXPECT_TRUE(buffer->get_render_processor()->get_config().bindings.contains("slotEntries"));
    }

    TEST_F(MeshNetworkLayerTest, ASlotTextureOfTheCallersSetsTheNetworksTableAside)
    {
        attach_joint_and_two_meshes();
        network->set_layer_table(table);
        network->set_slot_texture(1, solid({ 9, 9, 9, 255 }));
        window = std::make_shared<ScriptedWindow>(320, 240);
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig { .target_window = window });

        EXPECT_EQ(buffer->get_layer_table(), nullptr);
        EXPECT_TRUE(buffer->get_render_processor()->get_config().bindings.contains("diffuseTex"));
    }

    TEST_F(MeshNetworkLayerTest, ANamedTextureBindingGivesEachSlotItsEntrysImage)
    {
        attach_joint_and_two_meshes();
        network->set_layer_table(table);
        window = std::make_shared<ScriptedWindow>(320, 240);
        MeshNetworkBuffer::RenderConfig config;
        config.target_window = window;
        config.default_texture_binding = "diffuseTex";
        buffer->setup_rendering(config);

        EXPECT_EQ(buffer->get_layer_table(), nullptr);
        EXPECT_NE(network->get_slot(1).diffuse_texture, nullptr);
        EXPECT_NE(network->get_slot(2).diffuse_texture, nullptr);
    }

    TEST_F(MeshNetworkLayerTest, ASlotWhoseEntryHasNoImageDrawsItsVertexColor)
    {
        attach_joint_and_two_meshes({ 0.0F, 0.0F, 1.0F });
        network->set_slot_entry(2, 2);
        buffer->process_default();

        const auto pixels = draw();

        const auto right = at(pixels, 48, 32);
        EXPECT_EQ(right[0], 0U);
        EXPECT_EQ(right[1], 0U);
        EXPECT_EQ(right[2], 255U);
    }

    TEST_F(MeshNetworkLayerTest, ReassigningASlotRedrawsItsTarget)
    {
        attach_joint_and_two_meshes();
        auto pixels = draw();

        network->set_slot_entry(2, 1);
        root->process_default();
        Buffers::PresentProcessor presenter;
        presenter.processing_function(root);
        loom().download_data(target->image(), pixels.data(), pixels.size());

        const auto right = at(pixels, 48, 32);
        EXPECT_EQ(right[0], 0U);
        EXPECT_EQ(right[1], 255U);
    }

    TEST_F(MeshNetworkLayerTest, TheLitLayeredShaderLightsTheImageOfTheEntry)
    {
        attach_joint_and_two_meshes();
        Nexus::InfluenceBlock influence;
        influence.position = { 0.5F, 0.0F, 0.5F };
        influence.color = { 1.0F, 1.0F, 1.0F };
        influence.radius = 5.0F;
        lit_by = influence;

        const auto pixels = draw("mesh_network_lit.frag.spv");

        const auto right = at(pixels, 48, 32);
        EXPECT_GT(right[0], 120U);
        EXPECT_GT(right[0], right[1] + 60);
    }

#if defined(MAYAFLUX_TEST_NATIVE_WINDOWS)

    class MeshNetworkBufferPresentationTest : public PresentingVulkanTest {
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

            window = make_window({ 0.0F, 0.0F, 0.0F, 1.0F });
            ASSERT_NE(window, nullptr);
            ASSERT_TRUE(backend().register_window(window));
            service = Registry::BackendRegistry::instance()
                          .get_service<Registry::Service::BufferService>();
            ASSERT_NE(service, nullptr);

            network = std::make_shared<MeshNetwork>();
            auto left = make_mesh(triangle(0.2F, { 1, 0, 0 }), { 0, 1, 2 });
            auto right = make_mesh(triangle(0.8F, { 0, 1, 0 }), { 0, 1, 2 });
            network->add_slot("left", left);
            network->add_slot("right", right);
            network->get_slot(0).local_transform[3] = glm::vec4(-0.5F, 0.0F, 0.0F, 1.0F);
            network->get_slot(1).local_transform[3] = glm::vec4(0.5F, 0.0F, 0.0F, 1.0F);
            network->process_batch(1);

            buffer = std::make_shared<MeshNetworkBuffer>(network);
            service->initialize_buffer(buffer);
            ASSERT_TRUE(buffer->is_initialized());
            buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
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

        std::array<uint8_t, 4> pixel_at_ndc(float x, float y)
        {
            auto* display = Registry::BackendRegistry::instance()
                                .get_service<Registry::Service::DisplayService>();
            EXPECT_NE(display, nullptr);
            if (!display)
                return {};

            uint32_t width = 0;
            uint32_t height = 0;
            display->get_swapchain_extent(window, width, height);
            std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 4);
            if (pixels.empty())
                return {};
            EXPECT_TRUE(display->readback_swapchain_region(
                window, pixels.data(), 0, 0, width, height, pixels.size()));

            const auto px = std::min(static_cast<uint32_t>((x + 1.0F) * 0.5F * width), width - 1);
            const auto py = std::min(static_cast<uint32_t>((1.0F - y) * 0.5F * height), height - 1);
            const size_t offset = (static_cast<size_t>(py) * width + px) * 4;
            return { pixels[offset], pixels[offset + 1], pixels[offset + 2], pixels[offset + 3] };
        }

        uint8_t max_channel_near_ndc(float x, float y, size_t channel)
        {
            uint8_t result = 0;
            for (const float dx : { -0.006F, 0.0F, 0.006F }) {
                for (const float dy : { -0.006F, 0.0F, 0.006F })
                    result = std::max(result, pixel_at_ndc(x + dx, y + dy)[channel]);
            }
            return result;
        }

        std::shared_ptr<Core::Window> window;
        std::shared_ptr<MeshNetwork> network;
        std::shared_ptr<MeshNetworkBuffer> buffer;
        std::shared_ptr<Buffers::RootGraphicsBuffer> root;
        Registry::Service::BufferService* service {};
        bool foundry_ready {};
        bool compute_ready {};
        bool flow_ready {};
    };

    MAYAFLUX_TEST_WITH(TEST_F, MeshNetworkBufferPresentationTest, DefaultShadersDrawSlotColorsAtTheirUploadedWorldTransforms, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
    {
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig { .target_window = window });
        const auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        EXPECT_EQ(render->get_config().shader_path, "mesh_network.vert.spv");

        root->process_default();
        Buffers::PresentProcessor presenter;
        presenter.processing_function(root);

        const auto left = pixel_at_ndc(-0.5F, 0.0F);
        EXPECT_GT(left[2], 200U);
        EXPECT_LT(left[1], 40U);
        EXPECT_LT(left[0], 40U);
        const auto right = pixel_at_ndc(0.5F, 0.0F);
        EXPECT_LT(right[0], 40U);
        EXPECT_GT(right[1], 200U);
        EXPECT_LT(right[2], 40U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, MeshNetworkBufferPresentationTest, AnInfluenceInFrontOfASurfaceLightsIt, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
    {
        MeshNetworkBuffer::RenderConfig config;
        config.target_window = window;
        config.fragment_shader = "mesh_network_lit.frag.spv";
        buffer->setup_rendering(config);
        const auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        Nexus::InfluenceBlock influence;
        influence.position = { -0.5F, 0.0F, 0.5F };
        influence.color = { 1.0F, 1.0F, 1.0F };
        influence.radius = 5.0F;
        Nexus::bind_influence_block(render)(influence);

        root->process_default();
        Buffers::PresentProcessor presenter;
        presenter.processing_function(root);

        const auto left = pixel_at_ndc(-0.5F, 0.0F);
        EXPECT_GT(left[2], 200U);
        EXPECT_GT(left[1], 80U);
        EXPECT_LT(left[1], 150U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, MeshNetworkBufferPresentationTest, AConeTurnedAwayLeavesASurfaceUnlit, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
    {
        MeshNetworkBuffer::RenderConfig config;
        config.target_window = window;
        config.fragment_shader = "mesh_network_lit.frag.spv";
        buffer->setup_rendering(config);
        const auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        Nexus::InfluenceBlock influence;
        influence.position = { -0.5F, 0.0F, 0.5F };
        influence.color = { 0.0F, 1.0F, 0.0F };
        influence.radius = 5.0F;
        influence.direction = { 0.0F, 0.0F, 1.0F };
        influence.cone_outer = 0.5F;
        Nexus::bind_influence_block(render)(influence);

        root->process_default();
        ASSERT_TRUE(render->is_pipeline_ready());
        Buffers::PresentProcessor presenter;
        presenter.processing_function(root);

        const auto left = pixel_at_ndc(-0.5F, 0.0F);
        EXPECT_LT(left[2], 40U);
        EXPECT_LT(left[1], 40U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, MeshNetworkBufferPresentationTest, AttenuationDividesWhatArrives, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
    {
        MeshNetworkBuffer::RenderConfig config;
        config.target_window = window;
        config.fragment_shader = "mesh_network_lit.frag.spv";
        buffer->setup_rendering(config);
        const auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        Nexus::InfluenceBlock influence;
        influence.position = { -0.5F, 0.0F, 0.5F };
        influence.color = { 0.0F, 1.0F, 0.0F };
        influence.radius = 5.0F;
        influence.attenuation = { 100.0F, 0.0F, 0.0F };
        Nexus::bind_influence_block(render)(influence);

        root->process_default();
        Buffers::PresentProcessor presenter;
        presenter.processing_function(root);

        EXPECT_LT(pixel_at_ndc(-0.5F, 0.0F)[1], 40U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, MeshNetworkBufferPresentationTest, AnInfluenceListLightsASurfaceWithEveryPlace, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
    {
        MeshNetworkBuffer::RenderConfig config;
        config.target_window = window;
        config.fragment_shader = "mesh_network_lit.frag.spv";
        buffer->setup_rendering(config);
        const auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        const Nexus::InfluenceList list(4);
        list.bind(render);

        Nexus::InfluenceBlock influence;
        influence.radius = 0.8F;
        influence.position = { -0.5F, 0.0F, 0.5F };
        const auto over_left = list.target();
        over_left(influence);
        influence.position = { 0.5F, 0.0F, 0.5F };
        const auto over_right = list.target();
        over_right(influence);

        root->process_default();
        Buffers::PresentProcessor presenter;
        presenter.processing_function(root);

        EXPECT_GT(pixel_at_ndc(-0.5F, 0.0F)[2], 200U);
        EXPECT_GT(pixel_at_ndc(0.5F, 0.0F)[1], 200U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, MeshNetworkBufferPresentationTest, AnInfluenceBehindASurfaceLeavesItUnlit, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
    {
        MeshNetworkBuffer::RenderConfig config;
        config.target_window = window;
        config.fragment_shader = "mesh_network_lit.frag.spv";
        buffer->setup_rendering(config);
        const auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        Nexus::InfluenceBlock influence;
        influence.position = { -0.5F, 0.0F, -0.5F };
        influence.color = { 0.0F, 1.0F, 0.0F };
        influence.radius = 5.0F;
        Nexus::bind_influence_block(render)(influence);

        root->process_default();
        ASSERT_TRUE(render->is_pipeline_ready());
        Buffers::PresentProcessor presenter;
        presenter.processing_function(root);

        const auto left = pixel_at_ndc(-0.5F, 0.0F);
        EXPECT_LT(left[2], 40U);
        EXPECT_LT(left[1], 40U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, MeshNetworkBufferPresentationTest, MilledLineModeDrawsWireframesForEachTransformedSlot, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
    {
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig {
            .target_window = window,
            .polygon_mode = Portal::Graphics::PolygonMode::LINE,
            .triangulate = true });
        auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        EXPECT_EQ(render->get_config().shader_path, "mesh_network.vert.spv");

        root->process_default();
        Buffers::PresentProcessor presenter;
        presenter.processing_function(root);
        EXPECT_EQ(render->milled_vertex_count(), 6U);

        EXPECT_GT(max_channel_near_ndc(-0.5F, -0.25F, 2), 200U);
        EXPECT_GT(max_channel_near_ndc(0.5F, -0.25F, 1), 200U);
        const auto left_interior = pixel_at_ndc(-0.5F, 0.0F);
        EXPECT_LT(left_interior[0], 40U);
        EXPECT_LT(left_interior[1], 40U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, MeshNetworkBufferPresentationTest, MilledPointModeDrawsVertexMarkersForEachTransformedSlot, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
    {
        buffer->setup_rendering(MeshNetworkBuffer::RenderConfig {
            .target_window = window,
            .polygon_mode = Portal::Graphics::PolygonMode::POINT,
            .triangulate = true });
        auto render = buffer->get_render_processor();
        ASSERT_NE(render, nullptr);
        EXPECT_EQ(render->get_config().shader_path, "mesh_network.vert.spv");
        auto mill_spec = render->get_mill_spec();
        mill_spec.point_scale = 0.12F;
        mill_spec.use_vertex_extent = false;
        render->set_mill_spec(mill_spec);

#if defined(MAYAFLUX_PLATFORM_WINDOWS)
        network->get_slot(0).local_transform[3].z = 0.5F;
        network->get_slot(1).local_transform[3].z = 0.5F;
        network->process_batch(1);
#endif

        root->process_default();
        Buffers::PresentProcessor presenter;
        presenter.processing_function(root);
        EXPECT_EQ(render->milled_vertex_count(), 36U);

        const auto left_marker = pixel_at_ndc(-0.75F, -0.25F);
        EXPECT_GT(left_marker[2], 200U);
        const auto right_marker = pixel_at_ndc(0.25F, -0.25F);
        EXPECT_GT(right_marker[1], 200U);
        const auto left_interior = pixel_at_ndc(-0.5F, 0.0F);
        EXPECT_LT(left_interior[0], 40U);
        EXPECT_LT(left_interior[1], 40U);
    }

#endif

} // namespace
} // namespace MayaFlux::Test
