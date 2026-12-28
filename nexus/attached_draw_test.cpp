#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../buffers/compute/volume_grid_fixture.hpp"
#include "../support/layer_draw_support.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/Geometry/MeshBuffer.hpp"
#include "MayaFlux/Buffers/Network/InstanceNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Network/MeshNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Shaders/RenderProcessor.hpp"
#include "MayaFlux/Buffers/State/RaymarchBuffer.hpp"
#include "MayaFlux/Buffers/State/RaymarchProcessor.hpp"
#include "MayaFlux/Kinesis/Viewport/ViewTransform.hpp"
#include "MayaFlux/Nexus/Fabric.hpp"
#include "MayaFlux/Nodes/Graphics/MeshWriterNode.hpp"
#include "MayaFlux/Nodes/Network/InstanceNetwork.hpp"
#include "MayaFlux/Nodes/Network/MeshNetwork.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::ProcessingToken;
    using Nexus::Agent;
    using Nexus::AttachConfig;
    using Nexus::Fabric;

    constexpr float k_side = 0.5F;
    constexpr float k_half = 0.2F;
    constexpr int k_drawn = 5;

    enum class Look : uint8_t {
        Mesh,
        MilledMesh,
        MeshNetwork,
        MilledMeshNetwork,
        Instances,
        MilledInstances,
        Volume
    };

    const char* name_of(Look look)
    {
        switch (look) {
        case Look::Mesh:
            return "Mesh";
        case Look::MilledMesh:
            return "MilledMesh";
        case Look::MeshNetwork:
            return "MeshNetwork";
        case Look::MilledMeshNetwork:
            return "MilledMeshNetwork";
        case Look::Instances:
            return "Instances";
        case Look::MilledInstances:
            return "MilledInstances";
        case Look::Volume:
            return "Volume";
        }
        return "Unknown";
    }

    /** A white square facing the eye, left of the middle of the picture. */
    std::vector<Kakshya::MeshVertex> left_square()
    {
        std::vector<Kakshya::MeshVertex> vertices(4);
        vertices[0].position = { -k_side - k_half, -k_half, 0.0F };
        vertices[1].position = { -k_side + k_half, -k_half, 0.0F };
        vertices[2].position = { -k_side + k_half, k_half, 0.0F };
        vertices[3].position = { -k_side - k_half, k_half, 0.0F };
        return vertices;
    }

    const std::vector<uint32_t> k_square_faces { 0, 1, 2, 0, 2, 3 };

    std::shared_ptr<Nodes::GpuSync::MeshWriterNode> square_node()
    {
        const auto vertices = left_square();
        auto node = std::make_shared<Nodes::GpuSync::MeshWriterNode>(vertices.size());
        node->set_mesh(vertices, k_square_faces);
        node->compute_frame();
        return node;
    }

    /**
     * Draws a buffer an Agent is attached to and reads the picture, so a shader that
     * ignores the placement fails here and not only on screen.
     */
    class NexusAttachedDrawTest
        : public VolumeGridDeviceFixture,
          public ::testing::WithParamInterface<Look> {
    protected:
        void SetUp() override
        {
            VolumeGridDeviceFixture::SetUp();
            if (IsSkipped())
                return;
            LayerDraw::start_drawing(backend());
            target = LayerDraw::square_target();
            ASSERT_NE(target, nullptr);
            target->set_continuous(true);
            build(GetParam());
            if (HasFatalFailure())
                return;
            ASSERT_NE(buffer->get_render_processor(), nullptr);

            const auto view = Kinesis::look_at_perspective(
                glm::vec3(0.0F, 0.0F, 3.0F), glm::vec3(0.0F), glm::radians(45.0F), 1.0F, 0.05F, 20.0F);
            const bool volume = GetParam() == Look::Volume;
            buffer->get_render_processor()->set_view_transform(view, !volume,
                volume ? Portal::Graphics::CullMode::FRONT : Portal::Graphics::CullMode::NONE);

            root = std::make_shared<Buffers::RootGraphicsBuffer>();
            root->initialize();
            root->add_child_buffer(buffer);
        }

        void TearDown() override
        {
            const bool drawing = target != nullptr;
            root.reset();
            release();
            target.reset();
            VolumeGridDeviceFixture::TearDown();
            if (drawing)
                LayerDraw::stop_drawing();
        }

        void prepare(const std::shared_ptr<Buffers::VKBuffer>& made)
        {
            buffer = made;
            service->initialize_buffer(buffer);
            ASSERT_TRUE(buffer->is_initialized());
            buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
        }

        void build(Look look)
        {
            Portal::Graphics::RenderConfig config;
            config.target_images = { target };
            config.triangulate = look == Look::MilledMesh || look == Look::MilledMeshNetwork || look == Look::MilledInstances;

            switch (look) {
            case Look::Mesh:
            case Look::MilledMesh: {
                const auto mesh = std::make_shared<Buffers::MeshBuffer>(
                    Kakshya::MeshData::from_vertices(left_square(), std::span<const uint32_t>(k_square_faces)).value());
                prepare(mesh);
                mesh->setup_rendering(config);
                break;
            }
            case Look::MeshNetwork:
            case Look::MilledMeshNetwork: {
                auto network = std::make_shared<Nodes::Network::MeshNetwork>();
                network->add_slot("only", square_node());
                network->process_batch(1);
                const auto meshes = std::make_shared<Buffers::MeshNetworkBuffer>(network);
                prepare(meshes);
                meshes->setup_rendering(config);
                break;
            }
            case Look::Instances:
            case Look::MilledInstances: {
                auto network = std::make_shared<Nodes::Network::InstanceNetwork>();
                network->add_slot("only", square_node());
                const auto instances = std::make_shared<Buffers::InstanceNetworkBuffer>(network);
                prepare(instances);
                instances->setup_rendering(config);
                break;
            }
            case Look::Volume: {
                const glm::vec3 center { -k_side, 0.0F, 0.0F };
                const Kinesis::Lattice3D lattice {
                    .resolution = { 4U, 4U, 4U },
                    .bounds = { .min = center - k_half, .max = center + k_half },
                };
                const auto field = attach({ scalar_decl("density") }, lattice);
                fill(field, "density", 1.0F);
                const auto marcher = std::make_shared<Buffers::RaymarchBuffer>(
                    lattice, [field] { return field->read_handle("density"); }, field->get_field_bytes("density"));
                prepare(marcher);
                marcher->setup_rendering(config);
                marcher->march_processor()->configure({ .absorption = 0.5F, .emission = 10.0F, .cool = glm::vec3(1.0F), .hot = glm::vec3(1.0F) });
                break;
            }
            }
        }

        void release()
        {
            if (!buffer)
                return;
            if (const auto chain = buffer->get_processing_chain()) {
                const auto processors = chain->get_processors(buffer);
                for (const auto& processor : processors)
                    chain->remove_processor_anywhere(processor, buffer);
                if (const auto processor = chain->get_final_processor(buffer))
                    chain->remove_processor_anywhere(processor, buffer);
            }
            buffer->set_default_processor(nullptr);
            buffer->set_processing_chain(nullptr, true);
            if (buffer->is_initialized() && service)
                service->destroy_buffer(buffer);
            buffer.reset();
        }

        /** The brightest channel left and right of the middle, where the square can stand. */
        std::pair<int, int> draw()
        {
            const auto pixels = LayerDraw::draw_cycle(root, target);
            const auto brightness = [&pixels](uint32_t x) {
                const auto texel = LayerDraw::texel_at(pixels, x, LayerDraw::k_extent / 2);
                return static_cast<int>(std::max({ texel[0], texel[1], texel[2] }));
            };
            constexpr uint32_t k_shift = 13;
            return { brightness(LayerDraw::k_extent / 2 - k_shift), brightness(LayerDraw::k_extent / 2 + k_shift) };
        }

        std::shared_ptr<Buffers::VKBuffer> buffer;
        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::shared_ptr<Buffers::RootGraphicsBuffer> root;
        std::shared_ptr<Vruta::TaskScheduler> scheduler = std::make_shared<Vruta::TaskScheduler>(48000);
        std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
        std::shared_ptr<Buffers::BufferManager> manager = std::make_shared<Buffers::BufferManager>();
    };

    TEST_P(NexusAttachedDrawTest, IsDrawnWhereItsAgentGoesAndBackWhereItWasOnceRemoved)
    {
        const auto [left_at_first, right_at_first] = draw();
        ASSERT_GT(left_at_first, k_drawn);
        ASSERT_EQ(right_at_first, 0);

        Fabric fabric(scheduler, events, manager, 1.0F);
        const auto agent = std::make_shared<Agent>(1.0F);
        agent->attach(buffer, { .on_move = AttachConfig::OnMove::Carry });
        ASSERT_TRUE(agent->position().has_value());
        EXPECT_NEAR(agent->position()->x, -k_side, 1e-4F);
        fabric.wire(agent).finalise();

        agent->set({ .position = glm::vec3(k_side, 0.0F, 0.0F) });
        fabric.commit();
        const auto [left_when_moved, right_when_moved] = draw();
        EXPECT_EQ(left_when_moved, 0);
        EXPECT_GT(right_when_moved, k_drawn);

        fabric.remove(agent->id());
        const auto [left_at_last, right_at_last] = draw();
        EXPECT_GT(left_at_last, k_drawn);
        EXPECT_EQ(right_at_last, 0);
    }

    INSTANTIATE_TEST_SUITE_P(Looks, NexusAttachedDrawTest,
        ::testing::Values(Look::Mesh, Look::MilledMesh, Look::MeshNetwork, Look::MilledMeshNetwork,
            Look::Instances, Look::MilledInstances, Look::Volume),
        [](const auto& info) { return std::string(name_of(info.param)); });

}
}
