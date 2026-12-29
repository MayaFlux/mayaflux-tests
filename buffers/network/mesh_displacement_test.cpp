#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/displaced_assembly.hpp"
#include "../../support/scripted_window.hpp"
#include "../../support/vulkan_test_support.hpp"

#include "MayaFlux/Buffers/BufferProcessingChain.hpp"
#include "MayaFlux/Buffers/Network/InstanceNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Network/MeshNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Root/RootGraphicsBuffer.hpp"
#include "MayaFlux/Buffers/Shaders/RenderProcessor.hpp"
#include "MayaFlux/Buffers/Staging/StagingUtils.hpp"
#include "MayaFlux/Kriya/MeshReflow.hpp"
#include "MayaFlux/Kriya/Realization/MeshAssemblyRealization.hpp"
#include "MayaFlux/Nodes/Graphics/MeshWriterNode.hpp"
#include "MayaFlux/Nodes/Network/InstanceNetwork.hpp"
#include "MayaFlux/Nodes/Network/MeshNetwork.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"
#include "MayaFlux/Portal/Graphics/ShaderFoundry.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/BufferService.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::ProcessingToken;

    class MeshDisplacementDeviceTest : public VulkanDeviceTest {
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
            ASSERT_TRUE(s_compute_ready);
            service = Registry::BackendRegistry::instance()
                          .get_service<Registry::Service::BufferService>();
            ASSERT_NE(service, nullptr);
        }

        void TearDown() override
        {
            root.reset();
            if (held) {
                if (auto render = held->get_render_processor()) {
                    if (auto chain = held->get_processing_chain())
                        chain->remove_processor_anywhere(render, held);
                }
                held->set_default_processor(nullptr);
                if (held->is_initialized() && service)
                    service->destroy_buffer(held);
            }
            held.reset();
            window.reset();
        }

        template <typename Buffer>
        void draw(const std::shared_ptr<Buffer>& buffer)
        {
            held = buffer;
            service->initialize_buffer(buffer);
            buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
            window = std::make_shared<ScriptedWindow>(320, 240);
            typename Buffer::RenderConfig config;
            config.target_window = window;
            buffer->setup_rendering(config);
            root = std::make_shared<Buffers::RootGraphicsBuffer>();
            root->initialize();
            root->add_child_buffer(buffer);
            root->process_default();
        }

        std::vector<Kakshya::MeshVertex> records(size_t count)
        {
            std::vector<uint8_t> bytes(held->get_size_bytes());
            Buffers::download_from_gpu(held, bytes.data(), bytes.size());
            std::vector<Kakshya::MeshVertex> out(count);
            std::memcpy(out.data(), bytes.data(), count * sizeof(Kakshya::MeshVertex));
            return out;
        }

        /** One split, whose heights fall on a straight slope, so every normal is the same. */
        static Kriya::MeshAssemblyRealizeOptions once()
        {
            Kriya::MeshAssemblyRealizeOptions options;
            options.subdivision_levels = 1;
            return options;
        }

        /** Each drawn vertex is its rest one raised by the ramp, then placed by @p moved. */
        void expect_ramped(const std::vector<Kakshya::MeshVertex>& rest, const glm::mat4& moved = glm::mat4(1.0F),
            float shift = 0.0F)
        {
            const auto drawn = records(rest.size());
            const glm::vec3 slope = glm::normalize(glm::vec3(-Displaced::k_scale, 0.0F, 1.0F));
            for (size_t v = 0; v < rest.size(); ++v) {
                const float height = Displaced::k_scale * Displaced::ramp(rest[v].position.x - shift + 0.5F);
                const auto position = glm::vec3(moved
                    * glm::vec4(rest[v].position + glm::vec3(0.0F, 0.0F, height), 1.0F));
                const auto normal = glm::mat3(moved) * slope;
                for (glm::length_t c = 0; c < 3; ++c) {
                    EXPECT_NEAR(drawn[v].position[c], position[c], 1e-5F) << v;
                    EXPECT_NEAR(drawn[v].normal[c], normal[c], 1e-4F) << v;
                }
            }
        }

        static inline bool s_foundry_ready {};
        static inline bool s_compute_ready {};
        Registry::Service::BufferService* service {};
        std::shared_ptr<Buffers::VKBuffer> held;
        std::shared_ptr<Buffers::RootGraphicsBuffer> root;
        std::shared_ptr<ScriptedWindow> window;
    };

    TEST_F(MeshDisplacementDeviceTest, ADisplacedSlotIsRaisedOnceHoweverManyCyclesRun)
    {
        const auto realized = Kriya::MeshAssemblyRealization::create(Displaced::assembly(Displaced::square()), once());
        ASSERT_NE(realized, nullptr);
        const auto& part = realized->parts().front();
        part.network->process_batch(1);
        const auto rest = part.network->get_slot(0).node->get_mesh_vertices();
        ASSERT_EQ(rest.size(), 9U);

        draw(part.network_buffer);
        root->process_default();
        root->process_default();

        expect_ramped(rest);
    }

    TEST_F(MeshDisplacementDeviceTest, ASkinnedMeshIsDisplacedAlongTheNormalsItNowHas)
    {
        const glm::mat4 moved = glm::rotate(glm::translate(glm::mat4(1.0F), glm::vec3(0.0F, 0.25F, 0.0F)),
            0.7F, glm::vec3(0.0F, 1.0F, 0.0F));
        const auto realized = Kriya::MeshAssemblyRealization::create(
            Displaced::assembly(Displaced::square(), Displaced::k_scale, 1, moved), once());
        ASSERT_NE(realized, nullptr);
        const auto& part = realized->parts().front();
        part.network->process_batch(1);
        const auto rest = part.network->get_slot(0).node->get_mesh_vertices();

        draw(part.network_buffer);
        root->process_default();

        expect_ramped(rest, moved);
    }

    TEST_F(MeshDisplacementDeviceTest, ANewFrameIsDisplacedFromItsOwnShape)
    {
        const auto realized = Kriya::MeshAssemblyRealization::create(Displaced::assembly(Displaced::square()), once());
        ASSERT_NE(realized, nullptr);
        const auto& part = realized->parts().front();
        part.network->process_batch(1);
        draw(part.network_buffer);

        Kriya::slot_geometry_sink(part.network, 0)(
            std::make_shared<const Kakshya::MeshData>(Displaced::square(2.0F)), Kriya::FrameContext {});
        root->process_default();

        expect_ramped(part.network->get_slot(0).node->get_mesh_vertices(), glm::mat4(1.0F), 2.0F);
    }

    TEST_F(MeshDisplacementDeviceTest, AnInstancedTemplateIsDisplacedOnce)
    {
        auto options = once();
        options.partition = [](const auto&, size_t) { return Kakshya::MeshAssemblyPartKey { .key = 0, .instanced = true }; };
        const auto realized = Kriya::MeshAssemblyRealization::create(
            Displaced::assembly(Displaced::square(), Displaced::k_scale, 2), options);
        ASSERT_NE(realized, nullptr);
        const auto& part = realized->parts().front();
        ASSERT_NE(part.instance_buffer, nullptr);
        part.instances->process_batch(1);
        const auto node = std::dynamic_pointer_cast<Nodes::GpuSync::MeshWriterNode>(
            part.instances->get_slot(0).node);
        ASSERT_NE(node, nullptr);
        const auto rest = node->get_mesh_vertices();

        draw(part.instance_buffer);
        root->process_default();

        expect_ramped(rest);
    }

    TEST_F(MeshDisplacementDeviceTest, AnInstancedTemplateIsRaisedOnceThroughStillCyclesAndFromItsNewShape)
    {
        auto options = once();
        options.partition = [](const auto&, size_t) { return Kakshya::MeshAssemblyPartKey { .key = 0, .instanced = true }; };
        const auto realized = Kriya::MeshAssemblyRealization::create(
            Displaced::assembly(Displaced::square(), Displaced::k_scale, 2), options);
        ASSERT_NE(realized, nullptr);
        const auto& part = realized->parts().front();
        ASSERT_NE(part.instance_buffer, nullptr);
        part.instances->process_batch(1);
        const auto node = std::dynamic_pointer_cast<Nodes::GpuSync::MeshWriterNode>(
            part.instances->get_slot(0).node);
        ASSERT_NE(node, nullptr);

        draw(part.instance_buffer);
        for (int cycle = 0; cycle < 4; ++cycle) {
            part.instances->process_batch(1);
            root->process_default();
        }
        expect_ramped(node->get_mesh_vertices());

        const auto show = Kriya::instance_geometry_sink(part.instances);
        for (const float shift : { 2.0F, 0.0F }) {
            SCOPED_TRACE(shift);
            show(std::make_shared<const Kakshya::MeshData>(Displaced::square(shift)), Kriya::FrameContext {});
            for (int cycle = 0; cycle < 3; ++cycle) {
                part.instances->process_batch(1);
                root->process_default();
            }
            expect_ramped(node->get_mesh_vertices(), glm::mat4(1.0F), shift);
        }
    }

} // namespace
} // namespace MayaFlux::Test
