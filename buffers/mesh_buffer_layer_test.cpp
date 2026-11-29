#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/layer_draw_support.hpp"
#include "network/network_buffer_fixture.hpp"

#include "MayaFlux/Buffers/Geometry/MeshBuffer.hpp"
#include "MayaFlux/Kakshya/NDData/MeshData.hpp"
#include "MayaFlux/Nexus/Pheme/FieldTargets.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::LayerTable;
    using Buffers::MeshBuffer;

    /** A blue square over the middle of the view, facing +z. */
    Kakshya::MeshData blue_square()
    {
        std::vector<Kakshya::MeshVertex> vertices(4);
        vertices[0].position = { -0.5F, -0.5F, 0.0F };
        vertices[1].position = { 0.5F, -0.5F, 0.0F };
        vertices[2].position = { 0.5F, 0.5F, 0.0F };
        vertices[3].position = { -0.5F, 0.5F, 0.0F };
        for (auto& vertex : vertices) {
            vertex.color = { 0.0F, 0.0F, 1.0F, 1.0F };
        }
        const std::vector<uint32_t> indices { 0, 1, 2, 0, 2, 3 };
        return Kakshya::MeshData::from_vertices(vertices, std::span<const uint32_t>(indices)).value();
    }

    class MeshBufferLayerTest : public NetworkBufferDeviceTest {
    protected:
        void SetUp() override
        {
            NetworkBufferDeviceTest::SetUp();
            if (IsSkipped())
                return;
            LayerDraw::start_drawing(backend());
            table = LayerDraw::red_green_none();
            ASSERT_NE(table, nullptr);

            mesh = std::make_shared<MeshBuffer>(blue_square());
            service->initialize_buffer(mesh);
            ASSERT_TRUE(mesh->is_initialized());
            mesh->setup_processors(Buffers::ProcessingToken::GRAPHICS_BACKEND);
            mesh->process_default();
        }

        void TearDown() override
        {
            root.reset();
            if (mesh) {
                if (auto chain = mesh->get_processing_chain()) {
                    if (auto render = mesh->get_render_processor())
                        chain->remove_processor_anywhere(render, mesh);
                }
                mesh->set_default_processor(nullptr);
                if (mesh->is_initialized() && service)
                    service->destroy_buffer(mesh);
            }
            mesh.reset();
            table.reset();
            target.reset();
            LayerDraw::stop_drawing();
            NetworkBufferDeviceTest::TearDown();
        }

        void set_up_rendering(const std::string& fragment = {})
        {
            target = LayerDraw::square_target();
            MeshBuffer::RenderConfig config;
            config.target_images = { target };
            config.fragment_shader = fragment;
            mesh->setup_rendering(config);
        }

        std::array<uint8_t, 4> middle_after_a_cycle()
        {
            if (!root) {
                root = std::make_shared<Buffers::RootGraphicsBuffer>();
                root->initialize();
                root->add_child_buffer(mesh);
            }
            return LayerDraw::texel_at(
                LayerDraw::draw_cycle(root, target), LayerDraw::k_extent / 2, LayerDraw::k_extent / 2);
        }

        uint32_t entry_in_draw()
        {
            const auto* binding = LayerDraw::draw_binding(mesh, LayerTable::k_entries_binding);
            if (!binding) {
                ADD_FAILURE() << "no entry binding";
                return ~0U;
            }
            return LayerDraw::first_word(backend(), *binding);
        }

        std::shared_ptr<MeshBuffer> mesh;
        std::shared_ptr<LayerTable> table;
        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::shared_ptr<Buffers::RootGraphicsBuffer> root;
    };

    class MeshBufferLayerShaderTest
        : public MeshBufferLayerTest,
          public ::testing::WithParamInterface<std::pair<const char*, const char*>> { };

    TEST_P(MeshBufferLayerShaderTest, ATableReplacesTheBuiltInShaderWithItsLayeredOne)
    {
        const auto [named, used] = GetParam();
        mesh->set_layer_table(table);

        set_up_rendering(named);

        EXPECT_EQ(mesh->get_render_config().fragment_shader, used);
    }

    INSTANTIATE_TEST_SUITE_P(NamedFragments, MeshBufferLayerShaderTest,
        ::testing::Values(
            std::pair { "", "mesh_layered.frag.spv" },
            std::pair { "triangle.frag.spv", "mesh_layered.frag.spv" },
            std::pair { "mesh_textured.frag.spv", "mesh_layered.frag.spv" },
            std::pair { "triangle_lit.frag.spv", "mesh_layered_lit.frag.spv" },
            std::pair { "mesh_textured_lit.frag.spv", "mesh_layered_lit.frag.spv" },
            std::pair { "point.frag.spv", "point.frag.spv" }));

    TEST_F(MeshBufferLayerTest, ATableDeclaresItsBindingsInPlaceOfTheDiffuseTexture)
    {
        mesh->bind_diffuse_texture(LayerDraw::texel_image({ 9, 9, 9, 255 }));
        mesh->set_layer_table(table);

        set_up_rendering();

        EXPECT_EQ(mesh->get_layer_table(), table);
        const auto& config = mesh->get_render_processor()->get_config();
        LayerDraw::expect_table_declared(config);
        ASSERT_TRUE(config.bindings.contains("slotEntries"));
        EXPECT_EQ(config.bindings.at("slotEntries").binding, LayerTable::k_entries_binding);
        EXPECT_FALSE(config.bindings.contains("diffuseTex"));
    }

    TEST_F(MeshBufferLayerTest, SetupPutsTheRecordsAndTheEntryAmongTheDrawBindings)
    {
        mesh->set_layer_table(table, 1);

        set_up_rendering();

        const auto* records = LayerDraw::draw_binding(mesh, LayerTable::k_records_binding);
        ASSERT_NE(records, nullptr);
        EXPECT_EQ(records->buffer_info.buffer, table->records()->get_buffer());
        EXPECT_EQ(mesh->get_layer_entry(), 1U);
        EXPECT_EQ(entry_in_draw(), 1U);
    }

    TEST_F(MeshBufferLayerTest, AnEntrySetBeforeSetupReachesTheDraw)
    {
        mesh->set_layer_table(table);
        mesh->set_layer_entry(2);

        set_up_rendering();

        EXPECT_EQ(entry_in_draw(), 2U);
    }

    TEST_F(MeshBufferLayerTest, AnEntrySetAfterSetupIsWrittenAtOnce)
    {
        mesh->set_layer_table(table);
        set_up_rendering();

        mesh->set_layer_entry(2);

        EXPECT_EQ(mesh->get_layer_entry(), 2U);
        EXPECT_EQ(entry_in_draw(), 2U);
    }

    TEST_F(MeshBufferLayerTest, ATableGivenAfterRenderingIsSetUpIsNotTaken)
    {
        set_up_rendering();

        mesh->set_layer_table(table);

        EXPECT_EQ(mesh->get_layer_table(), nullptr);
        EXPECT_EQ(LayerDraw::draw_binding(mesh, LayerTable::k_records_binding), nullptr);
    }

    TEST_F(MeshBufferLayerTest, TheMeshDrawsTheImageOfItsEntryAndFollowsAChange)
    {
        mesh->set_layer_table(table);
        set_up_rendering();

        const auto first = middle_after_a_cycle();
        mesh->set_layer_entry(1);
        const auto second = middle_after_a_cycle();

        EXPECT_EQ(first, (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
        EXPECT_EQ(second, (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
    }

    TEST_F(MeshBufferLayerTest, AnEntryWithoutAnImageDrawsTheVertexColor)
    {
        mesh->set_layer_table(table, 2);
        set_up_rendering();

        EXPECT_EQ(middle_after_a_cycle(), (std::array<uint8_t, 4> { 0, 0, 255, 255 }));
    }

    TEST_F(MeshBufferLayerTest, TheLitLayeredShaderLightsTheImageOfTheEntry)
    {
        mesh->set_layer_table(table);
        set_up_rendering("triangle_lit.frag.spv");
        Nexus::InfluenceBlock influence;
        influence.position = { 0.0F, 0.0F, 0.5F };
        influence.color = { 1.0F, 1.0F, 1.0F };
        influence.radius = 5.0F;
        Nexus::bind_influence_block(mesh->get_render_processor())(influence);

        const auto middle = middle_after_a_cycle();

        EXPECT_GT(middle[0], 120U);
        EXPECT_GT(middle[0], middle[1] + 60);
    }

} // namespace
} // namespace MayaFlux::Test
