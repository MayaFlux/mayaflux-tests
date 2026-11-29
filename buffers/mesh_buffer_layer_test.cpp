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

    /** A blue square facing +z, by default over the middle of the view. */
    Kakshya::MeshData blue_square(float center = 0.0F, float half = 0.5F)
    {
        std::vector<Kakshya::MeshVertex> vertices(4);
        vertices[0].position = { center - half, -half, 0.0F };
        vertices[1].position = { center + half, -half, 0.0F };
        vertices[2].position = { center + half, half, 0.0F };
        vertices[3].position = { center - half, half, 0.0F };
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

            mesh = make_square(blue_square());
            ASSERT_NE(mesh, nullptr);
        }

        void TearDown() override
        {
            root.reset();
            release(mesh);
            mesh.reset();
            table.reset();
            target.reset();
            LayerDraw::stop_drawing();
            NetworkBufferDeviceTest::TearDown();
        }

        std::shared_ptr<MeshBuffer> make_square(Kakshya::MeshData data)
        {
            auto square = std::make_shared<MeshBuffer>(std::move(data));
            service->initialize_buffer(square);
            EXPECT_TRUE(square->is_initialized());
            square->setup_processors(Buffers::ProcessingToken::GRAPHICS_BACKEND);
            square->process_default();
            return square;
        }

        void release(const std::shared_ptr<MeshBuffer>& square)
        {
            if (!square)
                return;
            if (auto chain = square->get_processing_chain()) {
                if (auto render = square->get_render_processor())
                    chain->remove_processor_anywhere(render, square);
            }
            square->set_default_processor(nullptr);
            if (square->is_initialized() && service)
                service->destroy_buffer(square);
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

    TEST_F(MeshBufferLayerTest, SettingUpRenderingEnablesDepthForTheMesh)
    {
        set_up_rendering();

        std::ignore = middle_after_a_cycle();

        const auto render = mesh->get_render_processor();
        EXPECT_TRUE(render->draws_with_depth(render->get_render_pipeline_id()));
        EXPECT_TRUE(mesh->needs_depth_attachment());
    }

    TEST_F(MeshBufferLayerTest, ATableDeclaresItsBindingsInPlaceOfTheDiffuseTexture)
    {
        mesh->bind_diffuse_texture(LayerDraw::texel_image({ 9, 9, 9, 255 }));
        mesh->set_layer_table(table);

        set_up_rendering();

        EXPECT_EQ(mesh->get_layer_table(), table);
        const auto& config = mesh->get_render_processor()->get_config();
        LayerDraw::expect_table_declared(config, *table);
        ASSERT_TRUE(config.bindings.contains("slotEntries"));
        EXPECT_EQ(config.bindings.at("slotEntries").binding, LayerTable::k_entries_binding);
        EXPECT_FALSE(config.bindings.contains("diffuseTex"));
    }

    TEST_F(MeshBufferLayerTest, SetupPutsTheEntryAmongTheDrawBindings)
    {
        mesh->set_layer_table(table, 1);

        set_up_rendering();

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
        EXPECT_FALSE(LayerDraw::reads_records_of(mesh->get_render_processor()->get_config(), *table));
        EXPECT_EQ(LayerDraw::draw_binding(mesh, LayerTable::k_entries_binding), nullptr);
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

    TEST_F(MeshBufferLayerTest, MeshesSharingATargetEachReadTheirOwnTable)
    {
        const auto green_table = LayerTable::create({ { { LayerDraw::texel_image({ 0, 255, 0, 255 }) }, {} } });
        ASSERT_NE(green_table, nullptr);
        const auto other = make_square(blue_square(0.75F, 0.2F));
        mesh->set_layer_table(table);
        set_up_rendering();
        other->set_layer_table(green_table);
        MeshBuffer::RenderConfig config;
        config.target_images = { target };
        other->setup_rendering(config);

        root = std::make_shared<Buffers::RootGraphicsBuffer>();
        root->initialize();
        root->add_child_buffer(mesh);
        root->add_child_buffer(other);
        const auto pixels = LayerDraw::draw_cycle(root, target);

        EXPECT_EQ(LayerDraw::texel_at(pixels, 32, 32), (std::array<uint8_t, 4> { 255, 0, 0, 255 }));
        EXPECT_EQ(LayerDraw::texel_at(pixels, 56, 32), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
        root.reset();
        release(other);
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
