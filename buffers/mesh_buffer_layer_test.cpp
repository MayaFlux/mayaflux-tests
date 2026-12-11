#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/layer_draw_support.hpp"
#include "network/network_buffer_fixture.hpp"

#include "MayaFlux/Buffers/Geometry/MeshBuffer.hpp"
#include "MayaFlux/Kakshya/NDData/MeshAssemblyData.hpp"
#include "MayaFlux/Kakshya/NDData/MeshData.hpp"
#include "MayaFlux/Kinesis/Radiometry/Prefilter.hpp"
#include "MayaFlux/Nexus/Pheme/FieldTargets.hpp"
#include "MayaFlux/Nexus/Pheme/InfluenceList.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::LayerTable;
    using Buffers::MeshBuffer;

    /** A square facing +z, by default white and over the middle of the view. */
    Kakshya::MeshData facing_square(float center = 0.0F, float half = 0.5F, const glm::vec4& color = glm::vec4(1.0F))
    {
        std::vector<Kakshya::MeshVertex> vertices(4);
        vertices[0].position = { center - half, -half, 0.0F };
        vertices[1].position = { center + half, -half, 0.0F };
        vertices[2].position = { center + half, half, 0.0F };
        vertices[3].position = { center - half, half, 0.0F };
        for (auto& vertex : vertices) {
            vertex.color = color;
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

            mesh = make_square(facing_square());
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
        const auto other = make_square(facing_square(0.75F, 0.2F));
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

    TEST_F(MeshBufferLayerTest, TheVertexColorMultipliesTheImageOfTheEntry)
    {
        release(mesh);
        mesh = make_square(facing_square(0.0F, 0.5F, { 0.0F, 0.0F, 1.0F, 1.0F }));
        mesh->set_layer_table(table);
        set_up_rendering();

        EXPECT_EQ(middle_after_a_cycle(), (std::array<uint8_t, 4> { 0, 0, 0, 255 }));
    }

    TEST_F(MeshBufferLayerTest, ADefaultTableDrawsWithTheBuiltInShaders)
    {
        mesh->set_default_layer_table(table, 1);
        EXPECT_EQ(mesh->get_layer_table(), table);

        set_up_rendering();

        EXPECT_EQ(mesh->get_layer_table(), table);
        EXPECT_EQ(mesh->get_render_config().fragment_shader, "mesh_layered.frag.spv");
        EXPECT_EQ(middle_after_a_cycle(), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
    }

    TEST_F(MeshBufferLayerTest, ADefaultTableGivesANamedTextureBindingTheEntrysImage)
    {
        mesh->set_default_layer_table(table, 1);
        target = LayerDraw::square_target();
        MeshBuffer::RenderConfig config;
        config.target_images = { target };
        config.default_texture_binding = "diffuseTex";
        mesh->setup_rendering(config);

        EXPECT_EQ(mesh->get_layer_table(), nullptr);
        EXPECT_TRUE(mesh->has_diffuse_texture());
        EXPECT_EQ(middle_after_a_cycle(), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
    }

    TEST_F(MeshBufferLayerTest, ACallersTextureIsDrawnInPlaceOfADefaultTable)
    {
        mesh->bind_diffuse_texture(LayerDraw::texel_image({ 0, 0, 255, 255 }));
        mesh->set_default_layer_table(table);

        set_up_rendering();

        EXPECT_EQ(mesh->get_layer_table(), nullptr);
        EXPECT_EQ(middle_after_a_cycle(), (std::array<uint8_t, 4> { 0, 0, 255, 255 }));
    }

    TEST_F(MeshBufferLayerTest, AnEntryWithoutAnImageDrawsTheVertexColor)
    {
        release(mesh);
        mesh = make_square(facing_square(0.0F, 0.5F, { 0.0F, 0.0F, 1.0F, 1.0F }));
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

    /** One entry laid out as an imported material, with a base colour image or none. */
    std::shared_ptr<LayerTable> surface_table(const std::shared_ptr<Core::VKImage>& base,
        const glm::vec4& factor, Kakshya::MeshAssemblyAlpha alpha = Kakshya::MeshAssemblyAlpha::Opaque)
    {
        auto values = LayerDraw::surface_values();
        values[0] = factor;
        values[1] = { 0.0F, 0.0F, 0.0F, 0.5F };
        values[2] = { 0.0F, 1.0F, static_cast<float>(alpha), 0.0F };
        return LayerTable::create({ { LayerDraw::surface_images({ base }), values } });
    }

    TEST_F(MeshBufferLayerTest, TheBaseColorFactorOfASurfaceMultipliesItsImage)
    {
        const auto surfaces = surface_table(LayerDraw::texel_image({ 255, 255, 255, 255 }), { 0.0F, 1.0F, 0.0F, 1.0F });
        ASSERT_NE(surfaces, nullptr);
        mesh->set_layer_table(surfaces);
        set_up_rendering();

        EXPECT_EQ(middle_after_a_cycle(), (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
    }

    TEST_F(MeshBufferLayerTest, TheBaseColorFactorOfASurfaceMultipliesTheVertexColorWithoutAnImage)
    {
        release(mesh);
        mesh = make_square(facing_square(0.0F, 0.5F, { 0.0F, 0.0F, 1.0F, 1.0F }));
        const auto surfaces = surface_table(nullptr, { 1.0F, 1.0F, 0.0F, 1.0F });
        ASSERT_NE(surfaces, nullptr);
        mesh->set_layer_table(surfaces);
        set_up_rendering();

        EXPECT_EQ(middle_after_a_cycle(), (std::array<uint8_t, 4> { 0, 0, 0, 255 }));
    }

    struct SurfaceAlphaCase {
        Kakshya::MeshAssemblyAlpha mode;
        float alpha;
        bool drawn;
    };

    class MeshBufferSurfaceAlphaTest
        : public MeshBufferLayerTest,
          public ::testing::WithParamInterface<SurfaceAlphaCase> { };

    TEST_P(MeshBufferSurfaceAlphaTest, TheAlphaModeDecidesWhetherTheSurfaceIsDrawn)
    {
        const auto [mode, alpha, drawn] = GetParam();
        const auto surfaces = surface_table(
            LayerDraw::texel_image({ 255, 255, 255, 255 }), { 0.0F, 1.0F, 0.0F, alpha }, mode);
        ASSERT_NE(surfaces, nullptr);
        mesh->set_layer_table(surfaces);
        set_up_rendering();

        const auto middle = middle_after_a_cycle();

        if (drawn) {
            EXPECT_GT(middle[1], 40U);
        } else {
            EXPECT_EQ(middle[1], 0U);
        }
        if (mode != Kakshya::MeshAssemblyAlpha::Blend && drawn) {
            EXPECT_EQ(middle, (std::array<uint8_t, 4> { 0, 255, 0, 255 }));
        }
    }

    INSTANTIATE_TEST_SUITE_P(Modes, MeshBufferSurfaceAlphaTest,
        ::testing::Values(
            SurfaceAlphaCase { Kakshya::MeshAssemblyAlpha::Opaque, 0.25F, true },
            SurfaceAlphaCase { Kakshya::MeshAssemblyAlpha::Mask, 0.25F, false },
            SurfaceAlphaCase { Kakshya::MeshAssemblyAlpha::Mask, 0.75F, true },
            SurfaceAlphaCase { Kakshya::MeshAssemblyAlpha::Blend, 0.25F, true }));

    /** One entry sampling a red then green image through a UV offset and wrap mode. */
    struct SurfacePlaceCase {
        float offset;
        Kakshya::MeshAssemblyWrap wrap;
        std::array<uint8_t, 4> drawn;
    };

    class MeshBufferSurfacePlaceTest
        : public MeshBufferLayerTest,
          public ::testing::WithParamInterface<SurfacePlaceCase> { };

    TEST_P(MeshBufferSurfacePlaceTest, TheUvTransformAndWrapOfAPositionDecideWhatIsSampled)
    {
        const auto [offset, wrap, drawn] = GetParam();
        const std::array<uint8_t, 8> pixels { 255, 0, 0, 255, 0, 255, 0, 255 };
        const auto image = LayerDraw::loom().create_2d(2, 1, Portal::Graphics::ImageFormat::RGBA8, pixels.data());
        auto values = LayerDraw::surface_values();
        values[0] = glm::vec4(1.0F);
        values[2] = { 0.0F, 1.0F, 0.0F, 0.0F };
        values[3] = { 1.0F, 0.0F, 0.0F, 1.0F };
        values[4] = { offset, 0.5F, static_cast<float>(wrap), 0.0F };
        const auto surfaces = LayerTable::create({ { LayerDraw::surface_images({ image }), values } });
        ASSERT_NE(surfaces, nullptr);
        mesh->set_layer_table(surfaces);
        set_up_rendering();

        EXPECT_EQ(middle_after_a_cycle(), drawn);
    }

    INSTANTIATE_TEST_SUITE_P(Places, MeshBufferSurfacePlaceTest,
        ::testing::Values(
            SurfacePlaceCase { 0.25F, Kakshya::MeshAssemblyWrap::Repeat, { 255, 0, 0, 255 } },
            SurfacePlaceCase { 0.75F, Kakshya::MeshAssemblyWrap::Repeat, { 0, 255, 0, 255 } },
            SurfacePlaceCase { 1.25F, Kakshya::MeshAssemblyWrap::Repeat, { 255, 0, 0, 255 } },
            SurfacePlaceCase { 1.25F, Kakshya::MeshAssemblyWrap::Clamp, { 0, 255, 0, 255 } },
            SurfacePlaceCase { 1.25F, Kakshya::MeshAssemblyWrap::Mirror, { 0, 255, 0, 255 } },
            SurfacePlaceCase { 1.25F, Kakshya::MeshAssemblyWrap::Decal, { 255, 255, 255, 255 } }));

    TEST_F(MeshBufferLayerTest, TheEmissionOfASurfaceShowsWithoutAnyLight)
    {
        auto values = LayerDraw::surface_values();
        values[0] = glm::vec4(1.0F);
        values[1] = { 0.0F, 0.5F, 0.0F, 0.5F };
        values[2] = { 0.0F, 1.0F, 0.0F, 0.0F };
        const auto surfaces = LayerTable::create({ { LayerDraw::surface_images(), values } });
        ASSERT_NE(surfaces, nullptr);
        mesh->set_layer_table(surfaces);
        set_up_rendering("triangle_lit.frag.spv");
        Nexus::InfluenceBlock dark;
        dark.radius = 0.0F;
        Nexus::bind_influence_block(mesh->get_render_processor())(dark);

        const auto middle = middle_after_a_cycle();

        EXPECT_GT(middle[1], 60U);
        EXPECT_GT(middle[1], middle[0] + 40);
    }

    /**
     * A tangent of handedness -1 is a mirrored frame like any other. A table that holds
     * layered features must still draw such a mesh as the triangles it is.
     */
    TEST_F(MeshBufferLayerTest, AMirroredTangentIsDrawnAsGeometryUnderATableWithFeatures)
    {
        auto data = facing_square();
        auto& bytes = std::get<std::vector<uint8_t>>(data.vertex_variant);
        for (size_t at = 0; at + sizeof(Kakshya::MeshVertex) <= bytes.size(); at += sizeof(Kakshya::MeshVertex)) {
            const glm::vec4 mirrored(1.0F, 0.0F, 0.0F, -1.0F);
            std::memcpy(bytes.data() + at + offsetof(Kakshya::MeshVertex, tangent), &mirrored, sizeof(mirrored));
        }
        release(mesh);
        mesh = make_square(std::move(data));

        auto values = LayerDraw::surface_values();
        values[0] = glm::vec4(1.0F);
        values[1] = { 0.0F, 0.5F, 0.0F, 0.5F };
        values[2] = { 0.0F, 1.0F, 0.0F, 0.0F };
        values[17].w = 0.5F;
        values[18].w = 0.9F;
        const auto surfaces = LayerTable::create({ { LayerDraw::surface_images(), values } });
        ASSERT_NE(surfaces, nullptr);
        ASSERT_NE(surfaces->surface_features(), 0U);
        mesh->set_layer_table(surfaces);
        set_up_rendering("triangle_lit.frag.spv");
        Nexus::InfluenceBlock dark;
        dark.radius = 0.0F;
        Nexus::bind_influence_block(mesh->get_render_processor())(dark);

        const auto middle = middle_after_a_cycle();

        EXPECT_GT(middle[1], 60U);
        EXPECT_GT(middle[1], middle[0] + 40);
    }

    /**
     * A light beside a surface whose normal map leans up the image, which is -y here, under
     * a UV matrix and normal scale of the map.
     */
    struct SurfaceNormalCase {
        glm::mat2 linear;
        float scale;
        glm::vec2 light;
        bool lit;
    };

    class MeshBufferSurfaceNormalTest
        : public MeshBufferLayerTest,
          public ::testing::WithParamInterface<SurfaceNormalCase> { };

    TEST_P(MeshBufferSurfaceNormalTest, TheNormalMapLeansWithItsMatrixAndScale)
    {
        const auto [linear, scale, light, lit] = GetParam();
        auto values = LayerDraw::surface_values();
        values[0] = glm::vec4(1.0F);
        values[2] = { 0.0F, 1.0F, 0.0F, 0.0F };
        values[3] = { 1.0F, 0.0F, 0.0F, 1.0F };
        values[5] = { linear[0], linear[1] };
        values[15] = { scale, 1.0F, 0.0F, 0.0F };
        const auto surfaces = LayerTable::create({ { LayerDraw::surface_images({ LayerDraw::texel_image({ 255, 255, 255, 255 }),
                                                           LayerDraw::texel_image({ 128, 218, 218, 255 }) }),
            values } });
        ASSERT_NE(surfaces, nullptr);
        mesh->set_layer_table(surfaces);
        set_up_rendering("triangle_lit.frag.spv");
        Nexus::InfluenceBlock influence;
        influence.position = { light, 0.1F };
        influence.intensity = 5.0F;
        influence.radius = 20.0F;
        Nexus::bind_influence_block(mesh->get_render_processor())(influence);

        const auto middle = middle_after_a_cycle();

        if (lit) {
            EXPECT_GT(middle[1], 40U);
        } else {
            EXPECT_LT(middle[1], 20U);
        }
    }

    const glm::mat2 k_upright(1.0F);
    const glm::mat2 k_stretched(2.0F, 0.0F, 0.0F, 3.0F);
    const glm::mat2 k_mirrored(1.0F, 0.0F, 0.0F, -1.0F);
    const glm::mat2 k_turned(0.0F, 1.0F, -1.0F, 0.0F);

    INSTANTIATE_TEST_SUITE_P(Sides, MeshBufferSurfaceNormalTest,
        ::testing::Values(
            SurfaceNormalCase { k_upright, 1.0F, { 0.0F, -2.0F }, true },
            SurfaceNormalCase { k_upright, 1.0F, { 0.0F, 2.0F }, false },
            SurfaceNormalCase { k_upright, -1.0F, { 0.0F, -2.0F }, false },
            SurfaceNormalCase { k_upright, -1.0F, { 0.0F, 2.0F }, true },
            SurfaceNormalCase { k_stretched, 1.0F, { 0.0F, -2.0F }, true },
            SurfaceNormalCase { k_stretched, 1.0F, { 0.0F, 2.0F }, false },
            SurfaceNormalCase { k_mirrored, 1.0F, { 0.0F, 2.0F }, true },
            SurfaceNormalCase { k_mirrored, 1.0F, { 0.0F, -2.0F }, false },
            SurfaceNormalCase { k_turned, 1.0F, { -2.0F, 0.0F }, true },
            SurfaceNormalCase { k_turned, 1.0F, { 2.0F, 0.0F }, false }));

    /** A surface of a black or green colour that gives off green, in the dark. */
    struct SurfaceGlowCase {
        const char* fragment;
        bool unlit;
        float base_green;
        uint8_t low;
        uint8_t high;
    };

    class MeshBufferSurfaceGlowTest
        : public MeshBufferLayerTest,
          public ::testing::WithParamInterface<SurfaceGlowCase> { };

    TEST_P(MeshBufferSurfaceGlowTest, OnlyALitSurfaceGivesOffLightAndAnUnlitOneShowsItsColor)
    {
        const auto [fragment, unlit, base_green, low, high] = GetParam();
        auto values = LayerDraw::surface_values();
        values[0] = { 0.0F, base_green, 0.0F, 1.0F };
        values[1] = { 0.0F, 0.5F, 0.0F, 0.5F };
        values[2] = { 0.0F, 1.0F, 0.0F, 0.0F };
        values[15] = { 1.0F, 1.0F, unlit ? 1.0F : 0.0F, 0.0F };
        const auto surfaces = LayerTable::create({ { LayerDraw::surface_images(), values } });
        ASSERT_NE(surfaces, nullptr);
        mesh->set_layer_table(surfaces);
        set_up_rendering(fragment);
        if (!std::string_view(fragment).empty()) {
            Nexus::InfluenceBlock dark;
            dark.radius = 0.0F;
            Nexus::bind_influence_block(mesh->get_render_processor())(dark);
        }

        const auto middle = middle_after_a_cycle();

        EXPECT_GE(middle[1], low);
        EXPECT_LE(middle[1], high);
        EXPECT_EQ(middle[0], 0U);
    }

    INSTANTIATE_TEST_SUITE_P(Surfaces, MeshBufferSurfaceGlowTest,
        ::testing::Values(
            SurfaceGlowCase { "", false, 0.0F, 126, 129 },
            SurfaceGlowCase { "", true, 0.0F, 0, 0 },
            SurfaceGlowCase { "triangle_lit.frag.spv", false, 0.0F, 60, 255 },
            SurfaceGlowCase { "triangle_lit.frag.spv", true, 0.0F, 0, 0 },
            SurfaceGlowCase { "triangle_lit.frag.spv", true, 1.0F, 255, 255 }));

    /** How strongly a black occlusion map holds back the light of the surroundings. */
    class MeshBufferSurfaceOcclusionTest
        : public MeshBufferLayerTest,
          public ::testing::WithParamInterface<std::pair<float, bool>> { };

    TEST_P(MeshBufferSurfaceOcclusionTest, TheStrengthDecidesHowFarTheMapApplies)
    {
        const auto [strength, lit] = GetParam();
        auto values = LayerDraw::surface_values();
        values[0] = glm::vec4(1.0F);
        values[2] = { 0.0F, 1.0F, 0.0F, 0.0F };
        values[13] = { 1.0F, 0.0F, 0.0F, 1.0F };
        values[15] = { 1.0F, strength, 0.0F, 0.0F };
        const auto surfaces = LayerTable::create({ { LayerDraw::surface_images({ nullptr, nullptr, nullptr, nullptr, nullptr,
                                                           LayerDraw::texel_image({ 0, 0, 0, 255 }) }),
            values } });
        ASSERT_NE(surfaces, nullptr);
        mesh->set_layer_table(surfaces);
        set_up_rendering("triangle_lit.frag.spv");

        Kinesis::SurroundRadiance sky;
        for (uint32_t level = 0; level < Kinesis::k_surround_levels; ++level) {
            sky.levels[level].assign(
                static_cast<size_t>(Kinesis::k_surround_width >> level) * (Kinesis::k_surround_height >> level),
                glm::vec4(1.0F));
        }
        sky.albedo.assign(static_cast<size_t>(Kinesis::k_albedo_table_size) * Kinesis::k_albedo_table_size,
            glm::vec4(0.0F));
        sky.harmonics[0] = glm::vec4(1.0F);
        auto lights = std::make_shared<Nexus::InfluenceList>();
        lights->set_surround(sky);
        lights->bind(mesh->get_render_processor());
        Nexus::InfluenceBlock dark;
        dark.radius = 0.0F;
        Nexus::bind_influence_block(mesh->get_render_processor())(dark);

        const auto middle = middle_after_a_cycle();

        if (lit) {
            EXPECT_GT(middle[1], 40U);
        } else {
            EXPECT_LT(middle[1], 10U);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Strengths, MeshBufferSurfaceOcclusionTest,
        ::testing::Values(std::pair { 0.0F, true }, std::pair { 1.0F, false }));

    /** A value of a surface changed from stating nothing, and the feature that turns on. */
    struct SurfaceLayerCase {
        size_t value;
        glm::vec4 held;
        uint32_t feature;
        glm::vec3 light { 0.05F, 0.02F, 0.6F };
    };

    class MeshBufferSurfaceLayerTest
        : public MeshBufferLayerTest,
          public ::testing::WithParamInterface<SurfaceLayerCase> {
    protected:
        /** The middle of a grey square under one light and a white sky, its surface holding values. */
        std::array<uint8_t, 4> lit_surface(
            const std::vector<glm::vec4>& values, uint32_t expected_features, const glm::vec3& from)
        {
            const auto surfaces = LayerTable::create({ { LayerDraw::surface_images(), values } });
            EXPECT_NE(surfaces, nullptr);
            EXPECT_EQ(surfaces->surface_features(), expected_features);
            release(mesh);
            auto square = facing_square();
            auto& bytes = std::get<std::vector<uint8_t>>(square.vertex_variant);
            for (size_t at = 0; at + sizeof(Kakshya::MeshVertex) <= bytes.size(); at += sizeof(Kakshya::MeshVertex)) {
                const glm::vec3 normal(0.0F, 0.0F, 1.0F);
                const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
                std::memcpy(bytes.data() + at + offsetof(Kakshya::MeshVertex, normal), &normal, sizeof(normal));
                std::memcpy(bytes.data() + at + offsetof(Kakshya::MeshVertex, tangent), &tangent, sizeof(tangent));
            }
            mesh = make_square(std::move(square));
            mesh->set_layer_table(surfaces);
            set_up_rendering("triangle_lit.frag.spv");
            Nexus::InfluenceBlock light;
            light.position = from;
            light.intensity = 1.2F;
            light.radius = 20.0F;
            Nexus::bind_influence_block(mesh->get_render_processor())(light);
            root.reset();
            const auto middle = middle_after_a_cycle();
            root.reset();
            return middle;
        }
    };

    TEST_P(MeshBufferSurfaceLayerTest, ALayerChangesWhatTheSurfaceShows)
    {
        const auto [value, held, feature, from] = GetParam();
        auto plain = LayerDraw::surface_values();
        plain[0] = { 0.4F, 0.3F, 0.2F, 1.0F };
        plain[2] = { 0.0F, 0.5F, 0.0F, 0.0F };
        plain[18] = { 0.0F, 1.0F, 0.8F, 0.0F };
        auto layered = plain;
        layered[value] = held;

        const auto without = lit_surface(plain, 0U, from);
        const auto with = lit_surface(layered, feature, from);

        EXPECT_GT(without[0], 0U);
        const int difference = std::abs(with[0] - without[0]) + std::abs(with[1] - without[1])
            + std::abs(with[2] - without[2]);
        EXPECT_GT(difference, 4) << static_cast<int>(with[0]) << ' ' << static_cast<int>(with[1]) << ' '
                                 << static_cast<int>(with[2]);
    }

    INSTANTIATE_TEST_SUITE_P(Layers, MeshBufferSurfaceLayerTest,
        ::testing::Values(
            SurfaceLayerCase { 16, { 2.4F, 0.0F, 0.0F, 1.0F }, 1U },
            SurfaceLayerCase { 16, { 1.5F, 0.0F, 0.0F, 0.0F }, 1U },
            SurfaceLayerCase { 17, { 1.0F, 1.0F, 1.0F, 1.0F }, 2U },
            SurfaceLayerCase { 19, { 0.0F, 0.2F, 0.9F, 0.0F }, 4U, { 0.8F, 0.0F, 0.25F } },
            SurfaceLayerCase { 18, { 0.0F, 1.0F, 0.0F, 1.0F }, 8U },
            SurfaceLayerCase { 20, { 1.0F, 1.0F, 1.0F, 1.0F }, 16U }));

    TEST_F(MeshBufferLayerTest, TheUvStreamTakesASlotOfItsOwnBesideStateFields)
    {
        ASSERT_TRUE(mesh->declare_state("kept", 64, sizeof(float), false));
        const auto kept = mesh->get_buffer_resources().back_buffers.front().buffer;
        mesh->set_layer_table(table);
        set_up_rendering();

        const std::vector<uint32_t> larger(64, 0U);
        ASSERT_TRUE(LayerTable::upload_extra_uvs(mesh, larger));

        const auto& slots = mesh->get_buffer_resources().back_buffers;
        ASSERT_EQ(slots.size(), 2U);
        EXPECT_EQ(slots.front().buffer, kept);
        const auto* binding = LayerDraw::draw_binding(mesh, LayerTable::k_uv_stream_binding);
        ASSERT_NE(binding, nullptr);
        EXPECT_EQ(binding->buffer_info.buffer, slots.back().buffer);
        EXPECT_EQ(binding->buffer_info.range, larger.size() * sizeof(uint32_t));
    }

    /** The UV set a map names and whether the mesh is milled. */
    class MeshBufferUvSetTest
        : public MeshBufferLayerTest,
          public ::testing::WithParamInterface<std::pair<uint32_t, bool>> { };

    TEST_P(MeshBufferUvSetTest, AMapIsSampledThroughTheSetItNames)
    {
        const auto [set, milled] = GetParam();
        const auto surfaces = LayerDraw::red_green_through_set(set);
        ASSERT_NE(surfaces, nullptr);
        mesh->set_vertex_sets(LayerDraw::green_third_set(4));
        mesh->set_layer_table(surfaces);
        target = LayerDraw::square_target();
        MeshBuffer::RenderConfig config;
        config.target_images = { target };
        config.triangulate = milled;
        mesh->setup_rendering(config);

        const auto middle = middle_after_a_cycle();

        EXPECT_EQ(middle, (set == 3 ? std::array<uint8_t, 4> { 0, 255, 0, 255 }
                                    : std::array<uint8_t, 4> { 255, 0, 0, 255 }));
    }

    INSTANTIATE_TEST_SUITE_P(Sets, MeshBufferUvSetTest,
        ::testing::Values(std::pair { 0U, false }, std::pair { 3U, false },
            std::pair { 0U, true }, std::pair { 3U, true }));

    /** A light in front of a square whose normal points away, double sided or not. */
    class MeshBufferSurfaceSideTest
        : public MeshBufferLayerTest,
          public ::testing::WithParamInterface<bool> { };

    TEST_P(MeshBufferSurfaceSideTest, OnlyADoubleSidedSurfaceTurnsItsNormalToTheViewer)
    {
        auto data = facing_square();
        auto& bytes = std::get<std::vector<uint8_t>>(data.vertex_variant);
        for (size_t at = 0; at + sizeof(Kakshya::MeshVertex) <= bytes.size(); at += sizeof(Kakshya::MeshVertex)) {
            const glm::vec3 away(0.0F, 0.0F, -1.0F);
            std::memcpy(bytes.data() + at + offsetof(Kakshya::MeshVertex, normal), &away, sizeof(away));
        }
        release(mesh);
        mesh = make_square(std::move(data));
        auto values = LayerDraw::surface_values();
        values[0] = glm::vec4(1.0F);
        values[2] = { 0.0F, 1.0F, 0.0F, GetParam() ? 1.0F : 0.0F };
        const auto surfaces = LayerTable::create({ { LayerDraw::surface_images({ LayerDraw::texel_image({ 255, 255, 255, 255 }) }), values } });
        ASSERT_NE(surfaces, nullptr);
        mesh->set_layer_table(surfaces);
        set_up_rendering("triangle_lit.frag.spv");
        Nexus::InfluenceBlock influence;
        influence.position = { 0.0F, 0.0F, 1.0F };
        influence.intensity = 3.0F;
        influence.radius = 20.0F;
        Nexus::bind_influence_block(mesh->get_render_processor())(influence);

        const auto middle = middle_after_a_cycle();

        if (GetParam()) {
            EXPECT_GT(middle[1], 60U);
        } else {
            EXPECT_LT(middle[1], 20U);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Sides, MeshBufferSurfaceSideTest, ::testing::Bool());

    /** A normal map leaning up the image, lit from one side, on a milled square. */
    class MeshBufferMilledNormalTest
        : public MeshBufferLayerTest,
          public ::testing::WithParamInterface<std::pair<float, bool>> { };

    TEST_P(MeshBufferMilledNormalTest, AWholeTriangleKeepsItsNormalMapThroughTheMill)
    {
        const auto [height, lit] = GetParam();
        auto values = LayerDraw::surface_values();
        values[2] = { 0.0F, 1.0F, 0.0F, 0.0F };
        const auto surfaces = LayerTable::create({ { LayerDraw::surface_images({ LayerDraw::texel_image({ 255, 255, 255, 255 }),
                                                           LayerDraw::texel_image({ 128, 218, 218, 255 }) }),
            values } });
        ASSERT_NE(surfaces, nullptr);
        mesh->set_layer_table(surfaces);
        target = LayerDraw::square_target();
        MeshBuffer::RenderConfig config;
        config.target_images = { target };
        config.fragment_shader = "triangle_lit.frag.spv";
        config.triangulate = true;
        mesh->setup_rendering(config);
        Nexus::InfluenceBlock influence;
        influence.position = { 0.0F, height, 0.1F };
        influence.intensity = 5.0F;
        influence.radius = 20.0F;
        Nexus::bind_influence_block(mesh->get_render_processor())(influence);

        const auto middle = middle_after_a_cycle();

        if (lit) {
            EXPECT_GT(middle[1], 40U);
        } else {
            EXPECT_LT(middle[1], 20U);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Sides, MeshBufferMilledNormalTest,
        ::testing::Values(std::pair { -2.0F, true }, std::pair { 2.0F, false }));

    /** What a square shows is the same drawn as it is and through the mill. */
    class MeshBufferMilledMatchTest
        : public MeshBufferLayerTest,
          public ::testing::WithParamInterface<const char*> {
    protected:
        std::vector<uint8_t> drawn(bool milled)
        {
            auto data = facing_square();
            auto& bytes = std::get<std::vector<uint8_t>>(data.vertex_variant);
            const std::array<glm::vec2, 4> corners { { { 0.0F, 1.0F }, { 1.0F, 1.0F }, { 1.0F, 0.0F }, { 0.0F, 0.0F } } };
            for (size_t v = 0; v < corners.size(); ++v) {
                std::memcpy(bytes.data() + v * sizeof(Kakshya::MeshVertex) + offsetof(Kakshya::MeshVertex, uv),
                    &corners[v], sizeof(glm::vec2));
            }
            auto square = make_square(std::move(data));
            const std::string fragment = GetParam();
            if (fragment.find("textured") != std::string::npos) {
                square->bind_diffuse_texture(LayerDraw::texel_image({ 40, 200, 90, 255 }));
            }

            const auto into = LayerDraw::square_target();
            MeshBuffer::RenderConfig config;
            config.target_images = { into };
            config.fragment_shader = fragment;
            config.triangulate = milled;
            square->setup_rendering(config);
            if (fragment.find("lit") != std::string::npos) {
                Nexus::InfluenceBlock influence;
                influence.position = { 0.4F, 0.4F, 0.6F };
                influence.intensity = 2.0F;
                influence.radius = 20.0F;
                Nexus::bind_influence_block(square->get_render_processor())(influence);
            }

            auto under = std::make_shared<Buffers::RootGraphicsBuffer>();
            under->initialize();
            under->add_child_buffer(square);
            auto pixels = LayerDraw::draw_cycle(under, into);
            under.reset();
            release(square);
            return pixels;
        }
    };

    TEST_P(MeshBufferMilledMatchTest, MilledTrianglesAreShadedAsUnmilledOnes)
    {
        const auto plain = drawn(false);
        const auto milled = drawn(true);

        ASSERT_EQ(plain.size(), milled.size());
        size_t covered = 0;
        size_t differing = 0;
        for (size_t i = 0; i < plain.size(); ++i) {
            covered += i % 4 == 1 && plain[i] > 0 ? 1U : 0U;
            differing += std::abs(static_cast<int>(plain[i]) - static_cast<int>(milled[i])) > 1 ? 1U : 0U;
        }
        EXPECT_GT(covered, 900U);
        EXPECT_EQ(differing, 0U);
    }

    INSTANTIATE_TEST_SUITE_P(Fragments, MeshBufferMilledMatchTest,
        ::testing::Values("mesh_textured.frag.spv", "mesh_textured_lit.frag.spv", "triangle_lit.frag.spv"));

    TEST_F(MeshBufferLayerTest, ALightmapAddsItsLightOverTheBaseColorWithoutAnyLamp)
    {
        auto values = LayerDraw::surface_values();
        auto images = LayerDraw::surface_images({ LayerDraw::texel_image({ 0, 255, 255, 255 }) });
        images[18] = LayerDraw::texel_image({ 255, 128, 0, 255 });
        const auto surfaces = LayerTable::create({ { images, values } });
        ASSERT_NE(surfaces, nullptr);
        mesh->set_layer_table(surfaces);
        set_up_rendering("triangle_lit.frag.spv");
        Nexus::InfluenceBlock dark;
        dark.radius = 0.0F;
        Nexus::bind_influence_block(mesh->get_render_processor())(dark);

        const auto middle = middle_after_a_cycle();

        EXPECT_LT(middle[0], 5U);
        EXPECT_GT(middle[1], 60U);
        EXPECT_LT(middle[2], 5U);
    }

} // namespace
} // namespace MayaFlux::Test
