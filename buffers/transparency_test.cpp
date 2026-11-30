#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/layer_draw_support.hpp"
#include "network/network_buffer_fixture.hpp"

#include "MayaFlux/Buffers/Geometry/MeshBuffer.hpp"
#include "MayaFlux/Buffers/Shaders/RenderProcessor.hpp"
#include "MayaFlux/Kakshya/NDData/MeshData.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::LayerTable;
    using Buffers::MeshBuffer;
    using Portal::Graphics::DrawBand;

    /** A square over the middle of the view at one depth and of one vertex color. */
    Kakshya::MeshData transparency_square(float depth, const glm::vec4& color)
    {
        std::vector<Kakshya::MeshVertex> vertices;
        for (const auto& corner : { glm::vec2 { -0.5F, -0.5F }, glm::vec2 { 0.5F, -0.5F },
                 glm::vec2 { 0.5F, 0.5F }, glm::vec2 { -0.5F, 0.5F } }) {
            Kakshya::MeshVertex vertex;
            vertex.position = { corner, depth };
            vertex.color = color;
            vertex.normal = { 0.0F, 0.0F, 1.0F };
            vertices.push_back(vertex);
        }
        const std::vector<uint32_t> indices { 0, 1, 2, 2, 3, 0 };
        return Kakshya::MeshData::from_vertices(vertices, std::span<const uint32_t>(indices)).value();
    }

    class TransparencyDrawTest : public NetworkBufferDeviceTest {
    protected:
        void SetUp() override
        {
            NetworkBufferDeviceTest::SetUp();
            if (IsSkipped())
                return;
            LayerDraw::start_drawing(backend());
            target = LayerDraw::square_target();
            root = std::make_shared<Buffers::RootGraphicsBuffer>();
            root->initialize();
        }

        void TearDown() override
        {
            root.reset();
            for (const auto& square : squares) {
                if (auto chain = square->get_processing_chain()) {
                    if (auto render = square->get_render_processor())
                        chain->remove_processor_anywhere(render, square);
                }
                square->set_default_processor(nullptr);
                if (square->is_initialized())
                    service->destroy_buffer(square);
            }
            squares.clear();
            target.reset();
            LayerDraw::stop_drawing();
            NetworkBufferDeviceTest::TearDown();
        }

        std::shared_ptr<MeshBuffer> add_square(
            float depth, const glm::vec4& color, const std::shared_ptr<LayerTable>& table = nullptr)
        {
            auto square = std::make_shared<MeshBuffer>(transparency_square(depth, color));
            service->initialize_buffer(square);
            square->setup_processors(Buffers::ProcessingToken::GRAPHICS_BACKEND);
            square->process_default();
            if (table)
                square->set_layer_table(table);

            MeshBuffer::RenderConfig config;
            config.target_images = { target };
            square->setup_rendering(config);
            root->add_child_buffer(square);
            squares.push_back(square);
            return square;
        }

        /** A square of a blending material of one color. */
        std::shared_ptr<MeshBuffer> add_glass(float depth, const glm::vec4& color)
        {
            std::vector<glm::vec4> values(15, glm::vec4(0.0F));
            values[0] = color;
            values[2] = { 0.0F, 1.0F, 2.0F, 0.0F };
            auto table = LayerTable::create({ { std::vector<std::shared_ptr<Core::VKImage>>(6), values } });
            EXPECT_NE(table, nullptr);
            EXPECT_TRUE(table->blends());
            return add_square(depth, glm::vec4(1.0F), table);
        }

        std::array<uint8_t, 4> middle()
        {
            return LayerDraw::texel_at(
                LayerDraw::draw_cycle(root, target), LayerDraw::k_extent / 2, LayerDraw::k_extent / 2);
        }

        static void expect_color(const std::array<uint8_t, 4>& actual, int red, int green, int blue)
        {
            EXPECT_NEAR(actual[0], red, 3);
            EXPECT_NEAR(actual[1], green, 3);
            EXPECT_NEAR(actual[2], blue, 3);
        }

        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::shared_ptr<Buffers::RootGraphicsBuffer> root;
        std::vector<std::shared_ptr<MeshBuffer>> squares;
    };

    const glm::vec4 k_blue { 0.0F, 0.0F, 1.0F, 1.0F };
    const glm::vec4 k_green { 0.0F, 1.0F, 0.0F, 1.0F };
    const glm::vec4 k_half_red { 1.0F, 0.0F, 0.0F, 0.5F };

    TEST_F(TransparencyDrawTest, ABlendingMaterialLetsWhatIsBehindItThrough)
    {
        add_square(0.8F, k_blue);
        const auto glass = add_glass(0.2F, k_half_red);

        EXPECT_TRUE(glass->get_render_processor()->transparent());
        expect_color(middle(), 128, 0, 127);
        expect_color(middle(), 128, 0, 127);
    }

    TEST_F(TransparencyDrawTest, TheResultDoesNotDependOnWhichIsDrawnFirst)
    {
        add_glass(0.2F, k_half_red);
        add_square(0.8F, k_blue);

        expect_color(middle(), 128, 0, 127);
    }

    TEST_F(TransparencyDrawTest, ATransparentSurfaceBehindAnOpaqueOneIsHidden)
    {
        add_square(0.5F, k_blue);
        add_glass(0.9F, k_half_red);

        expect_color(middle(), 0, 0, 255);
    }

    TEST_F(TransparencyDrawTest, TransparentSurfacesOnTopOfEachOtherCoverMoreAndFavourTheNearer)
    {
        add_square(0.8F, k_blue);
        add_glass(0.5F, { 0.0F, 1.0F, 0.0F, 0.5F });
        add_glass(0.3F, k_half_red);

        const auto pixel = middle();

        EXPECT_NEAR(pixel[2], 64, 3);
        EXPECT_NEAR(pixel[0] + pixel[1], 191, 4);
        EXPECT_GT(pixel[0], pixel[1]);
        EXPECT_GT(pixel[1], 0);
    }

    TEST_F(TransparencyDrawTest, TheOpaqueTexelsOfABlendingMaterialHideWhatIsBehind)
    {
        add_glass(0.2F, { 1.0F, 0.0F, 0.0F, 1.0F });
        add_square(0.8F, k_blue);

        expect_color(middle(), 255, 0, 0);
    }

    TEST_F(TransparencyDrawTest, ABlendedDrawInFrontOfATransparentSurfaceIsDrawnOverIt)
    {
        add_square(0.9F, k_blue);
        add_glass(0.5F, k_half_red);
        add_square(0.3F, k_green)->get_render_processor()->enable_alpha_blending();

        expect_color(middle(), 0, 255, 0);
    }

    TEST_F(TransparencyDrawTest, ABlendedDrawBehindATransparentSurfaceShowsThroughIt)
    {
        add_square(0.9F, k_blue);
        add_square(0.7F, k_green)->get_render_processor()->enable_alpha_blending();
        add_glass(0.5F, k_half_red);

        expect_color(middle(), 128, 127, 0);
    }

    TEST_F(TransparencyDrawTest, ABlendedDrawBehindAnOpaqueSurfaceStaysHidden)
    {
        add_square(0.6F, k_blue);
        add_square(0.7F, k_green)->get_render_processor()->enable_alpha_blending();
        add_glass(0.5F, k_half_red);

        expect_color(middle(), 128, 0, 127);
    }

    TEST_F(TransparencyDrawTest, AnOverlayIsDrawnOverTransparentSurfaces)
    {
        add_glass(0.2F, k_half_red);
        auto overlay = add_square(0.1F, k_green);
        auto config = overlay->get_render_config();
        config.draw_band = DrawBand::OVERLAY;
        overlay->set_render_config(config);

        expect_color(middle(), 0, 255, 0);
    }

    TEST_F(TransparencyDrawTest, ATransparentSurfaceAloneLiesOverTheClearColor)
    {
        add_glass(0.2F, k_half_red);

        expect_color(middle(), 128, 0, 0);
    }

}

}
