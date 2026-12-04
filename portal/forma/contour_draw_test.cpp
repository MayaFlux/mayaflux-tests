#include "../../support/forma_rig.hpp"
#include "../../support/layer_draw_support.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Geometry2D.hpp"
#include "MayaFlux/Portal/Forma/Primitives/Contoured.hpp"
#include "MayaFlux/Portal/Forma/Tend.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
namespace Geo = Portal::Forma::Geometry;

/** Rings drawn into a 64 by 64 image, judged by the green channel over black. */
class FormaContourDrawTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        Portal::Graphics::get_render_flow().shutdown();
        ASSERT_TRUE(Portal::Graphics::get_render_flow().initialize());
        Portal::Graphics::get_compute_press().shutdown();
        ASSERT_TRUE(Portal::Graphics::get_compute_press().initialize());
        target = LayerDraw::square_target();
        ASSERT_NE(target, nullptr);
        surface.emplace(Forma::create_surface(Forma::SurfaceConfig { .image = target }));
    }

    void TearDown() override
    {
        surface.reset();
        target.reset();
        FormaRigTest::TearDown();
        if (!IsSkipped()) {
            Portal::Graphics::get_compute_press().shutdown();
            Portal::Graphics::get_render_flow().shutdown();
        }
    }

    uint32_t place(std::vector<Geo::RingDraw> draws, float corner = 0.F)
    {
        const auto form = Geo::contoured<bool>(
            [corner](const bool&) {
                return Kinesis::rounded_rect_ring({ .min = { -0.5F, -0.5F }, .max = { 0.5F, 0.5F } }, glm::vec2(corner), 8);
            },
            std::move(draws), pixel);
        auto mapped = Forma::create_element<bool>(*surface, form.geometry, false, form.topology);
        return mapped.element.id;
    }

    void draw()
    {
        target->request_redraw();
        const auto root = buffer_manager->get_root_graphics_buffer(Buffers::ProcessingToken::GRAPHICS_BACKEND);
        pixels = LayerDraw::draw_cycle(root, target);
    }

    [[nodiscard]] int green(uint32_t column, uint32_t row) const
    {
        return LayerDraw::texel_at(pixels, column, row)[1];
    }

    static constexpr glm::vec2 pixel { 2.F / LayerDraw::k_extent };
    static constexpr glm::vec4 solid { 0.F, 1.F, 0.F, 1.F };

    std::shared_ptr<Portal::Graphics::ImageTarget> target;
    std::optional<Forma::Surface> surface;
    std::vector<uint8_t> pixels;
};

TEST_F(FormaContourDrawTest, VertexOpacityBlendsWithWhatIsBehind)
{
    place({ Geo::filled({ 0.F, 1.F, 0.F, 0.5F }) });
    draw();

    EXPECT_NEAR(green(32, 32), 128, 20);
    EXPECT_EQ(green(4, 4), 0);
}

TEST_F(FormaContourDrawTest, ARoundedCornerNeitherShowsNorAnswersThePointer)
{
    const uint32_t id = place({ Geo::filled(solid) }, 0.4F);
    draw();

    EXPECT_GT(green(32, 32), 200);
    EXPECT_GT(green(32, 18), 200);
    EXPECT_EQ(green(17, 17), 0);
    EXPECT_TRUE(surface->layer().hit_test({ 0.F, 0.F }).has_value());
    EXPECT_EQ(surface->layer().hit_test({ 0.F, 0.F }).value_or(0), id);
    EXPECT_FALSE(surface->layer().hit_test({ -0.48F, 0.48F }).has_value());
}

TEST_F(FormaContourDrawTest, ABandFadesOutwardFromTheRing)
{
    place({ Geo::banded(0.F, 12.F, [](glm::vec2, float side) { return glm::vec4(0.F, 1.F, 0.F, 1.F - side); }) });
    draw();

    const int near_edge = green(32, 14);
    const int middle = green(32, 10);
    const int far = green(32, 6);
    EXPECT_GT(near_edge, middle);
    EXPECT_GT(middle, far);
    EXPECT_GT(far, 0);
    EXPECT_EQ(green(32, 32), 0);
    EXPECT_EQ(green(32, 1), 0);
}

TEST_F(FormaContourDrawTest, AShiftMovesTheDrawingAndNotWhereThePointerAnswers)
{
    place({ Geo::filled(solid, { 0.F, -10.F }) });
    draw();

    EXPECT_EQ(green(32, 20), 0);
    EXPECT_GT(green(32, 54), 200);
    EXPECT_TRUE(surface->layer().hit_test({ 0.F, 0.4F }).has_value());
    EXPECT_FALSE(surface->layer().hit_test({ 0.F, -0.7F }).has_value());
}

TEST_F(FormaContourDrawTest, ABandsShadeSeesWhichWayTheBoundaryFaces)
{
    place({ Geo::banded(-6.F, 0.F, [](glm::vec2 normal, float) {
        return glm::vec4(0.F, std::max(normal.y, 0.F), 0.F, 1.F);
    }) });
    draw();

    EXPECT_NEAR(green(32, 18), 180, 25);
    EXPECT_LT(green(32, 45), 20);
}

}
