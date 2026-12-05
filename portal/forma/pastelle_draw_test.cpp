#include "../../support/forma_rig.hpp"
#include "../../support/layer_draw_support.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/NDData/ImageData.hpp"
#include "MayaFlux/Portal/Forma/Pastelle/Paper.hpp"
#include "MayaFlux/Portal/Forma/Pastelle/Shapes.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"
#include "MayaFlux/Portal/Text/GlyphAtlas.hpp"
#include "MayaFlux/Portal/Text/GlyphShapes.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
namespace Pastelle = Portal::Forma::Pastelle;

/** Only the green channel is judged, being the same in either channel order. */
class PastelleDrawTest : public FormaRigTest {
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

    static std::shared_ptr<Core::VKImage> white_image(uint32_t width, uint32_t height)
    {
        const std::vector<uint8_t> texels(static_cast<size_t>(width) * height * 4, 255);
        return Portal::Graphics::get_texture_manager().create_2d(
            width, height, Portal::Graphics::ImageFormat::RGBA8, texels.data());
    }

    static uint32_t add_square()
    {
        auto* atlas = Portal::Text::TypeFaceFoundry::instance().get_default_glyph_atlas();
        return atlas->add_glyph(Portal::Text::glyph_from_outlines({ Portal::Text::k_stop_shape }, 32));
    }

    /** Paper of one colour with every part left out. */
    static Pastelle::Paper plain(const glm::vec4& color)
    {
        Pastelle::Paper out;
        out.base = color;
        out.shade = color;
        out.thread = color;
        out.veins = 0.F;
        out.fibres = 0.F;
        out.flecks = 0.F;
        out.grain = 0.F;
        out.seed = 7.F;
        return out;
    }

    [[nodiscard]] int spread_of_green() const
    {
        int low = 255;
        int high = 0;
        for (uint32_t row = 0; row < 64; ++row) {
            for (uint32_t column = 0; column < 64; ++column) {
                low = std::min(low, green(column, row));
                high = std::max(high, green(column, row));
            }
        }
        return high - low;
    }

    static constexpr Kinesis::AABB2D k_whole { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };

    std::shared_ptr<Portal::Graphics::ImageTarget> target;
    std::optional<Forma::Surface> surface;
    std::vector<uint8_t> pixels;
};

TEST_F(PastelleDrawTest, AGlyphIsDrawnInItsTintAtTheMiddleOfItsBoxAndNowhereAround)
{
    const auto id = Pastelle::place_glyph(*surface, k_whole, add_square(), { 0.F, 1.F, 0.F, 1.F }, 0.5F);
    ASSERT_TRUE(id.has_value());
    draw();

    EXPECT_GT(green(32, 32), 200);
    EXPECT_GT(green(24, 32), 200);
    EXPECT_GT(green(40, 32), 200);
    EXPECT_GT(green(32, 24), 200);
    EXPECT_GT(green(32, 40), 200);
    for (const auto& [column, row] : { std::pair { 4U, 32U }, std::pair { 60U, 32U }, std::pair { 32U, 4U }, std::pair { 32U, 60U } }) {
        EXPECT_LT(green(column, row), 20) << column << "," << row;
    }
    EXPECT_FALSE(surface->layer().get(*id)->interactive);
}

TEST_F(PastelleDrawTest, AGlyphLiesInTheOrderItWasPlacedAmongTheOtherShapes)
{
    const auto square = add_square();
    (void)Pastelle::place_glyph(*surface, k_whole, square, { 0.F, 1.F, 0.F, 1.F }, 0.5F);
    (void)Pastelle::framed(*surface, k_whole, { 0.F, 0.F, 0.F, 1.F }, { 0.F, 0.F, 0.F, 1.F }, 2.F);
    draw();

    EXPECT_LT(green(32, 32), 20);
}

TEST_F(PastelleDrawTest, ACodepointNothingHoldsPlacesNothing)
{
    EXPECT_FALSE(Pastelle::place_glyph(*surface, k_whole, 0xF8F0, { 1.F, 1.F, 1.F, 1.F }).has_value());
}

TEST_F(PastelleDrawTest, AnImageIsDrawnMultipliedByTheTint)
{
    (void)Pastelle::place_image(*surface, k_whole, white_image(1, 1), { 1.F, 0.F, 1.F, 1.F });
    draw();

    EXPECT_LT(green(32, 32), 20);
    EXPECT_GT(LayerDraw::texel_at(pixels, 32, 32)[0], 200);
}

TEST_F(PastelleDrawTest, AnImageKeepsItsProportions)
{
    (void)Pastelle::place_image(*surface, k_whole, white_image(4, 1), { 1.F, 1.F, 1.F, 1.F });
    draw();

    EXPECT_GT(green(32, 32), 200);
    EXPECT_GT(green(4, 32), 200);
    EXPECT_LT(green(32, 8), 20);
    EXPECT_LT(green(32, 56), 20);
}

TEST_F(PastelleDrawTest, ADestroyedImageIsNoLongerDrawnWhileTheRestStays)
{
    (void)Pastelle::framed(*surface, { .min = { -1.F, -1.F }, .max = { -0.75F, -0.75F } },
        { 1.F, 1.F, 1.F, 1.F }, { 1.F, 1.F, 1.F, 1.F }, 2.F);
    const auto id = Pastelle::place_image(*surface, k_whole, white_image(1, 1), { 1.F, 1.F, 1.F, 1.F });
    draw();
    ASSERT_GT(green(32, 32), 200);
    ASSERT_GT(green(4, 60), 200);

    Forma::destroy(*surface, id);
    EXPECT_EQ(surface->layer().get(id), nullptr);
    draw();

    EXPECT_LT(green(32, 32), 20);
    EXPECT_GT(green(4, 60), 200);
}

TEST_F(PastelleDrawTest, NoImageIsRefused)
{
    EXPECT_THROW((void)Pastelle::place_image(*surface, k_whole, nullptr, { 1.F, 1.F, 1.F, 1.F }), std::invalid_argument);
}

TEST_F(PastelleDrawTest, TheGroundLiesUnderWhatWasPlacedBeforeIt)
{
    (void)Pastelle::framed(*surface, { .min = { -0.5F, -0.5F }, .max = { 0.5F, 0.5F } },
        { 1.F, 1.F, 1.F, 1.F }, { 1.F, 1.F, 1.F, 1.F }, 0.F);
    (void)Pastelle::ground(*surface, plain(Pastelle::tone(0x404040)));
    draw();

    EXPECT_GT(green(32, 32), 200);
    EXPECT_GT(green(2, 2), 0);
    EXPECT_LT(green(2, 2), 80);
}

TEST_F(PastelleDrawTest, PaperWithEveryPartAtZeroIsOneFlatColour)
{
    (void)Pastelle::ground(*surface, plain(Pastelle::tone(0x808080)));
    draw();

    EXPECT_LE(spread_of_green(), 1);
}

TEST_F(PastelleDrawTest, EachPartOfThePaperMarksItOnItsOwn)
{
    const auto white = Pastelle::tone(0xFFFFFF);
    const auto black = Pastelle::tone(0x000000);

    const auto marked = [&](const std::function<void(Pastelle::Paper&)>& turn_on) {
        auto paper = plain(black);
        paper.thread = white;
        turn_on(paper);
        const auto id = Pastelle::ground(*surface, paper);
        draw();
        const int out = spread_of_green();
        Forma::destroy(*surface, id);
        draw();
        return out;
    };

    EXPECT_GT(marked([&](Pastelle::Paper& p) { p.shade = white, p.mottle = 24.F; }), 20);
    EXPECT_GT(marked([](Pastelle::Paper& p) { p.veins = 1.F, p.mottle = 40.F; }), 20);
    EXPECT_GT(marked([](Pastelle::Paper& p) { p.fibres = 1.F, p.fibre_length = 16.F; }), 20);
    EXPECT_GT(marked([](Pastelle::Paper& p) { p.flecks = 1.F; }), 20);
    EXPECT_GT(marked([](Pastelle::Paper& p) { p.grain = 0.4F; }), 20);
}

TEST_F(PastelleDrawTest, OneSeedDrawsTheSameGroundAndAnotherDrawsADifferentOne)
{
    const auto drawn = [this](float seed) {
        Pastelle::Paper paper;
        paper.base = Pastelle::tone(0x000000);
        paper.shade = Pastelle::tone(0xFFFFFF);
        paper.mottle = 24.F;
        paper.seed = seed;
        const auto id = Pastelle::ground(*surface, paper);
        draw();
        const auto out = pixels;
        Forma::destroy(*surface, id);
        draw();
        return out;
    };

    const auto first = drawn(3.F);
    EXPECT_EQ(drawn(3.F), first);
    EXPECT_NE(drawn(41.F), first);
}

TEST_F(PastelleDrawTest, AGroundWithoutAShaderOrWithTooMuchToCarryIsRefused)
{
    const std::vector<std::byte> much(Pastelle::k_ground_constants + 4);

    EXPECT_THROW((void)Pastelle::ground(*surface, "", std::span<const std::byte> {}), std::invalid_argument);
    EXPECT_THROW((void)Pastelle::ground(*surface, Pastelle::Paper::k_shader, much), std::invalid_argument);
}

}
