#include "../../support/forma_rig.hpp"
#include "../../support/layer_draw_support.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/NDData/ImageData.hpp"
#include "MayaFlux/Portal/Forma/Primitives/Grips.hpp"
#include "MayaFlux/Portal/Forma/Primitives/Present.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

/** A list drawn over a whole target of 64 by 64, where row 32 is zero of a scale from -1 to 1. */
class FormaBarsDrawTest : public FormaRigTest {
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

    void draw(std::vector<double> values, bool ranged)
    {
        AccessorTree tree { .name = "list" };
        auto& one = tree.add(accessor<std::vector<double>>([values] { return std::optional(values); }, {}, " "));
        if (ranged)
            one.facets.set(ControlRange { .low = -1.0, .high = 1.0 });
        Forma::PresentOptions options;
        options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
        const auto view = Forma::present(std::move(tree), *surface, options);
        const auto grip = Forma::shape_grip();
        const auto node = grip.place(*view, view->tree().values.front());
        ASSERT_NE(node, nullptr);
        node->arrange(options.area, surface->extent());
        for (const auto& element : surface->layer().elements()) {
            if (element.text_slice)
                surface->layer().set_visible(element.id, false);
        }
        target->request_redraw();
        const auto root = buffer_manager->get_root_graphics_buffer(Buffers::ProcessingToken::GRAPHICS_BACKEND);
        pixels = LayerDraw::draw_cycle(root, target);
        view->close();
    }

    [[nodiscard]] int green(uint32_t column, uint32_t row) const { return LayerDraw::texel_at(pixels, column, row)[1]; }

    /** Whether something is drawn there and not the ground, which a drawing on a range has in its top row. */
    [[nodiscard]] bool drawn(uint32_t column, uint32_t row) const { return std::abs(green(column, row) - green(32, 1)) > 30; }

    std::shared_ptr<Portal::Graphics::ImageTarget> target;
    std::optional<Forma::Surface> surface;
    std::vector<uint8_t> pixels;
};

TEST_F(FormaBarsDrawTest, ValuesStandOnZeroAndHangFromIt)
{
    draw({ 0.0, 0.5, -0.5, 0.0 }, true);
    EXPECT_TRUE(drawn(21, 24)) << "a quarter up, within the bar to a half";
    EXPECT_FALSE(drawn(21, 8));
    EXPECT_FALSE(drawn(21, 40));
    EXPECT_TRUE(drawn(43, 40));
    EXPECT_FALSE(drawn(43, 24));
    EXPECT_FALSE(drawn(43, 56));
}

TEST_F(FormaBarsDrawTest, AQuietBlockLooksQuietWhereAScaledOneFillsTheHeight)
{
    std::vector<double> quiet(512);
    for (size_t i = 0; i < quiet.size(); ++i)
        quiet[i] = i % 2 == 0 ? 0.05 : -0.05;
    draw(quiet, true);
    EXPECT_FALSE(drawn(20, 20));
    EXPECT_FALSE(drawn(20, 44));
    const int ground = green(20, 20);
    draw(quiet, false);
    EXPECT_GT(std::abs(green(20, 20) - ground), 30);
    EXPECT_GT(std::abs(green(20, 44) - ground), 30);
}

TEST_F(FormaBarsDrawTest, ValuesBeyondTheRangeWidenItAndMarkItsEnd)
{
    draw({ 0.0, 0.0, 0.0, 3.0 }, true);
    bool marked = false;
    for (uint32_t row = 28; row <= 36; ++row)
        marked = marked || drawn(10, row);
    EXPECT_TRUE(marked) << "one is halfway up a scale from -1 to 3";
}

}
