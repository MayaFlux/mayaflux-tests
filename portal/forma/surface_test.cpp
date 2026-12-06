#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/scripted_window.hpp"

#include "MayaFlux/Portal/Forma/Context.hpp"
#include "MayaFlux/Portal/Forma/Surface.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
using Kinesis::AABB2D;

namespace {

    void surface_expect_near(const AABB2D& a, const AABB2D& b)
    {
        EXPECT_NEAR(a.min.x, b.min.x, 1e-6F);
        EXPECT_NEAR(a.min.y, b.min.y, 1e-6F);
        EXPECT_NEAR(a.max.x, b.max.x, 1e-6F);
        EXPECT_NEAR(a.max.y, b.max.y, 1e-6F);
    }

}

class FormaSurfaceTest : public ::testing::Test {
protected:
    std::shared_ptr<Vruta::EventManager> manager = std::make_shared<Vruta::EventManager>();
    std::shared_ptr<ScriptedWindow> window = std::make_shared<ScriptedWindow>(200U, 100U);
    std::shared_ptr<Forma::Layer> layer = std::make_shared<Forma::Layer>();
    std::shared_ptr<Forma::Context> ctx = std::make_shared<Forma::Context>(layer, window, manager, "surface");
    Forma::Surface surface { Forma::SurfaceConfig { .window = window, .layer = layer, .ctx = ctx, .detach_on_close = false } };
};

// =============================================================================
// Ownership and passthroughs
// =============================================================================

TEST_F(FormaSurfaceTest, TheAccessorsReturnTheComponentsItWasBuiltFrom)
{
    EXPECT_EQ(&surface.layer(), layer.get());
    EXPECT_EQ(&surface.ctx(), ctx.get());
    EXPECT_EQ(surface.layer_ptr(), layer);
    EXPECT_EQ(surface.ctx_ptr(), ctx);
    EXPECT_EQ(surface.window(), window);
}

TEST_F(FormaSurfaceTest, CopiesShareTheSameLayerContextAndWindow)
{
    const Forma::Surface copy = surface;

    EXPECT_EQ(copy.layer_ptr(), surface.layer_ptr());
    EXPECT_EQ(copy.ctx_ptr(), surface.ctx_ptr());
    EXPECT_EQ(copy.window(), surface.window());
}

TEST_F(FormaSurfaceTest, AddAndRemovePassThroughToTheLayer)
{
    const uint32_t id = surface.add(Forma::Element {}.with_rect({ -1.F, -1.F }, { 1.F, 1.F }));

    EXPECT_EQ(layer->size(), 1U);
    EXPECT_NE(layer->get(id), nullptr);

    surface.remove(id);
    EXPECT_TRUE(layer->empty());

    surface.remove(id);
    EXPECT_TRUE(layer->empty());
}

TEST_F(FormaSurfaceTest, AddReturnsAChainableSlot)
{
    const uint32_t parent = surface.add(Forma::Element {}.with_rect({ -1.F, -1.F }, { 0.F, 0.F }));

    const uint32_t child = surface.add(Forma::Element {}.with_rect({ 0.F, 0.F }, { 1.F, 1.F }))
                               .relate_to(parent)
                               .id();

    EXPECT_EQ(layer->related_ids(parent), std::vector<uint32_t> { child });
}

TEST_F(FormaSurfaceTest, ClosingTheWindowWithoutDetachLeavesTheWindowOwned)
{
    window->close();

    EXPECT_EQ(surface.window(), window);
}

// =============================================================================
// Close handling rule
// =============================================================================

TEST_F(FormaSurfaceTest, TheCursorIsSetOnTheWindowAndKeepsTheRestOfItsInputConfig)
{
    Core::InputConfig before;
    before.keyboard_enabled = false;
    before.cursor_mode = Core::CursorMode::HIDDEN;
    before.sticky_keys = true;
    window->set_input_config(before);
    auto picture = std::make_shared<Core::CursorImage>();
    picture->width = 4;
    picture->height = 4;
    picture->rgba.assign(64, 255);

    surface.set_cursor(picture);

    EXPECT_EQ(surface.cursor(), picture);
    EXPECT_EQ(window->get_input_config().cursor_image, picture);
    EXPECT_FALSE(window->get_input_config().keyboard_enabled);
    EXPECT_EQ(window->get_input_config().cursor_mode, Core::CursorMode::HIDDEN);
    EXPECT_TRUE(window->get_input_config().sticky_keys);

    surface.set_cursor(nullptr);

    EXPECT_EQ(surface.cursor(), nullptr);
    EXPECT_EQ(window->get_input_config().cursor_mode, Core::CursorMode::HIDDEN);
}

TEST_F(FormaSurfaceTest, ACursorAnotherPartOfTheWindowSetIsReplacedNotMerged)
{
    auto first = std::make_shared<Core::CursorImage>();
    auto second = std::make_shared<Core::CursorImage>();
    Core::InputConfig config;
    config.cursor_image = first;
    window->set_input_config(config);

    surface.set_cursor(second);

    EXPECT_EQ(surface.cursor(), second);
    EXPECT_EQ(window->get_input_config().cursor_image, second);
}

TEST(FormaSurfaceConfigTest, DetachOnCloseIsOnByDefault)
{
    const Forma::SurfaceConfig config;

    EXPECT_TRUE(config.detach_on_close);
    EXPECT_TRUE(config.should_detach_on_close());
}

TEST(FormaSurfaceConfigTest, DetachCanBeSwitchedOffWhenThereIsNoCloseHook)
{
    Forma::SurfaceConfig config;
    config.detach_on_close = false;

    EXPECT_FALSE(config.should_detach_on_close());
}

TEST(FormaSurfaceConfigTest, ACloseHookForcesDetachSoItCanNeverLoseTheWindowRelease)
{
    Forma::SurfaceConfig config;
    config.detach_on_close = false;
    config.on_close = [] { };

    EXPECT_TRUE(config.should_detach_on_close());
}

// =============================================================================
// Named regions
// =============================================================================

TEST_F(FormaSurfaceTest, CornerRegionsSitInsideTheScreenByTheMargin)
{
    surface_expect_near(surface.top_left(0.5F, 0.25F), AABB2D { .min = { -0.98F, 0.73F }, .max = { -0.48F, 0.98F } });
    surface_expect_near(surface.top_right(0.5F, 0.25F), AABB2D { .min = { 0.48F, 0.73F }, .max = { 0.98F, 0.98F } });
    surface_expect_near(surface.bottom_left(0.5F, 0.25F), AABB2D { .min = { -0.98F, -0.98F }, .max = { -0.48F, -0.73F } });
    surface_expect_near(surface.bottom_right(0.5F, 0.25F), AABB2D { .min = { 0.48F, -0.98F }, .max = { 0.98F, -0.73F } });
}

TEST_F(FormaSurfaceTest, CornerRegionsHonourAnExplicitMargin)
{
    surface_expect_near(surface.top_left(0.5F, 0.25F, 0.1F), AABB2D { .min = { -0.9F, 0.65F }, .max = { -0.4F, 0.9F } });
    surface_expect_near(surface.bottom_right(0.5F, 0.25F, 0.1F), AABB2D { .min = { 0.4F, -0.9F }, .max = { 0.9F, -0.65F } });
}

TEST_F(FormaSurfaceTest, StripsSpanTheFullEdgeInsetByTheMargin)
{
    surface_expect_near(surface.top_strip(0.2F), AABB2D { .min = { -1.F, 0.8F }, .max = { 1.F, 1.F } });
    surface_expect_near(surface.bottom_strip(0.2F), AABB2D { .min = { -1.F, -1.F }, .max = { 1.F, -0.8F } });
    surface_expect_near(surface.left_strip(0.3F), AABB2D { .min = { -1.F, -1.F }, .max = { -0.7F, 1.F } });
    surface_expect_near(surface.right_strip(0.3F), AABB2D { .min = { 0.7F, -1.F }, .max = { 1.F, 1.F } });
}

TEST_F(FormaSurfaceTest, StripsInsetFromTheEdgesByAMargin)
{
    surface_expect_near(surface.top_strip(0.2F, 0.05F), AABB2D { .min = { -0.95F, 0.75F }, .max = { 0.95F, 0.95F } });
    surface_expect_near(surface.left_strip(0.3F, 0.05F), AABB2D { .min = { -0.95F, -0.95F }, .max = { -0.65F, 0.95F } });
}

TEST_F(FormaSurfaceTest, CentreRectAndFullCoverTheMiddleAndTheWholeSurface)
{
    surface_expect_near(surface.center_rect(0.5F, 1.F), AABB2D { .min = { -0.25F, -0.5F }, .max = { 0.25F, 0.5F } });
    surface_expect_near(surface.full(), AABB2D { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } });
}

TEST_F(FormaSurfaceTest, NamedRegionsAreHittableOnceUsedAsElementBounds)
{
    const uint32_t id = surface.add(Forma::Element {}.with_bounds(surface.top_left(0.5F, 0.25F)));

    EXPECT_EQ(layer->hit_test({ -0.7F, 0.85F }), id);
    EXPECT_FALSE(layer->hit_test({ 0.7F, -0.85F }).has_value());
}

// =============================================================================
// Lists of elements, drag strips
// =============================================================================

TEST_F(FormaSurfaceTest, DestroyingAListTakesEveryElementInItOffAndNoOtherAndEmptiesIt)
{
    const auto add_box = [this] {
        return surface.layer().add(Forma::Element {}.with_rect({ -0.2F, -0.2F }, { 0.2F, 0.2F })).id();
    };
    const uint32_t mine = add_box();
    const uint32_t also_mine = add_box();
    const uint32_t not_mine = add_box();
    std::vector<uint32_t> owned { mine, also_mine };

    surface.destroy(owned);

    EXPECT_TRUE(owned.empty());
    EXPECT_EQ(surface.layer().get(mine), nullptr);
    EXPECT_EQ(surface.layer().get(also_mine), nullptr);
    EXPECT_NE(surface.layer().get(not_mine), nullptr);
}

TEST_F(FormaSurfaceTest, DestroyingAnEmptyListChangesNothingAndTheListCanBeFilledAgain)
{
    std::vector<uint32_t> owned;
    const uint32_t kept = surface.layer().add(Forma::Element {}.with_rect({ -0.2F, -0.2F }, { 0.2F, 0.2F })).id();

    surface.destroy(owned);
    owned.push_back(kept);
    surface.destroy(owned);
    surface.destroy(owned);

    EXPECT_TRUE(owned.empty());
    EXPECT_EQ(surface.layer().get(kept), nullptr);
}

TEST_F(FormaSurfaceTest, ADragStripIsMadeOnTheFirstCallAndMovedAndShownByTheNext)
{
    std::optional<uint32_t> strip;
    const AABB2D first { .min = { -0.1F, -1.F }, .max = { 0.1F, 1.F } };
    const AABB2D moved { .min = { 0.5F, -1.F }, .max = { 0.7F, 1.F } };

    surface.drag_strip(strip, first, [](glm::vec2) { });
    ASSERT_TRUE(strip.has_value());
    const uint32_t made = *strip;
    surface.layer().set_visible(made, false);
    surface.drag_strip(strip, moved, [](glm::vec2) { });

    EXPECT_EQ(*strip, made);
    const auto* element = surface.layer().get(made);
    ASSERT_NE(element, nullptr);
    EXPECT_TRUE(element->visible);
    ASSERT_TRUE(element->bounds_hint.has_value());
    surface_expect_near(*element->bounds_hint, moved);
}

TEST_F(FormaSurfaceTest, ADragStripGivesThePointerWhileTheLeftButtonDragsItAndNotTheRight)
{
    std::optional<uint32_t> strip;
    std::vector<glm::vec2> seen;
    surface.drag_strip(strip, { .min = { -0.1F, -1.F }, .max = { 0.1F, 1.F } },
        [&seen](glm::vec2 at) { seen.push_back(at); });

    window->move_to_ndc({ 0.F, 0.F });
    window->press(IO::MouseButtons::Right);
    window->move_to_ndc({ 0.05F, 0.F });
    window->release(IO::MouseButtons::Right);
    EXPECT_TRUE(seen.empty());

    window->move_to_ndc({ 0.F, 0.F });
    window->press(IO::MouseButtons::Left);
    window->move_to_ndc({ 0.05F, 0.F });
    window->move_to_ndc({ 0.06F, 0.2F });
    window->release(IO::MouseButtons::Left);

    ASSERT_EQ(seen.size(), 2U);
    EXPECT_NEAR(seen[0].x, 0.05F, 1e-4F);
    EXPECT_NEAR(seen[1].y, 0.2F, 1e-4F);
}

TEST_F(FormaSurfaceTest, ALaterDragStripCallKeepsTheFunctionTheStripWasMadeWith)
{
    std::optional<uint32_t> strip;
    int first_calls = 0;
    int later_calls = 0;
    const AABB2D box { .min = { -0.1F, -1.F }, .max = { 0.1F, 1.F } };
    surface.drag_strip(strip, box, [&first_calls](glm::vec2) { ++first_calls; });
    surface.drag_strip(strip, box, [&later_calls](glm::vec2) { ++later_calls; });

    window->move_to_ndc({ 0.F, 0.F });
    window->press(IO::MouseButtons::Left);
    window->move_to_ndc({ 0.05F, 0.F });
    window->release(IO::MouseButtons::Left);

    EXPECT_EQ(first_calls, 1);
    EXPECT_EQ(later_calls, 0);
}

}
