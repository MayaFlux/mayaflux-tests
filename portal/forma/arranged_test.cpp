#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Primitives/Arranged.hpp"
#include "MayaFlux/Portal/Forma/Primitives/FormFactory.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

class FormaArrangedTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        surface.emplace(make_surface("arranged"));
    }

    void TearDown() override
    {
        surface.reset();
        FormaRigTest::TearDown();
    }

    uint32_t add_element()
    {
        return surface->layer().add(Forma::Element {}).id();
    }

    std::shared_ptr<Forma::Arranged> sized(uint32_t id, float height)
    {
        return Forma::Arranged::element(surface->layer_ptr(), id, { .size = { 0.F, height } });
    }

    bool shown(uint32_t id) { return surface->layer().get(id)->visible; }

    float top(uint32_t id) { return surface->layer().get(id)->bounds_hint->max.y; }

    void click(glm::vec2 ndc)
    {
        window->move_to_ndc(ndc);
        window->press(IO::MouseButtons::Left);
        window->release(IO::MouseButtons::Left);
    }

    const Kinesis::AABB2D k_area { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
    std::optional<Forma::Surface> surface;
};

TEST(FormaClaimTest, PixelsCountOnlyWhenTheExtentIsKnown)
{
    const Forma::Claim claim { .size = { 0.1F, 0.F }, .pixels = { 0.F, 30.F } };

    EXPECT_EQ(claim.resolved({ 0, 0 }).length.y, 0.F);
    EXPECT_NEAR(claim.resolved({ 400, 300 }).length.y, 0.2F, 1e-6F);
    EXPECT_NEAR(claim.resolved({ 400, 300 }).length.x, 0.1F, 1e-6F);
}

TEST_F(FormaArrangedTest, AHiddenNodeTakesNoRoomAndComesBackWhereItWas)
{
    const uint32_t a = add_element();
    const uint32_t b = add_element();
    const uint32_t c = add_element();
    auto root = Forma::Arranged::group(Forma::column());
    root->add(sized(a, 0.2F));
    auto middle = root->add(sized(b, 0.3F));
    root->add(sized(c, 0.2F));

    root->arrange(k_area);
    EXPECT_NEAR(top(c), 0.5F, 1e-5F);

    middle->hidden = true;
    root->rearrange();
    EXPECT_FALSE(shown(b));
    EXPECT_NEAR(top(c), 0.8F, 1e-5F);

    middle->hidden = false;
    root->rearrange();
    EXPECT_TRUE(shown(b));
    EXPECT_NEAR(top(c), 0.5F, 1e-5F);
}

TEST_F(FormaArrangedTest, ShowingAnElementAgainDoesNotOpenWhatWasClosedUnderIt)
{
    const uint32_t header = add_element();
    const uint32_t open = add_element();
    const uint32_t closed = add_element();
    surface->layer().relate(header, open);
    surface->layer().relate(header, closed);
    surface->layer().set_visible(closed, false);

    auto node = sized(header, 0.2F);
    auto root = Forma::Arranged::group(Forma::column(), { node });
    root->arrange(k_area);

    node->hidden = true;
    root->rearrange();
    root->rearrange();
    EXPECT_FALSE(shown(open));
    node->hidden = false;
    root->rearrange();

    EXPECT_TRUE(shown(header));
    EXPECT_TRUE(shown(open));
    EXPECT_FALSE(shown(closed));
}

TEST_F(FormaArrangedTest, AHiddenGroupHidesEverythingUnderItAndNestedGroupsMeasureUp)
{
    const uint32_t a = add_element();
    const uint32_t b = add_element();
    const uint32_t after = add_element();
    auto section = Forma::Arranged::group(Forma::column(), { sized(a, 0.2F), sized(b, 0.2F) });
    auto root = Forma::Arranged::group(Forma::column(), { section, sized(after, 0.1F) });

    root->arrange(k_area);
    EXPECT_NEAR(top(after), 0.6F, 1e-5F);

    section->hidden = true;
    root->rearrange();

    EXPECT_FALSE(shown(a));
    EXPECT_FALSE(shown(b));
    EXPECT_NEAR(top(after), 1.F, 1e-5F);
}

TEST_F(FormaArrangedTest, ARemovedElementOrADroppedLayerIsSkipped)
{
    const uint32_t gone = add_element();
    const uint32_t kept = add_element();
    auto root = Forma::Arranged::group(Forma::column(), { sized(gone, 0.2F), sized(kept, 0.2F) });
    surface->layer().remove(gone);

    root->arrange(k_area);

    EXPECT_NEAR(top(kept), 0.8F, 1e-5F);

    auto lone = std::make_shared<Forma::Layer>();
    const uint32_t id = lone->add(Forma::Element {}).id();
    auto orphan = Forma::Arranged::element(lone, id, {});
    lone.reset();
    orphan->arrange(k_area);
}

TEST_F(FormaArrangedTest, AFormIsMadeAgainForItsBoxAndStillInteracts)
{
    auto fader = Forma::arranged_form<float>(
        *surface, [](const Kinesis::AABB2D& box) { return Forma::Geometry::horizontal_fader(box, 0.02F); },
        0.5F, { .size = { 0.F, 0.2F } });
    const uint32_t id = fader.mapped.element.id;
    int heard = 0;
    Vruta::WindowEventFilter pressing(Core::WindowEventType::MOUSE_BUTTON_PRESSED);
    pressing.button = IO::MouseButtons::Left;
    surface->ctx().subscribe(id, pressing, [&](uint32_t, const Core::WindowEvent&, glm::vec2) { ++heard; });

    auto spacer = Forma::Arranged::leaf({ .size = { 0.F, 1.F } }, {});
    auto root = Forma::Arranged::group(Forma::column(), { spacer, fader.node });
    root->arrange(k_area);

    const auto bounds = surface->layer().get(id)->bounds_hint;
    ASSERT_TRUE(bounds);
    EXPECT_NEAR(bounds->min.y, -0.2F, 1e-5F);
    const glm::vec2 handle = bounds->center();
    click(handle);
    EXPECT_EQ(heard, 1);

    window->move_to_ndc(handle);
    window->press(IO::MouseButtons::Left);
    window->move_to_ndc({ 0.5F, handle.y });
    window->release(IO::MouseButtons::Left);
    EXPECT_NEAR(fader.mapped.state->value, 0.75F, 0.03F);

    spacer->hidden = true;
    root->rearrange();
    EXPECT_NEAR(surface->layer().get(id)->bounds_hint->max.y, 1.F, 1e-5F);
    EXPECT_NEAR(fader.mapped.state->value, 0.75F, 0.03F);
}

TEST_F(FormaArrangedTest, AFollowedTreeResolvesPixelClaimsAgainAfterAResize)
{
    const uint32_t a = add_element();
    const uint32_t b = add_element();
    auto root = Forma::Arranged::group(Forma::column(),
        { Forma::Arranged::element(surface->layer_ptr(), a, { .pixels = { 0.F, 30.F } }), sized(b, 0.1F) });
    root->arrange(k_area, { 400, 300 });
    const uint32_t anchor = root->follow(*surface);
    EXPECT_NEAR(top(b), 0.8F, 1e-5F);

    window->resize(400, 600);
    EXPECT_NEAR(top(b), 0.9F, 1e-5F);

    surface->ctx().unbind(anchor);
    window->resize(400, 150);
    EXPECT_NEAR(top(b), 0.9F, 1e-5F);
}

}
