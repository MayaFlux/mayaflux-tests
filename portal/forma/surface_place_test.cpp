#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Viewport/ViewTransform.hpp"
#include "MayaFlux/Portal/Forma/Primitives/Geometry.hpp"

#include <glm/gtc/matrix_transform.hpp>

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
using Kinesis::AABB2D;

namespace {

    const AABB2D k_place_hint { .min = { -0.5F, -0.5F }, .max = { 0.5F, 0.5F } };

    Kinesis::ViewTransform surface_place_camera()
    {
        return Kinesis::look_at_perspective({ 0.F, 0.F, 5.F }, { 0.F, 0.F, 0.F }, 1.5707964F, 1.F, 0.1F, 100.F);
    }

    std::function<glm::mat4()> moved_by(glm::vec3 offset)
    {
        return [offset] { return glm::translate(glm::mat4(1.F), offset); };
    }

    Forma::Geometry::Form<float> surface_place_quad()
    {
        return Forma::Geometry::Form<float> { [](float, std::vector<uint8_t>& bytes, Forma::Element& element) {
            bytes.assign(sizeof(Kakshya::MeshVertex) * 4, 0);
            element.bounds_hint = k_place_hint;
        } };
    }

    glm::vec2 surface_place_seen(const glm::vec3& point)
    {
        const auto view = surface_place_camera();
        const glm::vec4 clip = view.projection * view.view * glm::vec4(point, 1.F);
        return glm::vec2(clip) / clip.w;
    }

}

class FormaSurfacePlaceTest : public FormaRigTest {
protected:
    Forma::Surface viewed(const std::string& name)
    {
        auto surface = make_surface(name);
        surface.set_view(surface_place_camera());
        return surface;
    }
};

TEST_F(FormaSurfacePlaceTest, PlacingMovesTheElementIntoADepthTestedBufferOfItsOwnAndHitsItThere)
{
    auto surface = viewed("place-own-buffer");
    auto item = Forma::create<float>(surface, surface_place_quad(), 0.F);
    const auto shared = item.element.buffer.buffer();
    const glm::vec2 shown = surface_place_seen({ 2.F, 0.F, 0.F });

    surface.place(item.element.id, moved_by({ 2.F, 0.F, 0.F }));

    const auto own = item.element.buffer.buffer();
    ASSERT_NE(own, nullptr);
    EXPECT_NE(own, shared);
    EXPECT_NE(item.element.buffer.slice(), 0U);
    EXPECT_EQ(own->get_render_config().draw_band, std::optional(Portal::Graphics::DrawBand::TRANSLUCENT));
    EXPECT_TRUE(own->get_render_config().depth_test.has_value());
    EXPECT_EQ(surface.layer().hit_test(shown), item.element.id);
    EXPECT_FALSE(surface.layer().hit_test({ 0.F, 0.F }).has_value());
}

TEST_F(FormaSurfacePlaceTest, PuttingAnElementBackReturnsItToTheSharedBufferAndTheLayersPlane)
{
    auto surface = viewed("place-put-back");
    auto item = Forma::create<float>(surface, surface_place_quad(), 0.F);
    surface.place(item.element.id, moved_by({ 2.F, 0.F, 0.F }));
    const auto own = item.element.buffer.buffer();

    surface.place(item.element.id, {});

    EXPECT_EQ(item.element.buffer.buffer(), surface.layer().batch());
    EXPECT_TRUE(own->needs_removal());
    ASSERT_NE(surface.layer().get(item.element.id), nullptr);
    EXPECT_FALSE(surface.layer().get(item.element.id)->placement);
    EXPECT_EQ(surface.layer().hit_test({ 0.F, 0.F }), item.element.id);
    EXPECT_FALSE(surface.layer().hit_test(surface_place_seen({ 2.F, 0.F, 0.F })).has_value());
}

TEST_F(FormaSurfacePlaceTest, WhatAnElementOwnsTravelsWithItAndNothingElseDoes)
{
    auto surface = viewed("place-owned");
    auto item = Forma::create<float>(surface, surface_place_quad(), 0.F);
    auto detail = Forma::create<float>(surface, surface_place_quad(), 0.F);
    auto apart = Forma::create<float>(surface, surface_place_quad(), 0.F);
    ASSERT_TRUE(surface.layer().own(item.element.id, detail.element.id));

    surface.place(item.element.id, moved_by({ 2.F, 0.F, 0.F }));

    EXPECT_EQ(detail.element.buffer.buffer(), item.element.buffer.buffer());
    EXPECT_TRUE(surface.layer().get(detail.element.id)->placement);
    EXPECT_NE(apart.element.buffer.buffer(), item.element.buffer.buffer());
    EXPECT_FALSE(surface.layer().get(apart.element.id)->placement);
    EXPECT_EQ(surface.layer().hit_test({ 0.F, 0.F }), apart.element.id);
}

TEST_F(FormaSurfacePlaceTest, PlacingAgainKeepsTheBufferAndMovesWhereItIsHit)
{
    auto surface = viewed("place-again");
    auto item = Forma::create<float>(surface, surface_place_quad(), 0.F);
    surface.place(item.element.id, moved_by({ 2.F, 0.F, 0.F }));
    const auto own = item.element.buffer.buffer();

    surface.place(item.element.id, moved_by({ -2.F, 0.F, 0.F }));

    EXPECT_EQ(item.element.buffer.buffer(), own);
    EXPECT_FALSE(own->needs_removal());
    EXPECT_EQ(surface.layer().hit_test(surface_place_seen({ -2.F, 0.F, 0.F })), item.element.id);
    EXPECT_FALSE(surface.layer().hit_test(surface_place_seen({ 2.F, 0.F, 0.F })).has_value());
}

TEST_F(FormaSurfacePlaceTest, DestroyingAPlacedElementRetiresItsBufferAndLeavesNothingToPutBack)
{
    auto surface = viewed("place-destroy");
    auto item = Forma::create<float>(surface, surface_place_quad(), 0.F);
    auto other = Forma::create<float>(surface, surface_place_quad(), 0.F);
    surface.place(item.element.id, moved_by({ 2.F, 0.F, 0.F }));
    const auto own = item.element.buffer.buffer();

    surface.destroy(item.element.id);

    EXPECT_TRUE(own->needs_removal());
    surface.place(item.element.id, {});
    surface.place(other.element.id, moved_by({ -2.F, 0.F, 0.F }));
    EXPECT_NE(other.element.buffer.buffer(), own);
    EXPECT_EQ(surface.layer().hit_test(surface_place_seen({ -2.F, 0.F, 0.F })), other.element.id);
}

TEST_F(FormaSurfacePlaceTest, AnElementWithAWholeBufferOfItsOwnKeepsItAndIsHitOnThePlane)
{
    auto surface = viewed("place-whole-buffer");
    const auto whole = Forma::create_buffer(surface.render_config());
    const uint32_t id = surface.add(Forma::Element {}.with_buffer(whole).with_bounds(k_place_hint)).id();

    surface.place(id, moved_by({ 2.F, 0.F, 0.F }));

    EXPECT_EQ(surface.layer().get(id)->buffer.buffer(), whole);
    EXPECT_FALSE(whole->needs_removal());
    EXPECT_EQ(surface.layer().hit_test(surface_place_seen({ 2.F, 0.F, 0.F })), id);
}

TEST_F(FormaSurfacePlaceTest, AMissingIdIsIgnored)
{
    auto surface = viewed("place-missing");
    auto item = Forma::create<float>(surface, surface_place_quad(), 0.F);
    const auto shared = item.element.buffer.buffer();

    surface.place(9999U, moved_by({ 2.F, 0.F, 0.F }));

    EXPECT_EQ(item.element.buffer.buffer(), shared);
    EXPECT_FALSE(surface.layer().get(item.element.id)->placement);
}

} // namespace MayaFlux::Test
