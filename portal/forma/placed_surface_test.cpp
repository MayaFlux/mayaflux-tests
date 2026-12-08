#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Spatial/HitTest.hpp"
#include "MayaFlux/Portal/Forma/Layer.hpp"

#include <glm/gtc/matrix_transform.hpp>

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    namespace Forma = Portal::Forma;

    Kinesis::ViewTransform placed_view_camera()
    {
        return Kinesis::look_at_perspective({ 0.F, 0.F, 5.F }, { 0.F, 0.F, 0.F }, 1.5707964F, 1.F, 0.1F, 100.F);
    }

    std::function<glm::mat4()> placed_at(const glm::mat4& model)
    {
        return [model] { return model; };
    }

    uint32_t add_whole(Forma::Layer& layer)
    {
        return layer.add(Forma::Element {}.with_rect({ -1.F, -1.F }, { 1.F, 1.F }));
    }

    const glm::mat4 k_turned_away = glm::rotate(glm::mat4(1.F), glm::pi<float>(), { 0.F, 1.F, 0.F });

}

TEST(PlacedLayerTest, APlacedElementIsHitWhereItsPlaneShowsAndCarriesItsDistance)
{
    Forma::Layer layer;
    const uint32_t id = add_whole(layer);
    layer.set_placement(placed_view_camera, placed_at(glm::translate(glm::mat4(1.F), { 2.F, 0.F, 0.F })));

    const glm::vec2 shown { 0.4F, 0.F };
    const auto local = layer.local_point(id, shown);

    ASSERT_TRUE(local.has_value());
    EXPECT_NEAR(local->x, 0.F, 1e-3F);
    EXPECT_EQ(layer.hit_test(shown), id);
    EXPECT_FALSE(layer.hit_test({ 0.F, 0.F }).has_value());
    ASSERT_TRUE(layer.hit_depth(shown).has_value());
    EXPECT_GT(*layer.hit_depth(shown), 0.F);
}

TEST(PlacedLayerTest, AFlatElementReportsTheLowestDistance)
{
    Forma::Layer layer;
    (void)add_whole(layer);

    EXPECT_EQ(layer.hit_depth({ 0.F, 0.F }), std::numeric_limits<float>::lowest());
}

TEST(PlacedLayerTest, SeenFromBehindNothingIsHitOrDrawn)
{
    Forma::Layer layer;
    (void)add_whole(layer);
    layer.set_placement(placed_view_camera, placed_at(k_turned_away));

    EXPECT_FALSE(layer.hit_test({ 0.F, 0.F }).has_value());
    EXPECT_TRUE(layer.drawn_view().projection == glm::mat4(0.F));
}

TEST(PlacedLayerTest, TheDrawnViewPutsElementCoordinatesWhereThePointerFindsThem)
{
    const glm::mat4 model = glm::translate(glm::mat4(1.F), { -1.F, 0.5F, 0.F })
        * glm::rotate(glm::mat4(1.F), 0.5F, { 0.F, 1.F, 0.F });
    Forma::Layer layer;
    const uint32_t id = add_whole(layer);
    layer.set_placement(placed_view_camera, placed_at(model));

    const auto drawn = layer.drawn_view();
    const glm::vec4 clip = drawn.projection * drawn.view * glm::vec4(0.3F, -0.6F, 0.F, 1.F);
    const auto local = layer.local_point(id, glm::vec2(clip) / clip.w);

    ASSERT_TRUE(local.has_value());
    EXPECT_NEAR(local->x, 0.3F, 1e-3F);
    EXPECT_NEAR(local->y, -0.6F, 1e-3F);
}

TEST(PlacedLayerTest, RemovingThePlacementOrSettingAViewMakesTheLayerFlatAgain)
{
    Forma::Layer layer;
    (void)add_whole(layer);

    layer.set_placement(placed_view_camera, placed_at(k_turned_away));
    layer.set_placement({}, {});
    EXPECT_FALSE(layer.placed());
    EXPECT_TRUE(layer.hit_test({ 0.F, 0.F }).has_value());

    layer.set_placement(placed_view_camera, placed_at(k_turned_away));
    layer.set_view(std::nullopt);
    EXPECT_FALSE(layer.placed());
    EXPECT_TRUE(layer.hit_test({ 0.F, 0.F }).has_value());
}

TEST(PlacedLayerTest, AFlattenedPlacementIsNeverHit)
{
    Forma::Layer layer;
    (void)add_whole(layer);
    layer.set_placement(placed_view_camera, placed_at(glm::mat4(0.F)));

    EXPECT_FALSE(layer.hit_test({ 0.F, 0.F }).has_value());
}

namespace {

    uint32_t add_placed(Forma::Layer& layer, std::function<glm::mat4()> placement)
    {
        auto element = Forma::Element {}.with_rect({ -1.F, -1.F }, { 1.F, 1.F });
        element.placement = std::move(placement);
        return layer.add(std::move(element));
    }

    glm::vec2 seen_at(const Kinesis::ViewTransform& view, const glm::vec3& point)
    {
        const glm::vec4 clip = view.projection * view.view * glm::vec4(point, 1.F);
        return glm::vec2(clip) / clip.w;
    }

}

TEST(ElementPlacementTest, AnElementIsHitOnItsOwnPlaneUnderTheLayersView)
{
    Forma::Layer layer;
    layer.set_view(placed_view_camera());
    const uint32_t id = add_placed(layer, placed_at(glm::translate(glm::mat4(1.F), { 2.F, 0.F, 0.F })));

    const glm::vec2 shown = seen_at(placed_view_camera(), { 2.F, 0.F, 0.F });
    const auto local = layer.local_point(id, shown);

    ASSERT_TRUE(local.has_value());
    EXPECT_NEAR(local->x, 0.F, 1e-3F);
    EXPECT_NEAR(local->y, 0.F, 1e-3F);
    EXPECT_EQ(layer.hit_test(shown), id);
    EXPECT_FALSE(layer.hit_test({ 0.F, 0.F }).has_value());
    ASSERT_TRUE(layer.hit_depth(shown).has_value());
    EXPECT_GT(*layer.hit_depth(shown), 0.F);
}

TEST(ElementPlacementTest, OfTwoPlacedElementsTheNearerIsHitWhateverTheirOrder)
{
    for (const bool near_first : { true, false }) {
        Forma::Layer layer;
        layer.set_view(placed_view_camera());
        const auto near_plane = placed_at(glm::translate(glm::mat4(1.F), { 0.F, 0.F, 1.F }));
        const auto far_plane = placed_at(glm::mat4(1.F));

        uint32_t near_id {};
        if (near_first) {
            near_id = add_placed(layer, near_plane);
            (void)add_placed(layer, far_plane);
        } else {
            (void)add_placed(layer, far_plane);
            near_id = add_placed(layer, near_plane);
        }

        EXPECT_EQ(layer.hit_test({ 0.F, 0.F }), near_id) << "near first " << near_first;
    }
}

TEST(ElementPlacementTest, AFlatElementIsStillHitBeforeAPlacedOne)
{
    Forma::Layer layer;
    const uint32_t flat = add_whole(layer);
    (void)add_placed(layer, placed_at(glm::mat4(1.F)));
    layer.set_view(placed_view_camera());

    EXPECT_EQ(layer.hit_test({ 0.F, 0.F }), flat);
    EXPECT_EQ(layer.hit_depth({ 0.F, 0.F }), std::numeric_limits<float>::lowest());
}

TEST(ElementPlacementTest, AnElementsPlaneIsPlacedRelativeToThePlacedLayers)
{
    Forma::Layer layer;
    layer.set_placement(placed_view_camera, placed_at(glm::translate(glm::mat4(1.F), { 1.F, 0.F, 0.F })));
    const uint32_t id = add_placed(layer, placed_at(glm::translate(glm::mat4(1.F), { 1.F, 0.F, 0.F })));

    const auto local = layer.local_point(id, seen_at(placed_view_camera(), { 2.F, 0.5F, 0.F }));

    ASSERT_TRUE(local.has_value());
    EXPECT_NEAR(local->x, 0.F, 1e-3F);
    EXPECT_NEAR(local->y, 0.5F, 1e-3F);
}

TEST(ElementPlacementTest, ItsDrawnViewPutsItsCoordinatesWhereThePointerFindsThem)
{
    const glm::mat4 model = glm::translate(glm::mat4(1.F), { -1.F, 0.5F, 0.F })
        * glm::rotate(glm::mat4(1.F), 0.5F, { 0.F, 1.F, 0.F });
    Forma::Layer layer;
    layer.set_view(placed_view_camera());
    const uint32_t id = add_placed(layer, placed_at(model));

    const auto drawn = layer.drawn_view(id);
    const glm::vec4 clip = drawn.projection * drawn.view * glm::vec4(0.3F, -0.6F, 0.F, 1.F);
    const auto local = layer.local_point(id, glm::vec2(clip) / clip.w);

    ASSERT_TRUE(local.has_value());
    EXPECT_NEAR(local->x, 0.3F, 1e-3F);
    EXPECT_NEAR(local->y, -0.6F, 1e-3F);
}

TEST(ElementPlacementTest, AnElementSeenFromBehindDrawsNothingWhileTheLayerStillDraws)
{
    Forma::Layer layer;
    layer.set_view(placed_view_camera());
    const uint32_t id = add_placed(layer, placed_at(k_turned_away));

    EXPECT_TRUE(layer.drawn_view(id).projection == glm::mat4(0.F));
    EXPECT_FALSE(layer.drawn_view().projection == glm::mat4(0.F));
    EXPECT_FALSE(layer.hit_test({ 0.F, 0.F }).has_value());
}

TEST(ElementPlacementTest, AMissingOrUnplacedElementDrawsWithTheLayersView)
{
    Forma::Layer layer;
    layer.set_view(placed_view_camera());
    const uint32_t flat = add_whole(layer);

    EXPECT_TRUE(layer.drawn_view(flat).view == layer.drawn_view().view);
    EXPECT_TRUE(layer.drawn_view(flat).projection == layer.drawn_view().projection);
    EXPECT_TRUE(layer.drawn_view(9999U).view == layer.drawn_view().view);
}

TEST(ElementPlacementTest, ThePlacementIsReadOnEveryEvent)
{
    auto model = std::make_shared<glm::mat4>(1.F);
    Forma::Layer layer;
    layer.set_view(placed_view_camera());
    const uint32_t id = add_placed(layer, [model] { return *model; });
    const glm::vec2 aside = seen_at(placed_view_camera(), { 3.F, 0.F, 0.F });

    EXPECT_FALSE(layer.hit_test(aside).has_value());

    *model = glm::translate(glm::mat4(1.F), { 3.F, 0.F, 0.F });

    EXPECT_EQ(layer.hit_test(aside), id);
}

}
