#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Primitives/FormFactory.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

namespace {

    const Kinesis::AABB2D k_track { .min = { -0.8F, -0.05F }, .max = { 0.8F, 0.05F } };
    constexpr float k_handle = 0.1F;

    struct FaderRig {
        Forma::Layer layer;
        Forma::Mapped<float> mapped;
        glm::vec2 shift {};

        FaderRig()
        {
            auto form = Forma::Geometry::horizontal_fader(
                k_track, k_handle, {}, {}, [this] { return shift; });
            auto buffer = std::make_shared<Buffers::FormaBuffer>(form.capacity, form.topology);
            mapped = Forma::make_mapped<float>(0.F, form.geometry, std::move(buffer));
            mapped.element.id = layer.add(mapped.element);
        }
    };

}

TEST(FormaMappedStateTest, WriteStoresTheValueAndBumpsTheVersion)
{
    Forma::MappedState<float> state;

    state.write(0.25F);
    state.write(0.5F);

    EXPECT_FLOAT_EQ(state.value, 0.5F);
    EXPECT_EQ(state.version, 2U);
}

TEST(FormaMappedTest, MakeMappedStartsWithAPendingFirstGeneration)
{
    FaderRig rig;

    EXPECT_FLOAT_EQ(rig.mapped.state->value, 0.F);
    EXPECT_EQ(rig.mapped.state->version, 1U);
    EXPECT_NE(rig.mapped.last_version, rig.mapped.state->version);
    EXPECT_FALSE(rig.mapped.element.bounds_hint.has_value());
}

TEST(FormaMappedTest, SyncGeneratesGeometryOnlyWhenTheVersionAdvances)
{
    int calls = 0;
    auto form = Forma::Geometry::horizontal_fader(k_track, k_handle);
    Forma::GeometryFn<float> counting = [&calls, inner = form.geometry](float v, std::vector<uint8_t>& out, Forma::Element& el) {
        ++calls;
        inner(v, out, el);
    };
    auto buffer = std::make_shared<Buffers::FormaBuffer>(form.capacity, form.topology);
    auto mapped = Forma::make_mapped<float>(0.F, counting, std::move(buffer));

    mapped.sync();
    mapped.sync();
    EXPECT_EQ(calls, 1);

    mapped.state->write(0.5F);
    mapped.sync();
    mapped.sync();
    EXPECT_EQ(calls, 2);
}

TEST(FormaMappedTest, ForceRedrawRegeneratesOnEverySync)
{
    int calls = 0;
    auto form = Forma::Geometry::horizontal_fader(k_track, k_handle);
    Forma::GeometryFn<float> counting = [&calls, inner = form.geometry](float v, std::vector<uint8_t>& out, Forma::Element& el) {
        ++calls;
        inner(v, out, el);
    };
    auto buffer = std::make_shared<Buffers::FormaBuffer>(form.capacity, form.topology);
    auto mapped = Forma::make_mapped<float>(0.F, counting, std::move(buffer));
    mapped.force_redraw_on_sync = true;

    mapped.sync();
    mapped.sync();
    mapped.sync();

    EXPECT_EQ(calls, 3);
}

TEST(FormaMappedTest, SyncIsANoOpWithoutStateOrGeometry)
{
    FaderRig rig;

    auto no_state = rig.mapped;
    no_state.state.reset();
    no_state.sync();
    EXPECT_FALSE(no_state.element.bounds_hint.has_value());

    auto no_geometry = rig.mapped;
    no_geometry.geometry_fn = nullptr;
    no_geometry.sync();
    EXPECT_FALSE(no_geometry.element.bounds_hint.has_value());
}

TEST(FormaMappedTest, SyncWithoutABufferStillRunsTheGeometry)
{
    FaderRig rig;
    rig.mapped.element.buffer = nullptr;

    rig.mapped.sync();

    EXPECT_TRUE(rig.mapped.element.bounds_hint.has_value());
    EXPECT_EQ(rig.mapped.last_version, rig.mapped.state->version);
}

TEST(FormaMappedTest, SyncWithALayerPublishesTheTrackBoundsAndContains)
{
    FaderRig rig;

    rig.mapped.sync(&rig.layer);

    ASSERT_TRUE(rig.layer.get(rig.mapped.element.id)->bounds_hint.has_value());
    const auto& bounds = *rig.layer.get(rig.mapped.element.id)->bounds_hint;
    EXPECT_EQ(bounds.min, k_track.min);
    EXPECT_EQ(bounds.max, k_track.max);
    EXPECT_EQ(rig.layer.hit_test({ 0.7F, 0.F }), rig.mapped.element.id);
}

TEST(FormaMappedTest, SyncWithALayerKeepsTheTrackHittableAsTheHandleMoves)
{
    FaderRig rig;
    rig.mapped.sync(&rig.layer);

    rig.mapped.state->write(1.F);
    rig.mapped.sync(&rig.layer);

    const auto& bounds = *rig.layer.get(rig.mapped.element.id)->bounds_hint;
    EXPECT_EQ(bounds.min, k_track.min);
    EXPECT_EQ(bounds.max, k_track.max);
    EXPECT_EQ(rig.layer.hit_test({ -0.7F, 0.F }), rig.mapped.element.id);
    EXPECT_EQ(rig.layer.hit_test({ 0.7F, 0.F }), rig.mapped.element.id);
}

TEST(FormaMappedTest, SyncWithoutALayerLeavesTheLayerCopyAtItsFirstPosition)
{
    FaderRig rig;
    rig.mapped.sync(&rig.layer);
    const auto first = *rig.layer.get(rig.mapped.element.id)->bounds_hint;

    rig.shift = { 1.F, 0.F };
    rig.mapped.state->write(1.F);
    rig.mapped.sync();

    ASSERT_TRUE(rig.mapped.element.bounds_hint.has_value());
    const auto shifted = *rig.mapped.element.bounds_hint;
    EXPECT_EQ(shifted.min, first.min + rig.shift);
    EXPECT_EQ(shifted.max, first.max + rig.shift);
    const auto& layer_bounds = *rig.layer.get(rig.mapped.element.id)->bounds_hint;
    EXPECT_EQ(layer_bounds.min, first.min);
    EXPECT_EQ(layer_bounds.max, first.max);
    EXPECT_FALSE(rig.layer.hit_test({ 1.5F, 0.F }).has_value());
    EXPECT_EQ(rig.layer.hit_test(first.center()), rig.mapped.element.id);
}

TEST(FormaMappedTest, SyncPublishesAContainsPredicateWhenTheGeometrySetsOne)
{
    Forma::Layer layer;
    auto form = Forma::Geometry::radial(k_track, 0.F, 1.F);
    auto buffer = std::make_shared<Buffers::FormaBuffer>(form.capacity, form.topology);
    auto mapped = Forma::make_mapped<float>(0.5F, form.geometry, std::move(buffer));
    mapped.element.id = layer.add(mapped.element);
    ASSERT_FALSE(static_cast<bool>(layer.get(mapped.element.id)->contains));

    mapped.sync(&layer);

    EXPECT_TRUE(static_cast<bool>(layer.get(mapped.element.id)->contains));
}

}
