#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Viewport/ViewAxis.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kinesis::AABB1D;
    using Kinesis::ViewAxis;

    ViewAxis view_axis_of(double records = 1000.0)
    {
        return ViewAxis::over({ .min = -0.5, .max = 0.5 }, { .min = 0.0, .max = records });
    }

    TEST(ViewAxisTest, TheEndsOfTheSurfaceAreTheEndsOfTheContentAndBack)
    {
        const auto axis = view_axis_of();

        EXPECT_DOUBLE_EQ(axis.to_content(-0.5), 0.0);
        EXPECT_DOUBLE_EQ(axis.to_content(0.0), 500.0);
        EXPECT_DOUBLE_EQ(axis.to_content(0.5), 1000.0);
        EXPECT_DOUBLE_EQ(axis.to_surface(250.0), -0.25);
    }

    TEST(ViewAxisTest, APositionOffTheAxisReadsAsTheNearestVisibleContent)
    {
        const auto axis = view_axis_of();

        EXPECT_DOUBLE_EQ(axis.to_content(-3.0), 0.0);
        EXPECT_DOUBLE_EQ(axis.to_content(9.0), 1000.0);
    }

    TEST(ViewAxisTest, EitherDragDirectionGivesTheSameOrderedStretch)
    {
        const auto axis = view_axis_of();
        const AABB1D want { .min = 250.0, .max = 750.0 };

        EXPECT_EQ(axis.between(-0.25, 0.25), want);
        EXPECT_EQ(axis.between(0.25, -0.25), want);
    }

    TEST(ViewAxisTest, ASurfaceRunningDownwardsStillGivesOrderedResults)
    {
        const auto axis = ViewAxis::over({ .min = 100.0, .max = 0.0 }, { .min = 0.0, .max = 10.0 });

        EXPECT_DOUBLE_EQ(axis.to_content(100.0), 0.0);
        EXPECT_DOUBLE_EQ(axis.to_content(25.0), 7.5);
        EXPECT_EQ(axis.between(25.0, 75.0), (AABB1D { .min = 2.5, .max = 7.5 }));
        EXPECT_EQ(axis.area({ .min = 2.5, .max = 7.5 }), (std::optional<AABB1D>(AABB1D { .min = 25.0, .max = 75.0 })));
    }

    TEST(ViewAxisTest, AnAreaIsClippedToWhatIsVisibleAndNothingWhenNoneIs)
    {
        auto axis = view_axis_of();
        axis.show({ .min = 0.0, .max = 500.0 });

        const auto half = axis.area({ .min = 250.0, .max = 900.0 });
        ASSERT_TRUE(half.has_value());
        EXPECT_DOUBLE_EQ(half->min, 0.0);
        EXPECT_DOUBLE_EQ(half->max, 0.5);

        EXPECT_FALSE(axis.area({ .min = 600.0, .max = 700.0 }).has_value());
        EXPECT_FALSE(axis.area({ .min = 500.0, .max = 700.0 }).has_value());
        EXPECT_TRUE(axis.area({ .min = 500.0, .max = 500.0 }).has_value());
    }

    TEST(ViewAxisTest, ZoomingKeepsTheContentUnderThePositionInPlace)
    {
        auto axis = view_axis_of();
        const double before = axis.to_content(0.2);

        axis.zoom(0.2, 4.0, 1.0);

        EXPECT_DOUBLE_EQ(axis.visible.width(), 250.0);
        EXPECT_NEAR(axis.to_content(0.2), before, 1.0e-9);
    }

    TEST(ViewAxisTest, ZoomStopsAtTheSmallestExtentAndAtTheWholeContent)
    {
        auto axis = view_axis_of();

        axis.zoom(0.0, 1.0e9, 8.0);
        EXPECT_DOUBLE_EQ(axis.visible.width(), 8.0);

        axis.zoom(0.5, 1.0e-9, 8.0);
        EXPECT_EQ(axis.visible, axis.full);

        axis.zoom(0.0, 1.0e9, 5000.0);
        EXPECT_EQ(axis.visible, axis.full);
    }

    TEST(ViewAxisTest, ZoomIgnoresAFactorThatIsNotAPositiveNumber)
    {
        auto axis = view_axis_of();

        for (const double factor : { 0.0, -2.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity() }) {
            axis.zoom(0.0, factor, 1.0);
            EXPECT_EQ(axis.visible, axis.full) << factor;
        }
    }

    TEST(ViewAxisTest, PanningFollowsThePointerAndStopsAtTheEnds)
    {
        auto axis = view_axis_of();
        axis.show({ .min = 400.0, .max = 600.0 });

        axis.pan(0.0, 0.5);
        EXPECT_DOUBLE_EQ(axis.visible.min, 300.0);
        EXPECT_DOUBLE_EQ(axis.visible.width(), 200.0);

        axis.pan(-50.0, 50.0);
        EXPECT_DOUBLE_EQ(axis.visible.min, 0.0);
        axis.pan(50.0, -50.0);
        EXPECT_DOUBLE_EQ(axis.visible.max, 1000.0);
    }

    TEST(ViewAxisTest, ShowOrdersItsEndsAndKeepsInsideTheContent)
    {
        auto axis = view_axis_of();

        axis.show({ .min = 1100.0, .max = 900.0 });
        EXPECT_EQ(axis.visible, (AABB1D { .min = 800.0, .max = 1000.0 }));

        axis.show({ .min = -5000.0, .max = 5000.0 });
        EXPECT_EQ(axis.visible, axis.full);

        axis.show({ .min = 10.0, .max = 20.0 });
        axis.reset();
        EXPECT_EQ(axis.visible, axis.full);
    }

    TEST(ViewAxisTest, AStretchChosenStaysOnTheSameContentWhenZoomed)
    {
        auto axis = view_axis_of();
        const auto chosen = axis.between(-0.1, 0.1);
        const auto narrow = axis.area(chosen);

        axis.zoom(0.0, 2.0, 1.0);
        const auto wide = axis.area(chosen);

        ASSERT_TRUE(narrow.has_value());
        ASSERT_TRUE(wide.has_value());
        EXPECT_NEAR(wide->width(), 2.0 * narrow->width(), 1.0e-9);
        const auto again = axis.between(wide->min, wide->max);
        EXPECT_NEAR(again.min, chosen.min, 1.0e-9);
        EXPECT_NEAR(again.max, chosen.max, 1.0e-9);
    }

    TEST(ViewAxisTest, SingleRecordsStayDistinctFarIntoLongContent)
    {
        auto axis = view_axis_of(100'000'000.0);

        axis.show({ .min = 90'000'000.0, .max = 90'000'008.0 });

        EXPECT_DOUBLE_EQ(axis.to_content(-0.5), 90'000'000.0);
        EXPECT_DOUBLE_EQ(axis.to_content(-0.375), 90'000'001.0);
    }

    TEST(ViewAxisTest, AnEmptySurfaceAndEmptyContentGiveFiniteResults)
    {
        auto flat = ViewAxis::over({ .min = 0.0, .max = 0.0 }, { .min = 0.0, .max = 10.0 });
        EXPECT_DOUBLE_EQ(flat.to_content(1.0), 0.0);
        flat.zoom(1.0, 2.0, 1.0);
        EXPECT_DOUBLE_EQ(flat.visible.min, 0.0);

        auto nothing = view_axis_of(0.0);
        nothing.zoom(0.0, 2.0, 1.0);
        nothing.pan(0.0, 1.0);
        EXPECT_DOUBLE_EQ(nothing.to_surface(5.0), -0.5);
        EXPECT_EQ(nothing.visible, nothing.full);
    }

    TEST(ViewAxisTest, IntervalsIntersectOnlyWhereBothAre)
    {
        const AABB1D a { .min = 0.0, .max = 10.0 };

        EXPECT_EQ(a.intersection({ .min = 5.0, .max = 20.0 }), (std::optional<AABB1D>(AABB1D { .min = 5.0, .max = 10.0 })));
        EXPECT_EQ(a.intersection({ .min = 10.0, .max = 20.0 }), (std::optional<AABB1D>(AABB1D { .min = 10.0, .max = 10.0 })));
        EXPECT_FALSE(a.intersection({ .min = 11.0, .max = 20.0 }).has_value());
    }

    TEST(ViewAxisTest, TwoStretchesMakeTheirSurfaceRectangle)
    {
        const auto area = Kinesis::area_of({ .min = -0.5, .max = 0.25 }, { .min = 0.0, .max = 0.75 });

        EXPECT_EQ(area.min, glm::vec2(-0.5F, 0.0F));
        EXPECT_EQ(area.max, glm::vec2(0.25F, 0.75F));
    }

} // namespace
} // namespace MayaFlux::Test
