#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kinesis/Viewport/ScrollState.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

using Kinesis::AABB2D;
using Kinesis::ScrollState;

namespace {

    ScrollState tall_content()
    {
        ScrollState state;
        state.viewport_bounds = AABB2D { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
        state.content_bounds = AABB2D { .min = { -1.F, -5.F }, .max = { 1.F, 1.F } };
        return state;
    }

}

TEST(ScrollStateTest, DefaultStateHasNothingToScroll)
{
    ScrollState state;

    Kinesis::apply_scroll(state, { 3.F, 3.F });

    EXPECT_EQ(state.offset, glm::vec2(0.F));
}

TEST(DragToOffsetDeltaTest, ScalesTheViewportFractionByTheVisibleExtent)
{
    const glm::vec2 delta = Kinesis::drag_to_offset_delta({ 100.F, 50.F }, { 2.F, 1.F }, { 200.F, 100.F });

    EXPECT_FLOAT_EQ(delta.x, 1.F);
    EXPECT_FLOAT_EQ(delta.y, 0.5F);
}

TEST(DragToOffsetDeltaTest, MoreVisibleContentMovesFurtherPerPixel)
{
    const glm::vec2 narrow = Kinesis::drag_to_offset_delta({ 10.F, 10.F }, { 1.F, 1.F }, { 100.F, 100.F });
    const glm::vec2 wide = Kinesis::drag_to_offset_delta({ 10.F, 10.F }, { 4.F, 4.F }, { 100.F, 100.F });

    EXPECT_FLOAT_EQ(wide.x, narrow.x * 4.F);
    EXPECT_FLOAT_EQ(wide.y, narrow.y * 4.F);
}

TEST(DragToOffsetDeltaTest, ZeroDragIsZeroDelta)
{
    EXPECT_EQ(Kinesis::drag_to_offset_delta({ 0.F, 0.F }, { 2.F, 2.F }, { 100.F, 100.F }), glm::vec2(0.F));
}

TEST(ClampOffsetToContentTest, OffsetsInsideTheRangeAreUnchanged)
{
    const AABB2D content { .min = { -1.F, -3.F }, .max = { 2.F, 1.F } };

    EXPECT_EQ(Kinesis::clamp_offset_to_content({ 1.F, 2.F }, { 2.F, 2.F }, content), glm::vec2(1.F, 2.F));
}

TEST(ClampOffsetToContentTest, NegativeOffsetsClampToZero)
{
    const AABB2D content { .min = { -1.F, -3.F }, .max = { 2.F, 1.F } };

    EXPECT_EQ(Kinesis::clamp_offset_to_content({ -4.F, -0.5F }, { 2.F, 2.F }, content), glm::vec2(0.F));
}

TEST(ClampOffsetToContentTest, OffsetsPastTheFarEdgeClampToContentMinusViewport)
{
    const AABB2D content { .min = { -1.F, -3.F }, .max = { 2.F, 1.F } };

    EXPECT_EQ(Kinesis::clamp_offset_to_content({ 9.F, 9.F }, { 2.F, 2.F }, content), glm::vec2(1.F, 2.F));
}

TEST(ClampOffsetToContentTest, AnAxisWithNoExcessContentClampsToZero)
{
    const AABB2D content { .min = { 0.F, 0.F }, .max = { 1.F, 6.F } };

    const glm::vec2 clamped = Kinesis::clamp_offset_to_content({ 3.F, 3.F }, { 2.F, 2.F }, content);

    EXPECT_FLOAT_EQ(clamped.x, 0.F);
    EXPECT_FLOAT_EQ(clamped.y, 3.F);
}

TEST(ClampOffsetToContentTest, ContentEqualToTheViewportAllowsNoScroll)
{
    const AABB2D content { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };

    EXPECT_EQ(Kinesis::clamp_offset_to_content({ 0.7F, 0.7F }, { 2.F, 2.F }, content), glm::vec2(0.F));
}

TEST(ApplyScrollTest, AddsTheDeltaAndAccumulates)
{
    ScrollState state = tall_content();

    Kinesis::apply_scroll(state, { 0.F, 1.F });
    Kinesis::apply_scroll(state, { 0.F, 1.5F });

    EXPECT_EQ(state.offset, glm::vec2(0.F, 2.5F));
}

TEST(ApplyScrollTest, ClampsAtBothEnds)
{
    ScrollState state = tall_content();

    Kinesis::apply_scroll(state, { 0.F, 100.F });
    EXPECT_EQ(state.offset, glm::vec2(0.F, 4.F));

    Kinesis::apply_scroll(state, { 0.F, -100.F });
    EXPECT_EQ(state.offset, glm::vec2(0.F, 0.F));
}

TEST(ApplyScrollTest, ShrinkingContentPullsTheOffsetBackOnTheNextScroll)
{
    ScrollState state = tall_content();
    Kinesis::apply_scroll(state, { 0.F, 4.F });
    state.content_bounds.min.y = -3.F;

    Kinesis::apply_scroll(state, { 0.F, 0.F });

    EXPECT_EQ(state.offset, glm::vec2(0.F, 2.F));
}

TEST(ApplyScrollTest, HorizontalDeltaIsIgnoredWhenContentIsNoWiderThanTheViewport)
{
    ScrollState state = tall_content();

    Kinesis::apply_scroll(state, { 5.F, 1.F });

    EXPECT_FLOAT_EQ(state.offset.x, 0.F);
    EXPECT_FLOAT_EQ(state.offset.y, 1.F);
}

TEST(ApplyWheelScrollTest, ScalesTheWheelDeltaBySpeed)
{
    ScrollState state = tall_content();

    Kinesis::apply_wheel_scroll(state, 0.0, 2.0, 0.5F);

    EXPECT_EQ(state.offset, glm::vec2(0.F, 1.F));
}

TEST(ApplyWheelScrollTest, DefaultSpeedIsEightHundredthsPerTick)
{
    ScrollState state = tall_content();

    Kinesis::apply_wheel_scroll(state, 0.0, 1.0);

    EXPECT_FLOAT_EQ(state.offset.y, 0.08F);
}

TEST(ApplyWheelScrollTest, PositiveWheelDeltaIncreasesTheOffsetAndClamps)
{
    ScrollState state = tall_content();

    Kinesis::apply_wheel_scroll(state, 0.0, 1000.0, 0.5F);
    EXPECT_FLOAT_EQ(state.offset.y, 4.F);

    Kinesis::apply_wheel_scroll(state, 0.0, -1000.0, 0.5F);
    EXPECT_FLOAT_EQ(state.offset.y, 0.F);
}

TEST(ScrollViewTransformTest, TranslatesPointsByTheOffsetWithAnIdentityProjection)
{
    ScrollState state = tall_content();
    state.offset = { 0.25F, 1.5F };

    const auto transform = Kinesis::scroll_view_transform(state);
    const glm::vec4 moved = transform.view * glm::vec4(0.25F, 0.5F, 0.F, 1.F);

    EXPECT_FLOAT_EQ(moved.x, 0.5F);
    EXPECT_FLOAT_EQ(moved.y, 2.F);
    EXPECT_FLOAT_EQ(moved.z, 0.F);
    EXPECT_FLOAT_EQ(moved.w, 1.F);
    EXPECT_EQ(transform.projection, glm::mat4(1.F));
}

TEST(ScrollViewTransformTest, ZeroOffsetIsTheIdentityView)
{
    EXPECT_EQ(Kinesis::scroll_view_transform(ScrollState {}).view, glm::mat4(1.F));
}

namespace {

    size_t row_scroll_reference(size_t first, int by, size_t count, size_t fit)
    {
        const auto most = std::max<int64_t>(static_cast<int64_t>(count) - static_cast<int64_t>(fit), 0);
        return static_cast<size_t>(std::clamp<int64_t>(static_cast<int64_t>(first) + by, 0, most));
    }

}

TEST(RowScrollTest, StopsAtTheFirstRowAndAtTheLastPlaceItCanStand)
{
    EXPECT_EQ(Kinesis::scroll_first(0, -5, 10), 0U);
    EXPECT_EQ(Kinesis::scroll_first(3, -5, 10), 0U);
    EXPECT_EQ(Kinesis::scroll_first(8, 5, 10), 10U);
    EXPECT_EQ(Kinesis::scroll_first(10, 1, 10), 10U);
}

TEST(RowScrollTest, MovesByTheRowsAskedWhereThereIsRoom)
{
    EXPECT_EQ(Kinesis::scroll_first(4, 1, 10), 5U);
    EXPECT_EQ(Kinesis::scroll_first(4, -1, 10), 3U);
    EXPECT_EQ(Kinesis::scroll_first(4, 0, 10), 4U);
}

TEST(RowScrollTest, AFirstRowPastTheLastPlaceIsBroughtBackToIt)
{
    EXPECT_EQ(Kinesis::scroll_first(20, 0, 10), 10U);
    EXPECT_EQ(Kinesis::scroll_first(20, -3, 10), 10U);
}

TEST(RowScrollTest, ALastPlaceOfNothingKeepsEveryMoveAtTheFirstRow)
{
    for (const int by : { -4, 0, 1, 100 }) {
        EXPECT_EQ(Kinesis::scroll_first(0, by, 0), 0U) << by;
    }
}

TEST(RowScrollTest, TheExtremesOfAnIntDoNotWrap)
{
    EXPECT_EQ(Kinesis::scroll_first(5, std::numeric_limits<int>::max(), 100), 100U);
    EXPECT_EQ(Kinesis::scroll_first(5, std::numeric_limits<int>::min(), 100), 0U);
    EXPECT_EQ(Kinesis::scroll_first(0, std::numeric_limits<int>::min(), 100), 0U);
}

TEST(RowScrollTest, AListThatFitsEntirelyHasNowhereToScroll)
{
    EXPECT_EQ(Kinesis::scroll_first(0, 3, 4, 8), 0U);
    EXPECT_EQ(Kinesis::scroll_first(0, 3, 8, 8), 0U);
    EXPECT_EQ(Kinesis::scroll_first(0, 3, 0, 0), 0U);
}

TEST(RowScrollTest, AListLongerThanWhatFitsScrollsToItsLastFullPage)
{
    EXPECT_EQ(Kinesis::scroll_first(0, 100, 10, 3), 7U);
    EXPECT_EQ(Kinesis::scroll_first(6, 1, 10, 3), 7U);
    EXPECT_EQ(Kinesis::scroll_first(7, 1, 10, 3), 7U);
}

TEST(RowScrollTest, AgreesWithTheClampTheViewsWroteOutByHandOverEveryNearbyInput)
{
    for (size_t count = 0; count <= 12; ++count) {
        for (size_t fit = 0; fit <= 14; ++fit) {
            for (size_t first = 0; first <= 14; ++first) {
                for (int by = -15; by <= 15; ++by) {
                    ASSERT_EQ(Kinesis::scroll_first(first, by, count, fit), row_scroll_reference(first, by, count, fit))
                        << count << " " << fit << " " << first << " " << by;
                }
            }
        }
    }
}

}
