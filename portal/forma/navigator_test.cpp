#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Primitives/Navigator.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
using Kinesis::AABB1D;
using Kinesis::ViewAxis;

class FormaNavigatorTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        surface.emplace(make_surface("navigator"));
    }

    void TearDown() override
    {
        surface.reset();
        FormaRigTest::TearDown();
    }

    uint32_t add(float x0, float y0, float x1, float y1)
    {
        return surface->layer().add(Forma::Element {}.with_rect({ x0, y0 }, { x1, y1 }).non_interactive());
    }

    Forma::Navigator attach(uint32_t id, float x0, float x1, Forma::NavigatorOptions options = {})
    {
        return Forma::Navigator::attach(*surface, id,
            ViewAxis::over({ .min = x0, .max = x1 }, { .min = 0.0, .max = 100.0 }),
            ViewAxis::over({ .min = -0.5, .max = 0.5 }, { .min = 0.0, .max = 10.0 }),
            options);
    }

    void drag(glm::vec2 from, glm::vec2 to, IO::MouseButtons button = IO::MouseButtons::Left)
    {
        window->move_to_ndc(from);
        window->press(button);
        window->move_to_ndc(to);
        window->release(button);
    }

    void scroll_at(glm::vec2 at, double steps)
    {
        window->move_to_ndc(at);
        window->scroll(0.0, steps);
    }

    static void expect_stretch(const AABB1D& got, double min, double max)
    {
        EXPECT_NEAR(got.min, min, 1.0e-3);
        EXPECT_NEAR(got.max, max, 1.0e-3);
    }

    std::optional<Forma::Surface> surface;
};

TEST_F(FormaNavigatorTest, ADragSelectsTheSameContentInEitherDirection)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);

    drag({ -0.25F, -0.25F }, { 0.25F, 0.25F });
    ASSERT_TRUE(navigator.selection().has_value());
    expect_stretch(navigator.selection()->across, 25.0, 75.0);
    expect_stretch(navigator.selection()->up, 2.5, 7.5);

    drag({ 0.25F, 0.25F }, { -0.25F, -0.25F });
    ASSERT_TRUE(navigator.selection().has_value());
    expect_stretch(navigator.selection()->across, 25.0, 75.0);
    expect_stretch(navigator.selection()->up, 2.5, 7.5);
}

TEST_F(FormaNavigatorTest, ANamedButtonSelectsAndLeavesTheLeftOneFree)
{
    Forma::NavigatorOptions options;
    options.select_button = IO::MouseButtons::Right;
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F, options);

    drag({ -0.25F, -0.25F }, { 0.25F, 0.25F });
    EXPECT_FALSE(navigator.selection().has_value());

    drag({ -0.25F, -0.25F }, { 0.25F, 0.25F }, IO::MouseButtons::Right);
    ASSERT_TRUE(navigator.selection().has_value());
    expect_stretch(navigator.selection()->across, 25.0, 75.0);

    drag({ 0.0F, 0.0F }, { 0.1F, 0.1F });
    EXPECT_TRUE(navigator.selection().has_value());
}

TEST_F(FormaNavigatorTest, ADragThatLeavesTheElementStopsAtTheEndsOfTheContent)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);

    drag({ 0.0F, 0.0F }, { 0.9F, -0.9F });

    ASSERT_TRUE(navigator.selection().has_value());
    expect_stretch(navigator.selection()->across, 50.0, 100.0);
    expect_stretch(navigator.selection()->up, 0.0, 5.0);
}

TEST_F(FormaNavigatorTest, APressClearsTheSelectionAndHidesTheOutline)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);
    int changes = 0;
    navigator.on_select([&](const auto&) { ++changes; });
    drag({ -0.25F, -0.25F }, { 0.25F, 0.25F });
    ASSERT_TRUE(surface->layer().get(navigator.overlay_id())->visible);

    window->move_to_ndc({ 0.0F, 0.0F });
    window->press(IO::MouseButtons::Left);
    window->release(IO::MouseButtons::Left);

    EXPECT_FALSE(navigator.selection().has_value());
    EXPECT_FALSE(surface->layer().get(navigator.overlay_id())->visible);
    EXPECT_EQ(changes, 2);
}

TEST_F(FormaNavigatorTest, ASelectionReportsItsBeginningItsChangesAndOneEnd)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);
    std::vector<std::string> seen;
    const auto note = [&seen](const char* what) {
        return [&seen, what](const std::optional<Forma::NavigatorSelection>& selection) {
            seen.push_back(std::string(what) + (selection ? " some" : " none"));
        };
    };
    navigator.on_select(note("changed"), note("begin"), note("end"));

    window->move_to_ndc({ -0.25F, -0.25F });
    window->press(IO::MouseButtons::Left);
    window->move_to_ndc({ 0.0F, 0.0F });
    window->move_to_ndc({ 0.9F, 0.9F });
    window->release(IO::MouseButtons::Left);
    EXPECT_EQ(seen, (std::vector<std::string> { "begin none", "changed some", "changed some", "end some" }));

    seen.clear();
    window->move_to_ndc({ 0.0F, 0.0F });
    window->press(IO::MouseButtons::Left);
    window->release(IO::MouseButtons::Left);
    EXPECT_EQ(seen, (std::vector<std::string> { "changed none", "begin none", "end none" }));

    seen.clear();
    navigator.select(Forma::NavigatorSelection { .across = { .min = 1.0, .max = 2.0 }, .up = { .min = 3.0, .max = 4.0 } });
    EXPECT_EQ(seen, (std::vector<std::string> { "changed some", "end some" }));
}

TEST_F(FormaNavigatorTest, ADragFromEmptySpaceOntoTheElementSelectsNothing)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);
    int told = 0;
    const auto count = [&](const auto&) { ++told; };
    navigator.on_select(count, count, count);

    drag({ 0.9F, 0.9F }, { 0.0F, 0.0F });

    EXPECT_FALSE(navigator.selection().has_value());
    EXPECT_EQ(told, 0);
}

TEST_F(FormaNavigatorTest, MovingWithoutAButtonSelectsNothing)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);

    window->move_to_ndc({ -0.25F, 0.0F });
    window->press(IO::MouseButtons::Left);
    window->move_to_ndc({ 0.9F, 0.9F });
    window->release(IO::MouseButtons::Left);
    const auto chosen = navigator.selection();
    window->move_to_ndc({ 0.25F, 0.25F });
    window->move_to_ndc({ 0.3F, 0.3F });

    EXPECT_EQ(navigator.selection(), chosen);
}

TEST_F(FormaNavigatorTest, ScrollZoomsAcrossAboutThePointerAndUpWithShift)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);
    int views = 0;
    navigator.on_view([&](const auto&, const auto&) { ++views; });

    scroll_at({ 0.0F, 0.0F }, 1.0);
    expect_stretch(navigator.across().visible, 10.0, 90.0);
    expect_stretch(navigator.up().visible, 0.0, 10.0);

    window->key_down(IO::Keys::A, IO::Modifiers::Shift);
    scroll_at({ 0.0F, 0.0F }, 1.0);
    expect_stretch(navigator.across().visible, 10.0, 90.0);
    expect_stretch(navigator.up().visible, 1.0, 9.0);
    EXPECT_EQ(views, 2);
}

TEST_F(FormaNavigatorTest, ScrollingOutPastTheWholeContentChangesNothing)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);
    int views = 0;
    navigator.on_view([&](const auto&, const auto&) { ++views; });

    scroll_at({ 0.0F, 0.0F }, -3.0);

    EXPECT_EQ(navigator.across().visible, navigator.across().full);
    EXPECT_EQ(views, 0);
}

TEST_F(FormaNavigatorTest, ASelectionStaysOnItsContentThroughZoomAndHidesWhenOutOfView)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);
    drag({ -0.4F, -0.25F }, { -0.3F, 0.25F });
    const auto chosen = navigator.selection();

    scroll_at({ 0.45F, 0.0F }, 10.0);

    EXPECT_EQ(navigator.selection(), chosen);
    EXPECT_FALSE(surface->layer().get(navigator.overlay_id())->visible);
    navigator.reset_view();
    EXPECT_TRUE(surface->layer().get(navigator.overlay_id())->visible);
}

TEST_F(FormaNavigatorTest, AMiddleDragPansAndLeavesTheSelectionAlone)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);
    navigator.show({ .min = 40.0, .max = 60.0 }, { .min = 0.0, .max = 10.0 });

    drag({ 0.0F, 0.0F }, { 0.25F, 0.0F }, IO::MouseButtons::Middle);

    expect_stretch(navigator.across().visible, 35.0, 55.0);
    EXPECT_FALSE(navigator.selection().has_value());
}

TEST_F(FormaNavigatorTest, AMiddleDragKeepsToOneAxisAndShiftTakesTheOther)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);
    navigator.show({ .min = 40.0, .max = 60.0 }, { .min = 2.0, .max = 4.0 });

    drag({ 0.0F, 0.0F }, { 0.25F, 0.25F }, IO::MouseButtons::Middle);
    expect_stretch(navigator.across().visible, 35.0, 55.0);
    expect_stretch(navigator.up().visible, 2.0, 4.0);

    const auto across = navigator.across().visible;
    window->move_to_ndc({ 0.0F, 0.0F });
    window->press(IO::MouseButtons::Middle, IO::Modifiers::Shift);
    window->move_to_ndc({ 0.25F, 0.25F });
    window->release(IO::MouseButtons::Middle, IO::Modifiers::Shift);
    EXPECT_EQ(navigator.across().visible, across);
    EXPECT_NE(navigator.up().visible.min, 2.0);
}

TEST_F(FormaNavigatorTest, AGridKeepsTheViewOnWholeStepsDownToTheSmallest)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F,
        { .smallest_across = 3.0, .grid_across = 1.0 });

    for (int step = 0; step < 60; ++step) {
        scroll_at({ 0.13F, 0.0F }, 1.0);
        const auto seen = navigator.across().visible;
        EXPECT_EQ(seen.min, std::round(seen.min)) << step;
        EXPECT_EQ(seen.max, std::round(seen.max)) << step;
    }
    EXPECT_EQ(navigator.across().visible.width(), 3.0);

    for (int step = 0; step < 60; ++step) {
        scroll_at({ 0.13F, 0.0F }, -1.0);
    }
    EXPECT_EQ(navigator.across().visible, navigator.across().full);
}

TEST_F(FormaNavigatorTest, SmallDragsOnAGridAddUp)
{
    auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F, { .grid_across = 1.0 });
    navigator.show({ .min = 40.0, .max = 50.0 }, { .min = 0.0, .max = 10.0 });

    window->move_to_ndc({ 0.0F, 0.0F });
    window->press(IO::MouseButtons::Middle);
    for (int step = 1; step <= 20; ++step) {
        window->move_to_ndc({ 0.01F * static_cast<float>(step), 0.0F });
    }
    window->release(IO::MouseButtons::Middle);

    EXPECT_LE(navigator.across().visible.min, 39.0);
    EXPECT_EQ(navigator.across().visible.width(), 10.0);
}

TEST_F(FormaNavigatorTest, TwoNavigatorsStayApartAndAUsersOwnPressStillRuns)
{
    const uint32_t first = add(-0.9F, -0.5F, -0.1F, 0.5F);
    const uint32_t second = add(0.1F, -0.5F, 0.9F, 0.5F);
    auto left = attach(first, -0.9F, -0.1F);
    auto right = attach(second, 0.1F, 0.9F);
    int presses = 0;
    surface->ctx().on_press(first, IO::MouseButtons::Left, [&](uint32_t, glm::vec2) { ++presses; });

    drag({ -0.7F, -0.25F }, { -0.3F, 0.25F });

    EXPECT_TRUE(left.selection().has_value());
    EXPECT_FALSE(right.selection().has_value());
    EXPECT_EQ(presses, 1);
}

TEST_F(FormaNavigatorTest, DetachRemovesTheOutlineRestoresTheElementAndIgnoresInput)
{
    const uint32_t id = add(-0.5F, -0.5F, 0.5F, 0.5F);
    auto navigator = attach(id, -0.5F, 0.5F);
    EXPECT_TRUE(surface->layer().get(id)->interactive);
    const uint32_t outline = navigator.overlay_id();
    int detached = 0;
    navigator.on_detach([&] { ++detached; });

    navigator.detach();
    navigator.detach();
    drag({ -0.25F, -0.25F }, { 0.25F, 0.25F });

    EXPECT_FALSE(static_cast<bool>(navigator));
    EXPECT_EQ(surface->layer().get(outline), nullptr);
    EXPECT_FALSE(surface->layer().get(id)->interactive);
    EXPECT_FALSE(navigator.selection().has_value());
    EXPECT_EQ(detached, 1);
}

TEST_F(FormaNavigatorTest, EntriesReadTheViewAndSelectionAndOutliveTheNavigator)
{
    std::vector<Forma::EntrySpec> rows;
    {
        auto navigator = attach(add(-0.5F, -0.5F, 0.5F, 0.5F), -0.5F, 0.5F);
        rows = navigator.entries();
        ASSERT_EQ(rows.size(), 3U);
        EXPECT_EQ(rows[0].reader(), "0 to 100");
        EXPECT_EQ(rows[2].reader(), "none");
        navigator.select(Forma::NavigatorSelection { .across = { .min = 1.0, .max = 2.0 }, .up = { .min = 3.0, .max = 4.0 } });
        EXPECT_EQ(rows[2].reader(), "1 to 2 by 3 to 4");
    }
    for (const auto& row : rows) {
        EXPECT_TRUE(row.reader().empty()) << row.label;
    }
}

TEST_F(FormaNavigatorTest, AnUnknownElementAndAZoomStepThatCannotZoomAreRefused)
{
    const uint32_t id = add(-0.5F, -0.5F, 0.5F, 0.5F);

    EXPECT_THROW(std::ignore = attach(id + 100, -0.5F, 0.5F), std::invalid_argument);
    EXPECT_THROW(std::ignore = attach(id, -0.5F, 0.5F, { .zoom_step = 1.0 }), std::invalid_argument);
}

}
