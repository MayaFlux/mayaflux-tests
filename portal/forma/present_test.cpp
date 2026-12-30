#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Core/GlobalInputConfig.hpp"
#include "MayaFlux/Portal/Forma/Forma.hpp"
#include "MayaFlux/Portal/Forma/Primitives/FormFactory.hpp"
#include "MayaFlux/Portal/Forma/Internal/TextSlice.hpp"
#include "MayaFlux/Portal/Forma/Primitives/Grips.hpp"
#include "MayaFlux/Portal/Text/TextRun.hpp"
#include "MayaFlux/Portal/Text/TypeSetter.hpp"
#include "MayaFlux/Portal/Forma/Primitives/Present.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

namespace {

    struct PresentCell {
        double value {};
        double answer {};
        int writes {};
    };

    Accessor watched(const std::shared_ptr<PresentCell>& cell, std::string name = "level")
    {
        return accessor<double>(
            [cell]() -> std::optional<double> { return cell->answer; },
            [cell](const double& v) {
                cell->value = v;
                ++cell->writes;
            },
            std::move(name));
    }

    Forma::Grip fader(std::function<std::optional<double>(const float&, const double&)> advance,
        std::function<std::optional<float>(const double&)> reflect = {})
    {
        return Forma::grip_with<double, float>(
            [](const Kinesis::AABB2D& box) { return Forma::Geometry::horizontal_fader(box, 0.02F); },
            std::move(advance), std::move(reflect));
    }

    Forma::Grip linear_fader()
    {
        return fader(
            [](const float& at, const double&) -> std::optional<double> { return static_cast<double>(at); },
            [](const double& v) -> std::optional<float> { return static_cast<float>(v); });
    }

}

class FormaPresentTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        surface.emplace(make_surface("present"));
    }

    void TearDown() override
    {
        surface.reset();
        FormaRigTest::TearDown();
    }

    std::shared_ptr<Forma::Presented> show(AccessorTree tree, std::vector<Forma::Grip> grips = {})
    {
        Forma::PresentOptions options;
        options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
        options.row_pixels = 30.F;
        if (!grips.empty())
            options.grips = [grips](const Accessor&) { return grips; };
        auto view = Forma::present(std::move(tree), *surface, std::move(options));
        frames.tick();
        return view;
    }

    std::shared_ptr<Forma::Presented> show_one(const std::shared_ptr<PresentCell>& cell, std::vector<Forma::Grip> grips = {})
    {
        return show({ .name = "root", .values = { watched(cell) } }, std::move(grips));
    }

    static const Accessor& first(const std::shared_ptr<Forma::Presented>& view)
    {
        return view->tree().values.front();
    }

    Forma::Element* element(uint32_t id) { return surface->layer().get(id); }

    void click(glm::vec2 ndc)
    {
        window->move_to_ndc(ndc);
        window->press(IO::MouseButtons::Left);
        window->release(IO::MouseButtons::Left);
    }

    void click_on(uint32_t id) { click(element(id)->bounds_hint->center()); }

    uint32_t grip_of(const std::shared_ptr<Forma::Presented>& view)
    {
        const uint32_t row = *view->row(first(view));
        const float y = element(row)->bounds_hint->center().y;
        const auto hit = surface->layer().hit_test({ 0.4F, y });
        return hit.value_or(0);
    }

    void drag_grip(const std::shared_ptr<Forma::Presented>& view, float fraction)
    {
        const uint32_t row = *view->row(first(view));
        const auto box = *element(row)->bounds_hint;
        const float left = box.max.x;
        const float right = 1.F;
        const auto handle = surface->layer().elements();
        glm::vec2 from {};
        for (const auto& candidate : handle) {
            if (candidate.interactive && candidate.bounds_hint && candidate.bounds_hint->min.x >= left - 1e-3F
                && std::abs(candidate.bounds_hint->center().y - box.center().y) < box.height()) {
                from = candidate.bounds_hint->center();
            }
        }
        window->move_to_ndc(from);
        window->press(IO::MouseButtons::Left);
        window->move_to_ndc({ left + 0.01F + (right - left - 0.02F) * fraction, from.y });
        window->release(IO::MouseButtons::Left);
    }

    std::optional<Forma::Surface> surface;
};

TEST_F(FormaPresentTest, SubtreesStartClosedAndOpeningOneMovesWhatFollows)
{
    auto one = std::make_shared<PresentCell>();
    auto view = show({ .name = "root",
        .trees = {
            { .name = "first", .values = { watched(one, "a") } },
            { .name = "second", .values = { watched(one, "b") } },
        } });

    auto& trees = view->tree().trees;
    const uint32_t row_a = *view->row(trees[0].values[0]);
    EXPECT_FALSE(element(row_a)->visible);

    const auto root_header = element(*view->header())->bounds_hint;
    std::vector<uint32_t> headers;
    for (const auto& candidate : surface->layer().elements()) {
        if (candidate.visible && candidate.interactive && candidate.id != *view->header())
            headers.push_back(candidate.id);
    }
    ASSERT_EQ(headers.size(), 2U);
    const float before = element(headers[1])->bounds_hint->max.y;
    EXPECT_NEAR(before, root_header->min.y - 0.2F, 1e-4F);

    click_on(headers[0]);

    EXPECT_TRUE(element(row_a)->visible);
    EXPECT_NEAR(element(headers[1])->bounds_hint->max.y, before - 0.2F, 1e-4F);

    click_on(headers[0]);
    EXPECT_FALSE(element(row_a)->visible);
    EXPECT_NEAR(element(headers[1])->bounds_hint->max.y, before, 1e-4F);
}

TEST_F(FormaPresentTest, AReadBackIsNotWrittenAndAChangeFromHereIsWrittenOnce)
{
    auto cell = std::make_shared<PresentCell>(PresentCell { .answer = 3.0 });
    auto view = show_one(cell);
    const auto value = view->value<double>(first(view));
    ASSERT_NE(value, nullptr);
    frames.tick(3);
    EXPECT_EQ(value->value, 3.0);
    EXPECT_EQ(cell->writes, 0);

    cell->answer = 5.0;
    frames.tick(3);
    EXPECT_EQ(value->value, 5.0);
    EXPECT_EQ(cell->writes, 0);

    value->write(7.0);
    frames.tick(3);
    EXPECT_EQ(cell->writes, 1);
    EXPECT_EQ(cell->value, 7.0);
}

TEST_F(FormaPresentTest, AHostThatAppliesLaterIsNotUndoneAndCanBeSetBack)
{
    auto cell = std::make_shared<PresentCell>(PresentCell { .answer = 1.0 });
    auto view = show_one(cell);
    const auto value = view->value<double>(first(view));
    frames.tick(2);

    value->write(2.0);
    frames.tick(3);
    EXPECT_EQ(value->value, 2.0);
    EXPECT_EQ(cell->value, 2.0);

    value->write(1.0);
    frames.tick(3);
    EXPECT_EQ(cell->value, 1.0);
    EXPECT_EQ(cell->writes, 2);
}

TEST_F(FormaPresentTest, AClampingStageAndASinkFedAfterwardsSeeTheValue)
{
    auto cell = std::make_shared<PresentCell>(PresentCell { .answer = 1.0 });
    auto view = show_one(cell);
    const auto value = view->value<double>(first(view));
    std::vector<double> heard;
    view->bridge().feed(value, [](const double& v) -> std::optional<double> { return std::min(v, 10.0); });
    view->bridge().deliver(value, [&](const double& v) { heard.push_back(v); });
    frames.tick(2);

    value->write(25.0);
    frames.tick(2);

    EXPECT_EQ(cell->value, 10.0);
    EXPECT_EQ(heard.back(), 10.0);
}

TEST_F(FormaPresentTest, AValueIsOnlyForItsOwnTypeAndAccessor)
{
    auto cell = std::make_shared<PresentCell>();
    auto view = show_one(cell);
    const Accessor stranger = watched(cell);

    EXPECT_EQ(view->value<float>(first(view)), nullptr);
    EXPECT_EQ(view->value<double>(stranger), nullptr);
    EXPECT_EQ(view->value<double>(first(view)), view->value<double>(first(view).key));
}

TEST_F(FormaPresentTest, ADragWritesThroughTheFormAndAChangeElsewhereMovesIt)
{
    auto cell = std::make_shared<PresentCell>(PresentCell { .answer = 0.25 });
    auto view = show_one(cell, { linear_fader() });
    frames.tick(3);
    EXPECT_EQ(cell->writes, 0);

    drag_grip(view, 0.75F);
    frames.tick(3);

    EXPECT_NEAR(cell->value, 0.75, 0.05);
    EXPECT_EQ(cell->writes, 1);

    cell->answer = 0.1;
    frames.tick(3);
    EXPECT_NEAR(view->value<double>(first(view))->value, 0.1, 1e-6);
    EXPECT_EQ(cell->writes, 1);

    drag_grip(view, 0.5F);
    frames.tick(3);
    EXPECT_NEAR(cell->value, 0.5, 0.05);
}

TEST_F(FormaPresentTest, ARelativeAdvanceSeesTheCurrentValue)
{
    auto cell = std::make_shared<PresentCell>(PresentCell { .answer = 10.0 });
    auto view = show_one(cell, { fader([](const float&, const double& now) -> std::optional<double> { return now + 1.0; }) });
    frames.tick(2);

    drag_grip(view, 0.5F);
    frames.tick(3);
    EXPECT_EQ(view->value<double>(first(view))->value, 11.0);
    drag_grip(view, 0.9F);
    frames.tick(3);
    EXPECT_EQ(view->value<double>(first(view))->value, 12.0);
}

TEST_F(FormaPresentTest, LayingOutAgainIsNotAGesture)
{
    auto cell = std::make_shared<PresentCell>(PresentCell { .answer = 10.0 });
    auto view = show_one(cell, { fader([](const float&, const double& now) -> std::optional<double> { return now + 1.0; }) });
    frames.tick(2);

    view->arrange({ .min = { -1.F, -0.5F }, .max = { 0.5F, 0.5F } });
    frames.tick(2);
    window->resize(800, 600);
    frames.tick(2);

    EXPECT_EQ(view->value<double>(first(view))->value, 10.0);
    EXPECT_EQ(cell->writes, 0);
}

TEST_F(FormaPresentTest, AReadOnlyAccessorIsAskedForNoEditors)
{
    auto cell = std::make_shared<PresentCell>();
    Accessor fixed = watched(cell);
    fixed.read_only();
    int asked = 0;
    Forma::PresentOptions options;
    options.grips = [&](const Accessor&) {
        ++asked;
        return std::vector<Forma::Grip> { linear_fader() };
    };

    auto view = Forma::present({ .name = "root", .values = { fixed } }, *surface, options);
    frames.tick(2);

    EXPECT_EQ(asked, 0);
    EXPECT_EQ(cell->writes, 0);
}

TEST_F(FormaPresentTest, CloseRemovesEverythingStopsWritingAndMayRepeat)
{
    auto cell = std::make_shared<PresentCell>(PresentCell { .answer = 1.0 });
    const size_t before = surface->layer().size();
    auto view = show_one(cell, { linear_fader() });
    const auto value = view->value<double>(first(view));
    EXPECT_GT(surface->layer().size(), before);

    view->close();
    view->close();
    value->write(9.0);
    cell->answer = 4.0;
    frames.tick(3);

    EXPECT_EQ(surface->layer().size(), before);
    EXPECT_EQ(cell->writes, 0);
    EXPECT_EQ(value->value, 9.0);
    EXPECT_TRUE(view->closed());
    EXPECT_FALSE(view->header().has_value());
}

TEST_F(FormaPresentTest, AnEmptyTreeIsOneHeader)
{
    const size_t before = surface->layer().size();
    auto view = show({});

    ASSERT_TRUE(view->header().has_value());
    view->close();
    EXPECT_EQ(surface->layer().size(), before);
}

TEST_F(FormaPresentTest, AGrowingContainerIsRebuiltWhereItStandsAndStaysOpen)
{
    auto config = std::make_shared<Core::GlobalInputConfig>();
    config->hid.filters.resize(1);
    Forma::PresentOptions options;
    options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
    options.row_pixels = 10.F;
    options.open = [](const AccessorTree&, uint32_t) { return true; };
    const size_t before = surface->layer().size();
    auto view = Forma::present(members(config), *surface, options);
    frames.tick(2);

    const void* const filters = FacetMember<&Core::HIDBackendInfo::filters>::id();
    const void* const enabled = FacetMember<&Core::HIDBackendInfo::enabled>::id();
    const auto kept = view->value<bool>(enabled);
    const size_t with_one = surface->layer().size();
    const uint32_t header = *view->header(filters);

    config->hid.filters.resize(2);
    frames.tick(3);

    EXPECT_NE(*view->header(filters), header);
    EXPECT_TRUE(element(*view->header(filters))->visible);
    EXPECT_GT(surface->layer().size(), with_one);
    EXPECT_EQ(view->value<bool>(enabled), kept);
    const auto& rebuilt = *view->tree().subtree(filters);
    ASSERT_EQ(rebuilt.trees.size(), 2U);
    EXPECT_TRUE(view->row(rebuilt.trees[1].values.front()).has_value());

    config->hid.filters.clear();
    frames.tick(3);
    EXPECT_TRUE(view->tree().subtree(filters)->trees.empty());

    view->close();
    EXPECT_EQ(surface->layer().size(), before);
}

TEST_F(FormaPresentTest, AnActionIsARowThatRunsWhenPressedAndNotWhileItIsNotReady)
{
    int ran = 0;
    bool allowed = true;
    AccessorTree tree { .name = "doing" };
    tree.add(AccessorAction { .name = "go", .invoke = [&ran] { ++ran; }, .enabled = [&allowed] { return allowed; } });

    Forma::PresentOptions options;
    options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
    options.row_pixels = 30.F;
    const size_t before = surface->layer().size();
    auto view = Forma::present(std::move(tree), *surface, std::move(options));
    frames.tick(2);

    const auto& action = view->tree().actions.front();
    const auto id = view->row(action);
    ASSERT_TRUE(id);
    const auto box = *surface->layer().get(*id)->bounds_hint;
    const auto press = [&] {
        window->move_to_ndc(box.center());
        window->press(IO::MouseButtons::Left);
        window->release(IO::MouseButtons::Left);
        frames.tick(2);
    };

    press();
    EXPECT_EQ(ran, 1);

    allowed = false;
    frames.tick(2);
    press();
    EXPECT_EQ(ran, 1);

    allowed = true;
    frames.tick(2);
    press();
    EXPECT_EQ(ran, 2);

    view->close();
    EXPECT_FALSE(view->row(action));
    EXPECT_EQ(surface->layer().size(), before);
}

class FormaDrawingTest : public FormaPresentTest {
protected:
    using Samples = std::vector<float>;

    static Accessor listed(const std::shared_ptr<Samples>& held, std::string name)
    {
        return accessor<Samples>([held]() -> std::optional<Samples> { return *held; }, {}, std::move(name));
    }

    std::shared_ptr<Forma::Presented> drawn(AccessorTree tree)
    {
        Forma::PresentOptions options;
        options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
        options.row_pixels = 30.F;
        options.drawings = [shape = Forma::shape_grip()](const Accessor&) { return std::vector { shape }; };
        auto view = Forma::present(std::move(tree), *surface, std::move(options));
        frames.tick(2);
        return view;
    }

    /** The element standing in the row of a value, right of its label. */
    uint32_t drawing_of(const std::shared_ptr<Forma::Presented>& view, const Accessor& value)
    {
        const auto box = *element(*view->row(value))->bounds_hint;
        return surface->layer().hit_test({ 0.7F, box.max.y - 0.01F }).value_or(0);
    }

    float height_of(uint32_t id) { return element(id)->bounds_hint->height(); }

    void press(uint32_t id, IO::MouseButtons button)
    {
        window->move_to_ndc(element(id)->bounds_hint->center());
        window->press(button);
        window->release(button);
        frames.tick(2);
    }
};

TEST_F(FormaDrawingTest, AReadOnlyListIsDrawnAndAPressOpensAndClosesIt)
{
    auto held = std::make_shared<Samples>(Samples { 0.F, 1.F, 0.5F });
    auto view = drawn({ .name = "root", .values = { listed(held, "energy") } });
    const auto& value = view->tree().values.front();

    const uint32_t id = drawing_of(view, value);
    ASSERT_NE(id, 0U);
    ASSERT_NE(id, *view->row(value));
    const float small = height_of(id);

    press(id, IO::MouseButtons::Left);
    EXPECT_GT(height_of(id), 4.F * small);
    press(id, IO::MouseButtons::Left);
    EXPECT_NEAR(height_of(id), small, 1.0e-3F);
}

TEST_F(FormaDrawingTest, OpeningOneClosesTheOtherAndAScalarGetsNoDrawing)
{
    auto held = std::make_shared<Samples>(Samples { 0.F, 1.F });
    auto cell = std::make_shared<PresentCell>();
    auto view = drawn({ .name = "root", .values = { listed(held, "a"), listed(held, "b"), watched(cell) } });
    auto& values = view->tree().values;

    const uint32_t beside_scalar = drawing_of(view, values[2]);
    EXPECT_TRUE(beside_scalar == 0U || beside_scalar == *view->row(values[2]));

    const uint32_t a = drawing_of(view, values[0]);
    const float small = height_of(a);
    press(a, IO::MouseButtons::Left);
    const uint32_t b = drawing_of(view, values[1]);
    press(b, IO::MouseButtons::Left);
    EXPECT_NEAR(height_of(a), small, 1.0e-3F);
    EXPECT_GT(height_of(b), 4.F * small);
}

TEST_F(FormaDrawingTest, EmptyListsAndOnesThatChangeSurviveBeingOpenAndClosedWith)
{
    auto held = std::make_shared<Samples>();
    auto view = drawn({ .name = "root", .values = { listed(held, "none") } });
    const uint32_t id = drawing_of(view, view->tree().values.front());
    press(id, IO::MouseButtons::Left);

    held->assign(5000, 1.F);
    frames.tick(40);
    held->clear();
    frames.tick(40);
    view->close();
    frames.tick(2);
    EXPECT_EQ(element(id), nullptr);
}

TEST_F(FormaDrawingTest, AListMarkedLiveIsReadAtOnceAndAnotherOnlyNowAndThen)
{
    auto held = std::make_shared<Samples>(Samples { 0.F, 1.F });
    AccessorTree tree { .name = "root", .values = { listed(held, "still"), listed(held, "signal") } };
    tree.values.back().facets.set(Forma::Live {});
    auto view = drawn(std::move(tree));
    const auto label = [&](size_t value) { return element(*view->row(view->tree().values[value]))->text_slice->run().text(); };

    held->push_back(0.5F);
    frames.tick(3);
    EXPECT_EQ(label(1), "signal: 3");
    EXPECT_EQ(label(0), "still: 2");
    frames.tick(30);
    EXPECT_EQ(label(0), "still: 3");
    view->close();
}

TEST_F(FormaDrawingTest, AnotherIsLaidOverTheOpenOneByARightPressAndTakenAwayByTheNext)
{
    auto held = std::make_shared<Samples>(Samples { 0.F, 1.F, 0.5F });
    auto view = drawn({ .name = "root", .values = { listed(held, "a"), listed(held, "b") } });
    const auto& values = view->tree().values;
    const auto label = [&] {
        const auto* row = element(*view->row(values[0]));
        return row && row->text_slice ? row->text_slice->run().text() : std::string {};
    };

    press(drawing_of(view, values[0]), IO::MouseButtons::Left);
    press(drawing_of(view, values[1]), IO::MouseButtons::Right);
    EXPECT_NE(label().find("1 laid over"), std::string::npos) << label();
    press(drawing_of(view, values[1]), IO::MouseButtons::Right);
    EXPECT_EQ(label().find("laid over"), std::string::npos) << label();
}

TEST_F(FormaDrawingTest, TheWheelMovesThroughWhatDoesNotFitStopsAtBothEndsAndLeavesAnOpenDrawingAlone)
{
    AccessorTree tall { .name = "root" };
    auto held = std::make_shared<Samples>(Samples { 0.F, 1.F, 0.5F });
    tall.add(listed(held, "first"));
    for (int i = 0; i < 60; ++i)
        tall.add(watched(std::make_shared<PresentCell>(), std::to_string(i)));

    Forma::PresentOptions options;
    options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
    options.row_pixels = 30.F;
    options.scrolls = true;
    options.drawings = [shape = Forma::shape_grip()](const Accessor&) { return std::vector { shape }; };
    auto view = Forma::present(std::move(tall), *surface, std::move(options));
    frames.tick(2);

    const auto& values = view->tree().values;
    const auto top = [&] { return element(*view->row(values[0]))->bounds_hint->max.y; };
    const auto wheel = [&](glm::vec2 at, double steps) {
        window->move_to_ndc(at);
        window->scroll(0.0, steps);
        frames.tick(1);
    };
    const float start = top();

    wheel({ -0.5F, 0.F }, 1.0);
    EXPECT_NEAR(top(), start, 1.0e-4F);
    wheel({ -0.5F, 0.F }, -1.0);
    EXPECT_GT(top(), start);

    for (int i = 0; i < 200; ++i)
        wheel({ -0.5F, 0.F }, -1.0);
    const auto& last = values.back();
    EXPECT_NEAR(element(*view->row(last))->bounds_hint->min.y, -1.F, 0.02F);

    for (int i = 0; i < 200; ++i)
        wheel({ -0.5F, 0.F }, 1.0);
    EXPECT_NEAR(top(), start, 1.0e-4F);

    const uint32_t drawing = drawing_of(view, values[0]);
    press(drawing, IO::MouseButtons::Left);
    const float opened = top();
    wheel(element(drawing)->bounds_hint->center(), -1.0);
    EXPECT_NEAR(top(), opened, 1.0e-4F);
    view->close();
}

TEST_F(FormaDrawingTest, ABarIsThereOnlyWhileNotEverythingFitsScrollsWhenPressedAndGoesWithTheView)
{
    const auto bar = [this]() -> const Forma::Element* {
        for (const auto& one : surface->layer().elements()) {
            if (one.name == "scrollbar" && one.visible)
                return &one;
        }
        return nullptr;
    };
    const size_t before = surface->layer().size();
    const auto shown = [&](int rows, bool wanted) {
        AccessorTree tree { .name = "root" };
        for (int i = 0; i < rows; ++i)
            tree.add(watched(std::make_shared<PresentCell>(), std::to_string(i)));
        Forma::PresentOptions options;
        options.area = { .min = { -0.9F, -1.F }, .max = { 0.9F, 1.F } };
        options.row_pixels = 30.F;
        options.scrolls = true;
        options.scrollbar = wanted;
        auto view = Forma::present(std::move(tree), *surface, std::move(options));
        frames.tick(2);
        return view;
    };

    auto few = shown(2, true);
    EXPECT_EQ(bar(), nullptr) << "all of it fits";
    few->close();
    auto unasked = shown(80, false);
    EXPECT_EQ(bar(), nullptr);
    unasked->close();

    auto view = shown(80, true);
    ASSERT_NE(bar(), nullptr);
    const auto track = *bar()->bounds_hint;
    EXPECT_GT(track.min.x, 0.9F) << "it lies beside the rows";
    EXPECT_NEAR(view->scrolled()->x, 0.F, 1.0e-4F);

    press(bar()->id, IO::MouseButtons::Left);
    EXPECT_NEAR(view->scrolled()->x, 0.5F, 0.02F) << "pressed in its middle";
    view->arrange({ .min = { -0.9F, -1.F }, .max = { 0.5F, 1.F } });
    frames.tick(1);
    ASSERT_NE(bar(), nullptr);
    EXPECT_NEAR(bar()->bounds_hint->min.x, track.min.x - 0.4F, 1.0e-3F) << "it follows the area";

    view->close();
    frames.tick(2);
    EXPECT_EQ(surface->layer().size(), before);
}

TEST_F(FormaDrawingTest, ANoteIsShownBesideTheRowUnderThePointerAndTheHookIsStillCalled)
{
    const size_t before = surface->layer().size();
    const auto cell = std::make_shared<PresentCell>();
    AccessorTree tree { .name = "root", .values = { watched(cell, "noted"), watched(cell, "plain") } };
    tree.values.front().facets.set(Forma::Note { .text = "what it does" });

    std::vector<std::string> hovered;
    Forma::PresentOptions options;
    options.row_pixels = 30.F;
    options.notes = true;
    options.hovered = [&hovered](const Accessor* value, const Kinesis::AABB2D&) { hovered.push_back(value ? value->name : ""); };
    auto view = Forma::present(std::move(tree), *surface, std::move(options));
    frames.tick(2);
    const auto said = [this] {
        return std::ranges::any_of(surface->layer().elements(), [](const Forma::Element& one) {
            return one.text_slice && one.text_slice->run().text() == "what it does";
        });
    };
    const auto point_at = [&](size_t value) {
        window->move_to_ndc(element(*view->row(view->tree().values[value]))->bounds_hint->center());
        frames.tick(1);
    };

    point_at(1);
    EXPECT_FALSE(said());
    point_at(0);
    EXPECT_TRUE(said());
    point_at(1);
    EXPECT_FALSE(said());
    point_at(0);
    EXPECT_EQ(hovered.back(), "noted");
    view->close();
    EXPECT_FALSE(said()) << "it goes with the view";
    EXPECT_EQ(hovered.back(), "");
    frames.tick(2);
    EXPECT_EQ(surface->layer().size(), before);
}

TEST_F(FormaDrawingTest, ACellStaysOnOneLineAndAColumnOfManyNumbersIsWiderThanOneOfFew)
{
    const auto spot = std::make_shared<glm::vec4>(0.F);
    AccessorTree records { .name = "records" };
    for (int i = 0; i < 6; ++i) {
        AccessorTree record { .name = std::to_string(i) };
        record.add(accessor<glm::vec4>([spot]() -> std::optional<glm::vec4> { return *spot; }, {}, "color"));
        record.add(accessor<int>([]() -> std::optional<int> { return 7; }, {}, "group"));
        record.add(accessor<std::string>([]() -> std::optional<std::string> { return "far more than a cell of this table can hold in one line"; }, {}, "says"));
        records.trees.push_back(std::move(record));
    }
    Forma::PresentOptions options;
    options.row_pixels = 30.F;
    options.table = [](const AccessorTree&) { return true; };
    auto view = Forma::present(std::move(records), *surface, std::move(options));
    const auto cell = [this](std::string_view name) -> const Forma::Element& {
        const auto id = surface->layer().find(name);
        return *surface->layer().get(id.value_or(0));
    };
    const auto check = [&](const char* when) {
        for (const auto& one : surface->layer().elements()) {
            if (!one.name.starts_with("cell ") && !one.name.starts_with("column "))
                continue;
            const float room = 0.5F * one.bounds_hint->width() * static_cast<float>(surface->extent().x);
            EXPECT_LE(Portal::Text::line_width(one.text_slice->run().text()), room) << one.name << ", " << when;
        }
    };

    frames.tick(2);
    check("as built");
    EXPECT_EQ(cell("cell 0 group").text_slice->run().text(), "7");
    EXPECT_GT(cell("cell 0 color").bounds_hint->width(), 2.F * cell("cell 0 group").bounds_hint->width())
        << "there is room for its numbers though they are short now";

    *spot = glm::vec4(-0.123456F, 0.654321F, -12345.678F, 0.333333F);
    frames.tick(2);
    check("after the numbers grew");
    EXPECT_TRUE(cell("cell 0 color").text_slice->run().text().ends_with(".."));
    *spot = glm::vec4(0.F);
    frames.tick(2);
    EXPECT_EQ(cell("cell 0 color").text_slice->run().text(), "0 0 0 0") << "and it is whole again once it fits";
    view->close();
}

TEST(FormaInspectOptionsTest, OnlyRecordsThatAreAlikeAreATable)
{
    const auto options = Forma::inspect_options();
    const auto cell = std::make_shared<PresentCell>();
    const auto records = [&cell](int count) {
        AccessorTree tree { .name = "records" };
        for (int i = 0; i < count; ++i)
            tree.trees.push_back({ .name = std::to_string(i), .values = { watched(cell, "a"), watched(cell, "b") } });
        return tree;
    };

    EXPECT_FALSE(options.table({}));
    EXPECT_FALSE(options.table(records(4)));
    EXPECT_TRUE(options.table(records(5)));

    auto uneven = records(5);
    uneven.trees.back().values.pop_back();
    EXPECT_FALSE(options.table(uneven));
    auto renamed = records(5);
    renamed.trees[2].values.front().name = "c";
    EXPECT_FALSE(options.table(renamed));
    auto deeper = records(5);
    deeper.trees[1].trees.push_back({ .name = "more" });
    EXPECT_FALSE(options.table(deeper));
    auto acting = records(5);
    acting.trees[1].actions.push_back({ .name = "remove" });
    EXPECT_FALSE(options.table(acting)) << "a table would not show the action";
}

TEST_F(FormaDrawingTest, ClosingAViewWithAnOpenDrawingLeavesNothingBehind)
{
    const size_t before = surface->layer().size();
    auto held = std::make_shared<Samples>(Samples { 0.F, 1.F, 0.5F });
    auto view = drawn({ .name = "root", .values = { listed(held, "energy") } });
    press(drawing_of(view, view->tree().values.front()), IO::MouseButtons::Left);

    view->close();
    frames.tick(2);
    EXPECT_EQ(surface->layer().size(), before);
}

TEST_F(FormaDrawingTest, ATableMakesOnlyItsRowsAndTheWheelStopsAtTheLastRecord)
{
    AccessorTree records { .name = "records" };
    for (int i = 0; i < 40; ++i) {
        auto cell = std::make_shared<PresentCell>();
        cell->answer = i;
        records.trees.push_back({ .name = std::to_string(i), .values = { watched(cell) } });
    }

    Forma::PresentOptions options;
    options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
    options.row_pixels = 30.F;
    options.table = [](const AccessorTree&) { return true; };
    options.table_rows = 3;
    auto view = Forma::present(std::move(records), *surface, std::move(options));
    frames.tick(2);

    const auto named = [this](std::string_view name) -> const Forma::Element* {
        for (const auto& one : surface->layer().elements()) {
            if (one.name == name)
                return &one;
        }
        return nullptr;
    };
    ASSERT_NE(named("column level"), nullptr);
    ASSERT_NE(named("cell 2 level"), nullptr);
    EXPECT_EQ(named("cell 3 level"), nullptr);

    const auto shows = [&named](std::string_view name) {
        const auto* cell = named(name);
        return cell && cell->text_slice ? cell->text_slice->run().text() : std::string {};
    };
    EXPECT_EQ(shows("cell 0 level"), "0");

    const size_t made = surface->layer().size();
    window->move_to_ndc(named("cell 0 level")->bounds_hint->center());
    for (int i = 0; i < 100; ++i)
        window->scroll(0.0, -1.0);
    frames.tick(2);
    EXPECT_EQ(surface->layer().size(), made);
    EXPECT_EQ(shows("cell 0 level"), "37");
    EXPECT_EQ(shows("cell 2 level"), "39");
    view->close();
}

// =============================================================================
// hovered
// =============================================================================

TEST_F(FormaPresentTest, HoveredIsGivenTheAccessorOnEnteringItsLabelAndNullOnLeavingItInOrder)
{
    auto first_cell = std::make_shared<PresentCell>();
    auto second_cell = std::make_shared<PresentCell>();
    std::vector<const Accessor*> told;
    std::vector<Kinesis::AABB2D> where;

    Forma::PresentOptions options;
    options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
    options.row_pixels = 30.F;
    options.hovered = [&](const Accessor* value, const Kinesis::AABB2D& box) {
        told.push_back(value);
        where.push_back(box);
    };
    auto view = Forma::present(AccessorTree { .name = "root", .values = { watched(first_cell, "one"), watched(second_cell, "two") } },
        *surface, std::move(options));
    frames.tick(2);

    const Accessor& one = view->tree().values[0];
    const Accessor& two = view->tree().values[1];
    const auto one_box = *element(*view->row(one))->bounds_hint;
    const auto two_box = *element(*view->row(two))->bounds_hint;

    window->move_to_ndc(one_box.center());
    frames.tick(2);
    window->move_to_ndc(two_box.center());
    frames.tick(2);
    window->move_to_ndc({ 0.9F, -0.9F });
    frames.tick(2);

    ASSERT_EQ(told.size(), 4U);
    EXPECT_EQ(told[0], &one);
    EXPECT_EQ(told[1], nullptr);
    EXPECT_EQ(told[2], &two);
    EXPECT_EQ(told[3], nullptr);
    EXPECT_EQ(where[0].min, one_box.min);
    EXPECT_EQ(where[0].max, one_box.max);
    EXPECT_EQ(where[2].min, two_box.min);
    view->close();
}

TEST_F(FormaPresentTest, LabelsTakeNoPointerEventsUnlessHoveredIsSet)
{
    auto cell = std::make_shared<PresentCell>();
    auto plain = show_one(cell);
    EXPECT_FALSE(element(*plain->row(first(plain)))->interactive);
    plain->close();

    Forma::PresentOptions options;
    options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
    options.row_pixels = 30.F;
    options.hovered = [](const Accessor*, const Kinesis::AABB2D&) { };
    auto watching = Forma::present(AccessorTree { .name = "root", .values = { watched(cell) } }, *surface, std::move(options));
    frames.tick(2);
    EXPECT_TRUE(element(*watching->row(first(watching)))->interactive);
    watching->close();
}

TEST_F(FormaPresentTest, ClosingTheViewWhileARowIsHoveredLeavesItOnceAndNotAgain)
{
    auto cell = std::make_shared<PresentCell>();
    int left = 0;
    int entered = 0;

    Forma::PresentOptions options;
    options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
    options.row_pixels = 30.F;
    options.hovered = [&](const Accessor* value, const Kinesis::AABB2D&) { ++(value ? entered : left); };
    auto view = Forma::present(AccessorTree { .name = "root", .values = { watched(cell) } }, *surface, std::move(options));
    frames.tick(2);

    window->move_to_ndc(element(*view->row(first(view)))->bounds_hint->center());
    frames.tick(2);
    ASSERT_EQ(entered, 1);
    ASSERT_EQ(left, 0);

    view->close();
    view->close();
    window->move_to_ndc({ 0.9F, -0.9F });
    frames.tick(2);
    EXPECT_EQ(entered, 1);
    EXPECT_EQ(left, 1);
}

TEST_F(FormaPresentTest, ARowRebuiltAwayWhileHoveredIsLeftSoWhatWasShownForItCanBeTakenDown)
{
    auto config = std::make_shared<Core::GlobalInputConfig>();
    config->hid.filters.resize(1);
    std::vector<const Accessor*> told;

    Forma::PresentOptions options;
    options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
    options.row_pixels = 10.F;
    options.open = [](const AccessorTree&, uint32_t) { return true; };
    options.hovered = [&told](const Accessor* value, const Kinesis::AABB2D&) { told.push_back(value); };
    auto view = Forma::present(members(config), *surface, options);
    frames.tick(2);

    const void* const filters = FacetMember<&Core::HIDBackendInfo::filters>::id();
    const auto& record = view->tree().subtree(filters)->trees.front();
    const auto row = view->row(record.values.front());
    ASSERT_TRUE(row.has_value());
    window->move_to_ndc(element(*row)->bounds_hint->center());
    frames.tick(2);
    ASSERT_FALSE(told.empty());
    ASSERT_NE(told.back(), nullptr);

    config->hid.filters.resize(2);
    frames.tick(3);

    EXPECT_EQ(told.back(), nullptr);
    view->close();
}


}
