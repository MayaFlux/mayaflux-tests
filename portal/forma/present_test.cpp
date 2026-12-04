#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Core/GlobalInputConfig.hpp"
#include "MayaFlux/Portal/Forma/Primitives/FormFactory.hpp"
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

    Forma::Editor fader(std::function<std::optional<double>(const float&, const double&)> advance,
        std::function<std::optional<float>(const double&)> reflect = {})
    {
        return Forma::edit_with<double, float>(
            [](const Kinesis::AABB2D& box) { return Forma::Geometry::horizontal_fader(box, 0.02F); },
            std::move(advance), std::move(reflect));
    }

    Forma::Editor linear_fader()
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

    std::shared_ptr<Forma::Presented> show(AccessorTree tree, std::vector<Forma::Editor> editors = {})
    {
        Forma::PresentOptions options;
        options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
        options.row_pixels = 30.F;
        if (!editors.empty())
            options.editors = [editors](const Accessor&) { return editors; };
        auto view = Forma::present(std::move(tree), *surface, std::move(options));
        frames.tick();
        return view;
    }

    std::shared_ptr<Forma::Presented> show_one(const std::shared_ptr<PresentCell>& cell, std::vector<Forma::Editor> editors = {})
    {
        return show({ .name = "root", .values = { watched(cell) } }, std::move(editors));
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

    uint32_t editor_of(const std::shared_ptr<Forma::Presented>& view)
    {
        const uint32_t row = *view->row(first(view));
        const float y = element(row)->bounds_hint->center().y;
        const auto hit = surface->layer().hit_test({ 0.4F, y });
        return hit.value_or(0);
    }

    void drag_editor(const std::shared_ptr<Forma::Presented>& view, float fraction)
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

    drag_editor(view, 0.75F);
    frames.tick(3);

    EXPECT_NEAR(cell->value, 0.75, 0.05);
    EXPECT_EQ(cell->writes, 1);

    cell->answer = 0.1;
    frames.tick(3);
    EXPECT_NEAR(view->value<double>(first(view))->value, 0.1, 1e-6);
    EXPECT_EQ(cell->writes, 1);

    drag_editor(view, 0.5F);
    frames.tick(3);
    EXPECT_NEAR(cell->value, 0.5, 0.05);
}

TEST_F(FormaPresentTest, ARelativeAdvanceSeesTheCurrentValue)
{
    auto cell = std::make_shared<PresentCell>(PresentCell { .answer = 10.0 });
    auto view = show_one(cell, { fader([](const float&, const double& now) -> std::optional<double> { return now + 1.0; }) });
    frames.tick(2);

    drag_editor(view, 0.5F);
    frames.tick(3);
    EXPECT_EQ(view->value<double>(first(view))->value, 11.0);
    drag_editor(view, 0.9F);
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
    options.editors = [&](const Accessor&) {
        ++asked;
        return std::vector<Forma::Editor> { linear_fader() };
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

}
