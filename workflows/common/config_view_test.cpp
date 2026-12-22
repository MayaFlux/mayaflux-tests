#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Forma.hpp"
#include "MayaFlux/Portal/Forma/Internal/TextSlice.hpp"
#include "MayaFlux/Portal/Text/TextRun.hpp"
#include "MayaFlux/Portal/Graphics/ImageTarget.hpp"
#include "MayaFlux/Transitive/Facet/AccessorSources.hpp"
#include "MayaFlux/Yantra/Transformers/TemporalTransformer.hpp"
#include "MayaFlux/Yantra/Workflows/Common/View/ConfigView.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/ScatterTransformer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::TemporalOperation;
    using Yantra::TemporalTransformer;
    using Yantra::TemporalTransformerConfig;
    using Yantra::Common::ConfigView;

    constexpr uint32_t k_config_view_wide = 900;
    constexpr uint32_t k_config_view_tall = 480;

    class ConfigViewTest : public FormaRigTest {
    protected:
        void SetUp() override
        {
            FormaRigTest::SetUp();
            if (IsSkipped())
                return;
            target = Portal::Graphics::get_texture_manager().create_image_target({ .width = k_config_view_wide, .height = k_config_view_tall });
            ASSERT_NE(target, nullptr);
            surface = std::make_unique<Portal::Forma::Surface>(
                Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }));
            operation = std::make_shared<TemporalTransformer<>>();
            view = std::make_shared<ConfigView>(*surface, config(operation),
                std::vector<Yantra::Common::ConfigAction> { { .name = "apply", .run = [this] { ++applied; } } });
            view->build({ .min = { -0.98F, -0.98F }, .max = { 0.98F, 0.98F } });
            step();
        }

        void TearDown() override
        {
            if (view)
                view->clear();
            view.reset();
            surface.reset();
            target.reset();
            FormaRigTest::TearDown();
        }

        void step()
        {
            for (int i = 0; i < 3; ++i) {
                frames.tick(1);
                view->follow();
            }
        }

        static std::pair<double, double> pixel(glm::vec2 at)
        {
            return { (at.x + 1.0) * 0.5 * k_config_view_wide, (1.0 - at.y) * 0.5 * k_config_view_tall };
        }

        void drag(std::pair<double, double> from, std::pair<double, double> to)
        {
            auto& ctx = surface->ctx();
            ctx.feed_move(from.first, from.second);
            ctx.feed_press(from.first, from.second, IO::MouseButtons::Left);
            ctx.feed_move(to.first, to.second);
            ctx.feed_release(to.first, to.second, IO::MouseButtons::Left);
            step();
        }

        void click(std::string_view part)
        {
            const auto box = view->area(part);
            ASSERT_TRUE(box) << part;
            drag(pixel(box->center()), pixel(box->center()));
        }

        /** Move down the list until a row is on screen. */
        void reveal(const std::string& name)
        {
            for (int i = 0; i < 40 && !view->area("row " + name); ++i) {
                click("down");
            }
            ASSERT_TRUE(view->area("row " + name)) << name;
        }

        [[nodiscard]] TemporalTransformerConfig held() const { return operation->template config<TemporalTransformerConfig>(); }

        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::unique_ptr<Portal::Forma::Surface> surface;
        std::shared_ptr<TemporalTransformer<>> operation;
        std::shared_ptr<ConfigView> view;
        int applied { 0 };
    };

    TEST_F(ConfigViewTest, OnlyTheRowsThatFitAreMadeAndTheRestAreScrolledTo)
    {
        EXPECT_TRUE(view->area("row strategy"));
        EXPECT_FALSE(view->area("row confidence_threshold"));
        EXPECT_TRUE(view->area("down"));

        reveal("confidence_threshold");
        EXPECT_FALSE(view->area("row strategy"));
        click("up");
        click("up");
        click("up");
        EXPECT_TRUE(view->area("row strategy"));
    }

    TEST_F(ConfigViewTest, AListThatDoesNotFitHasABarWhosePressScrollsToWhereItWasPressed)
    {
        const auto bar = view->area("scrollbar");
        ASSERT_TRUE(bar);
        ASSERT_TRUE(view->area("row strategy"));
        const auto along = [this](float height) {
            const auto track = view->area("scrollbar");
            ASSERT_TRUE(track);
            const glm::vec2 at { track->center().x, track->min.y + height * track->height() };
            drag(pixel(at), pixel(at));
        };

        along(0.02F);
        EXPECT_FALSE(view->area("row strategy"));
        ASSERT_TRUE(view->area("scrollbar"));

        along(0.98F);
        EXPECT_TRUE(view->area("row strategy"));
    }

    TEST_F(ConfigViewTest, ADragOnTheBarKeepsScrollingBothWaysAfterTheListIsMadeAgain)
    {
        const auto track = view->area("scrollbar");
        ASSERT_TRUE(track);
        const float x = track->center().x;
        const auto at = [&](float height) { return pixel({ x, track->min.y + height * track->height() }); };
        auto& ctx = surface->ctx();

        const auto [top_x, top_y] = at(0.98F);
        ctx.feed_move(top_x, top_y);
        ctx.feed_press(top_x, top_y, IO::MouseButtons::Left);
        step();
        ASSERT_TRUE(view->area("row strategy"));

        const auto [low_x, low_y] = at(0.02F);
        ctx.feed_move(low_x, low_y);
        step();
        EXPECT_FALSE(view->area("row strategy"));

        ctx.feed_move(top_x, top_y);
        step();
        EXPECT_TRUE(view->area("row strategy"));

        ctx.feed_release(top_x, top_y, IO::MouseButtons::Left);
        step();
    }

    TEST_F(ConfigViewTest, AnEnumIsChosenFromAllItsNamesOnTheStage)
    {
        reveal("operation");
        click("row operation");
        EXPECT_EQ(view->selected().substr(view->selected().rfind('/') + 1), "operation");
        click("stage DELAY");
        EXPECT_EQ(static_cast<TemporalOperation>(held().operation), TemporalOperation::DELAY);
    }

    TEST_F(ConfigViewTest, ANumberIsScrubbedDoubledAndPutBack)
    {
        reveal("stretch_factor");
        click("row stretch_factor");
        const auto pad = view->area("stage grip");
        ASSERT_TRUE(pad);
        const auto from = pixel(pad->center());
        drag(from, { from.first + 100.0, from.second });
        EXPECT_NEAR(held().stretch_factor, 1.4, 0.02);

        click("stage reset");
        EXPECT_DOUBLE_EQ(held().stretch_factor, 1.0);
        click("stage double");
        EXPECT_DOUBLE_EQ(held().stretch_factor, 2.0);

        const auto row = view->area("row stretch_factor");
        ASSERT_TRUE(row);
        const auto start = pixel(row->center());
        drag(start, { start.first - 50.0, start.second });
        EXPECT_NEAR(held().stretch_factor, 1.6, 0.02);
    }

    TEST_F(ConfigViewTest, AWholeUnsignedNumberStaysWholeAndNotBelowZero)
    {
        reveal("delay_samples");
        click("row delay_samples");
        const auto pad = view->area("stage grip");
        ASSERT_TRUE(pad);
        const auto from = pixel(pad->center());
        drag(from, { from.first - 400.0, from.second });
        EXPECT_EQ(held().delay_samples, 0U);
    }

    TEST_F(ConfigViewTest, ANumberGivenItsEndsTakesAFaderAndARadial)
    {
        reveal("stretch_factor");
        click("row stretch_factor");
        EXPECT_FALSE(view->area("stage fader"));
        EXPECT_FALSE(view->area("stage radial"));

        click("stage min");
        click("stage double");
        click("stage double");
        click("stage max");
        ASSERT_TRUE(view->area("stage fader"));

        click("stage fader");
        auto grip = view->area("stage grip").value();
        const glm::vec2 quarter { grip.min.x + grip.width() * 0.25F, grip.center().y };
        drag(pixel(quarter), pixel(quarter));
        EXPECT_NEAR(held().stretch_factor, 1.75, 0.08);

        click("stage radial");
        grip = view->area("stage grip").value();
        const glm::vec2 above { grip.center().x, grip.center().y + grip.height() * 0.3F };
        drag(pixel(above), pixel(above));
        EXPECT_NEAR(held().stretch_factor, 2.5, 0.15);

        click("stage clear");
        EXPECT_FALSE(view->area("stage fader"));
    }

    TEST_F(ConfigViewTest, APressFlipsABoolAndAnActionRuns)
    {
        reveal("use_cubic");
        click("row use_cubic");
        EXPECT_TRUE(held().use_cubic);
        click("stage tick");
        EXPECT_FALSE(held().use_cubic);

        click("action apply");
        EXPECT_EQ(applied, 1);
    }

    TEST_F(ConfigViewTest, AListOfStructsIsGrownAndCutFromItsOwnRows)
    {
        auto scatter = std::make_shared<Yantra::Granular::ScatterTransformer>();
        const auto steps = [&scatter] { return scatter->config<Yantra::Granular::ScatterTransformerConfig>().steps; };
        view->clear();
        view = std::make_shared<ConfigView>(*surface, config(scatter));
        view->build({ .min = { -0.98F, -0.98F }, .max = { 0.98F, 0.98F } });
        step();

        const std::string list = "ScatterTransformerConfig/steps";
        reveal(list);
        EXPECT_FALSE(view->area("row " + list + "/do add")) << "folded, the list shows nothing of itself";
        click("row " + list);
        reveal(list + "/do add");
        click("row " + list + "/do add");
        click("row " + list + "/do add");
        ASSERT_EQ(steps().size(), 2U);

        reveal(list + "/[1]");
        click("row " + list + "/[1]");
        reveal(list + "/[1]/do remove");
        click("row " + list + "/[1]/do remove");
        EXPECT_EQ(steps().size(), 1U);
        EXPECT_FALSE(view->area("row " + list + "/[1]")) << "the list is laid out again without it";
        reveal(list + "/do add");
        EXPECT_TRUE(view->area("row " + list + "/do add"));
    }

    TEST_F(ConfigViewTest, NewActionsReplaceTheOldOnesFromTheNextFollow)
    {
        int stopped = 0;
        view->set_actions({ { .name = "stop", .run = [&stopped] { ++stopped; } },
            { .name = "lanes", .run = [] { } } });
        step();

        EXPECT_FALSE(view->area("action apply")) << "the old button is gone";
        ASSERT_TRUE(view->area("action stop"));
        ASSERT_TRUE(view->area("action lanes"));
        EXPECT_LT(view->area("action stop")->max.x, view->area("action lanes")->min.x) << "in the order given";
        click("action stop");
        EXPECT_EQ(stopped, 1);
        EXPECT_EQ(applied, 0);

        view->set_actions({});
        step();
        EXPECT_FALSE(view->area("action stop"));
        reveal("use_cubic");
        EXPECT_TRUE(view->area("row use_cubic")) << "the list is laid out again with them";
    }

    TEST_F(ConfigViewTest, ButtonsThatDoNotFitAcrossThePaneGoOnRowsBelowAndNoneLeavesIt)
    {
        std::vector<Yantra::Common::ConfigAction> many;
        std::vector<std::string> names;
        for (const std::string name : { "connect nearest", "disconnect", "release", "keep", "drop", "clear", "hear", "follow here" }) {
            names.push_back(name);
            many.push_back({ .name = name, .run = [] { } });
        }
        view->clear();
        view = std::make_shared<ConfigView>(*surface, config(operation), std::move(many));
        view->build({ .min = { -0.98F, -0.98F }, .max = { 0.0F, 0.98F } });
        step();

        float lowest = 1.0F;
        float highest = -1.0F;
        for (const auto& name : names) {
            const auto placed = view->area("action " + name);
            ASSERT_TRUE(placed) << name;
            EXPECT_LE(placed->max.x, 0.0F) << name << " stays inside the pane";
            EXPECT_GE(placed->min.x, -0.98F) << name;
            lowest = std::min(lowest, placed->min.y);
            highest = std::max(highest, placed->max.y);
        }
        EXPECT_GT(highest - lowest, 2.0F * view->area("action " + names.front())->height()) << "more than one row";
        EXPECT_NEAR(view->area("action " + names.front())->max.y, 0.98F, 0.1F) << "the first row is where it was";
    }

    class ConfigNoteTest : public FormaRigTest {
    protected:
        static constexpr uint32_t k_note_wide = 1200;
        static constexpr uint32_t k_note_tall = 900;

        void SetUp() override
        {
            FormaRigTest::SetUp();
            if (IsSkipped())
                return;
            target = Portal::Graphics::get_texture_manager().create_image_target({ .width = k_note_wide, .height = k_note_tall });
            ASSERT_NE(target, nullptr);
            surface = std::make_unique<Portal::Forma::Surface>(
                Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }));
        }

        void TearDown() override
        {
            if (view)
                view->clear();
            view.reset();
            surface.reset();
            target.reset();
            FormaRigTest::TearDown();
        }

        void show(const std::string& note)
        {
            auto level = accessor<double>([]() -> std::optional<double> { return 0.5; }, [](const double&) { }, "documented");
            level.facets.set(Yantra::Common::ConfigNote { .text = note });
            AccessorTree tree { .name = "notes" };
            tree.add(std::move(level));
            tree.add(accessor<double>([]() -> std::optional<double> { return 0.25; }, [](const double&) { }, "plain"));
            view = std::make_shared<ConfigView>(*surface, std::move(tree));
            view->build(box());
            step();
        }

        void step()
        {
            for (int i = 0; i < 3; ++i) {
                frames.tick(1);
                view->follow();
            }
        }

        static std::pair<double, double> pixel(glm::vec2 at)
        {
            return { (at.x + 1.0) * 0.5 * k_note_wide, (1.0 - at.y) * 0.5 * k_note_tall };
        }

        void move_to(glm::vec2 ndc)
        {
            const auto at = pixel(ndc);
            surface->ctx().feed_move(at.first, at.second);
            step();
        }

        /** The text lines of the surface that belong to a note, top first. */
        [[nodiscard]] std::vector<std::pair<std::string, Kinesis::AABB2D>> lines_of(const std::string& note) const
        {
            std::vector<std::pair<std::string, Kinesis::AABB2D>> out;
            for (const auto& one : surface->layer().elements()) {
                if (!one.text_slice || !one.bounds_hint) {
                    continue;
                }
                const std::string text = one.text_slice->run().text();
                if (text.size() >= 4 && note.find(text) != std::string::npos) {
                    out.emplace_back(text, *one.bounds_hint);
                }
            }
            std::ranges::sort(out, [](const auto& a, const auto& b) { return a.second.max.y > b.second.max.y; });
            return out;
        }

        [[nodiscard]] static std::string joined(const std::vector<std::pair<std::string, Kinesis::AABB2D>>& lines)
        {
            std::string out;
            for (const auto& line : lines) {
                out += (out.empty() ? "" : " ") + line.first;
            }
            return out;
        }

        static Kinesis::AABB2D box() { return { .min = { -0.98F, -0.98F }, .max = { 0.98F, 0.98F } }; }

        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::unique_ptr<Portal::Forma::Surface> surface;
        std::shared_ptr<ConfigView> view;
    };

    const std::string k_note = "Length of each grain. Changing it cuts the source again. hear and follow play grains this long, and a note is wrapped to the width of the stage it is shown on.";

    TEST_F(ConfigNoteTest, ASelectedRowShowsItsNoteInLinesThatStayInTheStageAndAPlainRowShowsNone)
    {
        show(k_note);
        EXPECT_TRUE(lines_of(k_note).empty()) << "nothing is shown until a row is selected or pointed at";

        view->select("documented");
        step();
        const auto lines = lines_of(k_note);
        ASSERT_GT(lines.size(), 1U);
        EXPECT_EQ(joined(lines), k_note);
        const float stage_left = box().min.x + box().width() * 0.55F;
        for (const auto& line : lines) {
            EXPECT_GE(line.second.min.x, stage_left - 1e-3F) << line.first;
            EXPECT_LE(line.second.max.x, box().max.x + 1e-3F) << line.first;
        }

        view->select("plain");
        step();
        EXPECT_TRUE(lines_of(k_note).empty()) << "a value without a note shows no note, and the last one is gone";
    }

    TEST_F(ConfigNoteTest, ANoteTooLongForTheStageIsCutAndEndsInTwoDots)
    {
        std::string long_note;
        for (int i = 0; i < 300; ++i) {
            long_note += "word ";
        }
        long_note.pop_back();
        show(long_note);
        view->select("documented");
        step();

        std::vector<std::string> shown;
        for (const auto& one : surface->layer().elements()) {
            if (one.text_slice && one.text_slice->run().text().rfind("word", 0) == 0) {
                shown.push_back(one.text_slice->run().text());
            }
        }
        ASSERT_FALSE(shown.empty());
        EXPECT_LE(shown.size(), 8U);
        const bool cut = std::ranges::any_of(shown, [](const std::string& line) { return line.ends_with(".."); });
        EXPECT_TRUE(cut);
    }

    TEST_F(ConfigNoteTest, PointingAtARowShowsItsNoteBelowItAndLeavingOrLayingOutAgainTakesItDown)
    {
        show(k_note);
        const auto row = view->area("row documented");
        ASSERT_TRUE(row);

        move_to(row->center());
        const auto lines = lines_of(k_note);
        ASSERT_FALSE(lines.empty());
        for (const auto& line : lines) {
            EXPECT_LT(line.second.max.y, row->min.y + 1e-4F) << "the note stands below its row: " << line.first;
        }

        move_to({ -0.99F, 0.99F });
        EXPECT_TRUE(lines_of(k_note).empty()) << "leaving the row takes it down";

        move_to(row->center());
        ASSERT_FALSE(lines_of(k_note).empty());
        view->clear();
        EXPECT_TRUE(lines_of(k_note).empty()) << "clearing the view takes the box with it";
    }

    TEST_F(ConfigNoteTest, PointingAtARowWithoutANoteShowsNothingAndMovingBetweenRowsShowsOnlyTheRowUnderThePointer)
    {
        show(k_note);
        const auto plain = view->area("row plain");
        const auto documented = view->area("row documented");
        ASSERT_TRUE(plain);
        ASSERT_TRUE(documented);

        move_to(plain->center());
        EXPECT_TRUE(lines_of(k_note).empty());

        move_to(documented->center());
        EXPECT_FALSE(lines_of(k_note).empty());
        move_to(plain->center());
        EXPECT_TRUE(lines_of(k_note).empty()) << "moving onto a row with no note takes the other down";
    }

    class ViewWrappedTest : public FormaRigTest {
    protected:
        static Yantra::Common::View::Metrics wide_metrics()
        {
            Yantra::Common::View::Metrics metrics;
            metrics.pixel = { 0.002F, 0.002F };
            return metrics;
        }
    };

    TEST_F(ViewWrappedTest, EveryLineFitsAndTheWordsComeBackInOrder)
    {
        const auto metrics = wide_metrics();
        const std::string text = "Length of each grain. Changing it cuts the source again. hear and follow play grains this long.";
        const float width = metrics.width_of("Changing it cuts the source");

        const auto lines = Yantra::Common::View::wrapped(metrics, text, width, 100);

        ASSERT_GT(lines.size(), 1U);
        std::string joined;
        for (size_t i = 0; i < lines.size(); ++i) {
            EXPECT_LE(metrics.width_of(lines[i]), width) << lines[i];
            joined += (i ? " " : "") + lines[i];
        }
        EXPECT_EQ(joined, text);
    }

    TEST_F(ViewWrappedTest, MoreLinesThanAskedForAreCutAndTheLastEndsInTwoDots)
    {
        const auto metrics = wide_metrics();
        std::string text;
        for (int i = 0; i < 200; ++i) {
            text += "word ";
        }

        const auto lines = Yantra::Common::View::wrapped(metrics, text, metrics.width_of("word word word"), 3);

        ASSERT_EQ(lines.size(), 3U);
        EXPECT_EQ(lines.back().substr(lines.back().size() - 2), "..");
        EXPECT_NE(lines.front().substr(lines.front().size() - 2), "..");
    }

    TEST_F(ViewWrappedTest, TextThatFitsIsNotMarkedAsCutAndNothingIsAskedForNothing)
    {
        const auto metrics = wide_metrics();
        const auto lines = Yantra::Common::View::wrapped(metrics, "two words", 10.0F, 5);
        ASSERT_EQ(lines.size(), 1U);
        EXPECT_EQ(lines.front(), "two words");

        EXPECT_TRUE(Yantra::Common::View::wrapped(metrics, "two words", 10.0F, 0).empty());
        EXPECT_TRUE(Yantra::Common::View::wrapped(metrics, "", 10.0F, 5).empty());
    }

    TEST_F(ViewWrappedTest, AWordWiderThanTheRoomIsKeptWholeAndAWidthOfNothingGivesAWordALine)
    {
        const auto metrics = wide_metrics();
        const std::string longest = "supercalifragilisticexpialidocious";

        const auto lines = Yantra::Common::View::wrapped(metrics, "a " + longest + " b", metrics.width_of("a b"), 10);
        ASSERT_EQ(lines.size(), 3U);
        EXPECT_EQ(lines[1], longest);

        const auto narrow = Yantra::Common::View::wrapped(metrics, "ab cd ef", 0.0F, 10);
        EXPECT_EQ(narrow.size(), 3U);
    }


} // namespace
} // namespace MayaFlux::Test
