#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Forma.hpp"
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

    constexpr uint32_t k_wide = 900;
    constexpr uint32_t k_tall = 480;

    class ConfigViewTest : public FormaRigTest {
    protected:
        void SetUp() override
        {
            FormaRigTest::SetUp();
            if (IsSkipped())
                return;
            target = Portal::Graphics::get_texture_manager().create_image_target({ .width = k_wide, .height = k_tall });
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
            return { (at.x + 1.0) * 0.5 * k_wide, (1.0 - at.y) * 0.5 * k_tall };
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

} // namespace
} // namespace MayaFlux::Test
