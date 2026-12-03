#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Plot/PlotNavigation.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
namespace Plot = Portal::Forma::Plot;

class FormaPlotNavigationTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        surface.emplace(make_surface("plot_navigation"));
        storage = std::make_unique<Plot::SeriesStorage>(1024, Kakshya::GpuDataFormat::FLOAT32);
    }

    void TearDown() override
    {
        storage.reset();
        surface.reset();
        FormaRigTest::TearDown();
    }

    [[nodiscard]] Plot::DevicePlotSpec line(uint32_t count) const
    {
        Plot::DevicePlotSpec out;
        out.data = storage->source().slice(0, count);
        out.bounds = { .min = { -0.5F, -0.5F }, .max = { 0.5F, 0.5F } };
        out.range.min = -1.F;
        out.range.max = 1.F;
        return out;
    }

    [[nodiscard]] Plot::DevicePlotSpec raster(uint32_t columns, uint32_t rows) const
    {
        auto out = line(columns * rows);
        out.data = out.data.grouped(rows);
        out.look = Plot::PlotRaster {};
        return out;
    }

    void scroll_at(glm::vec2 at, double steps)
    {
        window->move_to_ndc(at);
        window->scroll(0.0, steps);
    }

    std::optional<Forma::Surface> surface;
    std::unique_ptr<Plot::SeriesStorage> storage;
};

TEST_F(FormaPlotNavigationTest, ZoomingARasterNarrowsWhatItDrawsAndLeavesItsDataAlone)
{
    auto plot = Plot::DevicePlot::place(*surface, raster(100, 4));
    const auto before = plot.spec().data;
    auto navigator = Plot::navigate(*surface, plot);

    scroll_at({ 0.0F, 0.0F }, 1.0);

    EXPECT_EQ(plot.spec().data.records, before.records);
    EXPECT_EQ(plot.spec().data.offset, before.offset);
    const auto window_shown = std::get<Plot::PlotRaster>(plot.spec().look).window;
    EXPECT_NEAR(window_shown.min.x, 0.1F, 1.0e-4F);
    EXPECT_NEAR(window_shown.max.x, 0.9F, 1.0e-4F);
    EXPECT_NEAR(window_shown.min.y, 0.0F, 1.0e-4F);
    EXPECT_NEAR(window_shown.max.y, 1.0F, 1.0e-4F);
}

TEST_F(FormaPlotNavigationTest, ARasterCanShowLessThanOneCellAndDetachingShowsItAll)
{
    auto plot = Plot::DevicePlot::place(*surface, raster(10, 8));
    auto navigator = Plot::navigate(*surface, plot);

    navigator.show({ .min = 2.25, .max = 2.75 }, { .min = 2.0, .max = 6.0 });
    auto window_shown = std::get<Plot::PlotRaster>(plot.spec().look).window;
    EXPECT_NEAR(window_shown.min.x, 0.225F, 1.0e-5F);
    EXPECT_NEAR(window_shown.max.x, 0.275F, 1.0e-5F);
    EXPECT_NEAR(window_shown.min.y, 0.25F, 1.0e-5F);
    EXPECT_NEAR(window_shown.max.y, 0.75F, 1.0e-5F);

    navigator.detach();
    window_shown = std::get<Plot::PlotRaster>(plot.spec().look).window;
    EXPECT_EQ(window_shown.min, glm::vec2(0.0F, 0.0F));
    EXPECT_EQ(window_shown.max, glm::vec2(1.0F, 1.0F));
}

TEST_F(FormaPlotNavigationTest, ASeriesKeepsThePointsAtBothEndsOfItsView)
{
    auto plot = Plot::DevicePlot::place(*surface, line(101));
    auto navigator = Plot::navigate(*surface, plot);

    scroll_at({ 0.0F, 0.0F }, 1.0);

    EXPECT_EQ(plot.spec().data.offset, 10U);
    EXPECT_EQ(plot.spec().data.records, 81U);
}

TEST_F(FormaPlotNavigationTest, ZoomingInAsFarAsItGoesKeepsALineDrawable)
{
    auto plot = Plot::DevicePlot::place(*surface, line(50));
    auto navigator = Plot::navigate(*surface, plot);

    for (int step = 0; step < 60; ++step) {
        scroll_at({ 0.49F, 0.0F }, 1.0);
    }

    EXPECT_EQ(plot.spec().data.records, 2U);
    EXPECT_LE(plot.spec().data.offset + plot.spec().data.records, 50U);
}

TEST_F(FormaPlotNavigationTest, ZoomingASeriesUpNarrowsItsRange)
{
    auto plot = Plot::DevicePlot::place(*surface, line(50));
    auto navigator = Plot::navigate(*surface, plot);

    window->key_down(IO::Keys::A, IO::Modifiers::Shift);
    scroll_at({ 0.0F, 0.0F }, 1.0);

    EXPECT_NEAR(plot.spec().range.min, -0.8F, 1.0e-4F);
    EXPECT_NEAR(plot.spec().range.max, 0.8F, 1.0e-4F);
    EXPECT_EQ(plot.spec().data.records, 50U);
}

TEST_F(FormaPlotNavigationTest, DetachingRestoresTheWholeSeriesAndRange)
{
    auto plot = Plot::DevicePlot::place(*surface, line(101));
    auto navigator = Plot::navigate(*surface, plot);
    scroll_at({ 0.2F, 0.0F }, 4.0);
    ASSERT_LT(plot.spec().data.records, 101U);

    navigator.detach();

    EXPECT_EQ(plot.spec().data.records, 101U);
    EXPECT_EQ(plot.spec().data.offset, 0U);
    EXPECT_FLOAT_EQ(plot.spec().range.min, -1.F);
}

TEST_F(FormaPlotNavigationTest, ARemovedPlotTakesItsOutlineAndLeavesInputHarmless)
{
    auto plot = Plot::DevicePlot::place(*surface, line(50));
    auto navigator = Plot::navigate(*surface, plot);
    const uint32_t outline = navigator.overlay_id();

    plot.remove();
    scroll_at({ 0.0F, 0.0F }, 1.0);
    navigator.detach();

    EXPECT_EQ(surface->layer().get(outline), nullptr);
}

TEST_F(FormaPlotNavigationTest, AnEmptyPlotAndOnePlacedByAnXSourceAreRefused)
{
    EXPECT_THROW(std::ignore = Plot::navigate(*surface, Plot::DevicePlot {}), std::invalid_argument);

    auto spec = line(50);
    Plot::SeriesAxis axis;
    axis.data = storage->source().slice(0, 50);
    spec.x = axis;
    auto plot = Plot::DevicePlot::place(*surface, spec);
    EXPECT_THROW(std::ignore = Plot::navigate(*surface, plot), std::invalid_argument);
}

}
