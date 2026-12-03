#include "../../support/forma_rig.hpp"
#include "../../support/layer_draw_support.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Internal/Atelier.hpp"
#include "MayaFlux/Portal/Forma/Plot/DevicePlot.hpp"
#include "MayaFlux/Portal/Forma/Plot/Plot.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
namespace Plot = Portal::Forma::Plot;

/**
 * What a DevicePlot puts on screen, read back from an image the Surface draws into.
 *
 * Pixels are addressed as columns from the left and rows from the top of a 64 by 64
 * image. Only the green channel is judged: it is the same in either channel order and
 * rises steadily along viridis.
 */
class FormaDevicePlotDrawTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        Portal::Graphics::get_render_flow().shutdown();
        ASSERT_TRUE(Portal::Graphics::get_render_flow().initialize());
        Portal::Graphics::get_compute_press().shutdown();
        ASSERT_TRUE(Portal::Graphics::get_compute_press().initialize());

        target = LayerDraw::square_target();
        ASSERT_NE(target, nullptr);
        surface.emplace(Forma::create_surface(Forma::SurfaceConfig { .image = target }));
        storage = std::make_unique<Plot::SeriesStorage>(64, Kakshya::GpuDataFormat::FLOAT32);
    }

    void TearDown() override
    {
        storage.reset();
        surface.reset();
        target.reset();
        FormaRigTest::TearDown();
        if (!IsSkipped()) {
            Portal::Graphics::get_compute_press().shutdown();
            Portal::Graphics::get_render_flow().shutdown();
        }
    }

    [[nodiscard]] Plot::DevicePlotSpec spec(uint32_t count) const
    {
        Plot::DevicePlotSpec out;
        out.data = storage->source().slice(0, count);
        out.range.min = -1.F;
        out.range.max = 1.F;
        return out;
    }

    /** Columns by rows, stored a row after another, so element c + r * columns is column c, row r. */
    [[nodiscard]] Plot::DevicePlotSpec raster(uint32_t columns, uint32_t rows) const
    {
        auto out = spec(columns * rows);
        out.range.min = 0.F;
        out.look = Plot::PlotRaster {};
        out.data.records = columns;
        out.data.width = rows;
        out.data.record_stride = 1;
        out.data.element_stride = columns;
        return out;
    }

    void store(const std::vector<double>& values) { ASSERT_EQ(storage->write(values), values.size()); }

    [[nodiscard]] Plot::DevicePlot place(Plot::DevicePlotSpec given)
    {
        return Plot::DevicePlot::place(*surface, std::move(given));
    }

    void draw()
    {
        target->request_redraw();
        const auto root = buffer_manager->get_root_graphics_buffer(Buffers::ProcessingToken::GRAPHICS_BACKEND);
        pixels = LayerDraw::draw_cycle(root, target);
    }

    [[nodiscard]] int green(uint32_t column, uint32_t row) const
    {
        return LayerDraw::texel_at(pixels, column, row)[1];
    }

    std::shared_ptr<Portal::Graphics::ImageTarget> target;
    std::optional<Forma::Surface> surface;
    std::unique_ptr<Plot::SeriesStorage> storage;
    std::vector<uint8_t> pixels;
};

TEST_F(FormaDevicePlotDrawTest, ARasterDrawsRowZeroAtTheBottomAndColumnZeroAtTheLeft)
{
    store({ 1.0, 0.0, 0.0, 0.0 });
    auto plot = place(raster(2, 2));
    draw();

    const int bottom_left = green(16, 48);
    EXPECT_GT(bottom_left, 180);
    EXPECT_LT(green(48, 48), 60);
    EXPECT_LT(green(16, 16), 60);
    EXPECT_LT(green(48, 16), 60);
}

TEST_F(FormaDevicePlotDrawTest, ARasterDrawsOnlyItsWindow)
{
    store({ 0.0, 1.0, 0.0, 0.0 });
    auto plot = place(raster(2, 2));
    draw();
    EXPECT_LT(green(16, 48), 60);
    EXPECT_GT(green(48, 48), 180);

    auto next = raster(2, 2);
    next.look = Plot::PlotRaster { .window = { .min = { 0.5F, 0.0F }, .max = { 1.0F, 0.5F } } };
    plot.sync(next);
    draw();

    for (const auto& [column, row] : { std::pair { 16U, 16U }, std::pair { 48U, 16U }, std::pair { 16U, 48U }, std::pair { 48U, 48U } }) {
        EXPECT_GT(green(column, row), 180) << column << "," << row;
    }
}

TEST_F(FormaDevicePlotDrawTest, ADoubleSourceDrawsAsTheSameFloatSourceDoes)
{
    const std::vector<double> values { 0.0, 0.25, 0.75, 1.0 };
    store(values);
    auto plot = place(raster(4, 1));
    draw();
    const std::vector<int> floats { green(8, 32), green(24, 32), green(40, 32), green(56, 32) };

    Plot::SeriesStorage doubles(4, Kakshya::GpuDataFormat::VEC2_U32);
    doubles.write(values);
    auto next = raster(4, 1);
    next.data = doubles.source().grouped(1);
    plot.sync(next);
    draw();
    const std::vector<int> words { green(8, 32), green(24, 32), green(40, 32), green(56, 32) };

    EXPECT_TRUE(std::ranges::is_sorted(floats));
    EXPECT_GT(floats.back(), floats.front() + 150);
    EXPECT_EQ(words, floats);
}

TEST_F(FormaDevicePlotDrawTest, ValuesWrittenAfterPlacementShowWithoutASync)
{
    store({ 0.0 });
    auto plot = place(raster(1, 1));
    draw();
    EXPECT_LT(green(32, 32), 60);

    store({ 1.0 });
    draw();
    EXPECT_GT(green(32, 32), 180);
}

TEST_F(FormaDevicePlotDrawTest, ALineSitsAtTheHeightOfItsValue)
{
    store(std::vector<double>(8, 0.5));
    auto given = spec(8);
    given.look = Plot::PlotLine { .thickness = 0.2F };
    auto plot = place(given);
    draw();

    EXPECT_GT(green(32, 16), 200);
    EXPECT_EQ(green(32, 32), 0);
    EXPECT_EQ(green(32, 48), 0);
}

TEST_F(FormaDevicePlotDrawTest, ABarFillsFromItsBaselineToItsValue)
{
    store({ 0.5 });
    auto given = spec(1);
    given.look = Plot::PlotBars { .width = 0.5F, .baseline = -0.5F };
    auto plot = place(given);
    draw();

    EXPECT_GT(green(32, 20), 200);
    EXPECT_GT(green(32, 44), 200);
    EXPECT_EQ(green(32, 6), 0);
    EXPECT_EQ(green(32, 58), 0);
    EXPECT_EQ(green(4, 32), 0);
}

TEST_F(FormaDevicePlotDrawTest, APointIsASquareAtItsValueOnly)
{
    store({ 0.0 });
    auto given = spec(1);
    given.look = Plot::PlotPoints { .size = 0.25F };
    auto plot = place(given);
    draw();

    EXPECT_GT(green(32, 32), 200);
    EXPECT_EQ(green(32, 16), 0);
    EXPECT_EQ(green(16, 32), 0);
}

TEST_F(FormaDevicePlotDrawTest, ChangingTheLookRedrawsInTheNewShapeAndLeavesNoneOfTheOld)
{
    store(std::vector<double>(8, 0.5));
    auto line = spec(8);
    line.look = Plot::PlotLine { .thickness = 0.2F };
    auto plot = place(line);
    draw();
    EXPECT_EQ(green(32, 48), 0);

    auto bars = spec(1);
    bars.look = Plot::PlotBars { .width = 0.5F, .baseline = -1.F };
    plot.sync(bars);
    draw();
    EXPECT_GT(green(32, 48), 200);
    EXPECT_EQ(green(4, 16), 0);

    plot.sync(line);
    draw();
    EXPECT_GT(green(4, 16), 200);
    EXPECT_EQ(green(32, 48), 0);
}

TEST_F(FormaDevicePlotDrawTest, MovingTheBoundsOfARasterMovesWhatIsDrawn)
{
    store({ 1.0 });
    auto given = raster(1, 1);
    given.bounds = { .min = { -1.F, -1.F }, .max = { 0.F, 0.F } };
    auto plot = place(given);
    draw();
    EXPECT_GT(green(16, 48), 180);
    EXPECT_EQ(green(48, 16), 0);

    given.bounds = { .min = { 0.F, 0.F }, .max = { 1.F, 1.F } };
    plot.sync(given);
    draw();
    EXPECT_GT(green(48, 16), 180);
    EXPECT_EQ(green(16, 48), 0);
}

TEST_F(FormaDevicePlotDrawTest, ATableStoredByWindowsDrawsWindowsAcrossAndElementsUp)
{
    store({ 0.0, 1.0, 0.0, 0.0, 0.0, 0.0 });
    auto given = spec(6);
    given.data = given.data.grouped(3).fields(1, 2);
    given.range.min = 0.F;
    given.look = Plot::PlotRaster {};
    auto plot = place(given);
    draw();

    EXPECT_GT(green(16, 48), 180);
    EXPECT_LT(green(16, 16), 60);
    EXPECT_LT(green(48, 48), 60);
    EXPECT_LT(green(48, 16), 60);
}

TEST_F(FormaDevicePlotDrawTest, ARemovedPlotIsNoLongerDrawnAndItsNeighbourStillIs)
{
    store({ 1.0 });
    auto left = raster(1, 1);
    left.bounds = { .min = { -1.F, -1.F }, .max = { 0.F, 1.F } };
    auto right = raster(1, 1);
    right.bounds = { .min = { 0.F, -1.F }, .max = { 1.F, 1.F } };
    auto a = place(left);
    auto b = place(right);
    draw();
    EXPECT_GT(green(16, 32), 180);
    EXPECT_GT(green(48, 32), 180);

    a.remove();
    draw();
    EXPECT_EQ(green(16, 32), 0);
    EXPECT_GT(green(48, 32), 180);
}

TEST_F(FormaDevicePlotDrawTest, ARasterShowsViridisColoursOnAnSrgbDestination)
{
    target = LayerDraw::loom().create_image_target(
        { .width = LayerDraw::k_extent, .height = LayerDraw::k_extent, .format = Portal::Graphics::ImageFormat::RGBA8_SRGB, .depth = true });
    ASSERT_NE(target, nullptr);
    surface.emplace(Forma::create_surface(Forma::SurfaceConfig { .image = target }));

    store({ 0.0, 0.5, 1.0 });
    auto plot = place(raster(3, 1));
    draw();

    const std::array<std::array<int, 3>, 3> published { { { 68, 1, 84 }, { 33, 145, 140 }, { 253, 231, 37 } } };
    const std::array<uint32_t, 3> columns { 10, 32, 53 };
    for (size_t cell = 0; cell < columns.size(); ++cell) {
        const auto texel = LayerDraw::texel_at(pixels, columns[cell], 32);
        for (size_t channel = 0; channel < 3; ++channel) {
            EXPECT_NEAR(texel[channel], published[cell][channel], 6) << "cell " << cell << " channel " << channel;
        }
    }
}

TEST_F(FormaDevicePlotDrawTest, ACenteredLabelStraddlesTheMiddleOfItsBoundsAndAPlainOneStartsAtTheLeft)
{
    const auto lit_span = [this](bool centered) {
        Plot::LabelSpec label;
        label.text = "0.0";
        label.bounds = { .min = { -0.75F, -0.5F }, .max = { 0.75F, 0.5F } };
        label.color = glm::vec4(1.F);
        label.centered = centered;
        const auto slice = Forma::internal::atelier().batch_slice(*surface, Portal::Graphics::PrimitiveTopology::TRIANGLE_LIST);
        const uint32_t id = Plot::place_label(*surface, slice, label);
        draw();

        std::pair<int, int> span { LayerDraw::k_extent, -1 };
        for (uint32_t row = 0; row < LayerDraw::k_extent; ++row) {
            for (uint32_t column = 0; column < LayerDraw::k_extent; ++column) {
                if (green(column, row) > 64) {
                    span.first = std::min(span.first, static_cast<int>(column));
                    span.second = std::max(span.second, static_cast<int>(column));
                }
            }
        }
        surface->layer().remove(id);
        return span;
    };

    const auto plain = lit_span(false);
    const auto centered = lit_span(true);

    ASSERT_GE(plain.second, 0);
    ASSERT_GE(centered.second, 0);
    EXPECT_LE(plain.first, 11);
    EXPECT_NEAR((centered.first + centered.second) / 2.0, 32.0, 2.5);
    EXPECT_NEAR(centered.second - centered.first, plain.second - plain.first, 1);
}

} // namespace MayaFlux::Test
