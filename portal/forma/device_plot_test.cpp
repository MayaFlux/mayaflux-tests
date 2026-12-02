#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Buffers/Forma/SeriesTable.hpp"
#include "MayaFlux/Portal/Forma/Forma.hpp"
#include "MayaFlux/Portal/Forma/Internal/Atelier.hpp"
#include "MayaFlux/Portal/Forma/Plot/DeviceBuilder.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
namespace Plot = Portal::Forma::Plot;

class FormaDevicePlotTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        surface.emplace(make_surface("device_plot"));
        batch = Forma::internal::atelier().create_batch(*surface);
        storage = std::make_unique<Plot::SeriesStorage>(1024, Kakshya::GpuDataFormat::FLOAT32);
    }

    void TearDown() override
    {
        storage.reset();
        batch.reset();
        surface.reset();
        FormaRigTest::TearDown();
    }

    [[nodiscard]] Plot::DevicePlotSpec spec(uint32_t count) const
    {
        Plot::DevicePlotSpec out;
        out.data = storage->source().slice(0, count);
        out.range.min = -1.F;
        out.range.max = 1.F;
        return out;
    }

    [[nodiscard]] Plot::DevicePlotSpec raster(uint32_t columns, uint32_t rows) const
    {
        auto out = spec(columns * rows);
        out.data = out.data.grouped(rows);
        out.look = Plot::PlotRaster {};
        out.range.min = 0.F;
        return out;
    }

    [[nodiscard]] Plot::DevicePlot place(Plot::DevicePlotSpec given)
    {
        return Plot::DevicePlot::place(*surface, batch, std::move(given));
    }

    [[nodiscard]] Buffers::SeriesRow row(uint32_t index = 0)
    {
        const auto found = batch->series_table()->get(index);
        EXPECT_TRUE(found.has_value());
        return found.value_or(Buffers::SeriesRow {});
    }

    void tamper(uint32_t count)
    {
        auto changed = row();
        changed.count = count;
        ASSERT_TRUE(batch->series_table()->set(0, changed));
    }

    [[nodiscard]] static Plot::SeriesSpec frame_spec()
    {
        return Plot::series()
            .y(Kakshya::DataDimension::Role::SPATIAL_Y, Plot::AxisRange {}.range(-1.F, 1.F))
            .bounds({ .min = { -0.9F, -0.9F }, .max = { 0.9F, 0.9F } })
            .background({ .min = { -1.F, -1.F }, .max = { 1.F, 1.F } })
            .label("first", { .min = { -0.9F, 0.92F }, .max = { -0.3F, 0.99F } })
            .label("second", { .min = { 0.3F, 0.92F }, .max = { 0.9F, 0.99F } })
            .as_waveform()
            .done();
    }

    std::optional<Forma::Surface> surface;
    std::shared_ptr<Buffers::FormaBuffer> batch;
    std::unique_ptr<Plot::SeriesStorage> storage;
};

TEST_F(FormaDevicePlotTest, TableIsOnePerBatchAndSurvivesRepeatedAsks)
{
    const auto first = batch->series_table();
    ASSERT_NE(first, nullptr);
    EXPECT_NE(first->address(), 0U);
    EXPECT_EQ(batch->series_table(), first);
}

TEST_F(FormaDevicePlotTest, TableRefusesRowsPastCapacityAndReusesReleasedOnes)
{
    const auto table = batch->series_table();
    ASSERT_NE(table, nullptr);

    std::vector<uint32_t> taken;
    for (uint32_t i = 0; i < Buffers::SeriesTable::k_capacity; ++i) {
        const auto index = table->add({});
        ASSERT_TRUE(index.has_value());
        taken.push_back(*index);
    }
    EXPECT_FALSE(table->add({}).has_value());
    EXPECT_EQ(table->size(), Buffers::SeriesTable::k_capacity);

    table->release(taken[7]);
    table->release(taken[7]);
    EXPECT_EQ(table->size(), Buffers::SeriesTable::k_capacity - 1);
    EXPECT_EQ(table->add({}), taken[7]);
    EXPECT_FALSE(table->add({}).has_value());
}

TEST_F(FormaDevicePlotTest, TableRefusesRowsNotInUse)
{
    const auto table = batch->series_table();
    ASSERT_NE(table, nullptr);

    EXPECT_FALSE(table->set(3, {}));
    EXPECT_FALSE(table->get(3).has_value());
    EXPECT_FALSE(table->set(Buffers::SeriesTable::k_capacity, {}));
    EXPECT_FALSE(table->get(Buffers::SeriesTable::k_capacity).has_value());

    const auto index = table->add({});
    ASSERT_TRUE(index.has_value());
    table->release(*index);
    EXPECT_FALSE(table->get(*index).has_value());
}

TEST_F(FormaDevicePlotTest, RefusedPlacementsLeaveNothingBehind)
{
    const size_t elements = surface->layer().size();
    const auto table = batch->series_table();
    ASSERT_NE(table, nullptr);

    auto no_data = spec(8);
    no_data.data = {};
    auto bad_format = spec(8);
    bad_format.data.format = Kakshya::GpuDataFormat::VEC4_F32;
    auto table_as_line = spec(8);
    table_as_line.data = table_as_line.data.grouped(2);
    auto raster_with_x = raster(4, 4);
    raster_with_x.x = Plot::SeriesAxis { .data = storage->source() };
    auto empty_x = spec(8);
    empty_x.x = Plot::SeriesAxis {};
    auto short_x = spec(8);
    short_x.x = Plot::SeriesAxis { .data = storage->source().slice(0, 7) };

    EXPECT_THROW((void)place(spec(1)), std::invalid_argument);
    EXPECT_THROW((void)place(no_data), std::invalid_argument);
    EXPECT_THROW((void)place(bad_format), std::invalid_argument);
    EXPECT_THROW((void)place(table_as_line), std::invalid_argument);
    EXPECT_THROW((void)place(raster_with_x), std::invalid_argument);
    EXPECT_THROW((void)place(empty_x), std::invalid_argument);
    EXPECT_THROW((void)place(short_x), std::invalid_argument);
    EXPECT_THROW((void)Plot::DevicePlot::place(*surface, nullptr, spec(8)), std::invalid_argument);

    EXPECT_EQ(surface->layer().size(), elements);
    EXPECT_EQ(table->size(), 0U);
}

TEST_F(FormaDevicePlotTest, OnlyALineNeedsTwoRecords)
{
    auto points = spec(1);
    points.look = Plot::PlotPoints {};
    auto bars = spec(1);
    bars.look = Plot::PlotBars {};

    EXPECT_THROW((void)place(spec(1)), std::invalid_argument);
    EXPECT_NO_THROW((void)place(points));
    EXPECT_NO_THROW((void)place(bars));
}

TEST_F(FormaDevicePlotTest, PlacementWritesARowThatFollowsTheLayoutOfTheData)
{
    auto given = spec(64);
    given.data = given.data.grouped(8).field(3);
    auto plot = place(given);

    ASSERT_TRUE(plot);
    EXPECT_NE(plot.id(), 0U);
    EXPECT_NE(surface->layer().get(plot.id()), nullptr);
    EXPECT_EQ(batch->series_table()->size(), 1U);
    EXPECT_EQ(row().source, storage->source().address);
    EXPECT_EQ(row().count, 8U);
    EXPECT_EQ(row().stride, 8U);
    EXPECT_EQ(row().first, 3U);
    EXPECT_FLOAT_EQ(row().range_min, -1.F);
    EXPECT_FLOAT_EQ(row().range_max, 1.F);
}

TEST_F(FormaDevicePlotTest, EachLookSelectsItsRowKindAndABarBaselineIsMappedThroughTheRange)
{
    auto points = spec(8);
    points.look = Plot::PlotPoints {};
    auto bars = spec(8);
    bars.look = Plot::PlotBars { .baseline = 0.F };

    auto a = place(spec(8));
    auto b = place(points);
    auto c = place(bars);
    auto d = place(raster(8, 8));

    std::vector<uint32_t> kinds;
    float baseline = -1.F;
    for (uint32_t i = 0; i < 4; ++i) {
        kinds.push_back(row(i).kind);
        if (row(i).kind == 3U) {
            baseline = row(i).look.z;
        }
    }
    std::ranges::sort(kinds);
    EXPECT_EQ(kinds, (std::vector<uint32_t> { 0U, 1U, 2U, 3U }));
    EXPECT_FLOAT_EQ(baseline, 0.5F);
}

TEST_F(FormaDevicePlotTest, ARasterRowTakesColumnsFromRecordsAndRowsFromWhatEachHolds)
{
    auto given = raster(16, 10);
    given.data = given.data.fields(2, 8);
    auto plot = place(given);

    EXPECT_EQ(row().count, 16U);
    EXPECT_EQ(row().rows, 8U);
    EXPECT_EQ(row().stride, 10U);
    EXPECT_EQ(row().row_stride, 1U);
    EXPECT_EQ(row().first, 2U);
}

TEST_F(FormaDevicePlotTest, ALogarithmicRasterStoresTheRangeInLogarithmsAndFloorsItAboveZero)
{
    auto given = raster(8, 8);
    given.look = Plot::PlotRaster { .logarithmic = true };
    given.range.min = 1.0e-4F;
    given.range.max = 100.F;
    auto plot = place(given);

    EXPECT_EQ(row().scale, 1U);
    EXPECT_NEAR(row().range_min, std::log(1.0e-4F), 1.0e-5F);
    EXPECT_NEAR(row().range_max, std::log(100.F), 1.0e-5F);

    given.range.min = 0.F;
    plot.sync(given);
    EXPECT_TRUE(std::isfinite(row().range_min));
    EXPECT_LT(row().range_min, row().range_max);

    given.look = Plot::PlotRaster {};
    plot.sync(given);
    EXPECT_EQ(row().scale, 0U);
    EXPECT_FLOAT_EQ(row().range_min, 0.F);
}

TEST_F(FormaDevicePlotTest, FloatAndDoubleFormatsSelectTheRowEncoding)
{
    auto words = spec(8);
    words.data.format = Kakshya::GpuDataFormat::VEC2_U32;
    auto doubles = spec(8);
    doubles.data.format = Kakshya::GpuDataFormat::FLOAT64;

    auto a = place(spec(8));
    auto b = place(words);
    auto c = place(doubles);

    std::vector<uint32_t> encodings;
    for (uint32_t i = 0; i < 3; ++i) {
        encodings.push_back(row(i).encoding);
    }
    std::ranges::sort(encodings);
    EXPECT_EQ(encodings, (std::vector<uint32_t> { 0U, 1U, 1U }));
}

TEST_F(FormaDevicePlotTest, SyncChangesTheRowInPlaceAcrossLooksWithoutANewId)
{
    auto plot = place(spec(32));
    const uint32_t id = plot.id();

    auto next = raster(48, 4);
    next.data = storage->source().slice(5, 192).grouped(4);
    plot.sync(next);

    EXPECT_EQ(plot.id(), id);
    EXPECT_EQ(batch->series_table()->size(), 1U);
    EXPECT_EQ(row().kind, 1U);
    EXPECT_EQ(row().count, 48U);
    EXPECT_EQ(row().rows, 4U);
    EXPECT_EQ(row().first, 5U);

    plot.sync(spec(16));
    EXPECT_EQ(row().kind, 0U);
    EXPECT_EQ(row().count, 16U);
}

TEST_F(FormaDevicePlotTest, SyncMovesTheElementBoundsWithThePlot)
{
    auto plot = place(spec(16));

    auto next = spec(16);
    next.bounds = { .min = { -0.5F, -0.25F }, .max = { 0.5F, 0.25F } };
    plot.sync(next);

    const auto* element = surface->layer().get(plot.id());
    ASSERT_NE(element, nullptr);
    ASSERT_TRUE(element->bounds_hint.has_value());
    EXPECT_EQ(element->bounds_hint->min, next.bounds.min);
    EXPECT_EQ(element->bounds_hint->max, next.bounds.max);
}

TEST_F(FormaDevicePlotTest, FailedSyncKeepsTheRowAndTheSpec)
{
    auto plot = place(spec(32));
    const auto before = row();

    EXPECT_THROW(plot.sync(spec(0)), std::invalid_argument);

    EXPECT_EQ(plot.spec().data.records, 32U);
    EXPECT_EQ(row().count, before.count);
    EXPECT_EQ(row().source, before.source);
    EXPECT_FLOAT_EQ(row().range_max, before.range_max);
}

TEST_F(FormaDevicePlotTest, SyncDrawsTheStateOnlyWhenItsVersionAdvanced)
{
    auto plot = place(spec(16));

    tamper(999);
    plot.sync();
    EXPECT_EQ(row().count, 999U);

    plot.state()->write(spec(24));
    EXPECT_EQ(row().count, 999U);
    plot.sync();
    EXPECT_EQ(row().count, 24U);
}

TEST_F(FormaDevicePlotTest, ASpecWrittenInvalidIsNotDrawnAndNotRetried)
{
    auto plot = place(spec(16));

    plot.state()->write(spec(1));
    EXPECT_NO_THROW(plot.sync());
    EXPECT_EQ(row().count, 16U);

    tamper(777);
    EXPECT_NO_THROW(plot.sync());
    EXPECT_EQ(row().count, 777U);

    plot.state()->write(spec(20));
    plot.sync();
    EXPECT_EQ(row().count, 20U);
}

TEST_F(FormaDevicePlotTest, NewDataAndItsShapeReachTheRowTogether)
{
    Plot::SeriesStorage other(8, Kakshya::GpuDataFormat::VEC2_U32);
    auto plot = place(spec(32));

    auto next = plot.spec();
    next.data = other.source();
    plot.state()->write(next);
    EXPECT_EQ(row().source, storage->source().address);
    EXPECT_EQ(row().count, 32U);

    plot.sync();
    EXPECT_EQ(row().source, other.source().address);
    EXPECT_EQ(row().count, 8U);
    EXPECT_EQ(row().encoding, 1U);
}

TEST_F(FormaDevicePlotTest, TheBridgeSyncsAPlotEachFrameWithoutBeingAsked)
{
    auto plot = place(spec(16));

    plot.state()->write(spec(40));
    frames.tick();
    EXPECT_EQ(row().count, 40U);

    plot.state()->write(spec(41));
    frames.tick();
    EXPECT_EQ(row().count, 41U);
}

TEST_F(FormaDevicePlotTest, ADroppedHandleStaysDrawnAndKeepsItsDataAlive)
{
    std::shared_ptr<Forma::MappedState<Plot::DevicePlotSpec>> state;
    uint32_t id = 0;
    const uint64_t address = storage->source().address;
    const std::weak_ptr<const void> held = storage->source().hold;
    {
        auto plot = place(spec(16));
        state = plot.state();
        id = plot.id();
    }
    storage.reset();

    auto next = state->value;
    next.range.max = 5.F;
    state->write(next);
    frames.tick();

    EXPECT_NE(surface->layer().get(id), nullptr);
    EXPECT_FALSE(held.expired());
    EXPECT_EQ(row().source, address);
    EXPECT_FLOAT_EQ(row().range_max, 5.F);
}

TEST_F(FormaDevicePlotTest, RemoveFreesTheRowAndStopsTheBridgeAndIsRepeatable)
{
    auto plot = place(spec(16));
    const uint32_t id = plot.id();
    const auto state = plot.state();

    plot.remove();
    plot.remove();

    EXPECT_EQ(surface->layer().get(id), nullptr);
    EXPECT_EQ(batch->series_table()->size(), 0U);

    state->write(spec(8));
    frames.tick();
    plot.sync(spec(8));
    EXPECT_EQ(batch->series_table()->size(), 0U);
}

TEST_F(FormaDevicePlotTest, RemovingOnePlotLeavesTheOtherSyncing)
{
    auto a = place(spec(16));
    auto b = place(spec(24));

    a.remove();
    b.state()->write(spec(30));
    frames.tick();

    EXPECT_EQ(batch->series_table()->size(), 1U);
    EXPECT_EQ(row(1).count, 30U);
}

TEST_F(FormaDevicePlotTest, ReplacedDataIsLetGoAndAnEmptyReplacementIsNotDrawn)
{
    auto other = std::make_unique<Plot::SeriesStorage>(64, Kakshya::GpuDataFormat::FLOAT32);
    const std::weak_ptr<const void> held = other->source().hold;
    auto given = spec(16);
    given.data = other->source();
    auto plot = place(given);
    given = {};
    other.reset();

    auto empty = plot.spec();
    empty.data = {};
    plot.state()->write(empty);
    plot.sync();
    EXPECT_FALSE(held.expired());

    plot.sync(spec(16));
    frames.tick();
    EXPECT_TRUE(held.expired());
}

TEST_F(FormaDevicePlotTest, AnXSeriesIsWrittenToTheRowAndDroppedWhenUnset)
{
    Plot::SeriesStorage xs(64, Kakshya::GpuDataFormat::VEC2_U32);

    auto given = spec(16);
    Plot::SeriesAxis axis;
    axis.data = xs.source().grouped(2).field(1);
    axis.range.min = -3.F;
    axis.range.max = 9.F;
    given.x = axis;

    auto plot = place(given);
    EXPECT_EQ(row().x_source, xs.source().address);
    EXPECT_EQ(row().x_stride, 2U);
    EXPECT_EQ(row().x_first, 1U);
    EXPECT_EQ(row().x_encoding, 1U);
    EXPECT_FLOAT_EQ(row().x_min, -3.F);
    EXPECT_FLOAT_EQ(row().x_max, 9.F);

    auto bad_format = given;
    bad_format.x->data.format = Kakshya::GpuDataFormat::UINT8;
    EXPECT_THROW(plot.sync(bad_format), std::invalid_argument);
    EXPECT_EQ(row().x_source, xs.source().address);

    given.x.reset();
    plot.sync(given);
    EXPECT_EQ(row().x_source, 0U);
    EXPECT_EQ(row().x_stride, 1U);
}

TEST_F(FormaDevicePlotTest, FrameAddsItsBackgroundAndLabelsAroundThePlot)
{
    auto plot = place(spec(16));
    const size_t before = surface->layer().size();

    plot.frame(frame_spec());

    EXPECT_EQ(surface->layer().size(), before + 3);
    EXPECT_NE(surface->layer().get(plot.id()), nullptr);
}

TEST_F(FormaDevicePlotTest, FrameOfARemovedOrEmptyPlotIsRefusedAndAddsNothing)
{
    auto plot = place(spec(16));
    const auto frame = frame_spec();
    plot.remove();
    const size_t before = surface->layer().size();

    EXPECT_THROW(plot.frame(frame), std::invalid_argument);
    EXPECT_THROW(Plot::DevicePlot {}.frame(frame), std::invalid_argument);
    EXPECT_EQ(surface->layer().size(), before);
}

TEST_F(FormaDevicePlotTest, AnEmptyPlotHasNoStateAndSyncsToNothing)
{
    Plot::DevicePlot none;

    EXPECT_FALSE(none);
    EXPECT_EQ(none.id(), 0U);
    EXPECT_EQ(none.state(), nullptr);
    EXPECT_NO_THROW(none.sync());
    EXPECT_NO_THROW(none.sync(spec(8)));
    EXPECT_NO_THROW(none.remove());
}

TEST_F(FormaDevicePlotTest, ADesignsTicksFollowTheRangeAndBoundsWhateverTheOrderOfCalls)
{
    const Kinesis::AABB2D area { .min = { -0.5F, -0.5F }, .max = { 0.5F, 0.5F } };
    const auto design = Plot::device(storage->source())
                            .y_ticks(3)
                            .x_ticks(0.F, 8.F, 5)
                            .background()
                            .label("title")
                            .range(-4.F, 4.F)
                            .bounds(area)
                            .done();

    ASSERT_EQ(design.frame.tick_labels.size(), 2U);
    EXPECT_FLOAT_EQ(design.frame.tick_labels[0].range.min, -4.F);
    EXPECT_FLOAT_EQ(design.frame.tick_labels[0].range.max, 4.F);
    EXPECT_FLOAT_EQ(design.frame.tick_labels[1].range.max, 8.F);
    for (const auto& ticks : design.frame.tick_labels) {
        EXPECT_EQ(ticks.plot_bounds.min, area.min);
        EXPECT_EQ(ticks.plot_bounds.max, area.max);
    }
    ASSERT_EQ(design.frame.labels.size(), 1U);
    EXPECT_GE(design.frame.labels[0].bounds.min.y, area.max.y);
    EXPECT_TRUE(design.frame.background_fn.has_value());
}

TEST_F(FormaDevicePlotTest, ARasterDesignRefusesTicksThatWouldLabelItsColoursAsRows)
{
    const auto table = storage->source().grouped(8);

    EXPECT_THROW((void)Plot::device(table).raster().y_ticks(5).done(), std::invalid_argument);
    EXPECT_THROW((void)Plot::device(table).y_ticks(5).logarithmic().done(), std::invalid_argument);
    EXPECT_NO_THROW((void)Plot::device(table).raster().y_ticks(0.F, 24000.F, 5).done());
}

TEST_F(FormaDevicePlotTest, PlacingADesignPlacesThePlotAndWhatSurroundsIt)
{
    const size_t before = surface->layer().size();

    auto plot = Plot::place(*surface, Plot::device(storage->source()).background().label("a").label("b").x_ticks(0.F, 1.F, 2).done());

    EXPECT_TRUE(plot);
    EXPECT_EQ(surface->layer().size(), before + 6);
}

TEST_F(FormaDevicePlotTest, PlacingADesignWithoutDataAddsNothing)
{
    const size_t before = surface->layer().size();

    EXPECT_THROW((void)Plot::place(*surface, Plot::device({}).background().label("a").done()), std::invalid_argument);

    EXPECT_EQ(surface->layer().size(), before);
}

} // namespace MayaFlux::Test
