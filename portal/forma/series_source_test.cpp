#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Plot/SeriesSource.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract }))

namespace MayaFlux::Test {

namespace {

    using Portal::Forma::Plot::SeriesSource;

    /** Ten records of six, packed. */
    SeriesSource table()
    {
        return SeriesSource { .address = 64, .records = 10, .width = 6, .record_stride = 6 };
    }

    /** The element index the layout gives element e of record r. */
    uint32_t element(const SeriesSource& source, uint32_t r, uint32_t e)
    {
        return source.offset + r * source.record_stride + e * source.element_stride;
    }

    TEST(SeriesSourceViewTest, ViewsNameTheSameElementsAsTheTableTheyCameFrom)
    {
        const auto whole = table();
        const auto bands = whole.fields(2, 4);
        const auto band = bands.field(3);
        const auto window = whole.record(7);
        const auto later = whole.slice(4, 3).fields(1, 2);

        EXPECT_EQ(element(bands, 5, 1), element(whole, 5, 3));
        EXPECT_EQ(element(band, 9, 0), element(whole, 9, 5));
        EXPECT_EQ(element(window, 4, 0), element(whole, 7, 4));
        EXPECT_EQ(window.records, 6U);
        EXPECT_EQ(window.width, 1U);
        EXPECT_EQ(element(later, 2, 1), element(whole, 6, 2));
    }

    TEST(SeriesSourceViewTest, ASelectionOfASelectionStaysInsideIt)
    {
        const auto bands = table().fields(2, 4);

        EXPECT_FALSE(bands.field(4));
        EXPECT_FALSE(bands.fields(3, 2));
        EXPECT_FALSE(bands.record(10));
        EXPECT_FALSE(table().slice(8, 3));
    }

    TEST(SeriesSourceViewTest, OutOfRangeAndEmptySelectionsAreEmptyWithoutWrapping)
    {
        const auto whole = table();
        constexpr uint32_t huge = std::numeric_limits<uint32_t>::max();

        EXPECT_FALSE(whole.fields(0, 0));
        EXPECT_FALSE(whole.fields(6, 1));
        EXPECT_FALSE(whole.fields(2, huge));
        EXPECT_FALSE(whole.slice(0, 0));
        EXPECT_FALSE(whole.slice(2, huge));
        EXPECT_FALSE(whole.record(huge));
        EXPECT_FALSE(SeriesSource {}.field(0));
        EXPECT_FALSE(SeriesSource {});
    }

    TEST(SeriesSourceViewTest, GroupingASeriesKeepsItsElementsAndDropsTheRemainder)
    {
        const auto series = table().field(2);
        const auto grouped = series.grouped(3);

        EXPECT_EQ(grouped.records, 3U);
        EXPECT_EQ(grouped.width, 3U);
        EXPECT_EQ(element(grouped, 2, 1), element(series, 7, 0));
        EXPECT_FALSE(series.grouped(11));
        EXPECT_FALSE(series.grouped(0));
        EXPECT_FALSE(table().grouped(2));
    }

    TEST(SeriesSourceViewTest, ABufferThatIsNotThereGivesAnEmptySource)
    {
        EXPECT_FALSE(SeriesSource::of(nullptr, Kakshya::GpuDataFormat::FLOAT32, 16));
    }

} // namespace
} // namespace MayaFlux::Test
