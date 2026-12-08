#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/Region/RegionSegment.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::DataVariant;
    using Kakshya::Region;
    using Kakshya::RegionCache;
    using Kakshya::RegionSegment;

    using Coordinates = std::vector<uint64_t>;

    struct FullSegmentCase {
        std::string_view name;
        Region region;
        Coordinates size;
        uint64_t total;
    };

    class RegionSegmentFullTest : public ::testing::TestWithParam<FullSegmentCase> { };

    INSTANTIATE_TEST_SUITE_P(FullSegment, RegionSegmentFullTest,
        ::testing::Values(
            FullSegmentCase { "TimeSpan", Region::time_span(10, 19), { 10 }, 10 },
            FullSegmentCase { "AudioSpan", Region::audio_span(0, 1000, 0, 1), { 1001, 2 }, 2002 },
            FullSegmentCase { "Point", Region::time_point(5), { 1 }, 1 },
            FullSegmentCase { "VideoRegion", Region::video_region(0, 9, 0, 0, 3, 1), { 10, 4, 2 }, 80 }),
        [](const ::testing::TestParamInfo<FullSegmentCase>& info) { return std::string(info.param.name); });

    TEST_P(RegionSegmentFullTest, CoversTheWholeRegionFromItsOrigin)
    {
        const auto& c = GetParam();

        const RegionSegment segment(c.region);

        EXPECT_EQ(segment.source_region, c.region);
        EXPECT_EQ(segment.offset_in_region, Coordinates(c.size.size(), 0));
        EXPECT_EQ(segment.segment_size, c.size);
        EXPECT_EQ(segment.get_total_elements(), c.total);
    }

    TEST_P(RegionSegmentFullTest, StartsUncachedCoveringItsWholeRegion)
    {
        const auto& c = GetParam();

        const RegionSegment segment(c.region);

        EXPECT_FALSE(segment.is_cached);
        EXPECT_EQ(segment.covered(), c.region);
        EXPECT_TRUE(segment.lies_inside());
    }

    struct WindowCase {
        std::string_view name;
        Coordinates position;
        bool contained;
    };

    class RegionSegmentWindowTest : public ::testing::TestWithParam<WindowCase> { };

    INSTANTIATE_TEST_SUITE_P(Window, RegionSegmentWindowTest,
        ::testing::Values(
            WindowCase { "Interior", { 200, 1 }, true },
            WindowCase { "LowerCorner", { 100, 0 }, true },
            WindowCase { "UpperCorner", { 599, 1 }, true },
            WindowCase { "BeforeOffset", { 99, 0 }, false },
            WindowCase { "PastSize", { 600, 0 }, false },
            WindowCase { "PastSecondDimension", { 200, 2 }, false },
            WindowCase { "TooFewDimensions", { 200 }, false },
            WindowCase { "TooManyDimensions", { 200, 1, 0 }, false }),
        [](const ::testing::TestParamInfo<WindowCase>& info) { return std::string(info.param.name); });

    TEST_P(RegionSegmentWindowTest, ContainsPositionsInsideTheOffsetWindow)
    {
        const auto& c = GetParam();
        const RegionSegment segment(Region::audio_span(0, 1000, 0, 1), { 100, 0 }, { 500, 2 });

        EXPECT_EQ(segment.contains_position(c.position), c.contained);
    }

    TEST(RegionSegmentTest, AWindowedSegmentCountsOnlyItsOwnElements)
    {
        const RegionSegment segment(Region::audio_span(0, 1000, 0, 1), { 100, 0 }, { 500, 2 });

        EXPECT_EQ(segment.offset_in_region, (Coordinates { 100, 0 }));
        EXPECT_EQ(segment.segment_size, (Coordinates { 500, 2 }));
        EXPECT_EQ(segment.get_total_elements(), 1000U);
    }

    TEST(RegionSegmentTest, AnUncachedSegmentReportsNoCacheAge)
    {
        const RegionSegment segment(Region::time_span(0, 10));

        EXPECT_DOUBLE_EQ(segment.get_cache_age_seconds(), -1.0);
    }

    TEST(RegionSegmentTest, MarkCachedStoresTheData)
    {
        RegionSegment segment(Region::time_span(0, 2));

        segment.mark_cached({ DataVariant { std::vector<double> { 1.0, 2.0, 3.0 } } });

        EXPECT_TRUE(segment.is_cached);
        EXPECT_FALSE(segment.cache.is_dirty);
        EXPECT_GE(segment.get_cache_age_seconds(), 0.0);
        const auto* held = segment.cache.get(Kakshya::variant_cache());
        ASSERT_NE(held, nullptr);
        EXPECT_EQ(held->size(), 1U);
        EXPECT_EQ(segment.cache.source_region, segment.source_region);
    }

    TEST(RegionSegmentTest, MarkCachedUnderAKeyKeepsThatPayloadApartFromTheVariants)
    {
        RegionSegment segment(Region::time_span(0, 2));
        const Facet<std::vector<int>> ints;

        segment.mark_cached(ints, { 1, 2, 3 });

        EXPECT_TRUE(segment.is_cached);
        ASSERT_NE(segment.cache.get(ints), nullptr);
        EXPECT_EQ(*segment.cache.get(ints), (std::vector<int> { 1, 2, 3 }));
        EXPECT_EQ(segment.cache.get(Kakshya::variant_cache()), nullptr);
        EXPECT_FALSE(segment.cache.empty());
    }

    TEST(RegionSegmentTest, ClearCacheDropsEveryPayload)
    {
        RegionSegment segment(Region::time_span(0, 2));
        const Facet<std::vector<int>> ints;
        segment.mark_cached({ DataVariant { std::vector<double> { 1.0 } } });
        segment.cache.set(ints, { 4 });

        segment.clear_cache();

        EXPECT_TRUE(segment.cache.empty());
        EXPECT_EQ(segment.cache.get(ints), nullptr);
        EXPECT_EQ(segment.cache.get(Kakshya::variant_cache()), nullptr);
    }

    TEST(RegionSegmentTest, ClearCacheLeavesTheSegmentUncached)
    {
        RegionSegment segment(Region::time_span(0, 2));
        segment.mark_cached({ DataVariant { std::vector<double> { 1.0 } } });

        segment.clear_cache();

        EXPECT_FALSE(segment.is_cached);
        EXPECT_TRUE(segment.cache.empty());
        EXPECT_DOUBLE_EQ(segment.get_cache_age_seconds(), -1.0);
    }

    TEST(RegionSegmentTest, TypedValuesReplaceOnSet)
    {
        RegionSegment segment(Region::time_span(0, 10));
        const Facet<double> gain;

        segment.set(gain, 0.25);
        segment.set(gain, 0.5);

        ASSERT_NE(segment.get(gain), nullptr);
        EXPECT_DOUBLE_EQ(*segment.get(gain), 0.5);
    }

    struct CacheDataCase {
        std::string_view name;
        DataVariant data;
        size_t size;
    };

    class RegionCacheDataTest : public ::testing::TestWithParam<CacheDataCase> { };

    INSTANTIATE_TEST_SUITE_P(CacheData, RegionCacheDataTest,
        ::testing::Values(
            CacheDataCase { "Doubles", DataVariant { std::vector<double> { 1.0, 2.0, 3.0, 4.0, 5.0 } }, 5 },
            CacheDataCase { "Floats", DataVariant { std::vector<float> { 1.0F, 2.0F, 3.0F } }, 3 },
            CacheDataCase { "Complex", DataVariant { std::vector<std::complex<double>> { { 1.0, 0.0 }, { 0.0, 1.0 }, { -1.0, 0.0 } } }, 3 },
            CacheDataCase { "Integers", DataVariant { std::vector<uint16_t> { 100, 200, 300 } }, 3 }),
        [](const ::testing::TestParamInfo<CacheDataCase>& info) { return std::string(info.param.name); });

    TEST_P(RegionCacheDataTest, TheCacheKeepsTheVariantItWasGiven)
    {
        const auto& c = GetParam();
        RegionCache cache;

        cache.set(Kakshya::variant_cache(), { c.data });
        cache.source_region = Region::time_span(100, 200, "cached_region");

        const auto* held = cache.get(Kakshya::variant_cache());
        ASSERT_NE(held, nullptr);
        ASSERT_EQ(held->size(), 1U);
        EXPECT_EQ((*held)[0].index(), c.data.index());
        const size_t size = std::visit([](const auto& values) { return static_cast<size_t>(values.size()); }, (*held)[0]);
        EXPECT_EQ(size, c.size);
    }

    TEST(RegionCacheTest, AccessAndDirtyFlagsAccumulate)
    {
        RegionCache cache;

        EXPECT_EQ(cache.access_count, 0U);
        EXPECT_FALSE(cache.is_dirty);

        cache.mark_accessed();
        cache.mark_accessed();
        cache.mark_dirty();

        EXPECT_EQ(cache.access_count, 2U);
        EXPECT_TRUE(cache.is_dirty);
    }

    TEST(RegionCacheTest, AgeGrowsFromTheLoadTime)
    {
        RegionCache cache;
        cache.load_time = std::chrono::steady_clock::now() - std::chrono::seconds(2);

        const auto age = cache.age();

        EXPECT_GE(age.count(), 2.0);
        EXPECT_LT(age.count(), 60.0);
    }

    TEST(RegionSegmentSpanTest, AWholeRegionSegmentCoversExactlyItsRegion)
    {
        const Region region = Region::audio_span(40, 90, 0, 1);
        const RegionSegment whole(region);

        EXPECT_EQ(whole.covered(), region);
        EXPECT_TRUE(whole.lies_inside());
    }

    TEST(RegionSegmentSpanTest, TheSpanStartsAtTheRegionsStartPlusTheOffset)
    {
        const RegionSegment inner(Region::audio_span(40, 90, 0, 1), Coordinates { 10 }, Coordinates { 5 });

        const Region span = inner.covered();

        EXPECT_EQ(span.start_coordinates, (Coordinates { 50, 0 }));
        EXPECT_EQ(span.end_coordinates, (Coordinates { 54, 1 })) << "an axis without an offset or size keeps the region's extent";
        EXPECT_TRUE(inner.lies_inside());
    }

    TEST(RegionSegmentSpanTest, ASizeOfZeroRunsToTheEndOfTheRegion)
    {
        const RegionSegment tail(Region::time_span(0, 99), Coordinates { 30 }, Coordinates { 0 });

        EXPECT_EQ(tail.covered().start_coordinates, (Coordinates { 30 }));
        EXPECT_EQ(tail.covered().end_coordinates, (Coordinates { 99 }));
        EXPECT_TRUE(tail.lies_inside());
    }

    TEST(RegionSegmentSpanTest, ASpanReachingPastItsRegionDoesNotLieInside)
    {
        EXPECT_FALSE(RegionSegment(Region::time_span(0, 9), Coordinates { 5 }, Coordinates { 6 }).lies_inside());
        EXPECT_FALSE(RegionSegment(Region::time_span(0, 9), Coordinates { 10 }, Coordinates { 0 }).lies_inside())
            << "an offset past the end leaves nothing to cover";
        EXPECT_TRUE(RegionSegment(Region::time_span(0, 9), Coordinates { 5 }, Coordinates { 5 }).lies_inside());
    }

    TEST(RegionSegmentSpanTest, APositionOfAnotherRankIsNeverContained)
    {
        const RegionSegment inner(Region::time_span(100, 199), Coordinates { 10 }, Coordinates { 5 });

        EXPECT_TRUE(inner.contains_position({ 110 }));
        EXPECT_FALSE(inner.contains_position({ 10 }));
        EXPECT_FALSE(inner.contains_position({ 110, 0 }));
        EXPECT_FALSE(inner.contains_position({}));
    }

    TEST(RegionSegmentSpanTest, ClearingTheCacheLeavesTheSegmentsOwnValues)
    {
        const Facet<int> own;
        RegionSegment segment(Region::time_span(0, 9));
        segment.set(own, 4);
        segment.mark_cached(std::vector<Kakshya::DataVariant> { Kakshya::DataVariant(std::vector<double> { 1.0 }) });
        ASSERT_TRUE(segment.is_cached);
        ASSERT_GE(segment.get_cache_age_seconds(), 0.0);

        segment.clear_cache();

        EXPECT_FALSE(segment.is_cached);
        EXPECT_TRUE(segment.cache.empty());
        EXPECT_LT(segment.get_cache_age_seconds(), 0.0);
        ASSERT_NE(segment.get(own), nullptr);
        EXPECT_EQ(*segment.get(own), 4);
    }

} // namespace
} // namespace MayaFlux::Test
