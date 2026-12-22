#include "../../support/test_metadata.hpp"

#include "MayaFlux/Yantra/Workflows/Common/Audio/AudioSourceUtils.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::Common::AudioSource;
    using GrainList = std::vector<Kakshya::RegionSegment>;
    using GrainSpan = std::pair<uint64_t, uint64_t>;

    struct GrainMark {
        int mark {};
    };

    /** A grain of a lane of @p length frames over [first, end), marked with its place in the list. */
    Kakshya::RegionSegment lane_grain(uint64_t length, uint64_t first, uint64_t end, int mark)
    {
        Kakshya::RegionSegment grain(Kakshya::Region::audio_span(0, length - 1, 0, 0), { first, 0 }, { end - first, 0 });
        grain.set(GrainMark { mark });
        return grain;
    }

    GrainSpan grain_span_of(const Kakshya::RegionSegment& grain)
    {
        const auto covered = grain.covered();
        return { covered.start_coordinates[0], covered.end_coordinates[0] + 1 };
    }

    int mark_of(const Kakshya::RegionSegment& grain)
    {
        const auto* held = grain.get<GrainMark>();
        return held ? held->mark : -1;
    }

    std::shared_ptr<Kakshya::DynamicSoundStream> silent_frames(uint64_t frames)
    {
        auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
        const std::vector<double> samples(frames, 0.0);
        stream->write_frames(std::vector<std::span<const double>> { samples }, 0);
        return stream;
    }

    TEST(AudioSourceGrainsTest, OnlyGrainsLyingWhollyInTheSourceAreReadAndEachKeepsItsSpanAndValues)
    {
        AudioSource source;
        source.length = 1000;
        GrainList grains {
            lane_grain(1000, 100, 200, 0),
            lane_grain(1200, 950, 1050, 1),
            Kakshya::RegionSegment {},
            lane_grain(1000, 900, 1000, 3),
        };

        const auto read = Yantra::Common::readable(source, grains, 2);

        ASSERT_EQ(read.size(), 2U);
        EXPECT_EQ(grain_span_of(read[0]), (GrainSpan { 100, 200 }));
        EXPECT_EQ(mark_of(read[0]), 0);
        EXPECT_EQ(grain_span_of(read[1]), (GrainSpan { 900, 1000 }));
        EXPECT_EQ(mark_of(read[1]), 3);
        for (const auto& grain : read) {
            EXPECT_EQ(grain.covered().start_coordinates[1], 0U);
            EXPECT_EQ(grain.covered().end_coordinates[1], 1U) << "read over the channels asked for";
        }
    }

    TEST(AudioSourceGrainsTest, HandingOverCopiesTheGrainsDropsThoseReachingTheCutAndWhatTheyCached)
    {
        AudioSource from;
        auto list = std::make_shared<GrainList>(GrainList { lane_grain(1000, 100, 200, 0), lane_grain(1000, 450, 550, 1) });
        (*list)[0].mark_cached(std::vector<Kakshya::DataVariant> { std::vector<double>(100, 0.5) });
        from.grains.emplace_back("hand", list);
        from.grains.emplace_back("late", std::make_shared<GrainList>(GrainList { lane_grain(1000, 600, 700, 2) }));

        AudioSource to;
        Yantra::Common::hand_over(from, to, uint64_t { 500 });

        ASSERT_EQ(to.grains.size(), 1U) << "a list left empty by the cut is not handed over";
        EXPECT_EQ(to.grains[0].first, "hand");
        ASSERT_NE(to.grains[0].second, list);
        ASSERT_EQ(to.grains[0].second->size(), 1U);
        const auto& kept = to.grains[0].second->front();
        EXPECT_EQ(grain_span_of(kept), (GrainSpan { 100, 200 }));
        EXPECT_EQ(mark_of(kept), 0);
        EXPECT_FALSE(kept.is_cached);
        EXPECT_TRUE((*list)[0].is_cached) << "the source's own grains are left as they were";
        EXPECT_EQ(list->size(), 2U);
    }

    TEST(AudioSourceGrainsTest, CarryingThroughEditsMovesResizesOrDropsEachGrainAsItDoesARegion)
    {
        AudioSource from;
        from.grains.emplace_back("hand", std::make_shared<GrainList>(GrainList {
                                             lane_grain(1000, 100, 200, 0),
                                             lane_grain(1000, 300, 400, 1),
                                             lane_grain(1000, 350, 450, 2),
                                             lane_grain(1000, 500, 600, 3),
                                         }));
        AudioSource to;
        to.stream = silent_frames(1100);

        Yantra::Common::carry_groups(from, to, { { GrainSpan { 300, 400 }, 200 } });

        ASSERT_EQ(to.grains.size(), 1U);
        const auto& carried = *to.grains[0].second;
        ASSERT_EQ(carried.size(), 3U);
        EXPECT_EQ(grain_span_of(carried[0]), (GrainSpan { 100, 200 }));
        EXPECT_EQ(grain_span_of(carried[1]), (GrainSpan { 300, 500 })) << "a grain of exactly the stretch takes the piece's length";
        EXPECT_EQ(grain_span_of(carried[2]), (GrainSpan { 600, 700 })) << "a grain after it moves by the difference";
        EXPECT_EQ(mark_of(carried[0]), 0);
        EXPECT_EQ(mark_of(carried[1]), 1);
        EXPECT_EQ(mark_of(carried[2]), 3);
        for (const auto& grain : carried) {
            EXPECT_TRUE(grain.lies_inside());
            EXPECT_EQ(grain.source_region.end_coordinates[0], 1099U) << "carried grains lie in the whole new stream";
        }
    }

    TEST(AudioSourceGrainsTest, CarryingIntoAStreamWithNothingWrittenCarriesNoGrains)
    {
        AudioSource from;
        from.grains.emplace_back("hand", std::make_shared<GrainList>(GrainList { lane_grain(1000, 100, 200, 0) }));
        AudioSource to;

        Yantra::Common::carry_groups(from, to, {});

        EXPECT_TRUE(to.grains.empty());
    }

} // namespace
} // namespace MayaFlux::Test
