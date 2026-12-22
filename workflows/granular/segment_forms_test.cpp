#include "MayaFlux/Yantra/Workflows/Granular/Grains.hpp"
#include "../../support/audio_container.hpp"

#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Yantra/Workflows/Common/Audio/AudioSourceUtils.hpp"

#include <gtest/gtest.h>
#include "../../support/test_metadata.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::Region;
    using Kakshya::RegionGroup;
    using Kakshya::RegionSegment;
    using Segments = std::vector<RegionSegment>;
    using Yantra::RegionGroupIO;
    using Yantra::RegionMeasure;
    using Yantra::RegionSelectorConfig;
    using Yantra::Granular::GrainOrder;
    using Yantra::Granular::GrainSorterConfig;
    using SegmentIO = Yantra::Datum<Segments>;

    constexpr uint32_t k_segment_forms_rate = 1000;
    constexpr size_t k_segment_forms_section = 200;
    constexpr size_t k_segment_forms_sections = 8;

    /** Section k swings between plus and minus a level that differs for each section, so its RMS names it. */
    std::shared_ptr<Kakshya::SoundFileContainer> segment_forms_sound()
    {
        static constexpr std::array<double, k_segment_forms_sections> levels { 0.5, 0.1, 0.8, 0.3, 0.6, 0.2, 0.9, 0.4 };
        std::vector<double> data;
        for (const double level : levels) {
            for (size_t i = 0; i < k_segment_forms_section; ++i) {
                data.push_back(i % 2 == 0 ? level : -level);
            }
        }
        return make_audio_container(data, k_segment_forms_rate);
    }

    /** Sections 1 to 6 as segments of one source region that starts at section 1, so no offset equals a position. */
    Segments segment_forms_segments()
    {
        const Region source = Region::audio_span(k_segment_forms_section, k_segment_forms_sections * k_segment_forms_section - 1, 0, 0);
        Segments out;
        for (uint64_t k = 0; k < 6; ++k) {
            out.emplace_back(source, std::vector<uint64_t> { k * k_segment_forms_section }, std::vector<uint64_t> { k_segment_forms_section });
        }
        return out;
    }

    RegionGroup segment_forms_covered(const Segments& segments)
    {
        RegionGroup group;
        for (const auto& segment : segments) {
            group.add_region(segment.covered());
        }
        return group;
    }

    std::vector<uint64_t> segment_forms_starts(const Segments& segments)
    {
        std::vector<uint64_t> out;
        for (const auto& segment : segments) {
            out.push_back(segment.covered().start_coordinates[0]);
        }
        return out;
    }

    std::vector<uint64_t> segment_forms_starts(const RegionGroup& group)
    {
        std::vector<uint64_t> out;
        for (const auto& region : group.regions) {
            out.push_back(region.start_coordinates[0]);
        }
        return out;
    }

    RegionSelectorConfig segment_forms_loudness()
    {
        RegionSelectorConfig config;
        config.measures = { RegionMeasure {} };
        config.window_size = 64;
        config.hop_size = 32;
        return config;
    }

    std::vector<double> segment_forms_channel(const Yantra::DataIO& answer)
    {
        return std::get<std::vector<double>>(answer.data.at(0));
    }

    TEST(SegmentFormsTest, ASegmentSelectorMeasuresTheSpanEachSegmentCoversAsTheGroupFormDoes)
    {
        const auto sound = segment_forms_sound();
        const auto segments = segment_forms_segments();

        const auto by_segments = Yantra::SegmentSelector(segment_forms_loudness()).apply_operation(SegmentIO { segments, sound });
        const auto by_regions = Yantra::RegionSelector(segment_forms_loudness()).apply_operation(RegionGroupIO { segment_forms_covered(segments), sound });

        EXPECT_EQ(segment_forms_starts(by_segments.data), segment_forms_starts(by_regions.data));
        EXPECT_EQ(segment_forms_starts(by_segments.data),
            (std::vector<uint64_t> { 200, 1000, 600, 800, 400, 1200 })) << "sections 1 to 6, quietest first";
        ASSERT_NE(by_segments.facets.get<Yantra::RegionSelection>(), nullptr);
    }

    TEST(SegmentFormsTest, EverySegmentKeepsItsOwnValuesAndCacheThroughEveryStage)
    {
        const auto sound = segment_forms_sound();
        auto segments = segment_forms_segments();
        const Facet<int> mark;
        for (size_t k = 0; k < segments.size(); ++k) {
            segments[k].set(mark, static_cast<int>(k));
            segments[k].mark_cached(std::vector<Kakshya::DataVariant> { Kakshya::DataVariant(std::vector<double> { static_cast<double>(k) }) });
        }
        GrainSorterConfig twice;
        twice.method = GrainOrder::REPEAT;

        const auto chosen = Yantra::SegmentSelector(segment_forms_loudness()).apply_operation(SegmentIO { segments, sound });
        const auto repeated = Yantra::Granular::SegmentGrainSorter(twice).apply_operation(chosen);

        ASSERT_EQ(repeated.data.size(), 12U);
        for (size_t i = 0; i < repeated.data.size(); ++i) {
            const auto& segment = repeated.data[i];
            const int* own = segment.get(mark);
            ASSERT_NE(own, nullptr) << "copy " << i;
            EXPECT_EQ(segment.covered().start_coordinates[0], (static_cast<uint64_t>(*own) + 1) * k_segment_forms_section);
            ASSERT_TRUE(segment.is_cached);
            const auto* held = segment.cache.get(Kakshya::variant_cache());
            ASSERT_NE(held, nullptr);
            EXPECT_DOUBLE_EQ(std::get<std::vector<double>>(held->front()).front(), static_cast<double>(*own));
        }
        EXPECT_EQ(repeated.get_container(), chosen.get_container());
    }

    TEST(SegmentFormsTest, ASegmentKeySorterReadsTheSegmentsOwnValuesNotItsSourceRegions)
    {
        const Facet<double> key;
        Region source = Region::time_span(0, 999);
        source.set(key, 100.0);
        Segments segments;
        for (const double value : { 3.0, 1.0, 2.0 }) {
            RegionSegment segment(source, std::vector<uint64_t> { static_cast<uint64_t>(value) * 100 }, std::vector<uint64_t> { 100 });
            segment.set(key, value);
            segments.push_back(segment);
        }
        Yantra::RegionKeySorterConfig config;
        config.keys = { Yantra::SortKey { .feature = key } };

        const auto sorted = Yantra::SegmentKeySorter(config).apply_operation(SegmentIO { segments });

        EXPECT_EQ(segment_forms_starts(sorted.data), (std::vector<uint64_t> { 100, 200, 300 }));
    }

    TEST(SegmentFormsTest, SegmentsAreOrderedByTheValueTheyOwnForAScatterQuantity)
    {
        const auto key = Yantra::Granular::own_value(Yantra::Granular::ScatterQuantity::SPACED);
        const Region source = Region::time_span(0, 999);
        Segments segments;
        for (const double value : { 0.3, 0.1, 0.2 }) {
            RegionSegment segment(source, std::vector<uint64_t> { static_cast<uint64_t>(value * 1000) }, std::vector<uint64_t> { 100 });
            segment.set(key, value);
            segments.push_back(segment);
        }
        Yantra::RegionKeySorterConfig config;
        config.keys = { Yantra::SortKey { .feature = key } };

        const auto sorted = Yantra::SegmentKeySorter(config).apply_operation(SegmentIO { segments });

        EXPECT_EQ(segment_forms_starts(sorted.data), (std::vector<uint64_t> { 100, 200, 300 }));
    }

    TEST(SegmentFormsTest, ASegmentWithoutTheKeyIsRefusedEvenWhenItsSourceRegionHasIt)
    {
        const Facet<double> key;
        Region source = Region::time_span(0, 999);
        source.set(key, 1.0);
        Yantra::RegionKeySorterConfig config;
        config.keys = { Yantra::SortKey { .feature = key } };
        Yantra::SegmentKeySorter sorter(config);

        EXPECT_THROW((void)sorter.apply_operation(SegmentIO { Segments { RegionSegment(source), RegionSegment(source) } }), std::runtime_error);
    }

    TEST(SegmentFormsTest, ASeededShuffleOfSegmentsTakesTheSameTurnsAsOfTheirRegions)
    {
        const auto sound = segment_forms_sound();
        const auto segments = segment_forms_segments();
        GrainSorterConfig shuffle;
        shuffle.method = GrainOrder::SHUFFLE;
        shuffle.seed = 41;

        const auto by_segments = Yantra::Granular::SegmentGrainSorter(shuffle).apply_operation(SegmentIO { segments, sound });
        const auto by_regions = Yantra::Granular::GrainSorter(shuffle).apply_operation(RegionGroupIO { segment_forms_covered(segments), sound });

        EXPECT_EQ(segment_forms_starts(by_segments.data), segment_forms_starts(by_regions.data));
    }

    TEST(SegmentFormsTest, SegmentsSoundExactlyAsTheRegionsTheyCover)
    {
        const auto sound = segment_forms_sound();
        const auto segments = segment_forms_segments();
        Yantra::Granular::ScatterTransformerConfig spaced;
        spaced.shape = { 1.0 };
        Yantra::Granular::ScatterStep step;
        step.quantity = Yantra::Granular::ScatterQuantity::SPACED;
        step.values = { 0.15 };
        spaced.steps = { step };

        const auto scattered_segments = Yantra::Granular::SegmentScatterTransformer(spaced).apply_operation(SegmentIO { segments, sound });
        const auto scattered_regions = Yantra::Granular::ScatterTransformer(spaced).apply_operation(RegionGroupIO { segment_forms_covered(segments), sound });
        const auto moved_segments = Yantra::Granular::SegmentContourTransformer({}).apply_operation(SegmentIO { segments, sound });
        const auto moved_regions = Yantra::Granular::ContourTransformer({}).apply_operation(RegionGroupIO { segment_forms_covered(segments), sound });

        EXPECT_EQ(segment_forms_channel(scattered_segments), segment_forms_channel(scattered_regions));
        EXPECT_EQ(segment_forms_channel(moved_segments), segment_forms_channel(moved_regions));
        EXPECT_DOUBLE_EQ(segment_forms_channel(scattered_segments).front(), 0.1) << "the first grain is section 1, not the offset read as a position";
    }

    TEST(SegmentFormsTest, CuttingIntoSegmentsGivesSpansOfOneRegionOverTheWholeSoundWhereTheGroupFormGivesRegions)
    {
        const auto sound = segment_forms_sound();
        Yantra::FeatureExtractorConfig windows;
        windows.method = Yantra::ExtractionMethod::OVERLAPPING_WINDOWS;
        windows.window_size = 400;
        windows.hop_size = 400;
        windows.overlap = 0.0;

        const auto segments = Yantra::ContainerSegmentFeatureExtractor(windows).apply_operation(Yantra::ContainerIO { sound });
        const auto regions = Yantra::ContainerGroupFeatureExtractor(windows).apply_operation(Yantra::ContainerIO { sound });

        ASSERT_EQ(segments.data.size(), regions.data.regions.size());
        ASSERT_FALSE(segments.data.empty());
        for (size_t i = 0; i < segments.data.size(); ++i) {
            EXPECT_EQ(segments.data[i].covered(), regions.data.regions[i]);
            EXPECT_EQ(segments.data[i].source_region, segments.data.front().source_region) << "one source region for every segment";
            EXPECT_TRUE(segments.data[i].lies_inside());
        }
        EXPECT_EQ(segments.data.front().source_region.start_coordinates[0], 0U);
        EXPECT_EQ(segments.data.front().source_region.end_coordinates[0], k_segment_forms_sections * k_segment_forms_section - 1);
        EXPECT_EQ(segments.get_container(), regions.get_container());
    }

    std::vector<double> segment_forms_heard(const std::shared_ptr<Kakshya::DynamicSoundStream>& stream)
    {
        std::vector<double> out(Yantra::Common::frames_in(*stream));
        stream->get_channel_frames(std::span<double>(out), 0, 0);
        return out;
    }

    TEST(SegmentFormsTest, SegmentGrainsFromASoundAndFromSegmentsMatchTheGroupWayIn)
    {
        const auto sound = segment_forms_sound();
        const auto segments = segment_forms_segments();

        const auto cut_into_segments = Yantra::Granular::SegmentGrains(sound).windows(400, 400).select(segment_forms_loudness()).joined().to_stream();
        const auto cut_into_regions = Yantra::Granular::Grains(sound).windows(400, 400).select(segment_forms_loudness()).joined().to_stream();
        const auto given_segments = Yantra::Granular::SegmentGrains(SegmentIO { segments, sound }).select(segment_forms_loudness()).joined().to_stream();
        const auto given_regions = Yantra::Granular::Grains(RegionGroupIO { segment_forms_covered(segments), sound }).select(segment_forms_loudness()).joined().to_stream();
        const auto found = Yantra::Granular::SegmentGrains(sound).windows(400, 400).found();

        EXPECT_EQ(segment_forms_heard(cut_into_segments), segment_forms_heard(cut_into_regions));
        EXPECT_EQ(segment_forms_heard(given_segments), segment_forms_heard(given_regions));
        EXPECT_EQ(segment_forms_heard(given_segments).size(), 6 * k_segment_forms_section);
        EXPECT_EQ(found.data.size(), 4U);
    }

}
}
