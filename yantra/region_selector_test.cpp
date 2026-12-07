#include "MayaFlux/Yantra/Sorters/RegionSelector.hpp"
#include "MayaFlux/Kakshya/SignalSourceContainer.hpp"
#include "../support/audio_container.hpp"

#include <gtest/gtest.h>
#include "../support/test_metadata.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::MeasuredBy;
    using Yantra::RegionMeasure;
    using Yantra::RegionSelection;
    using Yantra::RegionSelector;
    using Yantra::RegionSelectorConfig;
    using Yantra::SelectionMethod;
    using Yantra::SortingDirection;
    using Group = Yantra::Datum<Kakshya::RegionGroup>;

    constexpr size_t k_piece = 2048;
    constexpr size_t k_stride = 4096;

    /** A tone of each amplitude over [i * k_stride, i * k_stride + k_piece), silence between. */
    std::vector<double> pieces_of(const std::vector<double>& amplitudes)
    {
        std::vector<double> data(amplitudes.size() * k_stride, 0.0);
        for (size_t i = 0; i < amplitudes.size(); ++i) {
            for (size_t s = 0; s < k_piece; ++s) {
                data[i * k_stride + s] = amplitudes[i] * std::sin(2.0 * std::numbers::pi * static_cast<double>(s) / 64.0);
            }
        }
        return data;
    }

    Kakshya::RegionGroup regions_of(size_t count)
    {
        Kakshya::RegionGroup group("pieces");
        for (size_t i = 0; i < count; ++i) {
            group.add_region(Kakshya::Region::audio_span(i * k_stride, i * k_stride + k_piece - 1, 0, 0));
        }
        return group;
    }

    RegionSelectorConfig selecting(SelectionMethod method, RegionMeasure measure = {})
    {
        RegionSelectorConfig config;
        config.method = method;
        config.measures = { measure };
        return config;
    }

    /** Index of each answered region among the pieces, from its start. */
    std::vector<size_t> picked(const Group& answer)
    {
        std::vector<size_t> out;
        for (const auto& region : answer.data.regions) {
            out.push_back(region.start_coordinates[0] / k_stride);
        }
        return out;
    }

    const std::vector<double> k_amplitudes { 0.45, 0.1, 0.8, 0.25, 0.6 };

    TEST(RegionSelectorMeasureTest, AValueFollowsTheSamplesItsRegionCovers)
    {
        const auto container = make_audio_container(pieces_of(k_amplitudes));
        const auto values = RegionSelector::measure(regions_of(k_amplitudes.size()), container, selecting(SelectionMethod::ORDER));

        ASSERT_EQ(values.rows(), 5);
        ASSERT_EQ(values.cols(), 1);
        const double ratio = values(0, 0) / k_amplitudes[0];
        EXPECT_GT(ratio, 0.0);
        for (Eigen::Index r = 0; r < values.rows(); ++r) {
            EXPECT_NEAR(values(r, 0) / k_amplitudes[static_cast<size_t>(r)], ratio, 1e-9) << "region " << r;
        }
    }

    TEST(RegionSelectorOrderTest, AscendingAndDescendingFollowTheMeasure)
    {
        const auto container = make_audio_container(pieces_of(k_amplitudes));
        const Group input { regions_of(k_amplitudes.size()), container };

        const auto up = RegionSelector(selecting(SelectionMethod::ORDER)).apply_operation(input);
        EXPECT_EQ(picked(up), (std::vector<size_t> { 1, 3, 0, 4, 2 }));
        const auto* record = up.facets.get<RegionSelection>();
        ASSERT_NE(record, nullptr);
        ASSERT_EQ(record->score.size(), 5U);
        EXPECT_TRUE(std::ranges::is_sorted(record->score));

        RegionMeasure falling;
        falling.direction = SortingDirection::DESCENDING;
        const auto down = RegionSelector(selecting(SelectionMethod::ORDER, falling)).apply_operation(input);
        EXPECT_EQ(picked(down), (std::vector<size_t> { 2, 4, 0, 3, 1 }));
        EXPECT_EQ(down.get_container(), input.get_container()) << "the answer still lies in the same container";
    }

    TEST(RegionSelectorWithinTest, KeepsExactlyTheRegionsInsideTheRangeInTheirOrder)
    {
        const auto container = make_audio_container(pieces_of(k_amplitudes));
        const auto group = regions_of(k_amplitudes.size());
        const auto values = RegionSelector::measure(group, container, selecting(SelectionMethod::WITHIN));

        RegionMeasure bounded;
        bounded.low = values(3, 0);
        bounded.high = values(4, 0);
        const auto kept = RegionSelector(selecting(SelectionMethod::WITHIN, bounded)).apply_operation(Group { group, container });

        EXPECT_EQ(picked(kept), (std::vector<size_t> { 0, 3, 4 })) << "both ends are inside";
        EXPECT_TRUE(kept.facets.get<RegionSelection>()->score.empty());
    }

    TEST(RegionSelectorNearestTest, TheRegionAtTheTargetComesFirstAtNoDistance)
    {
        const auto container = make_audio_container(pieces_of(k_amplitudes));
        const auto group = regions_of(k_amplitudes.size());
        const auto values = RegionSelector::measure(group, container, selecting(SelectionMethod::NEAREST));

        RegionMeasure aimed;
        aimed.target = values(3, 0);
        const auto ranked = RegionSelector(selecting(SelectionMethod::NEAREST, aimed)).apply_operation(Group { group, container });

        EXPECT_EQ(picked(ranked), (std::vector<size_t> { 3, 1, 0, 4, 2 }));
        const auto* record = ranked.facets.get<RegionSelection>();
        ASSERT_EQ(record->score.size(), 5U);
        EXPECT_DOUBLE_EQ(record->score.front(), 0.0);
        EXPECT_TRUE(std::ranges::is_sorted(record->score));
    }

    TEST(RegionSelectorClusterTest, AlikeRegionsAreGatheredAndNumberedByFirstAppearance)
    {
        const std::vector<double> amplitudes { 0.8, 0.1, 0.82, 0.12, 0.79, 0.11 };
        const auto container = make_audio_container(pieces_of(amplitudes));
        auto config = selecting(SelectionMethod::CLUSTER);
        config.clusters = 2;

        const auto gathered = RegionSelector(config).apply_operation(Group { regions_of(amplitudes.size()), container });

        EXPECT_EQ(picked(gathered), (std::vector<size_t> { 0, 2, 4, 1, 3, 5 }));
        EXPECT_EQ(gathered.facets.get<RegionSelection>()->cluster, (std::vector<uint32_t> { 0, 0, 0, 1, 1, 1 }));
    }

    TEST(RegionSelectorChannelTest, TheChosenChannelOfAnInterleavedContainerIsTheOneMeasured)
    {
        const auto flat = pieces_of({ 0.5, 0.5, 0.5, 0.5, 0.5 });
        const auto varied = pieces_of(k_amplitudes);
        const auto container = make_audio_container(std::vector<std::vector<double>> { flat, varied }, 48000,
            Kakshya::OrganizationStrategy::INTERLEAVED);
        auto config = selecting(SelectionMethod::ORDER);
        config.channel = 1;

        const auto up = RegionSelector(config).apply_operation(Group { regions_of(k_amplitudes.size()), container });

        EXPECT_EQ(picked(up), (std::vector<size_t> { 1, 3, 0, 4, 2 }));
    }

    TEST(RegionSelectorEdgeTest, AnEmptyGroupAnswersEmptyWithItsRecord)
    {
        const auto container = make_audio_container(pieces_of(k_amplitudes));
        const auto answer = RegionSelector(selecting(SelectionMethod::ORDER)).apply_operation(Group { Kakshya::RegionGroup("none"), container });

        EXPECT_TRUE(answer.data.regions.empty());
        EXPECT_NE(answer.facets.get<RegionSelection>(), nullptr);
    }

    TEST(RegionSelectorEdgeTest, ARegionWithNoPlaceIsLastInAnOrderAndNeverWithin)
    {
        const auto container = make_audio_container(pieces_of(k_amplitudes));
        auto group = regions_of(3);
        group.add_region(Kakshya::Region {});

        const auto ordered = RegionSelector(selecting(SelectionMethod::ORDER)).apply_operation(Group { group, container });
        ASSERT_EQ(ordered.data.regions.size(), 4U);
        EXPECT_TRUE(ordered.data.regions.back().start_coordinates.empty());

        const auto kept = RegionSelector(selecting(SelectionMethod::WITHIN)).apply_operation(Group { group, container });
        EXPECT_EQ(kept.data.regions.size(), 3U);
    }

    TEST(RegionSelectorEdgeTest, RegionsWithoutTheirContainerAreRefused)
    {
        RegionSelector selector(selecting(SelectionMethod::ORDER));
        EXPECT_THROW(static_cast<void>(selector.apply_operation(Group { regions_of(2) })), std::runtime_error);
    }

    TEST(RegionSelectorConfigTest, SettingsThatCannotMeasureAreRefused)
    {
        RegionSelectorConfig none;
        none.measures.clear();
        EXPECT_THROW(RegionSelector { none }, std::invalid_argument);

        RegionMeasure weightless;
        weightless.weight = 0.0;
        EXPECT_THROW(RegionSelector { selecting(SelectionMethod::ORDER, weightless) }, std::invalid_argument);

        auto hopless = selecting(SelectionMethod::ORDER);
        hopless.hop_size = 0;
        EXPECT_THROW(RegionSelector { hopless }, std::invalid_argument);

        RegionMeasure spectral;
        spectral.by = MeasuredBy::SPECTRAL;
        auto uneven = selecting(SelectionMethod::ORDER, spectral);
        uneven.window_size = 1000;
        EXPECT_THROW(RegionSelector { uneven }, std::invalid_argument);
        uneven.window_size = 1024;
        EXPECT_NO_THROW(RegionSelector { uneven });
    }

}
}
