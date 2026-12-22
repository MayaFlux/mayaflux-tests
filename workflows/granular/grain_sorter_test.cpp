#include "MayaFlux/Yantra/OperationSpec/OperationRegistry.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/GrainSorter.hpp"
#include "../../support/audio_container.hpp"

#include <gtest/gtest.h>
#include "../../support/test_metadata.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::RegionSelectionPattern;
    using Yantra::EnergyMethod;
    using Yantra::MeasuredBy;
    using Yantra::RegionMeasure;
    using Yantra::Granular::GrainOrder;
    using Yantra::Granular::GrainSequence;
    using Yantra::Granular::GrainSorter;
    using Yantra::Granular::GrainSorterConfig;
    using Grains = Yantra::Datum<Kakshya::RegionGroup>;

    constexpr size_t k_grain = 4096;

    /** One grain per entry, each a tone of that period and amplitude, laid end to end. */
    std::vector<double> grain_sound(const std::vector<std::pair<double, double>>& periods_and_levels)
    {
        std::vector<double> data;
        for (const auto& [period, amplitude] : periods_and_levels) {
            for (size_t i = 0; i < k_grain; ++i) {
                data.push_back(amplitude * std::sin(2.0 * std::numbers::pi * static_cast<double>(i) / period));
            }
        }
        return data;
    }

    /** Grains over the given indices of k_grain long stretches, in that order. */
    Kakshya::RegionGroup grain_group(const std::vector<size_t>& indices)
    {
        Kakshya::RegionGroup group("grains");
        for (const size_t index : indices) {
            group.add_region(Kakshya::Region::audio_span(index * k_grain, (index + 1) * k_grain - 1, 0, 0));
        }
        return group;
    }

    std::vector<size_t> taken_of(const Grains& answer)
    {
        const auto* record = answer.facets.get<GrainSequence>();
        return record ? record->taken : std::vector<size_t> {};
    }

    /** The stretch index each answer grain starts at. */
    std::vector<size_t> starts_of(const Grains& answer)
    {
        std::vector<size_t> out;
        for (const auto& region : answer.data.regions) {
            out.push_back(static_cast<size_t>(region.start_coordinates[0] / k_grain));
        }
        return out;
    }

    GrainSorterConfig ordered(GrainOrder order)
    {
        GrainSorterConfig config;
        config.method = order;
        return config;
    }

    /** Makes a grain connect to the grains over these stretch indices. */
    void connect_to(Kakshya::Region& region, const std::vector<size_t>& indices)
    {
        std::vector<std::pair<uint64_t, uint64_t>> stretches;
        for (const size_t index : indices) {
            stretches.emplace_back(index * k_grain, (index + 1) * k_grain - 1);
        }
        region.set(Yantra::connected_to(), std::move(stretches));
    }

    const RegionMeasure k_crossings { .by = MeasuredBy::ENERGY, .energy = EnergyMethod::ZERO_CROSSING };
    const RegionMeasure k_level {};

    TEST(GrainSorterWalkTest, PatternsDrawAsTheSequencerDoesAndTheRecordMatchesTheGrains)
    {
        const auto group = grain_group({ 0, 1, 2 });
        auto sequential = ordered(GrainOrder::WALK);
        sequential.pattern = RegionSelectionPattern::SEQUENTIAL;
        sequential.count = 7;
        auto round = sequential;
        round.pattern = RegionSelectionPattern::ROUND_ROBIN;
        round.count = 5;

        const auto ended = GrainSorter(sequential).apply_operation(Grains { group });
        const auto wrapped = GrainSorter(round).apply_operation(Grains { group });

        EXPECT_EQ(taken_of(ended), (std::vector<size_t> { 0, 1, 2 })) << "a sequential walk ends after the last grain";
        EXPECT_EQ(taken_of(wrapped), (std::vector<size_t> { 0, 1, 2, 0, 1 }));
        EXPECT_EQ(starts_of(wrapped), taken_of(wrapped));
    }

    TEST(GrainSorterWalkTest, ASeedRepeatsARandomWalk)
    {
        const auto group = grain_group({ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 });
        auto random = ordered(GrainOrder::WALK);
        random.count = 30;
        random.seed = 5;
        auto other = random;
        other.seed = 6;

        const auto first = taken_of(GrainSorter(random).apply_operation(Grains { group }));
        const auto again = taken_of(GrainSorter(random).apply_operation(Grains { group }));
        const auto elsewhere = taken_of(GrainSorter(other).apply_operation(Grains { group }));

        ASSERT_EQ(first.size(), 30U);
        EXPECT_EQ(first, again);
        EXPECT_NE(first, elsewhere);
    }

    TEST(GrainSorterWalkTest, AWeightedWalkFavoursTheGrainsTheMeasuresScoreHighest)
    {
        const auto source = grain_sound({ { 64.0, 0.1 }, { 64.0, 0.1 }, { 64.0, 0.8 } });
        auto weighted = ordered(GrainOrder::WALK);
        weighted.pattern = RegionSelectionPattern::WEIGHTED;
        weighted.measures = { k_level };
        weighted.count = 200;
        auto against = weighted;
        against.measures.front().direction = Yantra::SortingDirection::DESCENDING;

        const auto loud = taken_of(GrainSorter(weighted).apply_operation(Grains { grain_group({ 0, 1, 2 }), make_audio_container(source) }));
        const auto quiet = taken_of(GrainSorter(against).apply_operation(Grains { grain_group({ 0, 1, 2 }), make_audio_container(source) }));

        EXPECT_GT(std::ranges::count(loud, size_t { 2 }), 120);
        EXPECT_LT(std::ranges::count(quiet, size_t { 2 }), 40);
    }

    TEST(GrainSorterShuffleTest, EveryGrainComesOnceInASeededOrder)
    {
        const auto group = grain_group({ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 });
        auto shuffle = ordered(GrainOrder::SHUFFLE);
        shuffle.seed = 3;
        auto other = shuffle;
        other.seed = 4;

        const auto taken = taken_of(GrainSorter(shuffle).apply_operation(Grains { group }));

        auto sorted = taken;
        std::ranges::sort(sorted);
        EXPECT_EQ(sorted, (std::vector<size_t> { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }));
        EXPECT_EQ(taken, taken_of(GrainSorter(shuffle).apply_operation(Grains { group })));
        EXPECT_NE(taken, taken_of(GrainSorter(other).apply_operation(Grains { group })));
        EXPECT_NE(taken, sorted);
    }

    TEST(GrainSorterLikenessTest, EachNextGrainIsTheNearestNotYetTaken)
    {
        const auto source = grain_sound({ { 64.0, 0.4 }, { 16.0, 0.4 }, { 60.0, 0.4 }, { 18.0, 0.4 } });
        auto path = ordered(GrainOrder::LIKENESS);
        path.measures = { k_crossings };

        const auto answer = GrainSorter(path).apply_operation(Grains { grain_group({ 0, 1, 2, 3 }), make_audio_container(source) });

        EXPECT_EQ(taken_of(answer), (std::vector<size_t> { 0, 2, 3, 1 }));
    }

    TEST(GrainSorterLikenessTest, RevisitingNeverTakesTheSameGrainTwiceInARow)
    {
        const auto source = grain_sound({ { 64.0, 0.4 }, { 16.0, 0.4 }, { 60.0, 0.4 } });
        auto path = ordered(GrainOrder::LIKENESS);
        path.measures = { k_crossings };
        path.revisit = true;
        path.count = 6;

        const auto taken = taken_of(GrainSorter(path).apply_operation(Grains { grain_group({ 0, 1, 2 }), make_audio_container(source) }));

        ASSERT_EQ(taken.size(), 6U);
        EXPECT_EQ(taken, (std::vector<size_t> { 0, 2, 0, 2, 0, 2 })) << "the two alike grains alternate and the odd one is never reached";
    }

    TEST(GrainSorterFollowTest, TheSoundIsRebuiltFromTheGrainsThatMeasureNearestEachStretch)
    {
        const auto source = grain_sound({ { 64.0, 0.4 }, { 16.0, 0.4 } });
        auto follow = ordered(GrainOrder::FOLLOW);
        follow.measures = { k_crossings };

        const auto answer = GrainSorter(follow).apply_operation(Grains { grain_group({ 1, 0 }), make_audio_container(source) });

        EXPECT_EQ(taken_of(answer), (std::vector<size_t> { 1, 0 })) << "the stretch of period 64 first, then period 16";
    }

    TEST(GrainSorterInterleaveTest, ClustersAreTakenInTurnAndAreNeeded)
    {
        Grains input { grain_group({ 0, 1, 2, 3, 4 }) };
        Yantra::RegionSelection selection;
        selection.cluster = { 0, 0, 1, 1, 2 };
        input.facets.set(selection);

        EXPECT_EQ(taken_of(GrainSorter(ordered(GrainOrder::INTERLEAVE)).apply_operation(input)), (std::vector<size_t> { 0, 2, 4, 1, 3 }));
        EXPECT_THROW(static_cast<void>(GrainSorter(ordered(GrainOrder::INTERLEAVE)).apply_operation(Grains { grain_group({ 0, 1 }) })),
            std::runtime_error);
    }

    TEST(GrainSorterRepeatTest, EachGrainRepeatsOrAsOftenAsItScores)
    {
        auto plain = ordered(GrainOrder::REPEAT);
        plain.repeats = 3;
        EXPECT_EQ(taken_of(GrainSorter(plain).apply_operation(Grains { grain_group({ 0, 1 }) })),
            (std::vector<size_t> { 0, 0, 0, 1, 1, 1 }));

        const auto source = grain_sound({ { 64.0, 0.1 }, { 64.0, 0.8 } });
        auto scored = plain;
        scored.repeats = 4;
        scored.measures = { k_level };
        EXPECT_EQ(taken_of(GrainSorter(scored).apply_operation(Grains { grain_group({ 0, 1 }), make_audio_container(source) })),
            (std::vector<size_t> { 0, 1, 1, 1, 1 }));
    }

    TEST(GrainSorterMirrorTest, TheTurnIsNotRepeated)
    {
        EXPECT_EQ(taken_of(GrainSorter(ordered(GrainOrder::MIRROR)).apply_operation(Grains { grain_group({ 0, 1, 2, 3 }) })),
            (std::vector<size_t> { 0, 1, 2, 3, 2, 1, 0 }));
        EXPECT_EQ(taken_of(GrainSorter(ordered(GrainOrder::MIRROR)).apply_operation(Grains { grain_group({ 0 }) })),
            (std::vector<size_t> { 0 }));
    }

    TEST(GrainSorterThinTest, AStrideThenAKeepThinTheGrains)
    {
        const auto group = grain_group({ 0, 1, 2, 3, 4 });
        auto every_other = ordered(GrainOrder::THIN);
        auto none = every_other;
        none.keep = 0.0;
        auto half = every_other;
        half.stride = 1;
        half.keep = 0.5;
        half.seed = 9;

        EXPECT_EQ(taken_of(GrainSorter(every_other).apply_operation(Grains { group })), (std::vector<size_t> { 0, 2, 4 }));
        EXPECT_TRUE(GrainSorter(none).apply_operation(Grains { group }).data.regions.empty());
        EXPECT_EQ(taken_of(GrainSorter(half).apply_operation(Grains { group })), taken_of(GrainSorter(half).apply_operation(Grains { group })));
    }

    TEST(GrainSorterEdgeTest, AnEmptyGroupGivesAnEmptySequence)
    {
        for (const auto order : { GrainOrder::WALK, GrainOrder::MIRROR, GrainOrder::REPEAT, GrainOrder::THIN }) {
            const auto answer = GrainSorter(ordered(order)).apply_operation(Grains { Kakshya::RegionGroup("empty") });
            EXPECT_TRUE(answer.data.regions.empty());
            EXPECT_TRUE(taken_of(answer).empty());
        }
    }

    TEST(GrainSorterEdgeTest, MeasuresWithoutTheirContainerAreSaid)
    {
        auto path = ordered(GrainOrder::LIKENESS);
        path.measures = { k_crossings };

        EXPECT_THROW(static_cast<void>(GrainSorter(path).apply_operation(Grains { grain_group({ 0, 1 }) })), std::runtime_error);
    }

    TEST(GrainSorterEdgeTest, SettingsThatCannotOrderAreRefused)
    {
        auto strideless = ordered(GrainOrder::THIN);
        strideless.stride = 0;
        EXPECT_THROW(GrainSorter { strideless }, std::invalid_argument);

        auto overkept = ordered(GrainOrder::THIN);
        overkept.keep = 1.5;
        EXPECT_THROW(GrainSorter { overkept }, std::invalid_argument);

        auto all = ordered(GrainOrder::WALK);
        all.pattern = RegionSelectionPattern::ALL;
        EXPECT_THROW(GrainSorter { all }, std::invalid_argument);

        auto unmeasured = ordered(GrainOrder::LIKENESS);
        EXPECT_THROW(GrainSorter { unmeasured }, std::invalid_argument);

        auto weighted = ordered(GrainOrder::WALK);
        weighted.pattern = RegionSelectionPattern::WEIGHTED;
        EXPECT_THROW(GrainSorter { weighted }, std::invalid_argument);

        auto hopless = ordered(GrainOrder::WALK);
        hopless.hop_size = 0;
        EXPECT_THROW(GrainSorter { hopless }, std::invalid_argument);
    }

    TEST(GrainSorterRegistryTest, OnceAddedAGrammarResolvesItByItsOrder)
    {
        auto registry = Yantra::make_default_registry();
        const Yantra::ComputationSignature mirror(GrainOrder::MIRROR);
        EXPECT_TRUE(registry.resolve(mirror).empty());

        registry.add<GrainSorter>();
        const auto found = registry.resolve(mirror);

        ASSERT_EQ(found.size(), 1U);
        const auto sorter = std::any_cast<std::shared_ptr<GrainSorter>>(found.front().instance);
        EXPECT_EQ(taken_of(sorter->apply_operation(Grains { grain_group({ 0, 1, 2 }) })), (std::vector<size_t> { 0, 1, 2, 1, 0 }));
    }

    TEST(GrainSorterLinkedTest, TheOrderWalksAlongTheConnectionsFromTheFirstGrain)
    {
        auto group = grain_group({ 0, 1, 2, 3 });
        connect_to(group.regions[0], { 1 });
        connect_to(group.regions[1], { 2 });
        connect_to(group.regions[2], { 3 });

        const auto answer = GrainSorter(ordered(GrainOrder::LINKED)).apply_operation(Grains { group });

        EXPECT_EQ(taken_of(answer), (std::vector<size_t> { 0, 1, 2, 3 }));
        EXPECT_EQ(starts_of(answer), (std::vector<size_t> { 0, 1, 2, 3 }));
    }

    TEST(GrainSorterLinkedTest, AGrainThatConnectsToNoneEndsTheOrderAndACountCapsIt)
    {
        auto group = grain_group({ 0, 1, 2 });
        connect_to(group.regions[0], { 1 });
        EXPECT_EQ(taken_of(GrainSorter(ordered(GrainOrder::LINKED)).apply_operation(Grains { group })), (std::vector<size_t> { 0, 1 }))
            << "the second grain connects to none";

        auto cycle = grain_group({ 0, 1 });
        connect_to(cycle.regions[0], { 1 });
        connect_to(cycle.regions[1], { 0 });
        auto five = ordered(GrainOrder::LINKED);
        five.count = 5;
        EXPECT_EQ(taken_of(GrainSorter(five).apply_operation(Grains { cycle })), (std::vector<size_t> { 0, 1, 0, 1, 0 }));
        EXPECT_EQ(taken_of(GrainSorter(ordered(GrainOrder::LINKED)).apply_operation(Grains { cycle })), (std::vector<size_t> { 0, 1 }))
            << "a count of 0 is as many as the group holds";
    }

    TEST(GrainSorterLinkedTest, AGrainWithNoConnectionsAloneIsTheWholeOrderAndAnEmptyGroupIsEmpty)
    {
        EXPECT_EQ(taken_of(GrainSorter(ordered(GrainOrder::LINKED)).apply_operation(Grains { grain_group({ 0, 1, 2 }) })), (std::vector<size_t> { 0 }));
        EXPECT_TRUE(GrainSorter(ordered(GrainOrder::LINKED)).apply_operation(Grains { grain_group({}) }).data.regions.empty());
    }

    TEST(GrainSorterLinkedTest, AStretchNoGrainCoversIsIgnoredAndOneCoveredTwiceIsConnectedToBoth)
    {
        auto group = grain_group({ 0, 1, 1 });
        connect_to(group.regions[0], { 7 });
        EXPECT_EQ(taken_of(GrainSorter(ordered(GrainOrder::LINKED)).apply_operation(Grains { group })), (std::vector<size_t> { 0 }));

        connect_to(group.regions[0], { 1 });
        std::set<size_t> reached;
        for (uint64_t seed = 0; seed < 40; ++seed) {
            auto config = ordered(GrainOrder::LINKED);
            config.seed = seed;
            config.count = 2;
            reached.insert(taken_of(GrainSorter(config).apply_operation(Grains { group })).at(1));
        }
        EXPECT_EQ(reached, (std::set<size_t> { 1, 2 })) << "both grains over that stretch are drawn from";
    }

    TEST(GrainSorterLinkedTest, ASeedRepeatsTheWalkAndAnotherChangesIt)
    {
        auto group = grain_group({ 0, 1, 2, 3, 4 });
        for (size_t from = 0; from < 5; ++from) {
            connect_to(group.regions[from], { 0, 1, 2, 3, 4 });
        }
        auto config = ordered(GrainOrder::LINKED);
        config.count = 12;
        config.seed = 3;
        const auto first = taken_of(GrainSorter(config).apply_operation(Grains { group }));
        EXPECT_EQ(first, taken_of(GrainSorter(config).apply_operation(Grains { group })));
        EXPECT_EQ(first.size(), 12U);
        config.seed = 4;
        EXPECT_NE(first, taken_of(GrainSorter(config).apply_operation(Grains { group })));
    }

    TEST(GrainSorterLinkedTest, SegmentsWalkAlongTheirOwnConnectionsAndNotTheirSourceRegions)
    {
        using Segments = std::vector<Kakshya::RegionSegment>;
        Kakshya::Region source = Kakshya::Region::audio_span(0, 3 * k_grain - 1, 0, 0);
        connect_to(source, { 2 });
        Segments segments;
        for (uint64_t k = 0; k < 3; ++k) {
            segments.emplace_back(source, std::vector<uint64_t> { k * k_grain }, std::vector<uint64_t> { k_grain });
        }
        segments[0].set(Yantra::connected_to(), std::vector<std::pair<uint64_t, uint64_t>> { { k_grain, 2 * k_grain - 1 } });

        const auto answer = Yantra::Granular::SegmentGrainSorter(ordered(GrainOrder::LINKED)).apply_operation(Yantra::Datum<Segments> { segments });

        const auto* record = answer.facets.get<GrainSequence>();
        ASSERT_NE(record, nullptr);
        EXPECT_EQ(record->taken, (std::vector<size_t> { 0, 1 }));
    }

    TEST(GrainConnectionsTest, ARegionConnectsToEveryRegionCoveringAStretchItKeepsInTheOrderItKeepsThem)
    {
        auto group = grain_group({ 0, 1, 2, 1 });
        connect_to(group.regions[0], { 2, 1, 5 });
        connect_to(group.regions[3], { 3 });
        group.regions.push_back(Kakshya::Region {});

        const auto found = Yantra::grain_connections(std::span<const Kakshya::Region>(group.regions));

        ASSERT_EQ(found.size(), 5U);
        EXPECT_EQ(found[0], (std::vector<size_t> { 2, 1, 3 }));
        EXPECT_TRUE(found[1].empty());
        EXPECT_TRUE(found[3].empty()) << "no grain covers the stretch it keeps";
        EXPECT_TRUE(found[4].empty()) << "a region with no frames connects to nothing";
    }

    TEST(GrainConnectionsTest, AGrainMayConnectToItselfAndNoRegionsGiveNothing)
    {
        auto group = grain_group({ 0 });
        connect_to(group.regions[0], { 0 });
        EXPECT_EQ(Yantra::grain_connections(std::span<const Kakshya::Region>(group.regions)).front(), (std::vector<size_t> { 0 }));
        EXPECT_TRUE(Yantra::grain_connections(std::span<const Kakshya::Region> {}).empty());
    }

}
}
