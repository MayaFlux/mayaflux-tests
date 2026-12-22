#include "MayaFlux/Yantra/Workflows/Granular/GrainSorter.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/ScatterTransformer.hpp"
#include "../../support/audio_container.hpp"

#include <gtest/gtest.h>
#include "../../support/test_metadata.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::RegionMeasure;
    using Yantra::Granular::GrainScatter;
    using Yantra::Granular::ScatterField;
    using Yantra::Granular::ScatterMap;
    using Yantra::Granular::ScatterQuantity;
    using Yantra::Granular::ScatterStep;
    using Yantra::Granular::ScatterTransformer;
    using Yantra::Granular::ScatterTransformerConfig;
    using Yantra::Granular::SegmentScatterTransformer;
    using Yantra::Granular::own_value;
    using Yantra::connected_to;
    using Grains = Yantra::Datum<Kakshya::RegionGroup>;
    using ScatterSegments = std::vector<Kakshya::RegionSegment>;
    using SegmentGrains = Yantra::Datum<ScatterSegments>;

    constexpr uint32_t k_scatter_rate = 1000;
    constexpr size_t k_scatter_grain = 8;

    /** Grain k of the sound holds the value k + 1 throughout, so a sum names its grains. */
    std::vector<double> scatter_levels_sound(size_t grains)
    {
        std::vector<double> data;
        for (size_t g = 0; g < grains; ++g) {
            data.insert(data.end(), k_scatter_grain, static_cast<double>(g + 1));
        }
        return data;
    }

    Kakshya::RegionGroup scatter_group(const std::vector<size_t>& indices, size_t length = k_scatter_grain)
    {
        Kakshya::RegionGroup group("grains");
        for (const size_t index : indices) {
            group.add_region(Kakshya::Region::audio_span(index * length, (index + 1) * length - 1, 0, 0));
        }
        return group;
    }

    Grains scatter_grains(const std::vector<size_t>& indices, size_t grains = 4)
    {
        return Grains { scatter_group(indices), make_audio_container(scatter_levels_sound(grains), k_scatter_rate) };
    }

    SegmentGrains scatter_segments(const std::vector<size_t>& indices, size_t grains = 4)
    {
        const auto source = Kakshya::Region::audio_span(0, grains * k_scatter_grain - 1, 0, 0);
        ScatterSegments out;
        for (const size_t index : indices) {
            out.emplace_back(source, std::vector<uint64_t> { index * k_scatter_grain }, std::vector<uint64_t> { k_scatter_grain });
        }
        return SegmentGrains { std::move(out), make_audio_container(scatter_levels_sound(grains), k_scatter_rate) };
    }

    ScatterTransformerConfig scatter_plain(std::vector<ScatterStep> steps)
    {
        ScatterTransformerConfig config;
        config.shape = {};
        config.steps = std::move(steps);
        return config;
    }

    ScatterStep scatter_turns(ScatterQuantity quantity, std::vector<double> values)
    {
        ScatterStep step;
        step.quantity = quantity;
        step.values = std::move(values);
        return step;
    }

    std::vector<std::pair<uint64_t, uint64_t>> scatter_stretches(const std::vector<size_t>& indices)
    {
        std::vector<std::pair<uint64_t, uint64_t>> out;
        for (const size_t index : indices) {
            out.emplace_back(index * k_scatter_grain, (index + 1) * k_scatter_grain - 1);
        }
        return out;
    }

    ScatterTransformerConfig scatter_fixed_hop()
    {
        return scatter_plain({ scatter_turns(ScatterQuantity::SPACED, { 0.004 }) });
    }

    ScatterStep scatter_linear(ScatterQuantity quantity, ScatterField field, double low, double high)
    {
        ScatterStep step;
        step.quantity = quantity;
        step.field = field;
        step.map = ScatterMap::LINEAR;
        step.low = low;
        step.high = high;
        return step;
    }

    std::vector<double> scatter_channel(const Yantra::Datum<std::vector<Kakshya::DataVariant>>& answer, size_t channel)
    {
        return std::get<std::vector<double>>(answer.data.at(channel));
    }

    void scatter_expect_near(const std::vector<double>& actual, const std::vector<double>& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-9) << i;
        }
    }

    std::vector<double> scatter_filled(std::vector<std::pair<size_t, double>> runs)
    {
        std::vector<double> out;
        for (const auto& [count, value] : runs) {
            out.insert(out.end(), count, value);
        }
        return out;
    }

    TEST(ScatterTransformerTest, ASplicedStepWithinNothingKeepsTheGrainsJoinedInTheirOrder)
    {
        const auto answer = ScatterTransformer(scatter_plain({ scatter_turns(ScatterQuantity::SPLICED, { 0.0 }) }))
                                .apply_operation(scatter_grains({ 2, 0, 1 }));

        EXPECT_EQ(scatter_channel(answer, 0), scatter_filled({ { 8, 3.0 }, { 8, 1.0 }, { 8, 2.0 } }));
        const auto* table = answer.facets.get<GrainScatter>();
        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->grain, (std::vector<size_t> { 0, 1, 2 }));
        EXPECT_EQ(table->start, (std::vector<uint64_t> { 0, 8, 16 }));
    }

    TEST(ScatterTransformerTest, TheAnswerSaysWhereEachRowLiesAndWhatItWasReadFrom)
    {
        using Laid = std::vector<std::pair<std::pair<size_t, size_t>, std::pair<size_t, size_t>>>;
        const auto joined = ScatterTransformer(scatter_plain({ scatter_turns(ScatterQuantity::SPLICED, { 0.0 }) }))
                                .apply_operation(scatter_grains({ 2, 0, 1 }));
        const auto* laid = joined.facets.get(Yantra::laid_from());
        ASSERT_NE(laid, nullptr);
        EXPECT_EQ(*laid, (Laid { { { 0, 8 }, { 16, 24 } }, { { 8, 16 }, { 0, 8 } }, { { 16, 24 }, { 8, 16 } } }));

        auto trail = scatter_turns(ScatterQuantity::TRAILED, { 0.01 });
        trail.echoes = 1;
        const auto echoed = ScatterTransformer(scatter_plain({ trail })).apply_operation(scatter_grains({ 1 }));
        const auto* again = echoed.facets.get(Yantra::laid_from());
        ASSERT_NE(again, nullptr);
        EXPECT_EQ(*again, (Laid { { { 0, 8 }, { 8, 16 } }, { { 10, 18 }, { 8, 16 } } })) << "an echo is read from its row's stretch again";
    }

    TEST(ScatterTransformerTest, OneSpacingIsAFixedHopAndOverlappingRowsSum)
    {
        const auto answer = ScatterTransformer(scatter_plain({ scatter_turns(ScatterQuantity::SPACED, { 0.004 }) }))
                                .apply_operation(scatter_grains({ 0, 1, 2 }));

        EXPECT_EQ(scatter_channel(answer, 0), scatter_filled({ { 4, 1.0 }, { 4, 3.0 }, { 4, 5.0 }, { 4, 3.0 } }));
    }

    TEST(ScatterTransformerTest, SpacingsTakenInTurnStaggerTheRows)
    {
        const auto table = Yantra::Granular::scattered(scatter_grains({ 0, 1, 2, 3 }),
            scatter_plain({ scatter_turns(ScatterQuantity::SPACED, { 0.002, 0.006 }) }));

        EXPECT_EQ(table.start, (std::vector<uint64_t> { 0, 6, 8, 14 }));
    }

    TEST(ScatterTransformerTest, SpacingsAreSummedBeforeTheyAreRounded)
    {
        const auto table = Yantra::Granular::scattered(scatter_grains({ 0, 1, 2, 3 }),
            scatter_plain({ scatter_turns(ScatterQuantity::SPACED, { 0.0024 }) }));

        EXPECT_EQ(table.start, (std::vector<uint64_t> { 0, 2, 5, 7 }));
    }

    TEST(ScatterTransformerTest, SpreadPlacesEachRowRoundTheOutputsAtEqualPower)
    {
        auto config = scatter_plain({ scatter_linear(ScatterQuantity::SPREAD, ScatterField::ROW, 0.0, 0.5) });
        config.outputs = 2;

        const auto answer = ScatterTransformer(config).apply_operation(scatter_grains({ 0, 1, 2 }));

        const auto* table = answer.facets.get<GrainScatter>();
        ASSERT_NE(table, nullptr);
        const double half = std::sqrt(0.5);
        scatter_expect_near(table->levels[0], { 1.0, 0.0 });
        scatter_expect_near(table->levels[1], { half, half });
        scatter_expect_near(table->levels[2], { 0.0, 1.0 });
        scatter_expect_near(scatter_channel(answer, 0), scatter_filled({ { 8, 1.0 }, { 8, 2.0 * half }, { 8, 0.0 } }));
        scatter_expect_near(scatter_channel(answer, 1), scatter_filled({ { 8, 0.0 }, { 8, 2.0 * half }, { 8, 3.0 } }));
    }

    TEST(ScatterTransformerTest, OnePlaceRoundOutputsIsTheFirstAgain)
    {
        auto config = scatter_plain({ scatter_linear(ScatterQuantity::SPREAD, ScatterField::ROW, 1.0, 1.0) });
        config.outputs = 3;

        const auto table = Yantra::Granular::scattered(scatter_grains({ 0 }), config);

        scatter_expect_near(table.levels[0], { 1.0, 0.0, 0.0 });
    }

    TEST(ScatterTransformerTest, TrailedRowsSoundAgainFainterAfterThemselves)
    {
        auto step = scatter_turns(ScatterQuantity::TRAILED, { 0.01 });
        step.echoes = 2;
        step.decay = 0.5;

        const auto answer = ScatterTransformer(scatter_plain({ step })).apply_operation(scatter_grains({ 0 }));

        const auto* table = answer.facets.get<GrainScatter>();
        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->grain, (std::vector<size_t> { 0, 0, 0 }));
        EXPECT_EQ(table->start, (std::vector<uint64_t> { 0, 10, 20 }));
        scatter_expect_near(table->weight, { 1.0, 0.5, 0.25 });
        scatter_expect_near(scatter_channel(answer, 0), scatter_filled({ { 8, 1.0 }, { 2, 0.0 }, { 8, 0.5 }, { 2, 0.0 }, { 8, 0.25 } }));
    }

    TEST(ScatterTransformerTest, AStepAfterATrailMovesTheEchoesToo)
    {
        auto trail = scatter_turns(ScatterQuantity::TRAILED, { 0.05 });
        trail.echoes = 1;

        const auto answer = ScatterTransformer(scatter_plain({ trail, scatter_turns(ScatterQuantity::SPACED, { 0.003 }) }))
                                .apply_operation(scatter_grains({ 0 }));

        scatter_expect_near(scatter_channel(answer, 0), scatter_filled({ { 3, 1.0 }, { 5, 1.5 }, { 3, 0.5 } }));
    }

    TEST(ScatterTransformerTest, ShapedMovesTheMiddleOfEachEnvelopeAlongIt)
    {
        auto config = scatter_plain({ scatter_linear(ScatterQuantity::SHAPED, ScatterField::ROW, 0.0, 1.0) });
        config.shape = { 0.0, 1.0, 0.0 };

        const auto table = Yantra::Granular::scattered(scatter_grains({ 0, 1 }), config);

        scatter_expect_near(table.shape[0], { 1.0, 0.5, 0.0 });
        scatter_expect_near(table.shape[1], { 0.0, 0.5, 1.0 });
    }

    TEST(ScatterTransformerTest, EachRowSoundsUnderItsOwnShapeOverItsOwnLength)
    {
        auto config = scatter_plain({ scatter_turns(ScatterQuantity::SPLICED, { 0.0 }) });
        config.shape = { 0.0, 1.0 };

        const auto answer = ScatterTransformer(config).apply_operation(scatter_grains({ 1 }));

        std::vector<double> expected;
        for (size_t j = 0; j < k_scatter_grain; ++j) {
            expected.push_back(2.0 * static_cast<double>(j) / static_cast<double>(k_scatter_grain - 1));
        }
        scatter_expect_near(scatter_channel(answer, 0), expected);
    }

    TEST(ScatterTransformerTest, DisplacementIsEachJumpInTheSoundAsAShareOfTheFurthest)
    {
        const auto table = Yantra::Granular::scattered(scatter_grains({ 0, 3, 1 }),
            scatter_plain({ scatter_linear(ScatterQuantity::SPACED, ScatterField::DISPLACEMENT, 0.0, 0.009) }));

        EXPECT_EQ(table.start, (std::vector<uint64_t> { 0, 9, 15 }));
    }

    TEST(ScatterTransformerTest, RecurrenceCountsTheRowsBeforeOfTheSameGrain)
    {
        const auto table = Yantra::Granular::scattered(scatter_grains({ 0, 0, 1, 0 }),
            scatter_plain({ scatter_linear(ScatterQuantity::SPACED, ScatterField::RECURRENCE, 0.0, 0.008) }));

        EXPECT_EQ(table.start, (std::vector<uint64_t> { 0, 4, 4, 12 }));
    }

    TEST(ScatterTransformerTest, PercentileRanksTheGrainsByTheirMeasures)
    {
        constexpr size_t length = 2048;
        std::vector<double> sound;
        for (const double amplitude : { 0.2, 0.8, 0.5 }) {
            for (size_t i = 0; i < length; ++i) {
                sound.push_back(amplitude * std::sin(2.0 * std::numbers::pi * static_cast<double>(i) / 32.0));
            }
        }
        auto step = scatter_linear(ScatterQuantity::SPREAD, ScatterField::PERCENTILE, 0.0, 0.5);
        step.measures = { RegionMeasure {} };
        auto config = scatter_plain({ step });
        config.outputs = 2;
        config.window_size = 512;
        config.hop_size = 256;

        const auto table = Yantra::Granular::scattered(
            Grains { scatter_group({ 0, 1, 2 }, length), make_audio_container(sound, 48000) }, config);

        const double half = std::sqrt(0.5);
        scatter_expect_near(table.levels[0], { 1.0, 0.0 });
        scatter_expect_near(table.levels[1], { 0.0, 1.0 });
        scatter_expect_near(table.levels[2], { half, half });
    }

    TEST(ScatterTransformerTest, FieldsReadTheTableAsTheStepsBeforeLeftIt)
    {
        auto config = scatter_plain({ scatter_turns(ScatterQuantity::SPACED, { 0.002, 0.006 }),
            scatter_linear(ScatterQuantity::SPREAD, ScatterField::GAP, 0.0, 0.5) });
        config.outputs = 2;

        const auto table = Yantra::Granular::scattered(scatter_grains({ 0, 1, 2, 3 }), config);

        scatter_expect_near(table.levels[0], { 0.0, 1.0 });
        scatter_expect_near(table.levels[1], { std::cos(std::numbers::pi / 6.0), std::sin(std::numbers::pi / 6.0) });
        scatter_expect_near(table.levels[2], { 0.0, 1.0 });
        scatter_expect_near(table.levels[3], { 0.0, 1.0 });
    }

    TEST(ScatterTransformerTest, ADrawnFieldIsRepeatedByItsSeed)
    {
        auto step = scatter_linear(ScatterQuantity::SPACED, ScatterField::DRAWN, 0.001, 0.02);
        step.seed = 9;
        const auto config = scatter_plain({ step });

        const auto first = Yantra::Granular::scattered(scatter_grains({ 0, 1, 2, 3 }), config);
        const auto again = Yantra::Granular::scattered(scatter_grains({ 0, 1, 2, 3 }), config);

        EXPECT_EQ(first.start, again.start);
    }

    TEST(ScatterTransformerTest, SplicingMovesAStartToWhereItsGrainBestContinuesWhatIsLaid)
    {
        std::vector<double> sound;
        for (size_t i = 0; i < 64; ++i) {
            sound.push_back(std::sin(2.0 * std::numbers::pi * static_cast<double>(i) / 16.0));
        }
        Kakshya::RegionGroup group("grains");
        group.add_region(Kakshya::Region::audio_span(0, 31, 0, 0));
        group.add_region(Kakshya::Region::audio_span(4, 35, 0, 0));
        auto config = scatter_plain({ scatter_turns(ScatterQuantity::SPLICED, { 0.012 }) });
        config.window_size = 8;
        config.hop_size = 4;

        const auto table = Yantra::Granular::scattered(Grains { group, make_audio_container(sound, k_scatter_rate) }, config);

        EXPECT_EQ(table.start, (std::vector<uint64_t> { 0, 20 }));
    }

    TEST(ScatterTransformerTest, OutputsGoRoundTheChannelsOfTheSound)
    {
        auto config = scatter_plain({ scatter_turns(ScatterQuantity::SPLICED, { 0.0 }) });
        config.outputs = 3;
        const std::vector<std::vector<double>> stereo { scatter_levels_sound(2), std::vector<double>(2 * k_scatter_grain, -1.0) };

        const auto answer = ScatterTransformer(config).apply_operation(Grains { scatter_group({ 1 }), make_audio_container(stereo, k_scatter_rate) });

        ASSERT_EQ(answer.data.size(), 3U);
        EXPECT_EQ(scatter_channel(answer, 0), std::vector<double>(k_scatter_grain, 2.0));
        EXPECT_EQ(scatter_channel(answer, 1), std::vector<double>(k_scatter_grain, -1.0));
        EXPECT_EQ(scatter_channel(answer, 2), std::vector<double>(k_scatter_grain, 2.0));
    }

    TEST(ScatterTransformerTest, GrainsWithNoPlaceInTheSoundGetNoRow)
    {
        Kakshya::RegionGroup group = scatter_group({ 1 });
        group.add_region(Kakshya::Region::audio_span(100, 120, 0, 0));
        group.add_region(Kakshya::Region {});

        const auto table = Yantra::Granular::scattered(Grains { group, make_audio_container(scatter_levels_sound(2), k_scatter_rate) },
            scatter_plain({ scatter_turns(ScatterQuantity::SPLICED, { 0.0 }) }));

        EXPECT_EQ(table.grain, (std::vector<size_t> { 0 }));
    }

    TEST(ScatterTransformerTest, EveryFamilyRunsOnItsOwnDefaults)
    {
        constexpr size_t length = 2048;
        std::vector<double> sound;
        for (size_t i = 0; i < 3 * length; ++i) {
            sound.push_back(std::sin(2.0 * std::numbers::pi * static_cast<double>(i) / 50.0) * static_cast<double>(1 + i / length));
        }
        for (const auto family : { ScatterQuantity::SPACED, ScatterQuantity::SPLICED, ScatterQuantity::SPREAD,
                 ScatterQuantity::TRAILED, ScatterQuantity::SHAPED }) {
            ScatterTransformerConfig config;
            config.operation = family;

            const auto answer = ScatterTransformer(config).apply_operation(
                Grains { scatter_group({ 2, 0, 1 }, length), make_audio_container(sound, 48000) });

            const auto* table = answer.facets.get<GrainScatter>();
            ASSERT_NE(table, nullptr) << static_cast<int>(family);
            EXPECT_FALSE(table->grain.empty()) << static_cast<int>(family);
            EXPECT_FALSE(scatter_channel(answer, 0).empty()) << static_cast<int>(family);
        }
    }

    TEST(ScatterTransformerTest, SettingsThatCannotMoveAreRefused)
    {
        const auto refused = [](ScatterTransformerConfig config) {
            EXPECT_THROW(ScatterTransformer { std::move(config) }, std::invalid_argument);
        };

        ScatterTransformerConfig hop;
        hop.hop_size = 0;
        refused(hop);

        auto empty = scatter_turns(ScatterQuantity::SPACED, {});
        refused(scatter_plain({ empty }));

        auto exponential = scatter_linear(ScatterQuantity::SPACED, ScatterField::ROW, 0.0, 1.0);
        exponential.map = ScatterMap::EXPONENTIAL;
        refused(scatter_plain({ exponential }));

        refused(scatter_plain({ scatter_linear(ScatterQuantity::SPACED, ScatterField::PERCENTILE, 0.0, 1.0) }));

        auto decay = scatter_turns(ScatterQuantity::TRAILED, { 0.1 });
        decay.decay = 1.5;
        refused(scatter_plain({ decay }));

        auto weightless = scatter_linear(ScatterQuantity::SPACED, ScatterField::NOVELTY, 0.0, 1.0);
        weightless.measures = { RegionMeasure { .weight = 0.0 } };
        refused(scatter_plain({ weightless }));
    }

    TEST(ScatterTransformerTest, GrainsWithoutASoundCannotBeScattered)
    {
        EXPECT_THROW(static_cast<void>(Yantra::Granular::scattered(Grains { scatter_group({ 0 }) }, {})), std::runtime_error);
    }

    TEST(ScatterOwnValueTest, ARegionsOwnSpacingReplacesWhatTheStepGivesItsRow)
    {
        auto group = scatter_group({ 0, 1, 2 });
        group.regions[1].set(own_value(ScatterQuantity::SPACED), 0.002);

        const auto answer = ScatterTransformer(scatter_fixed_hop()).apply_operation(Grains { group, make_audio_container(scatter_levels_sound(4), k_scatter_rate) });

        EXPECT_EQ(answer.facets.get<GrainScatter>()->start, (std::vector<uint64_t> { 0, 2, 6 }));
    }

    TEST(ScatterOwnValueTest, ASegmentsOwnSpacingIsReadAndItsSourceRegionsIsNot)
    {
        auto grains = scatter_segments({ 0, 1, 2 });
        for (auto& segment : grains.data) {
            Kakshya::Region source = segment.source_region;
            source.set(own_value(ScatterQuantity::SPACED), 0.001);
            segment.source_region = source;
        }
        grains.data[2].set(own_value(ScatterQuantity::SPACED), 0.006);

        const auto answer = SegmentScatterTransformer(scatter_fixed_hop()).apply_operation(grains);

        EXPECT_EQ(answer.facets.get<GrainScatter>()->start, (std::vector<uint64_t> { 0, 4, 10 }));
    }

    TEST(ScatterOwnValueTest, AValueOutlastsReorderingAndRepeatingTheGrains)
    {
        auto grains = scatter_segments({ 0, 1, 2 });
        grains.data[1].set(own_value(ScatterQuantity::SPACED), 0.002);
        Yantra::Granular::GrainSorterConfig twice;
        twice.method = Yantra::Granular::GrainOrder::REPEAT;

        const auto repeated = Yantra::Granular::SegmentGrainSorter(twice).apply_operation(grains);
        const auto answer = SegmentScatterTransformer(scatter_fixed_hop()).apply_operation(repeated);

        EXPECT_EQ(answer.facets.get<GrainScatter>()->grain, (std::vector<size_t> { 0, 1, 2, 3, 4, 5 }));
        EXPECT_EQ(answer.facets.get<GrainScatter>()->start, (std::vector<uint64_t> { 0, 4, 6, 8, 12, 16 }))
            << "both copies of the grain with a value take it, and the rows around them the step's";
    }

    TEST(ScatterOwnValueTest, AValueThatIsNotFiniteIsNotOne)
    {
        auto group = scatter_group({ 0, 1, 2 });
        group.regions[1].set(own_value(ScatterQuantity::SPACED), std::numeric_limits<double>::quiet_NaN());
        group.regions[2].set(own_value(ScatterQuantity::SPACED), std::numeric_limits<double>::infinity());

        const auto answer = ScatterTransformer(scatter_fixed_hop()).apply_operation(Grains { group, make_audio_container(scatter_levels_sound(4), k_scatter_rate) });

        EXPECT_EQ(answer.facets.get<GrainScatter>()->start, (std::vector<uint64_t> { 0, 4, 8 }));
    }

    TEST(ScatterOwnValueTest, ANegativeSpacingIsHeldAtNothingAsAStepsIs)
    {
        auto group = scatter_group({ 0, 1 });
        group.regions[1].set(own_value(ScatterQuantity::SPACED), -0.5);

        const auto answer = ScatterTransformer(scatter_fixed_hop()).apply_operation(Grains { group, make_audio_container(scatter_levels_sound(4), k_scatter_rate) });

        EXPECT_EQ(answer.facets.get<GrainScatter>()->start, (std::vector<uint64_t> { 0, 0 }));
    }

    TEST(ScatterOwnValueTest, AValueForOneQuantityLeavesTheStepsOfTheOthersAlone)
    {
        auto grains = scatter_segments({ 0, 1 });
        grains.data[1].set(own_value(ScatterQuantity::SHAPED), 0.0);
        grains.data[1].set(own_value(ScatterQuantity::SPREAD), 0.0);

        const auto answer = SegmentScatterTransformer(scatter_fixed_hop()).apply_operation(grains);

        EXPECT_EQ(answer.facets.get<GrainScatter>()->start, (std::vector<uint64_t> { 0, 4 }));
    }

    TEST(ScatterOwnValueTest, AnOwnPlaceRoundTheOutputsAndAnOwnMiddleOfTheEnvelopeAreTakenByTheirSteps)
    {
        auto grains = scatter_segments({ 0, 1 });
        grains.data[1].set(own_value(ScatterQuantity::SPREAD), 0.0);
        grains.data[1].set(own_value(ScatterQuantity::SHAPED), 0.0);
        auto config = scatter_plain({ scatter_turns(ScatterQuantity::SPREAD, { 0.5 }), scatter_turns(ScatterQuantity::SHAPED, { 0.5 }) });
        config.outputs = 2;
        config.shape = { 0.0, 1.0, 0.0 };

        const auto answer = SegmentScatterTransformer(config).apply_operation(grains);

        const auto* table = answer.facets.get<GrainScatter>();
        ASSERT_NE(table, nullptr);
        scatter_expect_near(table->levels[0], { 0.0, 1.0 });
        scatter_expect_near(table->levels[1], { 1.0, 0.0 });
        scatter_expect_near(table->shape[0], { 0.0, 1.0, 0.0 });
        scatter_expect_near(table->shape[1], { 1.0, 0.5, 0.0 });
    }

    TEST(ScatterTransformerTest, AWeighedStepSetsEachRowsWeightAndATrailAfterItLowersTheEchoesFromIt)
    {
        const auto weighed = ScatterTransformer(scatter_plain({ scatter_turns(ScatterQuantity::WEIGHED, { 1.0, 0.5, -2.0 }) }))
                                 .apply_operation(scatter_grains({ 0, 1, 2 }));
        scatter_expect_near(weighed.facets.get<GrainScatter>()->weight, { 1.0, 0.5, 0.0 });
        EXPECT_EQ(scatter_channel(weighed, 0), scatter_filled({ { 8, 1.0 }, { 8, 1.0 }, { 8, 0.0 } }));

        auto trail = scatter_turns(ScatterQuantity::TRAILED, { 0.01 });
        trail.echoes = 1;
        trail.decay = 0.5;
        const auto echoed = ScatterTransformer(scatter_plain({ scatter_turns(ScatterQuantity::WEIGHED, { 0.8 }), trail }))
                                .apply_operation(scatter_grains({ 1 }));
        scatter_expect_near(echoed.facets.get<GrainScatter>()->weight, { 0.8, 0.4 });
    }

    TEST(ScatterOwnValueTest, AnOwnWeightIsTakenByAWeighedStep)
    {
        auto group = scatter_group({ 0, 1 });
        group.regions[1].set(own_value(ScatterQuantity::WEIGHED), 0.25);

        const auto answer = ScatterTransformer(scatter_plain({ scatter_turns(ScatterQuantity::WEIGHED, { 1.0 }) }))
                                .apply_operation(Grains { group, make_audio_container(scatter_levels_sound(4), k_scatter_rate) });

        scatter_expect_near(answer.facets.get<GrainScatter>()->weight, { 1.0, 0.25 });
    }

    TEST(ScatterTrailConnectionsTest, AGrainThatConnectsToOthersEchoesAsThemInTurnAndRoundAndRound)
    {
        auto group = scatter_group({ 0, 1, 2 });
        group.regions[0].set(connected_to(), scatter_stretches({ 2, 1 }));
        auto trail = scatter_turns(ScatterQuantity::TRAILED, { 0.01 });
        trail.echoes = 3;
        trail.decay = 0.5;

        const auto answer = ScatterTransformer(scatter_plain({ trail })).apply_operation(Grains { group, make_audio_container(scatter_levels_sound(4), k_scatter_rate) });

        const auto* table = answer.facets.get<GrainScatter>();
        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->grain, (std::vector<size_t> { 0, 2, 1, 2, 1, 1, 1, 1, 2, 2, 2, 2 }))
            << "the grain with connections is echoed as them, the others as themselves";
        scatter_expect_near(table->weight, { 1.0, 0.5, 0.25, 0.125, 1.0, 0.5, 0.25, 0.125, 1.0, 0.5, 0.25, 0.125 });
        EXPECT_EQ(table->start, (std::vector<uint64_t> { 0, 10, 20, 30, 8, 18, 28, 38, 16, 26, 36, 46 }));
    }

    TEST(ScatterTrailConnectionsTest, AnEchoIsReadFromTheStretchOfTheGrainItIs)
    {
        using Laid = std::vector<std::pair<std::pair<size_t, size_t>, std::pair<size_t, size_t>>>;
        auto group = scatter_group({ 0, 1 });
        group.regions[0].set(connected_to(), scatter_stretches({ 1 }));
        auto trail = scatter_turns(ScatterQuantity::TRAILED, { 0.01 });
        trail.echoes = 1;

        const auto answer = ScatterTransformer(scatter_plain({ trail })).apply_operation(Grains { group, make_audio_container(scatter_levels_sound(4), k_scatter_rate) });

        const auto* laid = answer.facets.get(Yantra::laid_from());
        ASSERT_NE(laid, nullptr);
        EXPECT_EQ(laid->at(1), (Laid::value_type { { 10, 18 }, { 8, 16 } }));
    }

    TEST(ScatterTrailConnectionsTest, AStretchNoGrainCoversLeavesTheGrainEchoingItself)
    {
        auto group = scatter_group({ 0, 1 });
        group.regions[0].set(connected_to(), scatter_stretches({ 3 }));
        auto trail = scatter_turns(ScatterQuantity::TRAILED, { 0.01 });
        trail.echoes = 2;

        const auto answer = ScatterTransformer(scatter_plain({ trail })).apply_operation(Grains { group, make_audio_container(scatter_levels_sound(4), k_scatter_rate) });

        EXPECT_EQ(answer.facets.get<GrainScatter>()->grain, (std::vector<size_t> { 0, 0, 0, 1, 1, 1 }));
    }

    TEST(ScatterTrailConnectionsTest, ASegmentEchoesByItsOwnConnectionsAndNotItsSourceRegions)
    {
        auto grains = scatter_segments({ 0, 1, 2 });
        Kakshya::Region source = grains.data[0].source_region;
        source.set(connected_to(), scatter_stretches({ 1 }));
        for (auto& segment : grains.data) {
            segment.source_region = source;
        }
        grains.data[2].set(connected_to(), scatter_stretches({ 0 }));
        auto trail = scatter_turns(ScatterQuantity::TRAILED, { 0.01 });
        trail.echoes = 1;

        const auto answer = SegmentScatterTransformer(scatter_plain({ trail })).apply_operation(grains);

        EXPECT_EQ(answer.facets.get<GrainScatter>()->grain, (std::vector<size_t> { 0, 0, 1, 1, 2, 0 }));
    }

    TEST(ScatterTrailConnectionsTest, AStepAfterATrailReadsTheGrainsTheEchoesAre)
    {
        auto group = scatter_group({ 0, 1 });
        group.regions[0].set(connected_to(), scatter_stretches({ 1 }));
        auto trail = scatter_turns(ScatterQuantity::TRAILED, { 0.01 });
        trail.echoes = 1;
        auto spaced = scatter_linear(ScatterQuantity::SPACED, ScatterField::PLACE, 0.0, 0.01);

        const auto answer = ScatterTransformer(scatter_plain({ trail, spaced })).apply_operation(Grains { group, make_audio_container(scatter_levels_sound(4), k_scatter_rate) });

        const auto* table = answer.facets.get<GrainScatter>();
        ASSERT_EQ(table->grain, (std::vector<size_t> { 0, 1, 1, 1 }));
        EXPECT_EQ(table->start.at(0), 0U);
        EXPECT_GT(table->start.at(1), table->start.at(0)) << "the echo lies where grain 1 lies in the sound, not where grain 0 does";
    }

    constexpr size_t k_scatter_long = 512;

    Grains scatter_long_grains(const std::vector<size_t>& indices)
    {
        std::vector<double> data;
        for (size_t g = 0; g < 4; ++g) {
            data.insert(data.end(), k_scatter_long, static_cast<double>(g + 1));
        }
        Kakshya::RegionGroup group("grains");
        for (const size_t index : indices) {
            group.add_region(Kakshya::Region::audio_span(index * k_scatter_long, (index + 1) * k_scatter_long - 1, 0, 0));
        }
        return Grains { group, make_audio_container(data, k_scatter_rate) };
    }

    ScatterTransformerConfig scatter_framed(std::vector<ScatterStep> steps)
    {
        auto config = scatter_plain(std::move(steps));
        config.frame_size = 128;
        return config;
    }

    double scatter_middle(const std::vector<double>& channel)
    {
        return channel.at(256);
    }

    TEST(ScatterFramesTest, AGrainAloneIsSoundedAsItIsAwayFromItsEdges)
    {
        const auto answer = ScatterTransformer(scatter_framed({ scatter_turns(ScatterQuantity::SPACED, { 0.0 }) }))
                                .apply_operation(scatter_long_grains({ 2 }));

        const auto channel = scatter_channel(answer, 0);
        ASSERT_EQ(channel.size(), k_scatter_long);
        for (size_t i = 128; i < 384; ++i) {
            EXPECT_NEAR(channel[i], 3.0, 1e-9) << i;
        }
    }

    TEST(ScatterFramesTest, GrainsLaidOverOneAnotherAreAveragedWhereTheSamplesAreSummed)
    {
        const auto together = scatter_turns(ScatterQuantity::SPACED, { 0.0 });

        const auto framed = ScatterTransformer(scatter_framed({ together })).apply_operation(scatter_long_grains({ 0, 2 }));
        const auto sampled = ScatterTransformer(scatter_plain({ together })).apply_operation(scatter_long_grains({ 0, 2 }));

        EXPECT_NEAR(scatter_middle(scatter_channel(framed, 0)), 2.0, 1e-9) << "the mean of 1 and 3";
        EXPECT_NEAR(scatter_middle(scatter_channel(sampled, 0)), 4.0, 1e-9) << "the sum, as before";
    }

    TEST(ScatterFramesTest, ARowsWeightCountsForLessInTheAverage)
    {
        const auto answer = ScatterTransformer(scatter_framed({ scatter_turns(ScatterQuantity::SPACED, { 0.0 }), scatter_turns(ScatterQuantity::WEIGHED, { 1.0, 0.5 }) }))
                                .apply_operation(scatter_long_grains({ 0, 2 }));

        EXPECT_NEAR(scatter_middle(scatter_channel(answer, 0)), (1.0 * 1.0 + 3.0 * 0.5) / 2.0, 1e-9);
    }

    TEST(ScatterFramesTest, AShapeTapersTheFramesOfItsRowAndGrainsJoinedEndToEndKeepTheirOwnValues)
    {
        auto config = scatter_framed({ scatter_turns(ScatterQuantity::SPLICED, { 0.0 }) });
        config.shape = { 0.0, 1.0, 0.0 };
        const auto tapered = ScatterTransformer(config).apply_operation(scatter_long_grains({ 1 }));
        const auto channel = scatter_channel(tapered, 0);
        EXPECT_GT(channel[256], channel[160]) << "louder in the middle of the grain";
        EXPECT_GT(channel[256], channel[352]);

        const auto joined = ScatterTransformer(scatter_framed({ scatter_turns(ScatterQuantity::SPLICED, { 0.0 }) }))
                                .apply_operation(scatter_long_grains({ 0, 3 }));
        const auto both = scatter_channel(joined, 0);
        ASSERT_EQ(both.size(), 2 * k_scatter_long);
        EXPECT_NEAR(both[256], 1.0, 1e-9);
        EXPECT_NEAR(both[512 + 256], 4.0, 1e-9);
    }

    TEST(ScatterFramesTest, OnlyAPowerOfTwoFrom64To2048OrNothingIsAFrame)
    {
        for (const uint32_t size : { 1U, 32U, 100U, 4096U }) {
            ScatterTransformerConfig config;
            config.frame_size = size;
            EXPECT_THROW(ScatterTransformer { config }, std::invalid_argument) << size;
        }
        for (const uint32_t size : { 0U, 64U, 128U, 2048U }) {
            ScatterTransformerConfig config;
            config.frame_size = size;
            EXPECT_NO_THROW(ScatterTransformer { config }) << size;
        }
    }

    TEST(ScatterOwnValueTest, EachQuantityHasItsOwnKeyThatIsTheSameEveryTime)
    {
        std::set<const void*> seen;
        for (const auto quantity : { ScatterQuantity::SPACED, ScatterQuantity::SPLICED, ScatterQuantity::SPREAD, ScatterQuantity::TRAILED, ScatterQuantity::SHAPED, ScatterQuantity::WEIGHED }) {
            EXPECT_EQ(own_value(quantity).id(), own_value(quantity).id());
            seen.insert(own_value(quantity).id());
        }
        EXPECT_EQ(seen.size(), 6U);
        EXPECT_THROW(static_cast<void>(own_value(static_cast<ScatterQuantity>(9))), std::out_of_range);
    }

} // namespace
} // namespace MayaFlux::Test
