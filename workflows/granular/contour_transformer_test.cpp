#include "../../support/audio_container.hpp"
#include "MayaFlux/Kinesis/Discrete/Spectral.hpp"
#include "MayaFlux/Kinesis/Discrete/Taper.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationRegistry.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/ContourTransformer.hpp"

#include <gtest/gtest.h>
#include <random>

#include "../../support/test_metadata.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::EnergyMethod;
    using Yantra::MeasuredBy;
    using Yantra::RegionMeasure;
    using Yantra::StatisticalMethod;
    using Yantra::Granular::ContourQuantity;
    using Yantra::Granular::ContourStep;
    using Yantra::Granular::ContourTransformer;
    using Yantra::Granular::ContourTransformerConfig;
    using Yantra::Granular::PitchedMove;
    using Grains = Yantra::Datum<Kakshya::RegionGroup>;

    constexpr size_t k_half = 24000;

    /** A wave of @p period samples, its magnitude shaped by @p curve, @p first loud over the first half and @p second over the second. */
    std::vector<double> two_halves(double first, double second, double period = 64.0, double second_period = 0.0, double curve = 1.0)
    {
        std::vector<double> data(2 * k_half);
        for (size_t i = 0; i < data.size(); ++i) {
            const bool early = i < k_half;
            const double p = early || second_period <= 0.0 ? period : second_period;
            const double s = std::sin(2.0 * std::numbers::pi * static_cast<double>(i) / p);
            data[i] = (early ? first : second) * std::copysign(std::pow(std::abs(s), early ? 1.0 : curve), s);
        }
        return data;
    }

    Kakshya::RegionGroup grains_of(const std::vector<std::pair<uint64_t, uint64_t>>& stretches)
    {
        Kakshya::RegionGroup group("grains");
        for (const auto& [first, end] : stretches) {
            group.add_region(Kakshya::Region::audio_span(first, end - 1, 0, 0));
        }
        return group;
    }

    std::vector<double> channel(const Yantra::Datum<std::vector<Kakshya::DataVariant>>& answer, size_t index = 0)
    {
        return std::get<std::vector<double>>(answer.data.at(index));
    }

    double level(const std::vector<double>& samples, size_t first, size_t end)
    {
        double squares = 0.0;
        for (size_t i = first; i < end; ++i) {
            squares += samples[i] * samples[i];
        }
        return std::sqrt(squares / static_cast<double>(end - first));
    }

    double crossing_rate(const std::vector<double>& data, size_t first, size_t end)
    {
        size_t changes = 0;
        for (size_t i = first + 1; i < end; ++i) {
            changes += (data[i] >= 0.0) != (data[i - 1] >= 0.0) ? 1 : 0;
        }
        return static_cast<double>(changes) / static_cast<double>(end - first - 1);
    }

    /** The mean over [first, end) of a measure's windows that lie inside it. */
    double measured_over(const RegionMeasure& measure, const std::vector<double>& samples, size_t first, size_t end)
    {
        const auto values = Yantra::measure_windows(measure, samples, 1024, 256);
        double sum = 0.0;
        size_t count = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            if (i * 256 >= first && i * 256 + 1024 <= end) {
                sum += values[i];
                ++count;
            }
        }
        return sum / static_cast<double>(count);
    }

    /** Power-weighted mean bin over the Hann windows lying inside [first, end). */
    double centroid_over(const std::vector<double>& samples, size_t first, size_t end)
    {
        constexpr uint32_t window = 1024;
        constexpr size_t bins = window / 2 + 1;
        std::vector<double> rows(2 * bins);
        for (size_t k = 0; k < bins; ++k) {
            rows[k] = 1.0;
            rows[bins + k] = static_cast<double>(k);
        }
        const std::span<const double> inside(samples.data() + first, end - first);
        const auto projected = Kinesis::Discrete::spectral_projection(inside, window, 256, rows, Kinesis::Discrete::hann(window));
        double total = 0.0;
        double moment = 0.0;
        for (size_t f = 0; f + 1 < projected.size(); f += 2) {
            total += projected[f];
            moment += projected[f + 1];
        }
        return moment / total;
    }

    ContourTransformerConfig with_steps(std::vector<ContourStep> steps)
    {
        ContourTransformerConfig config;
        config.steps = std::move(steps);
        return config;
    }

    ContourTransformerConfig moving_level()
    {
        return with_steps({ ContourStep {} });
    }

    ContourStep pitched_by_crossings(PitchedMove how)
    {
        ContourStep step;
        step.quantity = ContourQuantity::PITCHED;
        step.pitched_move = how;
        step.measures = { { .by = MeasuredBy::ENERGY, .energy = EnergyMethod::ZERO_CROSSING } };
        return step;
    }

    const std::vector<std::pair<uint64_t, uint64_t>> k_swapped { { k_half, 2 * k_half }, { 0, k_half } };

    TEST(ContourTransformerLevelTest, SwappedGrainsSwapTheLevelsAndKeepTheSamplesWhereTheyAre)
    {
        const auto source = two_halves(0.6, 0.15);
        const auto container = make_audio_container(source);

        const auto moved = channel(ContourTransformer(moving_level()).apply_operation(Grains { grains_of(k_swapped), container }));

        ASSERT_EQ(moved.size(), source.size());
        EXPECT_NEAR(level(moved, 4000, 20000), level(source, 28000, 44000), 0.02 * level(source, 28000, 44000));
        EXPECT_NEAR(level(moved, 28000, 44000), level(source, 4000, 20000), 0.02 * level(source, 4000, 20000));
        EXPECT_GT(moved[16] * source[16], 0.0) << "the first half still holds its own samples, only quieter";
    }

    TEST(ContourTransformerLevelTest, GrainsInTheirOwnOrderLeaveTheSoundAsItIs)
    {
        const auto source = two_halves(0.6, 0.15);
        const auto container = make_audio_container(source);

        const auto moved = channel(ContourTransformer(moving_level()).apply_operation(Grains { grains_of({ { 0, k_half }, { k_half, 2 * k_half } }), container }));

        ASSERT_EQ(moved.size(), source.size());
        for (size_t i = 0; i < source.size(); i += 97) {
            EXPECT_NEAR(moved[i], source[i], 1e-12) << "frame " << i;
        }
    }

    TEST(ContourTransformerLevelTest, FramesPastTheGrainsAreLeftAsTheyAre)
    {
        const auto source = two_halves(0.6, 0.15);
        const auto container = make_audio_container(source);

        const auto moved = channel(ContourTransformer(moving_level()).apply_operation(Grains { grains_of({ { k_half, 2 * k_half } }), container }));

        EXPECT_NEAR(level(moved, 4000, 20000), level(source, 28000, 44000), 0.02 * level(source, 28000, 44000));
        for (size_t i = k_half + 2048; i < source.size(); i += 97) {
            EXPECT_DOUBLE_EQ(moved[i], source[i]) << "frame " << i;
        }
    }

    TEST(ContourTransformerLevelTest, NearSilenceIsRaisedNoMoreThanTheMostGainOverEveryPass)
    {
        const auto source = two_halves(0.6, 0.0006);
        const auto container = make_audio_container(source);

        const auto moved = channel(ContourTransformer(moving_level()).apply_operation(Grains { grains_of(k_swapped), container }));

        EXPECT_NEAR(level(moved, 28000, 44000), 8.0 * level(source, 28000, 44000), 0.02 * 8.0 * level(source, 28000, 44000));
    }

    TEST(ContourTransformerLevelTest, EveryChannelOfAnInterleavedSoundFollowsTheMeasuredOne)
    {
        const auto measured = two_halves(0.6, 0.15);
        const auto steady = two_halves(0.3, 0.3, 50.0);
        const auto container = make_audio_container(std::vector<std::vector<double>> { measured, steady }, 48000,
            Kakshya::OrganizationStrategy::INTERLEAVED);

        const auto answer = ContourTransformer(moving_level()).apply_operation(Grains { grains_of(k_swapped), container });

        ASSERT_EQ(answer.data.size(), 2U);
        const auto other = channel(answer, 1);
        ASSERT_EQ(other.size(), steady.size());
        EXPECT_NEAR(level(other, 4000, 20000) / level(steady, 4000, 20000), 0.25, 0.01);
        EXPECT_NEAR(level(other, 28000, 44000) / level(steady, 28000, 44000), 4.0, 0.08);
    }

    TEST(ContourTransformerDynamicsTest, AScaleFreeMeasureMovesTheCurveAndTheLevelStays)
    {
        const auto source = two_halves(0.4, 0.4, 64.0, 0.0, 0.3);
        const auto container = make_audio_container(source);
        const RegionMeasure kurtosis { .by = MeasuredBy::STATISTICS, .statistics = StatisticalMethod::KURTOSIS };
        ContourStep step;
        step.measures = { RegionMeasure {}, kurtosis };

        const auto moved = channel(ContourTransformer(with_steps({ step })).apply_operation(Grains { grains_of(k_swapped), container }));

        const double was = measured_over(kurtosis, source, 4000, 20000);
        const double wanted = measured_over(kurtosis, source, 28000, 44000);
        ASSERT_GT(std::abs(was - wanted), 0.1) << "the halves must differ in shape for the test to mean anything";
        EXPECT_NEAR(measured_over(kurtosis, moved, 4000, 20000), wanted, 0.2 * std::abs(was - wanted));
        EXPECT_NEAR(level(moved, 4000, 20000), level(source, 28000, 44000), 0.03 * level(source, 28000, 44000));
    }

    TEST(ContourTransformerDynamicsTest, AnAmountOfZeroLeavesTheSoundAndBelowZeroGoesTheOtherWay)
    {
        const auto source = two_halves(0.6, 0.15);
        const auto container = make_audio_container(source);
        ContourStep still;
        still.amount = 0.0;
        ContourStep away;
        away.amount = -1.0;

        const auto kept = channel(ContourTransformer(with_steps({ still })).apply_operation(Grains { grains_of(k_swapped), container }));
        const auto opposed = channel(ContourTransformer(with_steps({ away })).apply_operation(Grains { grains_of(k_swapped), container }));

        for (size_t i = 0; i < source.size(); i += 97) {
            ASSERT_DOUBLE_EQ(kept[i], source[i]) << "frame " << i;
        }
        const double first = level(source, 4000, 20000);
        const double second = level(source, 28000, 44000);
        EXPECT_NEAR(level(opposed, 4000, 20000), first + (first - second), 0.03 * first);
    }

    TEST(ContourTransformerPitchedTest, ResampledWindowsSwapTheCrossingsOfSwappedGrains)
    {
        const auto source = two_halves(0.4, 0.4, 64.0, 32.0);
        const auto container = make_audio_container(source);

        const auto moved = channel(ContourTransformer(with_steps({ pitched_by_crossings(PitchedMove::RESAMPLED_WINDOWS) }))
                .apply_operation(Grains { grains_of(k_swapped), container }));

        ASSERT_EQ(moved.size(), source.size());
        EXPECT_NEAR(crossing_rate(moved, 4000, 20000), crossing_rate(source, 28000, 44000), 0.05 * crossing_rate(source, 28000, 44000));
        EXPECT_NEAR(crossing_rate(moved, 28000, 44000), crossing_rate(source, 4000, 20000), 0.05 * crossing_rate(source, 4000, 20000));
    }

    TEST(ContourTransformerPitchedTest, ScaledBinsSwapTheCrossingsOfSwappedGrains)
    {
        const auto source = two_halves(0.4, 0.4, 64.0, 32.0);
        const auto container = make_audio_container(source);

        const auto moved = channel(ContourTransformer(with_steps({ pitched_by_crossings(PitchedMove::SCALED_BINS) }))
                .apply_operation(Grains { grains_of(k_swapped), container }));

        ASSERT_EQ(moved.size(), source.size());
        EXPECT_NEAR(crossing_rate(moved, 4000, 20000), crossing_rate(source, 28000, 44000), 0.05 * crossing_rate(source, 28000, 44000));
        EXPECT_NEAR(crossing_rate(moved, 28000, 44000), crossing_rate(source, 4000, 20000), 0.05 * crossing_rate(source, 4000, 20000));
    }

    TEST(ContourTransformerPitchedTest, AMoveBeyondTheMostOctavesStopsAtIt)
    {
        const auto source = two_halves(0.4, 0.4, 64.0, 16.0);
        const auto container = make_audio_container(source);
        auto step = pitched_by_crossings(PitchedMove::RESAMPLED_WINDOWS);
        step.most_octaves = 1.0;

        const auto moved = channel(ContourTransformer(with_steps({ step })).apply_operation(Grains { grains_of(k_swapped), container }));

        EXPECT_NEAR(crossing_rate(moved, 4000, 20000), 2.0 * crossing_rate(source, 4000, 20000), 0.05 * 2.0 * crossing_rate(source, 4000, 20000));
    }

    TEST(ContourTransformerPitchedTest, PeriodicShareMovesHowNoisyEachHalfIsAsFarAsTheSplitAllows)
    {
        std::vector<double> source(2 * k_half);
        std::mt19937 noise(3);
        std::uniform_real_distribution<double> spread(-1.0, 1.0);
        for (size_t i = 0; i < source.size(); ++i) {
            const double phase = 2.0 * std::numbers::pi * static_cast<double>(i) / 100.0;
            source[i] = 0.3 * std::sin(phase) + 0.15 * std::sin(2.0 * phase) + (i < k_half ? 0.01 : 0.12) * spread(noise);
        }
        const auto container = make_audio_container(source);
        auto step = pitched_by_crossings(PitchedMove::PERIODIC_SHARE);
        step.confidence_threshold = 0.3;

        const auto moved = channel(ContourTransformer(with_steps({ step })).apply_operation(Grains { grains_of(k_swapped), container }));

        ASSERT_EQ(moved.size(), source.size());
        EXPECT_NEAR(crossing_rate(moved, 4000, 20000), crossing_rate(source, 28000, 44000), 0.15 * crossing_rate(source, 28000, 44000));
        EXPECT_NEAR(level(moved, 4000, 20000), level(source, 4000, 20000), 0.05 * level(source, 4000, 20000));

        const auto split = Kinesis::Discrete::pitch_scaled_split(source, std::vector<double>(source.size(), 100.0), 4, 256);
        const double cleanest = crossing_rate(split.first, 28000, 44000);
        ASSERT_LT(cleanest, crossing_rate(source, 28000, 44000));
        EXPECT_NEAR(crossing_rate(moved, 28000, 44000), cleanest, 0.1 * cleanest)
            << "the noisy half is made as clean as its periodic part, which keeps the noise at the harmonic bins";
    }

    TEST(ContourTransformerStepsTest, StepsMoveInOrderEachOnWhatTheLastLeft)
    {
        const auto source = two_halves(0.6, 0.15, 64.0, 32.0);
        const auto container = make_audio_container(source);

        const auto moved = channel(ContourTransformer(with_steps({ ContourStep {}, pitched_by_crossings(PitchedMove::RESAMPLED_WINDOWS) }))
                .apply_operation(Grains { grains_of(k_swapped), container }));

        EXPECT_NEAR(level(moved, 4000, 20000), level(source, 28000, 44000), 0.04 * level(source, 28000, 44000));
        EXPECT_NEAR(crossing_rate(moved, 4000, 20000), crossing_rate(source, 28000, 44000), 0.05 * crossing_rate(source, 28000, 44000));
        EXPECT_NEAR(level(moved, 28000, 44000), level(source, 4000, 20000), 0.04 * level(source, 4000, 20000));
        EXPECT_NEAR(crossing_rate(moved, 28000, 44000), crossing_rate(source, 4000, 20000), 0.05 * crossing_rate(source, 4000, 20000));
    }

    TEST(ContourTransformerProjectionsTest, SwappedGrainsSwapTheSpectralBalanceAndEachHalfKeepsItsPower)
    {
        std::vector<double> source(2 * k_half);
        for (size_t i = 0; i < source.size(); ++i) {
            const bool early = i < k_half;
            const auto t = static_cast<double>(i);
            source[i] = (early ? 0.5 : 0.05) * std::sin(2.0 * std::numbers::pi * t / 64.0)
                + (early ? 0.05 : 0.5) * std::sin(2.0 * std::numbers::pi * t / 8.0);
        }
        const auto container = make_audio_container(source);
        ContourStep step;
        step.quantity = ContourQuantity::PROJECTIONS;

        const auto moved = channel(ContourTransformer(with_steps({ step })).apply_operation(Grains { grains_of(k_swapped), container }));

        ASSERT_EQ(moved.size(), source.size());
        const double low = centroid_over(source, 4000, 20000);
        const double high = centroid_over(source, 28000, 44000);
        EXPECT_NEAR(centroid_over(moved, 4000, 20000), high, 0.05 * (high - low));
        EXPECT_NEAR(centroid_over(moved, 28000, 44000), low, 0.05 * (high - low));
        EXPECT_NEAR(level(moved, 4000, 20000), level(source, 4000, 20000), 0.03 * level(source, 4000, 20000));
    }

    TEST(ContourTransformerEdgeTest, GrainsWithoutTheirSoundOrAMissingChannelAreNotTransformed)
    {
        ContourTransformer transformer(moving_level());
        EXPECT_TRUE(transformer.apply_operation(Grains { grains_of(k_swapped) }).data.empty())
            << "grains without their sound fail validation and nothing is transformed";

        auto elsewhere = moving_level();
        elsewhere.channel = 3;
        const auto container = make_audio_container(two_halves(0.6, 0.15));
        EXPECT_THROW(static_cast<void>(ContourTransformer(elsewhere).apply_operation(Grains { grains_of(k_swapped), container })),
            std::runtime_error);
    }

    TEST(ContourTransformerEdgeTest, AMeasureThatGivesNoWindowsIsSaid)
    {
        ContourStep wide;
        wide.window_size = 4096;
        const auto container = make_audio_container(std::vector<double>(2000, 0.1));

        EXPECT_THROW(static_cast<void>(ContourTransformer(with_steps({ wide })).apply_operation(Grains { grains_of({ { 0, 2000 } }), container })),
            std::runtime_error);
    }

    TEST(ContourTransformerRegistryTest, OnceAddedAGrammarResolvesItByItsFamily)
    {
        auto registry = Yantra::make_default_registry();
        const Yantra::ComputationSignature pitched_family(ContourQuantity::PITCHED);
        EXPECT_TRUE(registry.resolve(pitched_family).empty()) << "not in the default registry";

        registry.add<ContourTransformer>().add<ContourTransformer>();

        const std::type_index contour { typeid(ContourTransformer) };
        ASSERT_EQ(std::ranges::count(registry.entries(), contour, &Yantra::OperationRegistry::Entry::type), 1)
            << "adding twice lists it once";
        const auto entry = std::ranges::find(registry.entries(), contour, &Yantra::OperationRegistry::Entry::type);
        EXPECT_TRUE(entry->assets.empty());
        EXPECT_EQ(entry->name, "ContourTransformer");

        const auto found = registry.resolve(pitched_family);
        ASSERT_EQ(found.size(), 1U);
        const auto pitched = std::any_cast<std::shared_ptr<ContourTransformer>>(found.front().instance);
        const auto source = two_halves(0.4, 0.4, 64.0, 32.0);
        const auto moved = channel(pitched->apply_operation(Grains { grains_of(k_swapped), make_audio_container(source) }));
        EXPECT_NEAR(crossing_rate(moved, 4000, 20000), crossing_rate(source, 28000, 44000), 0.05 * crossing_rate(source, 28000, 44000))
            << "the selection makes one PITCHED step with Granular's defaults";
    }

    TEST(ContourTransformerStepsTest, NoStepsMakeOneOfTheSelectedFamilyAndStepsGivenOverrideIt)
    {
        const auto source = two_halves(0.6, 0.15, 64.0, 32.0);
        const auto container = make_audio_container(source);
        ContourTransformerConfig dynamics;
        ContourTransformerConfig overridden;
        overridden.operation = ContourQuantity::PROJECTIONS;
        overridden.steps = { ContourStep {} };

        const auto levelled = channel(ContourTransformer(dynamics).apply_operation(Grains { grains_of(k_swapped), container }));
        const auto stepped = channel(ContourTransformer(overridden).apply_operation(Grains { grains_of(k_swapped), container }));

        EXPECT_NEAR(level(levelled, 4000, 20000), level(source, 28000, 44000), 0.02 * level(source, 28000, 44000));
        EXPECT_NEAR(crossing_rate(levelled, 4000, 20000), crossing_rate(source, 4000, 20000), 1e-3) << "DYNAMICS leaves the crossings";
        for (size_t i = 0; i < source.size(); i += 97) {
            ASSERT_DOUBLE_EQ(stepped[i], levelled[i]) << "frame " << i;
        }
    }

    TEST(ContourTransformerEdgeTest, SettingsThatCannotMoveAreRefused)
    {
        ContourStep hopless;
        hopless.hop_size = 0;
        EXPECT_THROW(ContourTransformer { with_steps({ hopless }) }, std::invalid_argument);

        ContourStep factorless;
        factorless.most_factor = 0.0;
        EXPECT_THROW(ContourTransformer { with_steps({ factorless }) }, std::invalid_argument);

        ContourStep unmeasured;
        unmeasured.measures.clear();
        EXPECT_THROW(ContourTransformer { with_steps({ unmeasured }) }, std::invalid_argument);

        ContourStep even;
        even.candidates = 4;
        EXPECT_THROW(ContourTransformer { with_steps({ even }) }, std::invalid_argument);

        ContourStep weightless;
        weightless.measures.front().weight = 0.0;
        EXPECT_THROW(ContourTransformer { with_steps({ weightless }) }, std::invalid_argument);

        ContourStep odd_window;
        odd_window.quantity = ContourQuantity::PROJECTIONS;
        odd_window.window_size = 1000;
        EXPECT_THROW(ContourTransformer { with_steps({ odd_window }) }, std::invalid_argument);

        ContourStep short_rows;
        short_rows.quantity = ContourQuantity::PROJECTIONS;
        short_rows.rows = std::vector<double>(100, 1.0);
        EXPECT_THROW(ContourTransformer { with_steps({ short_rows }) }, std::invalid_argument);

        ContourStep loose_bins = pitched_by_crossings(PitchedMove::SCALED_BINS);
        loose_bins.hop_size = 768;
        EXPECT_THROW(ContourTransformer { with_steps({ loose_bins }) }, std::invalid_argument);

        ContourStep unshared = pitched_by_crossings(PitchedMove::PERIODIC_SHARE);
        unshared.most_share = 0.5;
        EXPECT_THROW(ContourTransformer { with_steps({ unshared }) }, std::invalid_argument);

        ContourStep upside_down = pitched_by_crossings(PitchedMove::PERIODS);
        upside_down.low_frequency = 500.0;
        upside_down.high_frequency = 100.0;
        EXPECT_THROW(ContourTransformer { with_steps({ upside_down }) }, std::invalid_argument);
    }

}
}
