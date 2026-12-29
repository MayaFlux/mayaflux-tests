#include "gtest/gtest.h"
#include "../support/registered_rates.hpp"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Nodes/Conduit/Constant.hpp"
#include "MayaFlux/Nodes/Conduit/NodeChain.hpp"
#include "MayaFlux/Nodes/Generators/Logic.hpp"
#include "MayaFlux/Nodes/Network/ResonatorNetwork.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"
#include "MayaFlux/Nodes/Generators/Counter.hpp"
#include "MayaFlux/Nodes/Generators/Impulse.hpp"
#include "MayaFlux/Nodes/Generators/Phasor.hpp"
#include "MayaFlux/Nodes/Generators/Random.hpp"
#include "MayaFlux/Nodes/Generators/Sine.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Nodes::Constant;
    using Nodes::ModulatorRole;
    using Nodes::Node;
    using Nodes::NodeContext;
    using Nodes::Generator::Counter;
    using Nodes::Generator::GeneratorContext;
    using Nodes::Generator::Impulse;
    using Nodes::Generator::Phasor;
    using Nodes::Generator::Random;
    using Nodes::Generator::RandomContext;
    using Nodes::Generator::Sine;
    using Kinesis::Stochastic::Algorithm;

    constexpr double k_rate = 48000.0;
    constexpr double k_generator_tolerance = 1e-9;

    std::vector<double> generator_run(Node& node, size_t count)
    {
        std::vector<double> samples;
        samples.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            samples.push_back(node.process_sample(0.0));
        }
        return samples;
    }

    void expect_near(const std::vector<double>& actual, const std::vector<double>& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], k_generator_tolerance) << "sample " << i;
        }
    }

    struct SineCase {
        const char* name;
        float frequency;
        double amplitude;
        float offset;
    };

    class GeneratorSineTest : public ::testing::TestWithParam<SineCase> {
    protected:
        [[nodiscard]] std::vector<double> expected(size_t count) const
        {
            std::vector<double> out;
            for (size_t n = 0; n < count; ++n) {
                const double phase = 2.0 * std::numbers::pi * GetParam().frequency * static_cast<double>(n) / k_rate;
                out.push_back(GetParam().amplitude * std::sin(phase + GetParam().offset));
            }
            return out;
        }

        Sine node { GetParam().frequency, GetParam().amplitude, GetParam().offset };
    };

    TEST_P(GeneratorSineTest, SamplesFollowTheSineOfTheAccumulatedPhase)
    {
        expect_near(generator_run(node, 256), expected(256));
    }

    TEST_P(GeneratorSineTest, BatchMatchesConsecutiveSamples)
    {
        Sine other { GetParam().frequency, GetParam().amplitude, GetParam().offset };

        expect_near(node.process_batch(64), generator_run(other, 64));
    }

    TEST_P(GeneratorSineTest, LastOutputIsTheReturnedSample)
    {
        const double sample = node.process_sample(0.0);

        EXPECT_DOUBLE_EQ(node.get_last_output(), sample);
    }

    TEST_P(GeneratorSineTest, ResetRestartsThePhaseWithTheGivenParameters)
    {
        generator_run(node, 37);

        node.reset(GetParam().frequency, GetParam().amplitude, GetParam().offset);

        expect_near(generator_run(node, 32), expected(32));
    }

    INSTANTIATE_TEST_SUITE_P(
        Parameters,
        GeneratorSineTest,
        ::testing::Values(
            SineCase { "Low", 100.0F, 1.0, 0.0F },
            SineCase { "Mid", 1000.0F, 0.5, 0.0F },
            SineCase { "Quarter", 12000.0F, 0.25, 0.0F },
            SineCase { "Offset", 1000.0F, 1.0, 0.5F },
            SineCase { "AboveNyquist", 30000.0F, 1.0, 0.0F }),
        [](const ::testing::TestParamInfo<SineCase>& info) { return std::string(info.param.name); });

    class GeneratorSineBehaviourTest : public ::testing::Test {
    protected:
        Sine node { 1000.0F, 1.0 };
    };

    TEST_F(GeneratorSineBehaviourTest, StartsAtZeroForZeroOffset)
    {
        EXPECT_NEAR(node.process_sample(0.0), 0.0, k_generator_tolerance);
    }

    TEST_F(GeneratorSineBehaviourTest, RepeatsAfterOnePeriod)
    {
        const auto samples = generator_run(node, 96);

        for (size_t n = 0; n < 48; ++n) {
            EXPECT_NEAR(samples[n], samples[n + 48], 1e-7) << "sample " << n;
        }
    }

    TEST_F(GeneratorSineBehaviourTest, SetFrequencyMatchesConstructingAtThatFrequency)
    {
        Sine reference { 2500.0F, 1.0 };
        node.set_frequency(2500.0F);

        EXPECT_FLOAT_EQ(node.get_frequency(), 2500.0F);
        expect_near(generator_run(node, 64), generator_run(reference, 64));
    }

    TEST_F(GeneratorSineBehaviourTest, SetParamsAppliesFrequencyAmplitudeAndOffset)
    {
        node.set_params(2000.0F, 0.5, 0.25F);

        EXPECT_FLOAT_EQ(node.get_frequency(), 2000.0F);
        EXPECT_DOUBLE_EQ(node.get_amplitude(), 0.5);
        EXPECT_NEAR(node.process_sample(0.0), 0.5 * std::sin(0.25), k_generator_tolerance);
    }

    TEST_F(GeneratorSineBehaviourTest, InputIsMixedInAndHalved)
    {
        EXPECT_NEAR(node.process_sample(0.5), 0.25, k_generator_tolerance);
    }

    TEST_F(GeneratorSineBehaviourTest, FrequencyModulatorAddsToTheFrequency)
    {
        Sine modulated { std::make_shared<Constant>(500.0), 500.0F, 1.0 };
        Sine reference { 1000.0F, 1.0 };

        expect_near(generator_run(modulated, 64), generator_run(reference, 64));
    }

    TEST_F(GeneratorSineBehaviourTest, AmplitudeModulatorAddsToTheAmplitude)
    {
        Sine modulated { 1000.0F, std::make_shared<Constant>(0.5), 0.25 };
        Sine reference { 1000.0F, 0.75 };

        expect_near(generator_run(modulated, 64), generator_run(reference, 64));
    }

    TEST_F(GeneratorSineBehaviourTest, ModulatorsAreListedWithTheirRoles)
    {
        auto frequency = std::make_shared<Constant>(1.0);
        auto amplitude = std::make_shared<Constant>(1.0);
        Sine both { frequency, amplitude, 440.0F, 1.0 };

        const auto modulators = both.get_modulators();

        ASSERT_EQ(modulators.size(), 2U);
        EXPECT_EQ(modulators[0].first, ModulatorRole::FrequencyMod);
        EXPECT_EQ(modulators[0].second, frequency);
        EXPECT_EQ(modulators[1].first, ModulatorRole::AmplitudeMod);
        EXPECT_EQ(modulators[1].second, amplitude);
        EXPECT_TRUE(node.get_modulators().empty());
    }

    TEST_F(GeneratorSineBehaviourTest, ClearingModulatorsRestartsAsAPlainSine)
    {
        Sine modulated { std::make_shared<Constant>(500.0), 500.0F, 1.0 };
        generator_run(modulated, 20);

        modulated.clear_modulators();

        Sine reference { 500.0F, 1.0 };
        EXPECT_TRUE(modulated.get_modulators().empty());
        expect_near(generator_run(modulated, 32), generator_run(reference, 32));
    }

    struct PhasorCase {
        const char* name;
        float frequency;
        double step;
    };

    class GeneratorPhasorTest : public ::testing::TestWithParam<PhasorCase> {
    protected:
        Phasor node { GetParam().frequency };
    };

    TEST_P(GeneratorPhasorTest, RampsByTheFrequencyOverTheRateAndWraps)
    {
        double phase = 0.0;
        for (int n = 0; n < 40; ++n) {
            EXPECT_DOUBLE_EQ(node.process_sample(0.0), phase) << "sample " << n;
            phase += GetParam().step;
            if (phase >= 1.0) {
                phase -= 1.0;
            }
        }
    }

    TEST_P(GeneratorPhasorTest, AmplitudeAndOffsetShapeTheRamp)
    {
        Phasor shaped { GetParam().frequency, 2.0, 0.5F };

        double phase = 0.0;
        for (int n = 0; n < 24; ++n) {
            EXPECT_DOUBLE_EQ(shaped.process_sample(0.0), phase * 2.0 + 0.5) << "sample " << n;
            phase += GetParam().step;
            if (phase >= 1.0) {
                phase -= 1.0;
            }
        }
    }

    TEST_P(GeneratorPhasorTest, PhaseWrapHookFiresOncePerWrap)
    {
        int wraps = 0;
        node.on_phase_wrap([&wraps](GeneratorContext&) { ++wraps; });

        const int samples = 32;
        generator_run(node, samples);

        EXPECT_EQ(wraps, static_cast<int>(samples * GetParam().step));
    }

    TEST_P(GeneratorPhasorTest, ThresholdHookFiresOncePerRisingCrossing)
    {
        int crossings = 0;
        node.on_threshold([&crossings](GeneratorContext&) { ++crossings; }, 0.5);

        const int samples = 32;
        generator_run(node, samples);

        EXPECT_EQ(crossings, static_cast<int>(samples * GetParam().step));
    }

    INSTANTIATE_TEST_SUITE_P(
        Rates,
        GeneratorPhasorTest,
        ::testing::Values(
            PhasorCase { "Quarter", 12000.0F, 0.25 },
            PhasorCase { "Eighth", 6000.0F, 0.125 }),
        [](const ::testing::TestParamInfo<PhasorCase>& info) { return std::string(info.param.name); });

    class GeneratorPhasorBehaviourTest : public ::testing::Test {
    protected:
        Phasor node { 12000.0F };
    };

    TEST_F(GeneratorPhasorBehaviourTest, SetPhaseWrapsIntoTheUnitRange)
    {
        node.set_phase(0.75);
        EXPECT_DOUBLE_EQ(node.get_phase(), 0.75);

        node.set_phase(1.25);
        EXPECT_DOUBLE_EQ(node.get_phase(), 0.25);

        node.set_phase(-0.25);
        EXPECT_DOUBLE_EQ(node.get_phase(), 0.75);
    }

    TEST_F(GeneratorPhasorBehaviourTest, ResetAppliesTheGivenParametersAndPhase)
    {
        generator_run(node, 3);

        node.reset(6000.0F, 2.0F, 0.5F, 0.5);

        EXPECT_FLOAT_EQ(node.get_frequency(), 6000.0F);
        EXPECT_DOUBLE_EQ(node.get_last_output(), 0.0);
        EXPECT_DOUBLE_EQ(node.process_sample(0.0), 0.5 * 2.0 + 0.5);
        EXPECT_DOUBLE_EQ(node.get_phase(), 0.625);
    }

    TEST_F(GeneratorPhasorBehaviourTest, SetFrequencyChangesTheStep)
    {
        node.set_frequency(6000.0F);

        EXPECT_FLOAT_EQ(node.get_frequency(), 6000.0F);
        generator_run(node, 4);
        EXPECT_DOUBLE_EQ(node.get_phase(), 0.5);
    }

    TEST_F(GeneratorPhasorBehaviourTest, FrequencyModulatorAddsToTheFrequency)
    {
        Phasor modulated { std::make_shared<Constant>(500.0), 700.0F };
        Phasor reference { 1200.0F };

        expect_near(generator_run(modulated, 200), generator_run(reference, 200));
    }

    TEST_F(GeneratorPhasorBehaviourTest, EveryCarrierOfOneModulatorKeepsItsOwnBase)
    {
        const auto shared = std::make_shared<Sine>(3.0F, 100.0);
        shared->add_channel_usage(0);
        Phasor low { shared, 1000.0F };
        Phasor high { shared, 3000.0F };
        Sine same { 3.0F, 100.0 };

        double low_phase = 0.0;
        double high_phase = 0.0;
        for (int n = 0; n < 400; ++n) {
            const double shift = same.process_sample(0.0);
            EXPECT_NEAR(low.process_sample(0.0), low_phase, 1e-9) << n;
            EXPECT_NEAR(high.process_sample(0.0), high_phase, 1e-9) << n;
            low_phase = std::fmod(low_phase + (1000.0 + shift) / k_rate, 1.0);
            high_phase = std::fmod(high_phase + (3000.0 + shift) / k_rate, 1.0);
            shared->request_reset_from_channel(0);
        }
    }

    TEST_F(GeneratorPhasorBehaviourTest, AmplitudeModulatorMultipliesTheRamp)
    {
        Phasor modulated { 12000.0F, std::make_shared<Constant>(2.0), 1.0 };

        const auto samples = generator_run(modulated, 4);

        EXPECT_DOUBLE_EQ(samples[1], 0.25 * 2.0);
        EXPECT_DOUBLE_EQ(samples[3], 0.75 * 2.0);
    }

    TEST_F(GeneratorPhasorBehaviourTest, AmplitudeModulatedConstructorReportsItsFrequency)
    {
        Phasor modulated { 6000.0F, std::make_shared<Constant>(1.0), 1.0 };

        EXPECT_FLOAT_EQ(modulated.get_frequency(), 6000.0F);
    }

    TEST_F(GeneratorPhasorBehaviourTest, ModulatorsAreListedWithTheirRoles)
    {
        auto frequency = std::make_shared<Constant>(1.0);
        auto amplitude = std::make_shared<Constant>(1.0);
        Phasor both { frequency, amplitude, 1.0F, 1.0 };

        const auto modulators = both.get_modulators();

        ASSERT_EQ(modulators.size(), 2U);
        EXPECT_EQ(modulators[0].first, ModulatorRole::FrequencyMod);
        EXPECT_EQ(modulators[1].first, ModulatorRole::AmplitudeMod);
        EXPECT_TRUE(node.get_modulators().empty());

        both.clear_modulators();
        EXPECT_TRUE(both.get_modulators().empty());
    }

    struct ImpulseCase {
        const char* name;
        float frequency;
        size_t period;
    };

    class GeneratorImpulseTest : public ::testing::TestWithParam<ImpulseCase> {
    protected:
        Impulse node { GetParam().frequency, 1.5, 0.25F };
    };

    TEST_P(GeneratorImpulseTest, FiresOnTheFirstSampleOfEachPeriod)
    {
        const auto samples = generator_run(node, GetParam().period * 5);

        for (size_t n = 0; n < samples.size(); ++n) {
            const double expected = (n % GetParam().period == 0) ? 1.5 + 0.25 : 0.25;
            EXPECT_DOUBLE_EQ(samples[n], expected) << "sample " << n;
        }
    }

    TEST_P(GeneratorImpulseTest, ImpulseHookFiresOncePerImpulse)
    {
        int impulses = 0;
        node.on_impulse([&impulses](GeneratorContext&) { ++impulses; });

        generator_run(node, GetParam().period * 5);

        EXPECT_EQ(impulses, 5);
    }

    TEST_P(GeneratorImpulseTest, ResetRestartsThePeriodWithTheGivenParameters)
    {
        generator_run(node, GetParam().period + 1);

        node.reset(GetParam().frequency, 2.0F, 0.0F);

        EXPECT_DOUBLE_EQ(node.process_sample(0.0), 2.0);
        EXPECT_DOUBLE_EQ(node.process_sample(0.0), 0.0);
    }

    INSTANTIATE_TEST_SUITE_P(
        Periods,
        GeneratorImpulseTest,
        ::testing::Values(
            ImpulseCase { "EveryFourth", 12000.0F, 4 },
            ImpulseCase { "EveryEighth", 6000.0F, 8 }),
        [](const ::testing::TestParamInfo<ImpulseCase>& info) { return std::string(info.param.name); });

    class GeneratorImpulseBehaviourTest : public ::testing::Test {
    protected:
        Impulse node { 12000.0F };
    };

    TEST_F(GeneratorImpulseBehaviourTest, SetFrequencyChangesThePeriod)
    {
        node.set_frequency(6000.0F);

        EXPECT_FLOAT_EQ(node.get_frequency(), 6000.0F);
        const auto samples = generator_run(node, 16);
        EXPECT_DOUBLE_EQ(samples[0], 1.0);
        EXPECT_DOUBLE_EQ(samples[8], 1.0);
        EXPECT_DOUBLE_EQ(samples[4], 0.0);
    }

    TEST_F(GeneratorImpulseBehaviourTest, SetParamsAppliesFrequencyAmplitudeAndOffset)
    {
        node.set_params(6000.0F, 3.0, 0.5F);

        EXPECT_FLOAT_EQ(node.get_frequency(), 6000.0F);
        EXPECT_DOUBLE_EQ(node.get_amplitude(), 3.0);
        EXPECT_DOUBLE_EQ(node.process_sample(0.0), 3.5);
    }

    TEST_F(GeneratorImpulseBehaviourTest, AmplitudeModulatorDoesNotDriftTheBaseAmplitude)
    {
        Impulse modulated { 12000.0F, std::make_shared<Constant>(0.5), 1.0 };

        const auto samples = generator_run(modulated, 16);

        for (size_t n = 0; n < samples.size(); n += 4) {
            EXPECT_DOUBLE_EQ(samples[n], 1.5) << "impulse at sample " << n;
        }
        EXPECT_DOUBLE_EQ(modulated.get_amplitude(), 1.0);
    }

    TEST_F(GeneratorImpulseBehaviourTest, FrequencyModulatorAddsToTheFrequency)
    {
        Impulse modulated { std::make_shared<Constant>(2000.0), 4000.0F, 1.0 };
        Impulse reference { 6000.0F, 1.0 };

        expect_near(generator_run(modulated, 200), generator_run(reference, 200));
    }

    TEST_F(GeneratorImpulseBehaviourTest, ANegativeFrequencyIsSilentLikeZeroAndCarriesOnAfterwards)
    {
        for (const float frequency : { 0.0F, -1.0F, -12000.0F }) {
            SCOPED_TRACE(frequency);
            Impulse still(frequency);
            for (const double value : generator_run(still, 1000)) {
                ASSERT_EQ(value, 0.0);
            }

            Impulse stopped(12000.0F);
            generator_run(stopped, 6);
            stopped.set_frequency(frequency);
            generator_run(stopped, 100);
            stopped.set_frequency(12000.0F);
            const auto again = generator_run(stopped, 400);
            EXPECT_EQ(std::ranges::count(again, 1.0), 100);
        }
    }

    TEST_F(GeneratorImpulseBehaviourTest, NonPositiveFrequencyModulationStaysFinite)
    {
        Impulse modulated { std::make_shared<Constant>(-12005.0), 12000.0F, 1.0 };

        const auto samples = generator_run(modulated, 200);

        int impulses = 0;
        for (const double sample : samples) {
            EXPECT_TRUE(std::isfinite(sample));
            impulses += sample != 0.0 ? 1 : 0;
        }
        EXPECT_LE(impulses, 2);
    }

    TEST_F(GeneratorImpulseBehaviourTest, ModulatorsAreListedWithTheirRoles)
    {
        auto frequency = std::make_shared<Constant>(1.0);
        auto amplitude = std::make_shared<Constant>(1.0);
        Impulse both { frequency, amplitude, 1.0F, 1.0 };

        const auto modulators = both.get_modulators();

        ASSERT_EQ(modulators.size(), 2U);
        EXPECT_EQ(modulators[0].first, ModulatorRole::FrequencyMod);
        EXPECT_EQ(modulators[1].first, ModulatorRole::AmplitudeMod);
        EXPECT_TRUE(node.get_modulators().empty());
    }

    struct CounterCase {
        const char* name;
        uint32_t modulo;
        int32_t step;
        std::vector<uint32_t> counts;
    };

    class GeneratorCounterTest : public ::testing::TestWithParam<CounterCase> {
    protected:
        Counter node { GetParam().modulo, GetParam().step };
    };

    TEST_P(GeneratorCounterTest, CountSequenceFollowsStepAndModulo)
    {
        for (const uint32_t expected : GetParam().counts) {
            node.process_sample(0.0);
            EXPECT_EQ(node.get_count(), expected);
        }
    }

    TEST_P(GeneratorCounterTest, OutputIsTheCountNormalisedByTheModulo)
    {
        for (const uint32_t expected : GetParam().counts) {
            const double sample = node.process_sample(0.0);
            const double divisor = GetParam().modulo > 1 ? static_cast<double>(GetParam().modulo - 1) : 1.0;
            EXPECT_DOUBLE_EQ(sample, static_cast<double>(expected) / divisor);
        }
    }

    TEST_P(GeneratorCounterTest, ResetZeroesTheCount)
    {
        generator_run(node, 3);

        node.reset();

        EXPECT_EQ(node.get_count(), 0U);
        node.process_sample(0.0);
        EXPECT_EQ(node.get_count(), GetParam().counts.front());
    }

    INSTANTIATE_TEST_SUITE_P(
        Sequences,
        GeneratorCounterTest,
        ::testing::Values(
            CounterCase { "UpByOne", 4, 1, { 1, 2, 3, 0, 1, 2, 3, 0 } },
            CounterCase { "UpByTwo", 8, 2, { 2, 4, 6, 0, 2, 4, 6, 0 } },
            CounterCase { "DownByOne", 4, -1, { 3, 2, 1, 0, 3, 2, 1, 0 } },
            CounterCase { "Unbounded", 0, 1, { 1, 2, 3, 4, 5, 6 } },
            CounterCase { "ModuloOne", 1, 1, { 0, 0, 0, 0 } }),
        [](const ::testing::TestParamInfo<CounterCase>& info) { return std::string(info.param.name); });

    class GeneratorCounterBehaviourTest : public ::testing::Test {
    protected:
        Counter node { 4U, 1 };
    };

    TEST_F(GeneratorCounterBehaviourTest, DefaultsAreSixteenAndOne)
    {
        Counter defaults;

        EXPECT_EQ(defaults.get_modulo(), 16U);
        EXPECT_EQ(defaults.get_step(), 1);
        EXPECT_EQ(defaults.get_count(), 0U);
        EXPECT_FLOAT_EQ(defaults.get_frequency(), 0.0F);
    }

    TEST_F(GeneratorCounterBehaviourTest, SettersChangeModuloAndStep)
    {
        node.set_modulo(8);
        node.set_step(3);

        EXPECT_EQ(node.get_modulo(), 8U);
        EXPECT_EQ(node.get_step(), 3);
        node.process_sample(0.0);
        EXPECT_EQ(node.get_count(), 3U);
    }

    TEST_F(GeneratorCounterBehaviourTest, AmplitudeScalesTheOutput)
    {
        node.set_amplitude(0.5);

        EXPECT_DOUBLE_EQ(node.process_sample(0.0), 0.5 * (1.0 / 3.0));
    }

    TEST_F(GeneratorCounterBehaviourTest, IncrementHookFiresEveryTick)
    {
        int increments = 0;
        node.on_increment([&increments](GeneratorContext&) { ++increments; });

        generator_run(node, 12);

        EXPECT_EQ(increments, 12);
    }

    TEST_F(GeneratorCounterBehaviourTest, WrapHookFiresOnEachUpwardWrap)
    {
        int wraps = 0;
        node.on_wrap([&wraps](GeneratorContext&) { ++wraps; });

        generator_run(node, 12);

        EXPECT_EQ(wraps, 3);
    }

    TEST_F(GeneratorCounterBehaviourTest, WrapHookFiresOnEachDownwardWrap)
    {
        Counter down { 4U, -1 };
        int wraps = 0;
        down.on_wrap([&wraps](GeneratorContext&) { ++wraps; });

        generator_run(down, 12);

        EXPECT_EQ(wraps, 3);
    }

    TEST_F(GeneratorCounterBehaviourTest, CountHookFiresWhenTheTargetIsReached)
    {
        int hits = 0;
        node.on_count(2, [&hits](GeneratorContext&) { ++hits; });

        generator_run(node, 12);

        EXPECT_EQ(hits, 3);
    }

    TEST_F(GeneratorCounterBehaviourTest, ContextReportsTheCountAsPhase)
    {
        double phase = -1.0;
        node.on_increment([&phase](GeneratorContext& ctx) { phase = ctx.phase; });

        generator_run(node, 3);

        EXPECT_DOUBLE_EQ(phase, 3.0);
    }

    TEST_F(GeneratorCounterBehaviourTest, ResetTriggerRestartsTheCountOnEachRisingEdge)
    {
        auto trigger = std::make_shared<Impulse>(12000.0F);
        Counter triggered { trigger, 100U, 1 };

        std::vector<uint32_t> counts;
        for (int n = 0; n < 9; ++n) {
            triggered.process_sample(0.0);
            counts.push_back(triggered.get_count());
        }

        EXPECT_EQ(counts, (std::vector<uint32_t> { 1, 2, 3, 4, 1, 2, 3, 4, 1 }));
    }

    TEST_F(GeneratorCounterBehaviourTest, ClearingTheTriggerStopsTheResets)
    {
        auto trigger = std::make_shared<Impulse>(12000.0F);
        Counter triggered { trigger, 100U, 1 };
        generator_run(triggered, 2);

        triggered.clear_reset_trigger();
        generator_run(triggered, 8);

        EXPECT_EQ(triggered.get_count(), 10U);
        EXPECT_TRUE(triggered.get_modulators().empty());
    }

    TEST_F(GeneratorCounterBehaviourTest, TriggerIsListedAsASignalModulator)
    {
        auto trigger = std::make_shared<Impulse>(1.0F);
        Counter triggered { trigger, 8U, 1 };

        const auto modulators = triggered.get_modulators();

        ASSERT_EQ(modulators.size(), 1U);
        EXPECT_EQ(modulators[0].first, ModulatorRole::SignalMod);
        EXPECT_EQ(modulators[0].second, trigger);
        EXPECT_TRUE(node.get_modulators().empty());
    }

    using RandomRange = std::tuple<double, double, double>;

    class GeneratorRandomRangeTest : public ::testing::TestWithParam<RandomRange> {
    protected:
        void SetUp() override
        {
            node.set_range(std::get<0>(GetParam()), std::get<1>(GetParam()));
            node.set_amplitude(std::get<2>(GetParam()));
        }

        [[nodiscard]] double low() const
        {
            return std::min(std::get<0>(GetParam()), std::get<1>(GetParam())) * std::get<2>(GetParam());
        }

        [[nodiscard]] double high() const
        {
            return std::max(std::get<0>(GetParam()), std::get<1>(GetParam())) * std::get<2>(GetParam());
        }

        Random node;
    };

    TEST_P(GeneratorRandomRangeTest, SamplesStayWithinTheScaledRange)
    {
        for (const double sample : generator_run(node, 2000)) {
            EXPECT_GE(sample, low());
            EXPECT_LE(sample, high());
        }
    }

    TEST_P(GeneratorRandomRangeTest, BatchStaysWithinTheScaledRange)
    {
        const auto batch = node.process_batch(500);

        ASSERT_EQ(batch.size(), 500U);
        for (const double sample : batch) {
            EXPECT_GE(sample, low());
            EXPECT_LE(sample, high());
        }
    }

    TEST_P(GeneratorRandomRangeTest, MeanSitsNearTheCentreOfTheRange)
    {
        const auto samples = generator_run(node, 4000);
        const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());

        EXPECT_NEAR(mean, (low() + high()) * 0.5, (high() - low()) * 0.05 + 1e-9);
    }

    INSTANTIATE_TEST_SUITE_P(
        Ranges,
        GeneratorRandomRangeTest,
        ::testing::Values(
            RandomRange { -1.0, 1.0, 1.0 },
            RandomRange { 0.0, 1.0, 1.0 },
            RandomRange { 2.0, 5.0, 1.0 },
            RandomRange { -3.0, -1.0, 1.0 },
            RandomRange { -1.0, 1.0, 0.5 },
            RandomRange { 0.0, 1.0, 4.0 }));

    class GeneratorRandomBehaviourTest : public ::testing::Test {
    protected:
        Random node;
    };

    TEST_F(GeneratorRandomBehaviourTest, DefaultRangeIsMinusOneToOne)
    {
        for (const double sample : generator_run(node, 1000)) {
            EXPECT_GE(sample, -1.0);
            EXPECT_LE(sample, 1.0);
        }
    }

    TEST_F(GeneratorRandomBehaviourTest, InputIsAddedToTheSample)
    {
        for (int i = 0; i < 200; ++i) {
            const double sample = node.process_sample(10.0);
            EXPECT_GE(sample, 9.0);
            EXPECT_LE(sample, 11.0);
        }
    }

    TEST_F(GeneratorRandomBehaviourTest, DegenerateRangeIsConstant)
    {
        node.set_range(0.5, 0.5);
        node.set_amplitude(2.0);

        for (const double sample : generator_run(node, 50)) {
            EXPECT_DOUBLE_EQ(sample, 1.0);
        }
    }

    TEST_F(GeneratorRandomBehaviourTest, LastOutputIsTheReturnedSample)
    {
        const double sample = node.process_sample(0.0);

        EXPECT_DOUBLE_EQ(node.get_last_output(), sample);
    }

    TEST_F(GeneratorRandomBehaviourTest, SamplesAreNotConstant)
    {
        const auto samples = generator_run(node, 100);

        EXPECT_GT(std::set<double>(samples.begin(), samples.end()).size(), 50U);
    }

    TEST_F(GeneratorRandomBehaviourTest, ContextReportsTypeRangeAndAmplitude)
    {
        node.set_range(-2.0, 3.0);
        node.set_amplitude(0.5);
        node.process_sample(0.0);

        const auto* context = dynamic_cast<const RandomContext*>(&node.get_last_context());

        ASSERT_NE(context, nullptr);
        EXPECT_EQ(context->distribution_type, Algorithm::UNIFORM);
        EXPECT_DOUBLE_EQ(context->range_start, -2.0);
        EXPECT_DOUBLE_EQ(context->range_end, 3.0);
        EXPECT_DOUBLE_EQ(context->amplitude, 0.5);
    }

    struct AlgorithmCase {
        const char* name;
        Algorithm algorithm;
    };

    class GeneratorRandomAlgorithmTest : public ::testing::TestWithParam<AlgorithmCase> { };

    TEST_P(GeneratorRandomAlgorithmTest, ConstructedAlgorithmProducesFiniteSamples)
    {
        Random node(GetParam().algorithm);

        for (const double sample : generator_run(node, 512)) {
            EXPECT_TRUE(std::isfinite(sample));
        }
    }

    TEST_P(GeneratorRandomAlgorithmTest, SwitchingAlgorithmKeepsProducingFiniteSamples)
    {
        Random node;
        generator_run(node, 16);

        node.set_type(GetParam().algorithm);

        for (const double sample : generator_run(node, 512)) {
            EXPECT_TRUE(std::isfinite(sample));
        }
        node.process_sample(0.0);
        const auto* context = dynamic_cast<const RandomContext*>(&node.get_last_context());
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(context->distribution_type, GetParam().algorithm);
    }

    TEST_P(GeneratorRandomAlgorithmTest, BatchHasTheRequestedLengthAndIsFinite)
    {
        Random node(GetParam().algorithm);

        const auto batch = node.process_batch(300);

        ASSERT_EQ(batch.size(), 300U);
        for (const double sample : batch) {
            EXPECT_TRUE(std::isfinite(sample));
        }
    }

    INSTANTIATE_TEST_SUITE_P(
        Algorithms,
        GeneratorRandomAlgorithmTest,
        ::testing::Values(
            AlgorithmCase { "Uniform", Algorithm::UNIFORM },
            AlgorithmCase { "Normal", Algorithm::NORMAL },
            AlgorithmCase { "Exponential", Algorithm::EXPONENTIAL },
            AlgorithmCase { "Poisson", Algorithm::POISSON },
            AlgorithmCase { "Perlin", Algorithm::PERLIN },
            AlgorithmCase { "Gendy", Algorithm::GENDY },
            AlgorithmCase { "Brownian", Algorithm::BROWNIAN },
            AlgorithmCase { "Pink", Algorithm::PINK },
            AlgorithmCase { "Blue", Algorithm::BLUE }),
        [](const ::testing::TestParamInfo<AlgorithmCase>& info) { return std::string(info.param.name); });

    using DeterministicFactory = std::function<std::shared_ptr<Node>()>;

    struct DeterministicCase {
        const char* name;
        DeterministicFactory make;
    };

    class GeneratorStateTest : public ::testing::TestWithParam<DeterministicCase> {
    protected:
        std::shared_ptr<Node> a { GetParam().make() };
        std::shared_ptr<Node> b { GetParam().make() };
    };

    TEST_P(GeneratorStateTest, RestoreRewindsToTheSave)
    {
        generator_run(*a, 3);
        generator_run(*b, 3);
        const auto reference = generator_run(*b, 9);

        a->save_state();
        generator_run(*a, 9);
        a->restore_state();

        EXPECT_EQ(generator_run(*a, 9), reference);
    }

    TEST_P(GeneratorStateTest, SaveAndRestoreRepeatCleanly)
    {
        generator_run(*b, 5);
        const auto reference = generator_run(*b, 6);

        generator_run(*a, 5);
        for (int round = 0; round < 3; ++round) {
            a->save_state();
            generator_run(*a, 6);
            a->restore_state();
        }

        EXPECT_EQ(generator_run(*a, 6), reference);
    }

    TEST_P(GeneratorStateTest, BatchMatchesConsecutiveSamples)
    {
        EXPECT_EQ(a->process_batch(24), generator_run(*b, 24));
    }

    TEST_P(GeneratorStateTest, TicksFireOncePerSampleAndStopWhileSaved)
    {
        int ticks = 0;
        a->on_tick([&ticks](NodeContext&) { ++ticks; });

        generator_run(*a, 5);
        EXPECT_EQ(ticks, 5);

        a->save_state();
        generator_run(*a, 5);
        EXPECT_EQ(ticks, 5);

        a->restore_state();
        generator_run(*a, 5);
        EXPECT_EQ(ticks, 10);
    }

    TEST_P(GeneratorStateTest, NetworkedNodeNeverFiresTicks)
    {
        int ticks = 0;
        a->on_tick([&ticks](NodeContext&) { ++ticks; });
        a->set_in_network(true);

        generator_run(*a, 5);

        EXPECT_EQ(ticks, 0);
        EXPECT_TRUE(a->is_in_network());
    }

    INSTANTIATE_TEST_SUITE_P(
        Generators,
        GeneratorStateTest,
        ::testing::Values(
            DeterministicCase { "Sine", [] { return std::make_shared<Sine>(1000.0F, 0.5); } },
            DeterministicCase { "Phasor", [] { return std::make_shared<Phasor>(12000.0F); } },
            DeterministicCase { "Impulse", [] { return std::make_shared<Impulse>(12000.0F); } },
            DeterministicCase { "Counter", [] { return std::make_shared<Counter>(5U, 1); } },
            DeterministicCase { "RandomNormal", [] {
                                   auto node = std::make_shared<Random>(Algorithm::NORMAL);
                                   node->seed(5);
                                   return node;
                               } },
            DeterministicCase { "RandomGendy", [] {
                                   auto node = std::make_shared<Random>(Algorithm::GENDY);
                                   node->seed(5);
                                   return node;
                               } }),
        [](const ::testing::TestParamInfo<DeterministicCase>& info) { return std::string(info.param.name); });

}

    /** The rates of a manager, and what a generator registered with it has to step by. */
    struct RegisteredRateCase {
        const char* name;
        Nodes::ProcessingToken token;
        uint32_t sample_rate;
        uint32_t frame_rate;

        [[nodiscard]] double rate() const
        {
            return token == Nodes::ProcessingToken::VISUAL_RATE ? frame_rate : sample_rate;
        }
    };

    class GeneratorRegistrationTest : public ::testing::TestWithParam<RegisteredRateCase> {
    protected:
        template <typename T>
        std::shared_ptr<T> registered(std::shared_ptr<T> node)
        {
            manager.add_to_root(node, GetParam().token, 0);
            return node;
        }

        RegisteredRates back;
        Nodes::NodeGraphManager manager { GetParam().sample_rate, 512, GetParam().frame_rate };
    };

    TEST_P(GeneratorRegistrationTest, TheFrequencyOfTheConstructorHoldsAtTheRateItIsRegisteredAt)
    {
        const double rate = GetParam().rate();
        const auto phasor = registered(std::make_shared<Phasor>(3.0F));
        const auto sine = registered(std::make_shared<Sine>(3.0F));
        const auto impulse = registered(std::make_shared<Impulse>(3.0F));

        int fired = 0;
        const int seconds = 2;
        for (int n = 0; n < static_cast<int>(rate) * seconds; ++n) {
            const double turns = 3.0 * n / rate;
            const double at = phasor->process_sample(0.0);
            EXPECT_NEAR(std::remainder(at - turns, 1.0), 0.0, 1e-6) << n;
            ASSERT_NEAR(sine->process_sample(0.0), std::sin(2.0 * std::numbers::pi * turns), 1e-6) << n;
            fired += impulse->process_sample(0.0) != 0.0 ? 1 : 0;
        }
        EXPECT_NEAR(fired, 3 * seconds, 1);
    }

    TEST_P(GeneratorRegistrationTest, AFrequencySetAfterRegisteringStepsAsOneSetBefore)
    {
        const auto before = registered(std::make_shared<Phasor>(5.0F));
        const auto after = registered(std::make_shared<Phasor>(1.0F));
        after->set_frequency(5.0F);

        expect_near(generator_run(*after, 300), generator_run(*before, 300));
        EXPECT_NEAR(std::remainder(after->get_phase() - 5.0 * 300 / GetParam().rate(), 1.0), 0.0, 1e-6);
    }

    TEST_P(GeneratorRegistrationTest, JoiningAnotherChannelWhileItRunsMovesNothing)
    {
        const auto node = registered(std::make_shared<Phasor>(2.0F));
        const auto alone = registered(std::make_shared<Phasor>(2.0F));
        generator_run(*node, 50);
        generator_run(*alone, 50);

        manager.add_to_root(node, GetParam().token, 1);

        expect_near(generator_run(*node, 50), generator_run(*alone, 50));
    }

    TEST_P(GeneratorRegistrationTest, ARegisteredModulatorAndItsCarrierBothKeepTheirFrequency)
    {
        const double rate = GetParam().rate();
        const auto sway = registered(std::make_shared<Sine>(1.0F, 2.0));
        const auto carrier = registered(std::make_shared<Phasor>(sway, 4.0F));

        double phase = 0.0;
        for (int n = 0; n < 200; ++n) {
            EXPECT_NEAR(std::remainder(carrier->process_sample(0.0) - phase, 1.0), 0.0, 1e-6) << n;
            phase += (4.0 + 2.0 * std::sin(2.0 * std::numbers::pi * n / rate)) / rate;
            sway->request_reset_from_channel(0);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Rates, GeneratorRegistrationTest,
        ::testing::Values(
            RegisteredRateCase { "Audio48000", Nodes::ProcessingToken::AUDIO_RATE, 48000, 60 },
            RegisteredRateCase { "Audio44100", Nodes::ProcessingToken::AUDIO_RATE, 44100, 60 },
            RegisteredRateCase { "Audio96000", Nodes::ProcessingToken::AUDIO_RATE, 96000, 144 },
            RegisteredRateCase { "Frames60", Nodes::ProcessingToken::VISUAL_RATE, 48000, 60 },
            RegisteredRateCase { "Frames144", Nodes::ProcessingToken::VISUAL_RATE, 44100, 144 }),
        [](const auto& info) { return std::string(info.param.name); });

    /** Whole turns a phasor makes in one second of samples. */
    double turns_a_second(Phasor& node, uint32_t rate)
    {
        double turns = 0.0;
        double last = node.get_phase();
        for (uint32_t n = 0; n < rate; ++n) {
            node.process_sample(0.0);
            turns += std::remainder(node.get_phase() - last, 1.0);
            last = node.get_phase();
        }
        return turns;
    }

    TEST(GeneratorByHandRateTest, AGeneratorFollowsTheSampleRateItIsGiven)
    {
        for (const uint32_t rate : { 8000U, 44100U, 48000U, 96000U, 192000U }) {
            SCOPED_TRACE(rate);
            Phasor before(440.0F);
            before.set_sample_rate(rate);
            EXPECT_NEAR(turns_a_second(before, rate), 440.0, 1e-3);

            Phasor after(1.0F);
            after.set_sample_rate(rate);
            after.set_frequency(440.0F);
            EXPECT_NEAR(turns_a_second(after, rate), 440.0, 1e-3);
        }
    }

    TEST(GeneratorByHandRateTest, NodesOfDifferentRatesRunSideBySide)
    {
        Phasor slow(100.0F);
        Phasor fast(100.0F);
        slow.set_sample_rate(44100);
        fast.set_sample_rate(96000);
        EXPECT_NEAR(turns_a_second(slow, 44100), 100.0, 1e-3);
        EXPECT_NEAR(turns_a_second(fast, 96000), 100.0, 1e-3);

        slow.set_sample_rate(96000);
        slow.set_sample_rate(8000);
        EXPECT_NEAR(turns_a_second(slow, 8000), 100.0, 1e-3);
    }

    TEST(GeneratorByHandRateTest, ANodeWithATimingOfItsOwnKeepsIt)
    {
        Phasor node(6.0F);
        node.set_frame_rate(60);
        node.set_gpu_compatible(true);
        node.refresh_timing();
        node.set_sample_rate(96000);

        EXPECT_EQ(node.get_sample_rate(), 96000U);
        EXPECT_NEAR(turns_a_second(node, 60), 6.0, 1e-6);
    }

    TEST(GeneratorByHandRateTest, FeedingTheGpuDoesNotChangeThePitch)
    {
        Phasor node(440.0F);
        node.set_sample_rate(44100);
        node.set_gpu_compatible(true);
        node.set_sample_rate(44100);
        EXPECT_NEAR(turns_a_second(node, 44100), 440.0, 1e-3);
    }

    TEST(GeneratorStartingRateTest, ANodeStartsAtTheRegisteredRateAndKeepsItsOwnAfterwards)
    {
        Phasor early(100.0F);
        const uint32_t was = early.get_sample_rate();
        for (const uint32_t rate : { 44100U, 96000U }) {
            SCOPED_TRACE(rate);
            const RegisteredRates registered(rate);
            Phasor node(100.0F);
            EXPECT_EQ(node.get_sample_rate(), rate);
            EXPECT_NEAR(turns_a_second(node, rate), 100.0, 1e-3);

            node.set_sample_rate(8000);
            EXPECT_NEAR(turns_a_second(node, 8000), 100.0, 1e-3);
            EXPECT_EQ(early.get_sample_rate(), was);
        }
        EXPECT_NEAR(turns_a_second(early, was), 100.0, 1e-3);
    }

    TEST(GeneratorStartingRateTest, AModulatorNobodyRegistersRunsAtTheFrequencyItIsGiven)
    {
        for (const bool registered : { true, false }) {
            SCOPED_TRACE(registered);
            const RegisteredRates rate(44100);
            Nodes::NodeGraphManager manager { 44100, 512, 60 };
            const auto inner = std::make_shared<Phasor>(5.0F);
            const auto carrier = std::make_shared<Phasor>(inner, 100.0F);
            if (registered)
                manager.add_to_root(carrier, Nodes::ProcessingToken::AUDIO_RATE, 0);
            for (int n = 0; n < 4410 * 3; ++n) {
                if (registered)
                    manager.get_root_node(Nodes::ProcessingToken::AUDIO_RATE, 0).process_sample();
                else
                    carrier->process_sample(0.0);
            }
            EXPECT_NEAR(std::remainder(inner->get_phase() - 0.5, 1.0), 0.0, 1e-6);
        }
    }

    TEST(GeneratorStartingRateTest, AManagerSetsTheRatesNewNodesStartAt)
    {
        const RegisteredRates back;
        const Nodes::NodeGraphManager manager { 44100, 512, 144 };
        const Phasor node(100.0F);
        EXPECT_EQ(node.get_sample_rate(), 44100U);
        EXPECT_EQ(node.get_frame_rate(), 144U);
    }

    TEST(GeneratorStartingRateTest, ANodeMadeBeforeItsManagerTakesTheRateWhenRegistered)
    {
        const RegisteredRates back(48000);
        const auto node = std::make_shared<Phasor>(100.0F);
        const auto late = std::make_shared<Phasor>(1.0F);
        Nodes::NodeGraphManager manager { 44100, 512, 60 };
        manager.add_to_root(node, Nodes::ProcessingToken::AUDIO_RATE, 0);
        manager.add_to_root(late, Nodes::ProcessingToken::AUDIO_RATE, 0);
        late->set_frequency(100.0F);

        EXPECT_NEAR(turns_a_second(*node, 44100), 100.0, 1e-3);
        EXPECT_NEAR(turns_a_second(*late, 44100), 100.0, 1e-3);
    }

    TEST(GeneratorStartingRateTest, ACarrierLeavesTheRateOfItsModulatorAlone)
    {
        const auto inner = std::make_shared<Phasor>(5.0F);
        inner->set_sample_rate(8000);
        Phasor carrier(inner, 100.0F);
        carrier.set_sample_rate(96000);
        EXPECT_EQ(inner->get_sample_rate(), 8000U);
        EXPECT_NEAR(turns_a_second(*inner, 8000), 5.0, 1e-6);
    }

    TEST(PhasorDirectionTest, ANegativeFrequencyFallsAndWrapsInsideTheRange)
    {
        for (const float frequency : { -1.0F, -440.0F, -30000.0F, -100000.0F }) {
            SCOPED_TRACE(frequency);
            Phasor node(frequency);
            int wraps = 0;
            node.on_phase_wrap([&wraps](const auto&) { ++wraps; });
            for (int n = 0; n < 48000; ++n) {
                const double value = node.process_sample(0.0);
                ASSERT_GE(value, 0.0) << n;
                ASSERT_LT(value, 1.0) << n;
                ASSERT_NEAR(std::remainder(value - static_cast<double>(frequency) * n / 48000.0, 1.0), 0.0, 1e-6) << n;
            }
            EXPECT_NEAR(wraps, std::min<double>(48000.0, std::abs(static_cast<double>(frequency))), 2.0);
        }
    }

    TEST(PhasorDirectionTest, AFrequencySwungThroughZeroStaysInsideTheRange)
    {
        const auto sway = std::make_shared<Sine>(3.0F, 200.0);
        Phasor node(sway, 20.0F);
        for (int n = 0; n < 96000; ++n) {
            const double value = node.process_sample(0.0);
            ASSERT_GE(value, 0.0) << n;
            ASSERT_LT(value, 1.0) << n;
        }
    }

    TEST(PhasorDirectionTest, AStepTooSmallToHoldBelowZeroStillStaysBelowOne)
    {
        Phasor node(-1e-20F);
        for (int n = 0; n < 10; ++n) {
            const double value = node.process_sample(0.0);
            ASSERT_GE(value, 0.0);
            ASSERT_LT(value, 1.0);
        }
    }

    TEST(GeneratorRegistrationOrderTest, RegisteringForAudioDoesNotTakeANodeOffTheFrameClock)
    {
        const RegisteredRates back;
        Nodes::NodeGraphManager manager { 44100, 512, 60 };
        const auto node = std::make_shared<Phasor>(1.0F);
        manager.add_to_root(node, Nodes::ProcessingToken::VISUAL_RATE, 0);
        manager.add_to_root(node, Nodes::ProcessingToken::AUDIO_RATE, 0);

        EXPECT_TRUE(node->is_gpu_compatible());
        generator_run(*node, 30);
        EXPECT_NEAR(node->get_phase(), 0.5, 1e-9);

        const auto heard = std::make_shared<Phasor>(1.0F);
        manager.add_to_root(heard, Nodes::ProcessingToken::AUDIO_RATE, 0);
        EXPECT_FALSE(heard->is_gpu_compatible());
    }

    TEST(GeneratorRegistrationOrderTest, AFrequencyAboveTheFrameRateStaysInsideItsRange)
    {
        Nodes::NodeGraphManager manager { 48000, 512, 60 };
        for (const float frequency : { 59.0F, 60.0F, 100.0F, 1000.0F }) {
            SCOPED_TRACE(frequency);
            const auto ramp = std::make_shared<Phasor>(frequency);
            const auto pulse = std::make_shared<Impulse>(frequency);
            manager.add_to_root(ramp, Nodes::ProcessingToken::VISUAL_RATE, 0);
            manager.add_to_root(pulse, Nodes::ProcessingToken::VISUAL_RATE, 0);

            for (int n = 0; n < 600; ++n) {
                const double value = ramp->process_sample(0.0);
                ASSERT_GE(value, 0.0) << n;
                ASSERT_LT(value, 1.0) << n;
                ASSERT_NEAR(std::remainder(value - frequency * n / 60.0, 1.0), 0.0, 1e-6) << n;
                pulse->process_sample(0.0);
            }

            pulse->set_frequency(6.0F);
            int fired = 0;
            for (int n = 0; n < 60; ++n)
                fired += pulse->process_sample(0.0) != 0.0 ? 1 : 0;
            EXPECT_NEAR(fired, 6, 1);
        }
    }

    /** The two clocks of a running engine: eight hundred audio samples to every frame. */
    class GeneratorClocksTest : public ::testing::Test {
    protected:
        static constexpr auto k_audio = Nodes::ProcessingToken::AUDIO_RATE;
        static constexpr auto k_frames = Nodes::ProcessingToken::VISUAL_RATE;

        void run_frames(int frames, const std::function<void(int)>& after_sample = {})
        {
            for (int frame = 0; frame < frames; ++frame) {
                manager.get_root_node(k_frames, 0).process_frame();
                for (int n = 0; n < 800; ++n) {
                    manager.get_root_node(k_audio, 0).process_sample();
                    if (after_sample)
                        after_sample(frame);
                }
            }
        }

        Nodes::NodeGraphManager manager { 48000, 512, 60 };
    };

    TEST_F(GeneratorClocksTest, ANodeInTheGraphNowhereIsStillRunByItsReader)
    {
        const auto carrier = std::make_shared<Phasor>(100.0F);
        manager.add_to_root(carrier, k_audio, 0);
        const auto loose = std::make_shared<Sine>(3.0F, 5.0);
        carrier->set_frequency_modulator(loose);

        int ticks = 0;
        loose->on_tick([&ticks](NodeContext&) { ++ticks; });
        run_frames(3);

        EXPECT_EQ(ticks, 2400);
    }

}
