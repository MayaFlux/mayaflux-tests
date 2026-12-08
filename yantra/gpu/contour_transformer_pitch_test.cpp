#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/audio_container.hpp"
#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Kinesis/Discrete/Resample.hpp"
#include "MayaFlux/Kinesis/Discrete/Spectral.hpp"
#include "MayaFlux/Kinesis/Discrete/Taper.hpp"
#include "MayaFlux/Yantra/Analyzers/GpuEnergyAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/PitchAnalyzer.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/ContourTransformer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::swiftf0_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::Granular::ContourQuantity;
    using Yantra::Granular::ContourStep;
    using Yantra::Granular::ContourTransformer;
    using Yantra::Granular::ContourTransformerConfig;
    using Yantra::Granular::PitchedMove;

    constexpr size_t k_pitch_half = 24000;

    class ContourTransformerPitchTest : public GpuDispatch::GpuDispatchFixture<true> {
    protected:
        void SetUp() override
        {
            GpuDispatchFixture<true>::SetUp();
            if (IsSkipped()) {
                return;
            }
            if (!std::filesystem::exists("data/tensors/swiftf0/weights.pt")) {
                GTEST_SKIP() << "data/tensors/swiftf0/weights.pt is not present";
            }
        }
    };

    /** Pulses at the pitch over [first, end), each ringing at one resonance, as a voiced sound is made. */
    void voice(std::vector<double>& out, size_t first, size_t end, double pitch)
    {
        const double period = 48000.0 / pitch;
        for (double start = static_cast<double>(first); start < static_cast<double>(end); start += period) {
            const auto at = static_cast<size_t>(std::llround(start));
            for (size_t i = 0; i < 400 && at + i < end; ++i) {
                const double t = static_cast<double>(i) / 48000.0;
                out[at + i] += 0.5 * std::exp(-t * 600.0) * std::sin(2.0 * std::numbers::pi * 1500.0 * t);
            }
        }
    }

    /** The median pitch SwiftF0 hears with confidence over source frames [first, end), 0 when none is heard. */
    double heard_frequency(const std::vector<double>& samples, size_t first, size_t end)
    {
        Yantra::PitchAnalyzerConfig config;
        config.weights_path = "data/tensors/swiftf0/weights.pt";
        config.flush_tail = true;
        Yantra::PitchAnalyzer<> network(config);
        const auto heard = Kinesis::Discrete::resample(samples, 48000, 16000);
        const auto found = network.analyze_pitch(std::vector<Kakshya::DataVariant> { Kakshya::DataVariant { heard } });

        std::vector<double> inside;
        const size_t count = std::min({ found.positions.size(), found.frequencies.size(), found.confidence.size() });
        for (size_t i = 0; i < count; ++i) {
            const size_t frame = found.positions[i] * 3;
            if (frame >= first && frame < end && found.confidence[i] >= 0.5F) {
                inside.push_back(found.frequencies[i]);
            }
        }
        if (inside.empty()) {
            return 0.0;
        }
        std::ranges::nth_element(inside, inside.begin() + static_cast<std::ptrdiff_t>(inside.size() / 2));
        return inside[inside.size() / 2];
    }

    /** Periods moved to match the repetition frequency WaveformAnalyzer measures, heard with the weights given or by autocorrelation. */
    ContourTransformerConfig periods_by_frequency(std::string weights)
    {
        ContourStep step;
        step.quantity = ContourQuantity::PITCHED;
        step.pitched_move = PitchedMove::PERIODS;
        step.window_size = 2048;
        step.hop_size = 512;
        step.measures = { { .by = Yantra::MeasuredBy::WAVEFORM, .waveform = Yantra::WaveformMethod::FREQUENCY } };
        step.pitch_weights = std::move(weights);
        ContourTransformerConfig config;
        config.steps = { step };
        return config;
    }

    /** The two voices swapped, moved by the settings given. */
    std::pair<std::vector<double>, std::vector<double>> swapped_voices(const ContourTransformerConfig& config)
    {
        std::vector<double> source(2 * k_pitch_half, 0.0);
        voice(source, 0, k_pitch_half, 220.0);
        voice(source, k_pitch_half, 2 * k_pitch_half, 330.0);
        const auto container = make_audio_container(source);
        Kakshya::RegionGroup swapped("grains");
        swapped.add_region(Kakshya::Region::audio_span(k_pitch_half, 2 * k_pitch_half - 1, 0, 0));
        swapped.add_region(Kakshya::Region::audio_span(0, k_pitch_half - 1, 0, 0));

        const auto answer = ContourTransformer(config).apply_operation(Yantra::Datum<Kakshya::RegionGroup> { swapped, container });
        if (answer.data.size() != 1) {
            return { source, {} };
        }
        return { source, std::get<std::vector<double>>(answer.data.front()) };
    }

    TEST_F(ContourTransformerPitchTest, SwappedGrainsSwapThePitchesHeardByTheModelAndKeepTheTimesWhereTheyAre)
    {
        const auto [source, moved] = swapped_voices(periods_by_frequency("data/tensors/swiftf0/weights.pt"));

        ASSERT_EQ(moved.size(), source.size());
        EXPECT_NEAR(heard_frequency(moved, 4000, 20000), 330.0, 330.0 * 0.05);
        EXPECT_NEAR(heard_frequency(moved, 28000, 44000), 220.0, 220.0 * 0.05);
    }

    class ContourTransformerDeviceTest : public GpuDispatch::GpuDispatchFixture<true> { };

    /** The level of [first, end). */
    double device_level(const std::vector<double>& samples, size_t first, size_t end)
    {
        double squares = 0.0;
        for (size_t i = first; i < end; ++i) {
            squares += samples[i] * samples[i];
        }
        return std::sqrt(squares / static_cast<double>(end - first));
    }

    /** Power-weighted mean bin over the Hann windows lying inside [first, end). */
    double device_centroid(const std::vector<double>& samples, size_t first, size_t end)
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

    Kakshya::RegionGroup device_swapped()
    {
        Kakshya::RegionGroup swapped("grains");
        swapped.add_region(Kakshya::Region::audio_span(k_pitch_half, 2 * k_pitch_half - 1, 0, 0));
        swapped.add_region(Kakshya::Region::audio_span(0, k_pitch_half - 1, 0, 0));
        return swapped;
    }

    MAYAFLUX_TEST_WITH(TEST_F, ContourTransformerDeviceTest, SwappedGrainsSwapThePitchesHeardByRepetitionOnTheDevice, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto [source, moved] = swapped_voices(periods_by_frequency(""));

        ASSERT_EQ(moved.size(), source.size());
        Yantra::RegionMeasure frequency { .by = Yantra::MeasuredBy::WAVEFORM, .waveform = Yantra::WaveformMethod::FREQUENCY };
        const auto heard = Yantra::measure_windows(frequency, moved, 2048, 512, 48000.0);
        ASSERT_FALSE(heard.empty());
        std::vector<double> early;
        std::vector<double> late;
        for (size_t i = 0; i < heard.size(); ++i) {
            if (heard[i] > 0.0 && i * 512 >= 4000 && i * 512 + 2048 <= 20000) {
                early.push_back(heard[i]);
            }
            if (heard[i] > 0.0 && i * 512 >= 28000 && i * 512 + 2048 <= 44000) {
                late.push_back(heard[i]);
            }
        }
        ASSERT_FALSE(early.empty());
        ASSERT_FALSE(late.empty());
        std::ranges::nth_element(early, early.begin() + static_cast<std::ptrdiff_t>(early.size() / 2));
        std::ranges::nth_element(late, late.begin() + static_cast<std::ptrdiff_t>(late.size() / 2));
        EXPECT_NEAR(early[early.size() / 2], 330.0, 330.0 * 0.05);
        EXPECT_NEAR(late[late.size() / 2], 220.0, 220.0 * 0.05);
    }

    MAYAFLUX_TEST_WITH(TEST_F, ContourTransformerDeviceTest, EnergyMeasuredOnTheDeviceSwapsTheLevels, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        std::vector<double> source(2 * k_pitch_half);
        for (size_t i = 0; i < source.size(); ++i) {
            source[i] = (i < k_pitch_half ? 0.6 : 0.15) * std::sin(2.0 * std::numbers::pi * static_cast<double>(i) / 64.0);
        }
        ASSERT_GT(Yantra::StandardGpuEnergyAnalyzer::fitness(Yantra::DataIO { std::vector<Kakshya::DataVariant> { source } }), 1.0F)
            << "the sound must be long enough for the device to be chosen";

        const auto answer = ContourTransformer().apply_operation(Yantra::Datum<Kakshya::RegionGroup> { device_swapped(), make_audio_container(source) });

        ASSERT_EQ(answer.data.size(), 1U);
        const auto moved = std::get<std::vector<double>>(answer.data.front());
        EXPECT_NEAR(device_level(moved, 4000, 20000), device_level(source, 28000, 44000), 0.02 * device_level(source, 28000, 44000));
        EXPECT_NEAR(device_level(moved, 28000, 44000), device_level(source, 4000, 20000), 0.02 * device_level(source, 4000, 20000));
    }

    MAYAFLUX_TEST_WITH(TEST_F, ContourTransformerDeviceTest, ProjectionsOnTheDeviceSwapTheSpectralBalanceAndKeepThePower, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        std::vector<double> source(2 * k_pitch_half);
        for (size_t i = 0; i < source.size(); ++i) {
            const bool early = i < k_pitch_half;
            const auto t = static_cast<double>(i);
            source[i] = (early ? 0.5 : 0.05) * std::sin(2.0 * std::numbers::pi * t / 64.0)
                + (early ? 0.05 : 0.5) * std::sin(2.0 * std::numbers::pi * t / 8.0);
        }
        ContourStep step;
        step.quantity = ContourQuantity::PROJECTIONS;
        ContourTransformerConfig config;
        config.steps = { step };

        const auto answer = ContourTransformer(config).apply_operation(Yantra::Datum<Kakshya::RegionGroup> { device_swapped(), make_audio_container(source) });

        ASSERT_EQ(answer.data.size(), 1U);
        const auto moved = std::get<std::vector<double>>(answer.data.front());
        ASSERT_EQ(moved.size(), source.size());
        const double low = device_centroid(source, 4000, 20000);
        const double high = device_centroid(source, 28000, 44000);
        EXPECT_NEAR(device_centroid(moved, 4000, 20000), high, 0.05 * (high - low));
        EXPECT_NEAR(device_centroid(moved, 28000, 44000), low, 0.05 * (high - low));
        EXPECT_NEAR(device_level(moved, 4000, 20000), device_level(source, 4000, 20000), 0.03 * device_level(source, 4000, 20000));
    }

}
}
