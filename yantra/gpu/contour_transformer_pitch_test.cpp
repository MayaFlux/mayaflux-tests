#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/audio_container.hpp"
#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Kinesis/Discrete/Resample.hpp"
#include "MayaFlux/Yantra/Analyzers/PitchAnalyzer.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/ContourTransformer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::swiftf0_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::Granular::ContourTransformer;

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

    TEST_F(ContourTransformerPitchTest, SwappedGrainsSwapThePitchesAndKeepTheTimesWhereTheyAre)
    {
        std::vector<double> source(2 * k_pitch_half, 0.0);
        voice(source, 0, k_pitch_half, 220.0);
        voice(source, k_pitch_half, 2 * k_pitch_half, 330.0);
        const auto container = make_audio_container(source);
        Kakshya::RegionGroup swapped("grains");
        swapped.add_region(Kakshya::Region::audio_span(k_pitch_half, 2 * k_pitch_half - 1, 0, 0));
        swapped.add_region(Kakshya::Region::audio_span(0, k_pitch_half - 1, 0, 0));

        const auto answer = ContourTransformer().apply_operation(Yantra::Datum<Kakshya::RegionGroup> { swapped, container });

        ASSERT_EQ(answer.data.size(), 1U);
        const auto moved = std::get<std::vector<double>>(answer.data.front());
        ASSERT_EQ(moved.size(), source.size());
        EXPECT_NEAR(heard_frequency(moved, 4000, 20000), 330.0, 330.0 * 0.05);
        EXPECT_NEAR(heard_frequency(moved, 28000, 44000), 220.0, 220.0 * 0.05);
    }

}
}
