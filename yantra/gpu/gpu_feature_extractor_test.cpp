#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/ComputeGrammar.hpp"
#include "MayaFlux/Yantra/Extractors/GpuFeatureExtractor.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Yantra::ExtractionMethod;
    using Yantra::FeatureExtractorConfig;
    using Yantra::StandardFeatureExtractor;
    using Yantra::StandardGpuFeatureExtractor;
    using FeatureInput = Yantra::Datum<std::vector<Kakshya::DataVariant>>;

    constexpr std::array<ExtractionMethod, 11> k_feature_methods {
        ExtractionMethod::HIGH_ENERGY_DATA, ExtractionMethod::PEAK_DATA, ExtractionMethod::OUTLIER_DATA,
        ExtractionMethod::HIGH_SPECTRAL_DATA, ExtractionMethod::ABOVE_MEAN_DATA, ExtractionMethod::OVERLAPPING_WINDOWS,
        ExtractionMethod::ZERO_CROSSING_DATA, ExtractionMethod::SILENCE_DATA, ExtractionMethod::ONSET_DATA,
        ExtractionMethod::ONSET_PIECES, ExtractionMethod::QUIET_PIECES
    };

    /** Quiet noise with a loud burst of its own level every few thousand samples. */
    std::vector<double> bursts(size_t count, uint64_t seed)
    {
        std::mt19937_64 engine(seed);
        std::uniform_real_distribution<double> noise(-1.0, 1.0);
        std::vector<double> out(count);
        for (size_t i = 0; i < count; ++i) {
            const bool loud = (i / 3000) % 2 == 1;
            const double level = loud ? 0.2 + 0.1 * static_cast<double>((i / 6000) % 5) : 0.002;
            out[i] = noise(engine) * level;
        }
        return out;
    }

    FeatureInput feature_input(size_t count, uint64_t seed)
    {
        return FeatureInput { std::vector<Kakshya::DataVariant> { bursts(count, seed), bursts(count, seed + 1) } };
    }

    FeatureExtractorConfig feature_settings(ExtractionMethod method, uint32_t window = 512, uint32_t hop = 256)
    {
        FeatureExtractorConfig config;
        config.method = method;
        config.window_size = window;
        config.hop_size = hop;
        config.energy_threshold = 0.05;
        config.spectral_threshold = 0.7;
        config.std_dev_threshold = 1.1;
        config.silence_threshold = 0.01;
        config.silence_min_duration = 1;
        config.onset_threshold = 0.25;
        config.onset_fft_window_size = window;
        config.peak_threshold = 0.3;
        return config;
    }

    void expect_matches_cpu(const FeatureExtractorConfig& config, const FeatureInput& input)
    {
        SCOPED_TRACE(::testing::Message() << "method " << static_cast<int>(static_cast<ExtractionMethod>(config.method))
                                          << " window " << config.window_size << " hop " << config.hop_size);
        StandardFeatureExtractor cpu(config);
        StandardGpuFeatureExtractor gpu(config);
        const auto got = gpu.apply_operation(input);
        const auto want = cpu.apply_operation(input);
        ASSERT_EQ(got.data.size(), want.data.size());
        for (size_t c = 0; c < want.data.size(); ++c) {
            EXPECT_EQ(got.data[c], want.data[c]) << "channel " << c << ": " << got.data[c].size()
                                                 << " samples against " << want.data[c].size();
        }
    }

    template <typename Fixture>
    class GpuFeatureExtractorTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(GpuFeatureExtractorTest, HardwareOptions);

    TYPED_TEST(GpuFeatureExtractorTest, EveryMethodCutsTheSameSamplesAsTheCpu)
    {
        const auto input = feature_input(40000, 921);
        for (const auto method : k_feature_methods) {
            expect_matches_cpu(feature_settings(method), input);
            expect_matches_cpu(feature_settings(method, 1024, 300), input);
        }
    }

    TYPED_TEST(GpuFeatureExtractorTest, AChannelShorterThanTheWindowMatchesTheCpu)
    {
        const auto input = feature_input(256, 922);
        for (const auto method : k_feature_methods) {
            expect_matches_cpu(feature_settings(method), input);
        }
    }

    TYPED_TEST(GpuFeatureExtractorTest, OnsetsAcrossSeveralChunksHaveNoSeam)
    {
        const auto input = feature_input(200000, 923);
        expect_matches_cpu(feature_settings(ExtractionMethod::ONSET_DATA, 64, 16), input);
        expect_matches_cpu(feature_settings(ExtractionMethod::ONSET_DATA, 2048, 64), input);
    }

    TYPED_TEST(GpuFeatureExtractorTest, TheBurstsAreFoundAsOnsets)
    {
        const auto input = feature_input(30000, 924);
        StandardGpuFeatureExtractor gpu(feature_settings(ExtractionMethod::ONSET_DATA));
        for (const auto& channel : gpu.apply_operation(input).data) {
            EXPECT_FALSE(channel.empty());
        }
    }

    TYPED_TEST(GpuFeatureExtractorTest, AGrammarPinnedToVulkanRunsEveryMethod)
    {
        const auto input = feature_input(20000, 925);
        for (const auto method : k_feature_methods) {
            const auto config = feature_settings(method);
            const auto pinned = Yantra::ComputationGrammar::Builder()
                                    .rule(method, config)
                                    .on(Yantra::targets::vulkan)
                                    .build();
            StandardFeatureExtractor cpu(config);
            EXPECT_EQ(pinned->process<std::vector<std::vector<double>>>(input, method).data,
                cpu.apply_operation(input).data)
                << static_cast<int>(method);
        }
    }

    MAYAFLUX_TEST_WITH(TEST, GpuFeatureExtractorDeclineTest, DeclinesOnlyWindowsItCannotTransform, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        const auto runs = [](ExtractionMethod method, uint32_t window, size_t samples = 10000) {
            return StandardGpuFeatureExtractor::runs_on_device(feature_settings(method, window, 1), samples);
        };

        EXPECT_TRUE(runs(ExtractionMethod::HIGH_ENERGY_DATA, 1000));
        EXPECT_FALSE(runs(ExtractionMethod::HIGH_SPECTRAL_DATA, 1000));
        EXPECT_FALSE(runs(ExtractionMethod::HIGH_SPECTRAL_DATA, 4096));
        EXPECT_FALSE(runs(ExtractionMethod::HIGH_SPECTRAL_DATA, 512, 300));
        EXPECT_TRUE(runs(ExtractionMethod::HIGH_SPECTRAL_DATA, 512, 256));
        EXPECT_FALSE(runs(ExtractionMethod::ONSET_DATA, 1000));
    }

    MAYAFLUX_TEST_WITH(TEST, GpuFeatureExtractorRegistryTest, IsAVulkanCandidateBesideTheCpuForEveryMethod, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        const auto registry = Yantra::make_default_registry();
        for (const auto method : k_feature_methods) {
            const auto found = registry.resolve(Yantra::ComputationSignature(method), nullptr);
            const auto on = [&](Yantra::Target target) {
                return std::ranges::count_if(found, [&](const auto& binding) { return binding.target == target; });
            };
            EXPECT_EQ(on(Yantra::targets::cpu), 5) << "data and container, each with samples and regions out, and the container with segments out";
            EXPECT_EQ(on(Yantra::targets::vulkan), 5);
        }
    }

} // namespace
} // namespace MayaFlux::Test
