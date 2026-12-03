#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Analyzers/GpuEnergyAnalyzer.hpp"
#include "MayaFlux/Yantra/ComputeGrammar.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Yantra::EnergyAnalysis;
    using Yantra::EnergyAnalyzerConfig;
    using Yantra::EnergyMethod;
    using Yantra::StandardEnergyAnalyzer;
    using Yantra::StandardGpuEnergyAnalyzer;
    using EnergyInput = Yantra::Datum<std::vector<Kakshya::DataVariant>>;

    constexpr std::array<EnergyMethod, 7> k_energy_methods {
        EnergyMethod::RMS, EnergyMethod::PEAK, EnergyMethod::SPECTRAL, EnergyMethod::ZERO_CROSSING,
        EnergyMethod::HARMONIC, EnergyMethod::POWER, EnergyMethod::DYNAMIC_RANGE
    };

    std::vector<double> energy_noise(size_t count, uint64_t seed)
    {
        std::mt19937_64 engine(seed);
        std::uniform_real_distribution<double> distribution(-0.9, 0.9);
        std::vector<double> out(count);
        for (auto& value : out) {
            value = distribution(engine);
        }
        return out;
    }

    EnergyInput energy_input(size_t count, uint64_t seed)
    {
        return EnergyInput { std::vector<Kakshya::DataVariant> { energy_noise(count, seed), energy_noise(count, seed + 1) } };
    }

    EnergyAnalyzerConfig energy_settings(EnergyMethod method, uint32_t window, uint32_t hop)
    {
        EnergyAnalyzerConfig config;
        config.method = method;
        config.window_size = window;
        config.hop_size = hop;
        config.classification_enabled = true;
        return config;
    }

    void expect_same_analysis(const EnergyAnalysis& got, const EnergyAnalysis& want)
    {
        ASSERT_EQ(got.channels.size(), want.channels.size());
        for (size_t c = 0; c < want.channels.size(); ++c) {
            const auto& g = got.channels[c];
            const auto& w = want.channels[c];
            ASSERT_EQ(g.energy_values.size(), w.energy_values.size()) << "channel " << c;
            size_t wrong = 0;
            size_t first = w.energy_values.size();
            for (size_t i = 0; i < w.energy_values.size(); ++i) {
                const double expected = w.energy_values[i];
                const bool same = g.energy_values[i] == expected
                    || std::abs(g.energy_values[i] - expected) <= 1.0e-9 * (1.0 + std::abs(expected));
                if (!same) {
                    first = std::min(first, i);
                    ++wrong;
                }
            }
            EXPECT_EQ(wrong, 0U) << "channel " << c << ": " << wrong << " windows differ, the first " << first;
            EXPECT_EQ(g.event_positions, w.event_positions) << "channel " << c;
            EXPECT_EQ(g.window_positions, w.window_positions) << "channel " << c;
            EXPECT_EQ(g.classifications, w.classifications) << "channel " << c;
        }
    }

    void expect_matches_cpu(const EnergyAnalyzerConfig& config, const EnergyInput& input)
    {
        SCOPED_TRACE(::testing::Message() << "method " << static_cast<int>(static_cast<EnergyMethod>(config.method))
                                          << " window " << config.window_size << " hop " << config.hop_size);
        StandardEnergyAnalyzer cpu(config);
        StandardGpuEnergyAnalyzer gpu(config);
        expect_same_analysis(gpu.analyze_energy(input), cpu.analyze_energy(input));
    }

    template <typename Fixture>
    class GpuEnergyAnalyzerTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(GpuEnergyAnalyzerTest, HardwareOptions);

    TYPED_TEST(GpuEnergyAnalyzerTest, EveryMethodMatchesTheCpuAcrossWindows)
    {
        const auto input = energy_input(6000, 401);
        for (const auto method : k_energy_methods) {
            for (const auto& [window, hop] : std::vector<std::pair<uint32_t, uint32_t>> {
                     { 256, 128 }, { 1024, 1024 }, { 64, 17 }, { 2048, 300 }, { 2, 1 } }) {
                expect_matches_cpu(energy_settings(method, window, hop), input);
            }
        }
    }

    TYPED_TEST(GpuEnergyAnalyzerTest, TheTimeMethodsTakeAWindowThatIsNotAPowerOfTwo)
    {
        const auto input = energy_input(5000, 402);
        for (const auto method : { EnergyMethod::RMS, EnergyMethod::PEAK, EnergyMethod::ZERO_CROSSING,
                 EnergyMethod::POWER, EnergyMethod::DYNAMIC_RANGE }) {
            expect_matches_cpu(energy_settings(method, 1000, 333), input);
            expect_matches_cpu(energy_settings(method, 3000, 700), input);
        }
    }

    TYPED_TEST(GpuEnergyAnalyzerTest, MoreWindowsThanOneChunkHoldsHaveNoSeam)
    {
        const auto input = energy_input(40000, 403);
        for (const auto method : k_energy_methods) {
            expect_matches_cpu(energy_settings(method, 32, 4), input);
        }
    }

    TYPED_TEST(GpuEnergyAnalyzerTest, OneInstanceFollowsChangesOfMethodWindowAndLength)
    {
        StandardGpuEnergyAnalyzer gpu;
        for (const auto& config : { energy_settings(EnergyMethod::SPECTRAL, 1024, 512),
                 energy_settings(EnergyMethod::HARMONIC, 256, 128),
                 energy_settings(EnergyMethod::RMS, 256, 128),
                 energy_settings(EnergyMethod::SPECTRAL, 256, 128),
                 energy_settings(EnergyMethod::ZERO_CROSSING, 512, 100) }) {
            for (const size_t length : { size_t { 8000 }, size_t { 1500 } }) {
                const auto input = energy_input(length, 404 + length);
                gpu.set_config(config);
                StandardEnergyAnalyzer cpu(config);
                expect_same_analysis(gpu.analyze_energy(input), cpu.analyze_energy(input));
            }
        }
    }

    TYPED_TEST(GpuEnergyAnalyzerTest, SilenceMatchesTheCpuIncludingItsInfiniteRange)
    {
        const EnergyInput silence { std::vector<Kakshya::DataVariant> { std::vector<double>(2000, 0.0) } };
        for (const auto method : k_energy_methods) {
            expect_matches_cpu(energy_settings(method, 256, 128), silence);
        }
    }

    TYPED_TEST(GpuEnergyAnalyzerTest, AGrammarPinnedToVulkanRunsEveryMethodAndLeavesOddWindowsToTheCpu)
    {
        const auto input = energy_input(20000, 405);
        for (const auto method : k_energy_methods) {
            const auto config = energy_settings(method, 512, 256);
            const auto pinned = Yantra::ComputationGrammar::Builder()
                                    .rule(method, config)
                                    .on(Yantra::targets::vulkan)
                                    .build();
            StandardEnergyAnalyzer cpu(config);
            const auto got = pinned->process<Eigen::MatrixXd>(input, method);
            const auto want = cpu.apply_operation(input);
            EXPECT_TRUE(got.data.isApprox(want.data, 1.0e-9)) << static_cast<int>(method);
        }

        const auto odd = energy_settings(EnergyMethod::SPECTRAL, 1000, 500);
        const auto grammar = Yantra::ComputationGrammar::Builder().rule(EnergyMethod::SPECTRAL, odd).build();
        StandardEnergyAnalyzer cpu(odd);
        const auto got = grammar->process<Eigen::MatrixXd>(input, EnergyMethod::SPECTRAL);
        EXPECT_TRUE(got.data.isApprox(cpu.apply_operation(input).data, 1.0e-12));
    }

    MAYAFLUX_TEST_WITH(TEST, GpuEnergyAnalyzerDeclineTest, DeclinesOnlyWhatTheDeviceCannotRun, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        const auto runs = [](EnergyMethod method, uint32_t window) {
            return StandardGpuEnergyAnalyzer::runs_on_device(energy_settings(method, window, 1));
        };

        EXPECT_TRUE(runs(EnergyMethod::RMS, 1000));
        EXPECT_TRUE(runs(EnergyMethod::POWER, 1U << 16));
        EXPECT_FALSE(runs(EnergyMethod::RMS, 1));
        EXPECT_TRUE(runs(EnergyMethod::SPECTRAL, 2048));
        EXPECT_FALSE(runs(EnergyMethod::SPECTRAL, 1000));
        EXPECT_FALSE(runs(EnergyMethod::SPECTRAL, 4096));
        EXPECT_FALSE(runs(EnergyMethod::HARMONIC, 768));
    }

    MAYAFLUX_TEST_WITH(TEST, GpuEnergyAnalyzerRegistryTest, IsAVulkanCandidateBesideTheCpuForEveryMethod, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        const auto registry = Yantra::make_default_registry();
        for (const auto method : k_energy_methods) {
            const auto found = registry.resolve(Yantra::ComputationSignature(method), nullptr);
            const auto on = [&](Yantra::Target target) {
                return std::ranges::count_if(found, [&](const auto& binding) { return binding.target == target; });
            };
            EXPECT_EQ(on(Yantra::targets::cpu), 2);
            EXPECT_EQ(on(Yantra::targets::vulkan), 2);
        }
    }

} // namespace
} // namespace MayaFlux::Test
