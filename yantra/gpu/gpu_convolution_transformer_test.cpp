#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/ComputeGrammar.hpp"
#include "MayaFlux/Yantra/Transformers/GpuConvolutionTransformer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Yantra::ConvolutionOperation;
    using Yantra::ConvolutionTransformer;
    using Yantra::ConvolutionTransformerConfig;
    using Yantra::GpuConvolutionTransformer;
    using ConvolutionDatum = Yantra::Datum<std::vector<Kakshya::DataVariant>>;

    constexpr std::array<ConvolutionOperation, 5> k_convolution_members {
        ConvolutionOperation::DIRECT_CONVOLUTION, ConvolutionOperation::CROSS_CORRELATION,
        ConvolutionOperation::MATCHED_FILTER, ConvolutionOperation::DECONVOLUTION,
        ConvolutionOperation::AUTO_CORRELATION
    };

    std::vector<double> convolution_noise(size_t count, uint64_t seed)
    {
        std::mt19937_64 engine(seed);
        std::uniform_real_distribution<double> distribution(-0.5, 0.5);
        std::vector<double> out(count);
        for (auto& value : out) {
            value = distribution(engine);
        }
        return out;
    }

    ConvolutionDatum convolution_input(size_t count, uint64_t seed)
    {
        return ConvolutionDatum { std::vector<Kakshya::DataVariant> {
            convolution_noise(count, seed), convolution_noise(count, seed + 1) } };
    }

    ConvolutionTransformerConfig convolution_settings(ConvolutionOperation operation, size_t kernel, bool normalize = true)
    {
        ConvolutionTransformerConfig config;
        config.operation = operation;
        config.impulse_response = convolution_noise(kernel, 901);
        config.template_signal = convolution_noise(kernel, 902);
        config.reference_signal = convolution_noise(kernel, 903);
        config.normalize = normalize;
        config.regularization = 1.0e-2;
        return config;
    }

    void expect_matches_cpu(const ConvolutionTransformerConfig& config, const ConvolutionDatum& input)
    {
        SCOPED_TRACE(::testing::Message() << "operation " << static_cast<int>(static_cast<ConvolutionOperation>(config.operation))
                                          << " kernel " << config.impulse_response.size() << " normalize " << config.normalize);
        ConvolutionTransformer<> cpu(config);
        GpuConvolutionTransformer<> gpu(config);
        const auto got = gpu.apply_operation(input);
        const auto want = cpu.apply_operation(input);
        ASSERT_EQ(got.data.size(), want.data.size());
        for (size_t c = 0; c < want.data.size(); ++c) {
            const auto& g = std::get<std::vector<double>>(got.data[c]);
            const auto& w = std::get<std::vector<double>>(want.data[c]);
            ASSERT_EQ(g.size(), w.size()) << "channel " << c;
            double scale = 1.0;
            for (const double value : w) {
                scale = std::max(scale, std::abs(value));
            }
            size_t wrong = 0;
            size_t first = w.size();
            for (size_t i = 0; i < w.size(); ++i) {
                if (!(std::abs(g[i] - w[i]) <= 1.0e-8 * scale)) {
                    first = std::min(first, i);
                    ++wrong;
                }
            }
            EXPECT_EQ(wrong, 0U) << "channel " << c << ": " << wrong << " of " << w.size() << " differ, the first at " << first;
        }
    }

    template <typename Fixture>
    class GpuConvolutionTransformerTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(GpuConvolutionTransformerTest, HardwareOptions);

    TYPED_TEST(GpuConvolutionTransformerTest, EveryMemberMatchesTheCpuForShortAndLongKernels)
    {
        for (const size_t length : { size_t { 100 }, size_t { 5000 } }) {
            const auto input = convolution_input(length, 911);
            for (const auto operation : k_convolution_members) {
                for (const size_t kernel : { size_t { 1 }, size_t { 3 }, size_t { 1000 } }) {
                    expect_matches_cpu(convolution_settings(operation, kernel), input);
                    expect_matches_cpu(convolution_settings(operation, kernel, false), input);
                }
            }
        }
    }

    TYPED_TEST(GpuConvolutionTransformerTest, TransformsOfAnOddAndAnEvenNumberOfPassesBothLandInOrder)
    {
        for (const size_t length : { size_t { 200 }, size_t { 400 }, size_t { 30000 }, size_t { 60000 } }) {
            expect_matches_cpu(convolution_settings(ConvolutionOperation::DIRECT_CONVOLUTION, 31),
                convolution_input(length, 912));
        }
    }

    TYPED_TEST(GpuConvolutionTransformerTest, OneInstanceFollowsChangesOfOperationAndLength)
    {
        GpuConvolutionTransformer<> gpu;
        for (const size_t length : { size_t { 9000 }, size_t { 300 }, size_t { 4000 } }) {
            for (const auto operation : k_convolution_members) {
                const auto config = convolution_settings(operation, 64, false);
                const auto input = convolution_input(length, 913 + length);
                gpu.set_config(config);
                ConvolutionTransformer<> cpu(config);
                const auto got = gpu.apply_operation(input);
                const auto want = cpu.apply_operation(input);
                const auto& g = std::get<std::vector<double>>(got.data[1]);
                const auto& w = std::get<std::vector<double>>(want.data[1]);
                ASSERT_EQ(g.size(), w.size());
                for (size_t i = 0; i < w.size(); ++i) {
                    ASSERT_NEAR(g[i], w[i], 1.0e-7) << "operation " << static_cast<int>(operation) << " at " << i;
                }
            }
        }
    }

    TYPED_TEST(GpuConvolutionTransformerTest, DeconvolutionDropsTheBinsBelowItsRegularisation)
    {
        auto config = convolution_settings(ConvolutionOperation::DECONVOLUTION, 8);
        config.impulse_response = { 1.0, 1.0 };
        config.regularization = 0.5;
        expect_matches_cpu(config, convolution_input(2000, 914));
    }

    TYPED_TEST(GpuConvolutionTransformerTest, SilenceStaysSilentUnderNormalisation)
    {
        const ConvolutionDatum silence { std::vector<Kakshya::DataVariant> { std::vector<double>(3000, 0.0) } };
        for (const auto operation : k_convolution_members) {
            expect_matches_cpu(convolution_settings(operation, 40), silence);
        }
    }

    TYPED_TEST(GpuConvolutionTransformerTest, AGrammarPinnedToVulkanRunsEveryMember)
    {
        const auto input = convolution_input(3000, 915);
        for (const auto operation : k_convolution_members) {
            const auto config = convolution_settings(operation, 16);
            const auto pinned = Yantra::ComputationGrammar::Builder()
                                    .rule(operation, config)
                                    .on(Yantra::targets::vulkan)
                                    .build();
            ConvolutionTransformer<> cpu(config);
            const auto got = pinned->process(input);
            const auto want = cpu.apply_operation(input);
            const auto& g = std::get<std::vector<double>>(got.data[0]);
            const auto& w = std::get<std::vector<double>>(want.data[0]);
            ASSERT_EQ(g.size(), w.size());
            for (size_t i = 0; i < w.size(); ++i) {
                ASSERT_NEAR(g[i], w[i], 1.0e-8) << "operation " << static_cast<int>(operation) << " at " << i;
            }
        }
    }

    MAYAFLUX_TEST_WITH(TEST, GpuConvolutionTransformerDeclineTest, DeclinesOnlyTransformsPastTheLargest, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        constexpr size_t largest = Yantra::ConvolutionChain::max_points;
        const auto runs = [](ConvolutionOperation operation, size_t samples) {
            return GpuConvolutionTransformer<>::runs_on_device(convolution_settings(operation, 3), samples);
        };

        EXPECT_TRUE(runs(ConvolutionOperation::DIRECT_CONVOLUTION, largest - 2));
        EXPECT_FALSE(runs(ConvolutionOperation::DIRECT_CONVOLUTION, largest - 1));
        EXPECT_TRUE(runs(ConvolutionOperation::AUTO_CORRELATION, largest / 2));
        EXPECT_FALSE(runs(ConvolutionOperation::AUTO_CORRELATION, largest / 2 + 1));
        EXPECT_TRUE(runs(ConvolutionOperation::DECONVOLUTION, 0));
        EXPECT_EQ(Yantra::ConvolutionChain::points_for(10, 3), 256U);
    }

    MAYAFLUX_TEST_WITH(TEST, GpuConvolutionTransformerRegistryTest, IsAVulkanCandidateBesideTheCpuForEveryMember, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        const auto registry = Yantra::make_default_registry();
        for (const auto operation : k_convolution_members) {
            const auto found = registry.resolve(Yantra::ComputationSignature(operation), nullptr);
            const auto on = [&](Yantra::Target target) {
                return std::ranges::count_if(found, [&](const auto& binding) { return binding.target == target; });
            };
            EXPECT_EQ(on(Yantra::targets::cpu), 1);
            EXPECT_EQ(on(Yantra::targets::vulkan), 1);
        }
    }

} // namespace
} // namespace MayaFlux::Test
