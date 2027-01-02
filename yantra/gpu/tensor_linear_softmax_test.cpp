#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Executors/ShaderExecutionContext.hpp"
#include "MayaFlux/Yantra/Executors/TensorKernels/Stages.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Yantra::GpuBufferBinding;
    using Yantra::TensorKernels::Activation;
    using Yantra::TensorKernels::linear_stage;
    using Yantra::TensorKernels::softmax_rows_stage;

    constexpr uint32_t first = 0;
    constexpr uint32_t second = 1;
    constexpr uint32_t third = 2;
    constexpr uint32_t fourth = 3;

    std::vector<float> kernel_values(size_t count, uint32_t seed, float low, float high)
    {
        std::mt19937 engine(seed);
        std::uniform_real_distribution<float> draw(low, high);
        std::vector<float> out(count);
        for (auto& value : out) {
            value = draw(engine);
        }
        return out;
    }

    float kernel_activate(Activation activation, float x)
    {
        switch (activation) {
        case Activation::Relu:
            return std::max(x, 0.0F);
        case Activation::Sigmoid:
            return 1.0F / (1.0F + std::exp(-x));
        case Activation::Gelu:
            return 0.5F * x * (1.0F + std::erf(x / std::sqrt(2.0F)));
        default:
            return x;
        }
    }

    template <typename Fixture>
    class TensorLinearGpuTest : public Fixture { };

    template <typename Fixture>
    class TensorSoftmaxRowsGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(TensorLinearGpuTest, HardwareOptions);
    TYPED_TEST_SUITE(TensorSoftmaxRowsGpuTest, HardwareOptions);

    void expect_linear_agrees(uint32_t in, uint32_t out, uint32_t n, bool with_bias, Activation activation, uint32_t seed)
    {
        Yantra::ShaderExecutionContext<> context(
            Yantra::GpuComputeConfig { .shader_path = Yantra::TensorKernels::linear_shader, .workgroup_size = { 16, 16, 1 }, .push_constant_size = sizeof(Yantra::TensorKernels::LinearPC) },
            std::vector<Yantra::GpuBufferBinding> {}, "LinearTest", true);
        ASSERT_TRUE(context.ensure_gpu_ready());
        constexpr auto type = GpuBufferBinding::ElementType::FLOAT32;
        context.ensure_shared_buffer(0, first, static_cast<size_t>(in) * n, type);
        context.ensure_shared_buffer(0, second, static_cast<size_t>(out) * in, type);
        context.ensure_shared_buffer(0, third, out, type);
        context.ensure_shared_buffer(0, fourth, static_cast<size_t>(out) * n, type);

        const auto input = kernel_values(static_cast<size_t>(in) * n, seed, -1.0F, 1.0F);
        const auto weight = kernel_values(static_cast<size_t>(out) * in, seed + 1, -1.0F, 1.0F);
        const auto offset = kernel_values(out, seed + 2, -1.0F, 1.0F);
        context.upload_shared_raw(0, first, reinterpret_cast<const uint8_t*>(input.data()), input.size() * sizeof(float));
        context.upload_shared_raw(0, second, reinterpret_cast<const uint8_t*>(weight.data()), weight.size() * sizeof(float));
        context.upload_shared_raw(0, third, reinterpret_cast<const uint8_t*>(offset.data()), offset.size() * sizeof(float));

        context.record_stages({ linear_stage(in, out, context.shared_buffer_address(0, first), context.shared_buffer_address(0, second),
            with_bias ? context.shared_buffer_address(0, third) : 0, context.shared_buffer_address(0, fourth), n, activation) });
        std::vector<float> got(static_cast<size_t>(out) * n);
        context.download_shared(0, fourth, got.data(), got.size() * sizeof(float));

        for (uint32_t row = 0; row < out; ++row) {
            for (uint32_t col = 0; col < n; ++col) {
                double acc = with_bias ? offset[row] : 0.0;
                for (uint32_t k = 0; k < in; ++k) {
                    acc += static_cast<double>(weight[static_cast<size_t>(row) * in + k]) * input[static_cast<size_t>(k) * n + col];
                }
                const float want = kernel_activate(activation, static_cast<float>(acc));
                ASSERT_NEAR(got[static_cast<size_t>(row) * n + col], want, 2.0e-4F * std::max(1.0F, std::abs(want)))
                    << "row " << row << " col " << col << " of " << out << "x" << n << " over " << in;
            }
        }
    }

    TYPED_TEST(TensorLinearGpuTest, ALayerTheSizeOfATransformerBlockAgreesWithTheHost)
    {
        expect_linear_agrees(384, 384, 97, true, Activation::None, 1);
        expect_linear_agrees(384, 1536, 97, true, Activation::Gelu, 2);
        expect_linear_agrees(1536, 384, 65, true, Activation::None, 3);
    }

    TYPED_TEST(TensorLinearGpuTest, SizesThatAreNotMultiplesOfTheTileAgreeWithTheHost)
    {
        expect_linear_agrees(33, 70, 5, true, Activation::None, 4);
        expect_linear_agrees(17, 130, 200, false, Activation::Relu, 5);
        expect_linear_agrees(1, 1, 1, true, Activation::None, 6);
        expect_linear_agrees(16, 64, 64, false, Activation::Sigmoid, 7);
        expect_linear_agrees(15, 63, 65, true, Activation::None, 8);
    }

    TYPED_TEST(TensorLinearGpuTest, AFewColumnsSuchAsOneTokenAgreeWithTheHost)
    {
        uint32_t seed = 20;
        for (const uint32_t columns : { 1U, 2U, 3U, 4U, 5U }) {
            expect_linear_agrees(576, 192, columns, false, Activation::None, ++seed);
            expect_linear_agrees(70, 33, columns, true, Activation::Gelu, ++seed);
            expect_linear_agrees(3, 130, columns, true, Activation::Sigmoid, ++seed);
        }
        expect_linear_agrees(64, 70000, 1, true, Activation::Relu, 40);
    }

    TYPED_TEST(TensorLinearGpuTest, ALayerThatCannotRunIsRefusedBeforeAnythingIsRecorded)
    {
        EXPECT_THROW(static_cast<void>(linear_stage(0, 4, 1, 1, 0, 1, 4)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(linear_stage(4, 0, 1, 1, 0, 1, 4)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(linear_stage(4, 4, 1, 1, 0, 1, 0)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(linear_stage(4, 4, 1, 1, 0, 1, 4, Activation::Log)), std::invalid_argument);
    }

    void expect_softmax_rows_agree(uint32_t rows, uint32_t extent, float low, float high, uint32_t seed)
    {
        Yantra::ShaderExecutionContext<> context(
            Yantra::GpuComputeConfig { .shader_path = Yantra::TensorKernels::softmax_rows_shader, .workgroup_size = { Yantra::TensorKernels::softmax_rows_workgroup, 1, 1 }, .push_constant_size = sizeof(Yantra::TensorKernels::SoftmaxRowsPC) },
            std::vector<Yantra::GpuBufferBinding> {}, "SoftmaxRowsTest", true);
        ASSERT_TRUE(context.ensure_gpu_ready());
        const size_t count = static_cast<size_t>(rows) * extent;
        context.ensure_shared_buffer(0, first, count, GpuBufferBinding::ElementType::FLOAT32);

        const auto values = kernel_values(count, seed, low, high);
        context.upload_shared_raw(0, first, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
        context.record_stages({ softmax_rows_stage(context.shared_buffer_address(0, first), rows, extent) });
        std::vector<float> got(count);
        context.download_shared(0, first, got.data(), got.size() * sizeof(float));

        for (uint32_t row = 0; row < rows; ++row) {
            const float* in = values.data() + static_cast<size_t>(row) * extent;
            const float peak = *std::max_element(in, in + extent);
            double total = 0.0;
            for (uint32_t i = 0; i < extent; ++i) {
                total += std::exp(static_cast<double>(in[i] - peak));
            }
            double sum = 0.0;
            for (uint32_t i = 0; i < extent; ++i) {
                const auto want = static_cast<float>(std::exp(static_cast<double>(in[i] - peak)) / total);
                const float have = got[static_cast<size_t>(row) * extent + i];
                ASSERT_NEAR(have, want, 1.0e-5F + 1.0e-4F * want) << "row " << row << " value " << i << " of " << extent;
                sum += have;
            }
            ASSERT_NEAR(sum, 1.0, 1.0e-4) << "row " << row;
        }
    }

    TYPED_TEST(TensorSoftmaxRowsGpuTest, RowsOfEveryLengthAroundTheWorkgroupAgreeWithTheHostAndSumToOne)
    {
        for (const uint32_t extent : { 1U, 2U, 5U, 64U, 255U, 256U, 257U, 512U, 778U, 2500U }) {
            expect_softmax_rows_agree(7, extent, -4.0F, 4.0F, extent);
        }
    }

    TYPED_TEST(TensorSoftmaxRowsGpuTest, ValuesFarFromZeroDoNotOverflowBecauseTheRowsLargestIsTakenFirst)
    {
        expect_softmax_rows_agree(5, 300, 60.0F, 90.0F, 11);
        expect_softmax_rows_agree(5, 300, -90.0F, -60.0F, 12);
    }

    TYPED_TEST(TensorSoftmaxRowsGpuTest, ManyRowsAreSpreadAcrossTheWorkgroupGrid)
    {
        expect_softmax_rows_agree(4668, 778, -3.0F, 3.0F, 13);
    }

    TYPED_TEST(TensorSoftmaxRowsGpuTest, AnEmptyMatrixIsRefusedBeforeAnythingIsRecorded)
    {
        EXPECT_THROW(static_cast<void>(softmax_rows_stage(1, 0, 4)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(softmax_rows_stage(1, 4, 0)), std::invalid_argument);
    }

    template <typename Fixture>
    class TensorRowStatsGpuTest : public Fixture { };
    TYPED_TEST_SUITE(TensorRowStatsGpuTest, HardwareOptions);

    void expect_row_stats_agree(uint32_t outer, uint32_t extent, uint32_t inner, uint32_t seed, bool centred = true)
    {
        Yantra::ShaderExecutionContext<> context(
            Yantra::GpuComputeConfig { .shader_path = Yantra::TensorKernels::normalize_rows_shader, .workgroup_size = { Yantra::TensorKernels::normalize_rows_workgroup, 1, 1 }, .push_constant_size = sizeof(Yantra::TensorKernels::NormalizePC) },
            std::vector<Yantra::GpuBufferBinding> {}, "RowStatsTest", true);
        ASSERT_TRUE(context.ensure_gpu_ready());
        constexpr auto type = GpuBufferBinding::ElementType::FLOAT32;
        const size_t count = static_cast<size_t>(outer) * extent * inner;
        const size_t rows = static_cast<size_t>(outer) * inner;
        context.ensure_shared_buffer(0, first, count, type);
        context.ensure_shared_buffer(0, second, 2 * rows, type);

        const auto values = kernel_values(count, seed, 3.0F, 5.0F);
        context.upload_shared_raw(0, first, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
        context.record_stages({ Yantra::TensorKernels::normalize_stats_stage(
            context.shared_buffer_address(0, first), context.shared_buffer_address(0, second), outer, extent, inner, 1.0e-5F, centred) });
        std::vector<float> got(2 * rows);
        context.download_shared(0, second, got.data(), got.size() * sizeof(float));

        for (uint32_t o = 0; o < outer; ++o) {
            for (uint32_t i = 0; i < inner; ++i) {
                const auto value = [&](uint32_t l) { return static_cast<double>(values[(static_cast<size_t>(o) * extent + l) * inner + i]); };
                double mean = 0.0;
                for (uint32_t l = 0; l < extent; ++l) {
                    mean += value(l);
                }
                mean = centred ? mean / extent : 0.0;
                double square = 0.0;
                for (uint32_t l = 0; l < extent; ++l) {
                    square += (value(l) - mean) * (value(l) - mean);
                }
                const size_t row = static_cast<size_t>(o) * inner + i;
                const double scale = 1.0 / std::sqrt(square / extent + 1.0e-5);
                ASSERT_NEAR(got[2 * row], mean, 1.0e-5 * std::abs(mean)) << "mean of row " << row << " of extent " << extent;
                ASSERT_NEAR(got[2 * row + 1], scale, 1.0e-3 * scale) << "scale of row " << row << " of extent " << extent;
            }
        }
    }

    TYPED_TEST(TensorRowStatsGpuTest, LongRowsAwayFromZeroKeepTheirMeanAndSpreadOnEitherSideOfTheWorkgroup)
    {
        using Yantra::TensorKernels::normalize_long_row;
        expect_row_stats_agree(32, normalize_long_row, 1, 21);
        expect_row_stats_agree(3, normalize_long_row + 255, 1, 22);
        expect_row_stats_agree(2, 98304, 1, 23);
        expect_row_stats_agree(2, 5001, 3, 24);
    }

    TYPED_TEST(TensorRowStatsGpuTest, AFewRowsAndRowsThatKeepTheirMeanAgreeWithTheHost)
    {
        expect_row_stats_agree(1, 576, 1, 25);
        expect_row_stats_agree(2, 300, 2, 26);
        for (const bool centred : { false, true }) {
            expect_row_stats_agree(1, 576, 1, 27, centred);
            expect_row_stats_agree(16, 64, 5, 28, centred);
            expect_row_stats_agree(2, 5001, 3, 29, centred);
        }
    }

} // namespace
} // namespace MayaFlux::Test
