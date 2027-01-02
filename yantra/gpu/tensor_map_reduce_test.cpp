#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Executors/ShaderExecutionContext.hpp"
#include "MayaFlux/Yantra/Executors/TensorKernels/Stages.hpp"
#include "MayaFlux/Yantra/Inference/WeightPacking.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Portal::Graphics::KernelOp;
    using Yantra::GpuBufferBinding;
    using Yantra::TensorKernels::Activation;
    using Yantra::TensorKernels::map_stage;
    using Yantra::TensorKernels::reduce_stage;

    class MapReduceBuffers {
    public:
        static constexpr uint32_t source = 0;
        static constexpr uint32_t destination = 1;

        explicit MapReduceBuffers(size_t count)
            : context(Yantra::GpuComputeConfig { .shader_path = Yantra::TensorKernels::map_shader, .workgroup_size = { Yantra::TensorKernels::element_workgroup, 1, 1 }, .push_constant_size = sizeof(Yantra::TensorKernels::MapPC) },
                  std::vector<Yantra::GpuBufferBinding> {}, "MapReduce", true)
            , m_count(count)
        {
            EXPECT_TRUE(context.ensure_gpu_ready());
            context.ensure_shared_buffer(0, source, count, GpuBufferBinding::ElementType::FLOAT32);
            context.ensure_shared_buffer(0, destination, count, GpuBufferBinding::ElementType::FLOAT32);
        }

        void load(uint32_t buffer, const std::vector<float>& values)
        {
            context.upload_shared_raw(0, buffer, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
        }

        std::vector<float> read(uint32_t buffer)
        {
            std::vector<float> out(m_count);
            context.download_shared(0, buffer, out.data(), out.size() * sizeof(float));
            return out;
        }

        uint64_t at(uint32_t buffer, size_t element = 0) const
        {
            return context.shared_buffer_address(0, buffer) + element * sizeof(float);
        }

        Yantra::ShaderExecutionContext<> context;

    private:
        size_t m_count;
    };

    std::vector<float> map_reduce_values(size_t count, uint32_t seed, float low, float high)
    {
        std::mt19937 engine(seed);
        std::uniform_real_distribution<float> draw(low, high);
        std::vector<float> out(count);
        for (auto& value : out)
            value = draw(engine);
        return out;
    }

    template <typename Fixture>
    class MapReduceGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(MapReduceGpuTest, HardwareOptions);

    TYPED_TEST(MapReduceGpuTest, AStridedMapFromUnalignedAddressesTouchesOnlyItsRuns)
    {
        constexpr uint32_t rows = 37;
        constexpr uint32_t inner = 5;
        constexpr uint32_t from = 9;
        constexpr uint32_t to = 7;
        constexpr size_t count = 400;
        MapReduceBuffers buffers(count);
        const auto values = map_reduce_values(count, 1, -3.0F, 3.0F);
        buffers.load(MapReduceBuffers::source, values);
        buffers.load(MapReduceBuffers::destination, std::vector<float>(count, 99.0F));

        buffers.context.record_stages({ map_stage(buffers.at(MapReduceBuffers::source, 3), buffers.at(MapReduceBuffers::destination, 1),
            rows, inner, from, to, Activation::Relu, 2.0F, -1.0F) });
        const auto got = buffers.read(MapReduceBuffers::destination);

        std::vector<float> want(count, 99.0F);
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t i = 0; i < inner; ++i)
                want[1 + r * to + i] = std::max(values[3 + r * from + i] * 2.0F - 1.0F, 0.0F);
        for (size_t i = 0; i < count; ++i)
            ASSERT_FLOAT_EQ(got[i], want[i]) << i;
    }

    TYPED_TEST(MapReduceGpuTest, EveryFunctionAgreesWithTheHostAndAMapMayBeInPlace)
    {
        constexpr uint32_t count = 1000;
        MapReduceBuffers buffers(count);
        const auto values = map_reduce_values(count, 2, 0.001F, 4.0F);

        const std::vector<std::pair<Activation, std::function<float(float)>>> cases {
            { Activation::None, [](float x) { return x; } },
            { Activation::Relu, [](float x) { return std::max(x, 0.0F); } },
            { Activation::Sigmoid, [](float x) { return 1.0F / (1.0F + std::exp(-x)); } },
            { Activation::Gelu, [](float x) { return 0.5F * x * (1.0F + std::erf(x / std::sqrt(2.0F))); } },
            { Activation::Log, [](float x) { return std::log(x); } },
            { Activation::Exp, [](float x) { return std::exp(x); } },
        };
        for (const auto& [function, host] : cases) {
            buffers.load(MapReduceBuffers::source, values);
            buffers.context.record_stages({ map_stage(buffers.at(MapReduceBuffers::source), buffers.at(MapReduceBuffers::source),
                1, count, count, count, function) });
            const auto got = buffers.read(MapReduceBuffers::source);
            for (size_t i = 0; i < count; ++i)
                ASSERT_NEAR(got[i], host(values[i]), 2.0e-5F * std::max(1.0F, std::abs(host(values[i])))) << static_cast<int>(function) << " at " << i;
        }
    }

    TYPED_TEST(MapReduceGpuTest, FunctionsThatReadNumbersAgreeWithTheHostFarFromZeroToo)
    {
        std::vector<float> values { 0.0F, -0.0F, 1.0e-6F, -1.0e-6F, 3.0F, -3.0F, 100.0F, -100.0F, 1000.0F, -1000.0F };
        const auto more = map_reduce_values(990, 4, -12.0F, 12.0F);
        values.insert(values.end(), more.begin(), more.end());
        const auto count = static_cast<uint32_t>(values.size());
        MapReduceBuffers buffers(count);

        struct Case {
            Activation function;
            float first;
            float second;
            std::function<double(double)> host;
        };
        const std::vector<Case> cases {
            { Activation::Tanh, 1.0F, 1.0F, [](double x) { return std::tanh(x); } },
            { Activation::Silu, 1.0F, 1.0F, [](double x) { return x / (1.0 + std::exp(-x)); } },
            { Activation::Hardswish, 1.0F, 1.0F, [](double x) { return x * std::clamp(x + 3.0, 0.0, 6.0) / 6.0; } },
            { Activation::Elu, 1.5F, 1.0F, [](double x) { return x > 0.0 ? x : 1.5 * std::expm1(x); } },
            { Activation::LeakyRelu, 0.25F, 1.0F, [](double x) { return x > 0.0 ? x : 0.25 * x; } },
            { Activation::Softplus, 2.0F, 1.0F, [](double x) { return (std::max(2.0 * x, 0.0) + std::log1p(std::exp(-std::abs(2.0 * x)))) / 2.0; } },
            { Activation::GeluTanh, 1.0F, 1.0F, [](double x) { return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / std::numbers::pi) * (x + 0.044715 * x * x * x))); } },
            { Activation::Abs, 1.0F, 1.0F, [](double x) { return std::abs(x); } },
            { Activation::Power, 3.0F, 1.0F, [](double x) { return x * x * x; } },
            { Activation::Power, 0.0F, 1.0F, [](double) { return 1.0; } },
            { Activation::Power, 9.0F, 1.0F, [](double x) { return std::pow(x, 9.0); } },
            { Activation::Clamp, -2.0F, 5.0F, [](double x) { return std::clamp(x, -2.0, 5.0); } },
            { Activation::Clamp, -std::numeric_limits<float>::infinity(), 5.0F, [](double x) { return std::min(x, 5.0); } },
            { Activation::Floor, 1.0F, 1.0F, [](double x) { return std::floor(x); } },
            { Activation::Ceil, 1.0F, 1.0F, [](double x) { return std::ceil(x); } },
            { Activation::Truncate, 1.0F, 1.0F, [](double x) { return std::trunc(x); } },
            { Activation::Sign, 1.0F, 1.0F, [](double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); } },
            { Activation::Atan, 1.0F, 1.0F, [](double x) { return std::atan(x); } },
        };
        for (const auto& [function, first, second, host] : cases) {
            buffers.load(MapReduceBuffers::source, values);
            buffers.context.record_stages({ map_stage(buffers.at(MapReduceBuffers::source), buffers.at(MapReduceBuffers::destination),
                1, count, count, count, function, 1.0F, 0.0F, first, second) });
            const auto got = buffers.read(MapReduceBuffers::destination);
            for (size_t i = 0; i < count; ++i) {
                const double want = host(values[i]);
                ASSERT_NEAR(got[i], want, 2.0e-5 * std::max(1.0, std::abs(want))) << static_cast<int>(function) << " of " << values[i];
            }
        }
    }

    TYPED_TEST(MapReduceGpuTest, WavesAndTheErrorFunctionHoldToTheLastDigitsAndStayInBounds)
    {
        constexpr uint32_t count = 20000;
        MapReduceBuffers buffers(count);
        const auto check = [&](Activation function, float reach, double tolerance, double (*host)(double)) {
            SCOPED_TRACE(std::format("{} to {}", static_cast<int>(function), reach));
            auto values = map_reduce_values(count, 7, -reach, reach);
            std::ranges::copy(std::vector<float> { 0.0F, -0.0F, 1.0F, -1.0F, 1.0e-20F, 1.5707964F, 3.1415927F, -3.1415927F, 6.2831855F }, values.begin());
            buffers.load(MapReduceBuffers::source, values);
            buffers.context.record_stages({ map_stage(buffers.at(MapReduceBuffers::source), buffers.at(MapReduceBuffers::destination), 1, count, count, count, function) });
            const auto got = buffers.read(MapReduceBuffers::destination);
            for (size_t i = 0; i < count; ++i) {
                ASSERT_NEAR(got[i], host(values[i]), tolerance) << values[i];
            }
        };
        for (const auto& [reach, tolerance] : { std::pair { 4.0F, 1.5e-7 }, std::pair { 10000.0F, 1.5e-7 }, std::pair { 100000.0F, 1.2e-6 }, std::pair { 1.0e30F, 2.0 + 1.0e-6 } }) {
            ASSERT_NO_FATAL_FAILURE(check(Activation::Sin, reach, tolerance, [](double x) { return std::sin(x); }));
            ASSERT_NO_FATAL_FAILURE(check(Activation::Cos, reach, tolerance, [](double x) { return std::cos(x); }));
        }
        for (const float reach : { 1.0F, 5.0F, 1.0e20F }) {
            ASSERT_NO_FATAL_FAILURE(check(Activation::Erf, reach, 2.5e-7, [](double x) { return std::erf(x); }));
        }
    }

    TYPED_TEST(MapReduceGpuTest, FunctionsHoldToTheirDigitsAcrossTheirSeams)
    {
        constexpr uint32_t count = 20000;
        MapReduceBuffers buffers(count);
        const auto check = [&](Activation function, float reach, double tolerance, double (*host)(double)) {
            SCOPED_TRACE(std::format("{} to {}", static_cast<int>(function), reach));
            auto values = map_reduce_values(count, 9, -reach, reach);
            std::ranges::copy(std::vector<float> { 0.0F, -0.0F, 1.0e-20F, -1.0e-7F, reach, -reach, reach / 2.0F, std::nextafter(0.5F, 0.0F) * std::min(reach, 1.0F) }, values.begin());
            buffers.load(MapReduceBuffers::source, values);
            buffers.context.record_stages({ map_stage(buffers.at(MapReduceBuffers::source), buffers.at(MapReduceBuffers::destination), 1, count, count, count, function) });
            const auto got = buffers.read(MapReduceBuffers::destination);
            for (size_t i = 0; i < count; ++i) {
                const double want = host(values[i]);
                ASSERT_NEAR(got[i], want, tolerance * std::abs(want) + 1.0e-30) << values[i];
            }
        };
        const auto sinh = [](double x) { return std::sinh(x); };
        const auto cosh = [](double x) { return std::cosh(x); };
        const auto expm1 = [](double x) { return std::expm1(x); };
        for (const float reach : { 1.0e-3F, 0.5F, 1.0F, 4.0F }) {
            ASSERT_NO_FATAL_FAILURE(check(Activation::Sinh, reach, 1.5e-6, sinh));
            ASSERT_NO_FATAL_FAILURE(check(Activation::Cosh, reach, 1.5e-6, cosh));
            ASSERT_NO_FATAL_FAILURE(check(Activation::Expm1, reach, 1.5e-6, expm1));
        }
        ASSERT_NO_FATAL_FAILURE(check(Activation::Sinh, 89.0F, 2.0e-5, sinh));
        ASSERT_NO_FATAL_FAILURE(check(Activation::Cosh, 89.0F, 2.0e-5, cosh));
        ASSERT_NO_FATAL_FAILURE(check(Activation::Tan, 1.5F, 3.0e-6, [](double x) { return std::tan(x); }));
        ASSERT_NO_FATAL_FAILURE(check(Activation::Asin, 1.0F, 1.0e-6, [](double x) { return std::asin(x); }));
        ASSERT_NO_FATAL_FAILURE(check(Activation::Acos, 0.9F, 1.0e-6, [](double x) { return std::acos(x); }));
    }

    TYPED_TEST(MapReduceGpuTest, WhatIsNotANumberOrEndlessIsToldApartAndHalvesRoundToEven)
    {
        constexpr float endless = std::numeric_limits<float>::infinity();
        constexpr float none = std::numeric_limits<float>::quiet_NaN();
        constexpr float most = std::numeric_limits<float>::max();
        const std::vector<float> values { none, -none, endless, -endless, most, -most, 0.0F, -0.0F, 1.0F, -1.0F, 1.0000001F, 0.5F, 1.5F, 2.5F, -0.5F, -1.5F, -2.5F };
        const auto count = static_cast<uint32_t>(values.size());
        MapReduceBuffers buffers(count);
        const auto check = [&](Activation function, double (*host)(double)) {
            SCOPED_TRACE(static_cast<int>(function));
            buffers.load(MapReduceBuffers::source, values);
            buffers.context.record_stages({ map_stage(buffers.at(MapReduceBuffers::source), buffers.at(MapReduceBuffers::destination), 1, count, count, count, function) });
            const auto got = buffers.read(MapReduceBuffers::destination);
            for (size_t i = 0; i < count; ++i) {
                const auto want = static_cast<float>(host(values[i]));
                if (std::isnan(want)) {
                    EXPECT_TRUE(std::isnan(got[i])) << values[i];
                } else if (std::isinf(want)) {
                    EXPECT_EQ(got[i], want) << values[i];
                } else {
                    EXPECT_NEAR(got[i], want, 1.0e-6F * std::max(1.0F, std::abs(want))) << values[i];
                }
            }
        };
        check(Activation::IsNan, [](double x) { return std::isnan(x) ? 1.0 : 0.0; });
        check(Activation::IsInfinite, [](double x) { return std::isinf(x) ? 1.0 : 0.0; });
        check(Activation::Round, [](double x) { return std::nearbyint(x); });
        check(Activation::Sign, [](double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : x); });
        check(Activation::Asin, [](double x) { return std::asin(x); });
        check(Activation::Acos, [](double x) { return std::acos(x); });
        check(Activation::Atan, [](double x) { return std::atan(x); });
    }

    TYPED_TEST(MapReduceGpuTest, AFractionalPowerOfANegativeNumberIsNotANumber)
    {
        MapReduceBuffers buffers(4);
        buffers.load(MapReduceBuffers::source, { -2.0F, 0.0F, 2.0F, -4.0F });
        buffers.context.record_stages({ map_stage(buffers.at(MapReduceBuffers::source), buffers.at(MapReduceBuffers::destination),
            1, 4, 4, 4, Activation::Power, 1.0F, 0.0F, 1.5F) });
        const auto got = buffers.read(MapReduceBuffers::destination);
        EXPECT_TRUE(std::isnan(got[0]));
        EXPECT_EQ(got[1], 0.0F);
        EXPECT_NEAR(got[2], 2.828427F, 1.0e-5F);
        EXPECT_TRUE(std::isnan(got[3]));
    }

    TYPED_TEST(MapReduceGpuTest, ReductionsAlongAMiddleAxisAgreeWithTheHost)
    {
        constexpr uint32_t outer = 11;
        constexpr uint32_t extent = 23;
        constexpr uint32_t inner = 3;
        constexpr size_t count = static_cast<size_t>(outer) * extent * inner;
        MapReduceBuffers buffers(count);
        const auto values = map_reduce_values(count, 3, -50.0F, -1.0F);
        buffers.load(MapReduceBuffers::source, values);

        for (const auto op : { KernelOp::Sum, KernelOp::Max, KernelOp::Min }) {
            buffers.context.record_stages({ reduce_stage(buffers.at(MapReduceBuffers::source), buffers.at(MapReduceBuffers::destination),
                outer, extent, inner, op, 0.5F) });
            const auto got = buffers.read(MapReduceBuffers::destination);
            for (uint32_t o = 0; o < outer; ++o) {
                for (uint32_t i = 0; i < inner; ++i) {
                    double want = values[(o * extent) * inner + i];
                    for (uint32_t l = 1; l < extent; ++l) {
                        const double x = values[(o * extent + l) * inner + i];
                        want = op == KernelOp::Sum ? want + x : (op == KernelOp::Max ? std::max(want, x) : std::min(want, x));
                    }
                    ASSERT_NEAR(got[o * inner + i], want * 0.5, 1.0e-4) << o << "," << i;
                }
            }
        }
    }

    TEST(MapReduceStageTest, EmptyExtentsShortStridesAndUnknownCombinesAreRefused)
    {
        EXPECT_THROW(std::ignore = map_stage(0, 0, 0, 4, 4, 4), std::invalid_argument);
        EXPECT_THROW(std::ignore = map_stage(0, 0, 4, 0, 4, 4), std::invalid_argument);
        EXPECT_THROW(std::ignore = map_stage(0, 0, 2, 4, 3, 4), std::invalid_argument);
        EXPECT_THROW(std::ignore = map_stage(0, 0, 2, 4, 4, 3), std::invalid_argument);
        EXPECT_THROW(std::ignore = reduce_stage(0, 0, 1, 0, 1, KernelOp::Sum), std::invalid_argument);
        EXPECT_THROW(std::ignore = reduce_stage(0, 0, 1, 1, 1, KernelOp::Multiply), std::invalid_argument);
        EXPECT_THROW(std::ignore = Yantra::TensorKernels::conv1d_stage(
                         { .c_in = 1, .c_out = 1, .kernel = 1, .activation = Activation::Log }, 0, 0, 0, 0, 1, 4),
            std::invalid_argument);
    }

    TEST(FoldBatchNormTest, FoldedWeightsGiveWhatNormalisingTheOutputGives)
    {
        std::vector<float> weights { 1, 2, 3, 4 };
        std::vector<float> bias { 0.5F, -0.5F };
        const std::vector<float> gamma { 2.0F, 0.5F };
        const std::vector<float> beta { 1.0F, -1.0F };
        const std::vector<float> mean { 3.0F, 4.0F };
        const std::vector<float> variance { 4.0F, 0.25F };
        const std::vector<float> x { 0.7F, -1.3F };

        std::array<float, 2> want {};
        for (size_t c = 0; c < 2; ++c) {
            const float out = weights[c * 2] * x[0] + weights[c * 2 + 1] * x[1] + bias[c];
            want[c] = (out - mean[c]) / std::sqrt(variance[c] + 1.0e-5F) * gamma[c] + beta[c];
        }
        Yantra::TensorKernels::fold_batch_norm(weights, bias, gamma, beta, mean, variance);
        for (size_t c = 0; c < 2; ++c)
            EXPECT_NEAR(weights[c * 2] * x[0] + weights[c * 2 + 1] * x[1] + bias[c], want[c], 1.0e-5F);

        std::vector<float> uneven { 1, 2, 3 };
        EXPECT_THROW(Yantra::TensorKernels::fold_batch_norm(uneven, {}, gamma, beta, mean, variance), std::invalid_argument);
    }

} // namespace
} // namespace MayaFlux::Test
