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
    using Yantra::TensorKernels::Conv2d;
    using Yantra::TensorKernels::conv2d_length;
    using Yantra::TensorKernels::conv2d_stage;

    constexpr uint32_t source = 0;
    constexpr uint32_t weights = 1;
    constexpr uint32_t bias = 2;
    constexpr uint32_t destination = 3;

    std::vector<float> conv2d_values(size_t count, uint32_t seed)
    {
        std::mt19937 engine(seed);
        std::uniform_real_distribution<float> draw(-1.0F, 1.0F);
        std::vector<float> out(count);
        for (auto& value : out) {
            value = draw(engine);
        }
        return out;
    }

    float conv2d_activate(Activation activation, float x)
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

    std::vector<float> conv2d_host(const Conv2d& layer, const std::vector<float>& input, const std::vector<float>& weight,
        const std::vector<float>& offset, uint32_t batch, uint32_t h_in, uint32_t w_in)
    {
        const uint32_t h_out = conv2d_length(layer, layer.kernel_h, h_in);
        const uint32_t w_out = conv2d_length(layer, layer.kernel_w, w_in);
        const uint32_t per_group_in = layer.c_in / layer.groups;
        const uint32_t per_group_out = layer.c_out / layer.groups;
        std::vector<float> out(static_cast<size_t>(batch) * layer.c_out * h_out * w_out);
        for (uint32_t n = 0; n < batch; ++n) {
            for (uint32_t co = 0; co < layer.c_out; ++co) {
                const uint32_t first = (co / per_group_out) * per_group_in;
                for (uint32_t y = 0; y < h_out; ++y) {
                    for (uint32_t x = 0; x < w_out; ++x) {
                        double acc = offset.empty() ? 0.0 : offset[co];
                        for (uint32_t ci = 0; ci < per_group_in; ++ci) {
                            for (uint32_t ky = 0; ky < layer.kernel_h; ++ky) {
                                for (uint32_t kx = 0; kx < layer.kernel_w; ++kx) {
                                    const int yi = static_cast<int>(y * layer.stride + ky * layer.dilation) - static_cast<int>(layer.pad);
                                    const int xi = static_cast<int>(x * layer.stride + kx * layer.dilation) - static_cast<int>(layer.pad);
                                    if (yi < 0 || xi < 0 || yi >= static_cast<int>(h_in) || xi >= static_cast<int>(w_in)) {
                                        continue;
                                    }
                                    const size_t in_at = ((static_cast<size_t>(n) * layer.c_in + first + ci) * h_in + yi) * w_in + xi;
                                    const size_t w_at = ((static_cast<size_t>(co) * per_group_in + ci) * layer.kernel_h + ky) * layer.kernel_w + kx;
                                    acc += static_cast<double>(input[in_at]) * weight[w_at];
                                }
                            }
                        }
                        out[((static_cast<size_t>(n) * layer.c_out + co) * h_out + y) * w_out + x] = conv2d_activate(layer.activation, static_cast<float>(acc));
                    }
                }
            }
        }
        return out;
    }

    template <typename Fixture>
    class TensorConv2dGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(TensorConv2dGpuTest, HardwareOptions);

    void expect_conv2d_agrees(const Conv2d& layer, uint32_t batch, uint32_t h_in, uint32_t w_in, bool with_bias, uint32_t seed)
    {
        const uint32_t h_out = conv2d_length(layer, layer.kernel_h, h_in);
        const uint32_t w_out = conv2d_length(layer, layer.kernel_w, w_in);
        const size_t in_count = static_cast<size_t>(batch) * layer.c_in * h_in * w_in;
        const size_t weight_count = static_cast<size_t>(layer.c_out) * (layer.c_in / layer.groups) * layer.kernel_h * layer.kernel_w;
        const size_t out_count = static_cast<size_t>(batch) * layer.c_out * h_out * w_out;

        Yantra::ShaderExecutionContext<> context(
            Yantra::GpuComputeConfig { .shader_path = Yantra::TensorKernels::conv2d_shader, .workgroup_size = { Yantra::TensorKernels::element_workgroup, 1, 1 }, .push_constant_size = sizeof(Yantra::TensorKernels::Conv2dPC) },
            std::vector<Yantra::GpuBufferBinding> {}, "Conv2dTest", true);
        ASSERT_TRUE(context.ensure_gpu_ready());
        constexpr auto type = GpuBufferBinding::ElementType::FLOAT32;
        context.ensure_shared_buffer(0, source, in_count, type);
        context.ensure_shared_buffer(0, weights, weight_count, type);
        context.ensure_shared_buffer(0, bias, layer.c_out, type);
        context.ensure_shared_buffer(0, destination, out_count, type);

        const auto input = conv2d_values(in_count, seed);
        const auto weight = conv2d_values(weight_count, seed + 1);
        const auto offset = with_bias ? conv2d_values(layer.c_out, seed + 2) : std::vector<float> {};
        context.upload_shared_raw(0, source, reinterpret_cast<const uint8_t*>(input.data()), input.size() * sizeof(float));
        context.upload_shared_raw(0, weights, reinterpret_cast<const uint8_t*>(weight.data()), weight.size() * sizeof(float));
        if (with_bias) {
            context.upload_shared_raw(0, bias, reinterpret_cast<const uint8_t*>(offset.data()), offset.size() * sizeof(float));
        }

        context.record_stages({ conv2d_stage(layer, context.shared_buffer_address(0, source), context.shared_buffer_address(0, weights),
            with_bias ? context.shared_buffer_address(0, bias) : 0, context.shared_buffer_address(0, destination), batch, h_in, w_in) });
        std::vector<float> got(out_count);
        context.download_shared(0, destination, got.data(), got.size() * sizeof(float));

        const auto want = conv2d_host(layer, input, weight, offset, batch, h_in, w_in);
        for (size_t i = 0; i < out_count; ++i) {
            ASSERT_NEAR(got[i], want[i], 2.0e-4F * std::max(1.0F, std::abs(want[i]))) << "at " << i;
        }
    }

    TYPED_TEST(TensorConv2dGpuTest, APatchEmbeddingAgreesWithTheHost)
    {
        expect_conv2d_agrees({ .c_in = 3, .c_out = 16, .kernel_h = 14, .kernel_w = 14, .stride = 14 }, 1, 56, 84, true, 1);
    }

    TYPED_TEST(TensorConv2dGpuTest, PaddingDilationAndStrideOnRectanglesAgreeWithTheHost)
    {
        expect_conv2d_agrees({ .c_in = 5, .c_out = 7, .kernel_h = 3, .kernel_w = 5, .stride = 2, .pad = 2, .dilation = 2 }, 2, 17, 23, true, 2);
        expect_conv2d_agrees({ .c_in = 2, .c_out = 3, .kernel_h = 1, .kernel_w = 1 }, 1, 9, 4, false, 3);
        expect_conv2d_agrees({ .c_in = 5, .c_out = 70, .kernel_h = 3, .kernel_w = 5, .stride = 2, .pad = 2, .dilation = 2 }, 3, 17, 23, true, 7);
        expect_conv2d_agrees({ .c_in = 7, .c_out = 16, .kernel_h = 3, .kernel_w = 3, .pad = 1, .activation = Activation::Gelu }, 1, 9, 13, false, 8);
        expect_conv2d_agrees({ .c_in = 1, .c_out = 129, .kernel_h = 1, .kernel_w = 1 }, 2, 8, 8, true, 9);
    }

    TYPED_TEST(TensorConv2dGpuTest, GroupsAndDepthwiseKeepEachChannelInItsOwnGroup)
    {
        expect_conv2d_agrees({ .c_in = 8, .c_out = 12, .kernel_h = 3, .kernel_w = 3, .groups = 4, .pad = 1 }, 1, 10, 10, true, 4);
        expect_conv2d_agrees({ .c_in = 6, .c_out = 6, .kernel_h = 3, .kernel_w = 3, .groups = 6, .stride = 2, .pad = 1 }, 1, 11, 13, false, 5);
    }

    TYPED_TEST(TensorConv2dGpuTest, EveryOutputActivationAgreesWithTheHost)
    {
        for (const auto activation : { Activation::None, Activation::Relu, Activation::Sigmoid, Activation::Gelu }) {
            expect_conv2d_agrees({ .c_in = 3, .c_out = 4, .kernel_h = 3, .kernel_w = 3, .pad = 1, .activation = activation }, 1, 8, 8, true, 6);
        }
    }

    TYPED_TEST(TensorConv2dGpuTest, ALayerThatCannotRunIsRefusedBeforeAnythingIsRecorded)
    {
        EXPECT_THROW(static_cast<void>(conv2d_stage({ .c_in = 3, .c_out = 4, .kernel_h = 5, .kernel_w = 5 }, 1, 1, 0, 1, 1, 4, 4)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(conv2d_stage({ .c_in = 3, .c_out = 4, .kernel_h = 3, .kernel_w = 3, .groups = 2 }, 1, 1, 0, 1, 1, 8, 8)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(conv2d_stage({ .c_in = 0, .c_out = 4, .kernel_h = 3, .kernel_w = 3 }, 1, 1, 0, 1, 1, 8, 8)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(conv2d_stage({ .c_in = 3, .c_out = 4, .kernel_h = 3, .kernel_w = 3, .stride = 0 }, 1, 1, 0, 1, 1, 8, 8)), std::invalid_argument);
        EXPECT_EQ(conv2d_length({ .kernel_h = 3, .kernel_w = 3, .stride = 2, .pad = 1 }, 3, 8), 4U);
    }

} // namespace
} // namespace MayaFlux::Test
