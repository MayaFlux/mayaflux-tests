#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Kakshya/Semantic/TensorContainer.hpp"
#include "MayaFlux/Yantra/Executors/ShaderExecutionContext.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationHelper.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Portal::Graphics::GpuBufferBinding;
    using Yantra::Datum;
    using Yantra::ExecutionContext;
    using Yantra::OperationHelper;
    using Yantra::ShaderExecutionContext;
    using Kakshya::TensorContainer;
    using Kakshya::TensorData;
    using TensorPtr = std::shared_ptr<TensorContainer>;

    constexpr std::string_view k_tensor_scale_source = R"(#version 450
layout(local_size_x = 16) in;
layout(set = 0, binding = 0, std430) readonly buffer In { float in_values[]; };
layout(set = 0, binding = 1, std430) buffer Out { float out_values[]; };
layout(push_constant) uniform PC { uint count; float factor; } pc;
void main()
{
    const uint x = gl_GlobalInvocationID.x;
    if (x < pc.count) {
        out_values[x] = in_values[x] * pc.factor;
    }
}
)";

    struct TensorScalePush {
        uint32_t count;
        float factor;
    };

    GpuBufferBinding tensor_binding(uint32_t binding, GpuBufferBinding::Direction direction)
    {
        GpuBufferBinding out;
        out.set = 0;
        out.binding = binding;
        out.direction = direction;
        out.element_type = GpuBufferBinding::ElementType::FLOAT32;
        return out;
    }

    template <typename T>
    TensorPtr tensor_of(const std::vector<T>& values, std::vector<uint64_t> shape)
    {
        auto data = TensorData::from_values<T>(values, std::move(shape), "t");
        return std::make_shared<TensorContainer>(std::move(*data));
    }

    std::shared_ptr<ShaderExecutionContext<TensorPtr>> scaler(size_t count, float factor)
    {
        const auto shader = load_compute(k_tensor_scale_source);
        auto config = compute_config(shader, sizeof(TensorScalePush));
        config.workgroup_size = { 16, 1, 1 };
        auto context = std::make_shared<ShaderExecutionContext<TensorPtr>>(std::move(config),
            std::vector<GpuBufferBinding> {
                tensor_binding(0, GpuBufferBinding::Direction::INPUT),
                tensor_binding(1, GpuBufferBinding::Direction::OUTPUT) });
        context->set_output_size(1, count * sizeof(float));
        context->push(TensorScalePush { .count = static_cast<uint32_t>(count), .factor = factor });
        return context;
    }

    template <typename Fixture>
    class ShaderContextTensorGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(ShaderContextTensorGpuTest, HardwareOptions);

    TYPED_TEST(ShaderContextTensorGpuTest, ATensorGoesThroughAShaderAndComesBackAsATensorOfTheSameShape)
    {
        std::vector<float> values(24);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(i) - 5.F;
        }
        auto context = scaler(values.size(), 3.F);
        const Datum<TensorPtr> input(tensor_of(values, { 4, 6 }));

        const auto result = context->execute(input, ExecutionContext {});

        ASSERT_NE(result.data, nullptr);
        EXPECT_EQ(result.data->get_data().spec().shape, (std::vector<uint64_t> { 4, 6 }));
        const auto channels = OperationHelper::extract_numeric_data(result.data);
        std::vector<double> got;
        for (const auto& channel : channels) {
            got.insert(got.end(), channel.begin(), channel.end());
        }
        ASSERT_EQ(got.size(), values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            EXPECT_EQ(got[i], static_cast<double>(values[i] * 3.F)) << "element " << i;
        }
    }

    TYPED_TEST(ShaderContextTensorGpuTest, ADoubleTensorIsNarrowedForTheDeviceAndKeepsItsShape)
    {
        std::vector<double> values { 0.5, 1.5, -2.5, 4.0, 8.0, 16.0 };
        auto context = scaler(values.size(), 2.F);
        const Datum<TensorPtr> input(tensor_of(values, { 6 }));

        const auto result = context->execute(input, ExecutionContext {});

        ASSERT_NE(result.data, nullptr);
        EXPECT_EQ(result.data->get_data().spec().shape, (std::vector<uint64_t> { 6 }));
        const auto channels = OperationHelper::extract_numeric_data(result.data);
        ASSERT_EQ(channels.size(), 1U);
        for (size_t i = 0; i < values.size(); ++i) {
            EXPECT_EQ(channels[0][i], values[i] * 2.0) << "element " << i;
        }
    }

    TYPED_TEST(ShaderContextTensorGpuTest, ChannelsOfFloatsAreStagedOneAfterAnotherAndComeBackInTheirPlaces)
    {
        using Kakshya::DataDimension;
        std::vector<float> values(3 * 20);
        std::iota(values.begin(), values.end(), 0.25F);
        auto data = *TensorData::from_values<float>(values, { 20, 3 }, "t");
        auto spec = data.spec();
        spec.axes = { DataDimension::time(20), DataDimension::channel(3) };
        const auto tensor = std::make_shared<TensorContainer>(*Kakshya::TensorData::copy_of(*Kakshya::as_tensor_access(data.storage(), spec)));
        auto context = scaler(values.size(), 2.F);
        for (int run = 0; run < 2; ++run) {
            const auto result = context->execute(Datum<TensorPtr>(tensor), ExecutionContext {});
            ASSERT_NE(result.data, nullptr);
            EXPECT_EQ(result.data->spec().shape, (std::vector<uint64_t> { 20, 3 }));
            const auto got = result.data->get_data().template to_vector<double>();
            ASSERT_TRUE(got);
            for (size_t i = 0; i < values.size(); ++i) {
                ASSERT_EQ((*got)[i], 2.0 * values[i]) << i;
            }
        }
    }

    TYPED_TEST(ShaderContextTensorGpuTest, AFloatTensorStillBecomesWholeNumbersForAShaderThatReadsThem)
    {
        const auto shader = load_compute(R"(#version 450
layout(local_size_x = 16) in;
layout(set = 0, binding = 0, std430) readonly buffer In { uint in_values[]; };
layout(set = 0, binding = 1, std430) buffer Out { float out_values[]; };
void main()
{
    const uint x = gl_GlobalInvocationID.x;
    if (x < 4u)
        out_values[x] = float(in_values[x] + 1u);
}
)");
        auto config = compute_config(shader, 0);
        config.workgroup_size = { 16, 1, 1 };
        auto words = tensor_binding(0, GpuBufferBinding::Direction::INPUT);
        words.element_type = GpuBufferBinding::ElementType::UINT32;
        ShaderExecutionContext<TensorPtr> context(std::move(config), std::vector<GpuBufferBinding> { words, tensor_binding(1, GpuBufferBinding::Direction::OUTPUT) });
        context.set_output_size(1, 4 * sizeof(float));
        const auto result = context.execute(Datum<TensorPtr>(tensor_of<float>({ 1.F, 2.F, 30.F, 4.F }, { 4 })), ExecutionContext {});
        ASSERT_NE(result.data, nullptr);
        EXPECT_EQ(*result.data->get_data().template to_vector<double>(), (std::vector { 2.0, 3.0, 31.0, 5.0 }));
    }

    TYPED_TEST(ShaderContextTensorGpuTest, ANullTensorIsRefusedBeforeAnythingIsDispatched)
    {
        auto context = scaler(4, 2.F);

        EXPECT_THROW((void)context->execute(Datum<TensorPtr>(TensorPtr {}), ExecutionContext {}), std::exception);
    }

} // namespace
} // namespace MayaFlux::Test
