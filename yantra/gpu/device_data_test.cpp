#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Executors/DeviceData.hpp"
#include "MayaFlux/Yantra/Executors/InferenceExecutionContext.hpp"
#include "MayaFlux/Yantra/Executors/ShaderExecutionContext.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

struct DeviceMote {
    glm::vec3 position {};
    float age {};
    glm::vec3 velocity {};
    uint32_t hits {};
    std::string note;
};

struct DevicePair {
    glm::vec2 low {};
    glm::vec2 high {};
};

}

namespace MayaFlux::Reflect::Generated {

template <>
struct Description<Test::DeviceMote> {
    static constexpr std::string_view name = "DeviceMote";

    static constexpr auto members()
    {
        using Mote = Test::DeviceMote;
        return std::tuple {
            Member<&Mote::position> { "position" },
            Member<&Mote::age> { "age" },
            Member<&Mote::velocity> { "velocity" },
            Member<&Mote::hits> { "hits" },
            Member<&Mote::note> { "note" },
        };
    }
};

template <>
struct Description<Test::DevicePair> {
    static constexpr std::string_view name = "DevicePair";

    static constexpr auto members()
    {
        return std::tuple {
            Member<&Test::DevicePair::low> { "low" },
            Member<&Test::DevicePair::high> { "high" },
        };
    }
};

}

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Kakshya::GpuDataFormat;
    using Kakshya::TensorContainer;
    using Kakshya::TensorData;
    using Kakshya::TensorDType;
    using Kakshya::TensorSpec;
    using Portal::Graphics::BindingDirection;
    using Portal::Graphics::GpuBufferBinding;
    using Portal::Graphics::ShaderSpec;
    using Yantra::InferenceExecutionContext;
    using Yantra::InferenceGraph;
    using Yantra::ShaderExecutionContext;
    namespace device_nn = Yantra::TensorKernels;

    template <typename Fixture>
    class DeviceDataGpuTest : public Fixture { };

    using DeviceDataHardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(DeviceDataGpuTest, DeviceDataHardwareOptions);

    std::shared_ptr<TensorContainer> counted_tensor(std::vector<uint64_t> shape)
    {
        auto spec = TensorSpec::contiguous(TensorDType::of<float>(), shape);
        std::vector<float> values(*spec.element_count());
        std::iota(values.begin(), values.end(), 1.0F);
        return std::make_shared<TensorContainer>(*TensorData::from_values<float>(values, std::move(shape), "counted"));
    }

    std::vector<float> device_floats(const TensorContainer& tensor)
    {
        return tensor.get_data().to_vector<float>().value_or(std::vector<float> {});
    }

    std::vector<DeviceMote> device_motes(size_t count)
    {
        std::vector<DeviceMote> out(count);
        for (size_t i = 0; i < count; ++i) {
            const auto at = static_cast<float>(i);
            out[i] = { .position = { at, 0.0F, -at }, .age = at, .velocity = { 1.0F, 2.0F, 4.0F }, .hits = static_cast<uint32_t>(i), .note = "mote" };
        }
        return out;
    }

    /** One line in the middle of a graph, which doubles its input and adds one. */
    struct DoublesAndOne {
        InferenceGraph graph;
        InferenceGraph::Value in { graph.input(TensorSpec::contiguous(TensorDType::of<float>(), { 0 })) };
        InferenceGraph::Value out { graph.add(device_nn::Map { .scale = 2.0F, .shift = 1.0F }, { in }) };

        DoublesAndOne() { graph.output(out); }
    };

    TYPED_TEST(DeviceDataGpuTest, AnUploadedTensorKeepsItsTypeShapeNameAndValues)
    {
        std::vector<int64_t> whole(900);
        std::iota(whole.begin(), whole.end(), int64_t { 1 } << 40);
        const auto wide = TensorData::from_values<int64_t>(whole, { 30, 30 }, "wide");

        const auto held = Yantra::device_tensor(*wide->access());

        ASSERT_NE(held, nullptr);
        EXPECT_TRUE(held->is_held());
        EXPECT_TRUE(held->is_ready());
        EXPECT_NE(held->device_address(), 0U);
        EXPECT_EQ(held->spec().name, "wide");
        EXPECT_EQ(held->spec().shape, (std::vector<uint64_t> { 30, 30 }));
        EXPECT_EQ(held->spec().dtype, TensorDType::of<int64_t>());
        EXPECT_TRUE(std::ranges::equal(held->get_data().storage(), wide->storage()));
        EXPECT_EQ(Yantra::device_tensor(held), held);
    }

    TYPED_TEST(DeviceDataGpuTest, ATensorWithStridesIsMadeDense)
    {
        const std::vector<float> values { 1, 2, 3, 4, 5, 6 };
        auto spec = TensorSpec::contiguous(TensorDType::of<float>(), { 3, 2 });
        spec.strides = { 1, 3 };
        const auto columns = Kakshya::as_tensor_access(std::as_bytes(std::span(values)), spec);

        const auto held = Yantra::device_tensor(*columns);

        ASSERT_NE(held, nullptr);
        EXPECT_EQ(device_floats(*held), (std::vector<float> { 1, 4, 2, 5, 3, 6 }));
    }

    TYPED_TEST(DeviceDataGpuTest, ATensorWithNoElementsGivesNothing)
    {
        EXPECT_EQ(Yantra::device_tensor(std::make_shared<TensorContainer>(TensorSpec::contiguous(TensorDType::of<float>(), { 0 }))), nullptr);
    }

    TYPED_TEST(DeviceDataGpuTest, ModelsOnTheirOwnRecordingsReadOneUploadWhereItIs)
    {
        const DoublesAndOne model;
        auto held = Yantra::device_tensor(counted_tensor({ 20, 30 }));
        ASSERT_NE(held, nullptr);
        const std::weak_ptr<const void> memory = held->device_hold();
        InferenceExecutionContext first(model.graph, Kakshya::TensorSet {});
        InferenceExecutionContext second(model.graph, Kakshya::TensorSet {});

        first.set(model.in, { 600 }, held);
        second.set(model.in, { 600 }, held);
        EXPECT_GT(memory.use_count(), 2);
        held.reset();
        first.record();
        second.record();

        const auto got = first.read(model.out);
        EXPECT_EQ(got, second.read(model.out));
        ASSERT_EQ(got.size(), 600U);
        EXPECT_EQ(got.front(), 3.0F);
        EXPECT_EQ(got.back(), 1201.0F);
    }

    TYPED_TEST(DeviceDataGpuTest, AnUploadIsASeriesARecordForEachRow)
    {
        const auto held = Yantra::device_tensor(counted_tensor({ 20, 2, 5 }));
        const auto series = Yantra::tensor_series(*held);

        EXPECT_EQ(series.address, held->device_address());
        EXPECT_EQ(series.records, 20U);
        EXPECT_EQ(series.width, 10U);
        EXPECT_EQ(series.record_stride, 10U);
        EXPECT_FALSE(Yantra::tensor_series(*counted_tensor({ 4 })));
    }

    TYPED_TEST(DeviceDataGpuTest, AShaderReadsUploadedStructsByMemberAndOthersCanTakeTheirPlace)
    {
        const auto spec = ShaderSpec::Assemble {}
                              .template records<DeviceMote>("motes", BindingDirection::Input)
                              .ssbo("out_values", BindingDirection::Output, GpuDataFormat::FLOAT32)
                              .workgroup(1)
                              .kernel(MF_KERNEL([](DeviceMote* motes, float* out_values, uint32_t i) {
                                  out_values[i] = motes[i].age * 100.0 + dot(motes[i].position, motes[i].velocity) + float(motes[i].hits);
                              }))
                              .build();
        ShaderExecutionContext<> context(Yantra::config_from_spec(spec), Yantra::bindings_from_spec(spec));
        ASSERT_TRUE(context.ensure_gpu_ready());

        for (const size_t count : { 5U, 9U }) {
            const auto motes = device_motes(count);
            context.import_shared(0, 0, Yantra::device_records<DeviceMote>(motes), GpuBufferBinding::ElementType::UINT32);
            context.set_output_size(1, count * sizeof(float));
            const auto result = context.execute({}, Yantra::ExecutionContext {});
            const auto values = ShaderExecutionContext<>::read_output<float>(result, 1);
            ASSERT_EQ(values.size(), count);
            for (size_t i = 0; i < count; ++i) {
                EXPECT_EQ(values[i], 98.0F * static_cast<float>(i)) << i << " of " << count;
            }
        }
    }

    TYPED_TEST(DeviceDataGpuTest, AShaderChangesStructsOnceEachAndTheyAreReadBack)
    {
        const auto spec = ShaderSpec::Assemble {}
                              .template records<DeviceMote>("motes", BindingDirection::InOut)
                              .workgroup(1)
                              .kernel(MF_KERNEL([](DeviceMote* motes, uint32_t i) {
                                  motes[i].position += motes[i].velocity;
                                  motes[i].hits += 1;
                              }))
                              .build();
        auto motes = device_motes(7);
        const auto& layout = Kakshya::gpu_record_layout<DeviceMote>();
        ShaderExecutionContext<> context(Yantra::config_from_spec(spec), Yantra::bindings_from_spec(spec));
        context.set_binding_data(0, Kakshya::pack_gpu_records<DeviceMote>(motes));
        context.set_output_size(0, motes.size() * layout.stride);

        const auto result = context.execute({}, Yantra::ExecutionContext {});
        const auto bytes = ShaderExecutionContext<>::read_output<std::byte>(result, 0);
        ASSERT_TRUE(Kakshya::unpack_gpu_records<DeviceMote>(bytes, motes));

        for (size_t i = 0; i < motes.size(); ++i) {
            const auto at = static_cast<float>(i);
            EXPECT_EQ(motes[i].position, glm::vec3(at + 1.0F, 2.0F, 4.0F - at));
            EXPECT_EQ(motes[i].hits, i + 1);
            EXPECT_EQ(motes[i].note, "mote");
        }
    }

    TYPED_TEST(DeviceDataGpuTest, StructsOfFloatsAreATensorAModelReadsWhereItIs)
    {
        const DoublesAndOne model;
        const std::vector<DevicePair> pairs { { .low = { 1, 2 }, .high = { 3, 4 } }, { .low = { 5, 6 }, .high = { 7, 8 } } };
        const auto slot = Yantra::device_records<DevicePair>(pairs);

        const auto rows = Yantra::shared_tensor(slot, { 2, 4 });
        ASSERT_NE(rows, nullptr);
        EXPECT_TRUE(rows->is_ready());
        InferenceExecutionContext context(model.graph, Kakshya::TensorSet {});
        context.set(model.in, { 8 }, rows);
        context.record();
        EXPECT_EQ(context.read(model.out), (std::vector<float> { 3, 5, 7, 9, 11, 13, 15, 17 }));

        std::vector<DevicePair> back(2);
        ASSERT_TRUE(Yantra::read_records<DevicePair>(slot, back));
        EXPECT_EQ(back[1].high, pairs[1].high);
        std::vector<DevicePair> more(3);
        EXPECT_FALSE(Yantra::read_records<DevicePair>(slot, more));
    }

    TYPED_TEST(DeviceDataGpuTest, StructsNeedAKernelOfTheirOwn)
    {
        const auto spec = ShaderSpec::Assemble {}.template records<DevicePair>("pairs", BindingDirection::InOut).pc("gain").build();

        LogCapture::install();
        EXPECT_EQ(Yantra::config_from_spec(spec).shader_id, Portal::Graphics::INVALID_SHADER);
    }

} // namespace
} // namespace MayaFlux::Test
