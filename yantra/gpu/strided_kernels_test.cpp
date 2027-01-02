#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Transitive/Reflect/EnumReflect.hpp"
#include "MayaFlux/Yantra/Executors/ShaderExecutionContext.hpp"
#include "MayaFlux/Yantra/Executors/TensorKernels/Stages.hpp"
#include "MayaFlux/Yantra/Inference/WeightPacking.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    namespace strided = Yantra::TensorKernels;
    using strided::Activation;
    using strided::Arithmetic;
    using StridedShape = std::vector<uint64_t>;

    constexpr float k_untouched = 77.0F;

    /** Numbers the kernels have to agree on to the last bit: signed zeros, subnormals, ends of the range, and no numbers. */
    std::vector<float> hostile_values(size_t count, uint32_t seed)
    {
        using Limits = std::numeric_limits<float>;
        std::vector<float> out { 0.0F, -0.0F, 1.0F, -1.0F, 2.0F, -2.0F, 3.0F, -3.0F, 0.5F, -0.5F, 1.0e-30F, -1.0e-30F, 1.0e30F, -1.0e30F,
            Limits::min(), -Limits::min(), Limits::denorm_min(), Limits::max(), Limits::lowest(), Limits::infinity(), -Limits::infinity(),
            Limits::quiet_NaN(), 10.0F, -10.0F, 9.999999F, 87.0F, -87.0F, 89.0F, 16777216.0F, 16777215.0F };
        std::mt19937 engine(seed);
        std::uniform_real_distribution<float> wide(-20.0F, 20.0F);
        std::uniform_int_distribution<int> whole(-50, 50);
        while (out.size() < count) {
            out.push_back(wide(engine));
            out.push_back(static_cast<float>(whole(engine)));
        }
        out.resize(count);
        std::ranges::shuffle(out, engine);
        return out;
    }

    bool same_bits(float a, float b)
    {
        return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b) || (std::isnan(a) && std::isnan(b));
    }

    class StridedRig {
    public:
        explicit StridedRig(size_t count)
            : context(Yantra::GpuComputeConfig { .shader_path = strided::linear_shader, .workgroup_size = { 16, 16, 1 }, .push_constant_size = sizeof(strided::LinearPC) },
                  std::vector<Yantra::GpuBufferBinding> {}, "Strided", true)
            , m_count(count)
        {
            EXPECT_TRUE(context.ensure_gpu_ready());
            for (uint32_t buffer = 0; buffer < 4; ++buffer) {
                put(buffer, std::vector<float>(count, k_untouched));
            }
        }

        void put(uint32_t buffer, const std::vector<float>& values)
        {
            context.ensure_shared_buffer(0, buffer, m_count, Yantra::GpuBufferBinding::ElementType::FLOAT32);
            context.upload_shared_raw(0, buffer, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
        }

        std::vector<float> take(uint32_t buffer)
        {
            std::vector<float> out(m_count);
            context.download_shared(0, buffer, out.data(), out.size() * sizeof(float));
            return out;
        }

        [[nodiscard]] uint64_t at(uint32_t buffer, size_t element = 0) const
        {
            return context.shared_buffer_address(0, buffer) + element * sizeof(float);
        }

        /** The last two buffers, which two kernels wrote, hold the same bits, what neither wrote included. */
        void expect_alike(const std::vector<float>& a, const std::vector<float>& b = {})
        {
            const auto shader = take(2);
            const auto spec = take(3);
            size_t different = 0;
            size_t first = 0;
            for (size_t i = 0; i < shader.size(); ++i) {
                if (!same_bits(shader[i], spec[i]) && different++ == 0) {
                    first = i;
                }
            }
            EXPECT_EQ(different, 0U) << "first at " << first << ": " << shader[first] << " and " << spec[first] << ", near "
                                     << a[std::min(first, a.size() - 1)] << (b.empty() ? "" : " with ") << (b.empty() ? 0.0F : b[std::min(first, b.size() - 1)]);
        }

        Yantra::ShaderExecutionContext<> context;

    private:
        size_t m_count;
    };

    template <typename Fixture>
    class StridedKernelGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(StridedKernelGpuTest, HardwareOptions);

    TYPED_TEST(StridedKernelGpuTest, EveryFunctionGivesTheBitsOfTheShaderItWasWrittenFrom)
    {
        constexpr uint32_t rows = 41;
        constexpr uint32_t inner = 97;
        constexpr uint32_t from = 101;
        constexpr uint32_t to = 99;
        constexpr size_t count = 4200;
        StridedRig rig(count);
        const auto values = hostile_values(count, 11);
        rig.put(0, values);

        const std::vector<std::array<float, 4>> numbers {
            { 1.0F, 0.0F, 1.0F, 1.0F }, { -0.37F, 1.25F, 0.5F, 2.0F }, { 1.0F, 0.0F, 3.0F, 6.0F }, { 1.0F, 0.0F, -2.0F, -1.0F },
            { 1.0F, 0.0F, 0.0F, 0.0F }, { 1.0F, 0.0F, 8.0F, 9.0F }, { 1.0F, 0.0F, 9.0F, 9.0F }, { 1.0F, 0.0F, 2.5F, 3.0F }, { 1.0F, 0.0F, -0.5F, 3.0F }, { 1.0F, 0.0F, -9.0F, 3.0F }
        };
        for (const auto function : Reflect::get_enum_values<Activation>()) {
            if (function > Activation::Erf) {
                continue;
            }
            for (const auto& [scale, shift, first, second] : numbers) {
                SCOPED_TRACE(std::format("{} of {} x + {}, {}, {}", Reflect::enum_to_string(function), scale, shift, first, second));
                rig.put(2, std::vector<float>(count, k_untouched));
                rig.put(3, std::vector<float>(count, k_untouched));
                const strided::MapPC pc { .src = rig.at(0, 3), .dst = rig.at(2, 1), .rows = rows, .inner = inner, .src_stride = from, .dst_stride = to,
                    .function = static_cast<uint32_t>(function), .scale = scale, .shift = shift, .first = first, .second = second, .reserved = 0 };
                rig.context.record_stages({
                    strided::detail::make_grid_stage(strided::map_shader, pc, static_cast<size_t>(rows) * inner),
                    strided::map_stage(rig.at(0, 3), rig.at(3, 1), rows, inner, from, to, function, scale, shift, first, second),
                });
                rig.expect_alike(values);
            }
        }
    }

    TYPED_TEST(StridedKernelGpuTest, EveryOperationGivesTheBitsOfTheShaderItWasWrittenFromHoweverItRepeats)
    {
        constexpr size_t count = 4100;
        StridedRig rig(count);
        const auto a = hostile_values(count, 21);
        const auto b = hostile_values(count, 22);
        rig.put(0, a);
        rig.put(1, b);

        const std::vector<std::pair<StridedShape, StridedShape>> shapes {
            { { 4001 }, { 4001 } }, { { 5, 7, 11, 9 }, { 7, 1, 9 } }, { { 1, 13, 1, 17 }, { 11, 1, 1, 1 } },
            { { 3, 1, 5, 1 }, { 1, 7, 1, 9 } }, { { 1 }, { 63 } }, { { 65, 2 }, { 1 } }
        };
        for (const auto op : Reflect::get_enum_values<Arithmetic>()) {
            for (const auto& [left, right] : shapes) {
                SCOPED_TRACE(std::format("{} of {} and {} axes", Reflect::enum_to_string(op), left.size(), right.size()));
                rig.put(2, std::vector<float>(count, k_untouched));
                rig.put(3, std::vector<float>(count, k_untouched));
                const auto pairing = strided::pair_shapes(left, right);
                ASSERT_TRUE(pairing);
                const size_t made = strided::detail::element_count(pairing->shape);
                const strided::CombinePC pc { .a = rig.at(0), .b = rig.at(1), .dst = rig.at(2, 5), .extent = pairing->extent, .a_stride = pairing->a_stride,
                    .b_stride = pairing->b_stride, .count = static_cast<uint32_t>(made), .op = static_cast<uint32_t>(op), .value = -4.5F, .reserved = 0 };
                rig.context.record_stages({
                    strided::detail::make_grid_stage(strided::combine_shader, pc, made),
                    strided::combine_stage(op, rig.at(0), left, rig.at(1), right, rig.at(3, 5), -4.5F),
                });
                rig.expect_alike(a, b);
            }
        }
    }

    TYPED_TEST(StridedKernelGpuTest, ASumGivesTheBitsOfItsShaderAndMayBeWrittenOverEitherOperand)
    {
        constexpr size_t count = 3000;
        constexpr uint32_t added = 2881;
        StridedRig rig(count);
        const auto a = hostile_values(count, 31);
        const auto b = hostile_values(count, 32);
        rig.put(0, a);
        rig.put(1, b);
        const strided::AddPC pc { .a = rig.at(0), .b = rig.at(1), .dst = rig.at(2), .count = added, .reserved = 0 };
        rig.context.record_stages({ strided::detail::make_grid_stage(strided::add_shader, pc, added), strided::add_stage(rig.at(0), rig.at(1), rig.at(3), added) });
        rig.expect_alike(a, b);

        const auto want = rig.take(3);
        rig.context.record_stages({ strided::add_stage(rig.at(0), rig.at(1), rig.at(1), added) });
        const auto over = rig.take(1);
        for (size_t i = 0; i < count; ++i) {
            ASSERT_TRUE(same_bits(over[i], i < added ? want[i] : b[i])) << i;
        }
    }

    TYPED_TEST(StridedKernelGpuTest, AnElementwiseSpecAgreesWithTheStridedOneForEveryOperationThatReadsNoNumber)
    {
        constexpr size_t count = 1000;
        constexpr uint32_t made = 901;
        StridedRig rig(count);
        const auto a = hostile_values(count, 41);
        const auto b = hostile_values(count, 42);
        rig.put(0, a);
        rig.put(1, b);
        for (const auto op : Reflect::get_enum_values<Arithmetic>()) {
            SCOPED_TRACE(Reflect::enum_to_string(op));
            if (op == Arithmetic::Fill) {
                EXPECT_EQ(strided::elements_config(op).shader_id, Portal::Graphics::INVALID_SHADER);
                continue;
            }
            const strided::AddPC pc { .a = rig.at(0), .b = rig.at(1), .dst = rig.at(2), .count = made, .reserved = 0 };
            rig.context.record_stages({
                strided::detail::make_grid_stage(strided::elements_config(op), pc, made),
                strided::combine_stage(op, rig.at(0), StridedShape { made }, rig.at(1), StridedShape { made }, rig.at(3)),
            });
            rig.expect_alike(a, b);
        }
    }

    TYPED_TEST(StridedKernelGpuTest, AConfigNamesOneShaderUntilTheFoundryForgetsIt)
    {
        const auto first = strided::map_config(Activation::Gelu).shader_id;
        ASSERT_NE(first, Portal::Graphics::INVALID_SHADER);
        EXPECT_EQ(strided::map_config(Activation::Gelu).shader_id, first);
        EXPECT_NE(strided::map_config(Activation::GeluTanh).shader_id, first);

        Portal::Graphics::get_shader_foundry().destroy_shader(first);
        EXPECT_FALSE(Portal::Graphics::get_shader_foundry().is_loaded(first));
        EXPECT_TRUE(Portal::Graphics::get_shader_foundry().is_loaded(strided::map_config(Activation::Gelu).shader_id));
    }

    TYPED_TEST(StridedKernelGpuTest, PartsOfABufferAreWrittenWhereTheyBelongAndNotPastItsEnd)
    {
        constexpr size_t count = 20000;
        for (const bool recorded : { false, true }) {
            SCOPED_TRACE(recorded);
            StridedRig rig(count);
            if (recorded) {
                rig.context.set_recording(std::make_shared<Yantra::GpuDispatchRecorder>(true));
            }
            const auto values = hostile_values(count, 51);
            const std::span<const float> all(values);
            rig.context.upload_shared_part(0, 0, 3 * sizeof(float), std::as_bytes(all.subspan(3, 17000)));
            rig.context.upload_shared_part(0, 0, 19999 * sizeof(float), std::as_bytes(all.subspan(19999, 1)));
            rig.context.upload_shared_part(0, 0, 20000 * sizeof(float), {});
            EXPECT_THROW(rig.context.upload_shared_part(0, 0, 19999 * sizeof(float), std::as_bytes(all.first(2))), std::out_of_range);
            EXPECT_THROW(rig.context.upload_shared_part(0, 0, 6, std::as_bytes(all.first(1))), std::invalid_argument);
            EXPECT_THROW(rig.context.upload_shared_part(0, 9, 0, std::as_bytes(all.first(1))), std::out_of_range);
            const auto got = rig.take(0);
            for (size_t i = 0; i < count; ++i) {
                const bool written = (i >= 3 && i < 17003) || i == 19999;
                ASSERT_TRUE(same_bits(got[i], written ? values[i] : k_untouched)) << i;
            }
        }
    }

} // namespace
} // namespace MayaFlux::Test
