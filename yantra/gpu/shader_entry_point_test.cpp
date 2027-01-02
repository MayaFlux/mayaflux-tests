#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/entry_point_shader.hpp"
#include "../../support/gpu_dispatch_test_support.hpp"
#include "../../support/scoped_working_dir.hpp"

#include "MayaFlux/Yantra/Executors/ShaderExecutionContext.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Yantra::ShaderExecutionContext;

    template <typename Fixture>
    class ShaderEntryPointGpuTest : public Fixture { };

    using EntryPointHardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(ShaderEntryPointGpuTest, EntryPointHardwareOptions);

    TYPED_TEST(ShaderEntryPointGpuTest, OneContextRunsEveryFunctionOfASpirvFile)
    {
        const ScopedWorkingDir cwd;
        EntryPoints::write_spirv(relay().get_device(), "kernels.spv", EntryPoints::k_two_kernels, vk::ShaderStageFlagBits::eCompute, "eleven");
        const std::vector<uint32_t> words(4, 1U);
        const auto type = Portal::Graphics::GpuBufferBinding::ElementType::UINT32;

        ShaderExecutionContext<> context({ .shader_path = "kernels.spv", .workgroup_size = { 8, 1, 1 }, .entry_point = "eleven" });
        context.in_out(0, words, type).in_out(1, words, type);
        context.set_output_size(0, 16);
        context.set_output_size(1, 16);
        const auto first = context.execute({}, Yantra::ExecutionContext {});
        EXPECT_EQ(ShaderExecutionContext<>::read_output<uint32_t>(first, 0), (std::vector<uint32_t> { 11, 1, 1, 1 }));
        EXPECT_EQ(ShaderExecutionContext<>::read_output<uint32_t>(first, 1), words);

        context.swap_shader({ .shader_path = "kernels.spv", .workgroup_size = { 16, 2, 1 }, .push_constant_size = 8, .entry_point = "pushed" });
        context.push(std::array<uint32_t, 2> { 5, 77 });
        const auto second = context.execute({}, Yantra::ExecutionContext {});
        EXPECT_EQ(ShaderExecutionContext<>::read_output<uint32_t>(second, 0), words);
        EXPECT_EQ(ShaderExecutionContext<>::read_output<uint32_t>(second, 1), (std::vector<uint32_t> { 77, 1, 1, 1 }));
    }

    TYPED_TEST(ShaderEntryPointGpuTest, OneContextRunsEveryFunctionOfAGlslFile)
    {
        const ScopedWorkingDir cwd;
        cwd.write("pair.comp", EntryPoints::k_two_functions);

        ShaderExecutionContext<> context({ .shader_path = "pair.comp", .workgroup_size = { 4, 1, 1 }, .entry_point = "doubled" });
        context.in_out(0, std::vector<uint32_t> { 1, 2, 3, 4 }, Portal::Graphics::GpuBufferBinding::ElementType::UINT32);
        context.set_output_size(0, 16);
        const auto doubled = context.execute({}, Yantra::ExecutionContext {});
        EXPECT_EQ(ShaderExecutionContext<>::read_output<uint32_t>(doubled, 0), (std::vector<uint32_t> { 2, 4, 6, 8 }));

        context.swap_shader({ .shader_path = "pair.comp", .workgroup_size = { 4, 1, 1 }, .entry_point = "raised" });
        const auto raised = context.execute({}, Yantra::ExecutionContext {});
        EXPECT_EQ(ShaderExecutionContext<>::read_output<uint32_t>(raised, 0), (std::vector<uint32_t> { 101, 102, 103, 104 }));
    }

} // namespace
} // namespace MayaFlux::Test
