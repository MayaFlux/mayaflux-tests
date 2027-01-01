#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <stdexcept>
#include <string_view>

#include "../../support/concurrent_support.hpp"
#include "../../support/log_capture.hpp"
#include "../../support/vulkan_test_support.hpp"

#include "../../support/portal_device.hpp"

#include "MayaFlux/Portal/Graphics/ComputePress.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Portal::Graphics::ComputeStage;
    using Portal::Graphics::DescriptorBindingInfo;
    using Portal::Graphics::GpuBufferBinding;
    using Portal::Graphics::INVALID_COMPUTE_PIPELINE;
    using Portal::Graphics::INVALID_SHADER;
    using Portal::Graphics::ShaderID;
    using Portal::Graphics::ShaderStage;

    using CommandType = Portal::Graphics::CommandRelay::CommandBufferType;

    constexpr uint32_t k_words = 16;
    constexpr size_t k_bytes = k_words * sizeof(uint32_t);

    constexpr std::string_view k_compute_source = R"(#version 450
layout(local_size_x = 16) in;
layout(set = 0, binding = 0, std430) buffer Data { uint values[]; };
layout(push_constant) uniform PC { uint factor; } pc;
void main()
{
    values[gl_GlobalInvocationID.x] *= pc.factor;
}
)";

    constexpr std::string_view k_affine_source = R"(#version 450
layout(local_size_x = 16) in;
layout(set = 0, binding = 0, std430) buffer Data { uint values[]; };
layout(push_constant) uniform PC { uint scale; uint bias; } pc;
void main()
{
    values[gl_GlobalInvocationID.x] = values[gl_GlobalInvocationID.x] * pc.scale + pc.bias;
}
)";

    constexpr std::string_view k_scale_copy_source = R"(#version 450
layout(local_size_x = 16) in;
layout(set = 0, binding = 0, std430) readonly buffer In { uint in_values[]; };
layout(set = 0, binding = 1, std430) buffer Out { uint out_values[]; };
layout(push_constant) uniform PC { uint factor; } pc;
void main()
{
    out_values[gl_GlobalInvocationID.x] = in_values[gl_GlobalInvocationID.x] * pc.factor;
}
)";

    constexpr std::string_view k_two_set_add_source = R"(#version 450
layout(local_size_x = 16) in;
layout(set = 0, binding = 0, std430) buffer Data { uint values[]; };
layout(set = 1, binding = 0, std430) readonly buffer Extra { uint extra[]; };
void main()
{
    values[gl_GlobalInvocationID.x] += extra[gl_GlobalInvocationID.x];
}
)";

    constexpr std::string_view k_vertex_source = R"(#version 450
void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }
)";

    Portal::Graphics::ComputePress& press()
    {
        return Portal::Graphics::get_compute_press();
    }

    Portal::Graphics::ShaderFoundry& foundry()
    {
        return Portal::Graphics::get_shader_foundry();
    }

    Portal::Graphics::CommandRelay& relay()
    {
        return Portal::Graphics::get_command_relay();
    }

    class ComputePressTest : public ::testing::Test {
    protected:
        static void SetUpTestSuite()
        {
            if (!vulkan_unavailable_reason().empty()) {
                return;
            }
            auto backend = std::make_shared<Core::VulkanBackend>();
            if (backend->initialize(headless_graphics_config())) {
                s_backend = std::move(backend);
            }
        }

        static void TearDownTestSuite()
        {
            s_backend.reset();
        }

        void SetUp() override
        {
            if (!s_backend) {
                GTEST_SKIP() << "No usable Vulkan device: " << vulkan_unavailable_reason();
            }
            teardown_portal();
            ASSERT_TRUE(start_portal_device(s_backend));
            ASSERT_TRUE(press().initialize());
        }

        void TearDown() override
        {
            teardown_portal();
        }

        static const std::shared_ptr<Core::VulkanBackend>& backend() { return s_backend; }

        static void teardown_portal()
        {
            press().shutdown();
            end_portal_device();
        }

        static ShaderID compute_shader() { return foundry().load_shader(std::string(k_compute_source), ShaderStage::COMPUTE); }

        static uint32_t push_limit()
        {
            return s_backend->get_context().get_physical_device().getProperties().limits.maxPushConstantsSize;
        }

        static std::string push_block_source(uint32_t words)
        {
            return "#version 450\nlayout(local_size_x = 1) in;\n"
                   "layout(set = 0, binding = 0, std430) buffer Data { uint values[]; };\n"
                   "layout(push_constant) uniform PC { uint words["
                + std::to_string(words) + "]; } pc;\nvoid main() { values[0] = pc.words["
                + std::to_string(words - 1) + "]; }\n";
        }

        static std::vector<std::vector<DescriptorBindingInfo>> one_storage_binding()
        {
            return { { DescriptorBindingInfo { .set = 0, .binding = 0, .type = vk::DescriptorType::eStorageBuffer } } };
        }

        static std::unique_ptr<RawVulkanBuffer> storage_buffer()
        {
            return std::make_unique<RawVulkanBuffer>(*s_backend, k_bytes,
                vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eIndirectBuffer
                    | vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc,
                true);
        }

        static void fill_ascending(const RawVulkanBuffer& buffer)
        {
            std::vector<uint32_t> words(k_words);
            std::iota(words.begin(), words.end(), 1U);
            std::memcpy(buffer.mapped(), words.data(), k_bytes);
        }

        static std::vector<uint32_t> words(const RawVulkanBuffer& buffer)
        {
            std::vector<uint32_t> out(k_words);
            std::memcpy(out.data(), buffer.mapped(), k_bytes);
            return out;
        }

        static std::vector<uint32_t> ascending_times(uint32_t factor)
        {
            std::vector<uint32_t> expected(k_words);
            std::iota(expected.begin(), expected.end(), 1U);
            for (auto& value : expected) {
                value *= factor;
            }
            return expected;
        }

        static ShaderID shader_from(std::string_view source)
        {
            return foundry().load_shader(std::string(source), ShaderStage::COMPUTE);
        }

        static void zero(const RawVulkanBuffer& buffer)
        {
            std::memset(buffer.mapped(), 0, k_bytes);
        }

        static Portal::Graphics::PushDescriptorWrite storage_write(
            uint32_t binding, const RawVulkanBuffer& buffer)
        {
            Portal::Graphics::PushDescriptorWrite write;
            write.binding = binding;
            write.buffer = vk::DescriptorBufferInfo(buffer.buffer(), 0, k_bytes);
            return write;
        }

        static std::vector<std::vector<DescriptorBindingInfo>> in_out_bindings()
        {
            return { {
                DescriptorBindingInfo { .set = 0, .binding = 0, .type = vk::DescriptorType::eStorageBuffer },
                DescriptorBindingInfo { .set = 0, .binding = 1, .type = vk::DescriptorType::eStorageBuffer },
            } };
        }

        static std::vector<std::vector<DescriptorBindingInfo>> two_single_binding_sets()
        {
            return {
                { DescriptorBindingInfo { .set = 0, .binding = 0, .type = vk::DescriptorType::eStorageBuffer } },
                { DescriptorBindingInfo { .set = 1, .binding = 0, .type = vk::DescriptorType::eStorageBuffer } },
            };
        }

    private:
        static inline std::shared_ptr<Core::VulkanBackend> s_backend;
    };

    // ------------------------------------------------------------------
    // Lifecycle
    // ------------------------------------------------------------------

    TEST_F(ComputePressTest, InitializeNeedsAnInitializedShaderFoundry)
    {
        press().shutdown();
        end_portal_device();

        EXPECT_FALSE(press().initialize());
        EXPECT_FALSE(press().is_initialized());
        EXPECT_EQ(press().create_pipeline(1), INVALID_COMPUTE_PIPELINE);
    }

    TEST_F(ComputePressTest, InitializingAgainReportsSuccess)
    {
        EXPECT_TRUE(press().initialize());
        EXPECT_TRUE(press().is_initialized());
    }

    TEST_F(ComputePressTest, ShutdownIsRepeatableAndThePressInitializesAgain)
    {
        press().shutdown();

        EXPECT_NO_THROW(press().shutdown());
        EXPECT_FALSE(press().is_initialized());
        EXPECT_TRUE(press().initialize());
        EXPECT_NE(press().create_pipeline(compute_shader(), one_storage_binding(), sizeof(uint32_t)), INVALID_COMPUTE_PIPELINE);
    }

    // ------------------------------------------------------------------
    // Pipelines
    // ------------------------------------------------------------------

    TEST_F(ComputePressTest, UnknownShaderIdsAndNonComputeShadersAreRefused)
    {
        const ShaderID vertex = foundry().load_shader(std::string(k_vertex_source), ShaderStage::VERTEX);
        ASSERT_NE(vertex, INVALID_SHADER);

        EXPECT_EQ(press().create_pipeline(9999), INVALID_COMPUTE_PIPELINE);
        EXPECT_EQ(press().create_pipeline(vertex), INVALID_COMPUTE_PIPELINE);
        EXPECT_EQ(press().create_pipeline_auto(9999), INVALID_COMPUTE_PIPELINE);
    }

    TEST_F(ComputePressTest, ComputeShaderCreatesPipelinesWithDistinctIds)
    {
        const ShaderID shader = compute_shader();
        ASSERT_NE(shader, INVALID_SHADER);

        const auto first = press().create_pipeline(shader, one_storage_binding(), sizeof(uint32_t));
        const auto second = press().create_pipeline(shader, one_storage_binding(), sizeof(uint32_t));

        EXPECT_NE(first, INVALID_COMPUTE_PIPELINE);
        EXPECT_NE(second, INVALID_COMPUTE_PIPELINE);
        EXPECT_NE(first, second);
    }

    TEST_F(ComputePressTest, AutoPipelineTakesItsLayoutAndPushConstantsFromReflection)
    {
        const auto id = press().create_pipeline_auto(compute_shader());
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);

        const auto sets = press().allocate_pipeline_descriptors(id);

        ASSERT_EQ(sets.size(), 1U);
        EXPECT_TRUE(foundry().get_descriptor_set(sets[0]));
    }

    TEST_F(ComputePressTest, OneSetIsAllocatedPerLayoutAndAnUnknownPipelineGivesNothing)
    {
        const auto id = press().create_pipeline(compute_shader(), one_storage_binding(), sizeof(uint32_t));
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);

        EXPECT_EQ(press().allocate_pipeline_descriptors(id).size(), 1U);
        EXPECT_TRUE(press().allocate_pipeline_descriptors(9999).empty());
    }

    TEST_F(ComputePressTest, DestroyPipelineIgnoresUnknownIdsAndRepeats)
    {
        const auto id = press().create_pipeline(compute_shader(), one_storage_binding(), sizeof(uint32_t));
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);

        press().destroy_pipeline(id);

        EXPECT_TRUE(press().allocate_pipeline_descriptors(id).empty());
        EXPECT_NO_THROW(press().destroy_pipeline(id));
        EXPECT_NO_THROW(press().destroy_pipeline(9999));
    }

    // ------------------------------------------------------------------
    // Recording and dispatch
    // ------------------------------------------------------------------

    TEST_F(ComputePressTest, BindAllAndDispatchRunTheKernelOverTheBoundBuffer)
    {
        const auto id = press().create_pipeline(compute_shader(), one_storage_binding(), sizeof(uint32_t));
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
        const auto sets = press().allocate_pipeline_descriptors(id);
        ASSERT_EQ(sets.size(), 1U);
        const auto buffer = storage_buffer();
        fill_ascending(*buffer);
        foundry().update_descriptor_buffer(sets[0], 0, vk::DescriptorType::eStorageBuffer, buffer->buffer(), 0, k_bytes);
        const uint32_t factor = 3;

        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        press().bind_all(cmd, id, sets, &factor, sizeof(factor));
        press().dispatch(cmd, 1, 1, 1);
        relay().submit_and_wait(cmd);

        EXPECT_EQ(words(*buffer), ascending_times(3));
    }

    // ------------------------------------------------------------------
    // Push descriptors
    // ------------------------------------------------------------------

    TEST_F(ComputePressTest, PushSetCarriesItsBindingsWithoutAllocatingASet)
    {
        const auto id = press().create_pipeline(shader_from(k_scale_copy_source), in_out_bindings(),
            sizeof(uint32_t), std::optional<size_t> { 0 });
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
        EXPECT_TRUE(press().allocate_pipeline_descriptors(id).empty());
        const auto in = storage_buffer();
        const auto out = storage_buffer();
        fill_ascending(*in);
        zero(*out);
        const uint32_t factor = 3;

        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        press().bind_pipeline(cmd, id);
        press().push_descriptors(cmd, id, { storage_write(0, *in), storage_write(1, *out) });
        press().push_constants(cmd, id, &factor, sizeof(factor));
        press().dispatch(cmd, 1, 1, 1);
        relay().submit_and_wait(cmd);

        EXPECT_EQ(words(*out), ascending_times(3));
        EXPECT_EQ(words(*in), ascending_times(1));
    }

    TEST_F(ComputePressTest, RepushingBetweenDispatchesReadsTheNewBindings)
    {
        const auto id = press().create_pipeline(shader_from(k_scale_copy_source), in_out_bindings(),
            sizeof(uint32_t), std::optional<size_t> { 0 });
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
        const auto in = storage_buffer();
        const auto first = storage_buffer();
        const auto second = storage_buffer();
        fill_ascending(*in);
        zero(*first);
        zero(*second);
        const uint32_t twice = 2;
        const uint32_t five_times = 5;

        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        press().bind_pipeline(cmd, id);
        press().push_descriptors(cmd, id, { storage_write(0, *in), storage_write(1, *first) });
        press().push_constants(cmd, id, &twice, sizeof(twice));
        press().dispatch(cmd, 1, 1, 1);
        press().push_descriptors(cmd, id, { storage_write(0, *in), storage_write(1, *second) });
        press().push_constants(cmd, id, &five_times, sizeof(five_times));
        press().dispatch(cmd, 1, 1, 1);
        relay().submit_and_wait(cmd);

        EXPECT_EQ(words(*first), ascending_times(2));
        EXPECT_EQ(words(*second), ascending_times(5));
    }

    TEST_F(ComputePressTest, PushSetFirstLeavesLaterSetsOnPooledDescriptors)
    {
        const auto id = press().create_pipeline(shader_from(k_two_set_add_source),
            two_single_binding_sets(), 0, std::optional<size_t> { 0 });
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
        const auto sets = press().allocate_pipeline_descriptors(id);
        ASSERT_EQ(sets.size(), 1U);
        const auto data = storage_buffer();
        const auto extra = storage_buffer();
        fill_ascending(*data);
        fill_ascending(*extra);
        foundry().update_descriptor_buffer(sets[0], 0, vk::DescriptorType::eStorageBuffer,
            extra->buffer(), 0, k_bytes);

        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        press().bind_pipeline(cmd, id);
        press().bind_descriptor_sets(cmd, id, sets);
        press().push_descriptors(cmd, id, { storage_write(0, *data) });
        press().dispatch(cmd, 1, 1, 1);
        relay().submit_and_wait(cmd);

        EXPECT_EQ(words(*data), ascending_times(2));
    }

    TEST_F(ComputePressTest, PushSetLastLeavesEarlierSetsOnPooledDescriptors)
    {
        const auto id = press().create_pipeline(shader_from(k_two_set_add_source),
            two_single_binding_sets(), 0, std::optional<size_t> { 1 });
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
        const auto sets = press().allocate_pipeline_descriptors(id);
        ASSERT_EQ(sets.size(), 1U);
        const auto data = storage_buffer();
        const auto extra = storage_buffer();
        fill_ascending(*data);
        fill_ascending(*extra);
        foundry().update_descriptor_buffer(sets[0], 0, vk::DescriptorType::eStorageBuffer,
            data->buffer(), 0, k_bytes);

        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        press().bind_pipeline(cmd, id);
        press().bind_descriptor_sets(cmd, id, sets);
        press().push_descriptors(cmd, id, { storage_write(0, *extra) });
        press().dispatch(cmd, 1, 1, 1);
        relay().submit_and_wait(cmd);

        EXPECT_EQ(words(*data), ascending_times(2));
    }

    TEST_F(ComputePressTest, PushSetMustBeTheFirstOrLastOfTheSets)
    {
        const std::vector<std::vector<DescriptorBindingInfo>> three_sets(3,
            std::vector<DescriptorBindingInfo> {
                DescriptorBindingInfo { .set = 0, .binding = 0, .type = vk::DescriptorType::eStorageBuffer } });
        const ShaderID shader = compute_shader();

        EXPECT_EQ(press().create_pipeline(shader, three_sets, 0, std::optional<size_t> { 1 }),
            INVALID_COMPUTE_PIPELINE);
        EXPECT_EQ(press().create_pipeline(shader, three_sets, 0, std::optional<size_t> { 3 }),
            INVALID_COMPUTE_PIPELINE);
    }

    TEST_F(ComputePressTest, PushingWithoutAPushSetOrWithUnknownIdsIsIgnored)
    {
        const auto plain = press().create_pipeline(compute_shader(), one_storage_binding(), sizeof(uint32_t));
        const auto pushed = press().create_pipeline(shader_from(k_scale_copy_source), in_out_bindings(),
            sizeof(uint32_t), std::optional<size_t> { 0 });
        ASSERT_NE(plain, INVALID_COMPUTE_PIPELINE);
        ASSERT_NE(pushed, INVALID_COMPUTE_PIPELINE);
        const auto buffer = storage_buffer();

        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        EXPECT_NO_THROW(press().push_descriptors(cmd, plain, { storage_write(0, *buffer) }));
        EXPECT_NO_THROW(press().push_descriptors(cmd, 9999, { storage_write(0, *buffer) }));
        EXPECT_NO_THROW(press().push_descriptors(9999, pushed, { storage_write(0, *buffer) }));
        relay().submit_and_wait(cmd);
    }

    TEST_F(ComputePressTest, IndirectDispatchReadsItsGroupCountFromABuffer)
    {
        const auto id = press().create_pipeline(compute_shader(), one_storage_binding(), sizeof(uint32_t));
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
        const auto sets = press().allocate_pipeline_descriptors(id);
        const auto data = storage_buffer();
        fill_ascending(*data);
        foundry().update_descriptor_buffer(sets.at(0), 0, vk::DescriptorType::eStorageBuffer, data->buffer(), 0, k_bytes);
        const auto indirect = storage_buffer();
        const std::array<uint32_t, 3> groups { 1, 1, 1 };
        std::memcpy(indirect->mapped(), groups.data(), sizeof(groups));
        const uint32_t factor = 5;

        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        press().bind_all(cmd, id, sets, &factor, sizeof(factor));
        press().dispatch_indirect(cmd, indirect->buffer(), 0);
        relay().submit_and_wait(cmd);

        EXPECT_EQ(words(*data), ascending_times(5));
    }

    TEST_F(ComputePressTest, RecordSequenceRunsEveryStageInOrderWithBarriersBetweenThem)
    {
        const auto id = press().create_pipeline(compute_shader(), one_storage_binding(), sizeof(uint32_t));
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
        const auto sets = press().allocate_pipeline_descriptors(id);
        const auto buffer = storage_buffer();
        fill_ascending(*buffer);
        foundry().update_descriptor_buffer(sets.at(0), 0, vk::DescriptorType::eStorageBuffer, buffer->buffer(), 0, k_bytes);

        auto stage_with = [&](uint32_t factor) {
            ComputeStage stage {};
            stage.pipeline_id = id;
            stage.descriptor_set_ids = sets;
            stage.groups = { 1, 1, 1 };
            stage.push_constant_data.resize(sizeof(factor));
            std::memcpy(stage.push_constant_data.data(), &factor, sizeof(factor));
            return stage;
        };

        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        press().record_sequence(cmd, { stage_with(2), stage_with(3) });
        relay().submit_and_wait(cmd);

        EXPECT_EQ(words(*buffer), ascending_times(6));
    }

    TEST_F(ComputePressTest, PushingAtAnOffsetReplacesOnlyThatPartOfTheBlock)
    {
        const ShaderID shader = foundry().load_shader(std::string(k_affine_source), ShaderStage::COMPUTE);
        ASSERT_NE(shader, INVALID_SHADER);
        const auto id = press().create_pipeline(shader, one_storage_binding(), 2 * sizeof(uint32_t));
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
        const auto sets = press().allocate_pipeline_descriptors(id);
        ASSERT_EQ(sets.size(), 1U);
        const auto buffer = storage_buffer();
        fill_ascending(*buffer);
        foundry().update_descriptor_buffer(sets[0], 0, vk::DescriptorType::eStorageBuffer, buffer->buffer(), 0, k_bytes);
        const std::array<uint32_t, 2> block { 2U, 100U };
        const uint32_t bias = 7;

        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        press().bind_all(cmd, id, sets, block.data(), sizeof(block));
        press().push_constants(cmd, id, &bias, sizeof(bias), sizeof(uint32_t));
        press().dispatch(cmd, 1, 1, 1);
        relay().submit_and_wait(cmd);

        std::vector<uint32_t> expected = ascending_times(2);
        for (auto& value : expected) {
            value += 7U;
        }
        EXPECT_EQ(words(*buffer), expected);
    }

    TEST_F(ComputePressTest, PushingBeyondTheDeclaredBlockIsRefused)
    {
        const ShaderID shader = foundry().load_shader(std::string(k_affine_source), ShaderStage::COMPUTE);
        ASSERT_NE(shader, INVALID_SHADER);
        const auto id = press().create_pipeline(shader, one_storage_binding(), 2 * sizeof(uint32_t));
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
        const auto sets = press().allocate_pipeline_descriptors(id);
        ASSERT_EQ(sets.size(), 1U);
        const auto buffer = storage_buffer();
        fill_ascending(*buffer);
        foundry().update_descriptor_buffer(sets[0], 0, vk::DescriptorType::eStorageBuffer, buffer->buffer(), 0, k_bytes);
        const std::array<uint32_t, 2> block { 2U, 100U };
        const uint32_t stray = 9;

        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        press().bind_all(cmd, id, sets, block.data(), sizeof(block));
        press().push_constants(cmd, id, &stray, sizeof(stray), 2 * sizeof(uint32_t));
        press().push_constants(cmd, id, block.data(), sizeof(block), sizeof(uint32_t));
        press().push_constants(9999, id, &stray, sizeof(stray), 0);
        press().dispatch(cmd, 1, 1, 1);
        relay().submit_and_wait(cmd);

        std::vector<uint32_t> expected = ascending_times(2);
        for (auto& value : expected) {
            value += 100U;
        }
        EXPECT_EQ(words(*buffer), expected);
    }

    TEST_F(ComputePressTest, PushingAtAnOffsetOnAnUnknownPipelineIsIgnored)
    {
        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        const uint32_t value = 1;

        EXPECT_NO_THROW(press().push_constants(cmd, 9999, &value, sizeof(value), 0));

        relay().submit_and_wait(cmd);
    }

    TEST_F(ComputePressTest, RecordingWithUnknownIdsIsIgnored)
    {
        const auto id = press().create_pipeline(compute_shader(), one_storage_binding(), sizeof(uint32_t));
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
        const auto cmd = relay().begin_commands(CommandType::COMPUTE);
        const uint32_t factor = 1;

        EXPECT_NO_THROW(press().bind_pipeline(cmd, 9999));
        EXPECT_NO_THROW(press().bind_pipeline(9999, id));
        EXPECT_NO_THROW(press().bind_descriptor_sets(cmd, 9999, {}));
        EXPECT_NO_THROW(press().push_constants(cmd, 9999, &factor, sizeof(factor)));
        EXPECT_NO_THROW(press().push_constants(9999, id, &factor, sizeof(factor)));
        EXPECT_NO_THROW(press().dispatch(9999, 1, 1, 1));
        EXPECT_NO_THROW(press().dispatch_indirect(9999, vk::Buffer {}, 0));

        relay().submit_and_wait(cmd);
    }

    TEST_F(ComputePressTest, BindingAnUnknownDescriptorSetThrowsFromTheFoundry)
    {
        const auto id = press().create_pipeline(compute_shader(), one_storage_binding(), sizeof(uint32_t));
        ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
        const auto cmd = relay().begin_commands(CommandType::COMPUTE);

        EXPECT_THROW(press().bind_descriptor_sets(cmd, id, { 9999 }), std::invalid_argument);

        relay().submit_and_wait(cmd);
    }


    // ------------------------------------------------------------------
    // Threads
    // ------------------------------------------------------------------

    constexpr size_t k_press_threads = 6;

    MAYAFLUX_TEST_WITH(TEST_F, ComputePressTest, ThreadsCreatingAndRunningPipelinesAtOnceEachGetTheirOwnResult, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
    {
        constexpr size_t k_each = 4;
        LogCapture::install();
        LogCapture::clear();
        const ShaderID shader = compute_shader();
        ASSERT_NE(shader, INVALID_SHADER);

        std::vector<std::unique_ptr<RawVulkanBuffer>> buffers;
        for (size_t i = 0; i < k_press_threads; ++i) {
            buffers.push_back(storage_buffer());
        }
        std::vector<std::vector<Portal::Graphics::ComputePipelineID>> ids(k_press_threads);

        run_threads_together(k_press_threads, [&](size_t thread) {
            for (size_t i = 0; i < k_each; ++i) {
                const auto id = press().create_pipeline(shader, one_storage_binding(), sizeof(uint32_t));
                ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);
                ids[thread].push_back(id);
            }

            const auto id = ids[thread].back();
            const auto sets = press().allocate_pipeline_descriptors(id);
            ASSERT_EQ(sets.size(), 1U);
            const auto& buffer = *buffers[thread];
            fill_ascending(buffer);
            foundry().update_descriptor_buffer(sets[0], 0, vk::DescriptorType::eStorageBuffer, buffer.buffer(), 0, k_bytes);
            const auto factor = static_cast<uint32_t>(thread + 2);

            const auto cmd = relay().begin_commands(CommandType::COMPUTE);
            press().bind_all(cmd, id, sets, &factor, sizeof(factor));
            press().dispatch(cmd, 1, 1, 1);
            relay().submit_and_wait(cmd);

            EXPECT_EQ(words(buffer), ascending_times(factor)) << "thread " << thread;
        });

        std::vector<Portal::Graphics::ComputePipelineID> all;
        for (const auto& thread_ids : ids) {
            for (const auto id : thread_ids) {
                EXPECT_TRUE(press().has_pipeline(id));
                all.push_back(id);
            }
        }
        ASSERT_EQ(all.size(), k_press_threads * k_each);
        std::ranges::sort(all);
        EXPECT_EQ(std::ranges::adjacent_find(all), all.end());
        expect_no_validation_messages();
    }

    TEST_F(ComputePressTest, PushConstantsPastTheDeviceLimitAreRefused)
    {
        LogCapture::install();
        const uint32_t words = push_limit() / sizeof(uint32_t) + 1;
        const ShaderID oversized = shader_from(push_block_source(words));
        ASSERT_NE(oversized, INVALID_SHADER);
        LogCapture::clear();

        EXPECT_EQ(press().create_pipeline(oversized, one_storage_binding(), words * sizeof(uint32_t)),
            INVALID_COMPUTE_PIPELINE);
        EXPECT_TRUE(LogCapture::contains("exceed the device limit"));
    }

    TEST_F(ComputePressTest, ABlockTheShaderDeclaresPastTheLimitIsRefusedEvenWhenTheCallerSaysLess)
    {
        const ShaderID oversized = shader_from(push_block_source(push_limit() / sizeof(uint32_t) + 1));
        ASSERT_NE(oversized, INVALID_SHADER);

        EXPECT_EQ(press().create_pipeline(oversized, one_storage_binding(), sizeof(uint32_t)), INVALID_COMPUTE_PIPELINE);
    }

    TEST_F(ComputePressTest, ASizePastTheLimitIsRefusedEvenForASmallBlock)
    {
        EXPECT_EQ(press().create_pipeline(compute_shader(), one_storage_binding(), push_limit() + 4),
            INVALID_COMPUTE_PIPELINE);
    }

    TEST_F(ComputePressTest, ABlockOfExactlyTheDeviceLimitIsAccepted)
    {
        const uint32_t words = push_limit() / sizeof(uint32_t);
        const ShaderID full = shader_from(push_block_source(words));
        ASSERT_NE(full, INVALID_SHADER);

        EXPECT_NE(press().create_pipeline(full, one_storage_binding(), words * sizeof(uint32_t)), INVALID_COMPUTE_PIPELINE);
    }

    MAYAFLUX_TEST_WITH(TEST_F, ComputePressTest, ThreadsDestroyingOnePipelineTogetherCleanItUpOnce, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
    {
        LogCapture::install();
        LogCapture::clear();
        const ShaderID shader = compute_shader();

        for (int round = 0; round < 20; ++round) {
            const auto id = press().create_pipeline(shader, one_storage_binding(), sizeof(uint32_t));
            ASSERT_NE(id, INVALID_COMPUTE_PIPELINE);

            run_threads_together(k_press_threads, [id](size_t) {
                press().destroy_pipeline(id);
            });

            EXPECT_FALSE(press().has_pipeline(id)) << "round " << round;
        }

        relay().submit_and_wait(relay().begin_commands(CommandType::COMPUTE));
        relay().wait_submitted();
        relay().submit_and_wait(relay().begin_commands(CommandType::COMPUTE));
        expect_no_validation_messages();
    }

} // namespace
} // namespace MayaFlux::Test
