#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <stdexcept>
#include <string_view>

#include "../../support/concurrent_support.hpp"
#include "../../support/vulkan_test_support.hpp"

#include "../../support/portal_device.hpp"

#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKCommandManager.hpp"
#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/Portal/Graphics/CommandRelay.hpp"
#include "MayaFlux/Portal/Graphics/ShaderFoundry.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Portal::Graphics::DescriptorBufferWrite;
    using Portal::Graphics::DescriptorImageWrite;
    using Portal::Graphics::INVALID_COMMAND_BUFFER;
    using Portal::Graphics::INVALID_DESCRIPTOR_SET;
    using Portal::Graphics::CommandRelay;
    using Portal::Graphics::ShaderFoundry;

    using CommandType = CommandRelay::CommandBufferType;

    constexpr uint32_t k_shader_foundry_commands_words = 16;
    constexpr size_t k_shader_foundry_commands_bytes = k_shader_foundry_commands_words * sizeof(uint32_t);
    constexpr uint32_t k_pattern = 0xDEADBEEF;

    ShaderFoundry& shader_foundry_commands_foundry()
    {
        return Portal::Graphics::get_shader_foundry();
    }

    CommandRelay& shader_foundry_commands_relay()
    {
        return Portal::Graphics::get_command_relay();
    }

    class ShaderFoundryDeviceTest : public ::testing::Test {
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
            end_portal_device();
            ASSERT_TRUE(start_portal_device(s_backend));
        }

        void TearDown() override
        {
            end_portal_device();
        }

        static const std::shared_ptr<Core::VulkanBackend>& backend() { return s_backend; }

        static vk::Device device() { return s_backend->get_context().get_device(); }

        static std::unique_ptr<RawVulkanBuffer> host_buffer()
        {
            return std::make_unique<RawVulkanBuffer>(*s_backend, k_shader_foundry_commands_bytes,
                vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc
                    | vk::BufferUsageFlagBits::eStorageBuffer,
                true);
        }

        static std::vector<uint32_t> words(const RawVulkanBuffer& buffer)
        {
            std::vector<uint32_t> out(k_shader_foundry_commands_words);
            std::memcpy(out.data(), buffer.mapped(), k_shader_foundry_commands_bytes);
            return out;
        }

        static void clear(const RawVulkanBuffer& buffer)
        {
            std::memset(buffer.mapped(), 0, k_shader_foundry_commands_bytes);
        }

        class StorageLayout {
        public:
            StorageLayout()
            {
                const vk::DescriptorSetLayoutBinding binding(
                    0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute);
                const vk::DescriptorSetLayoutCreateInfo info({}, 1, &binding);
                m_layout = device().createDescriptorSetLayout(info);
            }

            ~StorageLayout() { device().destroyDescriptorSetLayout(m_layout); }

            StorageLayout(const StorageLayout&) = delete;
            StorageLayout& operator=(const StorageLayout&) = delete;
            StorageLayout(StorageLayout&&) = delete;
            StorageLayout& operator=(StorageLayout&&) = delete;

            [[nodiscard]] vk::DescriptorSetLayout get() const { return m_layout; }

        private:
            vk::DescriptorSetLayout m_layout;
        };

    private:
        static inline std::shared_ptr<Core::VulkanBackend> s_backend;
    };

    // ------------------------------------------------------------------
    // Descriptors
    // ------------------------------------------------------------------

    TEST_F(ShaderFoundryDeviceTest, AllocatedDescriptorSetsHaveDistinctIdsAndHandles)
    {
        StorageLayout layout;

        const auto first = shader_foundry_commands_foundry().allocate_descriptor_set(layout.get());
        const auto second = shader_foundry_commands_foundry().allocate_descriptor_set(layout.get());

        EXPECT_NE(first, INVALID_DESCRIPTOR_SET);
        EXPECT_NE(second, INVALID_DESCRIPTOR_SET);
        EXPECT_NE(first, second);
        EXPECT_TRUE(shader_foundry_commands_foundry().get_descriptor_set(first));
        EXPECT_NE(shader_foundry_commands_foundry().get_descriptor_set(first), shader_foundry_commands_foundry().get_descriptor_set(second));
    }

    TEST_F(ShaderFoundryDeviceTest, UnknownDescriptorSetIdThrows)
    {
        EXPECT_THROW(static_cast<void>(shader_foundry_commands_foundry().get_descriptor_set(9999)), std::invalid_argument);
    }

    TEST_F(ShaderFoundryDeviceTest, BufferWritesToAKnownSetAreAcceptedAndUnknownSetsAreSkipped)
    {
        StorageLayout layout;
        const auto set = shader_foundry_commands_foundry().allocate_descriptor_set(layout.get());
        const auto buffer = host_buffer();

        EXPECT_NO_THROW(shader_foundry_commands_foundry().update_descriptor_buffer(
            set, 0, vk::DescriptorType::eStorageBuffer, buffer->buffer(), 0, k_shader_foundry_commands_bytes));
        EXPECT_NO_THROW(shader_foundry_commands_foundry().update_descriptor_buffer(
            9999, 0, vk::DescriptorType::eStorageBuffer, buffer->buffer(), 0, k_shader_foundry_commands_bytes));

        const std::vector<DescriptorBufferWrite> writes {
            { .descriptor_set_id = 9999, .binding = 0, .type = vk::DescriptorType::eStorageBuffer, .buffer = buffer->buffer(), .offset = 0, .size = k_shader_foundry_commands_bytes },
            { .descriptor_set_id = set, .binding = 0, .type = vk::DescriptorType::eStorageBuffer, .buffer = buffer->buffer(), .offset = 0, .size = k_shader_foundry_commands_bytes }
        };
        EXPECT_NO_THROW(shader_foundry_commands_foundry().update_descriptor_buffers(writes));
        EXPECT_NO_THROW(shader_foundry_commands_foundry().update_descriptor_buffers({}));
    }

    TEST_F(ShaderFoundryDeviceTest, ImageWritesToAnUnknownSetAreSkipped)
    {
        EXPECT_NO_THROW(shader_foundry_commands_foundry().update_descriptor_image(
            9999, 0, vk::ImageView {}, vk::Sampler {}, vk::ImageLayout::eShaderReadOnlyOptimal));
        EXPECT_NO_THROW(shader_foundry_commands_foundry().update_descriptor_storage_image(
            9999, 0, vk::ImageView {}, vk::ImageLayout::eGeneral));

        const std::vector<DescriptorImageWrite> writes {
            { .descriptor_set_id = 9999, .binding = 0, .type = vk::DescriptorType::eStorageImage, .image_view = vk::ImageView {}, .sampler = vk::Sampler {}, .layout = vk::ImageLayout::eGeneral }
        };
        EXPECT_NO_THROW(shader_foundry_commands_foundry().update_descriptor_images(writes));
        EXPECT_NO_THROW(shader_foundry_commands_foundry().update_descriptor_images({}));
    }

    TEST_F(ShaderFoundryDeviceTest, ShutdownForgetsEveryDescriptorSet)
    {
        StorageLayout layout;
        const auto set = shader_foundry_commands_foundry().allocate_descriptor_set(layout.get());
        ASSERT_TRUE(shader_foundry_commands_foundry().get_descriptor_set(set));

        end_portal_device();
        ASSERT_TRUE(start_portal_device(backend()));

        EXPECT_THROW(static_cast<void>(shader_foundry_commands_foundry().get_descriptor_set(set)), std::invalid_argument);
    }

    // ------------------------------------------------------------------
    // Command buffers
    // ------------------------------------------------------------------

    struct TypeCase {
        std::string_view name;
        CommandType type;
    };

    class ShaderFoundryCommandTypeTest : public ShaderFoundryDeviceTest, public ::testing::WithParamInterface<TypeCase> { };

    MAYAFLUX_TEST_WITH(TEST_P, ShaderFoundryCommandTypeTest, BeginCommandsGivesADistinctBufferThatCanBeSubmitted, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        const auto first = shader_foundry_commands_relay().begin_commands(GetParam().type);
        const auto second = shader_foundry_commands_relay().begin_commands(GetParam().type);

        EXPECT_NE(first, INVALID_COMMAND_BUFFER);
        EXPECT_NE(second, INVALID_COMMAND_BUFFER);
        EXPECT_NE(first, second);
        EXPECT_TRUE(shader_foundry_commands_relay().get_command_buffer(first));
        EXPECT_NE(shader_foundry_commands_relay().get_command_buffer(first), shader_foundry_commands_relay().get_command_buffer(second));

        shader_foundry_commands_relay().submit_and_wait(first);
        shader_foundry_commands_relay().submit_and_wait(second);
        EXPECT_FALSE(shader_foundry_commands_relay().get_command_buffer(first));
    }

    INSTANTIATE_TEST_SUITE_P(Types, ShaderFoundryCommandTypeTest,
        ::testing::Values(
            TypeCase { "Graphics", CommandType::GRAPHICS },
            TypeCase { "Compute", CommandType::COMPUTE }),
        [](const ::testing::TestParamInfo<TypeCase>& info) { return std::string(info.param.name); });

    TEST_F(ShaderFoundryDeviceTest, EndCommandsSucceedsOnceAndFailsForUnknownOrFinishedBuffers)
    {
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);

        EXPECT_TRUE(shader_foundry_commands_relay().end_commands(id));
        EXPECT_FALSE(shader_foundry_commands_relay().end_commands(id));
        EXPECT_FALSE(shader_foundry_commands_relay().end_commands(9999));
        EXPECT_FALSE(shader_foundry_commands_relay().get_command_buffer(9999));
    }

    TEST_F(ShaderFoundryDeviceTest, SubmitAndWaitRunsTheRecordedWorkAndForgetsTheBuffer)
    {
        const auto buffer = host_buffer();
        clear(*buffer);
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        shader_foundry_commands_relay().get_command_buffer(id).fillBuffer(buffer->buffer(), 0, k_shader_foundry_commands_bytes, k_pattern);

        shader_foundry_commands_relay().submit_and_wait(id);

        EXPECT_EQ(words(*buffer), std::vector<uint32_t>(k_shader_foundry_commands_words, k_pattern));
        EXPECT_FALSE(shader_foundry_commands_relay().get_command_buffer(id));
    }

    TEST_F(ShaderFoundryDeviceTest, SubmitAndWaitOfAnUnknownBufferIsIgnored)
    {
        EXPECT_NO_THROW(shader_foundry_commands_relay().submit_and_wait(9999));
    }

    TEST_F(ShaderFoundryDeviceTest, ASubmittedBufferGoesByItselfWithWhatItHeldOnceItHasCompleted)
    {
        auto& relay = shader_foundry_commands_relay();
        Portal::Graphics::SlotArena arena;
        ASSERT_TRUE(arena.initialize(64, Portal::Graphics::BufferUsageHint::UNIFORM, 2));
        const auto buffer = host_buffer();
        clear(*buffer);

        TimelineGate gate(device());
        const std::array<vk::SemaphoreSubmitInfo, 1> waits { gate.closed() };
        ASSERT_TRUE(backend()->get_command_manager().submit(relay.get_graphics_queue(), {}, waits));

        const auto id = relay.begin_commands(CommandType::GRAPHICS);
        relay.get_command_buffer(id).fillBuffer(buffer->buffer(), 0, k_shader_foundry_commands_bytes, k_pattern);
        relay.hold_until_complete(id, arena.lease(0));
        const auto point = relay.submit_async(id);
        ASSERT_TRUE(point);
        relay.end_commands(relay.begin_commands(CommandType::GRAPHICS));
        EXPECT_FALSE(relay.is_complete(point));
        EXPECT_TRUE(relay.get_command_buffer(id)) << "freed while the device could still run it";
        EXPECT_EQ(arena.acquire(), 1U) << "the slot was given up early";

        gate.open();
        relay.wait_for(point);
        EXPECT_TRUE(relay.is_complete(point));
        EXPECT_EQ(words(*buffer), std::vector<uint32_t>(k_shader_foundry_commands_words, k_pattern));
        relay.end_commands(relay.begin_commands(CommandType::GRAPHICS));
        EXPECT_FALSE(relay.get_command_buffer(id));
        EXPECT_EQ(arena.acquire(), 0U);
        EXPECT_TRUE(relay.is_complete(point));
        arena.release();
    }

    TEST_F(ShaderFoundryDeviceTest, SeveralBuffersGoInOneSubmissionInTheOrderGiven)
    {
        auto& relay = shader_foundry_commands_relay();
        const auto& manager = backend()->get_command_manager();
        const auto buffer = host_buffer();
        clear(*buffer);
        const uint32_t timeline = manager.timeline_index(relay.get_compute_queue());

        const auto later = relay.begin_commands(CommandType::COMPUTE);
        relay.get_command_buffer(later).fillBuffer(buffer->buffer(), 0, k_shader_foundry_commands_bytes / 2, 2U);
        const auto earlier = relay.begin_commands(CommandType::COMPUTE);
        relay.get_command_buffer(earlier).fillBuffer(buffer->buffer(), 0, k_shader_foundry_commands_bytes, 1U);
        relay.memory_barrier(earlier, vk::AccessFlagBits2::eTransferWrite, vk::AccessFlagBits2::eTransferWrite,
            vk::PipelineStageFlagBits2::eTransfer, vk::PipelineStageFlagBits2::eTransfer);

        const auto before = manager.submitted_value(timeline);
        const std::array order { earlier, later };
        const auto point = relay.submit_async(order);
        ASSERT_TRUE(point);
        EXPECT_EQ(manager.submitted_value(timeline), before + 1);
        relay.wait_for(point);
        EXPECT_TRUE(relay.is_complete(point));

        std::vector<uint32_t> want(k_shader_foundry_commands_words, 1U);
        std::fill_n(want.begin(), want.size() / 2, 2U);
        EXPECT_EQ(words(*buffer), want);

        static_cast<void>(relay.submit_async(relay.begin_commands(CommandType::COMPUTE)));
        EXPECT_FALSE(relay.get_command_buffer(earlier));
        EXPECT_FALSE(relay.get_command_buffer(later));
    }

    TEST_F(ShaderFoundryDeviceTest, AListWithOneBufferThatCannotBeSubmittedLeavesTheOthersAlone)
    {
        auto& relay = shader_foundry_commands_relay();
        const auto good = relay.begin_commands(CommandType::COMPUTE);
        const auto ended = relay.begin_commands(CommandType::COMPUTE);
        ASSERT_TRUE(relay.end_commands(ended));
        const auto graphics = relay.begin_commands(CommandType::GRAPHICS);

        EXPECT_FALSE(relay.submit_async(std::span<const Portal::Graphics::CommandBufferID> {}));
        for (const auto bad : { ended, graphics, Portal::Graphics::CommandBufferID { 9999 } }) {
            EXPECT_FALSE(relay.submit_async(std::array { good, bad }));
        }

        const auto point = relay.submit_async(good);
        EXPECT_TRUE(point);
        relay.wait_for(point);
        relay.submit_and_wait(graphics);
    }

    TEST_F(ShaderFoundryDeviceTest, ALeaseHeldOnACommandBufferIsReleasedWhenASynchronousSubmitCompletes)
    {
        Portal::Graphics::SlotArena arena;
        ASSERT_TRUE(arena.initialize(64, Portal::Graphics::BufferUsageHint::UNIFORM, 2));

        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        shader_foundry_commands_relay().hold_until_complete(id, arena.lease(0));
        EXPECT_EQ(arena.acquire(), 1U);

        shader_foundry_commands_relay().submit_and_wait(id);

        EXPECT_EQ(arena.acquire(), 0U);
        arena.release();
    }

    TEST_F(ShaderFoundryDeviceTest, ALeaseOnACommandBufferRetiredWithoutSubmitIsReleasedWithIt)
    {
        Portal::Graphics::SlotArena arena;
        ASSERT_TRUE(arena.initialize(64, Portal::Graphics::BufferUsageHint::UNIFORM, 2));

        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        shader_foundry_commands_relay().hold_until_complete(id, arena.lease(0));
        EXPECT_EQ(arena.acquire(), 1U);

        const std::array<Portal::Graphics::CommandBufferID, 1> ids { id };
        shader_foundry_commands_relay().retire_after_submit(ids);
        backend()->wait_idle();
        shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);

        EXPECT_EQ(arena.acquire(), 0U);
        arena.release();
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryDeviceTest, RecordedImageReadSurvivesCleanupBeforeSubmit, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
    {
        auto& resources = backend()->get_resource_manager();
        auto image = std::make_shared<Core::VKImage>(4, 4, 1, vk::Format::eR8G8B8A8Unorm,
            Core::VKImage::Usage::TEXTURE_2D);
        resources.initialize_image(image);
        const std::array<uint8_t, 64> expected = [] {
            std::array<uint8_t, 64> bytes {};
            std::iota(bytes.begin(), bytes.end(), uint8_t { 23 });
            return bytes;
        }();
        resources.upload_image_data(image, expected.data(), expected.size());
        resources.transition_image_layout(image, vk::ImageLayout::eTransferSrcOptimal, Core::SubmitMode::IMMEDIATE);
        RawVulkanBuffer destination(*backend(), expected.size(), vk::BufferUsageFlagBits::eTransferDst, true);
        std::memset(destination.mapped(), 0, expected.size());

        auto allocation = resources.retain_image_allocation(image);
        ASSERT_NE(allocation, nullptr);
        const std::weak_ptr<void> weak = allocation;
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::GRAPHICS);
        shader_foundry_commands_relay().hold_image(id, image);
        allocation.reset();
        vk::BufferImageCopy region {};
        region.imageSubresource = { vk::ImageAspectFlagBits::eColor, 0, 0, 1 };
        region.imageExtent = vk::Extent3D { 4, 4, 1 };
        auto cmd = shader_foundry_commands_relay().get_command_buffer(id);
        cmd.copyImageToBuffer(image->get_image(), vk::ImageLayout::eTransferSrcOptimal, destination.buffer(), 1, &region);
        const vk::MemoryBarrier2 to_host {
            vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
            vk::PipelineStageFlagBits2::eHost, vk::AccessFlagBits2::eHostRead
        };
        vk::DependencyInfo dependency {};
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &to_host;
        cmd.pipelineBarrier2(dependency);

        resources.cleanup_image(image);
        EXPECT_FALSE(image->is_initialized());
        EXPECT_FALSE(weak.expired());
        shader_foundry_commands_relay().submit_and_wait(id);
        backend()->get_command_manager().collect();

        EXPECT_EQ(std::memcmp(destination.mapped(), expected.data(), expected.size()), 0);
        EXPECT_TRUE(weak.expired());
    }

    TEST_F(ShaderFoundryDeviceTest, HoldingAnEmptyLeaseOrOnAnUnknownBufferHoldsNothing)
    {
        Portal::Graphics::SlotArena arena;
        ASSERT_TRUE(arena.initialize(64, Portal::Graphics::BufferUsageHint::UNIFORM, 1));

        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        EXPECT_NO_THROW(shader_foundry_commands_relay().hold_until_complete(id, Portal::Graphics::SlotLease {}));
        EXPECT_NO_THROW(shader_foundry_commands_relay().hold_until_complete(9999, arena.lease(0)));

        EXPECT_EQ(arena.acquire(), 0U);
        EXPECT_EQ(arena.slot_count(), 1U);
        arena.release();
    }

    TEST_F(ShaderFoundryDeviceTest, WhatWasHeldIsDroppedByTheBackendWhenTheRelayBeginsNothingMore)
    {
        auto& relay = shader_foundry_commands_relay();
        Portal::Graphics::SlotArena arena;
        ASSERT_TRUE(arena.initialize(64, Portal::Graphics::BufferUsageHint::UNIFORM, 3));
        const auto first = relay.begin_commands(CommandType::COMPUTE);
        const auto second = relay.begin_commands(CommandType::COMPUTE);
        relay.hold_until_complete(first, arena.lease(0));
        relay.hold_until_complete(second, arena.lease(1));

        relay.wait_for(relay.submit_async(std::array { first, second }));
        backend()->get_command_manager().collect();

        EXPECT_EQ(arena.acquire(), 0U);
        {
            const auto taken = arena.lease(0);
            EXPECT_EQ(arena.acquire(), 1U);
        }
        arena.release();
    }

    TEST_F(ShaderFoundryDeviceTest, AnEmptyPointNamesNoSubmissionAndCountsAsComplete)
    {
        auto& relay = shader_foundry_commands_relay();
        EXPECT_FALSE(relay.submit_async(9999));
        const auto id = relay.begin_commands(CommandType::COMPUTE);
        const auto point = relay.submit_async(id);
        EXPECT_TRUE(point);
        EXPECT_FALSE(relay.submit_async(id)) << "submitted twice";

        EXPECT_TRUE(relay.is_complete({}));
        EXPECT_NO_THROW(relay.wait_for({}));
        EXPECT_EQ(Core::TimelinePoint {}, relay.submit_async(9999));
        EXPECT_NE(Core::TimelinePoint {}, point);
        relay.wait_for(point);
    }

    TEST_F(ShaderFoundryDeviceTest, WaitOnTakesAnEmptyPointAndAnUnknownBuffer)
    {
        auto& relay = shader_foundry_commands_relay();
        const auto id = relay.begin_commands(CommandType::COMPUTE);
        EXPECT_NO_THROW(relay.wait_on(id, {}, vk::PipelineStageFlagBits2::eTransfer));
        EXPECT_NO_THROW(relay.wait_on(9999, {}, vk::PipelineStageFlagBits2::eTransfer));
        const auto point = relay.submit_async(id);
        ASSERT_TRUE(point);
        relay.wait_for(point);
    }

    TEST_F(ShaderFoundryDeviceTest, AWaitingCommandBufferRunsAfterItsProducer)
    {
        auto& relay = shader_foundry_commands_relay();
        const auto buffer = host_buffer();
        clear(*buffer);

        const auto producer = relay.begin_commands(CommandType::COMPUTE);
        relay.get_command_buffer(producer).fillBuffer(buffer->buffer(), 0, k_shader_foundry_commands_bytes, k_pattern);
        const auto point = relay.submit_async(producer);
        ASSERT_TRUE(point);

        constexpr uint32_t consumer_pattern = 0x5A5A5A5AU;
        const auto consumer = relay.begin_commands(CommandType::COMPUTE);
        relay.wait_on(consumer, point, vk::PipelineStageFlagBits2::eTransfer);
        relay.get_command_buffer(consumer).fillBuffer(buffer->buffer(), 0, k_shader_foundry_commands_bytes, consumer_pattern);
        relay.submit_and_wait(consumer);

        EXPECT_TRUE(relay.is_complete(point));
        EXPECT_EQ(words(*buffer), std::vector<uint32_t>(k_shader_foundry_commands_words, consumer_pattern));
    }

    TEST_F(ShaderFoundryDeviceTest, ReleaseAfterSubmitRunsOnceThePendingSubmissionsComplete)
    {
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        const auto point = shader_foundry_commands_relay().submit_async(id);
        ASSERT_TRUE(point);

        bool released = false;
        shader_foundry_commands_relay().release_after_submit([&released] { released = true; });

        shader_foundry_commands_relay().wait_for(point);

        const auto next = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        EXPECT_TRUE(released);
        shader_foundry_commands_relay().submit_and_wait(next);
    }

    TEST_F(ShaderFoundryDeviceTest, PointsOfGraphicsAndComputeSubmissionsAreWaitedForEach)
    {
        const auto a = host_buffer();
        const auto b = host_buffer();
        clear(*a);
        clear(*b);
        const auto graphics = shader_foundry_commands_relay().begin_commands(CommandType::GRAPHICS);
        shader_foundry_commands_relay().get_command_buffer(graphics).fillBuffer(a->buffer(), 0, k_shader_foundry_commands_bytes, 3U);
        const auto compute = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        shader_foundry_commands_relay().get_command_buffer(compute).fillBuffer(b->buffer(), 0, k_shader_foundry_commands_bytes, 4U);
        const auto graphics_point = shader_foundry_commands_relay().submit_async(graphics);
        const auto compute_point = shader_foundry_commands_relay().submit_async(compute);
        ASSERT_TRUE(graphics_point);
        ASSERT_TRUE(compute_point);

        shader_foundry_commands_relay().wait_for(graphics_point);
        shader_foundry_commands_relay().wait_for(compute_point);

        EXPECT_TRUE(shader_foundry_commands_relay().is_complete(graphics_point));
        EXPECT_TRUE(shader_foundry_commands_relay().is_complete(compute_point));
        EXPECT_EQ(words(*a), std::vector<uint32_t>(k_shader_foundry_commands_words, 3U));
        EXPECT_EQ(words(*b), std::vector<uint32_t>(k_shader_foundry_commands_words, 4U));
    }

    TEST_F(ShaderFoundryDeviceTest, RetireAfterSubmitFreesBuffersOnceTheirSubmissionCompletes)
    {
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        ASSERT_TRUE(shader_foundry_commands_relay().submit_async(id));

        const std::array<Portal::Graphics::CommandBufferID, 1> ids { id };
        shader_foundry_commands_relay().retire_after_submit(ids);
        backend()->get_command_manager().wait(backend()->get_command_manager().submitted());

        const auto next = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        EXPECT_FALSE(shader_foundry_commands_relay().get_command_buffer(id));
        shader_foundry_commands_relay().submit_and_wait(next);
    }

    TEST_F(ShaderFoundryDeviceTest, RetireAfterSubmitFreesBuffersThatWereNeverSubmitted)
    {
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        shader_foundry_commands_relay().end_commands(id);

        const std::array<Portal::Graphics::CommandBufferID, 1> ids { id };
        shader_foundry_commands_relay().retire_after_submit(ids);

        const auto next = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        EXPECT_FALSE(shader_foundry_commands_relay().get_command_buffer(id));
        shader_foundry_commands_relay().submit_and_wait(next);
    }

    TEST_F(ShaderFoundryDeviceTest, RetireAfterSubmitHoldsBuffersWhileTheQueueIsBlocked)
    {
        TimelineGate gate(device());
        const std::array<vk::SemaphoreSubmitInfo, 1> waits { gate.closed() };
        auto& commands = backend()->get_command_manager();

        const auto point = commands.submit(shader_foundry_commands_relay().get_graphics_queue(), {}, waits);
        ASSERT_TRUE(point);

        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::GRAPHICS);
        shader_foundry_commands_relay().end_commands(id);
        const std::array<Portal::Graphics::CommandBufferID, 1> ids { id };
        shader_foundry_commands_relay().retire_after_submit(ids);

        const auto held = shader_foundry_commands_relay().begin_commands(CommandType::GRAPHICS);
        EXPECT_TRUE(shader_foundry_commands_relay().get_command_buffer(id));
        shader_foundry_commands_relay().end_commands(held);

        gate.open();
        commands.wait(commands.submitted());

        const auto next = shader_foundry_commands_relay().begin_commands(CommandType::GRAPHICS);
        EXPECT_FALSE(shader_foundry_commands_relay().get_command_buffer(id));
        shader_foundry_commands_relay().end_commands(next);
    }

    TEST_F(ShaderFoundryDeviceTest, RetireAfterSubmitIgnoresUnknownIds)
    {
        const std::array<Portal::Graphics::CommandBufferID, 1> ids { 9999 };
        EXPECT_NO_THROW(shader_foundry_commands_relay().retire_after_submit(ids));
        EXPECT_NO_THROW(shader_foundry_commands_relay().retire_after_submit({}));
    }

    TEST_F(ShaderFoundryDeviceTest, ReleaseAfterSubmitWaitsForWorkPendingOnEveryQueue)
    {
        TimelineGate gate(device());
        const std::array<vk::SemaphoreSubmitInfo, 1> waits { gate.closed() };
        auto& commands = backend()->get_command_manager();

        const auto compute = commands.submit(shader_foundry_commands_relay().get_compute_queue(), {}, waits);
        const auto graphics = commands.submit(shader_foundry_commands_relay().get_graphics_queue(), {}, waits);
        ASSERT_TRUE(compute);
        ASSERT_TRUE(graphics);

        auto released = std::make_shared<bool>(false);
        shader_foundry_commands_relay().release_after_submit([released] { *released = true; });

        const auto held = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        EXPECT_FALSE(*released);
        shader_foundry_commands_relay().end_commands(held);

        gate.open();
        commands.wait(commands.submitted());

        const auto next = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        EXPECT_TRUE(*released);
        shader_foundry_commands_relay().end_commands(next);
    }

    TEST_F(ShaderFoundryDeviceTest, ReleaseAfterSubmitRunsImmediatelyWhenNothingIsPending)
    {
        backend()->wait_idle();

        auto released = std::make_shared<bool>(false);
        shader_foundry_commands_relay().release_after_submit([released] { *released = true; });

        EXPECT_TRUE(*released);
    }

    TEST_F(ShaderFoundryDeviceTest, ReleaseAfterShutdownIsDroppedUnrunAndNotKept)
    {
        end_portal_device();

        auto released = std::make_shared<bool>(false);
        shader_foundry_commands_relay().release_after_submit([released] { *released = true; });

        EXPECT_FALSE(*released);
        EXPECT_EQ(released.use_count(), 1);
    }

    TEST_F(ShaderFoundryDeviceTest, ReleaseAfterSubmitLeavesOpenDeferredBatchUntouched)
    {
        backend()->wait_idle();
        auto& commands = backend()->get_command_manager();
        backend()->get_resource_manager().record_deferred_commands([](vk::CommandBuffer) { });
        ASSERT_TRUE(commands.has_deferred_commands());

        bool released = false;
        shader_foundry_commands_relay().release_after_submit([&released] { released = true; });
        EXPECT_TRUE(commands.has_deferred_commands());
        EXPECT_TRUE(released);

        shader_foundry_commands_relay().flush_deferred();
        commands.wait(commands.submitted());
        commands.collect();
    }

    TEST_F(ShaderFoundryDeviceTest, WaitSubmittedLeavesDeferredWorkUnsubmitted)
    {
        auto output = host_buffer();
        clear(*output);
        auto& commands = backend()->get_command_manager();
        backend()->get_resource_manager().record_deferred_commands([&output](vk::CommandBuffer cmd) {
            cmd.fillBuffer(output->buffer(), 0, k_shader_foundry_commands_bytes, k_pattern);
            const vk::MemoryBarrier2 to_host {
                vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
                vk::PipelineStageFlagBits2::eHost, vk::AccessFlagBits2::eHostRead
            };
            vk::DependencyInfo dependency {};
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &to_host;
            cmd.pipelineBarrier2(dependency);
        });

        shader_foundry_commands_relay().wait_submitted();
        EXPECT_TRUE(commands.has_deferred_commands());

        shader_foundry_commands_relay().flush_deferred();
        commands.wait(commands.submitted());
        EXPECT_EQ(words(*output), std::vector<uint32_t>(k_shader_foundry_commands_words, k_pattern));
    }

    TEST_F(ShaderFoundryDeviceTest, EveryQueueKindHasAQueue)
    {
        EXPECT_TRUE(shader_foundry_commands_relay().get_graphics_queue());
        EXPECT_TRUE(shader_foundry_commands_relay().get_compute_queue());
        EXPECT_TRUE(shader_foundry_commands_relay().get_transfer_queue());
    }

    TEST_F(ShaderFoundryDeviceTest, ShutdownFreesBuffersThatWereNeverSubmitted)
    {
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        ASSERT_TRUE(shader_foundry_commands_relay().get_command_buffer(id));

        end_portal_device();
        ASSERT_TRUE(start_portal_device(backend()));

        EXPECT_FALSE(shader_foundry_commands_relay().get_command_buffer(id));
    }

    TEST_F(ShaderFoundryDeviceTest, StopFreesRecordingBuffersButKeepsTheFoundryInitialized)
    {
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        ASSERT_TRUE(shader_foundry_commands_relay().get_command_buffer(id));

        shader_foundry_commands_relay().stop();

        EXPECT_FALSE(shader_foundry_commands_relay().get_command_buffer(id));
        EXPECT_TRUE(shader_foundry_commands_foundry().is_initialized());
    }

    // ------------------------------------------------------------------
    // Barriers and timestamps
    // ------------------------------------------------------------------

    TEST_F(ShaderFoundryDeviceTest, BufferBarrierOrdersAFillBeforeACopyOfTheSameBuffer)
    {
        const auto source = host_buffer();
        const auto target = host_buffer();
        clear(*source);
        clear(*target);
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        auto cmd = shader_foundry_commands_relay().get_command_buffer(id);
        cmd.fillBuffer(source->buffer(), 0, k_shader_foundry_commands_bytes, k_pattern);

        shader_foundry_commands_relay().buffer_barrier(id, source->buffer(),
            vk::AccessFlagBits2::eTransferWrite, vk::AccessFlagBits2::eTransferRead,
            vk::PipelineStageFlagBits2::eTransfer, vk::PipelineStageFlagBits2::eTransfer);

        const vk::BufferCopy region(0, 0, k_shader_foundry_commands_bytes);
        cmd.copyBuffer(source->buffer(), target->buffer(), region);
        shader_foundry_commands_relay().submit_and_wait(id);

        EXPECT_EQ(words(*target), std::vector<uint32_t>(k_shader_foundry_commands_words, k_pattern));
    }

    TEST_F(ShaderFoundryDeviceTest, BarriersOnAnUnknownCommandBufferAreIgnored)
    {
        const auto buffer = host_buffer();

        EXPECT_NO_THROW(shader_foundry_commands_relay().buffer_barrier(9999, buffer->buffer(),
            vk::AccessFlagBits2::eTransferWrite, vk::AccessFlagBits2::eTransferRead,
            vk::PipelineStageFlagBits2::eTransfer, vk::PipelineStageFlagBits2::eTransfer));
        EXPECT_NO_THROW(shader_foundry_commands_relay().image_barrier(9999, vk::Image {},
            vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
            vk::AccessFlags2 {}, vk::AccessFlagBits2::eShaderRead,
            vk::PipelineStageFlagBits2::eNone, vk::PipelineStageFlagBits2::eComputeShader));
    }

    TEST_F(ShaderFoundryDeviceTest, TimestampsOfASubmittedBufferGiveAValidDuration)
    {
        const auto buffer = host_buffer();
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        shader_foundry_commands_relay().begin_timestamp(id, "fill");
        shader_foundry_commands_relay().get_command_buffer(id).fillBuffer(buffer->buffer(), 0, k_shader_foundry_commands_bytes, k_pattern);
        shader_foundry_commands_relay().end_timestamp(id, "fill");

        const auto point = shader_foundry_commands_relay().submit_async(id);
        ASSERT_TRUE(point);
        shader_foundry_commands_relay().wait_for(point);
        const auto result = shader_foundry_commands_relay().get_timestamp_result(id, "fill");

        EXPECT_TRUE(result.valid);
        EXPECT_EQ(result.label, "fill");
    }

    TEST_F(ShaderFoundryDeviceTest, TimestampsAreReadableAfterTheSubmittedBufferHasGone)
    {
        auto& relay = shader_foundry_commands_relay();
        const auto buffer = host_buffer();
        const auto id = relay.begin_commands(CommandType::COMPUTE);
        relay.begin_timestamp(id, "fill");
        relay.get_command_buffer(id).fillBuffer(buffer->buffer(), 0, k_shader_foundry_commands_bytes, k_pattern);
        relay.end_timestamp(id, "fill");
        relay.wait_for(relay.submit_async(id));
        relay.submit_and_wait(relay.begin_commands(CommandType::COMPUTE));

        ASSERT_FALSE(relay.get_command_buffer(id));
        const auto result = relay.get_timestamp_result(id, "fill");
        EXPECT_TRUE(result.valid);
        EXPECT_EQ(result.label, "fill");
        EXPECT_FALSE(relay.get_timestamp_result(id, "other").valid);
    }

    TEST_F(ShaderFoundryDeviceTest, TimestampsAreReadableAfterSubmitAndWait)
    {
        const auto buffer = host_buffer();
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        shader_foundry_commands_relay().begin_timestamp(id, "fill");
        shader_foundry_commands_relay().get_command_buffer(id).fillBuffer(buffer->buffer(), 0, k_shader_foundry_commands_bytes, k_pattern);
        shader_foundry_commands_relay().end_timestamp(id, "fill");

        shader_foundry_commands_relay().submit_and_wait(id);

        EXPECT_TRUE(shader_foundry_commands_relay().get_timestamp_result(id, "fill").valid);
    }

    TEST_F(ShaderFoundryDeviceTest, TimestampResultsForUnknownBuffersOrLabelsAreInvalid)
    {
        const auto id = shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE);
        shader_foundry_commands_relay().begin_timestamp(id, "known");

        EXPECT_FALSE(shader_foundry_commands_relay().get_timestamp_result(9999, "known").valid);
        EXPECT_FALSE(shader_foundry_commands_relay().get_timestamp_result(id, "other").valid);
        EXPECT_NO_THROW(shader_foundry_commands_relay().begin_timestamp(9999, "x"));
        EXPECT_NO_THROW(shader_foundry_commands_relay().end_timestamp(9999, "x"));
        EXPECT_NO_THROW(shader_foundry_commands_relay().end_timestamp(id, "never_begun"));
        shader_foundry_commands_relay().submit_and_wait(id);
    }

    TEST_F(ShaderFoundryDeviceTest, FlushDeferredSubmitsPendingCommandsOnce)
    {
        backend()->get_resource_manager().record_deferred_commands([](vk::CommandBuffer) { });

        const auto point = shader_foundry_commands_relay().flush_deferred();
        EXPECT_TRUE(point);
        EXPECT_FALSE(shader_foundry_commands_relay().flush_deferred());
        EXPECT_FALSE(backend()->get_command_manager().has_deferred_commands());
        backend()->get_command_manager().wait(point);
    }

    // ------------------------------------------------------------------
    // Threads
    // ------------------------------------------------------------------

    constexpr size_t k_recording_threads = 6;

    std::vector<uint32_t> filled_with(uint32_t value)
    {
        return std::vector<uint32_t>(k_shader_foundry_commands_words, value);
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryDeviceTest, ThreadsRecordingAndSubmittingTheirOwnBuffersAllLand, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
    {
        constexpr uint32_t k_rounds = 12;
        LogCapture::install();
        LogCapture::clear();

        std::vector<std::unique_ptr<RawVulkanBuffer>> buffers;
        for (size_t i = 0; i < k_recording_threads; ++i) {
            buffers.push_back(host_buffer());
        }
        std::vector<std::vector<Portal::Graphics::CommandBufferID>> ids(k_recording_threads);

        run_threads_together(k_recording_threads, [&](size_t thread) {
            auto& relay = shader_foundry_commands_relay();
            const auto& buffer = *buffers[thread];
            for (uint32_t round = 0; round < k_rounds; ++round) {
                const uint32_t pattern = static_cast<uint32_t>((thread + 1) * 1000 + round);
                const auto id = relay.begin_commands(CommandType::COMPUTE);
                ids[thread].push_back(id);
                relay.get_command_buffer(id).fillBuffer(buffer.buffer(), 0, k_shader_foundry_commands_bytes, pattern);

                if (round % 2 == 0) {
                    relay.submit_and_wait(id);
                } else {
                    const auto point = relay.submit_async(id);
                    ASSERT_TRUE(point);
                    relay.wait_for(point);
                    EXPECT_TRUE(relay.is_complete(point));
                }

                EXPECT_EQ(words(buffer), filled_with(pattern)) << "thread " << thread << " round " << round;
                if (round % 2 == 0) {
                    EXPECT_FALSE(relay.get_command_buffer(id)) << "thread " << thread << " round " << round;
                }
            }
        });

        std::vector<Portal::Graphics::CommandBufferID> all;
        for (const auto& thread_ids : ids) {
            all.insert(all.end(), thread_ids.begin(), thread_ids.end());
        }
        ASSERT_EQ(all.size(), k_recording_threads * k_rounds);
        shader_foundry_commands_relay().submit_and_wait(shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE));
        for (const auto id : all) {
            EXPECT_FALSE(shader_foundry_commands_relay().get_command_buffer(id)) << "buffer " << id << " was kept";
        }
        std::ranges::sort(all);
        EXPECT_EQ(std::ranges::adjacent_find(all), all.end()) << "two buffers got one ID";
        expect_no_validation_messages();
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryDeviceTest, ThreadsFollowingOnePointTogetherAgreeAndItsBufferGoesOnce, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
    {
        LogCapture::install();
        LogCapture::clear();
        auto& relay = shader_foundry_commands_relay();
        Portal::Graphics::SlotArena arena;
        ASSERT_TRUE(arena.initialize(64, Portal::Graphics::BufferUsageHint::UNIFORM, 2));
        const auto buffer = host_buffer();

        for (int round = 0; round < 20; ++round) {
            const auto id = relay.begin_commands(CommandType::COMPUTE);
            relay.get_command_buffer(id).fillBuffer(buffer->buffer(), 0, k_shader_foundry_commands_bytes, k_pattern);
            relay.hold_until_complete(id, arena.lease(0));
            const auto point = relay.submit_async(id);
            ASSERT_TRUE(point);

            run_threads_together(k_recording_threads, [&relay, point](size_t) {
                relay.wait_for(point);
                EXPECT_TRUE(relay.is_complete(point));
                relay.submit_and_wait(relay.begin_commands(CommandType::COMPUTE));
                EXPECT_TRUE(relay.is_complete(point));
            });

            relay.submit_and_wait(relay.begin_commands(CommandType::COMPUTE));
            EXPECT_FALSE(relay.get_command_buffer(id));
        }

        EXPECT_EQ(arena.acquire(), 0U) << "a lease outlived its submission";
        arena.release();
        expect_no_validation_messages();
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryDeviceTest, BuffersRetiredOnSomeThreadsWhileOthersBeginAreAllReleased, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
    {
        constexpr size_t k_each = 16;
        LogCapture::install();
        LogCapture::clear();

        std::vector<std::vector<Portal::Graphics::CommandBufferID>> retired(k_recording_threads);
        run_threads_together(k_recording_threads, [&retired](size_t thread) {
            auto& relay = shader_foundry_commands_relay();
            for (size_t i = 0; i < k_each; ++i) {
                const auto id = relay.begin_commands(CommandType::COMPUTE);
                if (thread % 2 == 0) {
                    const std::array<Portal::Graphics::CommandBufferID, 1> ids { id };
                    relay.retire_after_submit(ids);
                    retired[thread].push_back(id);
                } else {
                    relay.submit_and_wait(id);
                }
            }
        });

        backend()->wait_idle();
        shader_foundry_commands_relay().submit_and_wait(shader_foundry_commands_relay().begin_commands(CommandType::COMPUTE));

        for (const auto& ids : retired) {
            for (const auto id : ids) {
                EXPECT_FALSE(shader_foundry_commands_relay().get_command_buffer(id)) << "retired buffer " << id << " was never released";
            }
        }
        expect_no_validation_messages();
    }

    MAYAFLUX_TEST_WITH(TEST_F, ShaderFoundryDeviceTest, DescriptorSetsAllocatedAndWrittenOnManyThreadsStayDistinct, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
    {
        constexpr size_t k_threads = 8;
        constexpr size_t k_each = 48;
        LogCapture::install();
        LogCapture::clear();
        StorageLayout layout;
        const auto buffer = host_buffer();

        std::vector<std::vector<Portal::Graphics::DescriptorSetID>> ids(k_threads);
        run_threads_together(k_threads, [&](size_t thread) {
            auto& foundry = shader_foundry_commands_foundry();
            for (size_t i = 0; i < k_each; ++i) {
                const auto id = foundry.allocate_descriptor_set(layout.get());
                foundry.update_descriptor_buffer(id, 0, vk::DescriptorType::eStorageBuffer,
                    buffer->buffer(), 0, k_shader_foundry_commands_bytes);
                ids[thread].push_back(id);
            }
        });

        std::vector<Portal::Graphics::DescriptorSetID> all_ids;
        std::vector<VkDescriptorSet> all_sets;
        for (const auto& thread_ids : ids) {
            for (const auto id : thread_ids) {
                all_ids.push_back(id);
                const auto set = shader_foundry_commands_foundry().get_descriptor_set(id);
                EXPECT_TRUE(set);
                all_sets.push_back(set);
            }
        }
        ASSERT_EQ(all_ids.size(), k_threads * k_each);
        std::ranges::sort(all_ids);
        std::ranges::sort(all_sets);
        EXPECT_EQ(std::ranges::adjacent_find(all_ids), all_ids.end());
        EXPECT_EQ(std::ranges::adjacent_find(all_sets), all_sets.end());
        expect_no_validation_messages();
    }

    TEST_F(ShaderFoundryDeviceTest, TimestampsFromManyThreadsAreEachKeptUnderTheirOwnBuffer)
    {
        constexpr uint32_t k_rounds = 6;
        std::vector<std::unique_ptr<RawVulkanBuffer>> buffers;
        for (size_t i = 0; i < k_recording_threads; ++i) {
            buffers.push_back(host_buffer());
        }

        run_threads_together(k_recording_threads, [&buffers](size_t thread) {
            auto& relay = shader_foundry_commands_relay();
            const std::string label = "t" + std::to_string(thread);
            for (uint32_t round = 0; round < k_rounds; ++round) {
                const auto id = relay.begin_commands(CommandType::COMPUTE);
                relay.begin_timestamp(id, label);
                relay.get_command_buffer(id).fillBuffer(buffers[thread]->buffer(), 0, k_shader_foundry_commands_bytes, round);
                relay.end_timestamp(id, label);
                relay.submit_and_wait(id);

                const auto result = relay.get_timestamp_result(id, label);
                EXPECT_TRUE(result.valid) << "thread " << thread << " round " << round;
                EXPECT_EQ(result.label, label);
                EXPECT_FALSE(relay.get_timestamp_result(id, "t" + std::to_string(thread + 1)).valid);
            }
        });
    }

} // namespace
} // namespace MayaFlux::Test
