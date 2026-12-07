#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/concurrent_support.hpp"
#include "../support/vulkan_test_support.hpp"

#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKDescriptorManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Core::DescriptorSetLayoutConfig;
    using Core::DescriptorUpdateBatch;
    using Core::VKDescriptorManager;

    constexpr uint32_t k_pool_size = 4;

    class VKDescriptorManagerTest : public VulkanDeviceTest {
    protected:
        void SetUp() override
        {
            VulkanDeviceTest::SetUp();
            if (IsSkipped()) {
                return;
            }
            ready = manager.initialize(device(), k_pool_size);
        }

        void TearDown() override
        {
            if (ready) {
                manager.cleanup(device());
            }
        }

        static vk::Device device() { return backend().get_context().get_device(); }

        static DescriptorSetLayoutConfig storage_buffers(uint32_t count)
        {
            DescriptorSetLayoutConfig config;
            for (uint32_t i = 0; i < count; ++i) {
                config.add_storage_buffer(i);
            }
            return config;
        }

        static std::unique_ptr<RawVulkanBuffer> storage_buffer()
        {
            return std::make_unique<RawVulkanBuffer>(backend(), 256,
                vk::BufferUsageFlagBits::eStorageBuffer, true);
        }

        VKDescriptorManager manager;
        bool ready {};
    };

}

MAYAFLUX_TEST_WITH(TEST, VKDescriptorManagerUninitializedTest, InitializeRejectsNullDevice, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    VKDescriptorManager manager;
    EXPECT_FALSE(manager.initialize(vk::Device {}, 4));
}

TEST_F(VKDescriptorManagerTest, InitializeCreatesOnePoolWithNothingAllocated)
{
    ASSERT_TRUE(ready);
    const auto [allocated, capacity] = manager.get_pool_stats();
    EXPECT_EQ(allocated, 0U);
    EXPECT_EQ(capacity, k_pool_size);
}

TEST_F(VKDescriptorManagerTest, IdenticalLayoutConfigsShareOneLayout)
{
    const auto first = manager.create_layout(device(), storage_buffers(2));
    const auto second = manager.create_layout(device(), storage_buffers(2));

    ASSERT_TRUE(first);
    EXPECT_EQ(first, second);
}

TEST_F(VKDescriptorManagerTest, DifferentLayoutConfigsGetDifferentLayouts)
{
    const auto two = manager.create_layout(device(), storage_buffers(2));

    DescriptorSetLayoutConfig mixed;
    mixed.add_uniform_buffer(0);
    mixed.add_storage_buffer(1);
    const auto other = manager.create_layout(device(), mixed);

    ASSERT_TRUE(two);
    ASSERT_TRUE(other);
    EXPECT_NE(two, other);
}

TEST_F(VKDescriptorManagerTest, StageFlagsAndCountChangeTheCachedLayout)
{
    DescriptorSetLayoutConfig compute;
    compute.add_binding(0, vk::DescriptorType::eStorageBuffer, vk::ShaderStageFlagBits::eCompute);
    DescriptorSetLayoutConfig fragment;
    fragment.add_binding(0, vk::DescriptorType::eStorageBuffer, vk::ShaderStageFlagBits::eFragment);
    DescriptorSetLayoutConfig array;
    array.add_binding(0, vk::DescriptorType::eStorageBuffer, vk::ShaderStageFlagBits::eCompute, 2);

    const auto a = manager.create_layout(device(), compute);
    const auto b = manager.create_layout(device(), fragment);
    const auto c = manager.create_layout(device(), array);

    EXPECT_NE(a, b);
    EXPECT_NE(a, c);
    EXPECT_NE(b, c);
}

TEST_F(VKDescriptorManagerTest, EmptyLayoutIsStillCreated)
{
    EXPECT_TRUE(manager.create_layout(device(), DescriptorSetLayoutConfig {}));
}

TEST_F(VKDescriptorManagerTest, AllocatesSetAndCountsIt)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    const auto set = manager.allocate_set(device(), layout);

    EXPECT_TRUE(set);
    EXPECT_EQ(manager.get_pool_stats().first, 1U);
}

TEST_F(VKDescriptorManagerTest, AllocatingWithNullLayoutFails)
{
    EXPECT_FALSE(manager.allocate_set(device(), vk::DescriptorSetLayout {}));
    EXPECT_EQ(manager.get_pool_stats().first, 0U);
}

MAYAFLUX_TEST_WITH(TEST, VKDescriptorManagerValidationTest, AllocatesBeyondTheInitialNominalPoolCapacity, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
{
    Core::VulkanBackend validation_backend;
    auto config = headless_graphics_config();
    config.backend_info.enable_validation = true;
    ASSERT_TRUE(validation_backend.initialize(config));

    const auto device = validation_backend.get_context().get_device();
    VKDescriptorManager validation_manager;
    ASSERT_TRUE(validation_manager.initialize(device, k_pool_size));

    DescriptorSetLayoutConfig layout_config;
    layout_config.add_storage_buffer(0);
    const auto layout = validation_manager.create_layout(device, layout_config);

    for (uint32_t i = 0; i < k_pool_size + 1; ++i) {
        EXPECT_TRUE(validation_manager.allocate_set(device, layout)) << "set " << i;
    }

    const auto [allocated, capacity] = validation_manager.get_pool_stats();
    EXPECT_EQ(allocated, k_pool_size + 1);
    EXPECT_TRUE(capacity == k_pool_size || capacity == k_pool_size * 2);

    validation_manager.cleanup(device);
}

TEST_F(VKDescriptorManagerTest, AllocateSetsReturnsOneSetPerLayout)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    const auto sets = manager.allocate_sets(device(), { layout, layout, layout });

    ASSERT_EQ(sets.size(), 3U);
    for (const auto& set : sets) {
        EXPECT_TRUE(set);
    }
    EXPECT_EQ(manager.get_pool_stats().first, 3U);
}

MAYAFLUX_TEST_WITH(TEST, VKDescriptorManagerValidationTest, BatchAllocationSucceedsBeyondInitialNominalPoolCapacity, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
{
    Core::VulkanBackend validation_backend;
    auto config = headless_graphics_config();
    config.backend_info.enable_validation = true;
    ASSERT_TRUE(validation_backend.initialize(config));

    const auto device = validation_backend.get_context().get_device();
    VKDescriptorManager validation_manager;
    ASSERT_TRUE(validation_manager.initialize(device, k_pool_size));

    DescriptorSetLayoutConfig layout_config;
    layout_config.add_storage_buffer(0);
    const auto layout = validation_manager.create_layout(device, layout_config);
    ASSERT_EQ(validation_manager.allocate_sets(device, { layout, layout, layout }).size(), 3U);

    const auto sets = validation_manager.allocate_sets(device, { layout, layout });

    EXPECT_EQ(sets.size(), 2U);
    const auto capacity = validation_manager.get_pool_stats().second;
    EXPECT_TRUE(capacity == k_pool_size || capacity == k_pool_size * 2);

    validation_manager.cleanup(device);
}

TEST_F(VKDescriptorManagerTest, AllocatingZeroSetsReturnsNothing)
{
    EXPECT_TRUE(manager.allocate_sets(device(), {}).empty());
}

TEST_F(VKDescriptorManagerTest, ResetPoolsReleasesEverySetAndKeepsCapacity)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    for (uint32_t i = 0; i < k_pool_size; ++i) {
        ASSERT_TRUE(manager.allocate_set(device(), layout));
    }

    manager.reset_pools(device());

    const auto [allocated, capacity] = manager.get_pool_stats();
    EXPECT_EQ(allocated, 0U);
    EXPECT_EQ(capacity, k_pool_size);
    for (uint32_t i = 0; i < k_pool_size; ++i) {
        EXPECT_TRUE(manager.allocate_set(device(), layout)) << "set " << i;
    }
    EXPECT_EQ(manager.get_pool_stats().second, k_pool_size);
}

TEST_F(VKDescriptorManagerTest, UpdateBufferAcceptsValidBinding)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    const auto set = manager.allocate_set(device(), layout);
    auto buffer = storage_buffer();

    EXPECT_NO_THROW(manager.update_buffer(device(), set, 0, buffer->buffer(), 0, VK_WHOLE_SIZE));
}

TEST_F(VKDescriptorManagerTest, UpdatesWithNullHandlesAreRejectedWithoutThrowing)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    const auto set = manager.allocate_set(device(), layout);
    auto buffer = storage_buffer();

    EXPECT_NO_THROW(manager.update_buffer(device(), vk::DescriptorSet {}, 0, buffer->buffer()));
    EXPECT_NO_THROW(manager.update_buffer(device(), set, 0, vk::Buffer {}));
    EXPECT_NO_THROW(manager.update_image(device(), set, 0, vk::ImageView {}, vk::Sampler {}, vk::ImageLayout::eGeneral));
    EXPECT_NO_THROW(manager.update_sampler(device(), set, 0, vk::Sampler {}));
    EXPECT_NO_THROW(manager.update_combined_image_sampler(device(), set, 0, vk::ImageView {}, vk::Sampler {}, vk::ImageLayout::eGeneral));
    EXPECT_NO_THROW(manager.update_input_attachment(device(), set, 0, vk::ImageView {}, vk::ImageLayout::eGeneral));
}

TEST_F(VKDescriptorManagerTest, CopyDescriptorSetRejectsNullSets)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    const auto set = manager.allocate_set(device(), layout);

    EXPECT_NO_THROW(manager.copy_descriptor_set(device(), vk::DescriptorSet {}, set, 1));
    EXPECT_NO_THROW(manager.copy_descriptor_set(device(), set, vk::DescriptorSet {}, 1));
}

TEST_F(VKDescriptorManagerTest, CopyDescriptorSetCopiesAWrittenBinding)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    const auto src = manager.allocate_set(device(), layout);
    const auto dst = manager.allocate_set(device(), layout);
    auto buffer = storage_buffer();
    manager.update_buffer(device(), src, 0, buffer->buffer());

    EXPECT_NO_THROW(manager.copy_descriptor_set(device(), src, dst, 1));
}

TEST_F(VKDescriptorManagerTest, BatchUpdateAppliesEveryWrite)
{
    const auto layout = manager.create_layout(device(), storage_buffers(2));
    const auto set = manager.allocate_set(device(), layout);
    auto first = storage_buffer();
    auto second = storage_buffer();

    vk::DescriptorBufferInfo first_info { first->buffer(), 0, VK_WHOLE_SIZE };
    vk::DescriptorBufferInfo second_info { second->buffer(), 0, VK_WHOLE_SIZE };
    vk::WriteDescriptorSet a { set, 0, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &first_info };
    vk::WriteDescriptorSet b { set, 1, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &second_info };

    EXPECT_NO_THROW(manager.batch_update(device(), { a, b }));
    EXPECT_NO_THROW(manager.batch_update(device(), {}));
}

TEST_F(VKDescriptorManagerTest, UpdateBatchKeepsEveryBufferWriteValidAcrossManyBindings)
{
    constexpr uint32_t k_bindings = 9;
    const auto layout = manager.create_layout(device(), storage_buffers(k_bindings));
    const auto set = manager.allocate_set(device(), layout);

    std::vector<std::unique_ptr<RawVulkanBuffer>> buffers;
    DescriptorUpdateBatch batch(device(), set);
    for (uint32_t i = 0; i < k_bindings; ++i) {
        buffers.push_back(storage_buffer());
        batch.buffer(i, buffers.back()->buffer());
    }

    EXPECT_NO_THROW(batch.submit());
}

TEST_F(VKDescriptorManagerTest, SetWithSamplerBindingCanBeAllocated)
{
    DescriptorSetLayoutConfig config;
    config.add_binding(0, vk::DescriptorType::eSampler, vk::ShaderStageFlagBits::eCompute);
    const auto layout = manager.create_layout(device(), config);
    ASSERT_TRUE(layout);

    EXPECT_TRUE(manager.allocate_set(device(), layout));
}

TEST_F(VKDescriptorManagerTest, EmptyUpdateBatchSubmitIsNoOp)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    const auto set = manager.allocate_set(device(), layout);

    DescriptorUpdateBatch batch(device(), set);
    EXPECT_NO_THROW(batch.submit());
}

TEST_F(VKDescriptorManagerTest, MoveTransfersPoolsAndLayouts)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    ASSERT_TRUE(layout);

    VKDescriptorManager moved(std::move(manager));
    EXPECT_EQ(moved.get_pool_stats().second, k_pool_size);
    EXPECT_EQ(moved.create_layout(device(), storage_buffers(1)), layout);
    EXPECT_TRUE(moved.allocate_set(device(), layout));

    moved.cleanup(device());
}

TEST_F(VKDescriptorManagerTest, CleanupIsSafeToRepeat)
{
    manager.cleanup(device());
    EXPECT_NO_THROW(manager.cleanup(device()));
    EXPECT_EQ(manager.get_pool_stats().second, 0U);
    EXPECT_FALSE(manager.allocate_set(device(), vk::DescriptorSetLayout {}));
}


MAYAFLUX_TEST_WITH(TEST_F, VKDescriptorManagerTest, ThreadsAllocatingAtOnceGetDistinctSetsAndNeverShareAPool, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
{
    constexpr size_t k_threads = 8;
    constexpr size_t k_rounds = 24;
    LogCapture::install();
    LogCapture::clear();
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    ASSERT_TRUE(layout);

    std::vector<std::vector<vk::DescriptorSet>> per_thread(k_threads);
    run_threads_together(k_threads, [&](size_t thread) {
        for (size_t round = 0; round < k_rounds; ++round) {
            if (thread % 2 == 0) {
                per_thread[thread].push_back(manager.allocate_set(device(), layout));
            } else {
                const auto sets = manager.allocate_sets(device(), { layout, layout, layout });
                per_thread[thread].insert(per_thread[thread].end(), sets.begin(), sets.end());
            }
        }
    });

    std::vector<VkDescriptorSet> all;
    for (const auto& sets : per_thread) {
        for (const auto set : sets) {
            EXPECT_TRUE(set);
            all.push_back(set);
        }
    }
    constexpr size_t k_expected = (k_threads / 2) * k_rounds * 4;
    ASSERT_EQ(all.size(), k_expected);
    std::ranges::sort(all);
    EXPECT_EQ(std::ranges::adjacent_find(all), all.end()) << "a set was handed out twice";

    const auto [allocated, capacity] = manager.get_pool_stats();
    EXPECT_EQ(allocated, k_expected);
    EXPECT_EQ(capacity % k_pool_size, 0U);
    expect_no_validation_messages();
}

MAYAFLUX_TEST_WITH(TEST_F, VKDescriptorManagerTest, ThreadsAskingForOneLayoutConfigAllGetOneLayout, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_validation>() }))
{
    constexpr size_t k_threads = 8;
    constexpr uint32_t k_configs = 4;
    LogCapture::install();
    LogCapture::clear();

    std::vector<std::array<vk::DescriptorSetLayout, k_configs>> got(k_threads);
    run_threads_together(k_threads, [&](size_t thread) {
        for (uint32_t config = 0; config < k_configs; ++config) {
            got[thread][config] = manager.create_layout(device(), storage_buffers(config + 1));
        }
    });

    for (uint32_t config = 0; config < k_configs; ++config) {
        ASSERT_TRUE(got[0][config]);
        for (size_t thread = 1; thread < k_threads; ++thread) {
            EXPECT_EQ(got[thread][config], got[0][config]) << "config " << config << " thread " << thread;
        }
        EXPECT_EQ(manager.create_layout(device(), storage_buffers(config + 1)), got[0][config]);
    }

    manager.cleanup(device());
    ready = false;
    expect_no_validation_messages();
}

TEST_F(VKDescriptorManagerTest, ABatchLargerThanAPoolIsRefusedWithoutGrowing)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    const std::vector<vk::DescriptorSetLayout> oversized(k_pool_size + 1, layout);

    EXPECT_TRUE(manager.allocate_sets(device(), oversized).empty());

    EXPECT_EQ(manager.get_pool_stats(), std::make_pair(0U, k_pool_size));
    EXPECT_TRUE(manager.allocate_set(device(), layout));
    EXPECT_EQ(manager.get_pool_stats(), std::make_pair(1U, k_pool_size));
}

TEST_F(VKDescriptorManagerTest, ResetAfterConcurrentGrowthPutsEveryPoolBackInUse)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    run_threads_together(4, [&](size_t) {
        for (uint32_t i = 0; i < k_pool_size * 3; ++i) {
            ASSERT_TRUE(manager.allocate_set(device(), layout));
        }
    });
    const auto grown = manager.get_pool_stats().second;

    manager.reset_pools(device());

    EXPECT_EQ(manager.get_pool_stats(), std::make_pair(0U, grown));
    for (uint32_t i = 0; i < grown; ++i) {
        ASSERT_TRUE(manager.allocate_set(device(), layout)) << "set " << i;
    }
    EXPECT_EQ(manager.get_pool_stats(), std::make_pair(grown, grown));
}

TEST_F(VKDescriptorManagerTest, AMovedFromManagerRefusesWorkUntilInitializedAgain)
{
    const auto layout = manager.create_layout(device(), storage_buffers(1));
    VKDescriptorManager moved(std::move(manager));

    EXPECT_FALSE(manager.create_layout(device(), storage_buffers(2)));
    EXPECT_FALSE(manager.allocate_set(device(), layout));
    EXPECT_TRUE(manager.allocate_sets(device(), { layout }).empty());
    EXPECT_EQ(manager.get_pool_stats(), std::make_pair(0U, 0U));
    EXPECT_NO_THROW(manager.reset_pools(device()));
    EXPECT_NO_THROW(manager.cleanup(device()));

    ASSERT_TRUE(manager.initialize(device(), k_pool_size));
    const auto fresh = manager.create_layout(device(), storage_buffers(1));
    EXPECT_TRUE(manager.allocate_set(device(), fresh));

    EXPECT_TRUE(moved.allocate_set(device(), layout));
    moved.cleanup(device());
}

}
