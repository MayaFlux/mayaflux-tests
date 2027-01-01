#include "gtest/gtest.h"
#include "../../support/live_commands.hpp"
#include "../../support/portal_device.hpp"
#include "../../support/test_metadata.hpp"
#include "../../support/vulkan_test_support.hpp"

#include "MayaFlux/Portal/Graphics/ComputePress.hpp"
#include "MayaFlux/Portal/Graphics/RenderFlow.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Portal::Graphics::CommandRelay;
    using Portal::Graphics::get_command_relay;
    using Portal::Graphics::get_compute_press;
    using Portal::Graphics::get_shader_foundry;

    class CommandRelayTest : public ::testing::Test {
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

        static void TearDownTestSuite() { s_backend.reset(); }

        void SetUp() override
        {
            if (!s_backend) {
                GTEST_SKIP() << "No usable Vulkan device: " << vulkan_unavailable_reason();
            }
            end_portal_device();
        }

        void TearDown() override
        {
            get_compute_press().shutdown();
            end_portal_device();
        }

        static inline std::shared_ptr<Core::VulkanBackend> s_backend;
    };

    TEST_F(CommandRelayTest, ItRunsWithoutTheShaderFoundryAndTheFoundryLoadsWithoutIt)
    {
        ASSERT_TRUE(get_command_relay().initialize(s_backend));
        ASSERT_FALSE(get_shader_foundry().is_initialized());
        const RawVulkanBuffer word(*s_backend, sizeof(uint32_t), vk::BufferUsageFlagBits::eTransferDst, true);
        const auto commands = get_command_relay().begin_commands(CommandRelay::CommandBufferType::GRAPHICS);
        get_command_relay().get_command_buffer(commands).fillBuffer(word.buffer(), 0, sizeof(uint32_t), 7U);
        get_command_relay().submit_and_wait(commands);
        uint32_t got = 0;
        std::memcpy(&got, word.mapped(), sizeof(got));
        EXPECT_EQ(got, 7U);

        get_command_relay().shutdown();
        ASSERT_TRUE(get_shader_foundry().initialize(s_backend));
        EXPECT_NE(get_shader_foundry().load_shader("#version 460\nlayout(local_size_x = 1) in;\nvoid main() { }\n",
                      Portal::Graphics::ShaderStage::COMPUTE),
            Portal::Graphics::INVALID_SHADER);
    }

    TEST_F(CommandRelayTest, ANullBackendIsRefusedAndItStartsAgainAfterShuttingDown)
    {
        EXPECT_FALSE(get_command_relay().initialize(nullptr));
        EXPECT_FALSE(get_command_relay().is_initialized());
        EXPECT_NO_THROW(get_command_relay().stop());
        EXPECT_NO_THROW(get_command_relay().shutdown());
        for (int round = 0; round < 3; ++round) {
            ASSERT_TRUE(get_command_relay().initialize(s_backend));
            EXPECT_TRUE(get_command_relay().initialize(s_backend));
            const auto left_open = get_command_relay().begin_commands(CommandRelay::CommandBufferType::GRAPHICS);
            EXPECT_TRUE(get_command_relay().get_command_buffer(left_open));
            get_command_relay().shutdown();
            EXPECT_FALSE(get_command_relay().is_initialized());
        }
    }

    TEST_F(CommandRelayTest, SubmissionsNobodyAsksAfterAreNotKept)
    {
        ASSERT_TRUE(get_command_relay().initialize(s_backend));
        const LiveCommands commands;
        for (int i = 0; i < 200; ++i) {
            EXPECT_TRUE(get_command_relay().submit_async(
                get_command_relay().begin_commands(CommandRelay::CommandBufferType::GRAPHICS)));
        }
        EXPECT_EQ(commands.count(), 0U);
    }

    TEST_F(CommandRelayTest, APointStaysCompleteAfterTheRelayHasShutDown)
    {
        ASSERT_TRUE(get_command_relay().initialize(s_backend));
        const auto point = get_command_relay().submit_async(
            get_command_relay().begin_commands(CommandRelay::CommandBufferType::GRAPHICS));
        ASSERT_TRUE(point);
        get_command_relay().shutdown();

        EXPECT_TRUE(get_command_relay().is_complete(point));
        EXPECT_NO_THROW(get_command_relay().wait_for(point));
        ASSERT_TRUE(get_command_relay().initialize(s_backend));
        EXPECT_TRUE(get_command_relay().is_complete(point));
        EXPECT_NO_THROW(get_command_relay().wait_for(point));
    }

    TEST_F(CommandRelayTest, ComputePressStartsOnlyWithBothAndComesBackOnceTheyAreThere)
    {
        ASSERT_TRUE(get_shader_foundry().initialize(s_backend));
        EXPECT_FALSE(get_compute_press().initialize());
        EXPECT_FALSE(get_compute_press().is_initialized());
        get_shader_foundry().shutdown();
        ASSERT_TRUE(get_command_relay().initialize(s_backend));
        EXPECT_FALSE(get_compute_press().initialize());
        ASSERT_TRUE(get_shader_foundry().initialize(s_backend));
        EXPECT_TRUE(get_compute_press().initialize());
    }

} // namespace
} // namespace MayaFlux::Test
