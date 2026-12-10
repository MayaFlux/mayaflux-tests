#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/vulkan_test_support.hpp"

#include "MayaFlux/Buffers/Geometry/GeometryBindingsProcessor.hpp"
#include "MayaFlux/Buffers/Staging/DataWriteProcessor.hpp"
#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    Portal::Graphics::TextureLoom& pending_loom()
    {
        return Portal::Graphics::get_texture_manager();
    }

    template <typename Processor>
    class PendingTextureTest : public ::testing::Test {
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
            pending_loom().shutdown();
            ASSERT_TRUE(pending_loom().initialize(s_backend));
        }

        void TearDown() override
        {
            pending_loom().shutdown();
        }

        static inline std::shared_ptr<Core::VulkanBackend> s_backend;
    };

    using PendingTextureProcessors = ::testing::Types<Buffers::DataWriteProcessor, Buffers::GeometryBindingsProcessor>;
    TYPED_TEST_SUITE(PendingTextureTest, PendingTextureProcessors);

    TYPED_TEST(PendingTextureTest, AWaitingTextureIsHeldUntilItIsReplacedOrTheProcessorGoes)
    {
        const auto first = pending_loom().create_2d(4, 4);
        const auto second = pending_loom().create_2d(4, 4);
        ASSERT_TRUE(first && second);
        auto processor = std::make_shared<TypeParam>();

        processor->set_texture(first, "texSampler");
        pending_loom().release_image(first);
        EXPECT_TRUE(first->is_initialized());

        processor->set_texture(second, "texSampler");
        pending_loom().release_image(second);
        EXPECT_FALSE(first->is_initialized());
        EXPECT_TRUE(second->is_initialized());

        processor.reset();
        EXPECT_FALSE(second->is_initialized());
    }

} // namespace
} // namespace MayaFlux::Test
