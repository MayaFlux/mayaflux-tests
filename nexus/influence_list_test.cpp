#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../support/nexus_support.hpp"

#include "MayaFlux/Kinesis/Radiometry/Prefilter.hpp"
#include "MayaFlux/Kinesis/Radiometry/TransformedCosine.hpp"
#include "MayaFlux/Nexus/Pheme/InfluenceList.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/BufferService.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    constexpr size_t k_header_bytes = 4 * sizeof(uint32_t);

    uint32_t header_word(const std::shared_ptr<Buffers::VKBuffer>& buffer, size_t index)
    {
        uint32_t value = 0;
        std::memcpy(&value, static_cast<const uint8_t*>(buffer->get_mapped_ptr()) + index * sizeof(value), sizeof(value));
        return value;
    }

    float intensity_at(const std::shared_ptr<Buffers::VKBuffer>& buffer, uint32_t place)
    {
        Nexus::InfluenceBlock block;
        std::memcpy(&block,
            static_cast<const uint8_t*>(buffer->get_mapped_ptr()) + k_header_bytes + place * sizeof(block),
            sizeof(block));
        return block.intensity;
    }

    Nexus::InfluenceBlock lamp(float intensity)
    {
        Nexus::InfluenceBlock block;
        block.intensity = intensity;
        return block;
    }

    Kinesis::SurroundRadiance sized_surround()
    {
        Kinesis::SurroundRadiance surround;
        for (uint32_t level = 0; level < Kinesis::k_surround_levels; ++level) {
            surround.levels[level].resize(
                static_cast<size_t>(Kinesis::k_surround_width >> level) * (Kinesis::k_surround_height >> level));
        }
        surround.albedo.resize(static_cast<size_t>(Kinesis::k_albedo_table_size) * Kinesis::k_albedo_table_size);
        return surround;
    }

    std::vector<glm::vec4> sized_lobes()
    {
        return std::vector<glm::vec4>(static_cast<size_t>(Kinesis::k_lobe_table_size) * Kinesis::k_lobe_table_size);
    }

    Registry::Service::BufferService* buffer_service()
    {
        return Registry::BackendRegistry::instance().get_service<Registry::Service::BufferService>();
    }

    /**
     * @brief An InfluenceList together with both storage buffers it allocated.
     *
     * The surroundings buffer has no accessor, so both are taken as the buffer
     * service initializes them. Holding them does not keep the list's storage alive.
     */
    struct ObservedList {
        std::unique_ptr<Nexus::InfluenceList> list;
        std::shared_ptr<Buffers::VKBuffer> places;
        std::shared_ptr<Buffers::VKBuffer> surround;
    };

    ObservedList observed_list(uint32_t capacity)
    {
        std::vector<std::shared_ptr<Buffers::VKBuffer>> made;
        auto* service = buffer_service();
        const auto original = service->initialize_buffer;
        service->initialize_buffer = [&made, &original](const auto& handle) {
            original(handle);
            made.push_back(std::static_pointer_cast<Buffers::VKBuffer>(handle));
        };
        auto list = std::make_unique<Nexus::InfluenceList>(capacity);
        service->initialize_buffer = original;

        EXPECT_EQ(made.size(), 2U);
        made.resize(2);
        return { std::move(list), made[0], made[1] };
    }

    class NexusInfluenceListTest : public NexusDeviceTest {
    protected:
        static std::shared_ptr<Buffers::RenderProcessor> make_renderer()
        {
            return std::make_shared<Buffers::RenderProcessor>(Buffers::ShaderConfig { "triangle.vert.spv" });
        }
    };

    MAYAFLUX_TEST_WITH(TEST_F, NexusInfluenceListTest, DroppingTheListReleasesBothBuffers, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        auto observed = observed_list(2);
        ASSERT_TRUE(observed.places->is_initialized());
        ASSERT_TRUE(observed.surround->is_initialized());

        observed.list.reset();

        EXPECT_FALSE(observed.places->is_initialized());
        EXPECT_FALSE(observed.surround->is_initialized());
    }

    MAYAFLUX_TEST_WITH(TEST_F, NexusInfluenceListTest, ATargetKeepsTheStorageWritableAfterTheListIsGone, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        auto observed = observed_list(2);
        auto target = observed.list->target();

        observed.list.reset();

        ASSERT_TRUE(observed.places->is_initialized());
        target(lamp(3.0F));
        EXPECT_FLOAT_EQ(intensity_at(observed.places, 0), 3.0F);

        target = {};

        EXPECT_FALSE(observed.places->is_initialized());
        EXPECT_FALSE(observed.surround->is_initialized());
    }

    MAYAFLUX_TEST_WITH(TEST_F, NexusInfluenceListTest, ABoundRendererKeepsTheStorageAfterTheListIsGone, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        auto observed = observed_list(2);
        auto renderer = make_renderer();
        observed.list->bind(renderer);

        observed.list.reset();

        EXPECT_TRUE(observed.places->is_initialized());
        EXPECT_TRUE(observed.surround->is_initialized());

        renderer.reset();

        EXPECT_FALSE(observed.places->is_initialized());
        EXPECT_FALSE(observed.surround->is_initialized());
    }

    MAYAFLUX_TEST_WITH(TEST_F, NexusInfluenceListTest, ARendererGivenOnlyTheSurroundingsKeepsTheStorage, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        auto observed = observed_list(2);
        auto renderer = make_renderer();
        observed.list->bind_surround(renderer);

        observed.list.reset();

        EXPECT_TRUE(observed.surround->is_initialized());

        renderer.reset();

        EXPECT_FALSE(observed.surround->is_initialized());
    }

    MAYAFLUX_TEST_WITH(TEST_F, NexusInfluenceListTest, TargetsOutlivingTheBackendStorageWriteNothing, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        auto observed = observed_list(2);
        auto target = observed.list->target();

        buffer_service()->retire_buffer(observed.places);
        ASSERT_EQ(observed.places->get_mapped_ptr(), nullptr);

        EXPECT_NO_THROW(target(lamp(3.0F)));
        EXPECT_NO_THROW(static_cast<void>(observed.list->target()));
        EXPECT_NO_THROW(target = {});
        EXPECT_NO_THROW(observed.list.reset());
    }

    MAYAFLUX_TEST_WITH(TEST_F, NexusInfluenceListTest, SurroundingsSetAfterTheBackendStorageIsGoneWriteNothing, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        auto observed = observed_list(2);
        const auto surround = sized_surround();
        const auto lobes = sized_lobes();

        buffer_service()->retire_buffer(observed.surround);
        ASSERT_EQ(observed.surround->get_mapped_ptr(), nullptr);

        EXPECT_NO_THROW(observed.list->set_surround(surround));
        EXPECT_NO_THROW(observed.list->set_lobes(lobes));
        EXPECT_NO_THROW(observed.list->clear_lobes());
        EXPECT_NO_THROW(observed.list->clear_surround());
    }

    MAYAFLUX_TEST_WITH(TEST_F, NexusInfluenceListTest, BindingAfterTheBackendStorageIsGoneLeavesTheRendererAlone, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        auto observed = observed_list(2);
        const auto renderer = make_renderer();
        const auto before = renderer->get_push_constant_data();

        buffer_service()->retire_buffer(observed.places);
        buffer_service()->retire_buffer(observed.surround);
        observed.list->bind(renderer);
        observed.list->bind_surround(renderer);

        EXPECT_EQ(renderer->get_push_constant_data(), before);
        EXPECT_FALSE(observed.places->is_initialized());
        EXPECT_FALSE(observed.surround->is_initialized());
    }

    MAYAFLUX_TEST_WITH(TEST_F, NexusInfluenceListTest, TheSurroundingsFlagsFollowEachSetAndClear, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto observed = observed_list(2);
        const auto flags = [&observed] {
            return std::pair { header_word(observed.surround, 0), header_word(observed.surround, 1) };
        };
        EXPECT_EQ(flags(), (std::pair { 0U, 0U }));

        observed.list->set_surround(sized_surround());
        EXPECT_EQ(flags(), (std::pair { 1U, 0U }));

        observed.list->set_lobes(sized_lobes());
        EXPECT_EQ(flags(), (std::pair { 1U, 1U }));

        observed.list->clear_lobes();
        EXPECT_EQ(flags(), (std::pair { 1U, 0U }));

        observed.list->clear_surround();
        EXPECT_EQ(flags(), (std::pair { 0U, 0U }));
    }

    MAYAFLUX_TEST_WITH(TEST_F, NexusInfluenceListTest, WritingLeavesNoDirtyRangesBehind, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto observed = observed_list(2);
        const auto target = observed.list->target();

        for (int commit = 0; commit < 8; ++commit) {
            target(lamp(1.0F));
        }
        observed.list->set_surround(sized_surround());
        observed.list->set_lobes(sized_lobes());
        observed.list->clear_lobes();
        observed.list->clear_surround();

        EXPECT_TRUE(observed.places->get_and_clear_dirty_ranges().empty());
        EXPECT_TRUE(observed.surround->get_and_clear_dirty_ranges().empty());
    }

    MAYAFLUX_TEST_WITH(TEST_F, NexusInfluenceListTest, TargetsTakenFromManyThreadsAreAllCounted, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        constexpr uint32_t k_threads = 8;
        constexpr uint32_t k_each = 8;
        constexpr int k_rounds = 32;

        for (int round = 0; round < k_rounds; ++round) {
            const Nexus::InfluenceList list(k_threads * k_each);
            std::vector<Nexus::Influence<Nexus::InfluenceBlock>::Target> targets(k_threads * k_each);
            std::atomic<bool> start { false };
            {
                std::vector<std::jthread> threads;
                for (uint32_t t = 0; t < k_threads; ++t) {
                    threads.emplace_back([&list, &targets, &start, t] {
                        start.wait(false);
                        for (uint32_t i = 0; i < k_each; ++i) {
                            targets[t * k_each + i] = list.target();
                        }
                    });
                }
                start.store(true);
                start.notify_all();
            }

            ASSERT_EQ(header_word(list.buffer(), 0), k_threads * k_each) << "round " << round;
        }
    }

}
}
