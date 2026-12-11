#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/vulkan_test_support.hpp"

#include "MayaFlux/Buffers/Network/InstanceNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Network/MeshNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Textures/LayerTable.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyMotionFrames.hpp"
#include "MayaFlux/Kriya/Realization/MeshAssemblyRealization.hpp"
#include "MayaFlux/Nodes/Network/InstanceNetwork.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Kriya::MeshAssemblyRealization;
    using Kriya::MeshAssemblyRealizeOptions;

    /**
     * Row 0 a wall of the second material, row 1 a wall of none, row 2 a wall of the first,
     * rows 3 and 4 wheels of the second, row 5 a set of points.
     */
    std::shared_ptr<Kakshya::MeshAssemblyContainer> painted_assembly()
    {
        auto assembly = std::make_shared<Kakshya::MeshAssemblyContainer>();
        const auto shape = Kakshya::MeshData::from_positions(
            std::vector<glm::vec3> { { 0.0F, 0.0F, 0.0F }, { 1.0F, 0.0F, 0.0F }, { 0.0F, 1.0F, 0.0F } },
            std::vector<uint32_t> { 0, 1, 2 })
                               .value();
        Kakshya::SpatialData shot;
        shot.topology = Portal::Graphics::PrimitiveTopology::POINT_LIST;
        shot.vertices = { { .position = glm::vec3(0.0F) }, { .position = glm::vec3(1.0F) } };

        const auto wall = assembly->add_source({ .geometry = shape, .name = "wall" });
        const auto wheel = assembly->add_source({ .geometry = shape, .name = "wheel" });
        const auto dust = assembly->add_source({ .geometry = shot, .name = "dust" });
        const auto stone = assembly->add_material({ .name = "stone" });
        const auto rubber = assembly->add_material({ .name = "rubber" });

        std::ignore = assembly->add_placement({ .name = "front", .source = wall, .material = rubber });
        std::ignore = assembly->add_placement({ .name = "side", .source = wall });
        std::ignore = assembly->add_placement({ .name = "back", .source = wall, .material = stone });
        std::ignore = assembly->add_placement({ .name = "left", .source = wheel, .material = rubber });
        std::ignore = assembly->add_placement({ .name = "right", .source = wheel, .material = rubber });
        std::ignore = assembly->add_placement({ .name = "dust", .source = dust });
        return assembly;
    }

    class RealizationLayerTableTest : public VulkanDeviceTest {
    protected:
        void SetUp() override
        {
            VulkanDeviceTest::SetUp();
            if (IsSkipped())
                return;
            auto borrowed = std::shared_ptr<Core::VulkanBackend>(&backend(), [](Core::VulkanBackend*) { });
            loom().shutdown();
            ASSERT_TRUE(loom().initialize(borrowed));
            table = Buffers::LayerTable::create({ { {}, {} }, { {}, {} }, { {}, {} } });
            ASSERT_NE(table, nullptr);
        }

        void TearDown() override
        {
            table.reset();
            loom().shutdown();
            VulkanDeviceTest::TearDown();
        }

        static Portal::Graphics::TextureLoom& loom() { return Portal::Graphics::get_texture_manager(); }

        std::shared_ptr<Buffers::LayerTable> table;
    };

    TEST_F(RealizationLayerTableTest, NoTableIsGivenToNothing)
    {
        const auto realized = MeshAssemblyRealization::create(painted_assembly());
        ASSERT_NE(realized, nullptr);

        EXPECT_EQ(realized->bind_layer_table(nullptr), 0U);
        EXPECT_EQ(realized->parts().front().network_buffer->get_layer_table(), nullptr);
    }

    TEST_F(RealizationLayerTableTest, EverySlotShowsTheMaterialOfItsRowAndARowWithoutOneTheEntryPastThem)
    {
        const auto realized = MeshAssemblyRealization::create(painted_assembly());
        ASSERT_NE(realized, nullptr);

        EXPECT_EQ(realized->bind_layer_table(table), 1U);

        const auto& meshes = realized->parts().front();
        ASSERT_NE(meshes.network, nullptr);
        EXPECT_EQ(meshes.network_buffer->get_layer_table(), table);
        ASSERT_EQ(meshes.network->slot_count(), 5U);
        const std::array<uint32_t, 5> expected { 1, 2, 0, 1, 1 };
        for (uint32_t slot = 0; slot < expected.size(); ++slot) {
            EXPECT_EQ(meshes.network->get_slot(slot).entry, expected[slot]) << slot;
            EXPECT_EQ(meshes.network->get_slot(slot).diffuse_texture, nullptr) << slot;
        }
    }

    TEST_F(RealizationLayerTableTest, EveryInstanceShowsTheMaterialOfItsRow)
    {
        MeshAssemblyRealizeOptions options;
        options.partition = Kakshya::Partitions::instanced(2);
        const auto realized = MeshAssemblyRealization::create(painted_assembly(), options);
        ASSERT_NE(realized, nullptr);

        std::ignore = realized->bind_layer_table(table);

        size_t instanced = 0;
        for (const auto& part : realized->parts()) {
            if (!part.instances) {
                continue;
            }
            ++instanced;
            EXPECT_EQ(part.instance_buffer->get_layer_table(), table);
            for (size_t i = 0; i < part.rows.size(); ++i) {
                const auto held = realized->assembly()->placement(part.rows[i]);
                const auto& slot = part.instances->get_slot(static_cast<uint32_t>(i));
                EXPECT_EQ(slot.texture, held->material.value_or(2)) << part.rows[i];
                EXPECT_TRUE(slot.dirty);
            }
        }
        EXPECT_GT(instanced, 0U);
    }

    TEST_F(RealizationLayerTableTest, InstancedPointsTakeTheTableAndShowTheMaterialOfTheirRows)
    {
        auto assembly = std::make_shared<Kakshya::MeshAssemblyContainer>();
        Kakshya::SpatialData shot;
        shot.topology = Portal::Graphics::PrimitiveTopology::POINT_LIST;
        shot.vertices = { { .position = glm::vec3(0.0F) }, { .position = glm::vec3(1.0F) } };
        const auto dust = assembly->add_source({ .geometry = shot, .name = "dust" });
        std::ignore = assembly->add_material({ .name = "stone" });
        const auto rubber = assembly->add_material({ .name = "rubber" });
        std::ignore = assembly->add_placement({ .name = "near", .source = dust, .material = rubber });
        std::ignore = assembly->add_placement({ .name = "far", .source = dust, .material = rubber });
        MeshAssemblyRealizeOptions options;
        options.partition = Kakshya::Partitions::instanced(2);
        const auto realized = MeshAssemblyRealization::create(assembly, options);
        ASSERT_NE(realized, nullptr);
        ASSERT_EQ(realized->parts().size(), 1U);
        const auto& part = realized->parts().front();
        ASSERT_NE(part.instances, nullptr);

        EXPECT_EQ(realized->bind_layer_table(table), 1U);

        EXPECT_EQ(part.instance_buffer->get_layer_table(), table);
        EXPECT_EQ(part.instances->get_slot(0).texture, 1U);
        EXPECT_EQ(part.instances->get_slot(1).texture, 1U);
    }

    /** Row 0 a group that is hidden, rows 1 and 2 under it, row 2 shown again by its own entry, row 3 apart. */
    std::shared_ptr<Kakshya::MeshAssemblyContainer> hidden_assembly(bool keyed = false)
    {
        auto assembly = std::make_shared<Kakshya::MeshAssemblyContainer>();
        const auto shape = Kakshya::MeshData::from_positions(
            std::vector<glm::vec3> { { 0.0F, 0.0F, 0.0F }, { 1.0F, 0.0F, 0.0F }, { 0.0F, 1.0F, 0.0F } },
            std::vector<uint32_t> { 0, 1, 2 })
                               .value();
        const auto wall = assembly->add_source({ .geometry = shape, .name = "wall" });
        const auto group = assembly->add_placement({ .name = "group" }).value();
        std::ignore = assembly->add_placement({ .name = "under", .parent = group, .source = wall });
        std::ignore = assembly->add_placement({ .name = "again", .parent = group, .source = wall });
        std::ignore = assembly->add_placement({ .name = "apart", .source = wall });

        Kakshya::MeshAssemblyVisibility visibility;
        visibility.entries.push_back({ .row = group, .visible = false, .keys = {} });
        if (keyed) {
            visibility.entries.back().keys = Kinesis::TimedValues<float>::create({
                .times = *Kinesis::TimeSampling::acyclic({ 0.0, 1.0 }),
                .values = { 0.0F, 1.0F },
                .default_mode = Kinesis::KeyInterpolation::Step });
        }
        visibility.entries.push_back({ .row = 2, .visible = true, .keys = {} });
        auto facets = assembly->get_data().facets;
        facets.set(std::move(visibility));
        assembly->set_facets(std::move(facets));
        return assembly;
    }

    TEST(AssemblyVisibilityTest, ARowWithoutAnEntryTakesItsNearestAncestors)
    {
        EXPECT_EQ(hidden_assembly()->hidden_rows(), (std::vector<uint8_t> { 1, 1, 0, 0 }));
    }

    TEST(AssemblyVisibilityTest, KeyedVisibilityIsReadAtItsTimeAndTheFirstShotWithoutOne)
    {
        const auto assembly = hidden_assembly(true);

        EXPECT_EQ(assembly->hidden_rows(), (std::vector<uint8_t> { 1, 1, 0, 0 }));
        EXPECT_EQ(assembly->hidden_rows(2.0), (std::vector<uint8_t> { 0, 0, 0, 0 }));
    }

    TEST(AssemblyVisibilityTest, ARealizationAndItsSinkShowOnlyWhatTheFrameShows)
    {
        const auto assembly = hidden_assembly();
        const auto realized = MeshAssemblyRealization::create(assembly);
        ASSERT_NE(realized, nullptr);
        const auto& network = realized->parts().front().network;
        ASSERT_NE(network, nullptr);
        ASSERT_EQ(network->slot_count(), 3U);
        EXPECT_FALSE(network->get_slot(0).visible);
        EXPECT_TRUE(network->get_slot(1).visible);
        EXPECT_TRUE(network->get_slot(2).visible);

        auto frame = Kakshya::resolve_world(*assembly, assembly->local_transforms());
        frame.hidden = { 0, 0, 0, 1 };
        realized->placement_sink()(std::make_shared<const Kakshya::MeshAssemblyLocals>(std::move(frame)), {});

        EXPECT_TRUE(network->get_slot(0).visible);
        EXPECT_FALSE(network->get_slot(2).visible);
        EXPECT_TRUE(network->get_slot(2).dirty);
    }

} // namespace
} // namespace MayaFlux::Test
