#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/frame_scheduler.hpp"
#include "../support/io_roundtrip_support.hpp"
#include "../support/scoped_working_dir.hpp"
#include "../support/vulkan_test_support.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/Network/MeshNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Textures/LayerTable.hpp"
#include "MayaFlux/IO/Image/EXRWriter.hpp"
#include "MayaFlux/IO/Model/AssimpModelWriter.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"
#include "MayaFlux/Kriya/Realization/MeshAssemblyRealization.hpp"
#include "MayaFlux/Nexus/State/Bindings.hpp"
#include "MayaFlux/Nexus/State/Decoder.hpp"
#include "MayaFlux/Nexus/State/Encoder.hpp"
#include "MayaFlux/Nexus/State/Orchestrator.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Nexus::StateOrchestrator;

    class OrchestratorLayerTableTest : public VulkanDeviceTest {
    protected:
        void SetUp() override
        {
            VulkanDeviceTest::SetUp();
            if (IsSkipped())
                return;
            auto borrowed = std::shared_ptr<Core::VulkanBackend>(&backend(), [](Core::VulkanBackend*) { });
            loom().shutdown();
            ASSERT_TRUE(loom().initialize(borrowed));
            cwd.emplace();
            path = (std::filesystem::current_path() / "paint.obj").string();
            RoundTrip::write_bytes((std::filesystem::current_path() / "paint.mtl").string(),
                std::string("newmtl red\nKd 1 0 0\n"));
            RoundTrip::write_bytes(path,
                std::string("mtllib paint.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl red\nf 1 2 3\n"));
        }

        void TearDown() override
        {
            cwd.reset();
            loom().shutdown();
            VulkanDeviceTest::TearDown();
        }

        static Portal::Graphics::TextureLoom& loom() { return Portal::Graphics::get_texture_manager(); }

        /** Every mesh slot draws from a table with an entry per material and one more, at its row's. */
        static void expect_drawn_from_a_table(const Kriya::MeshAssemblyRealization& realization)
        {
            const auto materials = realization.assembly()->get_data().materials.size();
            ASSERT_GT(materials, 0U);
            const auto& part = realization.parts().front();
            ASSERT_NE(part.network_buffer, nullptr);
            const auto table = part.network_buffer->get_layer_table();
            ASSERT_NE(table, nullptr);
            EXPECT_EQ(table->entry_count(), materials + 1);

            for (uint32_t slot = 0; slot < part.rows.size(); ++slot) {
                const auto held = realization.assembly()->placement(part.rows[slot]);
                if (!held->material) {
                    continue;
                }
                const uint32_t entry = part.network->get_slot(slot).entry;
                EXPECT_EQ(entry, *held->material);
                EXPECT_EQ(table->get_values(entry).at(0), glm::vec4(1.0F, 0.0F, 0.0F, 1.0F));
            }
        }

        std::optional<ScopedWorkingDir> cwd;
        std::string path;
    };

    TEST_F(OrchestratorLayerTableTest, AFileOrchestratedWithoutAResolverIsDrawnFromATable)
    {
        StateOrchestrator orchestrator { nullptr };

        const auto [assembly, realization, rows] = orchestrator.orchestrate(path);

        ASSERT_NE(realization, nullptr);
        expect_drawn_from_a_table(*realization);
    }

    TEST_F(OrchestratorLayerTableTest, AResolverOfYourOwnKeepsTheResolverPath)
    {
        StateOrchestrator orchestrator { nullptr };
        size_t asked = 0;
        orchestrator.set_material_resolver(
            [&asked](const Kakshya::MeshAssemblyMaterial&) -> std::shared_ptr<Core::VKImage> {
                ++asked;
                return nullptr;
            });

        const auto [assembly, realization, rows] = orchestrator.orchestrate(path);

        ASSERT_NE(realization, nullptr);
        EXPECT_GT(asked, 0U);
        EXPECT_EQ(realization->parts().front().network_buffer->get_layer_table(), nullptr);
    }

    TEST_F(OrchestratorLayerTableTest, AnAssemblyGivenDirectlyGetsNoTable)
    {
        StateOrchestrator orchestrator { nullptr };
        const auto [assembly, first, first_rows] = orchestrator.orchestrate(path);
        ASSERT_NE(assembly, nullptr);

        const auto [realization, rows] = StateOrchestrator { nullptr }.orchestrate(
            std::shared_ptr<const Kakshya::MeshAssemblyContainer>(assembly));

        ASSERT_NE(realization, nullptr);
        EXPECT_EQ(realization->parts().front().network_buffer->get_layer_table(), nullptr);
    }

    TEST_F(OrchestratorLayerTableTest, ARestoredPartIsDrawnFromATableOfItsFile)
    {
        IO::EXRWriter::register_with_registry();
        const auto base = (std::filesystem::current_path() / "snap").string();
        FrameScheduler frames;
        const auto events = std::make_shared<Vruta::EventManager>();
        const auto buffers = std::make_shared<Buffers::BufferManager>();
        Nexus::Fabric source { frames.scheduler, events, buffers, 1.0F };
        Nexus::Fabric target { frames.scheduler, events, buffers, 1.0F };

        const auto [assembly, realization, rows] = StateOrchestrator { nullptr }.orchestrate(path);
        ASSERT_NE(realization, nullptr);
        const uint64_t row = realization->parts().front().rows.front();

        auto saved = std::make_shared<Nexus::State::Bindings>();
        saved->buffers["part"] = nullptr;
        saved->assets["part"] = { .file = path, .row = row };
        source.wire(std::make_shared<Nexus::Emitter>()).finalise();
        Nexus::StateEncoder encoder(saved);
        ASSERT_TRUE(encoder.encode(source, base)) << encoder.last_error();

        Nexus::StateDecoder decoder;
        const auto result = decoder.reconstruct(target, base);

        ASSERT_TRUE(result.buffers.contains("part"))
            << (result.warnings.empty() ? std::string {} : result.warnings.front());
        const auto loaded = std::dynamic_pointer_cast<Buffers::MeshNetworkBuffer>(result.buffers.at("part"));
        ASSERT_NE(loaded, nullptr);
        ASSERT_NE(loaded->get_layer_table(), nullptr);
        EXPECT_EQ(loaded->get_layer_table()->values_per_entry(), 47U);
    }

    TEST_F(OrchestratorLayerTableTest, ASnapshotOfATableDrawnNetworkRestoresItsMaterials)
    {
        IO::EXRWriter::register_with_registry();
        IO::AssimpModelWriter::register_with_registry();
        const auto base = (std::filesystem::current_path() / "snap").string();
        FrameScheduler frames;
        const auto events = std::make_shared<Vruta::EventManager>();
        const auto buffers = std::make_shared<Buffers::BufferManager>();
        Nexus::Fabric source { frames.scheduler, events, buffers, 1.0F };
        Nexus::Fabric target { frames.scheduler, events, buffers, 1.0F };

        const auto [assembly, realization, rows] = StateOrchestrator { nullptr }.orchestrate(path);
        ASSERT_NE(realization, nullptr);

        auto saved = std::make_shared<Nexus::State::Bindings>();
        saved->buffers["wall"] = realization->parts().front().network_buffer;
        source.wire(std::make_shared<Nexus::Emitter>()).finalise();
        Nexus::StateEncoder encoder(saved);
        ASSERT_TRUE(encoder.encode(source, base)) << encoder.last_error();

        Nexus::StateDecoder decoder;
        const auto result = decoder.reconstruct(target, base);

        ASSERT_TRUE(result.buffers.contains("wall"))
            << (result.warnings.empty() ? std::string {} : result.warnings.front());
        const auto loaded = std::dynamic_pointer_cast<Buffers::MeshNetworkBuffer>(result.buffers.at("wall"));
        ASSERT_NE(loaded, nullptr);
        const auto table = loaded->get_layer_table();
        ASSERT_NE(table, nullptr);
        const uint32_t entry = loaded->get_network()->get_slot(0).entry;
        EXPECT_EQ(table->get_values(entry).at(0), glm::vec4(1.0F, 0.0F, 0.0F, 1.0F));
    }

} // namespace
} // namespace MayaFlux::Test
