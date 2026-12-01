#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../buffers/network/network_buffer_fixture.hpp"
#include "../support/displaced_assembly.hpp"
#include "../support/frame_scheduler.hpp"
#include "../support/layer_draw_support.hpp"
#include "../support/scoped_working_dir.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/Geometry/MeshBuffer.hpp"
#include "MayaFlux/Buffers/Network/InstanceNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Network/MeshNetworkBuffer.hpp"
#include "MayaFlux/IO/FileWriter.hpp"
#include "MayaFlux/IO/Image/EXRWriter.hpp"
#include "MayaFlux/IO/Model/AssimpModelWriter.hpp"
#include "MayaFlux/Kriya/Realization/MeshAssemblyRealization.hpp"
#include "MayaFlux/Kakshya/NDData/MeshAssemblyData.hpp"
#include "MayaFlux/Kakshya/NDData/MeshSkin.hpp"
#include "MayaFlux/Kakshya/Utils/PixelStorage.hpp"
#include "MayaFlux/Buffers/Staging/StagingUtils.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyParts.hpp"
#include "MayaFlux/Nexus/State/Bindings.hpp"
#include "MayaFlux/Nexus/State/Decoder.hpp"
#include "MayaFlux/Nexus/Pheme/FieldTargets.hpp"
#include "MayaFlux/Nexus/Principals/Locus.hpp"
#include "MayaFlux/Nexus/State/Encoder.hpp"
#include "MayaFlux/Nexus/Tapestry.hpp"
#include "MayaFlux/Nodes/Graphics/MeshWriterNode.hpp"
#include "MayaFlux/Nodes/Network/InstanceNetwork.hpp"
#include "MayaFlux/Nodes/Network/MeshNetwork.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::InstanceNetworkBuffer;
    using Buffers::LayerTable;
    using Buffers::MeshBuffer;
    using Buffers::MeshNetworkBuffer;
    using Kakshya::ImageFormat;

    /** A square over the middle of the view, its texture upright. */
    Kakshya::MeshData restore_square()
    {
        const std::array<glm::vec2, 4> corners { { { 0.0F, 0.0F }, { 1.0F, 0.0F }, { 1.0F, 1.0F }, { 0.0F, 1.0F } } };
        std::vector<Kakshya::MeshVertex> vertices(4);
        for (size_t i = 0; i < corners.size(); ++i) {
            vertices[i].position = glm::vec3(corners[i] - glm::vec2(0.5F), 0.0F);
            vertices[i].color = glm::vec4(1.0F);
            vertices[i].uv = corners[i];
            vertices[i].normal = { 0.0F, 0.0F, 1.0F };
        }
        const std::vector<uint32_t> indices { 0, 1, 2, 0, 2, 3 };
        return Kakshya::MeshData::from_vertices(vertices, std::span<const uint32_t>(indices)).value();
    }

    std::shared_ptr<Nodes::GpuSync::MeshWriterNode> restore_node()
    {
        auto node = std::make_shared<Nodes::GpuSync::MeshWriterNode>();
        node->set_mesh(restore_square());
        node->compute_frame();
        return node;
    }

    glm::mat4 shifted(float x, float y = 0.0F)
    {
        return glm::translate(glm::mat4(1.0F), glm::vec3(x, y, 0.0F));
    }

    std::shared_ptr<const Kakshya::MeshSkin> one_joint_skin(Kakshya::MeshSkinBlend blend)
    {
        auto skin = std::make_shared<Kakshya::MeshSkin>();
        skin->inverse_bind = { glm::mat4(1.0F) };
        skin->add_vertices(4, { { 0U, 1.0F } });
        skin->blend = blend;
        return skin;
    }

    std::shared_ptr<const Kakshya::MeshMorphTargets> raised_morph()
    {
        auto shape = restore_node()->get_mesh_vertices();
        for (auto& vertex : shape) {
            vertex.position.y += 0.5F;
        }
        return std::make_shared<const Kakshya::MeshMorphTargets>(Kakshya::MeshMorphTargets { { "raise", shape } });
    }

    /** The folders of a directory that are not among those already known. */
    std::set<std::filesystem::path> added_folders(
        const std::filesystem::path& directory, const std::set<std::filesystem::path>& known)
    {
        std::set<std::filesystem::path> folders;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(directory, ec)) {
            if (entry.is_directory() && !known.contains(entry.path())) {
                folders.insert(entry.path());
            }
        }
        return folders;
    }

    class SnapshotRestoreTest : public NetworkBufferDeviceTest {
    protected:
        void SetUp() override
        {
            NetworkBufferDeviceTest::SetUp();
            if (IsSkipped())
                return;
            LayerDraw::start_drawing(backend());
            IO::EXRWriter::register_with_registry();
            IO::AssimpModelWriter::register_with_registry();
            cwd.emplace();
        }

        void TearDown() override
        {
            root.reset();
            target.reset();
            cwd.reset();
            LayerDraw::stop_drawing();
            NetworkBufferDeviceTest::TearDown();
        }

        /** Save buffers by name and load them again. */
        Nexus::State::BufferNames restored(
            const std::map<std::string, std::shared_ptr<Buffers::VKBuffer>>& saved)
        {
            const auto base = (std::filesystem::current_path() / "snap").string();
            auto bindings = std::make_shared<Nexus::State::Bindings>();
            for (const auto& [name, buffer] : saved) {
                bindings->buffers[name] = buffer;
            }
            Nexus::Fabric source { frames.scheduler, events, buffers, 1.0F };
            Nexus::Fabric loaded { frames.scheduler, events, buffers, 1.0F };
            source.wire(std::make_shared<Nexus::Emitter>()).finalise();
            Nexus::StateEncoder encoder(bindings);
            EXPECT_TRUE(encoder.encode(source, base)) << encoder.last_error();
            Nexus::StateDecoder decoder;
            auto result = decoder.reconstruct(loaded, base);
            for (const auto& warning : result.warnings) {
                ADD_FAILURE() << warning;
            }
            return result.buffers;
        }

        template <typename Buffer>
        std::shared_ptr<Buffer> restored_one(const std::shared_ptr<Buffer>& saved)
        {
            const auto loaded = restored({ { "held", saved } });
            if (!loaded.contains("held")) {
                ADD_FAILURE() << "nothing restored";
                return nullptr;
            }
            return std::dynamic_pointer_cast<Buffer>(loaded.at("held"));
        }

        /** What a buffer draws over two cycles. */
        template <typename Buffer>
        std::vector<uint8_t> drawn(const std::shared_ptr<Buffer>& buffer)
        {
            service->initialize_buffer(buffer);
            buffer->setup_processors(Buffers::ProcessingToken::GRAPHICS_BACKEND);
            buffer->process_default();
            target = LayerDraw::square_target();
            typename Buffer::RenderConfig config;
            config.target_images = { target };
            buffer->setup_rendering(config);
            root = std::make_shared<Buffers::RootGraphicsBuffer>();
            root->initialize();
            root->add_child_buffer(buffer);
            LayerDraw::draw_cycle(root, target);
            return LayerDraw::draw_cycle(root, target);
        }

        static size_t shown(const std::vector<uint8_t>& pixels)
        {
            size_t count = 0;
            for (size_t i = 0; i < pixels.size(); i += 4) {
                count += pixels[i] > 0 || pixels[i + 1] > 0 || pixels[i + 2] > 0 ? 1 : 0;
            }
            return count;
        }

        template <typename Buffer>
        void expect_drawn_alike(const std::shared_ptr<Buffer>& saved, const std::shared_ptr<Buffer>& loaded)
        {
            ASSERT_NE(loaded, nullptr);
            const auto before = drawn(saved);
            const auto after = drawn(loaded);
            EXPECT_GT(shown(before), 0U);
            EXPECT_EQ(before, after);
        }

        /** An 8 pixel square float image, brighter than one, differing in every texel. */
        static std::shared_ptr<Core::VKImage> bright_image()
        {
            std::vector<float> pixels(8U * 8U * 4U);
            for (size_t i = 0; i < pixels.size(); ++i) {
                pixels[i] = i % 4 == 3 ? 1.0F : 0.001F * static_cast<float>(i) + (i % 4 == 0 ? 2.5F : 0.0F);
            }
            return LayerDraw::loom().create_2d(8, 8, ImageFormat::RGBA32F, pixels.data());
        }

        /** An imported surface table with a transformed, float base and separate metalness and roughness. */
        static std::shared_ptr<LayerTable> surface_table()
        {
            auto values = LayerDraw::surface_values();
            values[0] = { 0.3F, 0.4F, 0.5F, 1.0F };
            values[2] = { 0.7F, 0.2F, 0.0F, 1.0F };
            values[3] = { 2.0F, 0.5F, -1.0F, 3.0F };
            values[4] = { 0.125F, 0.25F, 0.0F, 0.0F };
            values[15] = { 0.5F, 0.25F, 0.0F, 0.0F };
            values[17] = { 1.0F, 1.0F, 1.0F, 0.5F };
            return LayerTable::create({ { LayerDraw::surface_images({ bright_image(), nullptr,
                                              LayerDraw::texel_image({ 7, 0, 0, 255 }),
                                              LayerDraw::texel_image({ 0, 9, 0, 255 }) }),
                values } });
        }

        static void expect_same_table(const LayerTable& saved, const LayerTable& loaded)
        {
            ASSERT_EQ(loaded.entry_count(), saved.entry_count());
            ASSERT_EQ(loaded.images_per_entry(), saved.images_per_entry());
            ASSERT_EQ(loaded.values_per_entry(), saved.values_per_entry());
            for (uint32_t entry = 0; entry < saved.entry_count(); ++entry) {
                EXPECT_EQ(loaded.get_values(entry), saved.get_values(entry)) << entry;
                for (uint32_t position = 0; position < saved.images_per_entry(); ++position) {
                    const auto held = saved.download_image(entry, position, true);
                    const auto read = loaded.download_image(entry, position, true);
                    ASSERT_EQ(read.has_value(), held.has_value()) << entry << ' ' << position;
                    if (!held) {
                        continue;
                    }
                    EXPECT_EQ(read->format, held->format);
                    EXPECT_EQ(read->mip_levels, held->mip_levels);
                    EXPECT_EQ(read->pixels, held->pixels) << entry << ' ' << position;
                    EXPECT_EQ(loaded.sampler_of(entry, position), saved.sampler_of(entry, position));
                }
            }
        }

        std::optional<ScopedWorkingDir> cwd;
        FrameScheduler frames;
        std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
        std::shared_ptr<Buffers::BufferManager> buffers = std::make_shared<Buffers::BufferManager>();
        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::shared_ptr<Buffers::RootGraphicsBuffer> root;
    };

    TEST_F(SnapshotRestoreTest, AMeshKeepsItsTableAndEntry)
    {
        auto mesh = std::make_shared<MeshBuffer>(restore_square());
        const auto table = surface_table();
        ASSERT_NE(table, nullptr);
        mesh->set_layer_table(table, 0);

        const auto loaded = restored_one(mesh);

        ASSERT_NE(loaded, nullptr);
        ASSERT_NE(loaded->get_layer_table(), nullptr);
        expect_same_table(*table, *loaded->get_layer_table());
        expect_drawn_alike(mesh, loaded);
    }

    TEST_F(SnapshotRestoreTest, ATableOfACallersLayoutIsKeptAndSharedAsItWas)
    {
        const auto table = LayerTable::create({
            { { LayerDraw::texel_image({ 200, 0, 0, 255 }) }, { glm::vec4(1.0F, 2.0F, 3.0F, 4.0F) } },
            { { LayerDraw::texel_image({ 0, 200, 0, 255 }) }, { glm::vec4(-1.0F) } },
        });
        ASSERT_NE(table, nullptr);
        auto first = std::make_shared<MeshBuffer>(restore_square());
        auto second = std::make_shared<MeshBuffer>(restore_square());
        first->set_layer_table(table, 0);
        second->set_layer_table(table, 1);

        const auto loaded = restored({ { "first", first }, { "second", second } });

        const auto one = std::dynamic_pointer_cast<MeshBuffer>(loaded.at("first"));
        const auto two = std::dynamic_pointer_cast<MeshBuffer>(loaded.at("second"));
        ASSERT_TRUE(one && two);
        EXPECT_EQ(one->get_layer_table(), two->get_layer_table());
        EXPECT_EQ(two->get_layer_entry(), 1U);
        expect_same_table(*table, *one->get_layer_table());
    }

    TEST_F(SnapshotRestoreTest, ABlockCompressedImageKeepsItsBlocksAtEveryLevel)
    {
        if (!LayerDraw::loom().supports_block_compression()) {
            GTEST_SKIP() << "the device samples no block compressed images";
        }
        std::vector<uint8_t> blocks(Kakshya::compressed_image_bytes(ImageFormat::BC1, 8, 8, 4));
        for (size_t i = 0; i < blocks.size(); ++i) {
            blocks[i] = static_cast<uint8_t>(3 * i + 1);
        }
        const auto image = LayerDraw::loom().create_2d(8, 8, ImageFormat::BC1_SRGB, blocks.data(), 4);
        const auto table = LayerTable::create({ { { image }, {} } });
        ASSERT_NE(table, nullptr);
        auto mesh = std::make_shared<MeshBuffer>(restore_square());
        mesh->set_layer_table(table);

        const auto loaded = restored_one(mesh);

        ASSERT_NE(loaded, nullptr);
        const auto read = loaded->get_layer_table()->download_image(0, 0, true);
        ASSERT_TRUE(read.has_value());
        EXPECT_EQ(read->format, ImageFormat::BC1_SRGB);
        EXPECT_EQ(read->mip_levels, 4U);
        ASSERT_NE(read->as_uint8(), nullptr);
        EXPECT_EQ(*read->as_uint8(), blocks);
    }

    TEST_F(SnapshotRestoreTest, AMeshKeepsADiffuseTextureOfFloats)
    {
        auto mesh = std::make_shared<MeshBuffer>(restore_square());
        const auto image = bright_image();
        mesh->bind_diffuse_texture(image);

        const auto loaded = restored_one(mesh);

        ASSERT_NE(loaded, nullptr);
        const auto read = LayerDraw::loom().download_image(loaded->get_diffuse_texture());
        const auto held = LayerDraw::loom().download_image(image);
        ASSERT_TRUE(read && held);
        EXPECT_EQ(read->format, held->format);
        EXPECT_EQ(read->pixels, held->pixels);
    }

    TEST_F(SnapshotRestoreTest, ADeformedMeshComesBackDeformed)
    {
        auto mesh = std::make_shared<MeshBuffer>(restore_square());
        mesh->set_skin(one_joint_skin(Kakshya::MeshSkinBlend::DualQuaternion), { shifted(0.25F) });
        mesh->set_morphs(raised_morph());

        const auto loaded = restored_one(mesh);

        ASSERT_NE(loaded, nullptr);
        ASSERT_NE(loaded->get_skin(), nullptr);
        EXPECT_EQ(loaded->get_skin()->blend, Kakshya::MeshSkinBlend::DualQuaternion);
        EXPECT_EQ(loaded->get_palette(), (std::vector<glm::mat4> { shifted(0.25F) }));
        ASSERT_NE(loaded->get_morphs(), nullptr);
        EXPECT_EQ(loaded->get_morph_weights(), mesh->get_morph_weights());
        expect_drawn_alike(mesh, loaded);
    }

    TEST_F(SnapshotRestoreTest, ARelativeNameLoadsWhatItSaved)
    {
        const std::string name = "mf_snapshot_relative_test";
        const auto written = std::filesystem::path(IO::resolve_write_path(name));
        std::filesystem::remove_all(written);
        Nexus::Tapestry source { frames.scheduler, events, buffers };
        Nexus::Tapestry loaded { frames.scheduler, events, buffers };
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->buffers["held"] = std::make_shared<MeshBuffer>(restore_square());
        Nexus::StateEncoder encoder(bindings);
        ASSERT_TRUE(encoder.encode(source, name)) << encoder.last_error();

        Nexus::StateDecoder decoder;
        const auto result = decoder.reconstruct(loaded, name);

        EXPECT_TRUE(result.buffers.contains("held")) << decoder.last_error();
        std::filesystem::remove_all(written);
    }

    TEST_F(SnapshotRestoreTest, ARelativeNameOfAFabricLoadsWhatItSaved)
    {
        const std::string name = "mf_snapshot_relative_fabric_test";
        const auto written = std::filesystem::path(IO::resolve_write_path(name + ".json"));
        const auto before = added_folders(written.parent_path(), {});
        Nexus::Fabric source { frames.scheduler, events, buffers, 1.0F };
        Nexus::Fabric loaded { frames.scheduler, events, buffers, 1.0F };
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->buffers["held"] = std::make_shared<MeshBuffer>(restore_square());
        source.wire(std::make_shared<Nexus::Emitter>()).finalise();
        Nexus::StateEncoder encoder(bindings);
        ASSERT_TRUE(encoder.encode(source, name)) << encoder.last_error();

        Nexus::StateDecoder decoder;
        const auto result = decoder.reconstruct(loaded, name);

        EXPECT_TRUE(result.buffers.contains("held")) << decoder.last_error();
        for (const auto& folder : added_folders(written.parent_path(), before)) {
            std::filesystem::remove_all(folder);
        }
        std::filesystem::remove(written);
        std::filesystem::remove(written.parent_path() / (name + ".exr"));
    }

    TEST_F(SnapshotRestoreTest, ACameraDrawsALoadedBufferOnceItIsDrawing)
    {
        const auto base = (std::filesystem::current_path() / "viewed").string();
        auto mesh = std::make_shared<MeshBuffer>(restore_square());
        drawn(mesh);
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->buffers["seen"] = mesh;
        Nexus::Fabric source { frames.scheduler, events, buffers, 1.0F };
        Nexus::Fabric loaded { frames.scheduler, events, buffers, 1.0F };
        auto camera = std::make_shared<Nexus::Locus>(Kinesis::NavigationConfig {}, 1.0F,
            [](const Nexus::PerceptionContext&) { }, [](const Nexus::InfluenceContext&) { });
        source.wire(camera).finalise();
        camera->add_view_target(mesh->get_render_processor());
        Nexus::StateEncoder encoder(bindings);
        ASSERT_TRUE(encoder.encode(source, base)) << encoder.last_error();

        Nexus::StateDecoder decoder;
        const auto result = decoder.reconstruct(loaded, base);

        EXPECT_TRUE(result.warnings.empty()) << (result.warnings.empty() ? std::string {} : result.warnings.front());
        const auto restored_camera = std::dynamic_pointer_cast<Nexus::Locus>(loaded.get_agent(loaded.all_ids().front()));
        ASSERT_NE(restored_camera, nullptr);
        const auto held = std::dynamic_pointer_cast<MeshBuffer>(result.buffers.at("seen"));
        ASSERT_NE(held, nullptr);
        EXPECT_TRUE(restored_camera->view_targets().empty());
        EXPECT_EQ(restored_camera->awaited_view_buffers().size(), 1U);

        Nexus::StateEncoder again(std::make_shared<Nexus::State::Bindings>(
            Nexus::State::Bindings { .buffers = result.buffers }));
        const auto resaved = (std::filesystem::current_path() / "resaved").string();
        ASSERT_TRUE(again.encode(loaded, resaved)) << again.last_error();
        Nexus::Fabric third { frames.scheduler, events, buffers, 1.0F };
        const auto second = Nexus::StateDecoder {}.reconstruct(third, resaved);
        const auto third_camera = std::dynamic_pointer_cast<Nexus::Locus>(third.get_agent(third.all_ids().front()));
        ASSERT_NE(third_camera, nullptr);
        EXPECT_EQ(third_camera->awaited_view_buffers().size(), 1U);

        drawn(held);
        loaded.commit();

        EXPECT_TRUE(restored_camera->awaited_view_buffers().empty());
        ASSERT_EQ(restored_camera->view_targets().size(), 1U);
        EXPECT_EQ(restored_camera->view_targets().front(), held->get_render_processor());
    }

    /** Whether the untextured slot of a partly textured network is drawn lit. */
    class PartlyTexturedNetworkTest
        : public SnapshotRestoreTest,
          public ::testing::WithParamInterface<bool> { };

    TEST_P(PartlyTexturedNetworkTest, ASlotWithoutATextureShowsItsVertexColor)
    {
        auto network = std::make_shared<Nodes::Network::MeshNetwork>();
        network->add_slot("bare", restore_node());
        network->add_slot("painted", restore_node());
        network->get_slot(0).local_transform = shifted(-0.5F);
        network->get_slot(1).local_transform = shifted(0.5F);
        network->set_slot_texture(1, LayerDraw::texel_image({ 255, 0, 0, 255 }));
        network->process_batch(1);
        auto buffer = std::make_shared<MeshNetworkBuffer>(network);
        service->initialize_buffer(buffer);
        buffer->setup_processors(Buffers::ProcessingToken::GRAPHICS_BACKEND);
        buffer->process_default();
        target = LayerDraw::square_target();
        MeshNetworkBuffer::RenderConfig config;
        config.target_images = { target };
        if (GetParam()) {
            config.fragment_shader = "mesh_network_textured_lit.frag.spv";
        }
        buffer->setup_rendering(config);
        if (GetParam()) {
            Nexus::InfluenceBlock light;
            light.position = { 0.0F, 0.0F, 1.0F };
            light.intensity = 3.0F;
            light.radius = 20.0F;
            Nexus::bind_influence_block(buffer->get_render_processor())(light);
        }
        root = std::make_shared<Buffers::RootGraphicsBuffer>();
        root->initialize();
        root->add_child_buffer(buffer);

        const auto pixels = LayerDraw::draw_cycle(root, target);

        const auto left = LayerDraw::texel_at(pixels, LayerDraw::k_extent / 4, LayerDraw::k_extent / 2);
        const auto right = LayerDraw::texel_at(pixels, 3 * LayerDraw::k_extent / 4, LayerDraw::k_extent / 2);
        EXPECT_GT(left[1], 40U);
        EXPECT_GT(right[0], 40U);
        EXPECT_EQ(right[1], right[2]);
        EXPECT_LT(right[1], right[0]);
    }

    INSTANTIATE_TEST_SUITE_P(Lighting, PartlyTexturedNetworkTest, ::testing::Bool());

    /** Whether the skinned slot names its joint's slot or is given a palette. */
    class SnapshotRestoreNetworkTest
        : public SnapshotRestoreTest,
          public ::testing::WithParamInterface<bool> { };

    TEST_P(SnapshotRestoreNetworkTest, ADeformedNetworkComesBackDeformed)
    {
        auto network = std::make_shared<Nodes::Network::MeshNetwork>();
        const auto joint = network->add_slot("joint", nullptr);
        const auto body = network->add_slot("body", restore_node());
        const auto hidden = network->add_slot("hidden", restore_node(), body);
        network->get_slot(joint).local_transform = shifted(0.25F);
        network->get_slot(hidden).visible = false;
        auto& slot = network->get_slot(body);
        slot.skin = one_joint_skin(Kakshya::MeshSkinBlend::Linear);
        slot.morphs = raised_morph();
        slot.morph_weights = { 0.5F };
        if (GetParam()) {
            slot.joints = { joint };
        } else {
            slot.palette = { shifted(-0.25F) };
        }
        network->process_batch(1);
        auto buffer = std::make_shared<MeshNetworkBuffer>(network);

        const auto loaded = restored_one(buffer);

        ASSERT_NE(loaded, nullptr);
        const auto read = loaded->get_network();
        ASSERT_EQ(read->slot_count(), 3U);
        EXPECT_EQ(read->get_slot(joint).name, "joint");
        EXPECT_EQ(read->get_slot(hidden).parent_index, std::optional<uint32_t> { body });
        EXPECT_FALSE(read->get_slot(hidden).visible);
        EXPECT_EQ(read->get_slot(joint).local_transform, shifted(0.25F));
        ASSERT_NE(read->get_slot(body).skin, nullptr);
        EXPECT_EQ(read->get_slot(body).joints, network->get_slot(body).joints);
        EXPECT_EQ(read->get_slot(body).palette, network->get_slot(body).palette);
        EXPECT_EQ(read->get_slot(body).morph_weights, (std::vector<float> { 0.5F }));
        read->process_batch(1);
        expect_drawn_alike(buffer, loaded);
    }

    INSTANTIATE_TEST_SUITE_P(Joints, SnapshotRestoreNetworkTest, ::testing::Bool());

    TEST_F(SnapshotRestoreTest, ANetworkKeepsItsTableSlotEntriesAndTransforms)
    {
        auto network = std::make_shared<Nodes::Network::MeshNetwork>();
        network->add_slot("left", restore_node());
        network->add_slot("right", restore_node());
        network->get_slot(0).local_transform = shifted(-0.4F);
        network->get_slot(1).local_transform = shifted(0.4F);
        network->set_slot_entry(0, 1);
        network->set_slot_entry(1, 0);
        network->process_batch(1);
        const auto table = LayerTable::create({
            { { LayerDraw::texel_image({ 200, 0, 0, 255 }) }, {} },
            { { LayerDraw::texel_image({ 0, 200, 0, 255 }) }, {} },
        });
        ASSERT_NE(table, nullptr);
        auto buffer = std::make_shared<MeshNetworkBuffer>(network);
        buffer->set_layer_table(table);

        const auto loaded = restored_one(buffer);

        ASSERT_NE(loaded, nullptr);
        ASSERT_NE(loaded->get_layer_table(), nullptr);
        expect_same_table(*table, *loaded->get_layer_table());
        EXPECT_EQ(loaded->get_network()->get_slot(0).entry, 1U);
        loaded->get_network()->process_batch(1);
        expect_drawn_alike(buffer, loaded);
    }

    TEST_F(SnapshotRestoreTest, ANetworkKeepsItsSlotTextures)
    {
        auto network = std::make_shared<Nodes::Network::MeshNetwork>();
        network->add_slot("left", restore_node());
        network->add_slot("right", restore_node());
        network->get_slot(0).local_transform = shifted(-0.4F);
        network->get_slot(1).local_transform = shifted(0.4F);
        network->set_slot_texture(0, LayerDraw::texel_image({ 200, 0, 0, 255 }));
        network->set_slot_texture(1, LayerDraw::texel_image({ 0, 0, 200, 255 }));
        network->process_batch(1);
        auto buffer = std::make_shared<MeshNetworkBuffer>(network);

        const auto loaded = restored_one(buffer);

        ASSERT_NE(loaded, nullptr);
        ASSERT_NE(loaded->get_network()->get_slot(0).diffuse_texture, nullptr);
        ASSERT_NE(loaded->get_network()->get_slot(1).diffuse_texture, nullptr);
        loaded->get_network()->process_batch(1);
        expect_drawn_alike(buffer, loaded);
    }

    /** Whether the displaced mesh is also skinned. */
    class SnapshotRestoreDisplacedTest
        : public SnapshotRestoreTest,
          public ::testing::WithParamInterface<bool> {
    protected:
        std::vector<uint8_t> vertex_bytes(const std::shared_ptr<Buffers::VKBuffer>& buffer)
        {
            std::vector<uint8_t> bytes(9 * sizeof(Kakshya::MeshVertex));
            std::vector<uint8_t> all(buffer->get_size_bytes());
            Buffers::download_from_gpu(buffer, all.data(), all.size());
            std::memcpy(bytes.data(), all.data(), bytes.size());
            return bytes;
        }
    };

    TEST_P(SnapshotRestoreDisplacedTest, ADisplacedNetworkComesBackDisplaced)
    {
        const auto joint = GetParam() ? std::optional { shifted(0.0F, 0.25F) } : std::nullopt;
        Kriya::MeshAssemblyRealizeOptions options;
        options.subdivision_levels = 1;
        const auto realized = Kriya::MeshAssemblyRealization::create(
            Displaced::assembly(Displaced::square(), Displaced::k_scale, 1, joint), options);
        ASSERT_NE(realized, nullptr);
        const auto buffer = realized->parts().front().network_buffer;
        buffer->get_network()->process_batch(1);

        const auto loaded = restored_one(buffer);

        ASSERT_NE(loaded, nullptr);
        const auto& slot = loaded->get_network()->get_slot(0);
        ASSERT_NE(slot.refinement, nullptr);
        EXPECT_TRUE(slot.refinement->displaced());
        loaded->get_network()->process_batch(1);
        expect_drawn_alike(buffer, loaded);

        const auto before = vertex_bytes(buffer);
        const auto after = vertex_bytes(loaded);
        for (size_t v = 0; v < 9; ++v) {
            Kakshya::MeshVertex saved;
            Kakshya::MeshVertex read;
            std::memcpy(&saved, before.data() + v * sizeof(saved), sizeof(saved));
            std::memcpy(&read, after.data() + v * sizeof(read), sizeof(read));
            for (glm::length_t c = 0; c < 3; ++c) {
                EXPECT_NEAR(read.position[c], saved.position[c], 1e-5F) << v;
                EXPECT_NEAR(read.normal[c], saved.normal[c], 1e-4F) << v;
            }
        }
    }

    INSTANTIATE_TEST_SUITE_P(Deformation, SnapshotRestoreDisplacedTest, ::testing::Bool());

    /** Whether instances draw from a layer table or a texture array. */
    class SnapshotRestoreInstanceTest
        : public SnapshotRestoreTest,
          public ::testing::WithParamInterface<bool> { };

    TEST_P(SnapshotRestoreInstanceTest, InstancesKeepWhatTheySample)
    {
        const std::vector<std::shared_ptr<Core::VKImage>> images {
            LayerDraw::texel_image({ 200, 0, 0, 255 }), LayerDraw::texel_image({ 0, 200, 0, 255 })
        };
        auto network = std::make_shared<Nodes::Network::InstanceNetwork>();
        const auto node = restore_node();
        network->add_slot("left", node);
        network->add_slot("right", node);
        network->get_slot(0).transform = shifted(-0.4F);
        network->get_slot(1).transform = shifted(0.4F);
        network->get_slot(0).texture = 1U;
        network->get_slot(1).texture = 0U;
        auto buffer = std::make_shared<InstanceNetworkBuffer>(network);
        if (GetParam()) {
            const auto table = LayerTable::create({ { { images[0] }, {} }, { { images[1] }, {} } });
            ASSERT_NE(table, nullptr);
            buffer->set_layer_table(table);
        } else {
            buffer->bind_instance_textures(images);
        }

        const auto loaded = restored_one(buffer);

        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(loaded->get_layer_table() != nullptr, GetParam());
        EXPECT_EQ(loaded->get_instance_textures().size(), GetParam() ? 0U : 2U);
        expect_drawn_alike(buffer, loaded);
    }

    INSTANTIATE_TEST_SUITE_P(Sources, SnapshotRestoreInstanceTest, ::testing::Bool());

} // namespace
} // namespace MayaFlux::Test
