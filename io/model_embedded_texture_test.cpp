#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../support/dds_support.hpp"
#include "../support/ktx2_support.hpp"
#include "../support/scoped_working_dir.hpp"
#include "../support/vulkan_test_support.hpp"

#include "MayaFlux/Buffers/Textures/LayerTable.hpp"
#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/IO/Detail/IOTransitions.hpp"
#include "MayaFlux/IO/Model/AssimpModelWriter.hpp"
#include "MayaFlux/IO/Model/ModelReader.hpp"
#include "MayaFlux/Kakshya/NDData/MeshAssemblyData.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    std::string embedded_base64(const std::vector<uint8_t>& bytes)
    {
        constexpr std::string_view digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        for (size_t at = 0; at < bytes.size(); at += 3) {
            const size_t held = std::min<size_t>(bytes.size() - at, 3);
            uint32_t group = 0;
            for (size_t i = 0; i < 3; ++i) {
                group = (group << 8U) | (i < held ? bytes[at + i] : 0U);
            }
            for (size_t i = 0; i < 4; ++i) {
                out += i <= held ? digits[(group >> (18U - 6U * i)) & 63U] : '=';
            }
        }
        return out;
    }

    struct CarriedTextureCase {
        const char* name;
        const char* mime;
        std::vector<uint8_t> (*file)();
        vk::Format uploaded;
    };

    /** A one triangle glTF whose base colour image is held inside it. */
    std::string textured_triangle(const CarriedTextureCase& carried, const std::vector<uint8_t>& texture)
    {
        constexpr std::array<float, 15> values { 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1 };
        std::vector<uint8_t> buffer(sizeof(values));
        std::memcpy(buffer.data(), values.data(), sizeof(values));

        const bool basisu = std::string_view(carried.mime) == "image/ktx2";
        const std::string used = basisu ? R"("extensionsUsed":["KHR_texture_basisu"],)" : "";
        const std::string source = basisu
            ? R"({"extensions":{"KHR_texture_basisu":{"source":0}}})"
            : R"({"source":0})";

        return R"({"asset":{"version":"2.0"},)" + used
            + R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
            + R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"material":0}]}],)"
            + R"("materials":[{"name":"painted","pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],)"
            + R"("textures":[)" + source + "],"
            + R"("images":[{"mimeType":")" + carried.mime + R"(","uri":"data:)" + carried.mime + ";base64,"
            + embedded_base64(texture) + R"("}],)"
            + R"("buffers":[{"byteLength":60,"uri":"data:application/octet-stream;base64,)" + embedded_base64(buffer) + R"("}],)"
            + R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":24}],)"
            + R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},)"
            + R"({"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}]})";
    }

    class CarriedBlockTextureTest
        : public VulkanDeviceTest,
          public ::testing::WithParamInterface<CarriedTextureCase> {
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
        }

        void TearDown() override
        {
            cwd.reset();
            loom().shutdown();
            VulkanDeviceTest::TearDown();
        }

        static Portal::Graphics::TextureLoom& loom() { return Portal::Graphics::get_texture_manager(); }

        static std::shared_ptr<Kakshya::MeshAssemblyContainer> read(const std::string& path)
        {
            IO::ModelReader reader;
            if (!reader.open(path)) {
                ADD_FAILURE() << reader.get_last_error();
                return nullptr;
            }
            return reader.create_mesh_assembly();
        }

        static std::optional<Kakshya::MeshAssemblyTexture> base_colour(
            const std::shared_ptr<Kakshya::MeshAssemblyContainer>& assembly)
        {
            for (const auto& material : assembly->get_data().materials) {
                const auto* maps = material.facets.get<Kakshya::MeshAssemblyMaps>();
                if (maps && maps->base_color) {
                    return maps->base_color;
                }
            }
            return std::nullopt;
        }

        std::string written_source()
        {
            const auto path = std::filesystem::absolute("carried.gltf").string();
            const auto text = textured_triangle(GetParam(), GetParam().file());
            std::ofstream(path, std::ios::binary) << text;
            return path;
        }

        std::optional<ScopedWorkingDir> cwd;
    };

    TEST_P(CarriedBlockTextureTest, TheStoredBytesAreHeldBesideThePixels)
    {
        const auto assembly = read(written_source());
        ASSERT_NE(assembly, nullptr);
        const auto texture = base_colour(assembly);

        ASSERT_TRUE(texture.has_value());
        ASSERT_NE(texture->encoded, nullptr);
        EXPECT_EQ(*texture->encoded, GetParam().file());
        ASSERT_NE(texture->image, nullptr);
        EXPECT_EQ(texture->image->width, 8U);
    }

    TEST_P(CarriedBlockTextureTest, ATableUploadsItAsBlocks)
    {
        if (!loom().supports_block_compression()) {
            GTEST_SKIP() << "the device samples no BC formats";
        }
        const auto path = written_source();
        const auto assembly = read(path);
        ASSERT_NE(assembly, nullptr);

        const auto table = IO::Detail::make_layer_table(assembly->get_data().materials, path);
        ASSERT_NE(table, nullptr);
        bool found = false;
        for (uint32_t entry = 0; entry < table->entry_count(); ++entry) {
            if (const auto at = table->location(entry, 0)) {
                EXPECT_EQ(table->arrays().at(at->first)->get_format(), GetParam().uploaded);
                found = true;
            }
        }
        EXPECT_TRUE(found);
    }

    TEST_P(CarriedBlockTextureTest, ExportKeepsTheStoredBytes)
    {
        const auto assembly = read(written_source());
        ASSERT_NE(assembly, nullptr);

        const auto exported = std::filesystem::absolute("exported.glb").string();
        IO::AssimpModelWriter writer;
        ASSERT_TRUE(writer.write(exported, std::shared_ptr<const Kakshya::MeshAssemblyContainer>(assembly)))
            << writer.get_last_error();

        const auto again = read(exported);
        ASSERT_NE(again, nullptr);
        const auto texture = base_colour(again);
        ASSERT_TRUE(texture.has_value());
        ASSERT_NE(texture->encoded, nullptr);
        EXPECT_EQ(*texture->encoded, GetParam().file());
    }

    INSTANTIATE_TEST_SUITE_P(Containers, CarriedBlockTextureTest,
        ::testing::Values(
            CarriedTextureCase { "Dds", "image/dds",
                +[] { return bc1_file(8, 8, { 0xF800, 0xF800, 0xF800, 0xF800 }); },
                vk::Format::eBc1RgbaSrgbBlock },
            CarriedTextureCase { "Ktx2", "image/ktx2",
                +[] { return ktx2_file(8, 8, std::vector<std::array<uint8_t, 4>>(4, { 200, 100, 50, 255 }), false); },
                vk::Format::eBc7SrgbBlock }),
        [](const ::testing::TestParamInfo<CarriedTextureCase>& info) { return info.param.name; });

} // namespace
} // namespace MayaFlux::Test
