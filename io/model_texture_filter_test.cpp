#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../support/dds_support.hpp"
#include "../support/scoped_working_dir.hpp"
#include "../support/vulkan_test_support.hpp"

#include "MayaFlux/Buffers/Textures/LayerTable.hpp"
#include "MayaFlux/IO/Detail/IOTransitions.hpp"
#include "MayaFlux/IO/Model/AssimpModelWriter.hpp"
#include "MayaFlux/IO/Model/ModelReader.hpp"
#include "MayaFlux/Kakshya/NDData/MeshAssemblyData.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"
#include "MayaFlux/Portal/Graphics/SamplerForge.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::MeshAssemblyFilter;
    using Kakshya::MeshAssemblyMipFilter;
    using Portal::Graphics::FilterMode;

    std::string filter_base64(const std::vector<uint8_t>& bytes)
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

    struct FilterCase {
        const char* name;
        int mag;
        int min;
        MeshAssemblyFilter stated_mag;
        MeshAssemblyFilter stated_min;
        MeshAssemblyMipFilter stated_mip;
    };

    /** A one triangle glTF whose base colour texture states a sampler. */
    std::string filtered_triangle(const FilterCase& filters)
    {
        constexpr std::array<float, 15> values { 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1 };
        std::vector<uint8_t> buffer(sizeof(values));
        std::memcpy(buffer.data(), values.data(), sizeof(values));
        const auto texture = bc1_file(8, 8, { 0xF800, 0xF800, 0xF800, 0xF800 });

        return std::string(R"({"asset":{"version":"2.0"},)")
            + R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
            + R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"material":0}]}],)"
            + R"("materials":[{"name":"painted","pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],)"
            + R"("samplers":[{"magFilter":)" + std::to_string(filters.mag) + R"(,"minFilter":)" + std::to_string(filters.min) + "}],"
            + R"("textures":[{"source":0,"sampler":0}],)"
            + R"("images":[{"mimeType":"image/dds","uri":"data:image/dds;base64,)" + filter_base64(texture) + R"("}],)"
            + R"("buffers":[{"byteLength":60,"uri":"data:application/octet-stream;base64,)" + filter_base64(buffer) + R"("}],)"
            + R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":24}],)"
            + R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},)"
            + R"({"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}]})";
    }

    class TextureFilterTest : public VulkanDeviceTest {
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

        static std::optional<Kakshya::MeshAssemblyTexture> base_colour(const Kakshya::MeshAssemblyMaterial& material)
        {
            const auto* maps = material.facets.get<Kakshya::MeshAssemblyMaps>();
            return maps ? maps->base_color : std::nullopt;
        }

        static std::optional<Kakshya::MeshAssemblyTexture> base_colour(
            const std::shared_ptr<Kakshya::MeshAssemblyContainer>& assembly)
        {
            for (const auto& material : assembly->get_data().materials) {
                if (const auto texture = base_colour(material)) {
                    return texture;
                }
            }
            return std::nullopt;
        }

        static std::string written(const FilterCase& filters)
        {
            const auto path = std::filesystem::absolute("filtered.gltf").string();
            std::ofstream(path, std::ios::binary) << filtered_triangle(filters);
            return path;
        }

        static void expect_stated(const std::optional<Kakshya::MeshAssemblyTexture>& texture, const FilterCase& filters)
        {
            ASSERT_TRUE(texture.has_value());
            EXPECT_EQ(texture->mag_filter, filters.stated_mag);
            EXPECT_EQ(texture->min_filter, filters.stated_min);
            EXPECT_EQ(texture->mip_filter, filters.stated_mip);
        }

        std::optional<ScopedWorkingDir> cwd;
    };

    class StatedTextureFilterTest
        : public TextureFilterTest,
          public ::testing::WithParamInterface<FilterCase> { };

    TEST_P(StatedTextureFilterTest, AFilesFiltersAreReadAndSurviveExport)
    {
        const auto assembly = read(written(GetParam()));
        ASSERT_NE(assembly, nullptr);
        expect_stated(base_colour(assembly), GetParam());

        const auto exported = std::filesystem::absolute("exported.glb").string();
        IO::AssimpModelWriter writer;
        ASSERT_TRUE(writer.write(exported, std::shared_ptr<const Kakshya::MeshAssemblyContainer>(assembly)))
            << writer.get_last_error();
        const auto again = read(exported);
        ASSERT_NE(again, nullptr);
        expect_stated(base_colour(again), GetParam());
    }

    TEST_P(StatedTextureFilterTest, ATableSamplesAsTheFileStatesAndReadsItBack)
    {
        if (!loom().supports_block_compression()) {
            GTEST_SKIP() << "the device samples no BC formats";
        }
        const auto path = written(GetParam());
        const auto assembly = read(path);
        ASSERT_NE(assembly, nullptr);
        const auto table = IO::Detail::make_layer_table(assembly->get_data().materials, path);
        ASSERT_NE(table, nullptr);

        const auto sampler = table->sampler_of(0, 0);
        ASSERT_TRUE(sampler.has_value());
        const auto mode = [](MeshAssemblyFilter filter) {
            return filter == MeshAssemblyFilter::Nearest ? FilterMode::NEAREST : FilterMode::LINEAR;
        };
        EXPECT_EQ(sampler->mag_filter, mode(GetParam().stated_mag));
        EXPECT_EQ(sampler->min_filter, mode(GetParam().stated_min));
        EXPECT_EQ(sampler->enable_mipmaps, GetParam().stated_mip != MeshAssemblyMipFilter::None);
        if (sampler->enable_mipmaps) {
            EXPECT_EQ(sampler->mip_filter.value_or(sampler->min_filter),
                GetParam().stated_mip == MeshAssemblyMipFilter::Nearest ? FilterMode::NEAREST : FilterMode::LINEAR);
        }

        const auto material = IO::Detail::read_layer_material(*table, 0);
        ASSERT_TRUE(material.has_value());
        if (*sampler != Buffers::LayerTable::default_sampler()) {
            expect_stated(base_colour(*material), GetParam());
        }
    }

    INSTANTIATE_TEST_SUITE_P(Samplers, StatedTextureFilterTest,
        ::testing::Values(
            FilterCase { "Texels", 9728, 9728, MeshAssemblyFilter::Nearest, MeshAssemblyFilter::Nearest, MeshAssemblyMipFilter::None },
            FilterCase { "NearestLevels", 9729, 9984, MeshAssemblyFilter::Linear, MeshAssemblyFilter::Nearest, MeshAssemblyMipFilter::Nearest },
            FilterCase { "BlendedWithinOnly", 9729, 9985, MeshAssemblyFilter::Linear, MeshAssemblyFilter::Linear, MeshAssemblyMipFilter::Nearest },
            FilterCase { "BlendedBetweenOnly", 9728, 9986, MeshAssemblyFilter::Nearest, MeshAssemblyFilter::Nearest, MeshAssemblyMipFilter::Linear },
            FilterCase { "Smooth", 9729, 9987, MeshAssemblyFilter::Linear, MeshAssemblyFilter::Linear, MeshAssemblyMipFilter::Linear }),
        [](const ::testing::TestParamInfo<FilterCase>& info) { return info.param.name; });

    TEST_F(TextureFilterTest, ImagesSampledDifferentlyTakeArraysOfTheirOwnUntilTheyRunOut)
    {
        const std::array<uint8_t, 4> white { 255, 255, 255, 255 };
        auto image = loom().create_2d(1, 1, Portal::Graphics::ImageFormat::RGBA8, white.data());
        ASSERT_NE(image, nullptr);

        const auto table_of = [&image](uint32_t kinds) {
            std::vector<Buffers::LayerTable::Entry> entries;
            std::vector<std::vector<Portal::Graphics::SamplerConfig>> samplers;
            for (uint32_t i = 0; i < kinds; ++i) {
                auto sampler = Buffers::LayerTable::default_sampler();
                sampler.lod_bias = static_cast<float>(i);
                entries.push_back({ { image }, {} });
                samplers.push_back({ sampler });
            }
            return Buffers::LayerTable::create(entries, 0, samplers);
        };

        const auto apart = table_of(Buffers::LayerTable::k_arrays);
        ASSERT_NE(apart, nullptr);
        EXPECT_NE(apart->location(0, 0)->first, apart->location(1, 0)->first);
        EXPECT_EQ(apart->sampler_of(3, 0)->lod_bias, 3.0F);

        const auto shared = table_of(Buffers::LayerTable::k_arrays + 1);
        ASSERT_NE(shared, nullptr);
        EXPECT_EQ(shared->location(0, 0)->first, shared->location(1, 0)->first);
        EXPECT_EQ(shared->sampler_of(3, 0), Buffers::LayerTable::default_sampler());

        loom().release_image(image);
    }

} // namespace
} // namespace MayaFlux::Test
