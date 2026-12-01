#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/scoped_working_dir.hpp"
#include "../support/vulkan_test_support.hpp"

#include "MayaFlux/Buffers/Textures/LayerTable.hpp"
#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/IO/Detail/IOTransitions.hpp"
#include "MayaFlux/IO/Image/FFmpegImageWriter.hpp"
#include "MayaFlux/IO/Model/AssimpModelWriter.hpp"
#include "MayaFlux/IO/Model/ModelReader.hpp"
#include "MayaFlux/Kakshya/NDData/MeshAssemblyData.hpp"
#include "MayaFlux/Kakshya/NDData/MeshSkin.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::ImageData;
    using Kakshya::ImageFormat;
    using Kakshya::MeshAssemblyAlpha;
    using Kakshya::MeshAssemblyMaps;
    using Kakshya::MeshAssemblyMaterial;
    using Kakshya::MeshAssemblySurface;
    using Kakshya::MeshAssemblyTexture;
    using Kakshya::MeshAssemblyWrap;

    constexpr uint32_t k_base = 0;
    constexpr uint32_t k_normal = 1;
    constexpr uint32_t k_metalness = 2;
    constexpr uint32_t k_roughness = 3;
    constexpr uint32_t k_emissive = 4;
    constexpr uint32_t k_occlusion = 5;

    constexpr size_t transform_value(uint32_t position) { return 3 + 2 * static_cast<size_t>(position); }
    constexpr size_t sampling_value(uint32_t position) { return 4 + 2 * static_cast<size_t>(position); }

    MeshAssemblyTexture carried(const std::string& path, ImageFormat format = ImageFormat::RGBA8)
    {
        auto image = ImageData::allocate(2, 2, 4, format).value();
        return { .path = path, .image = std::make_shared<const ImageData>(std::move(image)) };
    }

    MeshAssemblyMaterial mapped(const MeshAssemblyMaps& maps)
    {
        MeshAssemblyMaterial material { .name = "painted" };
        material.facets.set(maps);
        return material;
    }

    class ImportedLayerTableTest : public VulkanDeviceTest {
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

        static std::string model_path() { return (std::filesystem::current_path() / "model.obj").string(); }

        static std::shared_ptr<Buffers::LayerTable> table_of(const MeshAssemblyMaterial& material)
        {
            return IO::Detail::make_layer_table({ material }, model_path());
        }

        static std::optional<vk::Format> format_at(const Buffers::LayerTable& table, uint32_t position)
        {
            const auto at = table.location(0, position);
            if (!at) {
                return std::nullopt;
            }
            return table.arrays().at(at->first)->get_format();
        }

        std::optional<ScopedWorkingDir> cwd;
    };

    TEST_F(ImportedLayerTableTest, NoMaterialsMakeNoTable)
    {
        EXPECT_EQ(IO::Detail::make_layer_table({}, model_path()), nullptr);
    }

    TEST_F(ImportedLayerTableTest, EveryMaterialHasAnEntryAndABlankOneFollows)
    {
        MeshAssemblySurface surface { .base_color = { 0.5F, 0.25F, 0.125F, 1.0F } };
        auto first = mapped({ .base_color = carried("a") });
        first.facets.set(surface);

        const auto table = IO::Detail::make_layer_table({ first, MeshAssemblyMaterial { .name = "bare" } }, model_path());

        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->entry_count(), 3U);
        EXPECT_EQ(table->images_per_entry(), 19U);
        EXPECT_EQ(table->values_per_entry(), 49U);
        for (uint32_t position = 0; position < table->images_per_entry(); ++position) {
            EXPECT_FALSE(table->location(2, position).has_value()) << position;
        }
        const auto blank = table->get_values(2);
        EXPECT_EQ(blank.at(0), glm::vec4(1.0F));
        EXPECT_EQ(blank.at(2).z, static_cast<float>(MeshAssemblyAlpha::Opaque));
        EXPECT_EQ(blank.at(15), glm::vec4(1.0F, 1.0F, 0.0F, 0.0F));
    }

    TEST_F(ImportedLayerTableTest, FactorsComeFromTheSurface)
    {
        MeshAssemblyMaterial material { .name = "metal" };
        material.facets.set(MeshAssemblySurface {
            .base_color = { 0.5F, 0.25F, 0.125F, 0.75F },
            .metallic = 0.3F,
            .roughness = 0.6F,
            .emissive = { 1.0F, 2.0F, 3.0F },
            .alpha_cutoff = 0.25F,
            .alpha = MeshAssemblyAlpha::Mask });

        const auto table = table_of(material);

        ASSERT_NE(table, nullptr);
        const auto values = table->get_values(0);
        EXPECT_EQ(values.at(0), glm::vec4(0.5F, 0.25F, 0.125F, 0.75F));
        EXPECT_EQ(values.at(1), glm::vec4(1.0F, 2.0F, 3.0F, 0.25F));
        EXPECT_EQ(values.at(2), glm::vec4(0.3F, 0.6F, static_cast<float>(MeshAssemblyAlpha::Mask), 0.0F));
    }

    TEST_F(ImportedLayerTableTest, NormalScaleOcclusionStrengthAndUnlitFollowTheSurface)
    {
        MeshAssemblyMaterial material { .name = "shaded" };
        material.facets.set(MeshAssemblySurface { .normal_scale = 0.25F, .occlusion_strength = 0.75F, .unlit = true });

        const auto table = table_of(material);

        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->get_values(0).at(15), glm::vec4(0.25F, 0.75F, 1.0F, 0.0F));
    }

    struct DiffuseCase {
        std::vector<std::string> keys;
        bool textured;
        glm::vec3 factor;
    };

    class ImportedDiffuseColorTest
        : public ImportedLayerTableTest,
          public ::testing::WithParamInterface<DiffuseCase> { };

    TEST_P(ImportedDiffuseColorTest, OnlyADiffuseColorWithoutABaseColorGivesWayToTheImage)
    {
        const auto& [keys, textured, factor] = GetParam();
        auto material = textured ? mapped({ .base_color = carried("colour") }) : MeshAssemblyMaterial { .name = "bare" };
        material.facets.set(MeshAssemblySurface { .base_color = { 0.125F, 0.25F, 0.5F, 0.75F } });
        Kakshya::MeshAssemblyProperties properties;
        for (const auto& key : keys) {
            properties.entries.push_back({ .key = key, .value = std::vector<float> { 0.125F, 0.25F, 0.5F } });
        }
        material.facets.set(properties);

        const auto table = table_of(material);

        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->get_values(0).at(0), glm::vec4(factor, 0.75F));
    }

    INSTANTIATE_TEST_SUITE_P(Sources, ImportedDiffuseColorTest,
        ::testing::Values(
            DiffuseCase { { "$clr.diffuse" }, true, { 1.0F, 1.0F, 1.0F } },
            DiffuseCase { { "$clr.diffuse" }, false, { 0.125F, 0.25F, 0.5F } },
            DiffuseCase { { "$clr.diffuse", "$clr.base" }, true, { 0.125F, 0.25F, 0.5F } }));

    struct AlphaCase {
        MeshAssemblyAlpha stated;
        bool opacity;
        MeshAssemblyAlpha held;
    };

    class ImportedAlphaModeTest
        : public ImportedLayerTableTest,
          public ::testing::WithParamInterface<AlphaCase> { };

    TEST_P(ImportedAlphaModeTest, AnOpacityMapMakesOnlyAnUnstatedModeAMask)
    {
        const auto [stated, opacity, held] = GetParam();
        MeshAssemblyMaps maps { .base_color = carried("colour") };
        if (opacity) {
            maps.opacity = carried("mask");
        }
        auto material = mapped(maps);
        material.facets.set(MeshAssemblySurface { .alpha = stated });

        const auto table = table_of(material);

        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->get_values(0).at(2).z, static_cast<float>(held));
        EXPECT_TRUE(table->location(0, k_base).has_value());
    }

    INSTANTIATE_TEST_SUITE_P(Modes, ImportedAlphaModeTest,
        ::testing::Values(
            AlphaCase { MeshAssemblyAlpha::Opaque, false, MeshAssemblyAlpha::Opaque },
            AlphaCase { MeshAssemblyAlpha::Opaque, true, MeshAssemblyAlpha::Mask },
            AlphaCase { MeshAssemblyAlpha::Blend, true, MeshAssemblyAlpha::Blend }));

    TEST_F(ImportedLayerTableTest, AnOpacityMapReplacesALegacyOpacityOfZero)
    {
        auto material = mapped({ .base_color = carried("colour"), .opacity = carried("mask") });
        material.facets.set(MeshAssemblySurface { .base_color = { 0.5F, 0.5F, 0.5F, 0.0F } });
        Kakshya::MeshAssemblyProperties properties;
        properties.entries.push_back({ .key = "$clr.diffuse", .value = std::vector<float> { 0.5F, 0.5F, 0.5F } });
        material.facets.set(properties);

        const auto table = table_of(material);

        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->get_values(0).at(0), glm::vec4(1.0F));
    }

    struct PrecisionCase {
        ImageFormat source;
        vk::Format colour;
        vk::Format data;
    };

    class ImportedPrecisionTest
        : public ImportedLayerTableTest,
          public ::testing::WithParamInterface<PrecisionCase> { };

    TEST_P(ImportedPrecisionTest, ColourFollowsItsPrecisionAndDataIsKeptAsStored)
    {
        const auto [source, colour, data] = GetParam();

        const auto table = table_of(mapped({ .base_color = carried("colour", source),
            .normal = carried("normal", source),
            .emissive = carried("glow", source),
            .occlusion = carried("shade", source) }));

        ASSERT_NE(table, nullptr);
        EXPECT_EQ(format_at(*table, k_base), colour);
        EXPECT_EQ(format_at(*table, k_emissive), colour);
        EXPECT_EQ(format_at(*table, k_normal), data);
        EXPECT_EQ(format_at(*table, k_occlusion), data);
    }

    INSTANTIATE_TEST_SUITE_P(Sources, ImportedPrecisionTest,
        ::testing::Values(
            PrecisionCase { ImageFormat::RGBA8, vk::Format::eR8G8B8A8Srgb, vk::Format::eR8G8B8A8Unorm },
            PrecisionCase { ImageFormat::RGBA16, vk::Format::eR32G32B32A32Sfloat, vk::Format::eR16G16B16A16Unorm },
            PrecisionCase { ImageFormat::RGBA32F, vk::Format::eR32G32B32A32Sfloat, vk::Format::eR32G32B32A32Sfloat }));

    TEST_F(ImportedLayerTableTest, OneTextureUsedAsColourAndAsDataIsUploadedForEach)
    {
        const auto shared = carried("both");

        const auto table = table_of(mapped({ .base_color = shared, .normal = shared }));

        ASSERT_NE(table, nullptr);
        EXPECT_EQ(format_at(*table, k_base), vk::Format::eR8G8B8A8Srgb);
        EXPECT_EQ(format_at(*table, k_normal), vk::Format::eR8G8B8A8Unorm);
    }

    TEST_F(ImportedLayerTableTest, PackedMetalnessAndRoughnessShareAnImageAndReadTheirChannels)
    {
        const auto packed = carried("packed");

        const auto table = table_of(mapped({ .metalness = packed, .roughness = packed }));

        ASSERT_NE(table, nullptr);
        ASSERT_TRUE(table->location(0, k_metalness).has_value());
        EXPECT_EQ(table->location(0, k_metalness), table->location(0, k_roughness));
        const auto values = table->get_values(0);
        EXPECT_EQ(values.at(sampling_value(k_metalness)).w, 2.0F);
        EXPECT_EQ(values.at(sampling_value(k_roughness)).w, 1.0F);
    }

    TEST_F(ImportedLayerTableTest, SeparateMetalnessAndRoughnessReadRed)
    {
        const auto table = table_of(mapped({ .metalness = carried("metal"), .roughness = carried("rough") }));

        ASSERT_NE(table, nullptr);
        EXPECT_NE(table->location(0, k_metalness), table->location(0, k_roughness));
        const auto values = table->get_values(0);
        EXPECT_EQ(values.at(sampling_value(k_metalness)).w, 0.0F);
        EXPECT_EQ(values.at(sampling_value(k_roughness)).w, 0.0F);
    }

    TEST_F(ImportedLayerTableTest, EveryPositionKeepsItsUvTransformAndWrap)
    {
        auto normal = carried("normal");
        normal.transform = Kakshya::MeshAssemblyUvTransform {
            .linear = { glm::vec2(2.0F, 0.5F), glm::vec2(-1.0F, 3.0F) }, .offset = { 0.25F, 0.5F }
        };
        normal.wrap_u = MeshAssemblyWrap::Clamp;
        normal.wrap_v = MeshAssemblyWrap::Mirror;

        const auto table = table_of(mapped({ .normal = normal }));

        ASSERT_NE(table, nullptr);
        const auto values = table->get_values(0);
        EXPECT_EQ(values.at(transform_value(k_normal)), glm::vec4(2.0F, 0.5F, -1.0F, 3.0F));
        EXPECT_EQ(values.at(sampling_value(k_normal)), glm::vec4(0.25F, 0.5F, 9.0F, 0.0F));
        EXPECT_EQ(values.at(transform_value(k_occlusion)), glm::vec4(1.0F, 0.0F, 0.0F, 1.0F));
        EXPECT_EQ(values.at(sampling_value(k_occlusion)), glm::vec4(0.0F));
    }

    TEST_F(ImportedLayerTableTest, AResponseNothingStatesIsLeftToTheRendererUnlessAMapNeedsAFactor)
    {
        const auto bare = table_of({ .name = "bare" });
        const auto metal = table_of(mapped({ .metalness = carried("metal") }));

        ASSERT_NE(bare, nullptr);
        ASSERT_NE(metal, nullptr);
        EXPECT_EQ(bare->get_values(0).at(2).x, -1.0F);
        EXPECT_EQ(bare->get_values(0).at(2).y, -1.0F);
        EXPECT_EQ(metal->get_values(0).at(2).x, 1.0F);
        EXPECT_EQ(metal->get_values(0).at(2).y, -1.0F);
    }

    TEST_F(ImportedLayerTableTest, AnEntryIsReadBackAsTheMaterialItDraws)
    {
        auto base = carried("colour");
        auto pixels = *base.image;
        *pixels.as_uint8() = { 10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255 };
        base.image = std::make_shared<const ImageData>(pixels);
        base.transform = Kakshya::MeshAssemblyUvTransform {
            .linear = { glm::vec2(2.0F, 0.5F), glm::vec2(-1.0F, 3.0F) }, .offset = { 0.25F, 0.5F }
        };
        base.wrap_u = MeshAssemblyWrap::Mirror;
        base.wrap_v = MeshAssemblyWrap::Decal;
        base.uv_set = 5;
        auto material = mapped({ .base_color = base });
        material.facets.set(MeshAssemblySurface {
            .base_color = { 0.5F, 0.25F, 0.125F, 1.0F },
            .metallic = 0.3F,
            .roughness = 0.6F,
            .emissive = { 1.0F, 2.0F, 3.0F },
            .alpha = MeshAssemblyAlpha::Mask,
            .double_sided = true,
            .normal_scale = 0.5F,
            .occlusion_strength = 0.25F,
            .unlit = true });
        const auto table = table_of(material);
        ASSERT_NE(table, nullptr);

        const auto read = IO::Detail::read_layer_material(*table, 0);

        ASSERT_TRUE(read.has_value());
        const auto* surface = read->facets.get<MeshAssemblySurface>();
        ASSERT_NE(surface, nullptr);
        EXPECT_EQ(surface->base_color, glm::vec4(0.5F, 0.25F, 0.125F, 1.0F));
        EXPECT_EQ(surface->metallic, 0.3F);
        EXPECT_EQ(surface->roughness, 0.6F);
        EXPECT_EQ(surface->emissive, glm::vec3(1.0F, 2.0F, 3.0F));
        EXPECT_EQ(surface->alpha, MeshAssemblyAlpha::Mask);
        EXPECT_TRUE(surface->double_sided);
        EXPECT_EQ(surface->normal_scale, 0.5F);
        EXPECT_EQ(surface->occlusion_strength, 0.25F);
        EXPECT_TRUE(surface->unlit);
        const auto* maps = read->facets.get<MeshAssemblyMaps>();
        ASSERT_TRUE(maps && maps->base_color && maps->base_color->image);
        EXPECT_EQ(*maps->base_color->image->as_uint8(), *pixels.as_uint8());
        EXPECT_EQ(maps->base_color->wrap_u, MeshAssemblyWrap::Mirror);
        EXPECT_EQ(maps->base_color->uv_set, 5U);
        ASSERT_TRUE(maps->base_color->transform.has_value());
        EXPECT_EQ(maps->base_color->wrap_v, MeshAssemblyWrap::Decal);
        EXPECT_EQ(maps->base_color->transform->offset, glm::vec2(0.25F, 0.5F));
        EXPECT_EQ(maps->base_color->transform->linear, base.transform->linear);
        EXPECT_FALSE(maps->normal.has_value());
    }

    TEST_F(ImportedLayerTableTest, TheLayersOfASurfaceAreReadBack)
    {
        const MeshAssemblySurface held {
            .ior = 1.75F, .transmission = 0.875F, .thickness = 0.5F, .attenuation_distance = 2.0F,
            .attenuation_color = { 0.25F, 0.5F, 0.75F }, .specular = 0.25F,
            .specular_color = { 0.875F, 0.75F, 0.625F }, .clearcoat = 0.625F, .clearcoat_roughness = 0.125F,
            .clearcoat_normal_scale = 0.375F, .sheen_color = { 0.125F, 0.25F, 0.375F },
            .sheen_roughness = 0.75F, .anisotropy = 0.5F, .anisotropy_rotation = 1.25F,
            .iridescence = 0.8125F, .iridescence_ior = 1.5625F, .iridescence_thickness_min = 200.0F,
            .iridescence_thickness_max = 600.0F
        };
        auto through_second = carried("coat");
        through_second.uv_set = 2;
        auto material = mapped({ .transmission = carried("through"),
            .clearcoat = through_second,
            .iridescence_thickness = carried("film") });
        material.facets.set(held);
        const auto table = table_of(material);
        ASSERT_NE(table, nullptr);
        EXPECT_TRUE(table->transmits());

        const auto read = IO::Detail::read_layer_material(*table, 0);

        ASSERT_TRUE(read.has_value());
        const auto* surface = read->facets.get<MeshAssemblySurface>();
        const auto* maps = read->facets.get<MeshAssemblyMaps>();
        ASSERT_TRUE(surface && maps && maps->transmission && maps->clearcoat && maps->iridescence_thickness);
        EXPECT_EQ(surface->ior, held.ior);
        EXPECT_EQ(surface->transmission, held.transmission);
        EXPECT_EQ(surface->thickness, held.thickness);
        EXPECT_EQ(surface->attenuation_distance, held.attenuation_distance);
        EXPECT_EQ(surface->attenuation_color, held.attenuation_color);
        EXPECT_EQ(surface->specular, held.specular);
        EXPECT_EQ(surface->specular_color, held.specular_color);
        EXPECT_EQ(surface->clearcoat, held.clearcoat);
        EXPECT_EQ(surface->clearcoat_roughness, held.clearcoat_roughness);
        EXPECT_EQ(surface->clearcoat_normal_scale, held.clearcoat_normal_scale);
        EXPECT_EQ(surface->sheen_color, held.sheen_color);
        EXPECT_EQ(surface->sheen_roughness, held.sheen_roughness);
        EXPECT_EQ(surface->anisotropy, held.anisotropy);
        EXPECT_EQ(surface->anisotropy_rotation, held.anisotropy_rotation);
        EXPECT_EQ(surface->iridescence, held.iridescence);
        EXPECT_EQ(surface->iridescence_ior, held.iridescence_ior);
        EXPECT_EQ(surface->iridescence_thickness_min, held.iridescence_thickness_min);
        EXPECT_EQ(surface->iridescence_thickness_max, held.iridescence_thickness_max);
        EXPECT_EQ(maps->clearcoat->uv_set, 2U);
        EXPECT_FALSE(maps->sheen_color.has_value());
    }

    TEST_F(ImportedLayerTableTest, SeparateResponseMapsAreReadBackPackedInGreenAndBlue)
    {
        const auto filled = [](const char* name, uint8_t red) {
            auto texture = carried(name);
            auto pixels = *texture.image;
            for (size_t i = 0; i < pixels.as_uint8()->size(); i += 4) {
                (*pixels.as_uint8())[i] = red;
            }
            texture.image = std::make_shared<const ImageData>(pixels);
            return texture;
        };
        const auto table = table_of(mapped({ .metalness = filled("metal", 200), .roughness = filled("rough", 90) }));
        ASSERT_NE(table, nullptr);

        const auto read = IO::Detail::read_layer_material(*table, 0);

        ASSERT_TRUE(read.has_value());
        const auto* maps = read->facets.get<MeshAssemblyMaps>();
        ASSERT_TRUE(maps && maps->metalness && maps->roughness);
        EXPECT_EQ(maps->metalness->image, maps->roughness->image);
        const auto& bytes = *maps->roughness->image->as_uint8();
        EXPECT_EQ(bytes[1], 90);
        EXPECT_EQ(bytes[2], 200);
    }

    TEST_F(ImportedLayerTableTest, TheBlankEntryAndACallersTableHoldNoMaterial)
    {
        const auto table = table_of({ .name = "bare" });
        const auto own = Buffers::LayerTable::create({ { {}, {} }, { {}, {} } });
        ASSERT_NE(table, nullptr);
        ASSERT_NE(own, nullptr);

        EXPECT_FALSE(IO::Detail::read_layer_material(*table, 1).has_value());
        EXPECT_FALSE(IO::Detail::read_layer_material(*table, 7).has_value());
        EXPECT_FALSE(IO::Detail::holds_materials(*own));
        EXPECT_FALSE(IO::Detail::read_layer_material(*own, 0).has_value());
    }

    class ImportedTangentTest : public ::testing::Test {
    protected:
        ScopedWorkingDir cwd;
    };

    TEST_F(ImportedTangentTest, AnImportedTangentFrameRunsDownTheImageAndSurvivesWriting)
    {
        const auto path = (std::filesystem::current_path() / "quad.obj").string();
        cwd.write("quad.obj",
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n"
            "f 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n");
        const auto written = (std::filesystem::current_path() / "quad.glb").string();
        IO::AssimpModelWriter writer;

        for (const auto& from : { path, written }) {
            IO::ModelReader reader;
            ASSERT_TRUE(reader.open(from)) << reader.get_last_error();
            const auto assembly = reader.create_mesh_assembly();
            ASSERT_NE(assembly, nullptr);
            const auto meshes = reader.extract_meshes();
            ASSERT_EQ(meshes.size(), 1U);
            Kakshya::MeshVertex vertex;
            std::memcpy(&vertex, std::get<std::vector<uint8_t>>(meshes[0].vertex_variant).data(), sizeof(vertex));
            const glm::vec3 down = glm::cross(vertex.normal, glm::vec3(vertex.tangent)) * vertex.tangent.w;
            EXPECT_NEAR(down.y, -1.0F, 1e-4F) << from;
            if (from == path) {
                ASSERT_TRUE(writer.write(written, std::shared_ptr<const Kakshya::MeshAssemblyContainer>(assembly)))
                    << writer.get_last_error();
            }
        }
    }

    TEST_F(ImportedTangentTest, AMorphTargetThatKeepsItsNormalsIsWrittenWithoutThem)
    {
        std::vector<Kakshya::MeshVertex> base(3);
        base[1].position = { 1.0F, 0.0F, 0.0F };
        base[2].position = { 0.0F, 1.0F, 0.0F };
        auto raised = base;
        for (auto& vertex : raised) {
            vertex.position.z = 1.0F;
        }
        auto assembly = std::make_shared<Kakshya::MeshAssemblyContainer>();
        const std::vector<uint32_t> indices { 0, 1, 2 };
        Kakshya::MeshAssemblySource source {
            .geometry = Kakshya::MeshData::from_vertices(base, std::span<const uint32_t>(indices)).value(),
            .name = "tri"
        };
        source.facets.set(Kakshya::MeshMorphTargets { { "raised", raised } });
        const auto held = assembly->add_source(std::move(source));
        std::ignore = assembly->add_placement({ .name = "tri", .source = held });
        const auto path = (std::filesystem::current_path() / "morph.gltf").string();
        IO::AssimpModelWriter writer;

        ASSERT_TRUE(writer.write(path, std::shared_ptr<const Kakshya::MeshAssemblyContainer>(assembly)))
            << writer.get_last_error();

        std::ifstream file(path);
        const std::string written { std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>() };
        const auto targets = written.find("\"targets\"");
        ASSERT_NE(targets, std::string::npos);
        const std::string listed = written.substr(targets, written.find(']', targets) - targets);
        EXPECT_NE(listed.find("POSITION"), std::string::npos) << listed;
        EXPECT_EQ(listed.find("NORMAL"), std::string::npos) << listed;
        EXPECT_EQ(listed.find("TANGENT"), std::string::npos) << listed;
    }

    class ImportedTexturePlaceTest
        : public ImportedLayerTableTest,
          public ::testing::WithParamInterface<const char*> { };

    TEST_P(ImportedTexturePlaceTest, ATextureNamedOnlyByTheDiffusePathIsFoundBesideTheModel)
    {
        const std::filesystem::path at = std::filesystem::current_path() / GetParam();
        std::filesystem::create_directories(at.parent_path());
        IO::FFmpegImageWriter writer;
        ASSERT_TRUE(writer.write(at.string(), ImageData::allocate(2, 2, 4, ImageFormat::RGBA8).value()))
            << writer.get_last_error();

        const auto table = table_of({ .name = "wood", .diffuse_path = "wood.png" });

        ASSERT_NE(table, nullptr);
        EXPECT_EQ(format_at(*table, k_base), vk::Format::eR8G8B8A8Srgb);
    }

    INSTANTIATE_TEST_SUITE_P(Places, ImportedTexturePlaceTest,
        ::testing::Values("wood.png", "textures/wood.png"));

    TEST_F(ImportedLayerTableTest, AMissingTextureLeavesItsPositionEmpty)
    {
        const auto table = table_of({ .name = "gone", .diffuse_path = "absent.png" });

        ASSERT_NE(table, nullptr);
        EXPECT_FALSE(table->location(0, k_base).has_value());
    }

    MeshAssemblyTexture grey(const std::string& path, std::vector<uint8_t> levels, uint32_t width)
    {
        auto image = ImageData::allocate(width, static_cast<uint32_t>(levels.size()) / width, 4, ImageFormat::RGBA8).value();
        auto& bytes = *image.as_uint8();
        for (size_t i = 0; i < levels.size(); ++i) {
            std::fill_n(bytes.begin() + static_cast<std::ptrdiff_t>(i * 4), 3, levels[i]);
            bytes[i * 4 + 3] = 255;
        }
        return { .path = path, .image = std::make_shared<const ImageData>(std::move(image)) };
    }

    MeshAssemblyMaterial older(std::vector<std::pair<std::string, MeshAssemblyTexture>> held, MeshAssemblyMaps maps = {})
    {
        for (auto& [use, texture] : held) {
            maps.others.push_back({ .use = use, .index = 0, .texture = std::move(texture) });
        }
        return mapped(maps);
    }

    struct OlderMapCase {
        const char* use;
        uint32_t position;
    };

    class ImportedOlderMapTest
        : public ImportedLayerTableTest,
          public ::testing::WithParamInterface<OlderMapCase> { };

    TEST_P(ImportedOlderMapTest, AnOlderMapFillsThePositionItStandsFor)
    {
        const auto [use, position] = GetParam();

        const auto table = table_of(older({ { use, grey(use, { 40, 200 }, 2) } }));

        ASSERT_NE(table, nullptr);
        for (uint32_t at = 0; at < table->images_per_entry(); ++at) {
            EXPECT_EQ(table->location(0, at).has_value(), at == position) << at;
        }
    }

    INSTANTIATE_TEST_SUITE_P(Uses, ImportedOlderMapTest,
        ::testing::Values(
            OlderMapCase { "Specular", 9 },
            OlderMapCase { "Reflection", 2 },
            OlderMapCase { "Ambient", 5 },
            OlderMapCase { "Shininess", 3 },
            OlderMapCase { "Height", 1 }));

    TEST_F(ImportedLayerTableTest, ADisplacementMapAndASecondMapOfAUseAreNotDrawn)
    {
        auto material = older({ { "Displacement", grey("high", { 9 }, 1) } });
        auto maps = *material.facets.get<MeshAssemblyMaps>();
        maps.others.push_back({ .use = "Specular", .index = 1, .texture = grey("second", { 9 }, 1) });
        material.facets.set(maps);

        const auto table = table_of(material);

        ASSERT_NE(table, nullptr);
        for (uint32_t at = 0; at < table->images_per_entry(); ++at) {
            EXPECT_FALSE(table->location(0, at).has_value()) << at;
        }
    }

    TEST_F(ImportedLayerTableTest, AnOlderMapLeavesAPositionTheMaterialFills)
    {
        const auto table = table_of(older({ { "Height", grey("high", { 0, 255 }, 2) } },
            { .normal = grey("flat", { 77 }, 1) }));

        ASSERT_NE(table, nullptr);
        const auto held = table->download_image(0, 1);
        ASSERT_TRUE(held.has_value());
        EXPECT_EQ((*held->as_uint8())[0], 77U);
    }

    TEST_F(ImportedLayerTableTest, AnAmbientMapThatIsTheColourMapDoesNotOcclude)
    {
        const auto colour = grey("colour", { 9 }, 1);

        const auto table = table_of(older({ { "Ambient", colour } }, { .base_color = colour }));

        ASSERT_NE(table, nullptr);
        EXPECT_FALSE(table->location(0, 5).has_value());
    }

    TEST_F(ImportedLayerTableTest, ShininessBecomesTheRoughnessOfItsExponent)
    {
        auto material = older({ { "Shininess", grey("gloss", { 0, 255 }, 2) } });
        Kakshya::MeshAssemblyProperties properties;
        properties.entries.push_back({ .key = "$mat.shininess", .value = std::vector<float> { 30.0F } });
        material.facets.set(properties);

        const auto table = table_of(material);

        ASSERT_NE(table, nullptr);
        const auto held = table->download_image(0, 3);
        ASSERT_TRUE(held.has_value());
        EXPECT_EQ((*held->as_uint8())[0], 255U);
        EXPECT_EQ((*held->as_uint8())[4], 128U);
    }

    TEST_F(ImportedLayerTableTest, ARisingHeightLeansItsNormalsAgainstTheRise)
    {
        const auto table = table_of(older({ { "Height", grey("ramp", { 0, 64, 128, 192, 0, 64, 128, 192 }, 4) } }));

        ASSERT_NE(table, nullptr);
        const auto held = table->download_image(0, 1);
        ASSERT_TRUE(held.has_value());
        const auto& bytes = *held->as_uint8();
        EXPECT_LT(bytes[4], 100U);
        EXPECT_EQ(bytes[5], 128U);
        EXPECT_GT(bytes[12], 160U);
    }

    TEST_F(ImportedLayerTableTest, AColouredHeightMapIsTakenAsNormalsAlready)
    {
        auto image = ImageData::allocate(1, 1, 4, ImageFormat::RGBA8).value();
        *image.as_uint8() = { 128, 128, 255, 255 };

        const auto table = table_of(older({ { "Height",
            MeshAssemblyTexture { .path = "bump", .image = std::make_shared<const ImageData>(std::move(image)) } } }));

        ASSERT_NE(table, nullptr);
        const auto held = table->download_image(0, 1);
        ASSERT_TRUE(held.has_value());
        EXPECT_EQ((*held->as_uint8())[2], 255U);
        EXPECT_EQ((*held->as_uint8())[0], 128U);
    }

    TEST_F(ImportedLayerTableTest, ConvertedMapsOfSeveralMaterialsStayTheirOwn)
    {
        std::vector<MeshAssemblyMaterial> materials;
        for (const uint8_t level : { uint8_t { 0 }, uint8_t { 255 }, uint8_t { 0 }, uint8_t { 255 } }) {
            materials.push_back(older({ { "Shininess", grey("gloss", { level }, 1) } }));
        }

        const auto table = IO::Detail::make_layer_table(materials, model_path());

        ASSERT_NE(table, nullptr);
        for (uint32_t entry = 0; entry < 4; ++entry) {
            const auto held = table->download_image(entry, 3);
            ASSERT_TRUE(held.has_value()) << entry;
            EXPECT_EQ((*held->as_uint8())[0] > 200, entry % 2 == 0) << entry;
        }
    }

    TEST_F(ImportedLayerTableTest, ALightmapAndADispersionTakeTheirPlaces)
    {
        auto material = mapped({ .lightmap = grey("baked", { 9 }, 1) });
        material.facets.set(MeshAssemblySurface { .dispersion = 0.5F });

        const auto table = table_of(material);

        ASSERT_NE(table, nullptr);
        EXPECT_TRUE(table->location(0, 18).has_value());
        EXPECT_EQ(table->get_values(0).at(21).w, 0.5F);
        const auto back = IO::Detail::read_layer_material(*table, 0);
        ASSERT_TRUE(back.has_value());
        EXPECT_EQ(back->facets.get<MeshAssemblySurface>()->dispersion, 0.5F);
        ASSERT_NE(back->facets.get<MeshAssemblyMaps>(), nullptr);
        EXPECT_TRUE(back->facets.get<MeshAssemblyMaps>()->lightmap.has_value());
    }

} // namespace
} // namespace MayaFlux::Test
