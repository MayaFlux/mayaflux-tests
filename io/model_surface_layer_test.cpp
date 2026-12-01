#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/scoped_working_dir.hpp"

#include "MayaFlux/IO/Model/AlembicModelWriter.hpp"
#include "MayaFlux/IO/Model/AssimpModelWriter.hpp"
#include "MayaFlux/IO/Model/ModelReader.hpp"
#include "MayaFlux/IO/Spatial/SpatialReader.hpp"
#include "MayaFlux/Kakshya/NDData/MeshAssemblyData.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::MeshAssemblyMaps;
    using Kakshya::MeshAssemblyMaterial;
    using Kakshya::MeshAssemblySurface;

    using LayerMap = std::optional<Kakshya::MeshAssemblyTexture> MeshAssemblyMaps::*;

    /** The maps of the material layers, each with the image the file written here gives it. */
    const std::array<std::pair<LayerMap, const char*>, 12> k_layer_maps { {
        { &MeshAssemblyMaps::transmission, "transmission.png" },
        { &MeshAssemblyMaps::thickness, "thickness.png" },
        { &MeshAssemblyMaps::specular, "specular.png" },
        { &MeshAssemblyMaps::specular_color, "specular_color.png" },
        { &MeshAssemblyMaps::clearcoat, "clearcoat.png" },
        { &MeshAssemblyMaps::clearcoat_roughness, "clearcoat_roughness.png" },
        { &MeshAssemblyMaps::clearcoat_normal, "clearcoat_normal.png" },
        { &MeshAssemblyMaps::sheen_color, "sheen_color.png" },
        { &MeshAssemblyMaps::sheen_roughness, "sheen_roughness.png" },
        { &MeshAssemblyMaps::anisotropy, "anisotropy.png" },
        { &MeshAssemblyMaps::iridescence, "iridescence.png" },
        { &MeshAssemblyMaps::iridescence_thickness, "iridescence_thickness.png" },
    } };

    constexpr const char* k_layered_material = R"("extensions":{
        "KHR_materials_ior":{"ior":1.75},
        "KHR_materials_transmission":{"transmissionFactor":0.875,"transmissionTexture":{"index":0}},
        "KHR_materials_volume":{"thicknessFactor":0.5,"thicknessTexture":{"index":1},
            "attenuationDistance":2.0,"attenuationColor":[0.25,0.5,0.75]},
        "KHR_materials_specular":{"specularFactor":0.25,"specularTexture":{"index":2},
            "specularColorFactor":[0.875,0.75,0.625],"specularColorTexture":{"index":3}},
        "KHR_materials_clearcoat":{"clearcoatFactor":0.625,"clearcoatTexture":{"index":4},
            "clearcoatRoughnessFactor":0.125,"clearcoatRoughnessTexture":{"index":5},
            "clearcoatNormalTexture":{"index":6,"scale":0.375}},
        "KHR_materials_sheen":{"sheenColorFactor":[0.125,0.25,0.375],"sheenColorTexture":{"index":7},
            "sheenRoughnessFactor":0.75,"sheenRoughnessTexture":{"index":8}},
        "KHR_materials_anisotropy":{"anisotropyStrength":0.5,"anisotropyRotation":1.25,
            "anisotropyTexture":{"index":9}},
        "KHR_materials_dispersion":{"dispersion":0.375},
        "KHR_materials_iridescence":{"iridescenceFactor":0.8125,"iridescenceTexture":{"index":10},
            "iridescenceIor":1.5625,"iridescenceThicknessMinimum":200.0,
            "iridescenceThicknessMaximum":600.0,"iridescenceThicknessTexture":{"index":11}}})";

    /** The JSON of a triangle with one material, given as the members of its object. */
    std::string layered_document(const std::string& material, const std::string& buffer)
    {
        std::string textures;
        std::string images;
        for (size_t i = 0; i < k_layer_maps.size(); ++i) {
            const char* comma = i == 0 ? "" : ",";
            textures += std::format(R"({}{{"source":{}}})", comma, i);
            images += std::format(R"({}{{"uri":"{}"}})", comma, k_layer_maps[i].second);
        }
        std::string used;
        for (const char* name : { "ior", "transmission", "volume", "specular", "clearcoat", "sheen",
                 "anisotropy", "iridescence", "dispersion" }) {
            used += std::format(R"({}"KHR_materials_{}")", used.empty() ? "" : ",", name);
        }
        return R"({"asset":{"version":"2.0"},"extensionsUsed":[)" + used + "],"
            + R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
            + R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],)"
            + R"("materials":[{)" + material + R"(}],)"
            + R"("textures":[)" + textures + R"(],"images":[)" + images + "],"
            + R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",)"
            + R"("min":[0,0,0],"max":[0,0,0]}],)"
            + R"("bufferViews":[{"buffer":0,"byteLength":36}],)"
            + R"("buffers":[{"byteLength":36)" + buffer + "}]}";
    }

    const std::string k_inline_buffer = R"(,"uri":"data:application/octet-stream;base64,)" + std::string(48, 'A') + "\"";

    /** The factors every route keeps. */
    void expect_factors(const MeshAssemblySurface& surface)
    {
        EXPECT_EQ(surface.ior, 1.75F);
        EXPECT_EQ(surface.transmission, 0.875F);
        EXPECT_EQ(surface.thickness, 0.5F);
        EXPECT_EQ(surface.attenuation_distance, 2.0F);
        EXPECT_EQ(surface.attenuation_color, glm::vec3(0.25F, 0.5F, 0.75F));
        EXPECT_EQ(surface.specular_color, glm::vec3(0.875F, 0.75F, 0.625F));
        EXPECT_EQ(surface.clearcoat, 0.625F);
        EXPECT_EQ(surface.clearcoat_roughness, 0.125F);
        EXPECT_EQ(surface.clearcoat_normal_scale, 0.375F);
        EXPECT_EQ(surface.sheen_color, glm::vec3(0.125F, 0.25F, 0.375F));
        EXPECT_EQ(surface.sheen_roughness, 0.75F);
        EXPECT_EQ(surface.anisotropy, 0.5F);
        EXPECT_EQ(surface.anisotropy_rotation, 1.25F);
    }

    void expect_film(const MeshAssemblySurface& surface)
    {
        EXPECT_EQ(surface.iridescence, 0.8125F);
        EXPECT_EQ(surface.iridescence_ior, 1.5625F);
        EXPECT_EQ(surface.iridescence_thickness_min, 200.0F);
        EXPECT_EQ(surface.iridescence_thickness_max, 600.0F);
        EXPECT_EQ(surface.dispersion, 0.375F);
    }

    class SurfaceLayerFileTest : public ::testing::Test {
    protected:
        std::shared_ptr<Kakshya::MeshAssemblyContainer> assembly_of(const std::string& name)
        {
            IO::ModelReader reader;
            if (!reader.open((std::filesystem::current_path() / name).string())) {
                ADD_FAILURE() << reader.get_last_error();
                return nullptr;
            }
            return reader.create_mesh_assembly();
        }

        std::shared_ptr<Kakshya::MeshAssemblyContainer> layered_gltf()
        {
            cwd.write("layers.gltf", layered_document(k_layered_material, k_inline_buffer));
            return assembly_of("layers.gltf");
        }

        ScopedWorkingDir cwd;
    };

    TEST_F(SurfaceLayerFileTest, AGltfMaterialStatesEveryLayerAndItsMaps)
    {
        const auto assembly = layered_gltf();
        ASSERT_NE(assembly, nullptr);
        const auto& material = assembly->get_data().materials.at(0);

        const auto* surface = material.facets.get<MeshAssemblySurface>();
        const auto* maps = material.facets.get<MeshAssemblyMaps>();

        ASSERT_TRUE(surface && maps);
        expect_factors(*surface);
        expect_film(*surface);
        EXPECT_EQ(surface->specular, 0.25F);
        for (const auto& [map, file] : k_layer_maps) {
            ASSERT_TRUE((maps->*map).has_value()) << file;
            EXPECT_EQ((maps->*map)->path, file);
        }
        EXPECT_TRUE(maps->others.empty());
    }

    TEST_F(SurfaceLayerFileTest, AMaterialWhoseOnlyMapBelongsToALayerKeepsIt)
    {
        cwd.write("layers.gltf",
            layered_document(R"("extensions":{"KHR_materials_transmission":)"
                             R"({"transmissionFactor":1.0,"transmissionTexture":{"index":0}}})",
                k_inline_buffer));

        const auto assembly = assembly_of("layers.gltf");

        ASSERT_NE(assembly, nullptr);
        const auto* maps = assembly->get_data().materials.at(0).facets.get<MeshAssemblyMaps>();
        ASSERT_NE(maps, nullptr);
        ASSERT_TRUE(maps->transmission.has_value());
        EXPECT_EQ(maps->transmission->path, "transmission.png");
    }

    TEST_F(SurfaceLayerFileTest, ABinaryGltfStatesItsThinFilm)
    {
        std::string json = layered_document(k_layered_material, "");
        json.resize((json.size() + 3) / 4 * 4, ' ');
        std::string file;
        const auto word = [&file](uint32_t value) {
            file.append(reinterpret_cast<const char*>(&value), sizeof(value));
        };
        word(0x46546C67U);
        word(2U);
        word(static_cast<uint32_t>(12 + 8 + json.size() + 8 + 36));
        word(static_cast<uint32_t>(json.size()));
        word(0x4E4F534AU);
        file += json;
        word(36U);
        word(0x004E4942U);
        file += std::string(36, '\0');
        cwd.write("layers.glb", file);

        const auto assembly = assembly_of("layers.glb");

        ASSERT_NE(assembly, nullptr);
        const auto& material = assembly->get_data().materials.at(0);
        const auto* surface = material.facets.get<MeshAssemblySurface>();
        const auto* maps = material.facets.get<MeshAssemblyMaps>();
        ASSERT_TRUE(surface && maps && maps->iridescence_thickness);
        expect_film(*surface);
        EXPECT_EQ(maps->iridescence_thickness->path, "iridescence_thickness.png");
    }

    class WrittenSurfaceLayerTest
        : public SurfaceLayerFileTest,
          public ::testing::WithParamInterface<const char*> { };

    TEST_P(WrittenSurfaceLayerTest, AWrittenGltfKeepsEveryLayerAndItsMaps)
    {
        const std::shared_ptr<const Kakshya::MeshAssemblyContainer> assembly = layered_gltf();
        ASSERT_NE(assembly, nullptr);
        IO::AssimpModelWriter writer;
        ASSERT_TRUE(writer.write((std::filesystem::current_path() / GetParam()).string(), assembly))
            << writer.get_last_error();

        const auto read = assembly_of(GetParam());

        ASSERT_NE(read, nullptr);
        const auto& material = read->get_data().materials.at(0);
        const auto* surface = material.facets.get<MeshAssemblySurface>();
        const auto* maps = material.facets.get<MeshAssemblyMaps>();
        ASSERT_TRUE(surface && maps);
        expect_factors(*surface);
        expect_film(*surface);
        EXPECT_EQ(surface->specular, 0.25F);
        for (const auto& [map, file] : k_layer_maps) {
            EXPECT_TRUE((maps->*map).has_value()) << file;
        }
    }

    TEST_P(WrittenSurfaceLayerTest, ThinFilmMapsCarriedAsPixelsKeepThemWithTheirSamplingAndTransform)
    {
        const std::shared_ptr<Kakshya::MeshAssemblyContainer> assembly = layered_gltf();
        ASSERT_NE(assembly, nullptr);
        auto material = assembly->get_data().materials.at(0);
        auto pixels = Kakshya::ImageData::allocate(2, 1, 4, Kakshya::ImageFormat::RGBA8).value();
        *pixels.as_uint8() = { 10, 20, 30, 255, 40, 50, 60, 255 };
        auto maps = *material.facets.get<MeshAssemblyMaps>();
        maps.iridescence = Kakshya::MeshAssemblyTexture { .path = "film",
            .image = std::make_shared<const Kakshya::ImageData>(std::move(pixels)),
            .wrap_u = Kakshya::MeshAssemblyWrap::Clamp,
            .wrap_v = Kakshya::MeshAssemblyWrap::Mirror,
            .transform = Kakshya::MeshAssemblyUvTransform {
                .linear = glm::mat2(0.0F, 2.0F, -3.0F, 0.0F), .offset = { 0.25F, 0.5F } } };
        material.facets.set(maps);
        auto changed = std::make_shared<Kakshya::MeshAssemblyContainer>();
        const auto shape = changed->add_source({ .geometry = *assembly->mesh(0), .name = "triangle" });
        const auto stated = changed->add_material(std::move(material));
        ASSERT_TRUE(changed->add_placement({ .name = "triangle", .source = shape, .material = stated }).has_value());
        IO::AssimpModelWriter writer;
        ASSERT_TRUE(writer.write((std::filesystem::current_path() / GetParam()).string(), changed))
            << writer.get_last_error();

        const auto read = assembly_of(GetParam());

        ASSERT_NE(read, nullptr);
        const auto* kept = read->get_data().materials.at(0).facets.get<MeshAssemblyMaps>();
        ASSERT_TRUE(kept && kept->iridescence);
        const auto& film = *kept->iridescence;
        ASSERT_NE(film.image, nullptr);
        ASSERT_NE(film.image->as_uint8(), nullptr);
        EXPECT_EQ(film.image->width, 2U);
        EXPECT_EQ((*film.image->as_uint8())[4], 40U);
        EXPECT_EQ(film.wrap_u, Kakshya::MeshAssemblyWrap::Clamp);
        EXPECT_EQ(film.wrap_v, Kakshya::MeshAssemblyWrap::Mirror);
        ASSERT_TRUE(film.transform.has_value());
        for (int column = 0; column < 2; ++column) {
            EXPECT_NEAR(film.transform->linear[column].x, column == 0 ? 0.0F : -3.0F, 1e-5F);
            EXPECT_NEAR(film.transform->linear[column].y, column == 0 ? 2.0F : 0.0F, 1e-5F);
        }
        EXPECT_NEAR(film.transform->offset.y, 0.5F, 1e-5F);
    }

    INSTANTIATE_TEST_SUITE_P(Files, WrittenSurfaceLayerTest, ::testing::Values("again.gltf", "again.glb"));

    TEST_F(SurfaceLayerFileTest, AnAlembicArchiveKeepsEveryLayerAndItsMaps)
    {
        const std::shared_ptr<const Kakshya::MeshAssemblyContainer> assembly = layered_gltf();
        ASSERT_NE(assembly, nullptr);
        const auto path = (std::filesystem::current_path() / "layers.abc").string();
        IO::AlembicModelWriter writer;
        ASSERT_TRUE(writer.write(path, assembly)) << writer.get_last_error();
        IO::SpatialReader reader;
        ASSERT_TRUE(reader.open(path)) << reader.get_last_error();

        const auto read = reader.create_mesh_assembly();

        ASSERT_NE(read, nullptr);
        const auto& material = read->get_data().materials.at(0);
        const auto* surface = material.facets.get<MeshAssemblySurface>();
        const auto* maps = material.facets.get<MeshAssemblyMaps>();
        ASSERT_TRUE(surface && maps);
        expect_factors(*surface);
        expect_film(*surface);
        EXPECT_EQ(surface->specular, 0.25F);
        for (const auto& [map, file] : k_layer_maps) {
            ASSERT_TRUE((maps->*map).has_value()) << file;
            EXPECT_EQ((maps->*map)->path, file);
        }
    }

} // namespace
} // namespace MayaFlux::Test
