#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/scoped_working_dir.hpp"

#include "MayaFlux/IO/Image/EXRWriter.hpp"
#include "MayaFlux/IO/Model/AssimpModelWriter.hpp"
#include "MayaFlux/IO/Model/ModelReader.hpp"
#include "MayaFlux/Kakshya/NDData/MeshAssemblyData.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"

#include <glm/gtc/matrix_transform.hpp>

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::MeshAssemblyMaterial;
    using Kakshya::MeshAssemblySurface;
    using Kakshya::MeshAssemblyUvTransform;

    /** What a file states of a texture's placement: scale, turn and offset. */
    struct StatedPlace {
        glm::vec2 offset;
        float turn;
        glm::vec2 scale;
    };

    const std::array<StatedPlace, 6> k_places { {
        { { 0.0F, 0.0F }, 0.0F, { 1.0F, 1.0F } },
        { { 0.1F, 0.2F }, 0.0F, { 1.0F, 1.0F } },
        { { 0.1F, 0.2F }, 0.0F, { 2.5F, 3.0F } },
        { { 0.1F, 0.2F }, 0.5F, { 1.0F, 1.0F } },
        { { 0.1F, 0.2F }, 0.5F, { 2.0F, 3.0F } },
        { { 0.0F, 1.0F }, -1.2F, { 0.5F, -1.0F } },
    } };

    /** Column major, as the KHR_texture_transform specification writes it. */
    glm::mat2 turn_of(float radians)
    {
        return { std::cos(radians), std::sin(radians), -std::sin(radians), std::cos(radians) };
    }

    class SurfaceShadingFileTest : public ::testing::Test {
    protected:
        /** The materials a model file gives, empty when it does not read. */
        std::vector<MeshAssemblyMaterial> materials_of(const std::string& name)
        {
            IO::ModelReader reader;
            if (!reader.open((std::filesystem::current_path() / name).string())) {
                ADD_FAILURE() << reader.get_last_error();
                return {};
            }
            const auto assembly = reader.create_mesh_assembly();
            return assembly ? assembly->get_data().materials : std::vector<MeshAssemblyMaterial> {};
        }

        /** A triangle of one glTF material, given as the members of its JSON object. */
        void write_gltf(const std::string& material)
        {
            cwd.write("surface.gltf",
                R"({"asset":{"version":"2.0"},)"
                R"("extensionsUsed":["KHR_texture_transform","KHR_materials_unlit"],)"
                R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],)"
                R"("materials":[{)" + material + R"(}],)"
                R"("textures":[{"source":0}],"images":[{"uri":"surface.png"}],)"
                R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",)"
                R"("min":[0,0,0],"max":[0,0,0]}],)"
                R"("bufferViews":[{"buffer":0,"byteLength":36}],)"
                R"("buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,)"
                    + std::string(48, 'A') + R"("}]})");
        }

        ScopedWorkingDir cwd;
    };

    class GltfPlacementTest
        : public SurfaceShadingFileTest,
          public ::testing::WithParamInterface<StatedPlace> { };

    TEST_P(GltfPlacementTest, ATransformScalesThenTurnsThenOffsets)
    {
        const auto [offset, turn, scale] = GetParam();
        write_gltf(std::format(
            R"("pbrMetallicRoughness":{{"baseColorTexture":{{"index":0,"extensions":{{)"
            R"("KHR_texture_transform":{{"offset":[{},{}],"rotation":{},"scale":[{},{}]}}}}}}}})",
            offset.x, offset.y, turn, scale.x, scale.y));

        const auto materials = materials_of("surface.gltf");

        ASSERT_EQ(materials.size(), 1U);
        const auto* maps = materials[0].facets.get<Kakshya::MeshAssemblyMaps>();
        ASSERT_TRUE(maps && maps->base_color && maps->base_color->transform);
        const auto& read = *maps->base_color->transform;
        for (const glm::vec2 uv : { glm::vec2(0.0F), glm::vec2(1.0F, 0.0F), glm::vec2(0.25F, 0.75F) }) {
            const glm::vec2 stated = turn_of(turn) * (scale * uv) + offset;
            const glm::vec2 got = read.linear * uv + read.offset;
            EXPECT_NEAR(got.x, stated.x, 1e-4F);
            EXPECT_NEAR(got.y, stated.y, 1e-4F);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Places, GltfPlacementTest, ::testing::ValuesIn(k_places));

    /** A triangle in ASCII FBX whose diffuse texture has a translation, turn in degrees and scale. */
    std::string fbx_with_placement(const StatedPlace& place)
    {
        return std::format(R"(; FBX 7.4.0 project file
FBXHeaderExtension:  {{
	FBXVersion: 7400
}}
Objects:  {{
	Geometry: 100, "Geometry::g", "Mesh" {{
		Vertices: *9 {{
			a: 0,0,0,1,0,0,0,1,0
		}}
		PolygonVertexIndex: *3 {{
			a: 0,1,-3
		}}
		LayerElementMaterial: 0 {{
			Version: 101
			MappingInformationType: "AllSame"
			ReferenceInformationType: "IndexToDirect"
			Materials: *1 {{
				a: 0
			}}
		}}
		Layer: 0 {{
			Version: 100
			LayerElement:  {{
				Type: "LayerElementMaterial"
				TypedIndex: 0
			}}
		}}
	}}
	Model: 200, "Model::m", "Mesh" {{
		Version: 232
	}}
	Material: 300, "Material::mat", "" {{
		ShadingModel: "lambert"
	}}
	Texture: 400, "Texture::tex", "" {{
		Type: "TextureVideoClip"
		Version: 202
		Properties70:  {{
			P: "Translation", "Vector", "", "A",{},{},0
			P: "Rotation", "Vector", "", "A",0,0,{}
			P: "Scaling", "Vector", "", "A",{},{},1
		}}
		FileName: "surface.png"
		RelativeFilename: "surface.png"
	}}
}}
Connections:  {{
	C: "OO",200,0
	C: "OO",100,200
	C: "OO",300,200
	C: "OP",400,300, "DiffuseColor"
}}
)",
            place.offset.x, place.offset.y, glm::degrees(place.turn), place.scale.x, place.scale.y);
    }

    class FbxPlacementTest
        : public SurfaceShadingFileTest,
          public ::testing::WithParamInterface<StatedPlace> { };

    /**
     * FBX places the texture over coordinates whose v runs up, so the point sampled at a
     * stored coordinate must come back to it when placed as the file states.
     */
    TEST_P(FbxPlacementTest, SamplingUndoesWhereTheFilePlacesTheTexture)
    {
        const auto place = GetParam();
        cwd.write("surface.fbx", fbx_with_placement(place));

        const auto materials = materials_of("surface.fbx");

        ASSERT_FALSE(materials.empty());
        const auto* maps = materials[0].facets.get<Kakshya::MeshAssemblyMaps>();
        ASSERT_TRUE(maps && maps->base_color && maps->base_color->transform);
        const auto& read = *maps->base_color->transform;
        const auto upward = [](glm::vec2 stored) { return glm::vec2(stored.x, 1.0F - stored.y); };
        for (const glm::vec2 uv : { glm::vec2(0.0F), glm::vec2(1.0F, 0.0F), glm::vec2(0.25F, 0.75F) }) {
            const glm::vec2 sampled = upward(read.linear * uv + read.offset);
            const glm::vec2 placed = turn_of(place.turn) * (place.scale * sampled) + place.offset;
            EXPECT_NEAR(placed.x, upward(uv).x, 1e-4F);
            EXPECT_NEAR(placed.y, upward(uv).y, 1e-4F);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Places, FbxPlacementTest, ::testing::ValuesIn(k_places));

    class FbxPlacementRoundTripTest
        : public SurfaceShadingFileTest,
          public ::testing::WithParamInterface<StatedPlace> { };

    TEST_P(FbxPlacementRoundTripTest, AWrittenTransformReadsBack)
    {
        cwd.write("surface.fbx", fbx_with_placement(GetParam()));
        IO::ModelReader reader;
        ASSERT_TRUE(reader.open((std::filesystem::current_path() / "surface.fbx").string()))
            << reader.get_last_error();
        const std::shared_ptr<const Kakshya::MeshAssemblyContainer> assembly = reader.create_mesh_assembly();
        ASSERT_NE(assembly, nullptr);
        IO::AssimpModelWriter writer;
        ASSERT_TRUE(writer.write((std::filesystem::current_path() / "again.fbx").string(), assembly))
            << writer.get_last_error();

        const auto materials = materials_of("again.fbx");

        ASSERT_FALSE(materials.empty());
        const auto* before = assembly->get_data().materials[0].facets.get<Kakshya::MeshAssemblyMaps>();
        const auto* after = materials[0].facets.get<Kakshya::MeshAssemblyMaps>();
        ASSERT_TRUE(before && before->base_color && before->base_color->transform);
        ASSERT_TRUE(after && after->base_color && after->base_color->transform);
        for (const glm::vec2 uv : { glm::vec2(0.0F), glm::vec2(1.0F, 0.0F), glm::vec2(0.25F, 0.75F) }) {
            const auto& held = *before->base_color->transform;
            const auto& got = *after->base_color->transform;
            const glm::vec2 expected = held.linear * uv + held.offset;
            const glm::vec2 actual = got.linear * uv + got.offset;
            EXPECT_NEAR(actual.x, expected.x, 1e-3F);
            EXPECT_NEAR(actual.y, expected.y, 1e-3F);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Places, FbxPlacementRoundTripTest, ::testing::ValuesIn(k_places));

    TEST_F(SurfaceShadingFileTest, AGltfMaterialStatesNormalScaleOcclusionStrengthAndUnlit)
    {
        write_gltf(R"("extensions":{"KHR_materials_unlit":{}},)"
                   R"("normalTexture":{"index":0,"scale":0.25},)"
                   R"("occlusionTexture":{"index":0,"strength":0.75})");

        const auto materials = materials_of("surface.gltf");

        ASSERT_EQ(materials.size(), 1U);
        const auto* surface = materials[0].facets.get<MeshAssemblySurface>();
        ASSERT_NE(surface, nullptr);
        EXPECT_EQ(surface->normal_scale, 0.25F);
        EXPECT_EQ(surface->occlusion_strength, 0.75F);
        EXPECT_TRUE(surface->unlit);
    }

    TEST_F(SurfaceShadingFileTest, AGltfMaterialThatStatesNoneKeepsTheDefaults)
    {
        write_gltf(R"("normalTexture":{"index":0},"occlusionTexture":{"index":0})");

        const auto materials = materials_of("surface.gltf");

        ASSERT_EQ(materials.size(), 1U);
        const auto* surface = materials[0].facets.get<MeshAssemblySurface>();
        ASSERT_NE(surface, nullptr);
        EXPECT_EQ(surface->normal_scale, 1.0F);
        EXPECT_EQ(surface->occlusion_strength, 1.0F);
        EXPECT_FALSE(surface->unlit);
    }

    TEST_F(SurfaceShadingFileTest, AnObjStatesABumpMultiplierAndAConstantIllumination)
    {
        cwd.write("surface.mtl",
            "newmtl flat\nillum 0\nKd 0 1 0\nnorm -bm 0.4 surface.png\n"
            "newmtl shaded\nillum 2\nKd 0 1 0\n");
        cwd.write("surface.obj",
            "mtllib surface.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "usemtl flat\nf 1 2 3\nusemtl shaded\nf 1 2 3\n");

        const auto materials = materials_of("surface.obj");

        ASSERT_EQ(materials.size(), 2U);
        for (const auto& material : materials) {
            const auto* surface = material.facets.get<MeshAssemblySurface>();
            ASSERT_NE(surface, nullptr) << material.name;
            EXPECT_EQ(surface->unlit, material.name == "flat") << material.name;
            EXPECT_EQ(surface->normal_scale, material.name == "flat" ? 0.4F : 1.0F) << material.name;
        }
    }

    TEST_F(SurfaceShadingFileTest, AnObjDisplacementMapIsReadAsHeights)
    {
        IO::EXRWriter writer;
        const std::vector<float> texels { 0.25F, 0.0F, 0.0F, 1.0F, 1.5F, 0.0F, 0.0F, 1.0F };
        auto image = Kakshya::ImageData::allocate(2, 1, 4, Kakshya::ImageFormat::RGBA32F).value();
        std::get<std::vector<float>>(image.pixels) = texels;
        ASSERT_TRUE(writer.write((std::filesystem::current_path() / "height.exr").string(), image, {}))
            << writer.get_last_error();
        cwd.write("moved.mtl", "newmtl raised\nKd 1 1 1\ndisp height.exr\n");
        cwd.write("moved.obj",
            "mtllib moved.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n"
            "usemtl raised\nf 1/1 2/2 3/3\n");

        const auto materials = materials_of("moved.obj");

        ASSERT_EQ(materials.size(), 1U);
        const auto* read = materials[0].facets.get<Kakshya::MeshAssemblyDisplacement>();
        ASSERT_NE(read, nullptr);
        EXPECT_EQ(read->scale, 1.0F);
        ASSERT_NE(read->heights.image, nullptr);
        EXPECT_EQ(read->heights.image->channels, 1U);
        const auto* heights = read->heights.image->as_float();
        ASSERT_NE(heights, nullptr);
        EXPECT_EQ(*heights, (std::vector<float> { 0.25F, 1.5F }));
    }

    class WrittenShadingTest
        : public SurfaceShadingFileTest,
          public ::testing::WithParamInterface<std::pair<const char*, bool>> { };

    TEST_P(WrittenShadingTest, TheSurfaceDecidesWhatAGltfStates)
    {
        const auto [name, unlit] = GetParam();
        write_gltf(unlit
                ? R"("normalTexture":{"index":0},"occlusionTexture":{"index":0})"
                : R"("extensions":{"KHR_materials_unlit":{}},)"
                  R"("normalTexture":{"index":0},"occlusionTexture":{"index":0})");
        IO::ModelReader reader;
        ASSERT_TRUE(reader.open((std::filesystem::current_path() / "surface.gltf").string()))
            << reader.get_last_error();
        const auto assembly = reader.create_mesh_assembly();
        ASSERT_NE(assembly, nullptr);
        auto material = assembly->get_data().materials.at(0);
        auto surface = *material.facets.get<MeshAssemblySurface>();
        surface.normal_scale = 0.5F;
        surface.occlusion_strength = 0.25F;
        surface.unlit = unlit;
        material.facets.set(surface);
        auto written = std::make_shared<Kakshya::MeshAssemblyContainer>();
        auto source = assembly->get_data().sources.at(0);
        const auto held = written->add_source(std::move(source));
        const auto painted = written->add_material(std::move(material));
        ASSERT_TRUE(written->add_placement({ .name = "tri", .source = held, .material = painted }));
        IO::AssimpModelWriter writer;
        ASSERT_TRUE(writer.write((std::filesystem::current_path() / name).string(),
            std::shared_ptr<const Kakshya::MeshAssemblyContainer>(written)))
            << writer.get_last_error();

        const auto materials = materials_of(name);

        ASSERT_FALSE(materials.empty());
        const auto* read = materials[0].facets.get<MeshAssemblySurface>();
        ASSERT_NE(read, nullptr);
        EXPECT_EQ(read->normal_scale, 0.5F);
        EXPECT_EQ(read->occlusion_strength, 0.25F);
        EXPECT_EQ(read->unlit, unlit);
    }

    INSTANTIATE_TEST_SUITE_P(Files, WrittenShadingTest,
        ::testing::Values(std::pair { "again.glb", true }, std::pair { "again.glb", false },
            std::pair { "again.gltf", true }, std::pair { "again.gltf", false }));

} // namespace
} // namespace MayaFlux::Test
