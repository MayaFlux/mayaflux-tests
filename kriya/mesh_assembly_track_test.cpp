#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/scoped_working_dir.hpp"

#include "MayaFlux/IO/Model/AssimpModelWriter.hpp"
#include "MayaFlux/IO/Model/GltfMotion.hpp"
#include "MayaFlux/IO/Model/ModelReader.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyMotionFrames.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::MeshAssemblyContainer;
    using Kakshya::MeshAssemblyMotionFrames;
    using Kakshya::MeshAssemblySurface;
    using Kakshya::MeshAssemblyTrack;
    using Value = Kakshya::MeshAssemblyValue;

    /** A triangle with a material, a lamp, a camera and an empty row holding another triangle. */
    struct TrackedScene {
        std::shared_ptr<MeshAssemblyContainer> assembly = std::make_shared<MeshAssemblyContainer>();
        size_t material {};
        size_t lamp {};
        size_t lens {};
        uint64_t holder {};
        uint64_t held {};

        TrackedScene()
        {
            const auto shape = Kakshya::MeshData::from_positions(
                std::vector<glm::vec3> { { 0.0F, 0.0F, 0.0F }, { 1.0F, 0.0F, 0.0F }, { 0.0F, 1.0F, 0.0F } },
                std::vector<uint32_t> { 0, 1, 2 })
                                   .value();
            Kakshya::MeshAssemblyMaterial paint { .name = "paint", .diffuse_path = {} };
            paint.facets.set(MeshAssemblySurface {});
            material = assembly->add_material(std::move(paint));
            const auto tri = assembly->add_source({ .geometry = shape, .name = "tri" });
            lamp = assembly->add_source({ .geometry = Kakshya::MeshAssemblyLight {}, .name = "lamp" });
            lens = assembly->add_source({ .geometry = Kakshya::MeshAssemblyLens {}, .name = "eye" });
            std::ignore = assembly->add_placement({ .name = "tri", .source = tri, .material = material });
            std::ignore = assembly->add_placement({ .name = "lamp", .source = lamp });
            std::ignore = assembly->add_placement({ .name = "eye", .source = lens });
            holder = assembly->add_placement({ .name = "holder" }).value();
            held = assembly->add_placement({ .name = "held", .parent = holder, .source = tri, .material = material }).value();
        }

        /** A track running from @p from at 0 seconds to @p to at 1. */
        static MeshAssemblyTrack track(Value value, uint64_t index, const glm::vec4& from, const glm::vec4& to,
            Kinesis::KeyInterpolation mode = Kinesis::KeyInterpolation::Linear)
        {
            auto keys = Kinesis::TimedValues<glm::vec4>::create(
                { .times = Kinesis::TimeSampling::acyclic({ 0.0, 1.0 }).value(),
                    .values = { from, to },
                    .default_mode = mode });
            return { .value = value, .index = index, .map = 0, .keys = std::move(keys).value() };
        }

        [[nodiscard]] bool key_all() const
        {
            Kakshya::MeshAssemblyMotion all { .name = "all", .channels = {} };
            all.tracks = {
                track(Value::BaseColor, material, glm::vec4(1.0F), glm::vec4(0.0F, 0.0F, 0.0F, 1.0F)),
                track(Value::LightColor, lamp, glm::vec4(1.0F), glm::vec4(3.0F, 3.0F, 3.0F, 0.0F)),
                track(Value::LensNear, lens, glm::vec4(1.0F), glm::vec4(3.0F)),
                track(Value::NodeVisible, holder, glm::vec4(1.0F), glm::vec4(0.0F), Kinesis::KeyInterpolation::Step),
            };
            return assembly->add_motion(std::move(all)).has_value();
        }
    };

    TEST(MeshAssemblyTrackTest, MorphWeightsKeyedThroughPointersReachEveryTarget)
    {
        const ScopedWorkingDir scratch;
        auto assembly = std::make_shared<MeshAssemblyContainer>();
        Kakshya::MeshAssemblySource source {
            .geometry = Kakshya::MeshData::from_positions(
                std::vector<glm::vec3> { { 0.0F, 0.0F, 0.0F }, { 1.0F, 0.0F, 0.0F }, { 0.0F, 1.0F, 0.0F } },
                std::vector<uint32_t> { 0, 1, 2 })
                            .value(),
            .name = "face"
        };
        std::vector<Kakshya::MeshVertex> shape(3);
        for (auto& vertex : shape) {
            vertex.weight = 0.25F;
        }
        source.facets.set(Kakshya::MeshMorphTargets { { "smile", shape }, { "frown", shape } });
        const auto held = assembly->add_source(std::move(source));
        const auto row = assembly->add_placement({ .name = "head", .source = held }).value();

        const std::array<float, 4> numbers { 0.0F, 1.0F, 0.0F, 1.0F };
        std::ofstream("weights.bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(numbers.data()), sizeof(numbers));
        std::ofstream("weights.gltf") << R"({
            "asset": { "version": "2.0" },
            "buffers": [ { "uri": "weights.bin", "byteLength": 16 } ],
            "bufferViews": [ { "buffer": 0, "byteOffset": 0, "byteLength": 8 },
                             { "buffer": 0, "byteOffset": 8, "byteLength": 8 } ],
            "accessors": [ { "bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR" },
                           { "bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR" } ],
            "nodes": [ { "name": "head", "mesh": 0 } ],
            "animations": [ { "name": "talk",
                "samplers": [ { "input": 0, "output": 1 } ],
                "channels": [ { "sampler": 0, "target": { "path": "pointer", "extensions": {
                    "KHR_animation_pointer": { "pointer": "/meshes/0/weights/1" } } } } ] } ]
        })";

        std::vector<Kakshya::MeshAssemblyMotion> motions;
        std::ignore = IO::Detail::read_gltf_motions("weights.gltf", *assembly, {}, { { "head", { row } } }, motions);

        ASSERT_EQ(motions.size(), 1U);
        ASSERT_EQ(motions[0].weights.size(), 1U);
        const auto& targets = motions[0].weights[0].targets;
        ASSERT_EQ(targets.size(), 2U);
        EXPECT_FLOAT_EQ(targets[0].sample(0.5).value(), 0.25F);
        EXPECT_FLOAT_EQ(targets[1].sample(0.5).value(), 0.5F);
    }

    TEST(MeshAssemblyTrackTest, ATrackOfSomethingThatDoesNotExistIsRefused)
    {
        const TrackedScene scene;
        Kakshya::MeshAssemblyMotion wrong { .name = "wrong", .channels = {} };
        wrong.tracks = { TrackedScene::track(Value::LensNear, scene.lamp, glm::vec4(1.0F), glm::vec4(2.0F)) };

        EXPECT_FALSE(scene.assembly->add_motion(std::move(wrong)).has_value());
    }

    TEST(MeshAssemblyTrackTest, AFrameHoldsEveryKeyedValueAtItsTime)
    {
        const TrackedScene scene;
        ASSERT_TRUE(scene.key_all());

        const auto frames = MeshAssemblyMotionFrames::create(scene.assembly, 0);
        ASSERT_NE(frames, nullptr);
        const auto middle = frames->sample(0.5);

        ASSERT_EQ(middle->materials.size(), 1U);
        EXPECT_NEAR(middle->materials[0].second.facets.get<MeshAssemblySurface>()->base_color.r, 0.5F, 1e-5F);
        ASSERT_EQ(middle->lights.size(), 1U);
        EXPECT_EQ(middle->lights[0].first, 1U);
        EXPECT_NEAR(middle->lights[0].second.color.r, 2.0F, 1e-5F);
        ASSERT_EQ(middle->lenses.size(), 1U);
        EXPECT_NEAR(middle->lenses[0].second.near, 2.0, 1e-5);
        EXPECT_EQ(middle->hidden, (std::vector<uint8_t> { 0, 0, 0, 0, 0 }));
        EXPECT_EQ(frames->sample(1.0)->hidden, (std::vector<uint8_t> { 0, 0, 0, 1, 1 }));
    }

    TEST(MeshAssemblyTrackTest, WhatOnlyAnotherMotionKeysIsAtRest)
    {
        const TrackedScene scene;
        ASSERT_TRUE(scene.key_all());
        Kakshya::MeshAssemblyMotion other { .name = "other", .channels = {} };
        other.tracks = { TrackedScene::track(Value::Roughness, scene.material, glm::vec4(0.2F), glm::vec4(0.4F)) };
        ASSERT_TRUE(scene.assembly->add_motion(std::move(other)).has_value());

        const auto frame = MeshAssemblyMotionFrames::create(scene.assembly, 1)->sample(1.0);

        ASSERT_EQ(frame->materials.size(), 1U);
        const auto* surface = frame->materials[0].second.facets.get<MeshAssemblySurface>();
        EXPECT_EQ(surface->base_color, glm::vec4(1.0F));
        EXPECT_NEAR(surface->roughness, 0.4F, 1e-5F);
        ASSERT_EQ(frame->lenses.size(), 1U);
        EXPECT_NEAR(frame->lenses[0].second.near, 0.1, 1e-6);
    }

    TEST(MeshAssemblyTrackTest, AUvTrackChangesOnlyItsPartOfTheTransform)
    {
        const TrackedScene scene;
        Kakshya::MeshAssemblyMaterial mapped { .name = "mapped", .diffuse_path = {} };
        Kakshya::MeshAssemblyMaps maps;
        maps.base_color = Kakshya::MeshAssemblyTexture {};
        maps.base_color->transform = Kakshya::MeshAssemblyUvTransform {
            .linear = glm::mat2(2.0F, 0.0F, 0.0F, 3.0F), .offset = { 0.25F, 0.5F } };
        mapped.facets.set(std::move(maps));
        const auto index = scene.assembly->add_material(std::move(mapped));
        Kakshya::MeshAssemblyMotion turning { .name = "turning", .channels = {} };
        turning.tracks = { TrackedScene::track(Value::UvRotation, index, glm::vec4(0.0F), glm::vec4(1.0F)) };
        ASSERT_TRUE(scene.assembly->add_motion(std::move(turning)).has_value());

        const auto frame = MeshAssemblyMotionFrames::create(scene.assembly, 0)->sample(0.5);

        ASSERT_EQ(frame->materials.size(), 1U);
        const auto& placed = frame->materials[0].second.facets.get<Kakshya::MeshAssemblyMaps>()->base_color->transform;
        ASSERT_TRUE(placed.has_value());
        EXPECT_NEAR(std::atan2(placed->linear[0].y, placed->linear[0].x), 0.5F, 1e-5F);
        EXPECT_NEAR(glm::length(placed->linear[0]), 2.0F, 1e-5F);
        EXPECT_NEAR(glm::length(placed->linear[1]), 3.0F, 1e-5F);
        EXPECT_EQ(placed->offset, glm::vec2(0.25F, 0.5F));
    }

    TEST(MeshAssemblyTrackTest, TracksWrittenToABinaryGltfAreReadBack)
    {
        ScopedWorkingDir cwd;
        const TrackedScene scene;
        ASSERT_TRUE(scene.key_all());
        const auto path = (std::filesystem::current_path() / "tracked.glb").string();
        IO::AssimpModelWriter writer;
        ASSERT_TRUE(writer.write(path, std::shared_ptr<const MeshAssemblyContainer>(scene.assembly)))
            << writer.get_last_error();

        IO::ModelReader reader;
        ASSERT_TRUE(reader.open(path)) << reader.get_last_error();
        const auto read = reader.create_mesh_assembly();

        ASSERT_NE(read, nullptr);
        ASSERT_EQ(read->get_data().motions.size(), 1U);
        std::set<Value> found;
        for (const auto& track : read->get_data().motions[0].tracks) {
            found.insert(track.value);
        }
        EXPECT_EQ(found, (std::set<Value> { Value::BaseColor, Value::LightColor, Value::LensNear, Value::NodeVisible }));
        const auto frame = MeshAssemblyMotionFrames::create(read, 0)->sample(0.5);
        ASSERT_EQ(frame->lights.size(), 1U);
        EXPECT_NEAR(frame->lights[0].second.color.r, 2.0F, 1e-4F);
    }

}
}
