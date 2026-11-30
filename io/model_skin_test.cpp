#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/io_roundtrip_support.hpp"
#include "../support/scoped_working_dir.hpp"

#include "MayaFlux/IO/Model/ModelReader.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using RoundTrip::path_in_cwd;

    template <typename T>
    std::string skin_fixture_bytes(const std::vector<T>& values)
    {
        return { reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T) };
    }

    /**
     * One triangle skinned by two joints, joint_b a child of joint_a one unit up. Vertex 0 follows
     * joint_a, vertex 2 follows joint_b and vertex 1 is shared between them equally.
     */
    std::string skinned_triangle_gltf()
    {
        std::string payload = skin_fixture_bytes<float>({ 0, 0, 0, 1, 0, 0, 0, 1, 0 });
        payload += skin_fixture_bytes<uint8_t>({ 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0 });
        payload += skin_fixture_bytes<float>({ 1, 0, 0, 0, 0.5F, 0.5F, 0, 0, 1, 0, 0, 0 });
        payload += skin_fixture_bytes<float>({ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
            1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1 });
        payload += skin_fixture_bytes<uint16_t>({ 0, 1, 2, 0 });

        return R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1]}],)"
               R"("nodes":[{"name":"skin_mesh","mesh":0,"skin":0},)"
               R"({"name":"joint_a","children":[2]},{"name":"joint_b","translation":[0,1,0]}],)"
               R"("skins":[{"joints":[1,2],"inverseBindMatrices":3}],)"
               R"("meshes":[{"name":"tri","primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":4,"mode":4}]}],)"
               R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},)"
               R"({"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"},)"
               R"({"bufferView":2,"componentType":5126,"count":3,"type":"VEC4"},)"
               R"({"bufferView":3,"componentType":5126,"count":2,"type":"MAT4"},)"
               R"({"bufferView":4,"componentType":5123,"count":3,"type":"SCALAR"}],)"
               R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":12},)"
               R"({"buffer":0,"byteOffset":48,"byteLength":48},{"buffer":0,"byteOffset":96,"byteLength":128},)"
               R"({"buffer":0,"byteOffset":224,"byteLength":6}],)"
               R"("buffers":[{"byteLength":232,"uri":"data:application/octet-stream;base64,)"
            + RoundTrip::base64(payload) + R"("}]})";
    }

    /** One triangle whose every vertex follows six of six joints, given in two sets of four. */
    std::string six_joint_triangle_gltf()
    {
        std::string payload = skin_fixture_bytes<float>({ 0, 0, 0, 1, 0, 0, 0, 1, 0 });
        std::vector<uint8_t> first;
        std::vector<uint8_t> second;
        std::vector<float> first_weights;
        std::vector<float> second_weights;
        for (int v = 0; v < 3; ++v) {
            first.insert(first.end(), { 0, 1, 2, 3 });
            second.insert(second.end(), { 4, 5, 0, 0 });
            first_weights.insert(first_weights.end(), { 0.3F, 0.2F, 0.15F, 0.15F });
            second_weights.insert(second_weights.end(), { 0.1F, 0.1F, 0.0F, 0.0F });
        }
        payload += skin_fixture_bytes(first);
        payload += skin_fixture_bytes(second);
        payload += skin_fixture_bytes(first_weights);
        payload += skin_fixture_bytes(second_weights);
        std::vector<float> binds;
        for (int joint = 0; joint < 6; ++joint) {
            binds.insert(binds.end(), { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 });
        }
        payload += skin_fixture_bytes(binds);
        payload += skin_fixture_bytes<uint16_t>({ 0, 1, 2, 0 });

        return R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1,2,3,4,5,6]}],)"
               R"("nodes":[{"name":"skin_mesh","mesh":0,"skin":0},{"name":"j0"},{"name":"j1"},{"name":"j2"},)"
               R"({"name":"j3"},{"name":"j4"},{"name":"j5"}],)"
               R"("skins":[{"joints":[1,2,3,4,5,6],"inverseBindMatrices":5}],)"
               R"("meshes":[{"name":"tri","primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"JOINTS_1":2,)"
               R"("WEIGHTS_0":3,"WEIGHTS_1":4},"indices":6,"mode":4}]}],)"
               R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},)"
               R"({"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"},)"
               R"({"bufferView":2,"componentType":5121,"count":3,"type":"VEC4"},)"
               R"({"bufferView":3,"componentType":5126,"count":3,"type":"VEC4"},)"
               R"({"bufferView":4,"componentType":5126,"count":3,"type":"VEC4"},)"
               R"({"bufferView":5,"componentType":5126,"count":6,"type":"MAT4"},)"
               R"({"bufferView":6,"componentType":5123,"count":3,"type":"SCALAR"}],)"
               R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":12},)"
               R"({"buffer":0,"byteOffset":48,"byteLength":12},{"buffer":0,"byteOffset":60,"byteLength":48},)"
               R"({"buffer":0,"byteOffset":108,"byteLength":48},{"buffer":0,"byteOffset":156,"byteLength":384},)"
               R"({"buffer":0,"byteOffset":540,"byteLength":6}],)"
               R"("buffers":[{"byteLength":548,"uri":"data:application/octet-stream;base64,)"
            + RoundTrip::base64(payload) + R"("}]})";
    }

    class ModelSkinTest : public ::testing::Test {
    protected:
        ScopedWorkingDir m_files;

        std::shared_ptr<Kakshya::MeshAssemblyContainer> open_assembly()
        {
            const auto path = path_in_cwd("skinned.gltf");
            RoundTrip::write_bytes(path, skinned_triangle_gltf());
            if (!m_reader.open(path)) {
                ADD_FAILURE() << m_reader.get_last_error();
                return nullptr;
            }
            return m_reader.create_mesh_assembly();
        }

        IO::ModelReader m_reader;
    };

    TEST_F(ModelSkinTest, ASkinnedMeshKeepsItsSkinInTheFacetsOfItsSource)
    {
        const auto assembly = open_assembly();
        ASSERT_NE(assembly, nullptr);

        const auto skin = assembly->skin(0);

        ASSERT_NE(skin, nullptr);
        EXPECT_EQ(skin->joint_count(), 2U);
        EXPECT_EQ(skin->inverse_bind.size(), 2U);
        EXPECT_TRUE(skin->valid(3));
    }

    TEST_F(ModelSkinTest, TheJointsAreTheRowsOfTheNodesTheSkinNames)
    {
        const auto assembly = open_assembly();
        ASSERT_NE(assembly, nullptr);
        ASSERT_EQ(assembly->get_data().skeletons.size(), 1U);
        const auto& joints = assembly->get_data().skeletons[0];
        ASSERT_EQ(joints.size(), 2U);

        EXPECT_EQ(assembly->placement(joints[0])->name, "joint_a");
        EXPECT_EQ(assembly->placement(joints[1])->name, "joint_b");
    }

    TEST_F(ModelSkinTest, TheInverseBindMatricesAreTheFilesOwn)
    {
        const auto assembly = open_assembly();
        ASSERT_NE(assembly, nullptr);
        const auto skin = assembly->skin(0);
        ASSERT_NE(skin, nullptr);

        EXPECT_EQ(skin->inverse_bind[0], glm::mat4(1.0F));
        EXPECT_FLOAT_EQ(skin->inverse_bind[1][3].y, -1.0F);
    }

    TEST_F(ModelSkinTest, EachVertexHasItsJointsAndWeightsThatSumToOne)
    {
        const auto assembly = open_assembly();
        ASSERT_NE(assembly, nullptr);
        const auto skin = assembly->skin(0);
        ASSERT_NE(skin, nullptr);

        ASSERT_EQ(skin->vertex_count(), 3U);
        EXPECT_EQ(skin->joints_of(0)[0], 0U);
        EXPECT_FLOAT_EQ(skin->weights_of(0)[0], 1.0F);
        ASSERT_EQ(skin->weights_of(1).size(), 2U);
        EXPECT_FLOAT_EQ(skin->weights_of(1)[0] + skin->weights_of(1)[1], 1.0F);
        EXPECT_FLOAT_EQ(skin->weights_of(1)[0], 0.5F);
        EXPECT_EQ(skin->joints_of(2)[0], 1U);
        EXPECT_FLOAT_EQ(skin->weights_of(2)[0], 1.0F);
    }

    TEST_F(ModelSkinTest, AVertexKeepsEveryJointAFileGivesIt)
    {
        const auto path = path_in_cwd("six.gltf");
        RoundTrip::write_bytes(path, six_joint_triangle_gltf());
        ASSERT_TRUE(m_reader.open(path)) << m_reader.get_last_error();
        const auto assembly = m_reader.create_mesh_assembly();
        ASSERT_NE(assembly, nullptr);
        const auto skin = assembly->skin(0);
        ASSERT_NE(skin, nullptr);

        EXPECT_EQ(skin->blend, Kakshya::MeshSkinBlend::Linear);
        ASSERT_TRUE(skin->valid(3));
        for (size_t v = 0; v < 3; ++v) {
            ASSERT_EQ(skin->weights_of(v).size(), 6U) << v;
            float total = 0.0F;
            for (const float weight : skin->weights_of(v)) {
                total += weight;
            }
            EXPECT_NEAR(total, 1.0F, 1e-6F);
            EXPECT_FLOAT_EQ(skin->weights_of(v)[0], 0.3F);
        }
    }

    TEST_F(ModelSkinTest, AMeshWithNoBonesHasNoSkin)
    {
        const auto path = path_in_cwd("plain.gltf");
        RoundTrip::write_bytes(path,
            R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"tri","mesh":0}],)"
            R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"mode":4}]}],)"
            R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],)"
            R"("bufferViews":[{"buffer":0,"byteLength":36}],"buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,)"
                + RoundTrip::base64(skin_fixture_bytes<float>({ 0, 0, 0, 1, 0, 0, 0, 1, 0 })) + R"("}]})");
        ASSERT_TRUE(m_reader.open(path)) << m_reader.get_last_error();

        const auto assembly = m_reader.create_mesh_assembly();

        ASSERT_NE(assembly, nullptr);
        EXPECT_EQ(assembly->skin(0), nullptr);
    }

} // namespace
} // namespace MayaFlux::Test
