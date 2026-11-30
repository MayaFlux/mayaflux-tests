#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::MeshAssemblyContainer;
    using Kakshya::MeshSkin;

    MeshSkin two_joint_skin(size_t vertices)
    {
        MeshSkin skin;
        skin.inverse_bind = { glm::mat4(1.0F), glm::mat4(1.0F) };
        skin.add_vertices(vertices, { { 0U, 0.5F }, { 1U, 0.5F } });
        return skin;
    }

    TEST(MeshSkinTest, ASkinWhoseArraysAgreeIsValidForItsVertices)
    {
        const auto skin = two_joint_skin(3);

        EXPECT_TRUE(skin.valid());
        EXPECT_TRUE(skin.valid(3));
        EXPECT_EQ(skin.vertex_count(), 3U);
    }

    TEST(MeshSkinTest, ASkinForAnotherNumberOfVerticesIsNotValidForThem)
    {
        EXPECT_FALSE(two_joint_skin(3).valid(4));
    }

    TEST(MeshSkinTest, ArraysThatDisagreeMakeASkinInvalid)
    {
        auto fewer_matrices = two_joint_skin(3);
        fewer_matrices.inverse_bind.pop_back();
        auto fewer_weights = two_joint_skin(3);
        fewer_weights.influence_weights.pop_back();

        EXPECT_FALSE(fewer_matrices.valid());
        EXPECT_FALSE(fewer_weights.valid());
        EXPECT_FALSE(MeshSkin {}.valid());
    }

    TEST(MeshSkinTest, AWeightedEntryMustNameAJointButAnUnweightedOneNeedNot)
    {
        auto names_nothing = two_joint_skin(2);
        names_nothing.influence_joints[1] = 5U;
        auto unused = two_joint_skin(2);
        unused.influence_joints[1] = 9U;
        unused.influence_weights[1] = 0.0F;

        EXPECT_FALSE(names_nothing.valid());
        EXPECT_TRUE(unused.valid());
    }

    TEST(MeshSkinTest, AVertexHoldsAsManyInfluencesAsItIsGiven)
    {
        MeshSkin skin;
        skin.inverse_bind.assign(9, glm::mat4(1.0F));
        std::vector<std::pair<uint32_t, float>> many;
        for (uint32_t joint = 0; joint < 9; ++joint) {
            many.emplace_back(joint, 1.0F / 9.0F);
        }
        skin.add_vertex(many);
        skin.add_vertex({});
        skin.add_vertices(1, { { 2U, 0.0F }, { 3U, 1.0F } });

        EXPECT_TRUE(skin.valid(3));
        EXPECT_EQ(skin.joints_of(0).size(), 9U);
        EXPECT_EQ(skin.joints_of(0)[8], 8U);
        EXPECT_TRUE(skin.joints_of(1).empty());
        ASSERT_EQ(skin.weights_of(2).size(), 1U);
        EXPECT_EQ(skin.joints_of(2)[0], 3U);
        EXPECT_TRUE(skin.joints_of(3).empty());
    }

    TEST(MeshSkinTest, RangesThatDoNotFollowTheInfluencesMakeASkinInvalid)
    {
        auto backwards = two_joint_skin(2);
        backwards.influence_offsets[1] = 5U;
        auto late = two_joint_skin(2);
        late.influence_offsets.front() = 1U;

        EXPECT_FALSE(backwards.valid());
        EXPECT_FALSE(late.valid());
    }

    TEST(MeshSkinTest, ASourceKeepsItsSkinInItsFacetsAndTheContainerFindsIt)
    {
        MeshAssemblyContainer assembly;
        Facets facets;
        facets.set(std::make_shared<const MeshSkin>(two_joint_skin(3)));
        const auto skinned = assembly.add_source({ .geometry = Kakshya::MeshData::empty(), .name = "skinned", .facets = std::move(facets) });
        const auto plain = assembly.add_source({ .geometry = Kakshya::MeshData::empty(), .name = "plain" });

        const auto found = assembly.skin(skinned);

        ASSERT_NE(found, nullptr);
        EXPECT_EQ(found->joint_count(), 2U);
        EXPECT_EQ(assembly.skin(plain), nullptr);
        EXPECT_EQ(assembly.skin(99), nullptr);
    }

    TEST(MeshSkinTest, FacetsMaySetAfterTheRowsExist)
    {
        MeshAssemblyContainer assembly;
        const auto source = assembly.add_source({ .geometry = Kakshya::MeshData::empty(), .name = "late" });
        Facets facets;
        facets.set(std::make_shared<const MeshSkin>(two_joint_skin(1)));

        EXPECT_TRUE(assembly.set_source_facets(source, std::move(facets)));
        EXPECT_FALSE(assembly.set_source_facets(7, Facets {}));
        EXPECT_NE(assembly.skin(source), nullptr);
    }

} // namespace
} // namespace MayaFlux::Test
