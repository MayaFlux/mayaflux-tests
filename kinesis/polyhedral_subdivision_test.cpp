#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/polyhedral_support.hpp"

#include "MayaFlux/Kinesis/Polyhedral/Subdivision.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kinesis::subdivide_faces;
    using Kinesis::SubdivisionRules;

    Kakshya::FaceList subdivision_cube()
    {
        const auto cube = Polyhedral::unit_cube();
        return { .sizes = { cube.sizes.begin(), cube.sizes.end() }, .corners = { cube.corners.begin(), cube.corners.end() } };
    }

    glm::vec3 subdivided(const Kinesis::Subdivision& made, size_t vertex)
    {
        const auto cube = Polyhedral::unit_cube();
        const std::vector<glm::vec3> positions(cube.positions.begin(), cube.positions.end());
        return made.vertices.blend<glm::vec3>(positions, vertex);
    }

    TEST(PolyhedralSubdivisionTest, ACubeSplitOnceIsTwentyFourQuadsRoundedAtItsCorners)
    {
        const auto made = subdivide_faces(subdivision_cube(), 8, {}, 1);
        ASSERT_TRUE(made.has_value());

        EXPECT_EQ(made->faces.sizes.size(), 24U);
        EXPECT_EQ(made->vertices.size(), 26U);
        EXPECT_EQ(made->parents.size(), 24U);
        EXPECT_NEAR(subdivided(*made, 0).x, 2.0F / 9.0F, 1e-6F);
        EXPECT_NEAR(subdivided(*made, 0).y, 2.0F / 9.0F, 1e-6F);
        for (size_t v = 0; v < made->vertices.size(); ++v) {
            float total = 0.0F;
            for (uint32_t i = made->vertices.offsets[v]; i < made->vertices.offsets[v + 1]; ++i) {
                total += made->vertices.weights[i];
            }
            EXPECT_NEAR(total, 1.0F, 1e-5F) << v;
        }
    }

    TEST(PolyhedralSubdivisionTest, SharpEdgesKeepTheShape)
    {
        SubdivisionRules rules;
        for (uint32_t a = 0; a < 8; ++a) {
            for (uint32_t b = a + 1; b < 8; ++b) {
                rules.creases.push_back({ a, b, 10.0F });
            }
        }
        const auto made = subdivide_faces(subdivision_cube(), 8, rules, 2);
        ASSERT_TRUE(made.has_value());

        for (size_t v = 0; v < 8; ++v) {
            EXPECT_EQ(subdivided(*made, v), Polyhedral::unit_cube().positions[v]) << v;
        }
        EXPECT_EQ(made->faces.sizes.size(), 96U);
    }

    TEST(PolyhedralSubdivisionTest, AHoleShapesTheSurfaceAndIsLeftOut)
    {
        SubdivisionRules rules;
        rules.holes = { 0 };
        const auto whole = subdivide_faces(subdivision_cube(), 8, {}, 1);
        const auto holed = subdivide_faces(subdivision_cube(), 8, rules, 1);
        ASSERT_TRUE(holed.has_value());

        EXPECT_EQ(holed->faces.sizes.size(), 20U);
        EXPECT_EQ(subdivided(*holed, 0), subdivided(*whole, 0));
    }

    TEST(PolyhedralSubdivisionTest, LoopRefusesAnythingButTriangles)
    {
        SubdivisionRules rules;
        rules.scheme = Kinesis::SubdivisionScheme::Loop;

        EXPECT_FALSE(subdivide_faces(subdivision_cube(), 8, rules, 1).has_value());
        const auto made = subdivide_faces({ .sizes = { 3 }, .corners = { 0, 1, 2 } }, 3, rules, 1);
        ASSERT_TRUE(made.has_value());
        EXPECT_EQ(made->faces.sizes.size(), 4U);
        EXPECT_EQ(made->vertices.size(), 6U);
    }

}
}
