#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/NDData/MeshData.hpp"
#include "MayaFlux/Kakshya/NDData/VertexFormats.hpp"
#include "MayaFlux/Kinesis/GeometryPrimitives.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    TEST(MarchingCubeTest, ASurfaceFacesAwayFromItsInsideByWindingAndByNormal)
    {
        const Kinesis::SpatialField ball { [](const glm::vec3& p) {
            return glm::length(p) - 0.6F;
        } };

        const auto mesh = Kinesis::generate_sdf_mesh(ball, glm::vec3(-1.0F), glm::vec3(1.0F), 16, 16, 16);

        const auto& bytes = std::get<std::vector<uint8_t>>(mesh.vertex_variant);
        const auto& indices = std::get<std::vector<uint32_t>>(mesh.index_variant);
        std::vector<Kakshya::MeshVertex> vertices(bytes.size() / sizeof(Kakshya::MeshVertex));
        std::memcpy(vertices.data(), bytes.data(), vertices.size() * sizeof(Kakshya::MeshVertex));
        ASSERT_GE(indices.size(), 3U);

        size_t counted = 0;
        size_t inward = 0;
        for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            const auto& a = vertices[indices[i]];
            const auto& b = vertices[indices[i + 1]];
            const auto& c = vertices[indices[i + 2]];
            const glm::vec3 face = glm::cross(b.position - a.position, c.position - a.position);
            if (!(glm::length(face) > 1e-6F)) {
                continue;
            }
            ++counted;
            const glm::vec3 centre = a.position + b.position + c.position;
            if (!(glm::dot(face, centre) > 0.0F) || !(glm::dot(a.normal, a.position) > 0.0F)) {
                ++inward;
            }
        }
        ASSERT_GT(counted, 0U);
        EXPECT_EQ(inward, 0U) << "of " << counted << " triangles";
    }

    TEST(MarchingCubeTest, ALoneInsideCornerIsCutOffAtTheMidpointsOfItsThreeEdges)
    {
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 inside(static_cast<float>(corner & 1), static_cast<float>((corner >> 1) & 1), static_cast<float>((corner >> 2) & 1));
            const Kinesis::SpatialField field { [inside](const glm::vec3& p) {
                return glm::distance(p, inside) < 0.25F ? -1.0F : 1.0F;
            } };

            const auto mesh = Kinesis::generate_sdf_mesh(field, glm::vec3(0.0F), glm::vec3(1.0F), 1, 1, 1);

            const auto& bytes = std::get<std::vector<uint8_t>>(mesh.vertex_variant);
            const auto& indices = std::get<std::vector<uint32_t>>(mesh.index_variant);
            std::vector<Kakshya::MeshVertex> vertices(bytes.size() / sizeof(Kakshya::MeshVertex));
            std::memcpy(vertices.data(), bytes.data(), vertices.size() * sizeof(Kakshya::MeshVertex));
            ASSERT_EQ(indices.size(), 3U) << "corner " << corner;

            for (const uint32_t index : indices) {
                ASSERT_LT(index, vertices.size()) << "corner " << corner;
                const glm::vec3& at = vertices[index].position;
                EXPECT_NEAR(glm::distance(at, inside), 0.5F, 1e-5F) << "corner " << corner;
                int shared_axes = 0;
                shared_axes += std::abs(at.x - inside.x) < 1e-6F ? 1 : 0;
                shared_axes += std::abs(at.y - inside.y) < 1e-6F ? 1 : 0;
                shared_axes += std::abs(at.z - inside.z) < 1e-6F ? 1 : 0;
                EXPECT_EQ(shared_axes, 2) << "corner " << corner;
            }
        }
    }

}
}
