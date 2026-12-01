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

}
}
