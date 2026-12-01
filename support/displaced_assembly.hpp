#pragma once

#include "MayaFlux/Kakshya/NDData/MeshAssemblyData.hpp"
#include "MayaFlux/Kakshya/NDData/MeshSkin.hpp"
#include "MayaFlux/Kakshya/NDData/VertexFormats.hpp"
#include "MayaFlux/Kakshya/Semantic/MeshAssemblyContainer.hpp"

#include <glm/gtc/matrix_transform.hpp>

namespace MayaFlux::Test::Displaced {

constexpr float k_scale = 0.4F;

/** The height the ramp map gives at a coordinate across, as a share of its scale. */
inline float ramp(float u)
{
    return std::clamp(2.0F * u - 0.5F, 0.0F, 1.0F);
}

/** A map of two texels, 0 and 1, read clamped: ramp() across it. */
inline Kakshya::MeshAssemblyDisplacement ramp_displacement(float scale = k_scale)
{
    auto image = Kakshya::ImageData::allocate(2, 1, 1, Kakshya::ImageFormat::R32F).value();
    std::get<std::vector<float>>(image.pixels) = { 0.0F, 1.0F };

    Kakshya::MeshAssemblyDisplacement out { .heights = {}, .scale = scale };
    out.heights.image = std::make_shared<const Kakshya::ImageData>(std::move(image));
    out.heights.wrap_u = Kakshya::MeshAssemblyWrap::Clamp;
    out.heights.wrap_v = Kakshya::MeshAssemblyWrap::Clamp;
    return out;
}

inline Kakshya::MeshVertex corner(float x, float y, float u)
{
    Kakshya::MeshVertex out {};
    out.position = { x, y, 0.0F };
    out.color = glm::vec4(1.0F);
    out.uv = { u, y + 0.5F };
    out.normal = { 0.0F, 0.0F, 1.0F };
    out.tangent = { 1.0F, 0.0F, 0.0F, 1.0F };
    return out;
}

/** A unit quad facing +Z about the origin, u running 0 to 1 across it. */
inline Kakshya::MeshData square(float shift = 0.0F)
{
    const std::vector<Kakshya::MeshVertex> vertices {
        corner(shift - 0.5F, -0.5F, 0.0F), corner(shift + 0.5F, -0.5F, 1.0F),
        corner(shift + 0.5F, 0.5F, 1.0F), corner(shift - 0.5F, 0.5F, 0.0F)
    };
    return Kakshya::MeshData::from_vertices(vertices, Kakshya::FaceList { .sizes = { 4 }, .corners = { 0, 1, 2, 3 } })
        .value();
}

/** Two quads meeting along x = 0, split there into vertices that read 0 on the left and 1 on the right. */
inline Kakshya::MeshData seam()
{
    const std::vector<Kakshya::MeshVertex> vertices {
        corner(-1.0F, -0.5F, 0.0F), corner(0.0F, -0.5F, 0.0F), corner(0.0F, 0.5F, 0.0F), corner(-1.0F, 0.5F, 0.0F),
        corner(0.0F, -0.5F, 1.0F), corner(1.0F, -0.5F, 1.0F), corner(1.0F, 0.5F, 1.0F), corner(0.0F, 0.5F, 1.0F)
    };
    return Kakshya::MeshData::from_vertices(vertices,
        Kakshya::FaceList { .sizes = { 4, 4 }, .corners = { 0, 1, 2, 3, 4, 5, 6, 7 } })
        .value();
}

/**
 * @brief A mesh under a ramp displaced material, shown in @p rows places.
 * @param joint Where a single joint holding every vertex sits, or nullopt for no skin.
 */
inline std::shared_ptr<Kakshya::MeshAssemblyContainer> assembly(
    Kakshya::MeshData mesh,
    float scale = k_scale,
    size_t rows = 1,
    std::optional<glm::mat4> joint = std::nullopt)
{
    auto out = std::make_shared<Kakshya::MeshAssemblyContainer>();
    const uint32_t vertices = mesh.vertex_count();
    Kakshya::MeshAssemblySource source { .geometry = std::move(mesh), .name = "surface" };
    if (joint) {
        Kakshya::MeshSkin skin;
        skin.inverse_bind = { glm::mat4(1.0F) };
        skin.add_vertices(vertices, { { 0U, 1.0F } });
        source.facets.set(std::make_shared<const Kakshya::MeshSkin>(std::move(skin)));
    }
    const auto held = out->add_source(std::move(source));

    Kakshya::MeshAssemblyMaterial material { .name = "ramped", .diffuse_path = {}, .diffuse_embedded = false, .facets = {} };
    material.facets.set(ramp_displacement(scale));
    const auto painted = out->add_material(std::move(material));

    std::optional<uint64_t> skeleton;
    if (joint) {
        const auto bone = out->add_placement({ .name = "joint", .local = *joint });
        skeleton = out->add_skeleton({ bone.value() }).value();
    }
    for (size_t row = 0; row < rows; ++row) {
        (void)out->add_placement({ .name = "row" + std::to_string(row), .source = held,
            .material = painted, .skeleton = skeleton });
    }
    return out;
}

}
