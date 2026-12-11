#pragma once

#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"

/**
 * @file pose_test_support.hpp
 * @brief People written out by hand for tests, and read back from the frames the library holds them in.
 */

namespace MayaFlux::Test::People {

struct Joint {
    glm::vec2 position {};
    float confidence {};
    bool visible {};
};

struct Pose {
    uint32_t id {};
    Kinesis::AABB2D box {};
    std::vector<Joint> joints = std::vector<Joint>(Kinesis::Vision::joint_count);
};

inline Kakshya::SpatialData person_of(const Pose& pose)
{
    std::vector<glm::vec3> points;
    std::vector<uint32_t> visible;
    for (const auto& joint : pose.joints) {
        points.emplace_back(joint.position, joint.confidence);
        visible.push_back(joint.visible ? 1U : 0U);
    }
    auto data = Kinesis::Vision::person_data(points, 0.0F);
    data.attributes.front().values = std::move(visible);
    Kinesis::Vision::set_person(data, pose.id, pose.box);
    return data;
}

inline std::vector<Kakshya::SpatialData> people_of(const std::vector<Pose>& poses)
{
    std::vector<Kakshya::SpatialData> out;
    for (const auto& pose : poses) {
        out.push_back(person_of(pose));
    }
    return out;
}

inline Pose pose_of(const Kakshya::SpatialData& person)
{
    const auto visible = Kinesis::Vision::vision_values<uint32_t>(person, "visible");
    const auto id = Kinesis::Vision::vision_values<uint32_t>(person, "id");
    const auto box = Kinesis::Vision::vision_values<glm::vec4>(person, "box");
    Pose pose { .id = id.empty() ? 0U : id.front() };
    if (!box.empty()) {
        pose.box = { .min = { box.front().x, box.front().y }, .max = { box.front().z, box.front().w } };
    }
    pose.joints.resize(person.vertices.size());
    for (size_t i = 0; i < pose.joints.size(); ++i) {
        pose.joints[i] = {
            .position = glm::vec2(person.vertices[i].position),
            .confidence = person.vertices[i].scalar,
            .visible = i < visible.size() && visible[i] != 0U,
        };
    }
    return pose;
}

inline std::vector<Pose> poses_in(const std::vector<Kakshya::SpatialData>& people)
{
    std::vector<Pose> out;
    for (const auto& person : people) {
        out.push_back(pose_of(person));
    }
    return out;
}

inline std::vector<Pose> poses_in(const std::shared_ptr<Kakshya::MeshAssemblyContainer>& assembly)
{
    std::vector<Pose> out;
    for (const auto& person : Kinesis::Vision::vision_poses(assembly)) {
        out.push_back(pose_of(*person));
    }
    return out;
}

} // namespace MayaFlux::Test::People
