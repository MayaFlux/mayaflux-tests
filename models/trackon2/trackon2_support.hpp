#pragma once

#include <filesystem>
#include <fstream>

#include "MayaFlux/IO/Tensor/SafetensorsFormat.hpp"
#include "MayaFlux/IO/Tensor/TorchFormat.hpp"
#include "MayaFlux/Kinesis/Vision/OpticalFlow.hpp"

namespace MayaFlux::Test::TrackOn {

namespace fs = std::filesystem;

inline const fs::path k_backbone = "data/tensors/dinov2_vits14/dinov2_vits14.safetensors";
inline const fs::path k_checkpoint = "data/tensors/trackon2_dinov2/trackon2_dinov2_checkpoint.pt";
inline const fs::path k_fixtures = "tests/models/trackon2";

constexpr uint32_t k_frames = 5;
constexpr uint32_t k_points = 7;
constexpr uint32_t k_early = 6;
constexpr uint32_t k_late_frame = 2;
constexpr uint32_t k_hidden_frame = 3;
constexpr uint32_t k_feature_step = 997;
constexpr float k_width = 512.0F;
constexpr float k_height = 384.0F;

inline const std::array<glm::vec2, k_points> k_pixels { {
    { 131.0F, 99.0F },
    { 258.0F, 190.0F },
    { 377.0F, 131.0F },
    { 163.0F, 290.0F },
    { 340.0F, 270.0F },
    { 420.0F, 215.0F },
    { 230.0F, 120.0F },
} };

inline bool trackon_present()
{
    return fs::exists(k_backbone) && fs::exists(k_checkpoint);
}

template <typename Reader>
std::optional<Kakshya::TensorSet> read_set(const fs::path& path)
{
    Reader reader;
    if (!fs::exists(path) || !reader.open(path.string())) {
        return std::nullopt;
    }
    return reader.read_tensors();
}

inline const std::optional<Kakshya::TensorSet>& backbone()
{
    static const auto weights = read_set<IO::SafetensorsReader>(k_backbone);
    return weights;
}

inline const std::optional<Kakshya::TensorSet>& checkpoint()
{
    static const auto weights = read_set<IO::TorchCheckpointReader>(k_checkpoint);
    return weights;
}

inline std::vector<float> trackon_fixture(const std::string& name)
{
    std::ifstream file(k_fixtures / name, std::ios::binary | std::ios::ate);
    if (!file) {
        return {};
    }
    std::vector<float> out(static_cast<size_t>(file.tellg()) / sizeof(float));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    return out;
}

/** The clip of generate_reference.py: blocks moving by (7, 4) a frame, the first point hidden in frame 3. */
inline std::array<float, 3> clip_pixel(uint32_t t, uint32_t x, uint32_t y)
{
    const uint64_t ix = (static_cast<int64_t>(x) - 7 * static_cast<int64_t>(t) + 1024) / 16;
    const uint64_t iy = (static_cast<int64_t>(y) - 4 * static_cast<int64_t>(t) + 1024) / 16;
    std::array<float, 3> out {};
    const float cx = k_pixels[0].x + 7.0F * static_cast<float>(t);
    const float cy = k_pixels[0].y + 4.0F * static_cast<float>(t);
    const bool hidden = t == k_hidden_frame
        && std::abs(static_cast<float>(x) - cx) < 40.0F && std::abs(static_cast<float>(y) - cy) < 40.0F;
    for (uint64_t c = 0; c < 3; ++c) {
        uint64_t h = ((ix * 73856093U) ^ (iy * 19349663U) ^ (c * 83492791U)) & 0xffffffffU;
        h = ((h ^ (h >> 13U)) * 1274126177U) & 0xffffffffU;
        out[c] = hidden ? 0.5F : static_cast<float>(h >> 24U) / 255.0F;
    }
    return out;
}

inline std::vector<float> clip_planes(uint32_t t)
{
    constexpr std::array<float, 3> mean { 0.485F, 0.456F, 0.406F };
    constexpr std::array<float, 3> deviation { 0.229F, 0.224F, 0.225F };
    const auto width = static_cast<uint32_t>(k_width);
    const auto height = static_cast<uint32_t>(k_height);
    std::vector<float> planes(3ULL * width * height);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const auto rgb = clip_pixel(t, x, y);
            for (size_t c = 0; c < 3; ++c) {
                planes[(c * height + y) * width + x] = (rgb[c] - mean[c]) / deviation[c];
            }
        }
    }
    return planes;
}

inline std::vector<glm::vec2> normalised_points(size_t first, size_t count)
{
    std::vector<glm::vec2> out;
    for (size_t i = first; i < first + count; ++i) {
        out.emplace_back(k_pixels[i].x / k_width, k_pixels[i].y / k_height);
    }
    return out;
}

/** Positions within a quarter pixel and visibility within 0.05 of the torch reading of one frame. */
inline void expect_frame(const std::vector<Kinesis::Vision::TrackResult>& tracks, const std::vector<float>& reference, uint32_t frame)
{
    const size_t joined = frame < k_late_frame ? k_early : k_points;
    ASSERT_EQ(tracks.size(), joined) << "frame " << frame;
    for (size_t n = 0; n < joined; ++n) {
        const float* want = reference.data() + (static_cast<size_t>(frame) * k_points + n) * 3;
        EXPECT_NEAR(tracks[n].position.x * k_width, want[0] * k_width, 0.25F) << "frame " << frame << " point " << n;
        EXPECT_NEAR(tracks[n].position.y * k_height, want[1] * k_height, 0.25F) << "frame " << frame << " point " << n;
        EXPECT_NEAR(1.0F - tracks[n].error, want[2], 0.05F) << "frame " << frame << " point " << n;
        EXPECT_EQ(tracks[n].id, n + 1);
    }
}

} // namespace MayaFlux::Test::TrackOn
