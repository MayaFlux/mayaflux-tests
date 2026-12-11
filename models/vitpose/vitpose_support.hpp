#pragma once

#include <fstream>

#include "MayaFlux/IO/Tensor/SafetensorsFormat.hpp"
#include "MayaFlux/Kinesis/Vision/VisionContext.hpp"

namespace MayaFlux::Test::VitPose {

namespace fs = std::filesystem;

inline const fs::path k_weights = "data/tensors/vitpose_plus_small/vitpose_plus_small.safetensors";
inline const fs::path k_wholebody_head = "data/tensors/vitpose_plus_small_wholebody/vitpose_plus_small_wholebody.pth";
inline const fs::path k_fixtures = "tests/models/vitpose";

constexpr uint32_t k_frame_w = 640;
constexpr uint32_t k_frame_h = 480;
constexpr uint32_t k_in_w = 192;
constexpr uint32_t k_in_h = 256;
constexpr size_t k_crop_floats = 3ULL * k_in_w * k_in_h;
constexpr size_t k_map_floats = 17ULL * 64 * 48;
constexpr size_t k_sample_step = 97;
constexpr size_t k_boxes = 2;

/** The boxes of generate_reference.py: x, y, width, height normalised. The second leaves the frame. */
inline constexpr std::array<std::array<double, 4>, k_boxes> k_box_values { {
    { 0.20, 0.10, 0.35, 0.80 },
    { 0.55, 0.20, 0.50, 0.70 },
} };

inline Kinesis::AABB2D box(size_t index)
{
    const auto& v = k_box_values[index];
    return { .min = { static_cast<float>(v[0]), static_cast<float>(v[1]) }, .max = { static_cast<float>(v[0]) + static_cast<float>(v[2]), static_cast<float>(v[1]) + static_cast<float>(v[3]) } };
}

inline bool vitpose_present()
{
    return fs::exists(k_weights);
}

inline const std::optional<Kakshya::TensorSet>& weights()
{
    static const auto set = [] {
        std::optional<Kakshya::TensorSet> out;
        IO::SafetensorsReader reader;
        if (vitpose_present() && reader.open(k_weights.string())) {
            out = reader.read_tensors();
        }
        return out;
    }();
    return set;
}

inline std::vector<float> vitpose_fixture(const std::string& name)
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

struct Capsule {
    int64_t ax, ay, bx, by, radius;
    std::array<int64_t, 3> colour;
};

inline constexpr std::array<int64_t, 3> k_skin { 224, 172, 136 };
inline constexpr std::array<int64_t, 3> k_shirt { 40, 70, 170 };
inline constexpr std::array<int64_t, 3> k_trousers { 40, 40, 48 };
inline constexpr std::array<int64_t, 3> k_dark { 20, 20, 20 };

/** The two figures of generate_reference.py, drawn in this order. */
inline constexpr std::array<Capsule, 19> k_figures { {
    { 240, 140, 240, 250, 34, k_shirt },
    { 206, 145, 170, 215, 12, k_shirt },
    { 274, 145, 310, 215, 12, k_shirt },
    { 170, 215, 160, 285, 10, k_skin },
    { 310, 215, 320, 285, 10, k_skin },
    { 222, 262, 205, 410, 16, k_trousers },
    { 258, 262, 275, 410, 16, k_trousers },
    { 240, 100, 240, 100, 26, k_skin },
    { 231, 95, 231, 95, 3, k_dark },
    { 249, 95, 249, 95, 3, k_dark },
    { 240, 105, 240, 108, 2, k_dark },
    { 600, 178, 600, 275, 30, k_shirt },
    { 574, 185, 530, 130, 11, k_skin },
    { 626, 185, 670, 130, 11, k_skin },
    { 586, 288, 570, 420, 15, k_trousers },
    { 614, 288, 640, 420, 15, k_trousers },
    { 600, 140, 600, 140, 24, k_skin },
    { 592, 136, 592, 136, 3, k_dark },
    { 608, 136, 608, 136, 3, k_dark },
} };

/** The frame of generate_reference.py as red, green and blue planes of values in [0, 1]. */
inline const std::vector<double>& frame_planes()
{
    static const auto planes = [] {
        std::vector<double> out(3ULL * k_frame_w * k_frame_h);
        for (int64_t y = 0; y < k_frame_h; ++y) {
            for (int64_t x = 0; x < k_frame_w; ++x) {
                const uint64_t ix = static_cast<uint64_t>(x + 1024) / 16;
                const uint64_t iy = static_cast<uint64_t>(y + 1024) / 16;
                std::array<int64_t, 3> colour {};
                for (uint64_t c = 0; c < 3; ++c) {
                    uint64_t h = ((ix * 73856093U) ^ (iy * 19349663U) ^ (c * 83492791U)) & 0xffffffffU;
                    h = ((h ^ (h >> 13U)) * 1274126177U) & 0xffffffffU;
                    colour[c] = 90 + static_cast<int64_t>(h >> 24U) * 60 / 255;
                }
                for (const auto& shape : k_figures) {
                    const int64_t dx = shape.bx - shape.ax;
                    const int64_t dy = shape.by - shape.ay;
                    const int64_t length = dx * dx + dy * dy;
                    const int64_t t = (x - shape.ax) * dx + (y - shape.ay) * dy;
                    const int64_t from_a = (x - shape.ax) * (x - shape.ax) + (y - shape.ay) * (y - shape.ay);
                    const int64_t from_b = (x - shape.bx) * (x - shape.bx) + (y - shape.by) * (y - shape.by);
                    const int64_t r2 = shape.radius * shape.radius;
                    const bool inside = t <= 0 ? from_a <= r2
                        : t >= length          ? from_b <= r2
                                               : from_a * length - t * t <= r2 * length;
                    if (inside) {
                        colour = shape.colour;
                    }
                }
                for (size_t c = 0; c < 3; ++c) {
                    out[(c * k_frame_h + static_cast<size_t>(y)) * k_frame_w + static_cast<size_t>(x)] = static_cast<double>(colour[c]) / 255.0;
                }
            }
        }
        return out;
    }();
    return planes;
}

/** The frame as row major RGBA values. */
inline std::vector<float> frame_rgba()
{
    const auto& planes = frame_planes();
    const size_t pixels = static_cast<size_t>(k_frame_w) * k_frame_h;
    std::vector<float> out(pixels * 4, 1.0F);
    for (size_t i = 0; i < pixels; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            out[i * 4 + c] = static_cast<float>(planes[c * pixels + i]);
        }
    }
    return out;
}

/** The network's input for one box, the crop of generate_reference.py. */
inline std::vector<float> crop_planes(size_t index)
{
    constexpr std::array<double, 3> mean { 0.485, 0.456, 0.406 };
    constexpr std::array<double, 3> deviation { 0.229, 0.224, 0.225 };
    const auto& v = k_box_values[index];
    const auto& planes = frame_planes();

    double w = v[2] * k_frame_w;
    double h = v[3] * k_frame_h;
    const double cx = v[0] * k_frame_w + w * 0.5;
    const double cy = v[1] * k_frame_h + h * 0.5;
    constexpr double aspect = static_cast<double>(k_in_w) / k_in_h;
    if (w > aspect * h) {
        h = w / aspect;
    } else {
        w = h * aspect;
    }
    w *= 1.25;
    h *= 1.25;

    std::vector<float> out(k_crop_floats);
    for (uint32_t py = 0; py < k_in_h; ++py) {
        for (uint32_t px = 0; px < k_in_w; ++px) {
            const double sx = cx - w * 0.5 + px * (w / (k_in_w - 1));
            const double sy = cy - h * 0.5 + py * (h / (k_in_h - 1));
            const bool inside = sx >= 0 && sx <= k_frame_w - 1 && sy >= 0 && sy <= k_frame_h - 1;
            const auto x0 = static_cast<size_t>(std::clamp(std::floor(sx), 0.0, k_frame_w - 1.0));
            const auto y0 = static_cast<size_t>(std::clamp(std::floor(sy), 0.0, k_frame_h - 1.0));
            const size_t x1 = std::min<size_t>(x0 + 1, k_frame_w - 1);
            const size_t y1 = std::min<size_t>(y0 + 1, k_frame_h - 1);
            const double tx = sx - std::floor(sx);
            const double ty = sy - std::floor(sy);
            for (size_t c = 0; c < 3; ++c) {
                const double* plane = planes.data() + c * static_cast<size_t>(k_frame_w) * k_frame_h;
                const double top = plane[y0 * k_frame_w + x0] * (1 - tx) + plane[y0 * k_frame_w + x1] * tx;
                const double bottom = plane[y1 * k_frame_w + x0] * (1 - tx) + plane[y1 * k_frame_w + x1] * tx;
                const double value = inside ? top * (1 - ty) + bottom * ty : 0.0;
                out[(c * k_in_h + py) * k_in_w + px] = static_cast<float>((value - mean[c]) / deviation[c]);
            }
        }
    }
    return out;
}

} // namespace MayaFlux::Test::VitPose
