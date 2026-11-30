#pragma once

namespace MayaFlux::Test {

    using Rgba = std::array<uint8_t, 4>;

    /** A UASTC block of one colour: its mode code, then the four channels, least significant bit first. */
    inline std::array<uint8_t, 16> solid_uastc_block(const Rgba& color)
    {
        uint64_t bits = 0x17U;
        for (size_t channel = 0; channel < 4; ++channel) {
            bits |= static_cast<uint64_t>(color[channel]) << (5U + 8U * channel);
        }
        std::array<uint8_t, 16> block {};
        std::memcpy(block.data(), &bits, sizeof(bits));
        return block;
    }

    /** A Zstandard frame holding @p bytes uncompressed, which must be fewer than 256. */
    inline std::vector<uint8_t> stored_zstd_frame(const std::vector<uint8_t>& bytes)
    {
        const auto size = static_cast<uint32_t>(bytes.size());
        const uint32_t block = (size << 3U) | 1U;
        std::vector<uint8_t> frame {
            0x28, 0xB5, 0x2F, 0xFD, 0x20, static_cast<uint8_t>(size),
            static_cast<uint8_t>(block), static_cast<uint8_t>(block >> 8U), static_cast<uint8_t>(block >> 16U)
        };
        frame.insert(frame.end(), bytes.begin(), bytes.end());
        return frame;
    }

    /** A KTX2 file of UASTC data whose levels are the given solid colours. */
    inline std::vector<uint8_t> ktx2_file(uint32_t width, uint32_t height, const std::vector<Rgba>& colors,
        bool alpha, bool zstd = false)
    {
        constexpr size_t k_header = 80;
        constexpr size_t k_index = 24;
        constexpr size_t k_descriptor = 44;
        const size_t descriptor_at = k_header + k_index * colors.size();

        std::vector<uint8_t> file(descriptor_at + k_descriptor, 0);
        const auto put = [&file](size_t at, uint64_t value, size_t count) {
            std::memcpy(file.data() + at, &value, count);
        };

        constexpr std::array<uint8_t, 12> identifier {
            0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n'
        };
        std::ranges::copy(identifier, file.begin());
        put(16, 1, 4);
        put(20, width, 4);
        put(24, height, 4);
        put(36, 1, 4);
        put(40, colors.size(), 4);
        put(44, zstd ? 2 : 0, 4);
        put(48, descriptor_at, 4);
        put(52, k_descriptor, 4);

        put(descriptor_at, k_descriptor, 4);
        put(descriptor_at + 8, 2U | (40U << 16U), 4);
        put(descriptor_at + 12, 166U | (1U << 8U) | (1U << 16U), 4);
        put(descriptor_at + 16, 3U | (3U << 8U), 4);
        put(descriptor_at + 20, 16, 4);
        put(descriptor_at + 28, (127U << 16U) | ((alpha ? 3U : 0U) << 24U), 4);
        put(descriptor_at + 40, 0xFFFFFFFFU, 4);

        for (uint32_t level = 0; level < colors.size(); ++level) {
            const size_t columns = (std::max(width >> level, 1U) + 3) / 4;
            const size_t rows = (std::max(height >> level, 1U) + 3) / 4;
            const auto block = solid_uastc_block(colors[level]);
            std::vector<uint8_t> data;
            for (size_t i = 0; i < columns * rows; ++i) {
                data.insert(data.end(), block.begin(), block.end());
            }
            const size_t plain = data.size();
            if (zstd) {
                data = stored_zstd_frame(data);
            }

            file.resize((file.size() + 15) / 16 * 16, 0);
            put(k_header + k_index * level, file.size(), 8);
            put(k_header + k_index * level + 8, data.size(), 8);
            put(k_header + k_index * level + 16, plain, 8);
            file.insert(file.end(), data.begin(), data.end());
        }
        return file;
    }

} // namespace MayaFlux::Test
