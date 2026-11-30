#pragma once

namespace MayaFlux::Test {

/** @brief A BC1 block of one opaque RGB565 colour. */
inline std::array<uint8_t, 8> solid_bc1_block(uint16_t color)
{
    const auto low = static_cast<uint8_t>(color);
    const auto high = static_cast<uint8_t>(color >> 8U);
    return { low, high, low, high, 0, 0, 0, 0 };
}

/**
 * @brief A DDS file of 4x4 blocks with a legacy four character code.
 *
 * Every block of a level repeats that level's entry of @p blocks, and the file
 * states as many levels as there are entries.
 */
inline std::vector<uint8_t> dds_file(uint32_t width, uint32_t height, std::string_view code,
    const std::vector<std::vector<uint8_t>>& blocks)
{
    std::vector<uint8_t> file(128, 0);
    const auto put = [&file](size_t at, uint32_t value) {
        std::memcpy(file.data() + at, &value, sizeof(value));
    };
    std::memcpy(file.data(), "DDS ", 4);
    put(4, 124);
    put(8, 0x000A1007U);
    put(12, height);
    put(16, width);
    put(28, static_cast<uint32_t>(blocks.size()));
    put(76, 32);
    put(80, 0x4U);
    std::memcpy(file.data() + 84, code.data(), 4);

    for (uint32_t level = 0; level < blocks.size(); ++level) {
        const size_t columns = (std::max(width >> level, 1U) + 3) / 4;
        const size_t rows = (std::max(height >> level, 1U) + 3) / 4;
        for (size_t block = 0; block < columns * rows; ++block) {
            file.insert(file.end(), blocks[level].begin(), blocks[level].end());
        }
    }
    return file;
}

/** @brief A BC1 DDS file whose levels are the given solid RGB565 colours. */
inline std::vector<uint8_t> bc1_file(uint32_t width, uint32_t height, const std::vector<uint16_t>& colors)
{
    std::vector<std::vector<uint8_t>> blocks;
    for (const uint16_t color : colors) {
        const auto block = solid_bc1_block(color);
        blocks.emplace_back(block.begin(), block.end());
    }
    return dds_file(width, height, "DXT1", blocks);
}

} // namespace MayaFlux::Test
