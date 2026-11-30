#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../support/scoped_working_dir.hpp"
#include "../support/vulkan_test_support.hpp"

#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/IO/Image/ImageReader.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::ImageFormat;
    using Rgba = std::array<uint8_t, 4>;

    /** A UASTC block of one colour: its mode code, then the four channels, least significant bit first. */
    std::array<uint8_t, 16> solid_uastc_block(const Rgba& color)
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
    std::vector<uint8_t> stored_zstd_frame(const std::vector<uint8_t>& bytes)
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
    std::vector<uint8_t> ktx2_file(uint32_t width, uint32_t height, const std::vector<Rgba>& colors,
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

    std::optional<IO::ImageData> read_ktx2(const std::vector<uint8_t>& file,
        const IO::ImageDecodeOptions& options = IO::ImageDecodeOptions { 0 })
    {
        return IO::ImageReader::load_from_memory(file.data(), file.size(), options);
    }

    std::vector<uint8_t> repeated(const std::vector<uint8_t>& pixel, size_t count)
    {
        std::vector<uint8_t> out;
        for (size_t i = 0; i < count; ++i) {
            out.insert(out.end(), pixel.begin(), pixel.end());
        }
        return out;
    }

    class Ktx2SupercompressionTest : public ::testing::TestWithParam<bool> { };

    TEST_P(Ktx2SupercompressionTest, AnOpaqueImageDecodesToThreeChannels)
    {
        const auto image = read_ktx2(ktx2_file(8, 8, { { 200, 100, 50, 255 } }, false, GetParam()));

        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->width, 8U);
        EXPECT_EQ(image->height, 8U);
        EXPECT_EQ(image->format, ImageFormat::RGB8);
        ASSERT_NE(image->as_uint8(), nullptr);
        EXPECT_EQ(*image->as_uint8(), repeated({ 200, 100, 50 }, 64));
    }

    TEST_P(Ktx2SupercompressionTest, KeptBlocksAreBc7WithEveryLevel)
    {
        IO::ImageDecodeOptions options;
        options.keep_blocks = true;
        const auto image = read_ktx2(
            ktx2_file(8, 8, std::vector<Rgba>(4, { 10, 20, 30, 255 }), false, GetParam()), options);

        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->format, ImageFormat::BC7);
        EXPECT_EQ(image->mip_levels, 4U);
        EXPECT_EQ(image->byte_size(), 112U);
        EXPECT_TRUE(image->is_consistent());
    }

    INSTANTIATE_TEST_SUITE_P(Schemes, Ktx2SupercompressionTest, ::testing::Bool(),
        [](const ::testing::TestParamInfo<bool>& info) { return info.param ? "Zstandard" : "Plain"; });

    TEST(Ktx2Test, AlphaIsKept)
    {
        const auto image = read_ktx2(ktx2_file(4, 4, { { 1, 2, 3, 128 } }, true));
        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->format, ImageFormat::RGBA8);
        ASSERT_NE(image->as_uint8(), nullptr);
        EXPECT_EQ(*image->as_uint8(), repeated({ 1, 2, 3, 128 }, 16));
    }

    TEST(Ktx2Test, AnSrgbRequestNamesTheSrgbBlocks)
    {
        IO::ImageDecodeOptions options;
        options.keep_blocks = true;
        options.encoding = IO::ColorEncoding::Srgb;
        const auto image = read_ktx2(ktx2_file(4, 4, { { 9, 9, 9, 255 } }, false), options);
        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->format, ImageFormat::BC7_SRGB);
    }

    TEST(Ktx2Test, DamagedFilesAreRejected)
    {
        const auto whole = ktx2_file(4, 4, { { 9, 9, 9, 255 } }, false);

        auto truncated = whole;
        truncated.resize(truncated.size() - 1);
        EXPECT_FALSE(read_ktx2(truncated));

        auto header_only = whole;
        header_only.resize(40);
        EXPECT_FALSE(read_ktx2(header_only));

        auto raw_format = whole;
        raw_format[12] = 37;
        EXPECT_FALSE(read_ktx2(raw_format));
    }

    class Ktx2DeviceTest : public VulkanDeviceTest {
    protected:
        void SetUp() override
        {
            VulkanDeviceTest::SetUp();
            if (IsSkipped())
                return;
            auto borrowed = std::shared_ptr<Core::VulkanBackend>(&backend(), [](Core::VulkanBackend*) { });
            loom().shutdown();
            ASSERT_TRUE(loom().initialize(borrowed));
            if (!loom().supports_block_compression()) {
                GTEST_SKIP() << "the device samples no BC formats";
            }
        }

        void TearDown() override
        {
            loom().shutdown();
            VulkanDeviceTest::TearDown();
        }

        static Portal::Graphics::TextureLoom& loom() { return Portal::Graphics::get_texture_manager(); }
    };

    TEST_F(Ktx2DeviceTest, ALoadedTextureIsBc7AndHoldsItsColour)
    {
        ScopedWorkingDir files;
        const auto file = ktx2_file(8, 8, std::vector<Rgba>(4, { 200, 100, 50, 255 }), false);
        const auto path = std::filesystem::absolute("solid.ktx2");
        std::ofstream(path, std::ios::binary).write(
            reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));

        const auto texture = IO::ImageReader::load_texture(path.string());
        ASSERT_NE(texture, nullptr);
        EXPECT_EQ(texture->get_format(), vk::Format::eBc7UnormBlock);
        EXPECT_EQ(texture->get_mip_levels(), 4U);

        const auto pixels = loom().download_image(texture);
        ASSERT_TRUE(pixels.has_value());
        ASSERT_NE(pixels->as_uint8(), nullptr);
        EXPECT_NEAR((*pixels->as_uint8())[0], 200, 2);
        EXPECT_NEAR((*pixels->as_uint8())[1], 100, 2);
        EXPECT_NEAR((*pixels->as_uint8())[2], 50, 2);
    }

} // namespace
} // namespace MayaFlux::Test
