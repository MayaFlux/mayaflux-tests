#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../support/dds_support.hpp"
#include "../support/scoped_working_dir.hpp"
#include "../support/vulkan_test_support.hpp"

#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/IO/Image/ImageReader.hpp"
#include "MayaFlux/Kakshya/Utils/PixelStorage.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::ImageFormat;

    constexpr uint16_t k_dds_red = 0xF800;
    constexpr uint16_t k_dds_green = 0x07E0;
    constexpr uint16_t k_dds_blue = 0x001F;

    std::optional<IO::ImageData> read_dds(const std::vector<uint8_t>& file, bool keep_blocks,
        IO::ColorEncoding encoding = IO::ColorEncoding::Linear)
    {
        IO::ImageDecodeOptions options;
        options.keep_blocks = keep_blocks;
        options.encoding = encoding;
        return IO::ImageReader::load_from_memory(file.data(), file.size(), options);
    }

    TEST(DdsBlockTest, KeptBlocksHoldEveryLevelUntouched)
    {
        const auto file = bc1_file(8, 8, { k_dds_red, k_dds_green, k_dds_blue, k_dds_red });
        const auto image = read_dds(file, true);

        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->format, ImageFormat::BC1);
        EXPECT_EQ(image->width, 8U);
        EXPECT_EQ(image->height, 8U);
        EXPECT_EQ(image->channels, 4U);
        EXPECT_EQ(image->mip_levels, 4U);
        EXPECT_TRUE(image->is_consistent());
        ASSERT_NE(image->as_uint8(), nullptr);
        EXPECT_EQ(*image->as_uint8(), (std::vector<uint8_t> { file.begin() + 128, file.end() }));
        EXPECT_EQ(image->byte_size(), 56U);
    }

    TEST(DdsBlockTest, AnSrgbRequestNamesTheSrgbFormat)
    {
        const auto image = read_dds(bc1_file(4, 4, { k_dds_red }), true, IO::ColorEncoding::Srgb);
        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->format, ImageFormat::BC1_SRGB);
    }

    TEST(DdsBlockTest, WithoutKeptBlocksTheFileDecodesToPixels)
    {
        const auto image = read_dds(bc1_file(4, 4, { k_dds_green }), false);
        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->format, ImageFormat::RGBA8);
        EXPECT_EQ(image->mip_levels, 1U);
        ASSERT_NE(image->as_uint8(), nullptr);
        ASSERT_EQ(image->as_uint8()->size(), 64U);
        EXPECT_EQ((*image->as_uint8())[0], 0U);
        EXPECT_EQ((*image->as_uint8())[1], 255U);
        EXPECT_EQ((*image->as_uint8())[3], 255U);
    }

    TEST(DdsBlockTest, ATruncatedLevelChainIsNotKeptAsBlocks)
    {
        auto file = bc1_file(8, 8, { k_dds_red, k_dds_green });
        file.resize(file.size() - 1);
        const auto image = read_dds(file, true);
        EXPECT_TRUE(!image || image->format == ImageFormat::RGBA8);
    }

    TEST(DdsBlockTest, ACroppedLoadDecodesToPixels)
    {
        ScopedWorkingDir files;
        const auto file = bc1_file(8, 8, { k_dds_red });
        const auto path = std::filesystem::absolute("crop.dds");
        std::ofstream(path, std::ios::binary).write(
            reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));

        IO::ImageDecodeOptions options;
        options.keep_blocks = true;
        const auto image = IO::ImageReader::load(path, options, Kakshya::Region::image_rect(0, 0, 1, 1));
        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->format, ImageFormat::RGBA8);
        EXPECT_EQ(image->width, 2U);
    }

    TEST(DdsBlockTest, CompressedSizesCountWholeBlocks)
    {
        EXPECT_EQ(Kakshya::compressed_image_bytes(ImageFormat::BC1, 5, 3), 16U);
        EXPECT_EQ(Kakshya::compressed_image_bytes(ImageFormat::BC7, 8, 8, 4), 112U);
        EXPECT_EQ(Kakshya::compressed_image_bytes(ImageFormat::RGBA8, 8, 8), 0U);
    }

    class DdsBlockDeviceTest : public VulkanDeviceTest {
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

    TEST_F(DdsBlockDeviceTest, ALoadedTextureStaysCompressedAndReadsBackDecompressed)
    {
        ScopedWorkingDir files;
        const auto file = bc1_file(8, 8, { k_dds_blue, k_dds_blue, k_dds_blue, k_dds_blue });
        const auto path = std::filesystem::absolute("blue.dds");
        std::ofstream(path, std::ios::binary).write(
            reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));

        const auto texture = IO::ImageReader::load_texture(path.string());
        ASSERT_NE(texture, nullptr);
        EXPECT_EQ(texture->get_format(), vk::Format::eBc1RgbaUnormBlock);
        EXPECT_EQ(texture->get_mip_levels(), 4U);
        EXPECT_EQ(texture->get_size_bytes(), 56U);

        const auto pixels = loom().download_image(texture);
        ASSERT_TRUE(pixels.has_value());
        EXPECT_EQ(pixels->format, ImageFormat::RGBA8);
        ASSERT_NE(pixels->as_uint8(), nullptr);
        EXPECT_EQ((*pixels->as_uint8())[0], 0U);
        EXPECT_EQ((*pixels->as_uint8())[2], 255U);
    }

} // namespace
} // namespace MayaFlux::Test
