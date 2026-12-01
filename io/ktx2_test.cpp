#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../support/ktx2_support.hpp"
#include "../support/scoped_working_dir.hpp"
#include "../support/vulkan_test_support.hpp"

#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/IO/Image/ImageReader.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::ImageFormat;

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

    /** A KTX2 file of a Vulkan format, its levels stored largest first, each under a supercompression scheme. */
    std::vector<uint8_t> raw_ktx2(vk::Format format, uint32_t width, uint32_t height,
        const std::vector<std::vector<uint8_t>>& levels, uint32_t scheme = 0)
    {
        std::vector<uint8_t> file { 0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n' };
        const auto word = [&file](uint64_t value, size_t bytes) {
            for (size_t i = 0; i < bytes; ++i) {
                file.push_back(static_cast<uint8_t>(value >> (8 * i)));
            }
        };
        for (const uint32_t value : { static_cast<uint32_t>(format), 1U, width, height, 0U, 0U, 1U,
                 static_cast<uint32_t>(levels.size()), scheme, 0U, 0U, 0U, 0U }) {
            word(value, 4);
        }
        word(0, 8);
        word(0, 8);

        std::vector<std::vector<uint8_t>> stored;
        for (const auto& level : levels) {
            stored.push_back(scheme == 2 ? stored_zstd_frame(level) : level);
        }
        uint64_t at = file.size() + 24 * levels.size();
        for (size_t i = 0; i < levels.size(); ++i) {
            word(at, 8);
            word(stored[i].size(), 8);
            word(levels[i].size(), 8);
            at += stored[i].size();
        }
        for (const auto& level : stored) {
            file.insert(file.end(), level.begin(), level.end());
        }
        return file;
    }

    class Ktx2RawSchemeTest : public ::testing::TestWithParam<uint32_t> { };

    TEST_P(Ktx2RawSchemeTest, StoredPixelsAreReadAsTheyAre)
    {
        const auto pixels = repeated({ 1, 2, 3, 4 }, 4);

        const auto image = read_ktx2(raw_ktx2(vk::Format::eR8G8B8A8Unorm, 2, 2, { pixels }, GetParam()));

        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->format, ImageFormat::RGBA8);
        EXPECT_EQ(*image->as_uint8(), pixels);
    }

    INSTANTIATE_TEST_SUITE_P(Schemes, Ktx2RawSchemeTest, ::testing::Values(0U, 2U),
        [](const ::testing::TestParamInfo<uint32_t>& info) { return info.param == 0 ? "Plain" : "Zstandard"; });

    TEST(Ktx2RawTest, ABlueFirstImageIsTurnedRedFirst)
    {
        const auto image = read_ktx2(raw_ktx2(vk::Format::eB8G8R8A8Unorm, 1, 1, { { 10, 20, 30, 40 } }));

        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->format, ImageFormat::RGBA8);
        EXPECT_EQ(*image->as_uint8(), (std::vector<uint8_t> { 30, 20, 10, 40 }));
    }

    TEST(Ktx2RawTest, HalfFloatsArriveAsFloats)
    {
        const auto image = read_ktx2(raw_ktx2(vk::Format::eR16G16Sfloat, 1, 1, { { 0x00, 0x3C, 0x00, 0xC0 } }));

        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->format, ImageFormat::RG32F);
        ASSERT_NE(image->as_float(), nullptr);
        EXPECT_EQ(*image->as_float(), (std::vector<float> { 1.0F, -2.0F }));
    }

    TEST(Ktx2RawTest, KeptBlocksCarryEveryLevelUntouched)
    {
        const std::vector<std::vector<uint8_t>> levels { std::vector<uint8_t>(64, 7), std::vector<uint8_t>(16, 8),
            std::vector<uint8_t>(16, 9) };
        IO::ImageDecodeOptions options;
        options.keep_blocks = true;
        options.encoding = IO::ColorEncoding::Srgb;

        const auto image = read_ktx2(raw_ktx2(vk::Format::eBc7UnormBlock, 8, 8, levels), options);

        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->format, ImageFormat::BC7_SRGB);
        EXPECT_EQ(image->mip_levels, 3U);
        ASSERT_EQ(image->byte_size(), 96U);
        EXPECT_EQ((*image->as_uint8())[63], 7U);
        EXPECT_EQ((*image->as_uint8())[64], 8U);
        EXPECT_EQ((*image->as_uint8())[95], 9U);
    }

    TEST(Ktx2RawTest, WhatCannotBeHeldIsRefused)
    {
        const std::vector<uint8_t> block(16, 1);
        const auto pixel = std::vector<uint8_t>(4, 1);

        EXPECT_FALSE(read_ktx2(raw_ktx2(vk::Format::eBc7UnormBlock, 4, 4, { block })));
        EXPECT_FALSE(read_ktx2(raw_ktx2(vk::Format::eAstc4x4UnormBlock, 4, 4, { block })));
        EXPECT_FALSE(read_ktx2(raw_ktx2(vk::Format::eR8G8B8A8Unorm, 2, 2, { pixel })));
        EXPECT_FALSE(read_ktx2(raw_ktx2(vk::Format::eR8G8B8A8Unorm, 1, 1, { pixel }, 1)));
        EXPECT_FALSE(read_ktx2(raw_ktx2(vk::Format::eR8G8B8A8Unorm, 0, 1, { pixel })));
        auto cut = raw_ktx2(vk::Format::eR8G8B8A8Unorm, 1, 1, { pixel });
        for (size_t length = 12; length < cut.size(); length += 5) {
            EXPECT_FALSE(read_ktx2(std::vector<uint8_t>(cut.begin(), cut.begin() + static_cast<std::ptrdiff_t>(length))))
                << length;
        }
    }

} // namespace
} // namespace MayaFlux::Test
