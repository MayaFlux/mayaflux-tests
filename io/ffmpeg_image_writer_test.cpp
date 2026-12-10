#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/scoped_working_dir.hpp"

#include "MayaFlux/Core/GlobalStreamInfo.hpp"
#include "MayaFlux/IO/IOManager.hpp"
#include "MayaFlux/IO/Image/ImageReader.hpp"
#include "MayaFlux/IO/Image/FFmpegImageWriter.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    std::string ffmpeg_image_writer_absolute_path(const std::string& filename)
    {
        return (std::filesystem::current_path() / filename).string();
    }

    std::string ffmpeg_image_writer_read_bytes(const std::string& path)
    {
        std::ifstream input(path, std::ios::binary);
        return { std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>() };
    }

    IO::ImageData byte_image(uint32_t channels, uint32_t width = 3, uint32_t height = 2)
    {
        const auto format = channels == 1 ? Kakshya::ImageFormat::R8
            : channels == 2               ? Kakshya::ImageFormat::RG8
            : channels == 3               ? Kakshya::ImageFormat::RGB8
                                          : Kakshya::ImageFormat::RGBA8;
        auto image = Kakshya::ImageData::allocate(width, height, channels, format);
        auto& pixels = *image->as_uint8();
        for (size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = static_cast<uint8_t>((i * 37 + 19) % 256);
        }
        return std::move(*image);
    }

    std::vector<float> rgb_rows(const std::vector<float>& rgba, size_t width, size_t height, bool flip)
    {
        std::vector<float> out;
        for (size_t y = 0; y < height; ++y) {
            const size_t row = flip ? height - 1 - y : y;
            for (size_t x = 0; x < width; ++x) {
                const size_t base = (row * width + x) * 4;
                out.insert(out.end(), rgba.begin() + static_cast<std::ptrdiff_t>(base),
                    rgba.begin() + static_cast<std::ptrdiff_t>(base + 3));
            }
        }
        return out;
    }

    void expect_hdr_rgb(const std::vector<float>* actual, const std::vector<float>& expected)
    {
        ASSERT_NE(actual, nullptr);
        ASSERT_EQ(actual->size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR((*actual)[i], expected[i], 0.01F) << "element " << i;
        }
    }

    class FFmpegImageWriterChannelTest : public ::testing::TestWithParam<uint32_t> { };

    TEST_P(FFmpegImageWriterChannelTest, PngRoundTripsFileAndMemory)
    {
        ScopedWorkingDir files;
        const auto source = byte_image(GetParam());
        const auto path = ffmpeg_image_writer_absolute_path("channels.png");
        IO::FFmpegImageWriter writer;
        ASSERT_TRUE(writer.write(path, source)) << writer.get_last_error();

        const auto file = IO::ImageReader::load(path, 0);
        const auto bytes = ffmpeg_image_writer_read_bytes(path);
        ASSERT_FALSE(bytes.empty());
        const auto memory = IO::ImageReader::load_from_memory(bytes.data(), bytes.size(), IO::ImageDecodeOptions { 0 });
        ASSERT_TRUE(file.has_value());
        ASSERT_TRUE(memory.has_value());
        EXPECT_EQ(file->width, source.width);
        EXPECT_EQ(file->height, source.height);
        EXPECT_EQ(file->channels, source.channels);
        EXPECT_EQ(file->format, source.channels == 1 ? Kakshya::ImageFormat::R8
                : source.channels == 2               ? Kakshya::ImageFormat::RG8
                : source.channels == 3               ? Kakshya::ImageFormat::RGB8
                                                     : Kakshya::ImageFormat::RGBA8);
        ASSERT_NE(file->as_uint8(), nullptr);
        ASSERT_NE(memory->as_uint8(), nullptr);
        EXPECT_EQ(*file->as_uint8(), *source.as_uint8());
        EXPECT_EQ(*memory->as_uint8(), *file->as_uint8());
    }

    INSTANTIATE_TEST_SUITE_P(
        ChannelCounts, FFmpegImageWriterChannelTest, ::testing::Values(1U, 2U, 3U, 4U));

    TEST(FFmpegImageWriterTest, PngCompressionAndVerticalFlipRoundTrip)
    {
        ScopedWorkingDir files;
        const auto source = byte_image(4);
        IO::FFmpegImageWriter writer;
        for (const int compression : { 0, 9, -1, 42 }) {
            IO::ImageWriteOptions options;
            options.compression = compression;
            const auto path = ffmpeg_image_writer_absolute_path("compression_" + std::to_string(compression) + ".png");
            ASSERT_TRUE(writer.write(path, source, options)) << writer.get_last_error();
            const auto loaded = IO::ImageReader::load(path);
            ASSERT_TRUE(loaded.has_value());
            ASSERT_NE(loaded->as_uint8(), nullptr);
            EXPECT_EQ(*loaded->as_uint8(), *source.as_uint8());
        }

        IO::ImageWriteOptions options;
        options.flip_vertically = true;
        const auto flipped_path = ffmpeg_image_writer_absolute_path("flipped.png");
        ASSERT_TRUE(writer.write(flipped_path, source, options)) << writer.get_last_error();
        const auto flipped = IO::ImageReader::load(flipped_path);
        ASSERT_TRUE(flipped.has_value());
        ASSERT_NE(flipped->as_uint8(), nullptr);
        const auto& pixels = *source.as_uint8();
        const size_t row_size = source.width * source.channels;
        std::vector<uint8_t> expected(pixels.begin() + static_cast<std::ptrdiff_t>(row_size), pixels.end());
        expected.insert(expected.end(), pixels.begin(), pixels.begin() + static_cast<std::ptrdiff_t>(row_size));
        EXPECT_EQ(*flipped->as_uint8(), expected);

        const auto normal_path = ffmpeg_image_writer_absolute_path("normal.png");
        ASSERT_TRUE(writer.write(normal_path, source)) << writer.get_last_error();
        const auto normal = IO::ImageReader::load(normal_path);
        ASSERT_TRUE(normal.has_value());
        ASSERT_NE(normal->as_uint8(), nullptr);
        EXPECT_EQ(*normal->as_uint8(), pixels);
    }

    TEST(FFmpegImageWriterTest, PngCompressionLevelsAffectEncodedSize)
    {
        ScopedWorkingDir files;
        auto source = byte_image(4, 64, 64);
        std::ranges::fill(*source.as_uint8(), 42);
        IO::FFmpegImageWriter writer;
        IO::ImageWriteOptions options;
        options.compression = 0;
        const auto uncompressed = ffmpeg_image_writer_absolute_path("uncompressed.png");
        ASSERT_TRUE(writer.write(uncompressed, source, options)) << writer.get_last_error();
        options.compression = 9;
        const auto compressed = ffmpeg_image_writer_absolute_path("compressed.png");
        ASSERT_TRUE(writer.write(compressed, source, options)) << writer.get_last_error();
        EXPECT_GT(std::filesystem::file_size(uncompressed), std::filesystem::file_size(compressed));
        for (const auto& path : { uncompressed, compressed }) {
            const auto loaded = IO::ImageReader::load(path);
            ASSERT_TRUE(loaded.has_value());
            ASSERT_NE(loaded->as_uint8(), nullptr);
            EXPECT_EQ(*loaded->as_uint8(), *source.as_uint8());
        }
    }

    struct StoredLayoutCase {
        const char* extension;
        uint32_t written;
        uint32_t reloaded;
    };

    std::vector<uint8_t> reloaded_pixels(const IO::ImageData& source, uint32_t channels)
    {
        const auto& in = *source.as_uint8();
        if (channels == source.channels) {
            return in;
        }
        std::vector<uint8_t> out;
        for (size_t base = 0; base < in.size(); base += source.channels) {
            out.insert(out.end(), 3, in[base]);
            if (channels == 4) {
                out.push_back(in[base + 1]);
            }
        }
        return out;
    }

    class FFmpegImageWriterLayoutTest : public ::testing::TestWithParam<StoredLayoutCase> { };

    TEST_P(FFmpegImageWriterLayoutTest, BmpAndTgaKeepEverySampleInTheirStoredLayout)
    {
        ScopedWorkingDir files;
        const auto& param = GetParam();
        IO::FFmpegImageWriter writer;
        const auto source = byte_image(param.written, 5, 3);
        const auto path = ffmpeg_image_writer_absolute_path(std::string("image.") + param.extension);
        ASSERT_TRUE(writer.write(path, source)) << writer.get_last_error();
        const auto loaded = IO::ImageReader::load(path, 0);
        ASSERT_TRUE(loaded.has_value());
        ASSERT_NE(loaded->as_uint8(), nullptr);
        EXPECT_EQ(loaded->width, source.width);
        EXPECT_EQ(loaded->height, source.height);
        ASSERT_EQ(loaded->channels, param.reloaded);
        EXPECT_EQ(*loaded->as_uint8(), reloaded_pixels(source, param.reloaded));
    }

    INSTANTIATE_TEST_SUITE_P(
        StoredLayouts, FFmpegImageWriterLayoutTest,
        ::testing::Values(
            StoredLayoutCase { "bmp", 1, 3 }, StoredLayoutCase { "bmp", 2, 4 },
            StoredLayoutCase { "bmp", 3, 3 }, StoredLayoutCase { "bmp", 4, 4 },
            StoredLayoutCase { "tga", 1, 1 }, StoredLayoutCase { "tga", 2, 4 },
            StoredLayoutCase { "tga", 3, 3 }, StoredLayoutCase { "tga", 4, 4 },
            StoredLayoutCase { "tif", 1, 1 }, StoredLayoutCase { "tif", 2, 2 },
            StoredLayoutCase { "tif", 3, 3 }, StoredLayoutCase { "tiff", 4, 4 }),
        [](const ::testing::TestParamInfo<StoredLayoutCase>& info) {
            return std::string(info.param.extension) + std::to_string(info.param.written);
        });

    TEST(FFmpegImageWriterTest, WebpAtFullQualityIsLossless)
    {
        ScopedWorkingDir files;
        IO::FFmpegImageWriter writer;
        if (!writer.can_write("image.webp")) {
            GTEST_SKIP() << "this FFmpeg build has no libwebp encoder";
        }
        IO::ImageWriteOptions options;
        options.quality = 100;
        const auto source = byte_image(4, 16, 16);
        const auto path = ffmpeg_image_writer_absolute_path("lossless.webp");
        ASSERT_TRUE(writer.write(path, source, options)) << writer.get_last_error();
        const auto loaded = IO::ImageReader::load(path, 0);
        ASSERT_TRUE(loaded.has_value());
        ASSERT_NE(loaded->as_uint8(), nullptr);
        ASSERT_EQ(loaded->channels, 4U);
        EXPECT_EQ(*loaded->as_uint8(), *source.as_uint8());
    }

    TEST(FFmpegImageWriterTest, WebpBelowFullQualityStaysNearAFlatColour)
    {
        ScopedWorkingDir files;
        IO::FFmpegImageWriter writer;
        if (!writer.can_write("image.webp")) {
            GTEST_SKIP() << "this FFmpeg build has no libwebp encoder";
        }
        auto source = byte_image(3, 16, 16);
        auto& pixels = *source.as_uint8();
        for (size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = std::array<uint8_t, 3> { 160, 90, 35 }[i % 3];
        }
        const auto path = ffmpeg_image_writer_absolute_path("lossy.webp");
        ASSERT_TRUE(writer.write(path, source)) << writer.get_last_error();
        const auto loaded = IO::ImageReader::load(path, 3);
        ASSERT_TRUE(loaded.has_value());
        ASSERT_NE(loaded->as_uint8(), nullptr);
        ASSERT_EQ(loaded->as_uint8()->size(), pixels.size());
        for (size_t i = 0; i < pixels.size(); ++i) {
            EXPECT_NEAR((*loaded->as_uint8())[i], pixels[i], 6) << "element " << i;
        }
    }

    TEST(FFmpegImageWriterTest, EncodedPngDecodesFromMemory)
    {
        const auto source = byte_image(4);
        const auto bytes = IO::FFmpegImageWriter::encode_png(source);
        ASSERT_FALSE(bytes.empty());
        const auto loaded = IO::ImageReader::load_from_memory(bytes.data(), bytes.size(), IO::ImageDecodeOptions { 0 });
        ASSERT_TRUE(loaded.has_value());
        ASSERT_NE(loaded->as_uint8(), nullptr);
        EXPECT_EQ(*loaded->as_uint8(), *source.as_uint8());

        const auto floats = Kakshya::ImageData::allocate(1, 1, 4, Kakshya::ImageFormat::RGBA32F);
        ASSERT_TRUE(floats.has_value());
        EXPECT_TRUE(IO::FFmpegImageWriter::encode_png(*floats).empty());
    }

    TEST(FFmpegImageWriterTest, JpegRoundTripsWithLossAndClampsQuality)
    {
        ScopedWorkingDir files;
        IO::FFmpegImageWriter writer;
        for (const uint32_t channels : { 1U, 3U }) {
            auto source = byte_image(channels, 16, 16);
            auto& pixels = *source.as_uint8();
            for (size_t i = 0; i < pixels.size(); ++i) {
                pixels[i] = channels == 1 ? 128 : std::array<uint8_t, 3> { 160, 90, 35 }[i % 3];
            }
            for (const auto* extension : { "jpg", "jpeg" }) {
                const auto path = ffmpeg_image_writer_absolute_path("image_" + std::to_string(channels) + "." + extension);
                IO::ImageWriteOptions options;
                options.quality = 100;
                ASSERT_TRUE(writer.write(path, source, options)) << writer.get_last_error();
                const auto loaded = IO::ImageReader::load(path, 0);
                ASSERT_TRUE(loaded.has_value());
                ASSERT_NE(loaded->as_uint8(), nullptr);
                EXPECT_EQ(loaded->width, source.width);
                EXPECT_EQ(loaded->height, source.height);
                // The JPEG encoder writes three components, so greyscale comes back as RGB.
                EXPECT_EQ(loaded->channels, 3U);
                std::vector<uint8_t> expected;
                for (const auto value : pixels) {
                    expected.insert(expected.end(), channels == 1 ? 3U : 1U, value);
                }
                ASSERT_EQ(loaded->as_uint8()->size(), expected.size());
                for (size_t i = 0; i < expected.size(); ++i) {
                    EXPECT_NEAR((*loaded->as_uint8())[i], expected[i], 4);
                }
            }
        }

        const auto source = byte_image(1, 16, 16);
        for (const auto& [requested, clamped] : { std::pair { 0, 1 }, std::pair { 101, 100 } }) {
            IO::ImageWriteOptions options;
            options.quality = requested;
            const auto requested_path = ffmpeg_image_writer_absolute_path("quality_requested.jpg");
            ASSERT_TRUE(writer.write(requested_path, source, options)) << writer.get_last_error();
            options.quality = clamped;
            const auto clamped_path = ffmpeg_image_writer_absolute_path("quality_clamped.jpg");
            ASSERT_TRUE(writer.write(clamped_path, source, options)) << writer.get_last_error();
            EXPECT_EQ(ffmpeg_image_writer_read_bytes(requested_path), ffmpeg_image_writer_read_bytes(clamped_path));
        }
    }

    TEST(FFmpegImageWriterTest, JpegVerticalFlipReversesRows)
    {
        ScopedWorkingDir files;
        auto source = byte_image(1, 16, 16);
        auto& pixels = *source.as_uint8();
        std::fill(pixels.begin(), pixels.begin() + 128, 32);
        std::fill(pixels.begin() + 128, pixels.end(), 200);
        IO::ImageWriteOptions options;
        options.quality = 100;
        options.flip_vertically = true;
        IO::FFmpegImageWriter writer;
        const auto path = ffmpeg_image_writer_absolute_path("flipped.jpg");
        ASSERT_TRUE(writer.write(path, source, options)) << writer.get_last_error();
        const auto loaded = IO::ImageReader::load(path, 1);
        ASSERT_TRUE(loaded.has_value());
        ASSERT_NE(loaded->as_uint8(), nullptr);
        EXPECT_EQ(loaded->channels, 1U);
        ASSERT_EQ(loaded->as_uint8()->size(), pixels.size());
        EXPECT_NEAR(loaded->as_uint8()->front(), 200, 3);
        EXPECT_NEAR(loaded->as_uint8()->back(), 32, 3);
        ASSERT_TRUE(writer.write(ffmpeg_image_writer_absolute_path("reset.jpg"), source)) << writer.get_last_error();
    }

    TEST(FFmpegImageWriterTest, HdrFloatPixelsDecodeAsFloat)
    {
        ScopedWorkingDir files;
        IO::FFmpegImageWriter writer;
        for (const uint32_t channels : { 3U, 4U }) {
            auto source = Kakshya::ImageData::allocate(1, 1, channels,
                channels == 3 ? Kakshya::ImageFormat::RGB32F : Kakshya::ImageFormat::RGBA32F);
            ASSERT_TRUE(source.has_value());
            auto& pixels = *source->as_float();
            pixels[0] = 1.0F;
            pixels[1] = 0.25F;
            pixels[2] = 0.0F;
            if (channels == 4) {
                pixels[3] = 0.5F;
            }
            const auto path = ffmpeg_image_writer_absolute_path("image_" + std::to_string(channels) + ".hdr");
            ASSERT_TRUE(writer.write(path, *source)) << writer.get_last_error();
            const auto loaded = IO::ImageReader::load(path, 0);
            ASSERT_TRUE(loaded.has_value());
            EXPECT_EQ(loaded->format, Kakshya::ImageFormat::RGB32F);
            EXPECT_EQ(loaded->channels, 3U);
            expect_hdr_rgb(loaded->as_float(), { 1.0F, 0.25F, 0.0F });
        }
    }

    TEST(FFmpegImageWriterTest, RejectsInvalidInputsAndRecoversAfterFilesystemFailure)
    {
        ScopedWorkingDir files;
        IO::FFmpegImageWriter writer;
        const auto bytes = byte_image(4);
        auto floats = Kakshya::ImageData::allocate(1, 1, 4, Kakshya::ImageFormat::RGBA32F);
        auto uint16 = Kakshya::ImageData::allocate(1, 1, 4, Kakshya::ImageFormat::RGBA16);
        ASSERT_TRUE(floats.has_value());
        ASSERT_TRUE(uint16.has_value());
        for (const auto* extension : { "png", "jpg", "bmp", "tga" }) {
            EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path(std::string("invalid.") + extension), *floats));
            EXPECT_NE(writer.get_last_error().find("uint8"), std::string::npos);
            EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path(std::string("invalid.") + extension), *uint16));
        }
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("invalid.hdr"), bytes));
        EXPECT_NE(writer.get_last_error().find("float"), std::string::npos);
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("invalid.jpg"), bytes));
        EXPECT_NE(writer.get_last_error().find("channels"), std::string::npos);
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("invalid.jpg"), byte_image(2)));
        EXPECT_NE(writer.get_last_error().find("channels"), std::string::npos);
        auto gray_float = Kakshya::ImageData::allocate(1, 1, 1, Kakshya::ImageFormat::R32F);
        ASSERT_TRUE(gray_float.has_value());
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("invalid.hdr"), *gray_float));
        EXPECT_NE(writer.get_last_error().find("channels"), std::string::npos);
        auto gray_alpha_float = Kakshya::ImageData::allocate(1, 1, 2, Kakshya::ImageFormat::RG32F);
        ASSERT_TRUE(gray_alpha_float.has_value());
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("invalid.hdr"), *gray_alpha_float));
        EXPECT_NE(writer.get_last_error().find("channels"), std::string::npos);

        auto inconsistent = bytes;
        inconsistent.format = Kakshya::ImageFormat::RGBA32F;
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("invalid.png"), inconsistent));
        EXPECT_NE(writer.get_last_error().find("does not match"), std::string::npos);
        auto empty = bytes;
        empty.width = 0;
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("invalid.png"), empty));
        EXPECT_NE(writer.get_last_error().find("zero"), std::string::npos);
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("invalid.xyz"), bytes));
        EXPECT_NE(writer.get_last_error().find("Unsupported"), std::string::npos);
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("missing/output.png"), bytes));
        EXPECT_FALSE(writer.get_last_error().empty());
        ASSERT_TRUE(writer.write(ffmpeg_image_writer_absolute_path("valid.png"), bytes)) << writer.get_last_error();
        EXPECT_TRUE(writer.get_last_error().empty());
    }

    TEST(FFmpegImageWriterTest, RejectsShortBuffersAndUnrepresentableDimensions)
    {
        ScopedWorkingDir files;
        IO::FFmpegImageWriter writer;
        auto bytes = byte_image(3);
        bytes.as_uint8()->pop_back();
        for (const auto* extension : { "png", "jpg", "bmp", "tga" }) {
            const auto path = ffmpeg_image_writer_absolute_path(std::string("short.") + extension);
            EXPECT_FALSE(writer.write(path, bytes));
            EXPECT_NE(writer.get_last_error().find("too small"), std::string::npos);
            EXPECT_FALSE(std::filesystem::exists(path));
        }

        auto floats = Kakshya::ImageData::allocate(2, 2, 3, Kakshya::ImageFormat::RGB32F);
        ASSERT_TRUE(floats.has_value());
        floats->as_float()->pop_back();
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("short.hdr"), *floats));
        EXPECT_NE(writer.get_last_error().find("too small"), std::string::npos);

        auto oversized = byte_image(4);
        oversized.width = std::numeric_limits<uint32_t>::max();
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("oversized.png"), oversized));
        EXPECT_NE(writer.get_last_error().find("limits"), std::string::npos);
        auto too_many_channels = byte_image(4);
        too_many_channels.channels = 5;
        EXPECT_FALSE(writer.write(ffmpeg_image_writer_absolute_path("channels.png"), too_many_channels));
        EXPECT_NE(writer.get_last_error().find("limits"), std::string::npos);
    }

    TEST(FFmpegImageWriterTest, BmpAndTgaHonorFlipWithoutInheritingEarlierWrites)
    {
        ScopedWorkingDir files;
        auto bytes = Kakshya::ImageData::allocate(2, 2, 4, Kakshya::ImageFormat::RGBA8);
        ASSERT_TRUE(bytes.has_value());
        *bytes->as_uint8() = {
            0, 0, 0, 255, 0, 0, 0, 255,
            255, 255, 255, 255, 255, 255, 255, 255
        };
        const auto expected = *bytes->as_uint8();
        std::vector<uint8_t> flipped(expected.begin() + 8, expected.end());
        flipped.insert(flipped.end(), expected.begin(), expected.begin() + 8);
        IO::ImageWriteOptions flip;
        flip.flip_vertically = true;
        IO::FFmpegImageWriter writer;
        for (const auto* extension : { "bmp", "tga" }) {
            SCOPED_TRACE(extension);
            ASSERT_TRUE(writer.write(ffmpeg_image_writer_absolute_path("preceding.png"), *bytes, flip))
                << writer.get_last_error();
            const auto normal_path = ffmpeg_image_writer_absolute_path(std::string("normal.") + extension);
            ASSERT_TRUE(writer.write(normal_path, *bytes)) << writer.get_last_error();
            const auto normal = IO::ImageReader::load(normal_path);
            ASSERT_TRUE(normal.has_value());
            ASSERT_NE(normal->as_uint8(), nullptr);
            EXPECT_EQ(*normal->as_uint8(), expected);

            const auto flipped_path = ffmpeg_image_writer_absolute_path(std::string("flipped.") + extension);
            ASSERT_TRUE(writer.write(flipped_path, *bytes, flip)) << writer.get_last_error();
            const auto loaded = IO::ImageReader::load(flipped_path);
            ASSERT_TRUE(loaded.has_value());
            ASSERT_NE(loaded->as_uint8(), nullptr);
            EXPECT_EQ(*loaded->as_uint8(), flipped);
        }
    }

    TEST(FFmpegImageWriterTest, HdrFlipReversesRowsWithoutInheritingEarlierWrites)
    {
        ScopedWorkingDir files;
        auto floats = Kakshya::ImageData::allocate(2, 2, 4, Kakshya::ImageFormat::RGBA32F);
        ASSERT_TRUE(floats.has_value());
        *floats->as_float() = {
            0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F, 1.F,
            1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F
        };
        const auto& source = *floats->as_float();
        IO::ImageWriteOptions flip;
        flip.flip_vertically = true;
        IO::FFmpegImageWriter writer;
        ASSERT_TRUE(writer.write(ffmpeg_image_writer_absolute_path("preceding.hdr"), *floats, flip))
            << writer.get_last_error();

        ASSERT_TRUE(writer.write(ffmpeg_image_writer_absolute_path("normal.hdr"), *floats)) << writer.get_last_error();
        const auto normal = IO::ImageReader::load(ffmpeg_image_writer_absolute_path("normal.hdr"), 0);
        ASSERT_TRUE(normal.has_value());
        expect_hdr_rgb(normal->as_float(), rgb_rows(source, 2, 2, false));

        ASSERT_TRUE(writer.write(ffmpeg_image_writer_absolute_path("flipped.hdr"), *floats, flip))
            << writer.get_last_error();
        const auto loaded = IO::ImageReader::load(ffmpeg_image_writer_absolute_path("flipped.hdr"), 0);
        ASSERT_TRUE(loaded.has_value());
        expect_hdr_rgb(loaded->as_float(), rgb_rows(source, 2, 2, true));
    }

    TEST(FFmpegImageWriterTest, RegistersFactoriesForSupportedExtensions)
    {
        IO::FFmpegImageWriter writer;
        EXPECT_TRUE(writer.can_write("image.PNG"));
        EXPECT_FALSE(writer.can_write("image.exr"));
        std::vector<std::string> extensions { "png", "jpg", "jpeg", "bmp", "tga", "tif", "tiff", "hdr" };
        if (writer.can_write("image.webp")) {
            extensions.insert(extensions.end() - 1, "webp");
        }
        EXPECT_EQ(writer.get_supported_extensions(), extensions);
#if defined(MAYAFLUX_PLATFORM_WINDOWS)
        ScopedWorkingDir files;
        Core::GlobalStreamInfo stream_info;
        IO::IOManager manager(stream_info, 60, nullptr, nullptr);
        const auto image_for = [](const std::string& extension) {
            if (extension != "hdr") {
                return byte_image(3);
            }
            auto floats = Kakshya::ImageData::allocate(1, 1, 3, Kakshya::ImageFormat::RGB32F);
            return std::move(*floats);
        };
        for (const auto& extension : extensions) {
            const auto path = ffmpeg_image_writer_absolute_path("registered." + extension);
            ASSERT_TRUE(manager.save_image(image_for(extension), path)) << extension;
        }
        manager.wait_for_pending_saves();
        for (const auto& extension : extensions) {
            EXPECT_TRUE(std::filesystem::exists(ffmpeg_image_writer_absolute_path("registered." + extension))) << extension;
        }
#else
        IO::FFmpegImageWriter::register_with_registry();
        for (const auto& extension : extensions) {
            const auto registered = IO::ImageWriterRegistry::instance().create_writer("image." + extension);
            ASSERT_NE(registered, nullptr);
            EXPECT_TRUE(registered->can_write("image." + extension));
        }
#endif
    }

    TEST(FFmpegImageWriterTest, AsynchronousCpuSaveFlushesBeforeReading)
    {
        ScopedWorkingDir files;
        auto source = byte_image(4);
        const auto expected = *source.as_uint8();
        const auto path = ffmpeg_image_writer_absolute_path("async.png");
        Core::GlobalStreamInfo stream_info;
        IO::IOManager manager(stream_info, 60, nullptr, nullptr);
        ASSERT_TRUE(manager.save_image(source, path));
        std::ranges::fill(*source.as_uint8(), 0);
        manager.wait_for_pending_saves();
        const auto loaded = IO::ImageReader::load(path);
        ASSERT_TRUE(loaded.has_value());
        ASSERT_NE(loaded->as_uint8(), nullptr);
        EXPECT_EQ(*loaded->as_uint8(), expected);
    }

    TEST(FFmpegImageWriterTest, ConcurrentAsynchronousWritesKeepTheirOwnOptions)
    {
        ScopedWorkingDir files;
        const auto source = byte_image(4, 32, 32);
        const auto& pixels = *source.as_uint8();
        const size_t row_size = source.width * source.channels;
        std::vector<uint8_t> flipped;
        flipped.reserve(pixels.size());
        for (size_t y = source.height; y > 0; --y) {
            const auto row = pixels.begin() + static_cast<std::ptrdiff_t>((y - 1) * row_size);
            flipped.insert(flipped.end(), row, row + static_cast<std::ptrdiff_t>(row_size));
        }

        Core::GlobalStreamInfo stream_info;
        IO::IOManager manager(stream_info, 60, nullptr, nullptr);
        std::vector<std::string> paths;
        for (int i = 0; i < 16; ++i) {
            IO::ImageWriteOptions options;
            options.flip_vertically = (i % 2) != 0;
            options.compression = (i % 2) != 0 ? 9 : 0;
            const auto extension = (i / 2) % 2 == 0 ? ".png" : ".bmp";
            paths.push_back(ffmpeg_image_writer_absolute_path("concurrent_" + std::to_string(i) + extension));
            ASSERT_TRUE(manager.save_image(source, paths.back(), options));
        }
        manager.wait_for_pending_saves();
        for (size_t i = 0; i < paths.size(); ++i) {
            SCOPED_TRACE(paths[i]);
            const auto loaded = IO::ImageReader::load(paths[i]);
            ASSERT_TRUE(loaded.has_value());
            ASSERT_NE(loaded->as_uint8(), nullptr);
            EXPECT_EQ(*loaded->as_uint8(), (i % 2) != 0 ? flipped : pixels);
        }
    }

} // namespace
} // namespace MayaFlux::Test
