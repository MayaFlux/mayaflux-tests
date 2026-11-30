#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../support/scoped_working_dir.hpp"

#include "MayaFlux/IO/Image/FFmpegImageWriter.hpp"
#include "MayaFlux/IO/Image/ImageReader.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Bytes = std::vector<uint8_t>;

    IO::ImageData patterned_image(uint32_t width, uint32_t height, uint32_t seed)
    {
        auto image = Kakshya::ImageData::allocate(width, height, 4, Kakshya::ImageFormat::RGBA8);
        auto& pixels = *image->as_uint8();
        for (size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = static_cast<uint8_t>((i * 29 + seed) % 256);
        }
        return std::move(*image);
    }

    Bytes file_bytes(const std::string& path)
    {
        std::ifstream input(path, std::ios::binary);
        return { std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>() };
    }

    /** A one pixel GIF whose first palette colour is given. */
    Bytes one_pixel_gif(uint8_t red, uint8_t green, uint8_t blue)
    {
        return {
            'G', 'I', 'F', '8', '9', 'a', 1, 0, 1, 0, 0x80, 0, 0,
            red, green, blue, 0, 0, 0,
            0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0,
            2, 2, 0x44, 0x01, 0,
            0x3B
        };
    }

    Bytes tga_header(uint8_t type, uint16_t width, uint16_t height, uint8_t depth, uint8_t descriptor)
    {
        return {
            0, 0, type, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            static_cast<uint8_t>(width), static_cast<uint8_t>(width >> 8U),
            static_cast<uint8_t>(height), static_cast<uint8_t>(height >> 8U),
            depth, descriptor
        };
    }

    /** A raw 8 bit RGB PSD of two pixels in one row, stored as one plane per channel. */
    Bytes two_pixel_psd()
    {
        return {
            '8', 'B', 'P', 'S', 0, 1, 0, 0, 0, 0, 0, 0,
            0, 3, 0, 0, 0, 1, 0, 0, 0, 2, 0, 8, 0, 3,
            0, 0, 0, 0,
            0, 0, 0, 0,
            0, 0, 0, 0,
            0, 0,
            10, 40, 20, 50, 30, 60
        };
    }

    std::optional<IO::ImageData> decode_native(const Bytes& bytes)
    {
        return IO::ImageReader::load_from_memory(bytes.data(), bytes.size(), IO::ImageDecodeOptions { 0 });
    }

    void expect_bytes(const std::optional<IO::ImageData>& image, uint32_t channels, const Bytes& expected)
    {
        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->channels, channels);
        ASSERT_NE(image->as_uint8(), nullptr);
        EXPECT_EQ(*image->as_uint8(), expected);
    }

    TEST(FFmpegImageReaderTest, ContentDecidesTheFormatRatherThanTheExtension)
    {
        ScopedWorkingDir files;
        const auto source = patterned_image(4, 3, 1);
        const auto bytes = IO::FFmpegImageWriter::encode_png(source);
        ASSERT_FALSE(bytes.empty());
        {
            std::ofstream out("misnamed.jpg", std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        const auto loaded = IO::ImageReader::load(std::string("misnamed.jpg"));
        expect_bytes(loaded, 4, *source.as_uint8());
    }

    TEST(FFmpegImageReaderTest, OneReaderDecodesAcrossFormatsAndSizes)
    {
        ScopedWorkingDir files;
        IO::FFmpegImageWriter writer;
        struct Written {
            std::string path;
            IO::ImageData source;
        };
        std::vector<Written> written;
        uint32_t seed = 0;
        for (const auto* name : { "a.png", "b.bmp", "c.png", "d.tga", "e.tif", "f.bmp", "g.png" }) {
            ++seed;
            auto source = patterned_image(3 + seed, 9 - seed, seed * 17);
            const auto path = std::filesystem::absolute(name).string();
            ASSERT_TRUE(writer.write(path, source)) << writer.get_last_error();
            written.push_back({ .path = path, .source = std::move(source) });
        }

        IO::ImageReader reader;
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& [path, source] : written) {
                SCOPED_TRACE(path + " pass " + std::to_string(pass));
                const auto loaded = reader.decode_file(path, IO::ImageDecodeOptions { 0 });
                ASSERT_TRUE(loaded.has_value());
                EXPECT_EQ(loaded->width, source.width);
                EXPECT_EQ(loaded->height, source.height);
                expect_bytes(loaded, 4, *source.as_uint8());
            }
        }
    }

    TEST(FFmpegImageReaderTest, OneReaderAddsNothingFromAnEarlierImageOfTheSameSize)
    {
        ScopedWorkingDir files;
        IO::FFmpegImageWriter writer;
        IO::ImageWriteOptions lossless;
        lossless.quality = 100;

        std::vector<std::string> extensions { "png", "bmp", "tga", "tif" };
        if (writer.can_write("image.webp")) {
            extensions.emplace_back("webp");
        }

        IO::ImageReader reader;
        for (const auto& extension : extensions) {
            for (const uint32_t seed : { 3U, 90U, 3U }) {
                SCOPED_TRACE(extension + " seed " + std::to_string(seed));
                auto source = patterned_image(16, 16, seed);
                auto& pixels = *source.as_uint8();
                for (size_t alpha = 3; alpha < pixels.size(); alpha += 4) {
                    pixels[alpha] = static_cast<uint8_t>(pixels[alpha] | 1U);
                }
                const auto path = std::filesystem::absolute("image." + extension).string();
                ASSERT_TRUE(writer.write(path, source, lossless)) << writer.get_last_error();
                expect_bytes(reader.decode_file(path, IO::ImageDecodeOptions { 0 }), 4, pixels);
            }
        }
    }

    TEST(FFmpegImageReaderTest, OneReaderRecoversAfterAFailedDecode)
    {
        const auto source = patterned_image(8, 8, 5);
        const auto bytes = IO::FFmpegImageWriter::encode_png(source);
        ASSERT_GT(bytes.size(), 40U);

        IO::ImageReader reader;
        EXPECT_FALSE(reader.decode(bytes.data(), 40, IO::ImageDecodeOptions { 0 }));
        expect_bytes(reader.decode(bytes.data(), bytes.size(), IO::ImageDecodeOptions { 0 }), 4, *source.as_uint8());
    }

    TEST(FFmpegImageReaderTest, SeparateReadersDecodeConcurrently)
    {
        std::vector<IO::ImageData> sources;
        std::vector<Bytes> encoded;
        for (uint32_t i = 0; i < 8; ++i) {
            sources.push_back(patterned_image(32 + i, 24, i * 31));
            encoded.push_back(IO::FFmpegImageWriter::encode_png(sources.back()));
        }

        std::vector<std::optional<IO::ImageData>> decoded(sources.size());
        std::vector<std::thread> workers;
        workers.reserve(sources.size());
        for (size_t i = 0; i < sources.size(); ++i) {
            workers.emplace_back([&, i] {
                IO::ImageReader reader;
                for (int repeat = 0; repeat < 4; ++repeat) {
                    decoded[i] = reader.decode(encoded[i].data(), encoded[i].size(), IO::ImageDecodeOptions { 0 });
                }
            });
        }
        for (auto& worker : workers) {
            worker.join();
        }
        for (size_t i = 0; i < sources.size(); ++i) {
            SCOPED_TRACE(i);
            expect_bytes(decoded[i], 4, *sources[i].as_uint8());
        }
    }

    TEST(FFmpegImageReaderTest, OneReaderKeepsNoGifCanvasBetweenImages)
    {
        const auto red = one_pixel_gif(255, 0, 0);
        const auto green = one_pixel_gif(0, 255, 0);

        IO::ImageReader reader;
        expect_bytes(reader.decode(red.data(), red.size()), 4, { 255, 0, 0, 255 });
        expect_bytes(reader.decode(green.data(), green.size()), 4, { 0, 255, 0, 255 });
        expect_bytes(reader.decode(red.data(), red.size()), 4, { 255, 0, 0, 255 });
    }

    TEST(FFmpegImageReaderTest, UncompressedGreyAlphaTgaIsReadFromItsBottomRowUp)
    {
        auto bytes = tga_header(3, 2, 2, 16, 0x08);
        bytes.insert(bytes.end(), { 30, 31, 40, 41, 10, 11, 20, 21 });
        expect_bytes(decode_native(bytes), 2, { 10, 11, 20, 21, 30, 31, 40, 41 });
    }

    TEST(FFmpegImageReaderTest, RunLengthGreyAlphaTgaExpandsBothPacketKinds)
    {
        auto bytes = tga_header(11, 3, 2, 16, 0x28);
        bytes.insert(bytes.end(), { 0x83, 7, 200, 0x01, 1, 2, 3, 4 });
        expect_bytes(decode_native(bytes), 2, { 7, 200, 7, 200, 7, 200, 7, 200, 1, 2, 3, 4 });
    }

    TEST(FFmpegImageReaderTest, TruncatedGreyAlphaTgaIsRejected)
    {
        auto raw = tga_header(3, 4, 4, 16, 0x28);
        raw.insert(raw.end(), { 1, 2, 3, 4 });
        EXPECT_FALSE(decode_native(raw));

        auto packed = tga_header(11, 4, 4, 16, 0x28);
        packed.insert(packed.end(), { 0x83, 7, 200 });
        EXPECT_FALSE(decode_native(packed));
    }

    TEST(FFmpegImageReaderTest, RawPsdPlanesInterleave)
    {
        expect_bytes(decode_native(two_pixel_psd()), 3, { 10, 20, 30, 40, 50, 60 });
    }

    TEST(FFmpegImageReaderTest, BinaryGreyPnmKeepsOneChannel)
    {
        Bytes bytes { 'P', '5', '\n', '3', ' ', '1', '\n', '2', '5', '5', '\n', 0, 128, 255 };
        expect_bytes(decode_native(bytes), 1, { 0, 128, 255 });
    }

    TEST(FFmpegImageReaderTest, ContentThatIsNotAnImageIsRejected)
    {
        const Bytes wave {
            'R', 'I', 'F', 'F', 40, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ',
            16, 0, 0, 0, 1, 0, 1, 0, 0x44, 0xAC, 0, 0, 0x88, 0x58, 1, 0, 2, 0, 16, 0,
            'd', 'a', 't', 'a', 4, 0, 0, 0, 0, 0, 0, 0
        };
        EXPECT_FALSE(decode_native(wave));
    }

    TEST(FFmpegImageReaderTest, ReadableExtensionsNameWhatTheDecodersCover)
    {
        const IO::ImageReader reader;
        for (const auto* name : { "a.png", "a.jpg", "a.webp", "a.tif", "a.tiff", "a.dds", "a.psd", "a.gif", "a.exr" }) {
            EXPECT_TRUE(reader.can_read(name)) << name;
        }
        EXPECT_FALSE(reader.can_read("a.pic"));
    }

} // namespace
} // namespace MayaFlux::Test
