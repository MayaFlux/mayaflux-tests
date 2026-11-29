#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/scoped_working_dir.hpp"

#include <fstream>

#include "MayaFlux/IO/Image/ImageReader.hpp"
#include "MayaFlux/Kakshya/NDData/ImageData.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    using IO::ColorEncoding;
    using IO::ImageDecodeOptions;
    using IO::ImageReader;
    using Kakshya::ImageFormat;

    constexpr double kTolerance = 1e-6;

    double reference_eotf(double encoded)
    {
        if (encoded <= 0.04045) {
            return encoded / 12.92;
        }
        return std::pow((encoded + 0.055) / 1.055, 2.4);
    }

    uint32_t crc32_of(const std::vector<uint8_t>& data)
    {
        uint32_t crc = 0xFFFFFFFFU;
        for (const uint8_t byte : data) {
            crc ^= byte;
            for (int k = 0; k < 8; ++k) {
                crc = (crc & 1U) != 0 ? (crc >> 1U) ^ 0xEDB88320U : crc >> 1U;
            }
        }
        return ~crc;
    }

    uint32_t adler32_of(const std::vector<uint8_t>& data)
    {
        uint32_t a = 1;
        uint32_t b = 0;
        for (const uint8_t byte : data) {
            a = (a + byte) % 65521U;
            b = (b + a) % 65521U;
        }
        return (b << 16U) | a;
    }

    void append_be32(std::vector<uint8_t>& out, uint32_t value)
    {
        out.push_back(static_cast<uint8_t>(value >> 24U));
        out.push_back(static_cast<uint8_t>(value >> 16U));
        out.push_back(static_cast<uint8_t>(value >> 8U));
        out.push_back(static_cast<uint8_t>(value));
    }

    void append_chunk(std::vector<uint8_t>& png, const char (&type)[5], const std::vector<uint8_t>& data)
    {
        std::vector<uint8_t> typed;
        for (size_t i = 0; i < 4; ++i) {
            typed.push_back(static_cast<uint8_t>(type[i]));
        }
        typed.insert(typed.end(), data.begin(), data.end());

        append_be32(png, static_cast<uint32_t>(data.size()));
        png.insert(png.end(), typed.begin(), typed.end());
        append_be32(png, crc32_of(typed));
    }

    uint32_t channels_for_colour_type(uint8_t colour_type)
    {
        switch (colour_type) {
        case 0:
            return 1;
        case 2:
            return 3;
        case 4:
            return 2;
        case 6:
            return 4;
        default:
            return 0;
        }
    }

    // Hand-written PNG: unfiltered scanlines in stored (uncompressed) deflate
    // blocks. Samples are already big-endian for 16-bit depth.
    std::vector<uint8_t> make_png(uint32_t width, uint32_t height, uint8_t depth,
        uint8_t colour_type, const std::vector<uint8_t>& samples)
    {
        const size_t bytes_per_sample = depth / 8U;
        const size_t row_bytes = static_cast<size_t>(width) * channels_for_colour_type(colour_type) * bytes_per_sample;

        std::vector<uint8_t> raw;
        for (uint32_t y = 0; y < height; ++y) {
            raw.push_back(0);
            const auto begin = samples.begin() + static_cast<std::ptrdiff_t>(y * row_bytes);
            raw.insert(raw.end(), begin, begin + static_cast<std::ptrdiff_t>(row_bytes));
        }

        std::vector<uint8_t> zlib { 0x78, 0x01 };
        constexpr size_t max_block = 65535;
        size_t offset = 0;
        do {
            const size_t length = std::min(max_block, raw.size() - offset);
            const bool last = offset + length == raw.size();
            zlib.push_back(last ? 0x01 : 0x00);
            zlib.push_back(static_cast<uint8_t>(length & 0xFFU));
            zlib.push_back(static_cast<uint8_t>((length >> 8U) & 0xFFU));
            zlib.push_back(static_cast<uint8_t>(~length & 0xFFU));
            zlib.push_back(static_cast<uint8_t>((~length >> 8U) & 0xFFU));
            zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(offset),
                raw.begin() + static_cast<std::ptrdiff_t>(offset + length));
            offset += length;
        } while (offset < raw.size());
        append_be32(zlib, adler32_of(raw));

        std::vector<uint8_t> header;
        append_be32(header, width);
        append_be32(header, height);
        header.push_back(depth);
        header.push_back(colour_type);
        header.push_back(0);
        header.push_back(0);
        header.push_back(0);

        std::vector<uint8_t> png { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A };
        append_chunk(png, "IHDR", header);
        append_chunk(png, "IDAT", zlib);
        append_chunk(png, "IEND", {});
        return png;
    }

    std::vector<uint8_t> be16_samples(const std::vector<uint16_t>& values)
    {
        std::vector<uint8_t> out;
        for (const uint16_t value : values) {
            out.push_back(static_cast<uint8_t>(value >> 8U));
            out.push_back(static_cast<uint8_t>(value & 0xFFU));
        }
        return out;
    }

    std::filesystem::path write_decode_fixture(const std::string& name, const std::vector<uint8_t>& bytes)
    {
        const auto path = std::filesystem::absolute(name);
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        return path;
    }

    ImageDecodeOptions decode_options(int channels, ColorEncoding encoding)
    {
        ImageDecodeOptions value { channels };
        value.encoding = encoding;
        return value;
    }

    void expect_floats(const std::vector<float>* actual, const std::vector<double>& expected)
    {
        ASSERT_NE(actual, nullptr);
        ASSERT_EQ(actual->size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR((*actual)[i], expected[i], kTolerance) << "element " << i;
        }
    }

}

TEST(IOImageDecodeAdversarialTest, ThreeChannelPngKeepsRgb8)
{
    const std::vector<uint8_t> samples { 10, 20, 30, 40, 50, 60 };
    const auto png = make_png(2, 1, 8, 2, samples);

    const auto img = ImageReader::load_from_memory(png.data(), png.size(), decode_options(0, ColorEncoding::Linear));
    ASSERT_TRUE(img.has_value());
    EXPECT_EQ(img->format, ImageFormat::RGB8);
    EXPECT_EQ(img->channels, 3U);
    ASSERT_NE(img->as_uint8(), nullptr);
    EXPECT_EQ(*img->as_uint8(), samples);
}

TEST(IOImageDecodeAdversarialTest, ThreeChannelPngFromFileMatchesMemory)
{
    ScopedWorkingDir files;
    const std::vector<uint8_t> samples { 1, 2, 3, 250, 251, 252 };
    const auto png = make_png(2, 1, 8, 2, samples);
    const auto path = write_decode_fixture("rgb8.png", png);

    const auto from_file = ImageReader::load(path, decode_options(0, ColorEncoding::Linear));
    const auto from_memory = ImageReader::load_from_memory(png.data(), png.size(), decode_options(0, ColorEncoding::Linear));
    ASSERT_TRUE(from_file.has_value());
    ASSERT_TRUE(from_memory.has_value());
    EXPECT_EQ(from_file->format, from_memory->format);
    ASSERT_NE(from_file->as_uint8(), nullptr);
    ASSERT_NE(from_memory->as_uint8(), nullptr);
    EXPECT_EQ(*from_file->as_uint8(), *from_memory->as_uint8());
}

TEST(IOImageDecodeAdversarialTest, ThreeChannelSrgbPngDecodesToRgb32FNotRgb8)
{
    const std::vector<uint8_t> samples { 0, 128, 255 };
    const auto png = make_png(1, 1, 8, 2, samples);

    const auto img = ImageReader::load_from_memory(png.data(), png.size(), decode_options(0, ColorEncoding::Srgb));
    ASSERT_TRUE(img.has_value());
    EXPECT_EQ(img->format, ImageFormat::RGB32F);
    EXPECT_EQ(img->channels, 3U);
    expect_floats(img->as_float(), { 0.0, reference_eotf(128.0 / 255.0), 1.0 });
}

TEST(IOImageDecodeAdversarialTest, TwoChannelSrgbDecodesToRg32FWithLinearAlpha)
{
    const std::vector<uint8_t> samples { 128, 64, 0, 255 };
    const auto png = make_png(2, 1, 8, 4, samples);

    const auto img = ImageReader::load_from_memory(png.data(), png.size(), decode_options(0, ColorEncoding::Srgb));
    ASSERT_TRUE(img.has_value());
    EXPECT_EQ(img->format, ImageFormat::RG32F);
    EXPECT_EQ(img->channels, 2U);
    expect_floats(img->as_float(), { reference_eotf(128.0 / 255.0), 64.0 / 255.0, 0.0, 1.0 });
}

TEST(IOImageDecodeAdversarialTest, EightBitSrgbRgbaKeepsBytesAndTagsSrgb)
{
    const std::vector<uint8_t> samples { 1, 2, 3, 4, 250, 251, 252, 253 };
    const auto png = make_png(1, 2, 8, 6, samples);

    const auto img = ImageReader::load_from_memory(png.data(), png.size(), decode_options(0, ColorEncoding::Srgb));
    ASSERT_TRUE(img.has_value());
    EXPECT_EQ(img->format, ImageFormat::RGBA8_SRGB);
    EXPECT_EQ(img->channels, 4U);
    ASSERT_NE(img->as_uint8(), nullptr);
    EXPECT_EQ(*img->as_uint8(), samples);
}

TEST(IOImageDecodeAdversarialTest, GreyReductionOfUniformSrgbGivesTheLinearValue)
{
    const std::vector<uint8_t> samples { 128, 128, 128 };
    const auto png = make_png(1, 1, 8, 2, samples);

    const auto img = ImageReader::load_from_memory(png.data(), png.size(), decode_options(1, ColorEncoding::Srgb));
    ASSERT_TRUE(img.has_value());
    EXPECT_EQ(img->format, ImageFormat::R32F);
    EXPECT_EQ(img->channels, 1U);
    expect_floats(img->as_float(), { reference_eotf(128.0 / 255.0) });
}

TEST(IOImageDecodeAdversarialTest, GreyReductionWeightsAreAppliedToLinearLight)
{
    const std::vector<uint8_t> samples { 255, 0, 0 };
    const auto png = make_png(1, 1, 8, 2, samples);

    const auto img = ImageReader::load_from_memory(png.data(), png.size(), decode_options(1, ColorEncoding::Srgb));
    ASSERT_TRUE(img.has_value());
    expect_floats(img->as_float(), { 0.299 });
}

TEST(IOImageDecodeAdversarialTest, OutOfRangeDesiredChannelsAreRejectedInMemory)
{
    const auto png = make_png(1, 1, 8, 2, { 1, 2, 3 });
    for (const int channels : { -1, 5 }) {
        const auto img = ImageReader::load_from_memory(png.data(), png.size(), decode_options(channels, ColorEncoding::Linear));
        EXPECT_FALSE(img.has_value()) << "desired " << channels;
    }
}

TEST(IOImageDecodeAdversarialTest, OutOfRangeDesiredChannelsAreRejectedFromFile)
{
    ScopedWorkingDir files;
    const auto png = make_png(1, 1, 8, 2, { 1, 2, 3 });
    const auto path = write_decode_fixture("bad_channels.png", png);
    for (const int channels : { -1, 5 }) {
        const auto img = ImageReader::load(path, decode_options(channels, ColorEncoding::Linear));
        EXPECT_FALSE(img.has_value()) << "desired " << channels;
    }
}

TEST(IOImageDecodeAdversarialTest, TruncatedPngReturnsNullopt)
{
    const auto png = make_png(4, 4, 8, 2, std::vector<uint8_t>(4 * 4 * 3, 77));
    const size_t half = png.size() / 2;

    const auto img = ImageReader::load_from_memory(png.data(), half, decode_options(0, ColorEncoding::Linear));
    EXPECT_FALSE(img.has_value());
}

TEST(IOImageDecodeAdversarialTest, GarbageBytesReturnNullopt)
{
    const std::vector<uint8_t> garbage(64, 0xAB);
    const auto img = ImageReader::load_from_memory(garbage.data(), garbage.size(), decode_options(0, ColorEncoding::Linear));
    EXPECT_FALSE(img.has_value());
}

TEST(IOImageDecodeAdversarialTest, TruncatedExrMagicReturnsNullopt)
{
    const std::vector<uint8_t> exr { 0x76, 0x2F, 0x31, 0x01, 0xAB, 0xAB, 0xAB, 0xAB };
    const auto img = ImageReader::load_from_memory(exr.data(), exr.size(), decode_options(0, ColorEncoding::Linear));
    EXPECT_FALSE(img.has_value());
}

TEST(IOImageDecodeAdversarialTest, EmptyBuffersReturnNullopt)
{
    const auto png = make_png(1, 1, 8, 2, { 1, 2, 3 });
    EXPECT_FALSE(ImageReader::load_from_memory(nullptr, 0, decode_options(0, ColorEncoding::Linear)).has_value());
    EXPECT_FALSE(ImageReader::load_from_memory(png.data(), 0, decode_options(0, ColorEncoding::Linear)).has_value());
}

TEST(IOImageDecodeAdversarialTest, SixteenBitPngKeepsUint16WhenLinear)
{
    const std::vector<uint16_t> values { 65535, 0, 32768, 1, 2, 3 };
    const auto png = make_png(2, 1, 16, 2, be16_samples(values));

    const auto img = ImageReader::load_from_memory(png.data(), png.size(), decode_options(0, ColorEncoding::Linear));
    ASSERT_TRUE(img.has_value());
    EXPECT_EQ(img->format, ImageFormat::RGB16);
    ASSERT_NE(img->as_uint16(), nullptr);
    EXPECT_EQ(*img->as_uint16(), values);
}

TEST(IOImageDecodeAdversarialTest, SixteenBitRgbaSrgbDecodesToFloatWithLinearAlpha)
{
    const std::vector<uint16_t> values { 65535, 0, 32768, 32768 };
    const auto png = make_png(1, 1, 16, 6, be16_samples(values));

    const auto img = ImageReader::load_from_memory(png.data(), png.size(), decode_options(0, ColorEncoding::Srgb));
    ASSERT_TRUE(img.has_value());
    EXPECT_EQ(img->format, ImageFormat::RGBA32F);
    EXPECT_EQ(img->channels, 4U);
    expect_floats(img->as_float(), { 1.0, 0.0, reference_eotf(32768.0 / 65535.0), 32768.0 / 65535.0 });
}

TEST(IOImageDecodeAdversarialTest, SixteenBitRgbaDroppingAlphaKeepsColourLinear)
{
    const std::vector<uint16_t> values { 65535, 0, 0, 65535 };
    const auto png = make_png(1, 1, 16, 6, be16_samples(values));

    const auto img = ImageReader::load_from_memory(png.data(), png.size(), decode_options(3, ColorEncoding::Srgb));
    ASSERT_TRUE(img.has_value());
    EXPECT_EQ(img->format, ImageFormat::RGB32F);
    EXPECT_EQ(img->channels, 3U);
    expect_floats(img->as_float(), { 1.0, 0.0, 0.0 });
}

}
