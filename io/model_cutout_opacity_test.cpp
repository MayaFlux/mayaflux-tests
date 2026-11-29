#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/IO/Model/ModelReader.hpp"
#include "MayaFlux/Kakshya/NDData/SmallFloat.hpp"

#include <limits>

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using IO::Detail::combine_cutout_alpha;
    using Kakshya::float_to_half;
    using Kakshya::half_to_float;
    using Kakshya::ImageData;
    using Kakshya::ImageFormat;

    ImageData make_image(uint32_t width, uint32_t height, uint32_t channels, ImageFormat format)
    {
        auto image = ImageData::allocate(width, height, channels, format);
        EXPECT_TRUE(image.has_value());
        return image.value();
    }

    TEST(ModelCutoutAlphaTest, EightBitAlphaIsScaledByTheMaskOpacity)
    {
        auto color = make_image(1, 1, 4, ImageFormat::RGBA8);
        *color.as_uint8() = { 10, 20, 30, 200 };
        auto mask = make_image(1, 1, 4, ImageFormat::RGBA8);
        *mask.as_uint8() = { 128, 0, 0, 255 };

        const auto out = combine_cutout_alpha(color, mask, false);

        ASSERT_TRUE(out.has_value());
        EXPECT_EQ(out->format, ImageFormat::RGBA8);
        ASSERT_NE(out->as_uint8(), nullptr);
        const auto& pixels = *out->as_uint8();
        EXPECT_EQ(pixels[0], 10);
        EXPECT_EQ(pixels[1], 20);
        EXPECT_EQ(pixels[2], 30);
        EXPECT_EQ(pixels[3], 100);
    }

    TEST(ModelCutoutAlphaTest, TransparencyInvertsTheMask)
    {
        auto color = make_image(1, 1, 4, ImageFormat::RGBA8);
        *color.as_uint8() = { 0, 0, 0, 200 };

        auto opaque_mask = make_image(1, 1, 4, ImageFormat::RGBA8);
        *opaque_mask.as_uint8() = { 255, 0, 0, 255 };
        const auto hidden = combine_cutout_alpha(color, opaque_mask, true);
        ASSERT_TRUE(hidden.has_value());
        EXPECT_EQ((*hidden->as_uint8())[3], 0);

        auto clear_mask = make_image(1, 1, 4, ImageFormat::RGBA8);
        *clear_mask.as_uint8() = { 0, 0, 0, 255 };
        const auto kept = combine_cutout_alpha(color, clear_mask, true);
        ASSERT_TRUE(kept.has_value());
        EXPECT_EQ((*kept->as_uint8())[3], 200);
    }

    TEST(ModelCutoutAlphaTest, SixteenBitColourKeepsItsPrecision)
    {
        auto color = make_image(1, 1, 4, ImageFormat::RGBA16);
        *color.as_uint16() = { 1000, 2000, 3000, 65535 };
        auto mask = make_image(1, 1, 4, ImageFormat::RGBA8);
        *mask.as_uint8() = { 51, 0, 0, 255 };

        const auto out = combine_cutout_alpha(color, mask, false);

        ASSERT_TRUE(out.has_value());
        EXPECT_EQ(out->format, ImageFormat::RGBA16);
        ASSERT_NE(out->as_uint16(), nullptr);
        const auto& pixels = *out->as_uint16();
        EXPECT_EQ(pixels[0], 1000);
        EXPECT_EQ(pixels[2], 3000);
        EXPECT_EQ(pixels[3], 13107);
    }

    TEST(ModelCutoutAlphaTest, HalfFloatColourWritesHalfAlpha)
    {
        auto color = make_image(1, 1, 4, ImageFormat::RGBA16F);
        *color.as_uint16() = { 0, 0, 0, float_to_half(1.0F) };
        auto mask = make_image(1, 1, 4, ImageFormat::RGBA8);
        *mask.as_uint8() = { 128, 0, 0, 255 };

        const auto out = combine_cutout_alpha(color, mask, false);

        ASSERT_TRUE(out.has_value());
        EXPECT_EQ(out->format, ImageFormat::RGBA16F);
        ASSERT_NE(out->as_uint16(), nullptr);
        EXPECT_NEAR(half_to_float((*out->as_uint16())[3]), 128.0F / 255.0F, 1e-3F);
    }

    TEST(ModelCutoutAlphaTest, FloatMaskValuesAboveOneAreClampedToFullOpacity)
    {
        auto color = make_image(1, 1, 4, ImageFormat::RGBA32F);
        *color.as_float() = { 0.0F, 0.0F, 0.0F, 0.5F };
        auto mask = make_image(1, 1, 4, ImageFormat::RGBA32F);
        *mask.as_float() = { 3.0F, 0.0F, 0.0F, 1.0F };

        const auto out = combine_cutout_alpha(color, mask, false);

        ASSERT_TRUE(out.has_value());
        ASSERT_NE(out->as_float(), nullptr);
        EXPECT_FLOAT_EQ((*out->as_float())[3], 0.5F);
    }

    TEST(ModelCutoutAlphaTest, FloatColourAlphaAboveOneIsClampedToOne)
    {
        auto color = make_image(1, 1, 4, ImageFormat::RGBA32F);
        *color.as_float() = { 0.0F, 0.0F, 0.0F, 3.0F };
        auto mask = make_image(1, 1, 4, ImageFormat::RGBA8);
        *mask.as_uint8() = { 255, 0, 0, 255 };

        const auto out = combine_cutout_alpha(color, mask, false);

        ASSERT_TRUE(out.has_value());
        ASSERT_NE(out->as_float(), nullptr);
        EXPECT_FLOAT_EQ((*out->as_float())[3], 1.0F);
    }

    TEST(ModelCutoutAlphaTest, NonFiniteAlphaBecomesZero)
    {
        auto color = make_image(1, 1, 4, ImageFormat::RGBA32F);
        *color.as_float() = { 0.0F, 0.0F, 0.0F, std::numeric_limits<float>::quiet_NaN() };
        auto mask = make_image(1, 1, 4, ImageFormat::RGBA8);
        *mask.as_uint8() = { 255, 0, 0, 255 };

        const auto out = combine_cutout_alpha(color, mask, false);

        ASSERT_TRUE(out.has_value());
        EXPECT_EQ((*out->as_float())[3], 0.0F);
    }

    TEST(ModelCutoutAlphaTest, NonFiniteMaskValueGivesZeroOpacity)
    {
        auto color = make_image(1, 1, 4, ImageFormat::RGBA8);
        *color.as_uint8() = { 0, 0, 0, 255 };
        auto mask = make_image(1, 1, 4, ImageFormat::RGBA32F);
        *mask.as_float() = { std::numeric_limits<float>::infinity(), 0.0F, 0.0F, 1.0F };

        const auto out = combine_cutout_alpha(color, mask, false);

        ASSERT_TRUE(out.has_value());
        EXPECT_EQ((*out->as_uint8())[3], 0);
    }

    TEST(ModelCutoutAlphaTest, MaskIsSampledBetweenTexelCentres)
    {
        auto color = make_image(2, 1, 4, ImageFormat::RGBA8);
        *color.as_uint8() = { 0, 0, 0, 255, 0, 0, 0, 255 };
        auto mask = make_image(2, 1, 4, ImageFormat::RGBA8);
        *mask.as_uint8() = { 0, 0, 0, 255, 255, 0, 0, 255 };

        const auto out = combine_cutout_alpha(color, mask, false);

        ASSERT_TRUE(out.has_value());
        const auto& pixels = *out->as_uint8();
        EXPECT_EQ(pixels[3], 0);
        EXPECT_EQ(pixels[7], 255);
    }

    TEST(ModelCutoutAlphaTest, ThreeChannelColourIsRejected)
    {
        auto color = make_image(1, 1, 3, ImageFormat::RGB8);
        *color.as_uint8() = { 1, 2, 3 };
        auto mask = make_image(1, 1, 4, ImageFormat::RGBA8);
        *mask.as_uint8() = { 255, 0, 0, 255 };

        EXPECT_FALSE(combine_cutout_alpha(color, mask, false).has_value());
    }

    TEST(ModelCutoutAlphaTest, InconsistentMaskIsRejected)
    {
        auto color = make_image(1, 1, 4, ImageFormat::RGBA8);
        *color.as_uint8() = { 0, 0, 0, 255 };
        auto mask = make_image(1, 1, 4, ImageFormat::RGBA8);
        mask.pixels = std::vector<float> { 1.0F, 0.0F, 0.0F, 1.0F };

        EXPECT_FALSE(combine_cutout_alpha(color, mask, false).has_value());
    }

}
}
