#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../../support/text_test_support.hpp"

#include "MayaFlux/Kakshya/NDData/ImageData.hpp"
#include "MayaFlux/Portal/Text/GlyphAtlas.hpp"
#include "MayaFlux/Portal/Text/GlyphShapes.hpp"
#include "MayaFlux/Portal/Text/TypeSetter.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font>() }))

namespace MayaFlux::Test {
namespace {

    namespace Text = Portal::Text;

    Kakshya::ImageData glyph_pixels(uint32_t width, uint32_t height, uint32_t channels, std::vector<uint8_t> bytes)
    {
        Kakshya::ImageData out;
        out.width = width;
        out.height = height;
        out.channels = channels;
        out.format = channels == 1 ? Kakshya::ImageFormat::R8
            : channels == 2        ? Kakshya::ImageFormat::RG8
            : channels == 3        ? Kakshya::ImageFormat::RGB8
                                   : Kakshya::ImageFormat::RGBA8;
        out.pixels = std::move(bytes);
        return out;
    }

    uint8_t at(const Text::GlyphBitmap& bitmap, uint32_t x, uint32_t y)
    {
        return bitmap.coverage[static_cast<size_t>(y) * bitmap.width + x];
    }

    Text::GlyphBitmap patterned(uint32_t width, uint32_t height, uint8_t salt)
    {
        Text::GlyphBitmap out;
        out.width = width;
        out.height = height;
        out.coverage.resize(static_cast<size_t>(width) * height);
        for (size_t i = 0; i < out.coverage.size(); ++i) {
            out.coverage[i] = static_cast<uint8_t>(i * 7 + salt);
        }
        return out;
    }

    class GlyphBitmapTest : public SystemFontTest {
    protected:
        void SetUp() override
        {
            SystemFontTest::SetUp();
            if (HasFatalFailure()) {
                return;
            }
            atlas = std::make_unique<Text::GlyphAtlas>(face, 24, 128);
        }

        void TearDown() override
        {
            atlas.reset();
            SystemFontTest::TearDown();
        }

        [[nodiscard]] std::vector<uint8_t> crop(const Text::GlyphMetrics& m) const
        {
            const auto size = static_cast<float>(atlas->atlas_size());
            const auto x = static_cast<uint32_t>(std::lround(m.uv_x0 * size));
            const auto y = static_cast<uint32_t>(std::lround(m.uv_y0 * size));
            const auto pixels = atlas->texture().pixel_bytes(0);
            std::vector<uint8_t> out;
            for (uint32_t row = 0; row < m.height; ++row) {
                const auto* from = pixels.data() + static_cast<size_t>(y + row) * atlas->atlas_size() + x;
                out.insert(out.end(), from, from + m.width);
            }
            return out;
        }

        std::unique_ptr<Text::GlyphAtlas> atlas;
    };

    TEST_F(GlyphBitmapTest, OutlinesCoverTheirInsideWithTheRowsRunningFromTheTop)
    {
        const std::array<glm::vec2, 4> top_half { { { -1.F, 0.F }, { 1.F, 0.F }, { 1.F, 1.F }, { -1.F, 1.F } } };
        const auto bitmap = Text::glyph_from_outlines({ top_half }, 8);

        ASSERT_EQ(bitmap.coverage.size(), 64U);
        EXPECT_EQ(at(bitmap, 4, 0), 255);
        EXPECT_EQ(at(bitmap, 4, 3), 255);
        EXPECT_EQ(at(bitmap, 4, 4), 0);
        EXPECT_EQ(at(bitmap, 4, 7), 0);
    }

    TEST_F(GlyphBitmapTest, AnOutlineWoundAgainstTheOneAroundItCutsAHole)
    {
        const std::array<glm::vec2, 4> outer { { { -1.F, -1.F }, { 1.F, -1.F }, { 1.F, 1.F }, { -1.F, 1.F } } };
        const std::array<glm::vec2, 4> inner { { { -0.5F, -0.5F }, { -0.5F, 0.5F }, { 0.5F, 0.5F }, { 0.5F, -0.5F } } };
        const auto bitmap = Text::glyph_from_outlines({ outer, inner }, 16);

        EXPECT_EQ(at(bitmap, 1, 1), 255);
        EXPECT_EQ(at(bitmap, 8, 8), 0);
    }

    TEST_F(GlyphBitmapTest, AnEdgeBetweenPixelsIsPartlyCovered)
    {
        const std::array<glm::vec2, 4> narrow { { { -1.F, -1.F }, { 0.125F, -1.F }, { 0.125F, 1.F }, { -1.F, 1.F } } };
        const auto bitmap = Text::glyph_from_outlines({ narrow }, 8);

        EXPECT_NEAR(at(bitmap, 4, 4), 128, 8);
    }

    TEST_F(GlyphBitmapTest, RefusesOutlinesThatCannotBeRasterized)
    {
        const std::array<glm::vec2, 2> line { { { -1.F, 0.F }, { 1.F, 0.F } } };
        const std::array<glm::vec2, 3> outside { { { -1.F, -1.F }, { 1.5F, -1.F }, { 0.F, 1.F } } };
        const std::array<glm::vec2, 3> unreal { { { -1.F, -1.F }, { std::numeric_limits<float>::quiet_NaN(), -1.F }, { 0.F, 1.F } } };

        EXPECT_THROW((void)Text::glyph_from_outlines({}, 16), std::invalid_argument);
        EXPECT_THROW((void)Text::glyph_from_outlines({ line }, 16), std::invalid_argument);
        EXPECT_THROW((void)Text::glyph_from_outlines({ outside }, 16), std::invalid_argument);
        EXPECT_THROW((void)Text::glyph_from_outlines({ unreal }, 16), std::invalid_argument);
        EXPECT_THROW((void)Text::glyph_from_outlines({ Text::k_play_shape }, 0), std::invalid_argument);
        EXPECT_THROW((void)Text::glyph_from_outlines({ Text::k_play_shape }, 2049), std::invalid_argument);
    }

    TEST_F(GlyphBitmapTest, EveryShippedOutlineRasterizesToSomethingPartlyCovered)
    {
        const std::vector<std::span<const glm::vec2>> shapes {
            Text::k_play_shape, Text::k_stop_shape, Text::k_up_shape, Text::k_down_shape,
            Text::k_bar_shape, Text::k_back_shape, Text::k_rewind_left_shape,
            Text::k_rewind_right_shape, Text::k_folder_shape, Text::k_turn_shape, Text::k_turn_head_shape
        };
        for (const auto& shape : shapes) {
            const auto bitmap = Text::glyph_from_outlines({ shape }, 32);
            const auto covered = std::ranges::count_if(bitmap.coverage, [](uint8_t v) { return v > 128; });
            EXPECT_GT(covered, 20);
            EXPECT_LT(covered, 1024);
        }
    }

    TEST_F(GlyphBitmapTest, TakesCoverageFromTheChannelThatMeansIt)
    {
        EXPECT_EQ(Text::glyph_from_pixels(glyph_pixels(1, 1, 1, { 90 })).coverage.front(), 90);
        EXPECT_EQ(Text::glyph_from_pixels(glyph_pixels(1, 1, 2, { 255, 40 })).coverage.front(), 40);
        EXPECT_EQ(Text::glyph_from_pixels(glyph_pixels(1, 1, 4, { 255, 255, 255, 7 })).coverage.front(), 7);
        EXPECT_NEAR(Text::glyph_from_pixels(glyph_pixels(1, 1, 3, { 0, 255, 0 })).coverage.front(), 182, 1);
    }

    TEST_F(GlyphBitmapTest, ReadsBlueFirstColourByItsFormat)
    {
        auto red_in_bgr = glyph_pixels(1, 1, 3, { 0, 0, 255 });
        red_in_bgr.format = Kakshya::ImageFormat::BGRA8;

        EXPECT_NEAR(Text::glyph_from_pixels(red_in_bgr).coverage.front(), 54, 1);
    }

    TEST_F(GlyphBitmapTest, FloatPixelsOutsideTheirRangeAreHeldToIt)
    {
        Kakshya::ImageData pixels;
        pixels.width = 3;
        pixels.height = 1;
        pixels.channels = 1;
        pixels.format = Kakshya::ImageFormat::R32F;
        pixels.pixels = std::vector<float> { -2.F, 7.F, std::numeric_limits<float>::quiet_NaN() };

        EXPECT_EQ(Text::glyph_from_pixels(pixels).coverage, (std::vector<uint8_t> { 0, 255, 0 }));
    }

    TEST_F(GlyphBitmapTest, ScalingKeepsProportionsAndAveragesWhatEachPixelCovers)
    {
        const auto half = Text::glyph_from_pixels(glyph_pixels(4, 2, 1, { 255, 0, 255, 0, 255, 0, 255, 0 }), 2);

        EXPECT_EQ(half.width, 2U);
        EXPECT_EQ(half.height, 1U);
        EXPECT_NEAR(half.coverage[0], 128, 1);
        EXPECT_NEAR(half.coverage[1], 128, 1);

        const auto thin = Text::glyph_from_pixels(glyph_pixels(64, 1, 1, std::vector<uint8_t>(64, 255)), 8);
        EXPECT_EQ(thin.width, 8U);
        EXPECT_EQ(thin.height, 1U);
    }

    TEST_F(GlyphBitmapTest, RefusesPixelsThatCannotBeAGlyph)
    {
        EXPECT_THROW((void)Text::glyph_from_pixels(Kakshya::ImageData {}), std::invalid_argument);
        EXPECT_THROW((void)Text::glyph_from_pixels(glyph_pixels(4, 4, 4, std::vector<uint8_t>(63))), std::invalid_argument);
        EXPECT_THROW((void)Text::glyph_from_pixels(glyph_pixels(2, 2, 1, std::vector<uint8_t>(4)), 0), std::invalid_argument);
        EXPECT_THROW((void)Text::glyph_from_pixels(glyph_pixels(2, 2, 1, std::vector<uint8_t>(4)), 4096), std::invalid_argument);
        EXPECT_THROW((void)Text::glyph_from_image(nullptr), std::invalid_argument);
    }

    TEST_F(GlyphBitmapTest, AddedGlyphsTakeDistinctPrivateCodepointsAndAreFoundByThem)
    {
        const auto first = atlas->add_glyph(patterned(6, 5, 1));
        const auto second = atlas->add_glyph(patterned(7, 9, 2));

        EXPECT_NE(first, second);
        EXPECT_GE(first, 0xE000U);
        EXPECT_LE(second, 0xF8FFU);
        EXPECT_TRUE(atlas->has_glyph(first));
        EXPECT_TRUE(atlas->is_dirty());

        const auto* metrics = atlas->get_or_rasterize(static_cast<FT_ULong>(second));
        ASSERT_NE(metrics, nullptr);
        EXPECT_EQ(metrics->width, 7U);
        EXPECT_EQ(metrics->height, 9U);
        EXPECT_EQ(crop(*metrics), patterned(7, 9, 2).coverage);
    }

    TEST_F(GlyphBitmapTest, AGivenCodepointOverridesTheFaceAndHoldsOneGlyphOnly)
    {
        const auto taken = atlas->add_glyph(patterned(3, 3, 9), U'A');

        EXPECT_EQ(taken, static_cast<uint32_t>('A'));
        EXPECT_EQ(atlas->get_or_rasterize(static_cast<FT_ULong>('A'))->width, 3U);
        EXPECT_THROW((void)atlas->add_glyph(patterned(3, 3, 9), U'A'), std::invalid_argument);
    }

    TEST_F(GlyphBitmapTest, RefusesWhatIsNotAGlyphOrNotACodepoint)
    {
        auto short_of = patterned(4, 4, 0);
        short_of.coverage.pop_back();

        EXPECT_THROW((void)atlas->add_glyph(short_of), std::invalid_argument);
        EXPECT_THROW((void)atlas->add_glyph(Text::GlyphBitmap {}), std::invalid_argument);
        EXPECT_THROW((void)atlas->add_glyph(patterned(2049, 1, 0)), std::invalid_argument);
        EXPECT_THROW((void)atlas->add_glyph(patterned(4, 4, 0), 0xD800), std::invalid_argument);
        EXPECT_THROW((void)atlas->add_glyph(patterned(4, 4, 0), 0x110000), std::invalid_argument);
    }

    TEST_F(GlyphBitmapTest, AGlyphWiderThanTheAtlasGrowsItAndEarlierGlyphsSurvive)
    {
        const auto small = atlas->add_glyph(patterned(11, 13, 3));
        const auto letter = atlas->get_or_rasterize(static_cast<FT_ULong>('g'));
        ASSERT_NE(letter, nullptr);
        const auto letter_before = crop(*letter);

        const auto big = atlas->add_glyph(patterned(300, 200, 4));

        EXPECT_GE(atlas->atlas_size(), 512U);
        EXPECT_EQ(crop(*atlas->get_or_rasterize(static_cast<FT_ULong>(small))), patterned(11, 13, 3).coverage);
        EXPECT_EQ(crop(*atlas->get_or_rasterize(static_cast<FT_ULong>(big))), patterned(300, 200, 4).coverage);
        EXPECT_EQ(crop(*atlas->get_or_rasterize(static_cast<FT_ULong>('g'))), letter_before);
    }

    TEST_F(GlyphBitmapTest, FontGlyphsThatGrowTheAtlasCarryAddedOnesWithThem)
    {
        const auto mine = atlas->add_glyph(patterned(10, 10, 5));
        for (uint32_t codepoint = 33; codepoint < 600; ++codepoint) {
            (void)atlas->get_or_rasterize(static_cast<FT_ULong>(codepoint));
        }
        ASSERT_GT(atlas->atlas_size(), 128U);

        EXPECT_EQ(crop(*atlas->get_or_rasterize(static_cast<FT_ULong>(mine))), patterned(10, 10, 5).coverage);
    }

    TEST_F(GlyphBitmapTest, AnAddedGlyphLaysOutInlineWhileOtherPrivateUseStaysUnshown)
    {
        auto bitmap = patterned(9, 9, 6);
        bitmap.bearing = glm::ivec2 { 2, 9 };
        bitmap.advance = 20;
        const auto mine = atlas->add_glyph(bitmap);

        const auto plain = Text::lay_out("ab", *atlas);
        const auto mixed = Text::lay_out("a" + Text::encode_utf8(mine) + "b", *atlas);
        const auto other = Text::lay_out("a" + Text::encode_utf8(0xF8F0) + "b", *atlas);

        ASSERT_EQ(mixed.quads.size(), 3U);
        EXPECT_EQ(mixed.quads[1].codepoint, mine);
        EXPECT_FLOAT_EQ(mixed.quads[1].x1 - mixed.quads[1].x0, 9.F);
        EXPECT_NEAR(mixed.final_pen_x, plain.final_pen_x + 20.F, 2.F);
        EXPECT_EQ(other.quads.size(), plain.quads.size());
        EXPECT_FLOAT_EQ(other.final_pen_x, plain.final_pen_x);
    }

    TEST_F(GlyphBitmapTest, UnsetPlacementCentresAGlyphOnTheLine)
    {
        const auto mine = atlas->add_glyph(patterned(8, 8, 7));
        const auto* metrics = atlas->get_or_rasterize(static_cast<FT_ULong>(mine));

        const int32_t top = static_cast<int32_t>(atlas->ascender()) - metrics->bearing_y;
        const int32_t below = static_cast<int32_t>(atlas->line_height()) - top - 8;
        EXPECT_NEAR(top, below, 1);
        EXPECT_EQ(metrics->advance_x, 8 + 2 * metrics->bearing_x);
    }

}
}
