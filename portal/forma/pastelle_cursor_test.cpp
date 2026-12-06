#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../../support/text_test_support.hpp"

#include "MayaFlux/Portal/Forma/Pastelle/Cursor.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font>() }))

namespace MayaFlux::Test {
namespace {

    namespace Pastelle = Portal::Forma::Pastelle;

    constexpr std::array<glm::vec2, 4> k_square { { { -0.5F, -0.5F }, { 0.5F, -0.5F }, { 0.5F, 0.5F }, { -0.5F, 0.5F } } };
    constexpr std::array<glm::vec2, 4> k_far_square { { { 0.7F, 0.7F }, { 0.9F, 0.7F }, { 0.9F, 0.9F }, { 0.7F, 0.9F } } };

    std::array<uint8_t, 4> texel(const Core::CursorImage& image, uint32_t x, uint32_t y)
    {
        const size_t at = (static_cast<size_t>(y) * image.width + x) * 4;
        return { image.rgba[at], image.rgba[at + 1], image.rgba[at + 2], image.rgba[at + 3] };
    }

    class PastelleCursorTest : public SystemFontTest { };

    TEST_F(PastelleCursorTest, ThePictureIsValidSizedByScaleAndCarriesTheScale)
    {
        for (const uint32_t scale : { 1U, 2U, 4U }) {
            const auto image = Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 24, scale);

            ASSERT_NE(image, nullptr);
            EXPECT_TRUE(image->valid()) << scale;
            EXPECT_EQ(image->width, 24U * scale);
            EXPECT_EQ(image->height, 24U * scale);
            EXPECT_EQ(image->scale, scale);
            EXPECT_EQ(image->rgba.size(), static_cast<size_t>(image->width) * image->height * 4);
        }
    }

    TEST_F(PastelleCursorTest, TheHotspotLiesWhereTheOutlinesSquareSaysAndStaysInsideThePicture)
    {
        const auto middle = Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 32);
        EXPECT_NEAR(static_cast<double>(middle->hotspot_x), 16.0, 1.0);
        EXPECT_NEAR(static_cast<double>(middle->hotspot_y), 16.0, 1.0);

        const auto top_left = Pastelle::cursor_image({ k_square }, { -1.0F, 1.0F }, 32);
        EXPECT_LE(top_left->hotspot_x, 3U);
        EXPECT_LE(top_left->hotspot_y, 3U);

        const auto bottom_right = Pastelle::cursor_image({ k_square }, { 1.0F, -1.0F }, 32);
        EXPECT_GE(bottom_right->hotspot_x, 28U);
        EXPECT_GE(bottom_right->hotspot_y, 28U);
        EXPECT_LT(bottom_right->hotspot_x, bottom_right->width);
        EXPECT_LT(bottom_right->hotspot_y, bottom_right->height);

        const auto doubled = Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 32, 2);
        EXPECT_NEAR(static_cast<double>(doubled->hotspot_x), 2.0 * middle->hotspot_x, 2.0);
    }

    TEST_F(PastelleCursorTest, TheShapeIsFilledTheEdgeSurroundsItAndTheRestIsClear)
    {
        const glm::vec4 fill { 1.0F, 0.5F, 0.0F, 1.0F };
        const glm::vec4 edge { 0.0F, 0.0F, 1.0F, 1.0F };
        const auto image = Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 32, 1, fill, edge);

        const auto inside = texel(*image, 16, 16);
        EXPECT_EQ(inside[3], 255);
        EXPECT_EQ(inside[0], 255);
        EXPECT_NEAR(inside[1], 128, 1);
        EXPECT_EQ(inside[2], 0);

        const auto ring = texel(*image, 8, 16);
        EXPECT_EQ(ring[3], 255);
        EXPECT_EQ(ring[0], 0);
        EXPECT_EQ(ring[2], 255);

        EXPECT_EQ(texel(*image, 0, 0)[3], 0);
        EXPECT_EQ(texel(*image, 31, 31)[3], 0);
        EXPECT_EQ(texel(*image, 31, 0)[3], 0);
    }

    TEST_F(PastelleCursorTest, ColourIsStraightAlphaSoAClearTexelHoldsNoColourAndAHalfFillKeepsItsOwn)
    {
        const auto image = Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 32, 1,
            { 1.0F, 0.0F, 0.0F, 0.5F }, { 0.0F, 0.0F, 0.0F, 0.0F });

        for (size_t i = 0; i < image->rgba.size(); i += 4) {
            if (image->rgba[i + 3] == 0) {
                ASSERT_EQ(image->rgba[i + 0], 0) << i;
                ASSERT_EQ(image->rgba[i + 1], 0) << i;
                ASSERT_EQ(image->rgba[i + 2], 0) << i;
            }
        }
        const auto inside = texel(*image, 16, 16);
        EXPECT_NEAR(inside[3], 128, 1);
        EXPECT_EQ(inside[0], 255);
        EXPECT_EQ(texel(*image, 8, 16)[3], 0) << "an edge of no opacity draws nothing";
    }

    TEST_F(PastelleCursorTest, ABiggerPictureHasAnEdgeInProportion)
    {
        const auto small = Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 32, 1);
        const auto big = Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 128, 1);

        const auto ring_width = [](const Core::CursorImage& image) {
            uint32_t width = 0;
            const uint32_t row = image.height / 2;
            for (uint32_t x = 0; x < image.width / 2; ++x) {
                const auto t = texel(image, x, row);
                if (t[3] > 0 && t[2] == 0 && t[0] == 0) {
                    ++width;
                }
            }
            return width;
        };
        EXPECT_GT(ring_width(*big), ring_width(*small));
    }

    TEST_F(PastelleCursorTest, AShapeAtTheEdgeOfTheSquareStillGetsItsWholeEdgeInsideThePicture)
    {
        const std::array<glm::vec2, 4> full { { { -1.0F, -1.0F }, { 1.0F, -1.0F }, { 1.0F, 1.0F }, { -1.0F, 1.0F } } };

        const auto image = Pastelle::cursor_image({ full }, { 0.0F, 0.0F }, 32);

        EXPECT_GT(texel(*image, 0, 16)[3], 0) << "the edge reaches the border";
        EXPECT_EQ(texel(*image, 16, 16)[3], 255);
    }

    TEST_F(PastelleCursorTest, SeveralOutlinesAreOnePictureAndOneOutsideTheOthersLeavesItsOwnPart)
    {
        const auto image = Pastelle::cursor_image({ k_square, k_far_square }, { 0.0F, 0.0F }, 64);

        EXPECT_EQ(texel(*image, 32, 32)[3], 255);
        EXPECT_EQ(texel(*image, 52, 12)[3], 255) << "the far part is filled";
        EXPECT_EQ(texel(*image, 12, 52)[3], 0) << "the opposite corner is clear";
    }

    TEST_F(PastelleCursorTest, ArgumentsOutsideTheirRangesAreRefusedAndNothingIsHeld)
    {
        EXPECT_THROW(static_cast<void>(Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 7)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 129)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 32, 0)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 32, 5)), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(Pastelle::cursor_image({ k_square }, { 1.01F, 0.0F })), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(Pastelle::cursor_image({ k_square }, { 0.0F, -1.01F })), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(Pastelle::cursor_image({}, { 0.0F, 0.0F })), std::invalid_argument);
        const std::array<glm::vec2, 2> line { { { -0.5F, 0.0F }, { 0.5F, 0.0F } } };
        EXPECT_THROW(static_cast<void>(Pastelle::cursor_image({ line }, { 0.0F, 0.0F })), std::invalid_argument);
        const std::array<glm::vec2, 3> outside { { { -2.0F, 0.0F }, { 0.5F, 0.0F }, { 0.0F, 0.5F } } };
        EXPECT_THROW(static_cast<void>(Pastelle::cursor_image({ outside }, { 0.0F, 0.0F })), std::invalid_argument);
    }

    TEST_F(PastelleCursorTest, TheSmallestAndLargestPicturesAreMade)
    {
        EXPECT_TRUE(Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 8)->valid());
        EXPECT_TRUE(Pastelle::cursor_image({ k_square }, { 0.0F, 0.0F }, 128, 4)->valid());
    }

}
}
