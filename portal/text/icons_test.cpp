#include "../../support/test_metadata.hpp"
#include "../../support/text_test_support.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Portal/Forma/Pastelle/Cursor.hpp"
#include "MayaFlux/Portal/Text/GlyphAtlas.hpp"
#include "MayaFlux/Portal/Text/Icons.hpp"
#include "MayaFlux/Portal/Text/TypeFaceFoundry.hpp"
#include "MayaFlux/Portal/Text/TypeSetter.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font>() }))

namespace MayaFlux::Test {
namespace {

    namespace Text = Portal::Text;
    namespace fs = std::filesystem;

    /** The one codepoint a UTF-8 text holds. */
    uint32_t codepoint_of(const std::string& text)
    {
        const auto lead = static_cast<uint8_t>(text[0]);
        const size_t length = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
        uint32_t out = length == 1 ? lead : lead & (0xFFU >> (length + 1));
        for (size_t i = 1; i < length; ++i) {
            out = (out << 6) | (static_cast<uint8_t>(text[i]) & 0x3FU);
        }
        return out;
    }

    class IconFontTest : public SystemFontTest {
    protected:
        void SetUp() override
        {
            SystemFontTest::SetUp();
            ASSERT_TRUE(Text::TypeFaceFoundry::instance().set_default_font(font_path, 24, 256));
            m_dir = fs::temp_directory_path() / std::format("mf_icons_{}", ::testing::UnitTest::GetInstance()->current_test_info()->name());
            fs::remove_all(m_dir);
            fs::create_directories(m_dir);
        }

        void TearDown() override
        {
            fs::remove_all(m_dir);
            SystemFontTest::TearDown();
        }

        /** Copy the font of data/fonts under a name into the scratch directory, or skip. */
        void bring(const std::string& from, const std::string& as)
        {
            const fs::path source = fs::path("data/fonts") / from;
            if (!fs::is_regular_file(source)) {
                GTEST_SKIP() << source << " is not fetched (scripts/fetch_assets.py)";
            }
            fs::create_directories((m_dir / as).parent_path());
            fs::copy_file(source, m_dir / as);
        }

        fs::path m_dir;
    };

    TEST_F(IconFontTest, NoDirectoryAndNoKnownFontLeaveTheWordsToShow)
    {
        EXPECT_FALSE(Text::load_icon_font((m_dir / "absent").string()));
        EXPECT_FALSE(Text::icon(Text::Icon::Close));
        EXPECT_EQ(Text::icon_or(Text::Icon::Close, "x"), "x");

        fs::copy_file(font_path, m_dir / "text_face.ttf");
        EXPECT_FALSE(Text::load_icon_font(m_dir.string())) << "a font that is not a known set is not icons";
        EXPECT_FALSE(Text::icon(Text::Icon::Play));
        EXPECT_EQ(Text::icon_or(Text::Icon::ChevronDown, "v"), "v");
    }

    TEST_F(IconFontTest, EveryIconOfAFoundSetHasAGlyphInTheDefaultAtlas)
    {
        bring("material_symbols/MaterialSymbolsOutlined.ttf", "any/name.ttf");
        ASSERT_TRUE(Text::load_icon_font(m_dir.string()));

        auto* atlas = Text::TypeFaceFoundry::instance().get_default_glyph_atlas();
        for (const auto which : { Text::Icon::Play, Text::Icon::Stop, Text::Icon::ChevronUp, Text::Icon::ChevronDown, Text::Icon::Close }) {
            const auto text = Text::icon(which);
            ASSERT_TRUE(text);
            const auto* metrics = atlas->get_or_rasterize(static_cast<FT_ULong>(codepoint_of(*text)));
            ASSERT_NE(metrics, nullptr) << static_cast<int>(which);
            EXPECT_GT(metrics->width, 0U) << static_cast<int>(which);
        }
    }

    TEST_F(IconFontTest, AnIconInATextIsLaidOutAsAQuadAndAWordBesideItKeepsItsOwn)
    {
        bring("material_design_icons/materialdesignicons-webfont.ttf", "mdi.ttf");
        ASSERT_TRUE(Text::load_icon_font(m_dir.string()));
        auto& atlas = *Text::TypeFaceFoundry::instance().get_default_glyph_atlas();

        const auto alone = Text::lay_out(*Text::icon(Text::Icon::Close), atlas);
        EXPECT_EQ(alone.quads.size(), 1U) << "a private use codepoint that a face has is drawn";
        const auto word = Text::lay_out("ab", atlas);
        const auto both = Text::lay_out("ab" + *Text::icon(Text::Icon::Close), atlas);
        EXPECT_EQ(both.quads.size(), word.quads.size() + 1);
        EXPECT_EQ(Text::lay_out("\xEE\x80\x80", atlas).quads.size(), 0U) << "one no face has is still skipped";
    }

    TEST_F(IconFontTest, AnIconIsAPictureOfCoverageAndACursorWhereAFontIsFoundAndNothingWhereNone)
    {
        EXPECT_FALSE(Text::icon_bitmap(Text::Icon::Pencil, 32));
        EXPECT_FALSE(Portal::Forma::Pastelle::cursor_image(Text::Icon::Pencil, { -0.85F, -0.85F })) << "the system's arrow, with no font";

        bring("material_design_icons/materialdesignicons-webfont.ttf", "mdi.ttf");
        ASSERT_TRUE(Text::load_icon_font(m_dir.string()));
        for (const auto which : { Text::Icon::Pencil, Text::Icon::Crosshair, Text::Icon::Hand, Text::Icon::Move, Text::Icon::Beam, Text::Icon::Marquee }) {
            const auto bitmap = Text::icon_bitmap(which, 48);
            ASSERT_TRUE(bitmap) << static_cast<int>(which);
            EXPECT_EQ(bitmap->width, 48U);
            EXPECT_EQ(bitmap->coverage.size(), 48U * 48U);
            const auto covered = std::count_if(bitmap->coverage.begin(), bitmap->coverage.end(), [](uint8_t c) { return c > 127; });
            EXPECT_GT(covered, 48 * 48 / 40) << "a shape is drawn";
            EXPECT_LT(covered, 48 * 48 * 9 / 10) << "and not a filled square";

            const auto cursor = Portal::Forma::Pastelle::cursor_image(which, { 0.0F, 0.0F }, 32, 2);
            ASSERT_TRUE(cursor);
            EXPECT_EQ(cursor->width, 64U);
            EXPECT_EQ(cursor->scale, 2U);
            EXPECT_EQ(cursor->rgba.size(), 64U * 64U * 4U);
        }
        EXPECT_FALSE(Text::icon_bitmap(Text::Icon::Pencil, 4)) << "too small";
        EXPECT_THROW(static_cast<void>(Portal::Forma::Pastelle::cursor_image(Text::Icon::Pencil, { 2.0F, 0.0F })), std::invalid_argument);
    }

    TEST_F(IconFontTest, MaterialDesignIconsIsPreferredOverSymbolsWhateverTheOrderOfTheFiles)
    {
        bring("material_symbols/MaterialSymbolsOutlined.ttf", "a/first.ttf");
        bring("material_design_icons/materialdesignicons-webfont.ttf", "z/last.ttf");
        ASSERT_TRUE(Text::load_icon_font(m_dir.string()));
        EXPECT_EQ(Text::icon(Text::Icon::Close), Text::encode_utf8(0xF0156));

        fs::remove(m_dir / "z" / "last.ttf");
        ASSERT_TRUE(Text::load_icon_font((m_dir / "a").string()));
        EXPECT_EQ(Text::icon(Text::Icon::Close), Text::encode_utf8(0xE5CD)) << "without it, the other is taken";
    }

} // namespace
} // namespace MayaFlux::Test
