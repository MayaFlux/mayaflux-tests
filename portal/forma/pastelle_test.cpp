#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Portal/Forma/Pastelle/Palette.hpp"
#include "MayaFlux/Portal/Forma/Pastelle/Shapes.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Pastelle = Portal::Forma::Pastelle;

namespace {

    float pastelle_light(const glm::vec4& color)
    {
        return glm::dot(glm::vec3(color), glm::vec3(0.2126F, 0.7152F, 0.0722F));
    }

    std::vector<glm::vec4> pastelle_roles(const Pastelle::Palette& look)
    {
        return { look.ground, look.mottle, look.well, look.control, look.edge, look.text, look.faded,
            look.heading, look.chosen, look.chosen_wash, look.chosen_edge, look.on_chosen, look.branch };
    }

}

TEST(PastelleToneTest, DecodesTheEndsExactlyAndTheMiddleAsSrgbRatherThanLinearly)
{
    EXPECT_EQ(Pastelle::tone(0x000000), glm::vec4(0.F, 0.F, 0.F, 1.F));
    EXPECT_NEAR(Pastelle::tone(0xFFFFFF).r, 1.F, 1e-5F);
    EXPECT_NEAR(Pastelle::tone(0x808080).g, 0.21586F, 1e-4F);
}

TEST(PastelleToneTest, ReadsRedFromTheHighByteAndKeepsTheAlphaGiven)
{
    const auto color = Pastelle::tone(0xFF0000, 0.25F);
    EXPECT_GT(color.r, 0.99F);
    EXPECT_EQ(color.g, 0.F);
    EXPECT_EQ(color.b, 0.F);
    EXPECT_EQ(color.a, 0.25F);
}

TEST(PastellePaletteTest, KeepsTheSeedColoursAsGiven)
{
    const Pastelle::PaletteSeed seed { .ground = 0x102030, .text = 0xE0D0C0, .heading = 0x11AA33, .chosen = 0xCC2244, .branch = 0x998877 };
    const auto look = Pastelle::make_palette(seed);

    EXPECT_EQ(look.ground, Pastelle::tone(seed.ground));
    EXPECT_EQ(look.text, Pastelle::tone(seed.text));
    EXPECT_EQ(look.heading, Pastelle::tone(seed.heading));
    EXPECT_EQ(look.chosen, Pastelle::tone(seed.chosen));
    EXPECT_EQ(look.branch, Pastelle::tone(seed.branch));
}

TEST(PastellePaletteTest, EveryRoleStaysAColourWhenTheSeedSitsAtTheLimits)
{
    for (const auto& seed : { Pastelle::PaletteSeed { .ground = 0x000000, .text = 0xFFFFFF, .chosen = 0x000000 },
             Pastelle::PaletteSeed { .ground = 0xFFFFFF, .text = 0x000000, .chosen = 0xFFFFFF },
             Pastelle::PaletteSeed { .ground = 0x7F7F7F, .text = 0x7F7F7F, .chosen = 0x7F7F7F } }) {
        for (const auto& color : pastelle_roles(Pastelle::make_palette(seed))) {
            for (int c = 0; c < 4; ++c) {
                EXPECT_GE(color[c], 0.F);
                EXPECT_LE(color[c], 1.F);
            }
        }
    }
}

TEST(PastellePaletteTest, StepsTowardsTheTextOnADarkGroundAndOnALightOne)
{
    for (const auto& seed : { Pastelle::PaletteSeed {}, Pastelle::PaletteSeed { .ground = 0xEDEAE2, .text = 0x1A1A18 } }) {
        const auto look = Pastelle::make_palette(seed);
        const float toward = pastelle_light(look.text) > pastelle_light(look.ground) ? 1.F : -1.F;

        EXPECT_LT(toward * pastelle_light(look.well), toward * pastelle_light(look.ground));
        EXPECT_GT(toward * pastelle_light(look.control), toward * pastelle_light(look.ground));
        EXPECT_GT(toward * pastelle_light(look.edge), toward * pastelle_light(look.control));
        EXPECT_LT(toward * pastelle_light(look.faded), toward * pastelle_light(look.text));
        EXPECT_GT(toward * pastelle_light(look.faded), toward * pastelle_light(look.ground));
    }
}

TEST(PastellePaletteTest, TextOverTheChosenColourStandsApartWhetherThatIsPaleOrDeep)
{
    for (const uint32_t chosen : { 0xF4E27AU, 0x74B2ECU, 0x1D2A6BU, 0x000000U, 0xFFFFFFU }) {
        const auto look = Pastelle::make_palette({ .chosen = chosen });
        const float high = std::max(pastelle_light(look.chosen), pastelle_light(look.on_chosen));
        const float low = std::min(pastelle_light(look.chosen), pastelle_light(look.on_chosen));
        EXPECT_GT((high + 0.05F) / (low + 0.05F), 3.F) << std::hex << chosen;
    }
}

TEST(PastelleBranchTest, StartsAndEndsOnItsPointsAndNeverTurnsBack)
{
    const glm::vec2 from { 0.F, 1.F };
    const glm::vec2 to { 0.5F, 0.F };
    const auto path = Pastelle::branch_path(from, to, 16);

    ASSERT_EQ(path.size(), 17U);
    EXPECT_EQ(path.front(), from);
    EXPECT_EQ(path.back(), to);
    for (size_t i = 1; i < path.size(); ++i) {
        EXPECT_GE(path[i].x, path[i - 1].x);
        EXPECT_LE(path[i].y, path[i - 1].y);
    }
}

TEST(PastelleBranchTest, NoStepsStillJoinsTheTwoEnds)
{
    const auto path = Pastelle::branch_path({ 0.F, 0.F }, { 1.F, 1.F }, 0);

    ASSERT_EQ(path.size(), 2U);
    EXPECT_EQ(path.back(), glm::vec2(1.F, 1.F));
}

}
