#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Internal/TextSlice.hpp"
#include "MayaFlux/Portal/Forma/Pastelle/Dressing.hpp"
#include "MayaFlux/Portal/Text/TextRun.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
namespace Pastelle = Portal::Forma::Pastelle;

class FormaWrappedTest : public FormaRigTest {
protected:
    static Pastelle::Metrics wide_metrics()
    {
        Pastelle::Metrics metrics;
        metrics.pixel = { 0.002F, 0.002F };
        return metrics;
    }
};

TEST_F(FormaWrappedTest, EveryLineFitsAndTheWordsComeBackInOrder)
{
    const auto metrics = wide_metrics();
    const std::string text = "Length of each grain. Changing it cuts the source again. hear and follow play grains this long.";
    const float width = metrics.width_of("Changing it cuts the source");

    const auto lines = Pastelle::wrapped(metrics, text, width, 100);

    ASSERT_GT(lines.size(), 1U);
    std::string joined;
    for (size_t i = 0; i < lines.size(); ++i) {
        EXPECT_LE(metrics.width_of(lines[i]), width) << lines[i];
        joined += (i ? " " : "") + lines[i];
    }
    EXPECT_EQ(joined, text);
}

TEST_F(FormaWrappedTest, MoreLinesThanAskedForAreCutAndTheLastEndsInTwoDots)
{
    const auto metrics = wide_metrics();
    std::string text;
    for (int i = 0; i < 200; ++i) {
        text += "word ";
    }

    const auto lines = Pastelle::wrapped(metrics, text, metrics.width_of("word word word"), 3);

    ASSERT_EQ(lines.size(), 3U);
    EXPECT_EQ(lines.back().substr(lines.back().size() - 2), "..");
    EXPECT_NE(lines.front().substr(lines.front().size() - 2), "..");
}

TEST_F(FormaWrappedTest, TextThatFitsIsNotMarkedAsCutAndNothingIsAskedForNothing)
{
    const auto metrics = wide_metrics();
    const auto lines = Pastelle::wrapped(metrics, "two words", 10.0F, 5);
    ASSERT_EQ(lines.size(), 1U);
    EXPECT_EQ(lines.front(), "two words");

    EXPECT_TRUE(Pastelle::wrapped(metrics, "two words", 10.0F, 0).empty());
    EXPECT_TRUE(Pastelle::wrapped(metrics, "", 10.0F, 5).empty());
}

TEST_F(FormaWrappedTest, AWordWiderThanTheRoomIsKeptWholeAndAWidthOfNothingGivesAWordALine)
{
    const auto metrics = wide_metrics();
    const std::string longest = "supercalifragilisticexpialidocious";

    const auto lines = Pastelle::wrapped(metrics, "a " + longest + " b", metrics.width_of("a b"), 10);
    ASSERT_EQ(lines.size(), 3U);
    EXPECT_EQ(lines[1], longest);

    const auto narrow = Pastelle::wrapped(metrics, "ab cd ef", 0.0F, 10);
    EXPECT_EQ(narrow.size(), 3U);
}

class FormaDressingTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        surface.emplace(make_surface("dressing"));
        metrics = Pastelle::Metrics::of(*surface);
        before = surface->layer().size();
    }

    void TearDown() override
    {
        surface.reset();
        FormaRigTest::TearDown();
    }

    Forma::Element* element(uint32_t id) { return surface->layer().get(id); }

    void click(glm::vec2 at)
    {
        window->move_to_ndc(at);
        window->press(IO::MouseButtons::Left);
        window->release(IO::MouseButtons::Left);
    }

    std::optional<Forma::Surface> surface;
    Pastelle::Metrics metrics;
    std::vector<uint32_t> owned;
    size_t before {};
    glm::vec4 light { 1.F };
};

TEST_F(FormaDressingTest, ALabelIsCutToItsBoxAndTheWholeListTakesEverythingOff)
{
    const Kinesis::AABB2D box { .min = { -0.5F, 0.F }, .max = { -0.1F, metrics.row } };
    const std::string content = "far more words than a box this narrow can ever hold";
    auto made = Pastelle::label(*surface, metrics, owned, box, content, light);
    const std::string shown = element(made.id)->text_slice->run().text();
    EXPECT_FALSE(shown.empty());
    EXPECT_LT(shown.size(), content.size());

    Pastelle::label(*surface, metrics, owned, { .min = { 0.F, 0.F }, .max = { 0.F, 0.F } }, content, light);
    Pastelle::label(*surface, metrics, owned, box, "", light);
    Pastelle::dress(*surface, owned, box, light, 1000.F);
    Pastelle::dress(*surface, owned, { .min = { 0.F, 0.F }, .max = { 0.F, 0.F } }, light, 4.F);
    EXPECT_EQ(owned.size(), 5U);
    EXPECT_EQ(surface->layer().size(), before + 5);
    surface->destroy(owned);
    EXPECT_EQ(surface->layer().size(), before);
}

TEST_F(FormaDressingTest, OnlyAButtonTakesAPressAndItsTextDoesNotCoverIt)
{
    int pressed = 0;
    const Kinesis::AABB2D box { .min = { -0.5F, 0.F }, .max = { 0.1F, 0.2F } };
    Pastelle::dress(*surface, owned, box, light, 4.F);
    Pastelle::label(*surface, metrics, owned, box, "text", light);
    click(box.center());
    EXPECT_FALSE(surface->layer().hit_test(box.center()));

    const auto made = Pastelle::button(*surface, metrics, owned, box, "press", [&pressed] { ++pressed; }, light, light);
    click(box.center());
    click(element(made.id)->bounds_hint->center());
    EXPECT_EQ(pressed, 2);
    click({ 0.8F, 0.8F });
    EXPECT_EQ(pressed, 2);
}

TEST_F(FormaDressingTest, ATipStandsBelowOrAboveInsideWhereItMayAndIsReplacedByTheNext)
{
    const Kinesis::AABB2D within { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
    const auto placed = [this] {
        std::vector<Kinesis::AABB2D> boxes;
        for (const auto& one : surface->layer().elements()) {
            if (one.text_slice)
                boxes.push_back(*one.bounds_hint);
        }
        return boxes;
    };
    Pastelle::Tip tip;
    const Kinesis::AABB2D high { .min = { -0.9F, 0.8F }, .max = { 0.F, 0.9F } };
    tip.show(*surface, metrics, high, within, "said below");
    const size_t shown = surface->layer().size();
    ASSERT_EQ(placed().size(), 1U);
    EXPECT_LT(placed().front().max.y, high.min.y + 1.0e-4F);

    const Kinesis::AABB2D low { .min = { -0.9F, -0.98F }, .max = { 0.F, -0.9F } };
    tip.show(*surface, metrics, low, within, "said above");
    EXPECT_EQ(surface->layer().size(), shown) << "the first is gone";
    ASSERT_EQ(placed().size(), 1U);
    EXPECT_GT(placed().front().min.y, low.max.y - 1.0e-4F);

    tip.show(*surface, metrics, low, within, "");
    EXPECT_EQ(surface->layer().size(), before) << "nothing to say shows nothing";
    tip.hide(*surface);
    EXPECT_EQ(surface->layer().size(), before);
}

}
