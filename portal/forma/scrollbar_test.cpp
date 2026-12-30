#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Primitives/Scrollbar.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

class FormaScrollbarTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        surface.emplace(make_surface("scrollbar"));
    }

    void TearDown() override
    {
        surface.reset();
        FormaRigTest::TearDown();
    }

    const Forma::Element* bar_element() const
    {
        const auto id = surface->layer().find("scrollbar");
        return id ? surface->layer().get(*id) : nullptr;
    }

    void press_at(float y)
    {
        window->move_to_ndc({ track.center().x, y });
        window->press(IO::MouseButtons::Left);
        window->release(IO::MouseButtons::Left);
    }

    void rows(size_t first, size_t count, size_t fit)
    {
        bar.place(*surface, track, first, count, fit, [this](size_t row) { asked.push_back(row); });
    }

    Kinesis::AABB2D track { .min = { 0.8F, -0.9F }, .max = { 0.9F, 0.9F } };
    std::optional<Forma::Surface> surface;
    Forma::Scrollbar bar;
    std::vector<size_t> asked;
};

TEST_F(FormaScrollbarTest, AListThatFitsHasNoBarAndOneThatDoesNotIsPressedToEitherEnd)
{
    rows(0, 5, 5);
    EXPECT_EQ(bar_element(), nullptr);
    rows(0, 0, 0);
    EXPECT_EQ(bar_element(), nullptr);

    rows(0, 100, 10);
    ASSERT_NE(bar_element(), nullptr);
    EXPECT_TRUE(bar_element()->visible);
    press_at(-0.89F);
    press_at(0.89F);
    press_at(0.F);
    ASSERT_EQ(asked.size(), 3U);
    EXPECT_EQ(asked[0], 90U) << "the last row that can be first";
    EXPECT_EQ(asked[1], 0U);
    EXPECT_NEAR(static_cast<double>(asked[2]), 45.0, 1.0);
}

TEST_F(FormaScrollbarTest, TheWheelOverItGoesByOneRowAndStopsAtTheEnds)
{
    rows(0, 100, 10);
    window->move_to_ndc(track.center());
    window->scroll(0.0, 1.0);
    window->scroll(0.0, -1.0);
    rows(90, 100, 10);
    window->scroll(0.0, -1.0);
    window->scroll(0.0, 1.0);
    EXPECT_EQ(asked, (std::vector<size_t> { 0, 1, 90, 89 }));
}

TEST_F(FormaScrollbarTest, PlacedAgainItIsTheSameElementAndAsksTheLastOneGiven)
{
    rows(0, 100, 10);
    const uint32_t id = bar_element()->id;
    const size_t elements = surface->layer().size();

    float along = -1.F;
    track = { .min = { 0.5F, -0.5F }, .max = { 0.6F, 0.5F } };
    bar.place(*surface, track, { 0.F, 0.5F }, [&along](float at) { along = at; });
    EXPECT_EQ(bar_element()->id, id);
    EXPECT_EQ(surface->layer().size(), elements);
    EXPECT_EQ(bar_element()->bounds_hint->min, track.min);
    press_at(-0.45F);
    EXPECT_NEAR(along, 1.F, 1.0e-4F);
    EXPECT_TRUE(asked.empty()) << "the first one is not asked any more";
}

TEST_F(FormaScrollbarTest, HiddenItTakesNoPressAndRemovedItIsGoneAndCanComeBack)
{
    const size_t before = surface->layer().size();
    rows(0, 100, 10);
    bar.hide(*surface);
    EXPECT_FALSE(bar_element()->visible);
    press_at(0.F);
    EXPECT_TRUE(asked.empty());
    rows(0, 100, 10);
    EXPECT_TRUE(bar_element()->visible);

    bar.remove(*surface);
    bar.remove(*surface);
    bar.hide(*surface);
    EXPECT_EQ(surface->layer().size(), before);
    rows(0, 100, 10);
    ASSERT_NE(bar_element(), nullptr);
    press_at(-0.89F);
    EXPECT_EQ(asked, std::vector<size_t> { 90 });
}

}
