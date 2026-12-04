#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Yantra/Analyzers/EnergyAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/PitchAnalyzer.hpp"
#include "MayaFlux/Yantra/Extractors/PhonemeExtractor.hpp"
#include "MayaFlux/Portal/Forma/Primitives/Editors.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
using Yantra::EnergyAnalyzerConfig;
using Yantra::EnergyMethod;
using Yantra::PhonemeExtractorConfig;
using Yantra::PhonemeFamily;
using Yantra::PitchAnalyzerConfig;

std::vector<Forma::Editor> by_type(const Accessor& accessor)
{
    if (accessor.as<bool>())
        return { Forma::toggle_editor() };
    if (const ControlType* type = accessor.facets.get<ControlType>())
        return { type->combines ? Forma::choice_editor() : Forma::dropdown_editor() };
    return { Forma::text_editor() };
}

class FormaEditorsTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        surface.emplace(make_surface("editors"));
    }

    void TearDown() override
    {
        surface.reset();
        FormaRigTest::TearDown();
    }

    std::shared_ptr<Forma::Presented> show(Accessor accessor)
    {
        Forma::PresentOptions options;
        options.area = { .min = { -1.F, -1.F }, .max = { 1.F, 1.F } };
        options.row_pixels = 30.F;
        options.editors = by_type;
        auto view = Forma::present({ .name = "root", .values = { std::move(accessor) } }, *surface, std::move(options));
        frames.tick(2);
        return view;
    }

    Kinesis::AABB2D row(const std::shared_ptr<Forma::Presented>& view)
    {
        return *surface->layer().get(*view->row(view->tree().values.front()))->bounds_hint;
    }

    glm::vec2 editor_point(const std::shared_ptr<Forma::Presented>& view, float below = 0.F)
    {
        const auto box = row(view);
        return { box.max.x + 0.05F, box.center().y - below * box.height() };
    }

    uint32_t editor_id(const std::shared_ptr<Forma::Presented>& view)
    {
        return surface->layer().hit_test(editor_point(view)).value_or(0);
    }

    void click(glm::vec2 ndc)
    {
        window->move_to_ndc(ndc);
        window->press(IO::MouseButtons::Left);
        window->release(IO::MouseButtons::Left);
    }

    glm::vec2 choice_point(const std::shared_ptr<Forma::Presented>& view, size_t index)
    {
        const auto box = row(view);
        const float width = (1.F - box.max.x) / 4.F;
        return { box.max.x + width * (static_cast<float>(index % 4) + 0.5F),
            box.center().y - static_cast<float>(index / 4) * box.height() };
    }

    void tap(IO::Keys key)
    {
        window->key_down(key);
        window->key_up(key);
    }

    void retype(size_t erase, std::string_view text)
    {
        for (size_t i = 0; i < erase; ++i)
            tap(IO::Keys::Backspace);
        for (const char c : text)
            surface->ctx().feed_text(static_cast<uint32_t>(c));
    }

    std::optional<Forma::Surface> surface;
};

TEST_F(FormaEditorsTest, APressFlipsABoolBothWays)
{
    auto config = std::make_shared<PitchAnalyzerConfig>();
    auto view = show(member<&PitchAnalyzerConfig::refine>(config));
    const bool before = config->refine;

    click(editor_point(view));
    frames.tick(3);
    EXPECT_EQ(config->refine, !before);

    click(editor_point(view));
    frames.tick(3);
    EXPECT_EQ(config->refine, before);
}

TEST_F(FormaEditorsTest, AChosenEnumeratorIsWrittenAndAChangeElsewhereIsShown)
{
    auto config = std::make_shared<EnergyAnalyzerConfig>();
    auto view = show(member<&EnergyAnalyzerConfig::method>(config));
    const auto values = Reflect::get_enum_values<EnergyMethod>();

    click(editor_point(view));
    frames.tick();
    click(editor_point(view, 2.F));
    frames.tick(3);
    EXPECT_EQ(static_cast<EnergyMethod>(config->method), values[1]);

    config->method = values[0];
    frames.tick(3);
    EXPECT_EQ(static_cast<EnergyMethod>(config->method), values[0]);
}

TEST_F(FormaEditorsTest, TypedTextIsTakenOnEnterAndWhatDoesNotParseIsDropped)
{
    auto config = std::make_shared<PitchAnalyzerConfig>();
    config->min_frequency = 50.0;
    auto view = show(member<&PitchAnalyzerConfig::min_frequency>(config));

    click({ 0.9F, row(view).center().y });
    retype(2, "75");
    EXPECT_EQ(config->min_frequency, 50.0);
    tap(IO::Keys::Enter);
    frames.tick(3);
    EXPECT_EQ(config->min_frequency, 75.0);

    retype(2, "abc");
    tap(IO::Keys::Enter);
    frames.tick(3);
    EXPECT_EQ(config->min_frequency, 75.0);
}

TEST_F(FormaEditorsTest, AStageFedAfterwardsSeesWhatWasTyped)
{
    auto config = std::make_shared<PitchAnalyzerConfig>();
    config->min_frequency = 50.0;
    auto view = show(member<&PitchAnalyzerConfig::min_frequency>(config));
    const auto low = view->value<double>(view->tree().values.front());
    view->bridge().feed(low, [](const double& hz) -> std::optional<double> {
        return hz > 100.0 ? std::optional(100.0) : std::nullopt;
    });
    frames.tick(2);

    click({ 0.9F, row(view).center().y });
    retype(2, "750");
    tap(IO::Keys::Enter);
    frames.tick(3);

    EXPECT_EQ(config->min_frequency, 100.0);
    EXPECT_EQ(low->value, 100.0);
}

TEST_F(FormaEditorsTest, AStageFedAfterwardsSeesAChosenEnumerator)
{
    auto config = std::make_shared<EnergyAnalyzerConfig>();
    auto view = show(member<&EnergyAnalyzerConfig::method>(config));
    const auto values = Reflect::get_enum_values<EnergyMethod>();
    std::vector<EnergyMethod> seen;
    const auto method = view->value<EnergyMethod>(view->tree().values.front());
    ASSERT_NE(method, nullptr);
    view->bridge().deliver(method, [&seen](const EnergyMethod& next) { seen.push_back(next); });
    frames.tick(2);
    seen.clear();

    click(editor_point(view));
    frames.tick();
    click(editor_point(view, 2.F));
    frames.tick(3);

    ASSERT_FALSE(seen.empty());
    EXPECT_EQ(seen.back(), values[1]);
    EXPECT_EQ(static_cast<EnergyMethod>(config->method), values[1]);
}

TEST_F(FormaEditorsTest, EachChoiceIsPressedOnAndOffByItselfAcrossRows)
{
    auto config = std::make_shared<PhonemeExtractorConfig>();
    auto view = show(member<&PhonemeExtractorConfig::families>(config));
    const auto families = [&config] { return static_cast<PhonemeFamily>(config->families); };

    click(choice_point(view, 1));
    frames.tick(3);
    click(choice_point(view, 4));
    frames.tick(3);
    EXPECT_EQ(families(), PhonemeFamily::STOP | PhonemeFamily::ASPIRATE);

    click(choice_point(view, 1));
    frames.tick(3);
    EXPECT_EQ(families(), PhonemeFamily::ASPIRATE);

    config->families = PhonemeFamily::VOWEL;
    frames.tick(3);
    click(choice_point(view, 1));
    frames.tick(3);
    EXPECT_EQ(families(), PhonemeFamily::VOWEL | PhonemeFamily::STOP);
}

TEST_F(FormaEditorsTest, ADropdownPlacesNothingForNamesThatCombine)
{
    auto config = std::make_shared<PhonemeExtractorConfig>();
    const auto accessor = member<&PhonemeExtractorConfig::families>(config);

    Forma::PresentOptions options;
    options.editors = [](const Accessor&) { return std::vector<Forma::Editor> { Forma::dropdown_editor() }; };
    const size_t before = surface->layer().size();
    auto bare = Forma::present({ .name = "root", .values = { accessor } }, *surface, {});
    frames.tick(2);
    const size_t without = surface->layer().size() - before;
    bare->close();

    auto view = Forma::present({ .name = "root", .values = { accessor } }, *surface, std::move(options));
    frames.tick(2);
    EXPECT_EQ(surface->layer().size() - before, without);
}

TEST_F(FormaEditorsTest, ClosingTheViewRemovesEveryEditorsElements)
{
    auto config = std::make_shared<EnergyAnalyzerConfig>();
    const size_t before = surface->layer().size();
    Forma::PresentOptions options;
    options.editors = by_type;
    auto view = Forma::present(members(config), *surface, std::move(options));
    frames.tick(2);

    view->close();
    config->method = EnergyMethod::PEAK;
    frames.tick(2);

    EXPECT_EQ(surface->layer().size(), before);
}

}
