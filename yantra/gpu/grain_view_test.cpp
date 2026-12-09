#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Portal/Forma/Internal/TextSlice.hpp"
#include "MayaFlux/Portal/Text/TextRun.hpp"
#include "MayaFlux/Yantra/Workflows/Common/Audio/AudioSource.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/GrainView.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::Common::AudioSource;
    using Yantra::Granular::GrainView;
    using GrainList = std::vector<Kakshya::RegionSegment>;

    class GrainViewTest : public FormaRigTest {
    protected:
        void SetUp() override
        {
            FormaRigTest::SetUp();
            if (IsSkipped())
                return;
            window = std::make_shared<ScriptedWindow>(1800U, 880U);
            surface.emplace(make_surface("grain_view"));

            auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
            std::vector<double> samples(48000);
            for (size_t i = 0; i < samples.size(); ++i) {
                samples[i] = 0.4 * std::sin(0.02 * static_cast<double>(i));
            }
            stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(samples) }, 0);
            source = std::make_shared<AudioSource>();
            source->name = "take";
            source->stream = stream;
            source->length = samples.size();
            source->rate = 48000.0;

            view = std::make_unique<GrainView>(frames.scheduler, buffer_manager, source, *surface);
            tick();
        }

        void TearDown() override
        {
            view.reset();
            source.reset();
            surface.reset();
            FormaRigTest::TearDown();
        }

        void tick(int times = 3) { frames.tick(times); }

        /** A second list of grains the source holds, made of the first's. */
        std::shared_ptr<GrainList> another()
        {
            auto copy = std::make_shared<GrainList>(*view->grains());
            copy->resize(std::max<size_t>(copy->size() / 2, 1));
            source->grains.emplace_back("other", copy);
            return copy;
        }

        [[nodiscard]] std::shared_ptr<GrainList> named(const std::string& name) const
        {
            const auto found = std::ranges::find(source->grains, name, &std::pair<std::string, std::shared_ptr<GrainList>>::first);
            return found == source->grains.end() ? nullptr : found->second;
        }

        [[nodiscard]] std::optional<Kinesis::AABB2D> label_starting(const std::string& prefix) const
        {
            for (const auto& one : surface->layer().elements()) {
                if (one.text_slice && one.bounds_hint && one.text_slice->run().text().starts_with(prefix)) {
                    return *one.bounds_hint;
                }
            }
            return std::nullopt;
        }

        std::optional<Portal::Forma::Surface> surface;
        std::shared_ptr<AudioSource> source;
        std::unique_ptr<GrainView> view;
    };

    TEST_F(GrainViewTest, OnItsFirstFrameItCutsTheSourceIntoGrainsAndWorksOnThem)
    {
        const auto made = named("grains");
        ASSERT_NE(made, nullptr);
        EXPECT_GT(made->size(), 1U);
        EXPECT_EQ(view->grains(), made);
    }

    TEST_F(GrainViewTest, UseTakesAListTheSourceHoldsAndRefusesOneItDoesNotHoldOrNone)
    {
        const auto made = named("grains");
        const auto other = another();

        EXPECT_TRUE(view->use(other));
        EXPECT_EQ(view->grains(), other);

        EXPECT_FALSE(view->use(std::make_shared<GrainList>(*other)));
        EXPECT_FALSE(view->use(nullptr));
        EXPECT_EQ(view->grains(), other) << "a refusal changes nothing";

        EXPECT_TRUE(view->use(made));
        EXPECT_EQ(view->grains(), made);
    }

    TEST_F(GrainViewTest, AChosenListThatLeavesTheSourceGivesWayToTheOneNamedGrains)
    {
        const auto made = named("grains");
        const auto other = another();
        ASSERT_TRUE(view->use(other));

        std::erase_if(source->grains, [](const auto& entry) { return entry.first == "other"; });
        tick();
        EXPECT_EQ(view->grains(), made);

        source->grains.clear();
        tick();
        EXPECT_EQ(view->grains(), nullptr) << "no list at all is none, not a stale one";
    }

    TEST_F(GrainViewTest, ChangingTheGrainLengthCutsAgainButLeavesTheChosenListAndCutTakesTheNewOne)
    {
        const auto first_cut = named("grains");
        const auto other = another();
        ASSERT_TRUE(view->use(other));

        view->set_grain(0.1, 0.05);
        tick();
        const auto second_cut = named("grains");
        ASSERT_NE(second_cut, nullptr);
        EXPECT_NE(second_cut, first_cut) << "the grains were cut again";
        EXPECT_EQ(view->grains(), other) << "a list chosen by hand is not taken from under the user by a slider";

        view->cut();
        EXPECT_EQ(view->grains(), named("grains")) << "pressing cut hears the new list";
    }

    TEST_F(GrainViewTest, AGrainTakenInAnotherListsLaneIsFollowedToThatListAndChoosingBackLetsGoOfIt)
    {
        const auto made = named("grains");
        const auto other = another();
        ASSERT_EQ(view->grains(), made);

        source->grain_taken.emplace(other, 0);
        tick();
        EXPECT_EQ(view->grains(), other);

        ASSERT_TRUE(view->use(made));
        EXPECT_FALSE(source->grain_taken) << "a grain of the list left is let go of";
        tick();
        EXPECT_EQ(view->grains(), made) << "and does not pull the view back";

        source->grain_taken.emplace(std::make_shared<GrainList>(*made), 0);
        tick();
        EXPECT_EQ(view->grains(), made) << "a grain of a list the source does not hold is no reason to leave";
    }

    TEST_F(GrainViewTest, PointingAtAGrainSettingShowsWhatItDoesAndLeavingItTakesTheNoteDown)
    {
        tick(5);
        const auto row = label_starting("grain s");
        ASSERT_TRUE(row) << "the settings are laid out";

        window->move_to_ndc(row->center());
        tick(3);
        EXPECT_TRUE(label_starting("Length of each")) << "the note of grain seconds";

        window->move_to_ndc({ -0.99F, 0.99F });
        tick(3);
        EXPECT_FALSE(label_starting("Length of each"));
    }

    TEST_F(GrainViewTest, LettingGoOfAViewOnASurfaceOfYoursLeavesTheSurfaceOpenAndItsElementsGone)
    {
        const size_t before = surface->layer().size();
        view.reset();
        tick();
        EXPECT_TRUE(surface->is_open());
        EXPECT_LT(surface->layer().size(), before);
        EXPECT_FALSE(label_starting("grain s"));
    }

} // namespace
} // namespace MayaFlux::Test
