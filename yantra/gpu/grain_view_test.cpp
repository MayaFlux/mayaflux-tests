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

        /** Frames until the grains are measured and stand in the space. */
        [[nodiscard]] bool measured()
        {
            for (int tries = 0; tries < 400 && !view->spot(0); ++tries) {
                tick(1);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            return view->spot(0).has_value();
        }

        [[nodiscard]] std::optional<double> own(size_t number, Yantra::Granular::ScatterQuantity quantity) const
        {
            const double* held = (*view->grains())[number].get(Yantra::Granular::own_value(quantity));
            return held ? std::optional<double>(*held) : std::nullopt;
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

    TEST_F(GrainViewTest, KeepMakesAListOfTheGrainsSelectedAndUsesItAndDropMakesAListOfTheRest)
    {
        const auto made = named("grains");
        ASSERT_GT(made->size(), 3U);

        view->select({ 2, 0 });
        EXPECT_EQ(view->selected(), (std::vector<size_t> { 0, 2 }));
        const auto kept = view->keep(true);
        ASSERT_NE(kept, nullptr);
        ASSERT_EQ(kept->size(), 2U);
        EXPECT_EQ((*kept)[0].covered().start_coordinates[0], (*made)[0].covered().start_coordinates[0]);
        EXPECT_EQ((*kept)[1].covered().start_coordinates[0], (*made)[2].covered().start_coordinates[0]);
        EXPECT_EQ(named("selection"), kept) << "the source holds it by name, so Voiced shows it as a lane";
        EXPECT_EQ(view->grains(), kept);
        EXPECT_TRUE(view->selected().empty());

        view->use(made);
        view->select({ 1 });
        const auto rest = view->keep(false);
        ASSERT_NE(rest, nullptr);
        EXPECT_EQ(rest->size(), made->size() - 1);
        EXPECT_EQ(named("remaining"), rest);
        EXPECT_EQ(view->grains(), rest);
    }

    TEST_F(GrainViewTest, KeepMakesNothingWhereItWouldBeEmptyAndAListIsMadeAgainInPlaceOfTheOneOfItsName)
    {
        const auto made = named("grains");
        EXPECT_EQ(view->keep(true), nullptr) << "nothing selected";

        std::vector<size_t> all(made->size());
        std::iota(all.begin(), all.end(), size_t { 0 });
        view->select(all);
        EXPECT_EQ(view->keep(false), nullptr) << "everything selected leaves no rest";
        EXPECT_EQ(named("remaining"), nullptr);

        view->select({ 0 });
        const auto first = view->keep(true);
        view->use(made);
        view->select({ 1 });
        const auto second = view->keep(true);
        EXPECT_EQ(std::ranges::count(source->grains, "selection", &std::pair<std::string, std::shared_ptr<GrainList>>::first), 1);
        EXPECT_EQ(named("selection"), second);
        EXPECT_NE(first, second);
    }

    TEST_F(GrainViewTest, TheSelectionPaneIsThereBeforeAnyGrainIsSelectedAndNothingMovesWhenOneIs)
    {
        tick(3);
        const auto before = label_starting("follow here");
        ASSERT_TRUE(before) << "the buttons of the selection pane are laid out with nothing selected";
        EXPECT_TRUE(label_starting("walk"));

        view->select({ 0 });
        tick(3);
        const auto during = label_starting("follow here");
        ASSERT_TRUE(during);
        EXPECT_EQ(during->min, before->min) << "the pane does not move";
        EXPECT_EQ(view->selected(), (std::vector<size_t> { 0 }));

        view->select({});
        tick(3);
        EXPECT_EQ(label_starting("follow here")->min, before->min);
        EXPECT_TRUE(view->selected().empty());
    }

    TEST_F(GrainViewTest, WhatColourSaysIsChosenAndEveryChoiceDrawsWithAndWithoutGrains)
    {
        EXPECT_EQ(view->tinted_by(), Yantra::Granular::TintedBy::PLACE);
        for (const auto by : { Yantra::Granular::TintedBy::SPECTRUM, Yantra::Granular::TintedBy::USES,
                 Yantra::Granular::TintedBy::FIRST_MEASURE, Yantra::Granular::TintedBy::SECOND_MEASURE, Yantra::Granular::TintedBy::PLACE }) {
            view->tint_by(by);
            EXPECT_EQ(view->tinted_by(), by);
            tick(4);
        }
        source->grains.clear();
        view->tint_by(Yantra::Granular::TintedBy::USES);
        EXPECT_NO_THROW(tick(3));
    }

    TEST_F(GrainViewTest, TheSpaceIsFlatOrInDepthByCallAndPointingAtAGrainFromCodeIsHarmlessWhereverItPoints)
    {
        EXPECT_TRUE(view->depth());
        view->set_depth(false);
        EXPECT_FALSE(view->depth());
        tick(3);
        view->set_depth(true);
        EXPECT_TRUE(view->depth());
        tick(3);

        const size_t grains = named("grains")->size();
        view->point_at(0);
        tick(3);
        view->point_at(grains - 1);
        tick(3);
        view->point_at(grains + 1000);
        EXPECT_NO_THROW(tick(3)) << "a number past the grains stands no cards";
        view->point_at(std::nullopt);
        tick(3);
    }

    TEST_F(GrainViewTest, ItOpensWithEveryAxisBoundToAValueTheScatterReadsSoTheFirstDragIsHeard)
    {
        using Yantra::Granular::ScatterQuantity;
        EXPECT_EQ(view->bound(0), ScatterQuantity::SPACED);
        EXPECT_EQ(view->bound(1), ScatterQuantity::WEIGHED);
        EXPECT_EQ(view->bound(2), ScatterQuantity::SHAPED);
        ASSERT_EQ(view->scatter()->steps.size(), 3U);
        EXPECT_EQ(static_cast<ScatterQuantity>(view->scatter()->steps[0].quantity), ScatterQuantity::SPACED);
        EXPECT_EQ(static_cast<ScatterQuantity>(view->scatter()->steps[1].quantity), ScatterQuantity::WEIGHED);
        EXPECT_EQ(static_cast<ScatterQuantity>(view->scatter()->steps[2].quantity), ScatterQuantity::SHAPED);

        ASSERT_TRUE(measured());
        const auto before = *view->spot(6);
        ASSERT_TRUE(view->move(6, { before.x + 0.3F, before.y, before.z }));

        EXPECT_TRUE(own(6, ScatterQuantity::SPACED).has_value()) << "dragging across wrote what the scatter reads";
        EXPECT_NEAR(view->spot(6)->x, before.x + 0.3F, 1e-4F);
    }

    TEST_F(GrainViewTest, MovingAGrainOnAnAxisBoundToAQuantityWritesTheValueThePlaceStandsForAndNothingElse)
    {
        using Yantra::Granular::ScatterQuantity;
        ASSERT_TRUE(measured());
        view->set_grain(0.08, 0.04);
        view->bind(0, ScatterQuantity::SPACED);
        view->bind(1, ScatterQuantity::SHAPED);
        view->bind(2, std::nullopt);
        EXPECT_EQ(view->bound(0), ScatterQuantity::SPACED);
        EXPECT_EQ(view->bound(1), ScatterQuantity::SHAPED);
        EXPECT_EQ(view->bound(2), std::nullopt) << "the axis in depth is placed by where a grain lies in the sound";

        ASSERT_TRUE(view->move(3, { 0.0F, 0.5F, 0.7F }));

        EXPECT_NEAR(*own(3, ScatterQuantity::SPACED), 0.5 * 2.0 * 0.08, 1e-9) << "from 0 at one edge to two grain lengths at the other";
        EXPECT_NEAR(*own(3, ScatterQuantity::SHAPED), 0.75, 1e-9);
        EXPECT_EQ(own(3, ScatterQuantity::SPREAD), std::nullopt);
        EXPECT_EQ(own(2, ScatterQuantity::SPACED), std::nullopt) << "no other grain is touched";
        EXPECT_NEAR(view->spot(3)->x, 0.0F, 1e-5F);
        EXPECT_NEAR(view->spot(3)->y, 0.5F, 1e-5F);
    }

    TEST_F(GrainViewTest, AGrainIsHeldInsideTheBoxAndTheFlatSpaceHasNoDepthToMoveIn)
    {
        using Yantra::Granular::ScatterQuantity;
        ASSERT_TRUE(measured());
        view->bind(0, ScatterQuantity::WEIGHED);
        view->bind(1, std::nullopt);
        view->bind(2, ScatterQuantity::SPLICED);

        ASSERT_TRUE(view->move(1, { 5.0F, -9.0F, 3.0F }));
        EXPECT_NEAR(*own(1, ScatterQuantity::WEIGHED), 2.0, 1e-9) << "the far edge, not past it";
        EXPECT_NEAR(*own(1, ScatterQuantity::SPLICED), 2.0 * 0.08, 1e-9);

        view->set_depth(false);
        tick(3);
        ASSERT_TRUE(view->move(2, { 0.0F, 0.0F, 0.9F }));
        EXPECT_EQ(own(2, ScatterQuantity::SPLICED), std::nullopt) << "nothing is written for an axis the flat space does not show";
        EXPECT_EQ(view->spot(2)->z, 0.0F);
    }

    TEST_F(GrainViewTest, ANumberPastTheGrainsIsRefusedAndReleasingItIsHarmless)
    {
        ASSERT_TRUE(measured());
        const size_t grains = named("grains")->size();
        EXPECT_FALSE(view->move(grains, { 0.0F, 0.0F, 0.0F }));
        EXPECT_FALSE(view->move(grains + 1000, { 0.0F, 0.0F, 0.0F }));
        EXPECT_EQ(view->spot(grains), std::nullopt);
        EXPECT_NO_THROW(view->release({ grains, grains + 1000 }));
        view->bind(7, Yantra::Granular::ScatterQuantity::SPACED);
        EXPECT_EQ(view->bound(7), std::nullopt) << "an axis that is not one is not bound";
    }

    TEST_F(GrainViewTest, AMeasureAxisMovesByOffsetAndNothingIsWrittenToTheGrain)
    {
        using Yantra::Granular::ScatterQuantity;
        ASSERT_TRUE(measured());
        view->bind(0, std::nullopt);
        view->bind(1, std::nullopt);
        view->bind(2, std::nullopt);
        const auto before = *view->spot(4);

        ASSERT_TRUE(view->move(4, { -0.25F, before.y, before.z }));

        EXPECT_NEAR(view->spot(4)->x, -0.25F, 1e-5F);
        EXPECT_NEAR(view->spot(4)->y, before.y, 1e-5F);
        for (const auto quantity : { ScatterQuantity::SPACED, ScatterQuantity::SPLICED, ScatterQuantity::SPREAD,
                 ScatterQuantity::TRAILED, ScatterQuantity::SHAPED, ScatterQuantity::WEIGHED }) {
            EXPECT_EQ(own(4, quantity), std::nullopt) << "moving from a measure's place changes no sound";
        }
    }

    TEST_F(GrainViewTest, AGrainHandedOverKeepsItsPlaceWhateverTheMeasureNowSaysAndReleaseGivesItBack)
    {
        ASSERT_TRUE(measured());
        view->bind(0, std::nullopt);
        view->bind(1, std::nullopt);
        const auto first = *view->spot(5);
        ASSERT_TRUE(view->move(5, { 0.6F, first.y, first.z }, true));
        EXPECT_NEAR(view->spot(5)->x, 0.6F, 1e-5F);

        view->browse()->measures[0].by = Yantra::MeasuredBy::ENERGY;
        view->browse()->measures[0].energy = Yantra::EnergyMethod::ZERO_CROSSING;
        for (int tries = 0; tries < 100; ++tries) {
            tick(1);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ASSERT_TRUE(view->spot(5).has_value());
        EXPECT_NEAR(view->spot(5)->x, 0.6F, 1e-5F) << "the measure no longer places it";

        ASSERT_TRUE(view->move(5, { 0.1F, first.y, first.z }));
        EXPECT_NEAR(view->spot(5)->x, 0.1F, 1e-5F);

        view->release({ 5 });
        EXPECT_NE(view->spot(5)->x, 0.1F) << "the measure places it again";
    }

    TEST_F(GrainViewTest, ReleasingGrainsLetsGoOfTheValuesTheyOwnForTheBoundQuantitiesAndOfNoOthers)
    {
        using Yantra::Granular::ScatterQuantity;
        ASSERT_TRUE(measured());
        view->bind(0, ScatterQuantity::SPACED);
        ASSERT_TRUE(view->move(2, { 0.2F, 0.0F, 0.0F }));
        (*view->grains())[2].set(Yantra::Granular::own_value(ScatterQuantity::TRAILED), 0.3);
        ASSERT_TRUE(own(2, ScatterQuantity::SPACED).has_value());

        view->release({ 2 });

        const auto spacing = own(2, ScatterQuantity::SPACED);
        EXPECT_TRUE(!spacing || !std::isfinite(*spacing)) << "what the scatter reads as no value";
        EXPECT_NEAR(*own(2, ScatterQuantity::TRAILED), 0.3, 1e-12) << "a quantity no axis is bound to is left as it was";
    }

    TEST_F(GrainViewTest, TheStageBindsAngleToThePlaceRoundTheOutputsAndDistanceToWeightAndGivesTheBindingsBack)
    {
        using Yantra::Granular::ScatterQuantity;
        ASSERT_TRUE(measured());
        view->bind(0, ScatterQuantity::SHAPED);
        view->as_stage(true);
        EXPECT_TRUE(view->staged());
        EXPECT_EQ(view->bound(0), ScatterQuantity::SPREAD);
        EXPECT_EQ(view->bound(1), ScatterQuantity::WEIGHED);
        EXPECT_EQ(view->bound(2), ScatterQuantity::SPACED);

        ASSERT_TRUE(view->move(6, { 0.0F, 0.5F, 0.0F }));

        EXPECT_NEAR(*own(6, ScatterQuantity::WEIGHED), 1.0, 1e-6) << "half way out is the weight 1";
        EXPECT_NEAR(*own(6, ScatterQuantity::SPREAD), 0.25, 1e-6) << "straight up is a quarter of the way round the outputs";
        EXPECT_NEAR(view->spot(6)->x, 0.0F, 1e-5F);
        EXPECT_NEAR(view->spot(6)->y, 0.5F, 1e-5F);

        view->as_stage(false);
        EXPECT_FALSE(view->staged());
        EXPECT_EQ(view->bound(0), ScatterQuantity::SHAPED) << "the binding it had before";
    }

    TEST_F(GrainViewTest, AnAngleOnTheStageIsAPlaceFromNothingUpToButNotIncludingOneWholeTurn)
    {
        using Yantra::Granular::ScatterQuantity;
        ASSERT_TRUE(measured());
        view->as_stage(true);

        ASSERT_TRUE(view->move(0, { -0.5F, 0.0F, 0.0F }));
        EXPECT_NEAR(*own(0, ScatterQuantity::SPREAD), 0.5, 1e-6);
        ASSERT_TRUE(view->move(0, { 0.0F, -0.5F, 0.0F }));
        EXPECT_NEAR(*own(0, ScatterQuantity::SPREAD), 0.75, 1e-6) << "below is three quarters round, not a negative turn";
        ASSERT_TRUE(view->move(0, { 0.0F, 0.0F, 0.0F }));
        EXPECT_NEAR(*own(0, ScatterQuantity::WEIGHED), 0.0, 1e-9);
        EXPECT_GE(*own(0, ScatterQuantity::SPREAD), 0.0);
        EXPECT_LT(*own(0, ScatterQuantity::SPREAD), 1.0);
    }

    TEST_F(GrainViewTest, ConnectingGrainsKeepsTheStretchOfTheOneConnectedToOnTheOneItLeavesAndOnceIsEnough)
    {
        ASSERT_TRUE(measured());
        const auto list = view->grains();
        const auto target = (*list)[7].covered();

        ASSERT_TRUE(view->connect(2, 7));
        ASSERT_TRUE(view->connect(2, 7));
        ASSERT_TRUE(view->connect(2, 9));

        const auto* kept = (*list)[2].get(Yantra::connected_to());
        ASSERT_NE(kept, nullptr);
        ASSERT_EQ(kept->size(), 2U) << "the same connection twice is one";
        EXPECT_EQ(kept->front(), (std::pair<uint64_t, uint64_t> { target.start_coordinates[0], target.end_coordinates[0] }));
        EXPECT_EQ((*list)[7].get(Yantra::connected_to()), nullptr) << "a connection leads one way";
    }

    TEST_F(GrainViewTest, ConnectingToANumberPastTheGrainsIsRefusedAndDisconnectingTakesTheConnectionsAway)
    {
        ASSERT_TRUE(measured());
        const size_t grains = view->grains()->size();
        EXPECT_FALSE(view->connect(0, grains));
        EXPECT_FALSE(view->connect(grains + 5, 0));
        EXPECT_EQ((*view->grains())[0].get(Yantra::connected_to()), nullptr);

        ASSERT_TRUE(view->connect(0, 1));
        ASSERT_TRUE(view->connect(3, 4));
        view->disconnect({ 0, grains + 9 });

        EXPECT_TRUE((*view->grains())[0].get(Yantra::connected_to())->empty());
        EXPECT_EQ((*view->grains())[3].get(Yantra::connected_to())->size(), 1U) << "a grain not named keeps its connections";
    }

    TEST_F(GrainViewTest, ConnectNearestConnectsEachGrainNamedToItsNearestByTheMeasuresAndNoOthers)
    {
        ASSERT_TRUE(measured());
        view->connect_nearest({ 4, 5 }, 3);

        for (const size_t number : { size_t { 4 }, size_t { 5 } }) {
            const auto* kept = (*view->grains())[number].get(Yantra::connected_to());
            ASSERT_NE(kept, nullptr) << number;
            EXPECT_EQ(kept->size(), 3U) << number;
        }
        EXPECT_EQ((*view->grains())[6].get(Yantra::connected_to()), nullptr);

        const auto* of_four = (*view->grains())[4].get(Yantra::connected_to());
        const auto own = (*view->grains())[4].covered();
        for (const auto& stretch : *of_four) {
            EXPECT_NE(stretch.first, own.start_coordinates[0]) << "never to itself";
        }
    }

    TEST_F(GrainViewTest, ConnectNearestAsksForMoreThanThereAreAndNothingIsWrong)
    {
        ASSERT_TRUE(measured());
        const size_t grains = view->grains()->size();
        view->connect_nearest({ 0 }, grains + 50);
        EXPECT_EQ((*view->grains())[0].get(Yantra::connected_to())->size(), grains - 1) << "every other grain, no more";
        EXPECT_NO_THROW(view->connect_nearest({}, 3));
        EXPECT_NO_THROW(view->connect_nearest({ grains + 3 }, 3));
    }

    TEST_F(GrainViewTest, ConnectionsDrawWithoutASpaceWindowAndWhenGrainsGoAway)
    {
        ASSERT_TRUE(measured());
        view->connect(0, 1);
        EXPECT_NO_THROW(tick(3));
        source->grains.clear();
        EXPECT_NO_THROW(tick(3));
    }

    TEST_F(GrainViewTest, AxisButtonsSayWhatEachAxisIsPlacedByAndFollowTheBindingsFromCodeToo)
    {
        using Yantra::Granular::ScatterQuantity;
        tick(3);
        EXPECT_TRUE(label_starting("across: own SPACED"));
        EXPECT_TRUE(label_starting("up: own WEIGHED"));
        EXPECT_TRUE(label_starting("depth: own SHAPED"));
        EXPECT_TRUE(label_starting("as stage"));

        view->bind(0, std::nullopt);
        tick(3);
        EXPECT_FALSE(label_starting("across: own SPACED"));
        EXPECT_TRUE(label_starting("across: energy RMS")) << "the measure that places it";

        view->as_stage(true);
        tick(3);
        EXPECT_FALSE(label_starting("across:")) << "the sound field binds the axes itself";
        EXPECT_TRUE(label_starting("as stage"));
    }

    TEST_F(GrainViewTest, WalkingAlongConnectionsMakesAListFromTheGrainStartedAtAndUsesIt)
    {
        ASSERT_TRUE(measured());
        const auto list = view->grains();
        ASSERT_TRUE(view->connect(5, 9));
        ASSERT_TRUE(view->connect(9, 2));
        ASSERT_TRUE(view->connect(2, 5));
        const auto first = (*list)[5].covered();

        const auto walked = view->walk(5, 7);

        ASSERT_NE(walked, nullptr);
        EXPECT_EQ(walked->size(), 7U) << "round the cycle, as many as asked for";
        EXPECT_EQ((*walked)[0].covered().start_coordinates[0], first.start_coordinates[0]) << "from the grain given";
        EXPECT_EQ((*walked)[1].covered().start_coordinates[0], (*list)[9].covered().start_coordinates[0]);
        EXPECT_EQ(view->grains(), walked) << "the walk is the list now used";
        EXPECT_EQ(named("walk"), walked);

        const auto again = view->walk(5, 3);
        EXPECT_EQ(named("walk"), again) << "a list named walk is made again in its place";
        EXPECT_EQ(again->size(), 3U);
    }

    TEST_F(GrainViewTest, AWalkEndsWhereAGrainConnectsToNoneAndANumberPastTheGrainsMakesNothing)
    {
        ASSERT_TRUE(measured());
        ASSERT_TRUE(view->connect(1, 2));
        const auto walked = view->walk(1, 10);
        ASSERT_NE(walked, nullptr);
        EXPECT_EQ(walked->size(), 2U);

        view->use(named("grains"));
        EXPECT_EQ(view->walk(view->grains()->size(), 5), nullptr);
        EXPECT_EQ(view->walk(0, 5)->size(), 1U) << "a grain with no connection is a walk of one";
    }

    TEST_F(GrainViewTest, ARectangleAcrossTheWholeWindowSelectsEveryGrainAndOneAroundNoneSelectsNone)
    {
        ASSERT_TRUE(measured());
        const size_t grains = view->grains()->size();

        view->select_within({ -1.0F, -1.0F }, { 1.0F, 1.0F });
        EXPECT_EQ(view->selected().size(), grains);

        view->select_within({ 0.99F, 0.99F }, { 1.0F, 1.0F });
        EXPECT_TRUE(view->selected().empty()) << "a rectangle that holds no point replaces the selection with nothing";
    }

    TEST_F(GrainViewTest, ARectangleAddsToTheSelectionWhenAskedAndReplacesItWhenNot)
    {
        ASSERT_TRUE(measured());
        view->select({ 8 });

        view->select_within({ 0.999F, 0.999F }, { 1.0F, 1.0F }, true);
        EXPECT_EQ(view->selected(), (std::vector<size_t> { 8 })) << "adding nothing keeps what was selected";

        view->select_within({ -1.0F, -1.0F }, { 1.0F, 1.0F }, true);
        EXPECT_EQ(view->selected().size(), view->grains()->size());

        view->select_within({ 0.999F, 0.999F }, { 1.0F, 1.0F });
        EXPECT_TRUE(view->selected().empty());
    }

    TEST_F(GrainViewTest, AMiddleDragTurnsTheSpaceAboutItsPointShiftPansItAndTheWheelGoesNearer)
    {
        const auto space_window = std::make_shared<ScriptedWindow>(900U, 800U);
        Portal::Forma::SurfaceConfig config;
        config.window = space_window;
        config.name = "grain_space_test";
        config.detach_on_close = false;
        auto space = Portal::Forma::create_surface(std::move(config));
        view.reset();
        view = std::make_unique<GrainView>(frames.scheduler, buffer_manager, source, *surface, space);
        tick(4);
        ASSERT_TRUE(space.view().has_value());
        const auto eye_of = [](const Kinesis::ViewTransform& seen) { return glm::vec3(glm::inverse(seen.view)[3]); };
        const auto turn_of = [](const Kinesis::ViewTransform& seen) { return glm::mat3(glm::inverse(seen.view)); };
        const auto opening = *space.view();

        space_window->move_to_ndc({ 0.0F, 0.0F });
        space_window->press(IO::MouseButtons::Middle);
        space_window->move_to_ndc({ 0.3F, 0.2F });
        space_window->release(IO::MouseButtons::Middle);
        tick();
        const auto turned = *space.view();
        EXPECT_NE(turn_of(turned), turn_of(opening)) << "the space turned";
        EXPECT_NEAR(glm::length(eye_of(turned)), glm::length(eye_of(opening)), 1e-3F) << "about its point, so as far from it as before";

        space_window->scroll(0.0, 3.0);
        tick();
        const auto nearer = *space.view();
        EXPECT_LT(glm::length(eye_of(nearer)), glm::length(eye_of(turned)));
        EXPECT_EQ(turn_of(nearer), turn_of(turned)) << "the wheel does not turn it";

        space_window->move_to_ndc({ 0.0F, 0.0F });
        space_window->press(IO::MouseButtons::Middle, IO::Modifiers::Shift);
        space_window->move_to_ndc({ 0.3F, 0.2F });
        space_window->release(IO::MouseButtons::Middle, IO::Modifiers::Shift);
        tick();
        const auto panned = *space.view();
        EXPECT_EQ(turn_of(panned), turn_of(nearer)) << "a pan keeps the way it faces";
        EXPECT_NE(eye_of(panned), eye_of(nearer)) << "and moves the eye";
    }

    TEST_F(GrainViewTest, RenderNamesItsLaneAsARunOfTheOperationDoes)
    {
        std::string kept;
        view.reset();
        view = std::make_unique<GrainView>(frames.scheduler, buffer_manager, source, *surface,
            [&kept](std::shared_ptr<Kakshya::DynamicSoundStream>, std::string name) { kept = std::move(name); });
        tick(3);
        ASSERT_TRUE(view->grains());

        view->render();
        for (int tries = 0; tries < 400 && kept.empty(); ++tries) {
            tick(1);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        EXPECT_EQ(kept, "take ScatterTransformer");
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

    class GrainStageTest : public FormaRigTest {
    protected:
        using Stage = Yantra::Granular::GrainStage;
        using Placed = Stage::Placed;

        void SetUp() override
        {
            FormaRigTest::SetUp();
            if (IsSkipped())
                return;
            window = std::make_shared<ScriptedWindow>(1800U, 880U);
            surface.emplace(make_surface("grain_stage"));

            auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
            std::vector<double> samples(48000);
            for (size_t i = 0; i < samples.size(); ++i) {
                samples[i] = 0.4 * std::sin(0.02 * static_cast<double>(i));
            }
            stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(samples) }, 0);
            source = std::make_shared<AudioSource>();
            source->stream = stream;
            source->length = samples.size();
            source->rate = 48000.0;

            cuts = { { 1000, 5000 }, { 30000, 34000 }, { 20000, 24000 } };
            cut_colours = { glm::vec3(0.2F, 0.3F, 0.9F), glm::vec3(0.8F, 0.3F, 0.7F), glm::vec3(0.6F) };
            laid = {
                Placed { { 0, 4000 }, { 1.0, 0.0 }, false, glm::vec3(0.9F, 0.4F, 0.3F), { 1000, 5000 }, 0 },
                Placed { { 2000, 6000 }, { 0.0, 0.5 }, false, glm::vec3(0.3F, 0.8F, 0.4F), { 30000, 34000 }, 1 },
                Placed { { 8000, 12000 }, { 0.5, 0.5 }, true, glm::vec3(0.9F, 0.4F, 0.3F), { 1000, 5000 }, 0 },
                Placed { { 11800, 12000 }, { 1.0, 1.0 }, false, glm::vec3(0.3F, 0.5F, 0.9F), { 20000, 20200 }, 2 },
            };
            sound = std::make_shared<const std::vector<std::vector<double>>>(std::vector<std::vector<double>>(2, std::vector<double>(12000, 0.25)));

            stage = std::make_shared<Stage>(*surface, source,
                [this] {
                    ++voices_asked;
                    return std::vector<std::optional<std::pair<Yantra::Common::Stretch, uint64_t>>> {};
                },
                [this] {
                    ++laid_asked;
                    return std::tuple { laid, uint64_t { 12000 }, std::optional<uint64_t> {}, sound };
                },
                [this] {
                    ++cut_asked;
                    return std::pair { cuts, cut_colours };
                },
                [] { return std::optional<uint64_t> {}; });
            stage->sought = [this](uint64_t frame) { sought.push_back(frame); };
            stage->taken = [this](size_t number) { taken.push_back(number); };
            stage->selected = [this] { ++selections; };
            stage->build({ .min = { -0.95F, -0.95F }, .max = { 0.55F, 0.95F } });
            tick();
        }

        void TearDown() override
        {
            if (stage)
                stage->clear();
            stage.reset();
            source.reset();
            surface.reset();
            FormaRigTest::TearDown();
        }

        void tick() { frames.tick(2); }

        [[nodiscard]] Kinesis::AABB2D part(Stage::Part which) const { return stage->area(which).value(); }

        /** A point across a part by a share of what frames of its own the stage shows, and up it by a share. */
        [[nodiscard]] glm::vec2 at(Stage::Part which, double frame, double of, float up) const
        {
            const auto box = part(which);
            return { box.min.x + box.width() * static_cast<float>(frame / of), box.min.y + box.height() * up };
        }

        void press_at(glm::vec2 ndc, IO::Modifiers mods = IO::Modifiers::None)
        {
            window->move_to_ndc(ndc);
            window->press(IO::MouseButtons::Left, mods);
            window->release(IO::MouseButtons::Left, mods);
            tick();
        }

        std::optional<Portal::Forma::Surface> surface;
        std::shared_ptr<AudioSource> source;
        std::shared_ptr<Stage> stage;
        std::vector<Yantra::Common::Stretch> cuts;
        std::vector<glm::vec3> cut_colours;
        std::vector<Placed> laid;
        std::shared_ptr<const std::vector<std::vector<double>>> sound;
        std::vector<uint64_t> sought;
        std::vector<size_t> taken;
        int voices_asked {};
        int laid_asked {};
        int cut_asked {};
        int selections {};
    };

    TEST(GrainRampTest, TheRampRunsFromDeepBlueToPalePinkSmoothlyAndOutsideItIsTheNearerEnd)
    {
        using Yantra::Granular::grain_ramp;
        EXPECT_NE(grain_ramp(0.0F), grain_ramp(1.0F));
        EXPECT_EQ(grain_ramp(-3.0F), grain_ramp(0.0F));
        EXPECT_EQ(grain_ramp(5.0F), grain_ramp(1.0F));
        EXPECT_GT(grain_ramp(0.0F).b, grain_ramp(0.0F).r) << "it begins blue";
        EXPECT_GT(grain_ramp(1.0F).r, 0.9F) << "and ends pale";
        for (float t = 0.0F; t < 0.99F; t += 0.01F) {
            EXPECT_LT(glm::distance(grain_ramp(t), grain_ramp(t + 0.01F)), 0.1F) << t;
        }
    }

    TEST_F(GrainStageTest, ThePartsLieTopToBottomInsideTheBoxAndAcrossTheSameWidth)
    {
        const auto wave = part(Stage::Part::Waveform);
        const auto cut = part(Stage::Part::Cuts);
        const auto ribbons = part(Stage::Part::Ribbons);
        const auto placed = part(Stage::Part::Laid);
        const auto outputs = part(Stage::Part::Outputs);

        EXPECT_GE(wave.min.y, cut.max.y - 1e-5F);
        EXPECT_GE(cut.min.y, ribbons.max.y - 1e-5F);
        EXPECT_GE(ribbons.min.y, placed.max.y - 1e-5F);
        EXPECT_GE(placed.min.y, outputs.max.y - 1e-5F);
        EXPECT_GE(outputs.min.y, -0.95F - 1e-5F);
        EXPECT_LE(wave.max.y, 0.95F + 1e-5F);
        for (const auto& one : { wave, cut, ribbons, placed, outputs }) {
            EXPECT_NEAR(one.min.x, wave.min.x, 1e-5F);
            EXPECT_NEAR(one.max.x, wave.max.x, 1e-5F);
            EXPECT_GT(one.height(), 0.0F);
        }
        EXPECT_GT(ribbons.height(), 0.0F) << "the ribbons have room to run from one strip to the other";
    }

    TEST_F(GrainStageTest, EveryDrawAsksForTheVoicesTheScatterAndTheCutAndAClearedStageAsksForNothing)
    {
        const int voices = voices_asked;
        const int scatters = laid_asked;
        const int cut = cut_asked;
        stage->draw();
        EXPECT_EQ(voices_asked, voices + 1);
        EXPECT_EQ(laid_asked, scatters + 1);
        EXPECT_EQ(cut_asked, cut + 1);

        const size_t before = surface->layer().size();
        stage->clear();
        EXPECT_FALSE(stage->area(Stage::Part::Waveform));
        EXPECT_LT(surface->layer().size(), before);
        stage->draw();
        EXPECT_EQ(laid_asked, scatters + 1) << "a cleared stage draws nothing";
    }

    TEST_F(GrainStageTest, ALeftPressOnTheWaveformGivesTheFrameUnderItAndOnTheCutsOrAnOutputGivesNone)
    {
        press_at(at(Stage::Part::Waveform, 24000.0, 48000.0, 0.5F));
        ASSERT_EQ(sought.size(), 1U);
        EXPECT_NEAR(static_cast<double>(sought.front()), 24000.0, 600.0);

        press_at(at(Stage::Part::Cuts, 24000.0, 48000.0, 0.5F));
        press_at(at(Stage::Part::Outputs, 3000.0, 12000.0, 0.5F));
        EXPECT_EQ(sought.size(), 1U);
    }

    TEST_F(GrainStageTest, APressOnALaidGrainGivesItsNumberWhicheverRowItStandsInAndNoneWhereNothingLies)
    {
        press_at(at(Stage::Part::Laid, 3000.0, 12000.0, 0.8F));
        press_at(at(Stage::Part::Laid, 3000.0, 12000.0, 0.2F));
        press_at(at(Stage::Part::Laid, 10000.0, 12000.0, 0.8F));
        press_at(at(Stage::Part::Laid, 7000.0, 12000.0, 0.8F));

        ASSERT_EQ(taken.size(), 3U) << "two overlapping grains are in two rows, and the gap holds none";
        EXPECT_EQ(taken[0], 0U);
        EXPECT_EQ(taken[1], 1U);
        EXPECT_EQ(taken[2], 0U) << "a grain laid twice gives the number of the grain it was cut from";
    }

    TEST_F(GrainStageTest, TheWheelZoomsTheWaveformAndAMiddleDragMovesAlongItWithoutLeavingTheSource)
    {
        const auto whole = stage->shown_of_source();
        EXPECT_EQ(whole.first, 0U);
        EXPECT_EQ(whole.second, 48000U);

        window->move_to_ndc(at(Stage::Part::Waveform, 24000.0, 48000.0, 0.5F));
        window->scroll(0.0, 3.0);
        tick();
        if (stage->shown_of_source() == whole) {
            window->scroll(0.0, -6.0);
            tick();
        }
        const auto zoomed = stage->shown_of_source();
        EXPECT_LT(zoomed.second - zoomed.first, whole.second - whole.first);
        EXPECT_LE(zoomed.second, 48000U);
        EXPECT_EQ(stage->shown_of_laid(), (Yantra::Common::Stretch { 0, 12000 })) << "the other part is not zoomed with it";

        const auto box = part(Stage::Part::Waveform);
        window->press(IO::MouseButtons::Middle);
        window->move_to_ndc({ box.center().x - box.width() * 0.4F, box.center().y });
        window->release(IO::MouseButtons::Middle);
        tick();
        const auto moved = stage->shown_of_source();
        EXPECT_EQ(moved.second - moved.first, zoomed.second - zoomed.first) << "a drag moves the view and keeps its width";
        EXPECT_LE(moved.second, 48000U);
    }

    TEST_F(GrainStageTest, ASourceWithNothingCutAndNothingLaidStillDrawsItsWaveform)
    {
        cuts.clear();
        laid.clear();
        sound.reset();
        stage->draw();
        tick();
        EXPECT_TRUE(stage->area(Stage::Part::Waveform));
        press_at(at(Stage::Part::Laid, 3000.0, 12000.0, 0.5F));
        EXPECT_TRUE(taken.empty());
    }

    TEST_F(GrainStageTest, PointingAtAGrainStandsACardBetweenTheStripsAndLeavingItTakesTheCardDown)
    {
        EXPECT_FALSE(stage->card());

        window->move_to_ndc(at(Stage::Part::Laid, 3000.0, 12000.0, 0.8F));
        tick();
        const auto card = stage->card();
        ASSERT_TRUE(card) << "a laid grain";
        EXPECT_LE(card->max.y, part(Stage::Part::Cuts).min.y + 1e-4F);
        EXPECT_GE(card->min.y, part(Stage::Part::Laid).max.y - 1e-4F);

        window->move_to_ndc(at(Stage::Part::Laid, 7000.0, 12000.0, 0.8F));
        tick();
        EXPECT_FALSE(stage->card()) << "the gap between grains has none";

        window->move_to_ndc(at(Stage::Part::Cuts, 2000.0, 48000.0, 0.8F));
        tick();
        EXPECT_TRUE(stage->card()) << "a cut grain has one too";

        window->move_to_ndc(at(Stage::Part::Waveform, 24000.0, 48000.0, 0.5F));
        tick();
        EXPECT_FALSE(stage->card());
    }

    TEST_F(GrainStageTest, ACardStaysInsideTheStageEvenForAGrainAtItsEdge)
    {
        window->move_to_ndc(at(Stage::Part::Laid, 11900.0, 12000.0, 0.2F));
        tick();
        const auto card = stage->card();
        ASSERT_TRUE(card);
        const auto box = part(Stage::Part::Laid);
        EXPECT_LE(card->max.x, box.max.x + 1e-4F);
        EXPECT_GE(card->min.x, box.min.x - 1e-4F);
    }

    TEST_F(GrainStageTest, APressKeepsTheCardOfALaidGrainUntilAPressWhereNoneLies)
    {
        press_at(at(Stage::Part::Laid, 3000.0, 12000.0, 0.8F));
        window->move_to_ndc(at(Stage::Part::Waveform, 24000.0, 48000.0, 0.5F));
        tick();
        EXPECT_TRUE(stage->card()) << "the card of the grain pressed stays while the pointer is elsewhere";

        press_at(at(Stage::Part::Laid, 7000.0, 12000.0, 0.8F));
        window->move_to_ndc(at(Stage::Part::Waveform, 24000.0, 48000.0, 0.5F));
        tick();
        EXPECT_FALSE(stage->card());
    }

    TEST_F(GrainStageTest, ASelectedGrainKeepsItsCardAsACutOnceNoGrainIsLaidFromItAndAZoomedInGrainStillTakesPresses)
    {
        press_at(at(Stage::Part::Laid, 3000.0, 12000.0, 0.8F));
        ASSERT_EQ(taken.size(), 1U);
        window->move_to_ndc(at(Stage::Part::Waveform, 24000.0, 48000.0, 0.5F));
        std::erase_if(laid, [](const Placed& grain) { return std::get<5>(grain) == 0; });
        stage->draw();
        EXPECT_TRUE(stage->card()) << "the grain is still cut from the source, so its card stands";
        EXPECT_EQ(stage->selection(), (std::vector<size_t> { 0 }));

        laid.insert(laid.begin(), Placed { { 0, 4000 }, { 1.0, 0.0 }, false, glm::vec3(0.9F, 0.4F, 0.3F), { 1000, 5000 }, 0 });
        window->move_to_ndc(at(Stage::Part::Laid, 1000.0, 12000.0, 0.8F));
        window->scroll(0.0, 6.0);
        tick();
        if (stage->shown_of_laid().second - stage->shown_of_laid().first >= 12000) {
            window->scroll(0.0, -12.0);
            tick();
        }
        const auto shown = stage->shown_of_laid();
        ASSERT_LT(shown.second - shown.first, 12000U);
        const size_t before = taken.size();
        const auto box = part(Stage::Part::Laid);
        const double across = (1000.0 - static_cast<double>(shown.first)) / static_cast<double>(shown.second - shown.first);
        press_at({ box.min.x + box.width() * static_cast<float>(across), box.min.y + box.height() * 0.8F });
        ASSERT_EQ(taken.size(), before + 1) << "zoomed in, a press on a grain wide enough to be drawn as its window is still taken";
        EXPECT_EQ(taken.back(), 0U);
    }

    TEST_F(GrainStageTest, APressSelectsAGrainInEitherStripAndOneWhereNoneLiesClearsTheSelection)
    {
        press_at(at(Stage::Part::Laid, 3000.0, 12000.0, 0.8F));
        EXPECT_EQ(stage->selection(), (std::vector<size_t> { 0 }));
        EXPECT_EQ(selections, 1);

        press_at(at(Stage::Part::Cuts, 31000.0, 48000.0, 0.5F));
        EXPECT_EQ(stage->selection(), (std::vector<size_t> { 1 })) << "a cut grain is selected in place of the one before";

        press_at(at(Stage::Part::Cuts, 10000.0, 48000.0, 0.5F));
        EXPECT_TRUE(stage->selection().empty());
        EXPECT_EQ(selections, 3);

        press_at(at(Stage::Part::Laid, 7000.0, 12000.0, 0.8F));
        EXPECT_EQ(selections, 3) << "clearing nothing is no change";
    }

    TEST_F(GrainStageTest, AHeldShiftAddsAGrainToTheSelectionAndTakesOneAwayThatIsThere)
    {
        press_at(at(Stage::Part::Laid, 3000.0, 12000.0, 0.8F));
        press_at(at(Stage::Part::Cuts, 31000.0, 48000.0, 0.5F), IO::Modifiers::Shift);
        EXPECT_EQ(stage->selection(), (std::vector<size_t> { 0, 1 }));
        EXPECT_EQ(taken.size(), 1U) << "only a plain press on a laid grain sounds it";

        press_at(at(Stage::Part::Cuts, 2000.0, 48000.0, 0.5F), IO::Modifiers::Shift);
        EXPECT_EQ(stage->selection(), (std::vector<size_t> { 1 }));

        press_at(at(Stage::Part::Cuts, 10000.0, 48000.0, 0.5F), IO::Modifiers::Shift);
        EXPECT_EQ(stage->selection(), (std::vector<size_t> { 1 })) << "a shift press where none lies keeps the selection";
    }

    TEST_F(GrainStageTest, ADragAlongAStripSelectsEveryGrainItCrossesWhicheverStripItIsIn)
    {
        window->move_to_ndc(at(Stage::Part::Laid, 500.0, 12000.0, 0.8F));
        window->press(IO::MouseButtons::Left);
        window->move_to_ndc(at(Stage::Part::Laid, 9000.0, 12000.0, 0.8F));
        window->release(IO::MouseButtons::Left);
        tick();
        EXPECT_EQ(stage->selection(), (std::vector<size_t> { 0, 1 })) << "three grains are crossed, two of them cut from the same one";

        window->move_to_ndc(at(Stage::Part::Cuts, 19000.0, 48000.0, 0.5F));
        window->press(IO::MouseButtons::Left);
        window->move_to_ndc(at(Stage::Part::Cuts, 40000.0, 48000.0, 0.5F));
        window->release(IO::MouseButtons::Left);
        tick();
        EXPECT_EQ(stage->selection(), (std::vector<size_t> { 1, 2 }));

        window->move_to_ndc(at(Stage::Part::Cuts, 19000.0, 48000.0, 0.5F));
        window->press(IO::MouseButtons::Left);
        window->move_to_ndc(at(Stage::Part::Cuts, 19000.0 + 20.0, 48000.0, 0.5F));
        window->release(IO::MouseButtons::Left);
        tick();
        EXPECT_TRUE(stage->selection().empty()) << "a drag of a few pixels is a press where none lies";
    }

    TEST_F(GrainStageTest, SelectingFromCodeIsHeardAboutAndNumbersPastTheCutAreDropped)
    {
        stage->select({ 2, 0 });
        EXPECT_EQ(stage->selection(), (std::vector<size_t> { 0, 2 }));
        EXPECT_EQ(selections, 1);
        EXPECT_TRUE(stage->card()) << "the card of the one selected last stands";

        stage->select({ 9 });
        stage->draw();
        EXPECT_TRUE(stage->selection().empty());
        EXPECT_FALSE(stage->card());

        stage->select({});
        EXPECT_FALSE(stage->card());
    }

    TEST_F(GrainStageTest, TheSelectionSurvivesBeingLaidOutAgain)
    {
        stage->select({ 1 });
        stage->build({ .min = { -0.9F, -0.9F }, .max = { 0.4F, 0.9F } });
        EXPECT_EQ(stage->selection(), (std::vector<size_t> { 1 }));
        EXPECT_TRUE(stage->card());
    }

} // namespace
} // namespace MayaFlux::Test
