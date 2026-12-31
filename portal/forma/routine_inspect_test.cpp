#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kriya/Chain.hpp"
#include "MayaFlux/Kriya/Tasks.hpp"
#include "MayaFlux/Portal/Forma/Inspect/RoutineInspect.hpp"
#include "MayaFlux/Portal/Forma/Internal/TextSlice.hpp"
#include "MayaFlux/Portal/Text/TextRun.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

namespace {

    using Token = Vruta::ProcessingToken;
    using Names = std::vector<std::string>;

    std::string routine_text(const AccessorTree& tree, std::string_view name)
    {
        const auto found = std::ranges::find(tree.values, name, &Accessor::name);
        return found == tree.values.end() ? "(absent)" : found->text();
    }

    Names routine_names(const Forma::Diagram& diagram)
    {
        Names out;
        for (const auto& box : diagram.boxes)
            out.push_back(box.name);
        return out;
    }

    /** The boxes that say they are marked now. */
    std::vector<size_t> routine_marks(const Forma::Diagram& diagram)
    {
        std::vector<size_t> out;
        for (size_t i = 0; i < diagram.boxes.size(); ++i) {
            if (diagram.boxes[i].marked && diagram.boxes[i].marked())
                out.push_back(i);
        }
        return out;
    }

    std::vector<std::pair<size_t, size_t>> routine_joins(const Forma::Diagram& diagram)
    {
        std::vector<std::pair<size_t, size_t>> out;
        for (const auto& wire : diagram.wires)
            out.emplace_back(wire.from, wire.to);
        std::ranges::sort(out);
        return out;
    }

    class RoutineTreeTest : public ::testing::Test {
    protected:
        void run_seconds(double seconds) { scheduler->process_token(Token::SAMPLE_ACCURATE, scheduler->seconds_to_samples(seconds)); }

        std::shared_ptr<Vruta::TaskScheduler> scheduler = std::make_shared<Vruta::TaskScheduler>(48000);
    };

}

TEST_F(RoutineTreeTest, AChainIsItsStepsWithTheOneItIsAtMarked)
{
    bool open = false;
    Kriya::EventChain chain(scheduler);
    chain.then([] { }, 0.01).when([&open] { return open; }, [] { }).then([] { }).then([] { }, 0.5).start();

    const auto diagram = Forma::routine_diagram(chain.routine());
    EXPECT_EQ(routine_names(diagram), (Names { "0.01 s", "waits", "at once", "0.5 s" }));
    EXPECT_EQ(routine_joins(diagram), (std::vector<std::pair<size_t, size_t>> { { 0, 1 }, { 1, 2 }, { 2, 3 } }));
    EXPECT_FALSE(diagram.down);

    run_seconds(0.001);
    EXPECT_EQ(routine_marks(diagram), std::vector<size_t> { 0 });
    run_seconds(0.02);
    EXPECT_EQ(routine_marks(diagram), std::vector<size_t> { 1 });
    open = true;
    run_seconds(0.01);
    EXPECT_EQ(routine_marks(diagram), std::vector<size_t> { 3 });

    chain.cancel();
    EXPECT_TRUE(routine_marks(diagram).empty());
    EXPECT_EQ(routine_text(Forma::routine_tree(chain.routine()), "step"), "ended");
}

TEST_F(RoutineTreeTest, LanesLeaveTheirStepAndMeetWhereTheChainWaitsForThem)
{
    Kriya::EventChain chain(scheduler);
    chain.parallel({ [](Kriya::EventChain& lane) { lane.then([] { }, 0.1).then([] { }, 0.2); },
                       [](Kriya::EventChain& lane) { lane.then([] { }, 0.3); } })
        .then([] { }, 1.0)
        .start();

    run_seconds(0.15);

    const auto diagram = Forma::routine_diagram(chain.routine());
    EXPECT_EQ(routine_names(diagram), (Names { "at once", "0.1 s", "0.2 s", "0.3 s", "waits", "1 s" }));
    EXPECT_EQ(routine_joins(diagram), (std::vector<std::pair<size_t, size_t>> { { 0, 1 }, { 0, 3 }, { 1, 2 }, { 2, 4 }, { 3, 4 }, { 4, 5 } }));
    EXPECT_EQ(routine_marks(diagram), (std::vector<size_t> { 2, 3, 4 })) << "both lanes, and the wait for them";
}

TEST_F(RoutineTreeTest, LanesAreThereFromTheirFirstStartOn)
{
    Kriya::EventChain chain(scheduler);
    chain.then([] { }, 0.05).parallel({ [](Kriya::EventChain& lane) { lane.then([] { }, 0.1); } }).start();
    EXPECT_EQ(routine_names(Forma::routine_diagram(chain.routine())), (Names { "0.05 s", "at once", "waits" }));

    run_seconds(0.1);
    EXPECT_EQ(routine_names(Forma::routine_diagram(chain.routine())), (Names { "0.05 s", "at once", "0.1 s", "waits" }));
}

TEST_F(RoutineTreeTest, TheLanesOfAForkDoNotComeBack)
{
    Kriya::EventChain chain(scheduler);
    chain.fork({ [](Kriya::EventChain& lane) { lane.then([] { }, 0.5); } }).then([] { }, 1.0).start();
    run_seconds(0.1);

    const auto diagram = Forma::routine_diagram(chain.routine());
    EXPECT_EQ(routine_names(diagram), (Names { "at once", "0.5 s", "1 s" }));
    EXPECT_EQ(routine_joins(diagram), (std::vector<std::pair<size_t, size_t>> { { 0, 1 }, { 0, 2 } }));
}

TEST_F(RoutineTreeTest, AChainOfVeryManyStepsIsCutAndGoesDown)
{
    Kriya::EventChain chain(scheduler);
    chain.then([] { }, 0.1).repeat(200).start();
    const auto diagram = Forma::routine_diagram(chain.routine());
    EXPECT_EQ(diagram.boxes.size(), 64U);
    EXPECT_TRUE(diagram.down);
}

TEST_F(RoutineTreeTest, APatternHasItsGapsWithTheOneItWaitsMarkedAndTheValuesSeen)
{
    const auto routine = Kriya::pattern([](uint64_t index) { return static_cast<int>(index) * 10; }, [](int) { },
        std::vector<double> { 0.25, 0.25, 0.5 });
    EXPECT_TRUE(routine_marks(Forma::routine_diagram(routine)).empty()) << "it has not begun";
    scheduler->add_task(routine);
    run_seconds(0.1);

    const auto tree = Forma::routine_tree(routine);
    const auto trace = std::ranges::find(tree.values, "values", &Accessor::name);
    ASSERT_NE(trace, tree.values.end());
    static_cast<void>(trace->numbers());
    run_seconds(0.5);

    const auto diagram = Forma::routine_diagram(routine);
    EXPECT_EQ(routine_names(diagram), (Names { "0.25 s", "0.25 s", "0.5 s" }));
    EXPECT_EQ(routine_marks(diagram), std::vector<size_t> { 2 });
    EXPECT_EQ(routine_text(tree, "step"), "3");
    EXPECT_EQ(routine_text(tree, "value"), "20");
    EXPECT_EQ(routine_text(tree, "wait"), "0.5 s");
    EXPECT_EQ(trace->numbers(), (std::vector<std::vector<double>> { { 0.0, 20.0 } })) << "only what was looked at";
}

TEST_F(RoutineTreeTest, APatternWithNothingToDrawHasNoPlotAndIsRemadeOnceItHas)
{
    bool ready = false;
    const auto routine = Kriya::pattern([](uint64_t index) { return index; }, [](uint64_t) { }, [&ready](uint64_t) { return ready; });
    scheduler->add_task(routine);
    run_seconds(0.01);

    const auto tree = Forma::routine_tree(routine);
    EXPECT_EQ(routine_text(tree, "values"), "(absent)");
    EXPECT_EQ(routine_text(tree, "gaps"), "(absent)");
    EXPECT_FALSE(tree.stale());

    ready = true;
    run_seconds(0.001);
    ready = false;
    EXPECT_TRUE(tree.stale());
    EXPECT_NE(routine_text(tree.remake(), "values"), "(absent)");
    EXPECT_EQ(routine_text(tree, "wait"), "for its condition");
}

TEST_F(RoutineTreeTest, TheSchedulerListsWhatKeepsSomethingAndNoLaneTwice)
{
    Kriya::EventChain chain(scheduler);
    chain.fork({ [](Kriya::EventChain& lane) { lane.then([] { }, 5.0); } }).then([] { }, 5.0).start();
    scheduler->add_task(Kriya::pattern([](uint64_t index) { return index; }, [](uint64_t) { }, std::vector<double> { 0.5 }));
    scheduler->add_task(Kriya::metro(0.5, [] { }));
    const auto line = std::make_shared<Vruta::SoundRoutine>(Kriya::line(0.F, 1.F, 5.F));
    scheduler->add_task(line);
    run_seconds(0.01);

    const auto tree = Forma::tasks_tree(scheduler);
    Names names;
    for (const auto& one : tree.trees) {
        names.push_back(one.name);
        EXPECT_EQ(one.actions.size(), 1U);
    }
    std::ranges::sort(names);
    EXPECT_EQ(names, (Names { "EventChain", "PatternState", "SoundRoutine" })) << "a metro keeps nothing";
    EXPECT_EQ(routine_text(tree, "SAMPLE_ACCURATE"), "5") << "the metro and the lane are counted";
    EXPECT_FALSE(tree.stale());

    chain.cancel();
    run_seconds(0.001);
    EXPECT_TRUE(tree.stale());
    EXPECT_EQ(tree.remake().trees.size(), 2U);
}

TEST_F(RoutineTreeTest, APatternRemadeInTheListKeepsItsWayToAWindow)
{
    bool ready = false;
    scheduler->add_task(Kriya::pattern([](uint64_t index) { return index; }, [](uint64_t) { }, [&ready](uint64_t) { return ready; }));
    run_seconds(0.001);
    const auto tree = Forma::tasks_tree(scheduler);
    ASSERT_EQ(tree.trees.size(), 1U);
    ready = true;
    run_seconds(0.001);
    ready = false;

    ASSERT_TRUE(tree.trees.front().stale());
    const auto again = tree.trees.front().remake();
    EXPECT_EQ(again.actions.size(), 1U);
    EXPECT_EQ(again.key, tree.trees.front().key);
}

TEST_F(RoutineTreeTest, NothingIsHeldAndNothingIsReadOnceItIsGone)
{
    auto routine = Kriya::pattern([](uint64_t index) { return index; }, [](uint64_t) { }, std::vector<double> { 0.5 });
    const std::weak_ptr<Vruta::Routine> weak = routine;
    const auto tree = Forma::routine_tree(routine);
    const auto diagram = Forma::routine_diagram(routine);
    routine.reset();

    EXPECT_TRUE(weak.expired());
    EXPECT_EQ(routine_text(tree, "step"), "");
    EXPECT_FALSE(tree.stale());
    EXPECT_TRUE(routine_marks(diagram).empty());
    EXPECT_TRUE(tree.remake().values.empty());
    EXPECT_TRUE(Forma::routine_diagram(nullptr).boxes.empty());
    EXPECT_TRUE(Forma::tasks_tree(nullptr).values.empty());
}

class FormaRoutineInspectTest : public FormaRigTest { };

MAYAFLUX_TEST_WITH(TEST_F, FormaRoutineInspectTest, TheSchedulerIsShownFollowsAChainAndLetsGo, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    window = std::make_shared<ScriptedWindow>(1200U, 900U);
    auto surface = make_surface("routine_inspect");
    const size_t before = surface.layer().size();
    const auto said = [&surface](std::string_view text) {
        return std::ranges::count_if(surface.layer().elements(), [text](const Forma::Element& one) {
            return one.visible && one.text_slice && one.text_slice->run().text() == text;
        });
    };

    const auto view = Forma::present(Forma::tasks_tree(frames.scheduler), surface, Forma::inspect_options());
    frames.tick(2);
    EXPECT_EQ(said("EventChain"), 0);

    Kriya::EventChain chain(frames.scheduler, "", Token::FRAME_ACCURATE);
    chain.then([] { }, 0.5).then([] { }, 100.0).start();
    frames.tick(4);
    EXPECT_EQ(said("EventChain"), 1);
    EXPECT_EQ(said("0.5 s"), 1);
    EXPECT_EQ(said("step: 1 of 2"), 1);
    frames.tick(40);
    EXPECT_EQ(said("step: 2 of 2"), 1);

    chain.cancel();
    frames.tick(4);
    EXPECT_EQ(said("EventChain"), 0);

    view->close();
    frames.tick(2);
    EXPECT_EQ(surface.layer().size(), before);
}

}
