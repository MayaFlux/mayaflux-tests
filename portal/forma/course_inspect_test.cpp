#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kriya/MeshReflow.hpp"
#include "MayaFlux/Kriya/MotionReflow.hpp"
#include "MayaFlux/Kriya/VolumeReflow.hpp"
#include "MayaFlux/Portal/Forma/Inspect/CourseInspect.hpp"
#include "MayaFlux/Portal/Forma/Inspect/RoutineInspect.hpp"
#include "MayaFlux/Portal/Forma/Internal/TextSlice.hpp"
#include "MayaFlux/Portal/Text/TextRun.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

namespace {

    using Kriya::Course;
    using Kriya::CourseControls;
    using Kriya::CourseEdge;
    using Kriya::CoursePlayback;
    using Kriya::CourseSetting;
    using Kriya::ReflowState;

    using Names = std::vector<std::string>;

    std::string course_text(const AccessorTree& tree, std::string_view name)
    {
        const auto found = std::ranges::find(tree.values, name, &Accessor::name);
        return found == tree.values.end() ? "(absent)" : found->text();
    }

    /** Eight steps a second, so that every step is an exact eighth. */
    std::shared_ptr<Course> course_over(double out, CourseEdge edge, double speed = 1.0)
    {
        CourseSetting setting;
        setting.out = out;
        setting.edge = edge;
        setting.speed = speed;
        return Course::create(8.0, setting);
    }

    void step(Course& course, int steps)
    {
        for (int i = 0; i < steps; ++i)
            static_cast<void>(course.advance());
    }

    Kriya::ReflowBuilder<int> counting(const std::shared_ptr<Vruta::TaskScheduler>& scheduler = nullptr)
    {
        return { Kakshya::ResidentFrames<int>::create(*Kinesis::TimeSampling::uniform(0.125), std::vector<int> { 0, 1, 2, 3, 4, 5, 6, 7 }),
            [](const std::shared_ptr<const int>&, const Kriya::FrameContext&) { }, 8.0, scheduler };
    }

    auto reading(const std::shared_ptr<Kriya::Reflow<int>>& reflow)
    {
        return [weak = std::weak_ptr<Kriya::Reflow<int>>(reflow)] {
            const auto held = weak.lock();
            return held ? std::optional(held->state()) : std::nullopt;
        };
    }

    Names course_marks(const Forma::Diagram& diagram)
    {
        Names out;
        for (const auto& box : diagram.boxes) {
            if (box.marked && box.marked())
                out.push_back(box.name);
        }
        return out;
    }

}

TEST(CourseTreeTest, SaysWhatItDoesWhicheverWayItIsMadeToGoBackwards)
{
    const auto forth = course_over(1.0, CourseEdge::PingPong);
    const auto tree = Forma::course_tree(forth);
    step(*forth, 3);
    EXPECT_EQ(course_text(tree, "now"), "runs");
    step(*forth, 8);
    EXPECT_EQ(course_text(tree, "now"), "runs backwards") << "the way back of a ping-pong";

    const auto back = course_over(1.0, CourseEdge::Loop, -1.0);
    step(*back, 3);
    EXPECT_EQ(course_text(Forma::course_tree(back), "now"), "runs backwards");
    back->speed(0.0);
    EXPECT_EQ(course_text(Forma::course_tree(back), "now"), "held");

    const auto once = course_over(1.0, CourseEdge::Once);
    const auto of_once = Forma::course_tree(once);
    once->pause();
    step(*once, 1);
    EXPECT_EQ(course_text(of_once, "now"), "paused");
    once->start();
    step(*once, 12);
    EXPECT_EQ(course_text(of_once, "now"), "finished");
    EXPECT_EQ(course_text(of_once, "time"), "1.000 s, from 0 to 1");
}

TEST(CourseTreeTest, TheTraceHasTheTimesSeenAndNoneTwiceWhileItStands)
{
    const auto course = course_over(1.0, CourseEdge::Loop);
    const auto tree = Forma::course_tree(course);
    const auto times = std::ranges::find(tree.values, "times", &Accessor::name);
    ASSERT_NE(times, tree.values.end());
    ASSERT_TRUE(times->facets.get<Forma::Live>());

    step(*course, 2);
    static_cast<void>(times->numbers());
    static_cast<void>(times->numbers());
    step(*course, 4);
    static_cast<void>(times->numbers());
    step(*course, 4);
    EXPECT_EQ(times->numbers(), (std::vector<std::vector<double>> { { 0.25, 0.75, 0.25 } }));
}

TEST(CourseTreeTest, ItsStructsAreBelowAndAreRead)
{
    const auto course = course_over(2.0, CourseEdge::Loop);
    auto tree = Forma::course_tree(course);
    step(*course, 4);
    course->speed(3.0);

    const auto* clock = tree.find(FacetMember<&CoursePlayback::clock>::id());
    ASSERT_NE(clock, nullptr);
    EXPECT_EQ(clock->number(), 0.5);
    EXPECT_FALSE(clock->writable());
    const auto* speed = tree.find(FacetMember<&CourseControls::speed>::id());
    ASSERT_NE(speed, nullptr);
    EXPECT_EQ(speed->number(), 3.0);
}

TEST(CourseTreeTest, AMarkerOrALeaderMakesItStaleAndIsThereAfterwards)
{
    const auto leader = course_over(4.0, CourseEdge::Loop);
    const auto course = course_over(4.0, CourseEdge::Loop);
    const auto tree = Forma::course_tree(course);
    EXPECT_FALSE(tree.stale());
    EXPECT_EQ(course_text(tree, "follows"), "(absent)");

    const auto id = course->add_marker("half", 2.0);
    EXPECT_TRUE(tree.stale());
    const auto marked = tree.remake();
    ASSERT_EQ(marked.trees.front().name, "markers");
    EXPECT_EQ(course_text(marked.trees.front(), "half"), "2 s");
    course->remove_marker(*id);
    EXPECT_TRUE(marked.stale());

    course->follow(leader, -0.5);
    const auto following = marked.remake();
    EXPECT_EQ(course_text(following, "follows"), "Course -0.5 s");
    course->unfollow();
    EXPECT_TRUE(following.stale());
}

TEST(CourseTreeTest, ItIsNotKeptAliveAndReadsNothingOnceGone)
{
    auto course = course_over(1.0, CourseEdge::Loop);
    course->add_marker("one", 0.5);
    const std::weak_ptr<Course> weak = course;
    const auto tree = Forma::course_tree(course);
    const auto diagram = Forma::reflow_diagram(ReflowState { .courses = { course } });
    course.reset();

    EXPECT_TRUE(weak.expired());
    for (const auto& value : tree.values)
        EXPECT_EQ(value.text(), "") << value.name;
    EXPECT_FALSE(tree.stale());
    EXPECT_TRUE(course_marks(diagram).empty());
    EXPECT_TRUE(diagram.boxes.front().values().empty());
    EXPECT_TRUE(Forma::course_tree(nullptr).values.empty());
}

TEST(ReflowTreeTest, TheDiagramGoesFromLeadersToFollowersToTheReflow)
{
    const auto outside = course_over(4.0, CourseEdge::Loop);
    const auto first = course_over(4.0, CourseEdge::Loop);
    const auto second = course_over(4.0, CourseEdge::Loop);
    first->follow(outside);
    second->follow(first, 0.25);

    const auto diagram = Forma::reflow_diagram(ReflowState { .courses = { first, second } });
    Names names;
    for (const auto& box : diagram.boxes)
        names.push_back(box.name);
    EXPECT_EQ(names, (Names { "Course", "Course (2)", "Course", "Reflow" }));
    EXPECT_EQ(diagram.boxes[2].of, outside.get());
    const auto has = [&diagram](size_t from, size_t to, const std::string& name) {
        return std::ranges::contains(diagram.wires, Forma::Diagram::Wire { .from = from, .to = to, .name = name });
    };
    EXPECT_EQ(diagram.wires.size(), 4U);
    EXPECT_TRUE(has(2, 0, "+0 s"));
    EXPECT_TRUE(has(0, 1, "+0.25 s"));
    EXPECT_TRUE(has(0, 3, ""));
    EXPECT_TRUE(has(1, 3, ""));
}

TEST(ReflowTreeTest, EveryKindOfReflowIsCalledByItsFrames)
{
    const auto called = [](std::type_index frame) {
        return Forma::reflow_diagram(ReflowState { .frame = frame }).boxes.back().name;
    };
    EXPECT_EQ(called(typeid(Kakshya::VolumeData)), "Reflow of VolumeData");
    EXPECT_EQ(called(typeid(Kakshya::MeshAssemblyLocals)), "Reflow of MeshAssemblyLocals");
    EXPECT_EQ(called(typeid(std::vector<Kakshya::MeshData>)), "Reflow of vector");
    EXPECT_EQ(called(typeid(void)), "Reflow");

    const auto held = Kakshya::ResidentFrames<Kakshya::MeshData>::create(*Kinesis::TimeSampling::uniform(1.0), std::vector<Kakshya::MeshData>(1));
    const auto meshes = Kriya::MeshReflowBuilder(held, [](const auto&, const auto&) { }, 8.0).build();
    ASSERT_NE(meshes, nullptr);
    EXPECT_EQ(Forma::reflow_tree([state = meshes->state()] { return std::optional(state); }).name, "Reflow of MeshData");
}

TEST(ReflowTreeTest, CoursesThatFollowEachOtherEnd)
{
    const auto one = course_over(4.0, CourseEdge::Loop);
    const auto other = course_over(4.0, CourseEdge::Loop);
    one->follow(other);
    other->follow(one);
    EXPECT_EQ(Forma::reflow_diagram(ReflowState { .courses = { one, other } }).wires.size(), 4U);
}

TEST(ReflowTreeTest, OnlyWhatMovesAndCountsIsMarked)
{
    const auto runs = course_over(4.0, CourseEdge::Loop);
    const auto paused = course_over(4.0, CourseEdge::Loop);
    const auto silent = course_over(4.0, CourseEdge::Loop);
    paused->pause();
    silent->weight(0.0);
    for (const auto& course : { runs, paused, silent })
        step(*course, 1);

    const auto diagram = Forma::reflow_diagram(ReflowState { .courses = { paused, runs, silent } });
    EXPECT_EQ(course_marks(diagram), Names { "Course (2)" });
    silent->weight(0.5);
    EXPECT_EQ(course_marks(diagram), (Names { "Course (2)", "Course (3)" }));
}

TEST(ReflowTreeTest, CountsFollowAndACourseAddedMakesItStale)
{
    auto reflow = counting().build();
    ASSERT_NE(reflow, nullptr);
    const auto tree = Forma::reflow_tree(reading(reflow));
    for (int i = 0; i < 10; ++i)
        reflow->advance();
    EXPECT_EQ(course_text(tree, "cycle"), "10");
    EXPECT_EQ(course_text(tree, "writes"), std::to_string(reflow->writes()));
    EXPECT_EQ(course_text(tree, "skips"), std::to_string(reflow->skips()));
    EXPECT_FALSE(tree.stale());

    const auto added = reflow->add_course({ .in = 0.0, .out = 0.5 });
    ASSERT_TRUE(tree.stale());
    const auto again = tree.remake();
    ASSERT_EQ(again.trees.size(), 3U) << "the controls and two courses";
    EXPECT_EQ(again.trees.back().name, "Course (2)");
    EXPECT_EQ(again.trees.back().key, added.get());
    EXPECT_EQ(again.trees.back().actions.size(), 1U);

    added->add_marker("here", 0.25);
    ASSERT_TRUE(again.trees.back().stale());
    const auto marked = again.trees.back().remake();
    EXPECT_EQ(marked.name, "Course (2)");
    EXPECT_EQ(marked.actions.size(), 1U);

    const std::weak_ptr<Kriya::Reflow<int>> weak = reflow;
    reflow.reset();
    EXPECT_TRUE(weak.expired());
    EXPECT_EQ(course_text(tree, "cycle"), "");
    EXPECT_FALSE(tree.stale());
    EXPECT_TRUE(tree.remake().values.empty());
}

TEST(ReflowTreeTest, AStartedReflowIsListedByItsTaskAndLeavesWithIt)
{
    FrameScheduler frames;
    const auto reflow = counting(frames.scheduler).start();
    ASSERT_NE(reflow, nullptr);
    frames.tick(20);

    const auto tree = Forma::tasks_tree(frames.scheduler);
    ASSERT_EQ(tree.trees.size(), 1U);
    EXPECT_EQ(tree.trees.front().name, "Reflow of int");
    EXPECT_EQ(course_text(tree.trees.front(), "cycle"), std::to_string(reflow->cycle()));
    EXPECT_GT(reflow->cycle(), 0U);

    reflow->stop();
    frames.tick(1);
    EXPECT_TRUE(tree.stale());
    EXPECT_TRUE(tree.remake().trees.empty());
}

class FormaCourseInspectTest : public FormaRigTest { };

MAYAFLUX_TEST_WITH(TEST_F, FormaCourseInspectTest, AReflowIsShownFollowsItsCoursesAndLetsGo, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    window = std::make_shared<ScriptedWindow>(1200U, 900U);
    auto surface = make_surface("course_inspect");
    const size_t before = surface.layer().size();
    const auto said = [&surface](std::string_view text) {
        return std::ranges::count_if(surface.layer().elements(), [text](const Forma::Element& one) {
            return one.visible && one.text_slice && one.text_slice->run().text() == text;
        });
    };

    const auto reflow = counting().course({ .in = 0.0, .out = 1.0, .edge = CourseEdge::Loop }).build();
    const auto view = Forma::present(Forma::reflow_tree(reading(reflow)), surface, Forma::inspect_options());
    frames.tick(2);
    EXPECT_EQ(said("cycle: 0"), 1);
    EXPECT_EQ(said("Course"), 2) << "its header and its box";

    reflow->add_course({ .in = 0.0, .out = 1.0, .edge = CourseEdge::Loop });
    for (int i = 0; i < 40; ++i) {
        reflow->advance();
        frames.tick(1);
    }
    EXPECT_EQ(said("cycle: 40"), 1);
    EXPECT_EQ(said("Course (2)"), 2);

    view->close();
    frames.tick(2);
    EXPECT_EQ(surface.layer().size(), before);
}

}
