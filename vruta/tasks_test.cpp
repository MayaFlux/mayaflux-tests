#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Kriya/Chain.hpp"
#include "MayaFlux/Nodes/Generators/Sine.hpp"
#include "MayaFlux/Nodes/Network/ModalNetwork.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

#include "MayaFlux/MayaFlux.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

using SchedToken = Vruta::ProcessingToken;

namespace {

    constexpr unsigned int TASKS_SAMPLE_RATE = 48000;

    std::string tasks_milliseconds(double seconds)
    {
        return "Ms" + std::to_string(static_cast<int>(std::lround(seconds * 1000.0)));
    }

} // namespace

template <typename Base>
class TasksFixture : public Base {
protected:
    void SetUp() override
    {
        scheduler = std::make_shared<Vruta::TaskScheduler>(TASKS_SAMPLE_RATE);
        node_graph_manager = std::make_shared<Nodes::NodeGraphManager>();
        buffer_manager = std::make_shared<Buffers::BufferManager>();
        processing_token = Nodes::ProcessingToken::AUDIO_RATE;
    }

    void TearDown() override
    {
        scheduler.reset();
        node_graph_manager.reset();
    }

    void run_samples(uint64_t samples)
    {
        scheduler->process_token(SchedToken::SAMPLE_ACCURATE, samples);
    }

    void run_seconds(double seconds)
    {
        run_samples(scheduler->seconds_to_samples(seconds));
    }

    std::shared_ptr<Vruta::TaskScheduler> scheduler;
    std::shared_ptr<Nodes::NodeGraphManager> node_graph_manager;
    std::shared_ptr<Buffers::BufferManager> buffer_manager;
    Nodes::ProcessingToken processing_token {};
};

using TasksTest = TasksFixture<::testing::Test>;

template <typename Param>
using TasksParamTest = TasksFixture<::testing::TestWithParam<Param>>;

//-----------------------------------------------------------------------------
// Timer
//-----------------------------------------------------------------------------

class TimerTest : public TasksParamTest<double> { };

TEST_P(TimerTest, FiresOnlyAfterItsDuration)
{
    const double duration = GetParam();
    Kriya::Timer timer(scheduler);
    bool triggered = false;

    timer.schedule(duration, [&triggered]() { triggered = true; });

    EXPECT_TRUE(timer.is_active());
    EXPECT_FALSE(triggered);

    run_seconds(duration / 2);

    EXPECT_TRUE(timer.is_active());
    EXPECT_FALSE(triggered);

    run_seconds(duration);

    EXPECT_FALSE(timer.is_active());
    EXPECT_TRUE(triggered);
}

TEST_P(TimerTest, CancelSuppressesTheCallback)
{
    const double duration = GetParam();
    Kriya::Timer timer(scheduler);
    bool triggered = false;

    timer.schedule(duration, [&triggered]() { triggered = true; });
    EXPECT_TRUE(timer.is_active());

    timer.cancel();
    EXPECT_FALSE(timer.is_active());

    run_seconds(duration * 1.5);
    EXPECT_FALSE(triggered);
}

TEST_P(TimerTest, CanBeScheduledAgainAfterFiring)
{
    const double duration = GetParam();
    Kriya::Timer timer(scheduler);
    int fired = 0;

    timer.schedule(duration, [&fired]() { ++fired; });
    run_seconds(duration * 1.5);
    EXPECT_EQ(fired, 1);

    timer.schedule(duration, [&fired]() { ++fired; });
    EXPECT_TRUE(timer.is_active());
    run_seconds(duration * 1.5);
    EXPECT_EQ(fired, 2);
}

INSTANTIATE_TEST_SUITE_P(
    Durations,
    TimerTest,
    ::testing::Values(0.004, 0.009, 0.02, 0.05),
    [](const ::testing::TestParamInfo<double>& info) { return tasks_milliseconds(info.param); });

TEST_F(TasksTest, ZeroDurationTimerFiresOnTheFirstSample)
{
    Kriya::Timer timer(scheduler);
    bool called = false;

    timer.schedule(0.0, [&called]() { called = true; });

    run_samples(1);
    EXPECT_TRUE(called);
}

//-----------------------------------------------------------------------------
// TimedAction
//-----------------------------------------------------------------------------

class TimedActionTest : public TasksParamTest<double> { };

TEST_P(TimedActionTest, StartsAtOnceAndEndsAfterTheDuration)
{
    const double duration = GetParam();
    Kriya::TimedAction action(scheduler);
    bool start_executed = false;
    bool end_executed = false;

    action.execute(
        [&start_executed]() { start_executed = true; },
        [&end_executed]() { end_executed = true; },
        duration);

    EXPECT_TRUE(action.is_pending());
    EXPECT_TRUE(start_executed);
    EXPECT_FALSE(end_executed);

    run_seconds(duration * 2);

    EXPECT_FALSE(action.is_pending());
    EXPECT_TRUE(end_executed);
}

TEST_P(TimedActionTest, CancelSuppressesTheEnd)
{
    const double duration = GetParam();
    Kriya::TimedAction action(scheduler);
    bool start_executed = false;
    bool end_executed = false;

    action.execute(
        [&start_executed]() { start_executed = true; },
        [&end_executed]() { end_executed = true; },
        duration * 2);

    EXPECT_TRUE(start_executed);
    EXPECT_FALSE(end_executed);

    action.cancel();
    EXPECT_FALSE(action.is_pending());

    run_seconds(duration * 3);
    EXPECT_FALSE(end_executed);
}

TEST_P(TimedActionTest, CanBeExecutedAgainAfterEnding)
{
    const double duration = GetParam();
    Kriya::TimedAction action(scheduler);
    int started = 0;
    int ended = 0;

    for (int round = 0; round < 2; ++round) {
        action.execute([&started]() { ++started; }, [&ended]() { ++ended; }, duration);
        run_seconds(duration * 2);
    }

    EXPECT_EQ(started, 2);
    EXPECT_EQ(ended, 2);
}

INSTANTIATE_TEST_SUITE_P(
    Durations,
    TimedActionTest,
    ::testing::Values(0.005, 0.01, 0.03),
    [](const ::testing::TestParamInfo<double>& info) { return tasks_milliseconds(info.param); });

//-----------------------------------------------------------------------------
// TemporalActivation
//-----------------------------------------------------------------------------

TEST_F(TasksTest, TemporalActivationNode)
{
    EXPECT_NE(node_graph_manager, nullptr);

    Kriya::TemporalActivation time_action(scheduler, *node_graph_manager, *buffer_manager);
    auto sine = std::make_shared<Nodes::Generator::Sine>(440.0F, 0.5F);

    time_action.activate_node(sine, 0.009, Nodes::ProcessingToken::AUDIO_RATE, { 0 });

    EXPECT_TRUE(time_action.is_active());

    auto& root = node_graph_manager->get_root_node(processing_token, 0);
    root.process_batch(1);
    EXPECT_EQ(root.get_node_size(), 1);

    const uint64_t samples = scheduler->seconds_to_samples(0.01);

    run_samples(samples);
    root.process_batch(samples);

    EXPECT_FALSE(time_action.is_active());
    EXPECT_EQ(root.get_node_size(), 0);
}

TEST_F(TasksTest, TemporalActivationBuffer)
{
    Kriya::TemporalActivation time_action(scheduler, *node_graph_manager, *buffer_manager);
    auto buffer = std::make_shared<Buffers::AudioBuffer>(1024);

    time_action.activate_buffer(buffer, 0.009, Buffers::ProcessingToken::AUDIO_BACKEND, 0);

    EXPECT_TRUE(time_action.is_active());

    auto root_buffer = buffer_manager->get_root_audio_buffer(Buffers::ProcessingToken::AUDIO_BACKEND, 0);
    auto child_buffers = root_buffer->get_child_buffers();

    EXPECT_TRUE(std::ranges::any_of(child_buffers, [&buffer](const std::shared_ptr<Buffers::Buffer>& child) {
        return child == buffer;
    }));

    const uint64_t samples = scheduler->seconds_to_samples(0.01);

    run_samples(samples);
    buffer_manager->process_channel(Buffers::ProcessingToken::AUDIO_BACKEND, 0, samples, {});

    EXPECT_FALSE(time_action.is_active());

    child_buffers = root_buffer->get_child_buffers();

    EXPECT_FALSE(std::ranges::any_of(child_buffers, [&buffer](const std::shared_ptr<Buffers::Buffer>& child) {
        return child == buffer;
    }));
}

TEST_F(TasksTest, TemporalActivationNetwork)
{
    Kriya::TemporalActivation time_action(scheduler, *node_graph_manager, *buffer_manager);
    auto network = std::make_shared<Nodes::Network::ModalNetwork>(5);

    time_action.activate_network(network, 0.009, Nodes::ProcessingToken::AUDIO_RATE, { 0 });

    EXPECT_TRUE(time_action.is_active());
    EXPECT_EQ(node_graph_manager->get_network_count(processing_token), 1);

    run_samples(scheduler->seconds_to_samples(0.01));

    EXPECT_FALSE(time_action.is_active());
    EXPECT_EQ(node_graph_manager->get_network_count(processing_token), 0);
}

//-----------------------------------------------------------------------------
// metro
//-----------------------------------------------------------------------------

class MetroTest : public TasksParamTest<double> { };

TEST_P(MetroTest, CountFollowsTheInterval)
{
    const double interval = GetParam();
    const uint64_t units = scheduler->seconds_to_samples(interval);
    const uint64_t half = units / 2;
    int count = 0;

    auto routine = Kriya::metro(interval, [&count]() { ++count; });
    scheduler->add_task(routine);

    run_samples(half);
    EXPECT_EQ(count, 1);

    run_samples(units - half - 1);
    EXPECT_EQ(count, 1);

    run_samples(units);
    EXPECT_EQ(count, 2);

    EXPECT_TRUE(scheduler->cancel_task(routine));
}

TEST_P(MetroTest, CancelStopsIt)
{
    const double interval = GetParam();
    int count = 0;

    auto routine = Kriya::metro(interval, [&count]() { ++count; });
    scheduler->add_task(routine);

    run_seconds(interval * 1.5);
    EXPECT_TRUE(scheduler->cancel_task(routine));

    count = 0;
    run_seconds(interval * 4);
    EXPECT_EQ(count, 0);
}

TEST_P(MetroTest, RunsOnTheSampleToken)
{
    auto routine = Kriya::metro(GetParam(), []() { });

    EXPECT_EQ(routine->get_processing_token(), SchedToken::SAMPLE_ACCURATE);

    scheduler->add_task(routine, { .name = "test_metro" });
    EXPECT_TRUE(scheduler->cancel_task("test_metro"));
}

INSTANTIATE_TEST_SUITE_P(
    Intervals,
    MetroTest,
    ::testing::Values(0.004, 0.01, 0.025),
    [](const ::testing::TestParamInfo<double>& info) { return tasks_milliseconds(info.param); });

class MetroInvalidIntervalTest : public TasksParamTest<double> { };

TEST_P(MetroInvalidIntervalTest, RunsAtTheShortestInterval)
{
    int shortest = 0;
    int invalid = 0;

    auto reference = Kriya::metro(1.0 / TASKS_SAMPLE_RATE, [&shortest]() { ++shortest; });
    auto routine = Kriya::metro(GetParam(), [&invalid]() { ++invalid; });
    scheduler->add_task(reference);
    scheduler->add_task(routine);

    run_samples(8);

    EXPECT_GT(invalid, 1);
    EXPECT_EQ(invalid, shortest);

    EXPECT_TRUE(scheduler->cancel_task(reference));
    EXPECT_TRUE(scheduler->cancel_task(routine));
}

INSTANTIATE_TEST_SUITE_P(
    Intervals,
    MetroInvalidIntervalTest,
    ::testing::Values(0.0, -1.0, std::numeric_limits<double>::quiet_NaN()),
    [](const ::testing::TestParamInfo<double>& info) {
        return info.param == 0.0 ? std::string("Zero") : info.param < 0.0 ? std::string("Negative")
                                                                          : std::string("NaN");
    });

TEST_F(TasksTest, MetroWithAnInfiniteIntervalFiresOnce)
{
    int count = 0;

    auto routine = Kriya::metro(std::numeric_limits<double>::infinity(), [&count]() { ++count; });
    scheduler->add_task(routine);

    run_seconds(1.0);
    EXPECT_EQ(count, 1);

    EXPECT_TRUE(scheduler->cancel_task(routine));
}

//-----------------------------------------------------------------------------
// line
//-----------------------------------------------------------------------------

struct LineCase {
    const char* name;
    float start;
    float end;
    float duration;
    uint32_t step;
    bool restartable;
};

class LineTest : public TasksParamTest<LineCase> { };

TEST_P(LineTest, StartsAtTheStartAndEndsAtTheEnd)
{
    const auto& param = GetParam();
    const float range = std::abs(param.end - param.start);

    auto routine = std::make_shared<Vruta::SoundRoutine>(
        Kriya::line(param.start, param.end, param.duration, param.step, param.restartable));
    scheduler->add_task(routine, { .initialize = true });

    const auto* line = routine->get_state<Kriya::LineState>();
    ASSERT_NE(line, nullptr);
    EXPECT_FLOAT_EQ(line->value, param.start);

    run_seconds(param.duration / 2);

    EXPECT_NEAR(line->value, (param.start + param.end) / 2, 0.1F * range);

    run_seconds(param.duration / 2);

    EXPECT_NEAR(line->value, param.end, 0.001F * range);
}

TEST_P(LineTest, StateSurvivesBetweenSteps)
{
    const auto& param = GetParam();

    auto routine = std::make_shared<Vruta::SoundRoutine>(
        Kriya::line(param.start, param.end, param.duration, param.step, param.restartable));
    scheduler->add_task(routine, { .name = "persistent_line", .initialize = true });

    run_seconds(param.duration / 2);

    const auto* line = routine->get_state<Kriya::LineState>();
    ASSERT_NE(line, nullptr);

    const float lower = std::min(param.start, param.end);
    const float upper = std::max(param.start, param.end);
    EXPECT_GT(line->value, lower);
    EXPECT_LT(line->value, upper);

    EXPECT_TRUE(scheduler->cancel_task("persistent_line"));
}

TEST_P(LineTest, FollowsAnEndWrittenWhileItRuns)
{
    const auto& param = GetParam();
    auto routine = std::make_shared<Vruta::SoundRoutine>(
        Kriya::line(param.start, param.end, param.duration, param.step, param.restartable));
    scheduler->add_task(routine, { .initialize = true });

    auto* line = routine->get_state<Kriya::LineState>();
    ASSERT_NE(line, nullptr);
    const float middle = (param.start + param.end) / 2;
    line->end = middle;
    run_seconds(param.duration);

    EXPECT_FLOAT_EQ(line->value, middle);
}

TEST_P(LineTest, RestartReturnsToTheStart)
{
    const auto& param = GetParam();
    if (!param.restartable) {
        GTEST_SKIP() << "not restartable";
    }
    const float range = std::abs(param.end - param.start);

    auto routine = std::make_shared<Vruta::SoundRoutine>(
        Kriya::line(param.start, param.end, param.duration, param.step, true));
    scheduler->add_task(routine, { .initialize = true });

    run_seconds(param.duration);

    const auto* line = routine->get_state<Kriya::LineState>();
    ASSERT_NE(line, nullptr);
    EXPECT_NEAR(line->value, param.end, 0.001F * range);

    routine->restart();
    run_samples(1);

    EXPECT_NEAR(line->value, param.start, 0.02F * range);

    run_seconds(param.duration / 2);
    EXPECT_NEAR(line->value, (param.start + param.end) / 2, 0.05F * range);
}

INSTANTIATE_TEST_SUITE_P(
    Ramps,
    LineTest,
    ::testing::Values(
        LineCase { "UnitRampSubSecond", 0.0F, 1.0F, 0.05F, 5, false },
        LineCase { "RestartableRampSubSecond", 0.0F, 10.0F, 0.05F, 5, true },
        LineCase { "UnitRampOneSecond", 0.0F, 1.0F, 1.0F, 5, false },
        LineCase { "FallingRampOneSecond", 1.0F, -1.0F, 1.0F, 5, true }),
    [](const ::testing::TestParamInfo<LineCase>& info) { return std::string(info.param.name); });

//-----------------------------------------------------------------------------
// sequence
//-----------------------------------------------------------------------------

struct SequenceCase {
    const char* name;
    std::vector<double> delays;
    int initial;
    std::vector<std::pair<double, int>> checkpoints;
};

class SequenceTest : public TasksParamTest<SequenceCase> { };

TEST_P(SequenceTest, FiresInOrderAtItsMoments)
{
    const auto& param = GetParam();
    std::vector<int> order;

    std::vector<std::pair<double, std::function<void()>>> events;
    events.reserve(param.delays.size());
    for (size_t i = 0; i < param.delays.size(); ++i) {
        events.emplace_back(param.delays[i], [&order, i]() { order.push_back(static_cast<int>(i)); });
    }

    auto routine = Kriya::sequence(std::move(events));
    scheduler->add_task(routine);

    EXPECT_EQ(static_cast<int>(order.size()), param.initial);

    for (const auto& [seconds, expected] : param.checkpoints) {
        run_seconds(seconds);
        EXPECT_EQ(static_cast<int>(order.size()), expected);
    }

    for (size_t i = 0; i < order.size(); ++i) {
        EXPECT_EQ(order[i], static_cast<int>(i));
    }

    run_samples(1);
    EXPECT_TRUE(scheduler->cancel_task(routine));
}

INSTANTIATE_TEST_SUITE_P(
    Schedules,
    SequenceTest,
    ::testing::Values(
        SequenceCase { "FirstAtOnce", { 0.0, 0.01, 0.01 }, 1, { { 0.015, 2 }, { 0.01, 3 } } },
        SequenceCase { "AllAtOnce", { 0.0, 0.0, 0.0 }, 3, {} },
        SequenceCase { "Spaced", { 0.02, 0.02 }, 0, { { 0.01, 0 }, { 0.015, 1 }, { 0.02, 2 } } },
        SequenceCase { "NegativeIsImmediate", { -1.0 }, 1, {} },
        SequenceCase { "InfiniteNeverFires", { std::numeric_limits<double>::infinity() }, 0, { { 1.0, 0 } } }),
    [](const ::testing::TestParamInfo<SequenceCase>& info) { return std::string(info.param.name); });

//-----------------------------------------------------------------------------
// EventChain
//-----------------------------------------------------------------------------

struct ChainCase {
    const char* name;
    std::function<void(Kriya::EventChain&, int&)> build;
    int initial;
    std::vector<std::pair<double, int>> checkpoints;
};

class ChainScheduleTest : public TasksParamTest<ChainCase> { };

TEST_P(ChainScheduleTest, FiresAtTheScheduledMoments)
{
    const auto& param = GetParam();
    int count = 0;

    Kriya::EventChain chain(scheduler);
    param.build(chain, count);
    chain.start();

    EXPECT_EQ(count, param.initial);

    for (const auto& [seconds, expected] : param.checkpoints) {
        run_seconds(seconds);
        EXPECT_EQ(count, expected);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Shapes,
    ChainScheduleTest,
    ::testing::Values(
        ChainCase {
            "ThenSequence",
            [](Kriya::EventChain& chain, int& count) {
                chain.then([&count]() { ++count; })
                    .then([&count]() { ++count; }, 0.01)
                    .then([&count]() { ++count; }, 0.01);
            },
            1,
            { { 0.015, 2 }, { 0.015, 3 } } },
        ChainCase {
            "Repeat",
            [](Kriya::EventChain& chain, int& count) {
                chain.then([&count]() { ++count; }, 0.1).repeat(3);
            },
            0,
            { { 0.11, 1 }, { 0.11, 2 }, { 0.11, 3 }, { 0.11, 4 } } },
        ChainCase {
            "Times",
            [](Kriya::EventChain& chain, int& count) {
                chain.then([&count]() { ++count; }, 0.01)
                    .then([&count]() { ++count; }, 0.01)
                    .times(3);
            },
            0,
            { { 0.025, 2 }, { 0.025, 4 }, { 0.025, 6 } } },
        ChainCase {
            "Every",
            [](Kriya::EventChain& chain, int& count) {
                chain.every(0.01, [&count]() { ++count; })
                    .every(0.01, [&count]() { ++count; })
                    .every(0.01, [&count]() { ++count; });
            },
            0,
            { { 0.015, 1 }, { 0.015, 2 }, { 0.015, 3 } } },
        ChainCase {
            "Wait",
            [](Kriya::EventChain& chain, int& count) {
                chain.wait(0.02).then([&count]() { ++count; });
            },
            0,
            { { 0.015, 0 }, { 0.01, 1 } } },
        ChainCase {
            "WaitEveryRepeatTimes",
            [](Kriya::EventChain& chain, int& count) {
                chain.wait(0.01)
                    .every(0.01, [&count]() { ++count; })
                    .repeat(2)
                    .times(2);
            },
            0,
            { { 0.015, 0 }, { 0.03, 3 }, { 0.015, 3 }, { 0.03, 6 } } },
        ChainCase {
            "NegativeDelayIsImmediate",
            [](Kriya::EventChain& chain, int& count) {
                chain.then([&count]() { ++count; }, -1.0);
            },
            1,
            {} },
        ChainCase {
            "InfiniteDelayNeverFires",
            [](Kriya::EventChain& chain, int& count) {
                chain.then([&count]() { ++count; }, std::numeric_limits<double>::infinity());
            },
            0,
            { { 1.0, 0 } } }),
    [](const ::testing::TestParamInfo<ChainCase>& info) { return std::string(info.param.name); });

TEST_F(TasksTest, EventChainWithoutASchedulerDoesNothing)
{
    int count = 0;

    Kriya::EventChain chain(std::shared_ptr<Vruta::TaskScheduler> {});
    chain.then([&count]() { ++count; }).start();

    EXPECT_FALSE(chain.is_active());
    EXPECT_EQ(count, 0);
}

TEST_F(TasksTest, EventChainFiresOnCompleteAfterTheLastEvent)
{
    bool event1 = false;
    bool event2 = false;
    bool event3 = false;
    bool cleanup_called = false;

    Kriya::EventChain(scheduler, "basic_test")
        .then([&event1]() { event1 = true; })
        .then([&event2]() { event2 = true; }, 0.01)
        .then([&event3]() { event3 = true; }, 0.01)
        .on_complete([&cleanup_called]() { cleanup_called = true; })
        .start();

    EXPECT_TRUE(event1);
    EXPECT_FALSE(event2);

    run_seconds(0.015);
    EXPECT_TRUE(event2);
    EXPECT_FALSE(event3);
    EXPECT_FALSE(cleanup_called);

    run_seconds(0.015);
    EXPECT_TRUE(event3);
    EXPECT_TRUE(cleanup_called);
}

TEST_F(TasksTest, EventChainCancelStopsItAndFiresOnComplete)
{
    bool event1 = false;
    bool event2 = false;
    bool cleanup_called = false;

    Kriya::EventChain chain(scheduler);
    chain.then([&event1]() { event1 = true; })
        .then([&event2]() { event2 = true; }, 0.01)
        .on_complete([&cleanup_called]() { cleanup_called = true; })
        .start();

    EXPECT_TRUE(event1);

    run_samples(1);
    EXPECT_TRUE(chain.is_active());

    chain.cancel();

    EXPECT_FALSE(chain.is_active());
    EXPECT_TRUE(cleanup_called);

    run_seconds(0.03);
    EXPECT_FALSE(event2);
}

TEST_F(TasksTest, EventChainCancelBeforeTheFirstSampleStopsIt)
{
    bool event2 = false;
    bool cleanup_called = false;

    Kriya::EventChain chain(scheduler);
    chain.then([]() { })
        .then([&event2]() { event2 = true; }, 0.01)
        .on_complete([&cleanup_called]() { cleanup_called = true; })
        .start();

    EXPECT_TRUE(chain.is_active());

    chain.cancel();

    EXPECT_FALSE(chain.is_active());
    EXPECT_TRUE(cleanup_called);

    run_seconds(0.03);
    EXPECT_FALSE(event2);
}

TEST_F(TasksTest, EventChainCompletionFiresOnceAcrossCancelAndDrain)
{
    int completions = 0;

    Kriya::EventChain chain(scheduler);
    chain.then([]() { })
        .then([]() { }, 0.01)
        .on_complete([&completions]() { ++completions; })
        .start();

    chain.cancel();
    EXPECT_EQ(completions, 1);

    chain.cancel();
    run_seconds(0.03);
    EXPECT_EQ(completions, 1);
}

TEST_F(TasksTest, EventChainReplacedByNameNotifiesTheOldChainOnce)
{
    int old_completions = 0;
    int new_completions = 0;

    Kriya::EventChain old_chain(scheduler, "slot");
    old_chain.then([]() { })
        .then([]() { }, 0.05)
        .on_complete([&old_completions]() { ++old_completions; })
        .start();
    run_samples(1);

    Kriya::EventChain new_chain(scheduler, "slot");
    new_chain.then([]() { })
        .on_complete([&new_completions]() { ++new_completions; })
        .start();
    run_seconds(0.06);

    EXPECT_EQ(old_completions, 1);
    EXPECT_EQ(new_completions, 1);
}

//-----------------------------------------------------------------------------
// Time operator and scheduler edges
//-----------------------------------------------------------------------------

MAYAFLUX_TEST_WITH(TEST_F, TasksTest, TimeOperatorRemovesTheNodeAfterItsDuration, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::audio_output, ::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))
{
    MayaFlux::Init();

    MayaFlux::Start();

    auto sine = std::make_shared<Nodes::Generator::Sine>(440.0F, 0.5F);
    auto& root = MayaFlux::get_node_graph_manager()->get_root_node(Nodes::ProcessingToken::AUDIO_RATE, 0);
    auto live_scheduler = MayaFlux::get_scheduler();

    EXPECT_EQ(root.get_node_size(), 0);

    sine >> Time(0.2) | Audio[0];

    root.process_batch(1);
    EXPECT_EQ(root.get_node_size(), 1);

    const uint64_t samples = live_scheduler->seconds_to_samples(0.21);
    live_scheduler->process_token(SchedToken::SAMPLE_ACCURATE, samples);
    root.process_batch(samples);

    EXPECT_EQ(root.get_node_size(), 0);

    MayaFlux::End();
}

TEST_F(TasksTest, NullAndUnknownTasksAreHarmless)
{
    scheduler->add_task(nullptr, { .name = "null_test" });
    scheduler->cancel_task("non_existent");

    run_samples(1);

    EXPECT_TRUE(scheduler->get_task_names(SchedToken::SAMPLE_ACCURATE).empty());
}

} // namespace MayaFlux::Test
