#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kriya/Awaiters/ConditionAwaiter.hpp"
#include "MayaFlux/Kriya/Awaiters/DelayAwaiters.hpp"
#include "MayaFlux/Kriya/Tasks.hpp"
#include "MayaFlux/Vruta/Routine.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

using SchedToken = Vruta::ProcessingToken;
using Count = std::shared_ptr<std::atomic<int>>;

namespace {

    constexpr unsigned int SCHEDULER_SAMPLE_RATE = 48000;
    constexpr unsigned int BUFFER_SIZE = 512;

    Count scheduler_make_count()
    {
        return std::make_shared<std::atomic<int>>(0);
    }

    Vruta::SoundRoutine counting_sound(Count count)
    {
        auto& promise = co_await Kriya::GetAudioPromise {};
        while (!promise.should_terminate) {
            count->fetch_add(1);
            co_await Kriya::SampleDelay { 1 };
        }
    }

    Vruta::GraphicsRoutine counting_graphics(Count count)
    {
        auto& promise = co_await Kriya::GetGraphicsPromise {};
        while (!promise.should_terminate) {
            count->fetch_add(1);
            co_await Kriya::FrameDelay { .frames_to_wait = 1 };
        }
    }

    Vruta::CrossRoutine counting_cross(Count count)
    {
        auto& promise = co_await Kriya::GetCrossPromise {};
        while (!promise.should_terminate) {
            count->fetch_add(1);
            co_await Kriya::MultiRateDelay { .samples_to_wait = 1, .frames_to_wait = 0 };
        }
    }

    std::function<bool()> after_one_pass()
    {
        return [first = true]() mutable {
            const bool hold = first;
            first = false;
            return !hold;
        };
    }

    Vruta::FreeRoutine counting_free(Count count)
    {
        co_await Kriya::ConditionAwaiter { after_one_pass() };
        for (;;) {
            count->fetch_add(1);
            co_await Kriya::ConditionAwaiter { after_one_pass() };
        }
    }

    Vruta::SoundRoutine finished_sound()
    {
        co_return;
    }

    Vruta::GraphicsRoutine finished_graphics()
    {
        co_return;
    }

    Vruta::CrossRoutine finished_cross()
    {
        co_return;
    }

    Vruta::FreeRoutine finished_free()
    {
        co_return;
    }

    Vruta::SoundRoutine single_step_sound(Count steps)
    {
        co_await Kriya::SampleDelay { 1 };
        steps->fetch_add(1);
    }

    Vruta::GraphicsRoutine single_step_graphics(Count steps)
    {
        co_await Kriya::FrameDelay { .frames_to_wait = 1 };
        steps->fetch_add(1);
    }

    Vruta::CrossRoutine single_step_cross(Count steps)
    {
        co_await Kriya::MultiRateDelay { .samples_to_wait = 1, .frames_to_wait = 0 };
        steps->fetch_add(1);
    }

    Vruta::FreeRoutine single_step_free(Count steps)
    {
        co_await Kriya::ConditionAwaiter { after_one_pass() };
        steps->fetch_add(1);
    }

    std::shared_ptr<Vruta::Routine> make_counting(SchedToken token, const Count& count)
    {
        switch (token) {
        case SchedToken::FRAME_ACCURATE:
            return std::make_shared<Vruta::GraphicsRoutine>(counting_graphics(count));
        case SchedToken::MULTI_RATE:
            return std::make_shared<Vruta::CrossRoutine>(counting_cross(count));
        case SchedToken::CONDITIONAL:
            return std::make_shared<Vruta::FreeRoutine>(counting_free(count));
        default:
            return std::make_shared<Vruta::SoundRoutine>(counting_sound(count));
        }
    }

    std::shared_ptr<Vruta::Routine> make_finished(SchedToken token)
    {
        switch (token) {
        case SchedToken::FRAME_ACCURATE:
            return std::make_shared<Vruta::GraphicsRoutine>(finished_graphics());
        case SchedToken::MULTI_RATE:
            return std::make_shared<Vruta::CrossRoutine>(finished_cross());
        case SchedToken::CONDITIONAL:
            return std::make_shared<Vruta::FreeRoutine>(finished_free());
        default:
            return std::make_shared<Vruta::SoundRoutine>(finished_sound());
        }
    }

    std::shared_ptr<Vruta::Routine> make_single_step(SchedToken token, const Count& steps)
    {
        switch (token) {
        case SchedToken::FRAME_ACCURATE:
            return std::make_shared<Vruta::GraphicsRoutine>(single_step_graphics(steps));
        case SchedToken::MULTI_RATE:
            return std::make_shared<Vruta::CrossRoutine>(single_step_cross(steps));
        case SchedToken::CONDITIONAL:
            return std::make_shared<Vruta::FreeRoutine>(single_step_free(steps));
        default:
            return std::make_shared<Vruta::SoundRoutine>(single_step_sound(steps));
        }
    }

    template <typename Predicate>
    bool wait_until(Predicate predicate, std::chrono::milliseconds timeout = std::chrono::milliseconds(2000))
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            if (predicate()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return predicate();
    }

    bool settles(const Count& count)
    {
        return wait_until([&count] {
            const int before = count->load();
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            return count->load() == before;
        });
    }

    std::string token_label(SchedToken token)
    {
        switch (token) {
        case SchedToken::SAMPLE_ACCURATE:
            return "Sample";
        case SchedToken::FRAME_ACCURATE:
            return "Frame";
        case SchedToken::MULTI_RATE:
            return "Cross";
        case SchedToken::CONDITIONAL:
            return "Free";
        default:
            return "Other";
        }
    }

} // namespace

template <typename Base>
class SchedulerFixture : public Base {
protected:
    void SetUp() override
    {
        scheduler = std::make_shared<Vruta::TaskScheduler>(SCHEDULER_SAMPLE_RATE);
    }

    void TearDown() override
    {
        scheduler.reset();
    }

    void use_frame_driver()
    {
        scheduler->register_token_processor(
            SchedToken::FRAME_ACCURATE,
            [position = uint64_t { 0 }](const std::vector<std::shared_ptr<Vruta::Routine>>& tasks, uint64_t units) mutable {
                for (uint64_t i = 0; i < units; ++i) {
                    for (const auto& routine : tasks) {
                        if (routine && routine->is_active()) {
                            routine->try_resume_with_context(position, Vruta::DelayContext::FRAME_BASED);
                        }
                    }
                    ++position;
                }
            });
    }

    void step(SchedToken token, uint64_t units)
    {
        scheduler->process_token(
            token == SchedToken::FRAME_ACCURATE ? SchedToken::FRAME_ACCURATE : SchedToken::SAMPLE_ACCURATE,
            units);
    }

    [[nodiscard]] bool listed(SchedToken token, const std::shared_ptr<Vruta::Routine>& routine) const
    {
        const auto tasks = scheduler->get_tasks_for_token(token);
        return std::ranges::find(tasks, routine) != tasks.end();
    }

    std::shared_ptr<Vruta::TaskScheduler> scheduler;
};

using SchedulerTest = SchedulerFixture<::testing::Test>;

template <typename Param>
using SchedulerParamTest = SchedulerFixture<::testing::TestWithParam<Param>>;

//-----------------------------------------------------------------------------
// Clocks and conversion
//-----------------------------------------------------------------------------

struct ConversionCase {
    const char* name;
    double seconds;
    uint64_t samples;
    uint64_t frames;
};

class ConversionTest : public SchedulerParamTest<ConversionCase> { };

TEST_P(ConversionTest, ConvertsSecondsToUnits)
{
    const auto& param = GetParam();

    EXPECT_EQ(scheduler->seconds_to_samples(param.seconds), param.samples);
    EXPECT_EQ(scheduler->seconds_to_units(param.seconds, SchedToken::SAMPLE_ACCURATE), param.samples);
    EXPECT_EQ(scheduler->seconds_to_units(param.seconds, SchedToken::FRAME_ACCURATE), param.frames);
}

INSTANTIATE_TEST_SUITE_P(
    Seconds,
    ConversionTest,
    ::testing::Values(
        ConversionCase { "Zero", 0.0, 0, 0 },
        ConversionCase { "Half", 0.5, SCHEDULER_SAMPLE_RATE / 2, 30 },
        ConversionCase { "One", 1.0, SCHEDULER_SAMPLE_RATE, 60 },
        ConversionCase { "TwoAndAHalf", 2.5, SCHEDULER_SAMPLE_RATE * 5 / 2, 150 },
        ConversionCase { "SubFrame", 0.01, SCHEDULER_SAMPLE_RATE / 100, 0 }),
    [](const ::testing::TestParamInfo<ConversionCase>& info) { return std::string(info.param.name); });

class UnitsTest : public SchedulerParamTest<uint64_t> { };

TEST_P(UnitsTest, ProcessingAdvancesOnlyTheProcessedClock)
{
    const uint64_t units = GetParam();
    const auto& sample_clock = scheduler->get_sample_clock();

    EXPECT_EQ(sample_clock.current_position(), 0U);
    EXPECT_DOUBLE_EQ(sample_clock.current_time(), 0.0);

    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, units);

    EXPECT_EQ(scheduler->current_units(SchedToken::SAMPLE_ACCURATE), units);
    EXPECT_EQ(scheduler->current_units(SchedToken::FRAME_ACCURATE), 0U);
    EXPECT_DOUBLE_EQ(sample_clock.current_time(), static_cast<double>(units) / SCHEDULER_SAMPLE_RATE);

    scheduler->process_token(SchedToken::FRAME_ACCURATE, units);

    EXPECT_EQ(scheduler->current_units(SchedToken::FRAME_ACCURATE), units);
    EXPECT_EQ(scheduler->current_units(SchedToken::SAMPLE_ACCURATE), units);
}

INSTANTIATE_TEST_SUITE_P(
    Units,
    UnitsTest,
    ::testing::Values(uint64_t { 1 }, uint64_t { 10 }, uint64_t { BUFFER_SIZE }, uint64_t { 1000 }));

TEST_F(SchedulerTest, ReportsTheRatePerToken)
{
    EXPECT_EQ(scheduler->get_rate(SchedToken::SAMPLE_ACCURATE), SCHEDULER_SAMPLE_RATE);
    EXPECT_EQ(scheduler->get_rate(SchedToken::FRAME_ACCURATE), 60U);
    EXPECT_EQ(scheduler->get_rate(SchedToken::ON_DEMAND), 1U);

    EXPECT_EQ(scheduler->get_clock(SchedToken::SAMPLE_ACCURATE).rate(), SCHEDULER_SAMPLE_RATE);
    EXPECT_EQ(scheduler->get_clock(SchedToken::FRAME_ACCURATE).rate(), 60U);
    EXPECT_EQ(scheduler->get_typed_clock<Vruta::SampleClock>(SchedToken::SAMPLE_ACCURATE).sample_rate(), SCHEDULER_SAMPLE_RATE);
}

TEST_F(SchedulerTest, ClockResetReturnsToZero)
{
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1000);

    const auto& clock = scheduler->get_sample_clock();
    EXPECT_EQ(clock.current_position(), 1000U);

    const_cast<Vruta::SampleClock&>(clock).reset();
    EXPECT_EQ(clock.current_position(), 0U);
    EXPECT_DOUBLE_EQ(clock.current_time(), 0.0);
}

TEST_F(SchedulerTest, ProcessAllTokensDrainsWithoutAdvancing)
{
    auto count = scheduler_make_count();
    auto routine = make_counting(SchedToken::SAMPLE_ACCURATE, count);

    scheduler->add_task(routine, { .name = "drained" });
    EXPECT_EQ(scheduler->get_task("drained"), nullptr);

    scheduler->process_all_tokens();

    EXPECT_EQ(scheduler->get_task("drained"), routine);
    EXPECT_EQ(scheduler->current_units(SchedToken::SAMPLE_ACCURATE), 0U);
    EXPECT_EQ(count->load(), 0);
}

//-----------------------------------------------------------------------------
// Registration
//-----------------------------------------------------------------------------

class RegistrationTest : public SchedulerParamTest<SchedToken> { };

TEST_P(RegistrationTest, TaskIsListedOnlyAfterTheQueueDrains)
{
    const SchedToken token = GetParam();
    if (token == SchedToken::FRAME_ACCURATE) {
        use_frame_driver();
    }

    auto routine = make_counting(token, scheduler_make_count());
    scheduler->add_task(routine, { .name = "reg" });

    EXPECT_EQ(scheduler->get_task("reg"), nullptr);
    EXPECT_FALSE(listed(token, routine));
    EXPECT_FALSE(scheduler->has_active_tasks(token));

    step(token, 1);

    EXPECT_EQ(scheduler->get_task("reg"), routine);
    EXPECT_TRUE(listed(token, routine));
    EXPECT_TRUE(scheduler->has_active_tasks(token));
}

TEST_P(RegistrationTest, InitializeRunsTheFirstStepAtOnce)
{
    const SchedToken token = GetParam();

    auto eager = scheduler_make_count();
    auto lazy = scheduler_make_count();

    scheduler->add_task(make_counting(token, eager), { .name = "eager", .initialize = true });
    scheduler->add_task(make_counting(token, lazy), { .name = "lazy" });

    EXPECT_EQ(eager->load(), 1);
    EXPECT_EQ(lazy->load(), 0);
}

INSTANTIATE_TEST_SUITE_P(
    Tokens,
    RegistrationTest,
    ::testing::Values(SchedToken::SAMPLE_ACCURATE, SchedToken::FRAME_ACCURATE, SchedToken::MULTI_RATE),
    [](const ::testing::TestParamInfo<SchedToken>& info) { return token_label(info.param); });

TEST_F(SchedulerTest, AutomaticNamesAreUniqueAndNonEmpty)
{
    auto first = make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count());
    auto second = make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count());

    scheduler->add_task(first);
    scheduler->add_task(second);
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);

    const auto names = scheduler->get_task_names(SchedToken::SAMPLE_ACCURATE);
    ASSERT_EQ(names.size(), 2U);
    EXPECT_NE(names[0], names[1]);
    for (const auto& name : names) {
        EXPECT_EQ(name.rfind("task_", 0), 0U) << name;
        EXPECT_NE(scheduler->get_task(name), nullptr);
    }
}

TEST_F(SchedulerTest, ReplacementByNameTerminatesTheOldRoutine)
{
    auto first_count = scheduler_make_count();
    auto second_count = scheduler_make_count();
    auto first = make_counting(SchedToken::SAMPLE_ACCURATE, first_count);
    auto second = make_counting(SchedToken::SAMPLE_ACCURATE, second_count);

    scheduler->add_task(first, { .name = "slot" });
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 5);

    const int before = first_count->load();
    EXPECT_GT(before, 0);

    scheduler->add_task(second, { .name = "slot" });
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 5);

    EXPECT_TRUE(first->get_should_terminate());
    EXPECT_EQ(first_count->load(), before);
    EXPECT_EQ(scheduler->get_task("slot"), second);
    EXPECT_GT(second_count->load(), 0);
}

TEST_F(SchedulerTest, NullAndUnknownLookupsAreHarmless)
{
    scheduler->add_task(nullptr, { .name = "null_task" });
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);

    EXPECT_TRUE(scheduler->get_task_names().empty());
    EXPECT_EQ(scheduler->get_task("does_not_exist"), nullptr);
}

//-----------------------------------------------------------------------------
// Cancel
//-----------------------------------------------------------------------------

enum class Route : uint8_t {
    ByName,
    ByRoutine
};

enum class Moment : uint8_t {
    Pending,
    Registered,
    Finished,
    NeverAdded
};

using CancelParam = std::tuple<SchedToken, Route, Moment>;

std::string cancel_label(const ::testing::TestParamInfo<CancelParam>& info)
{
    const auto& [token, route, moment] = info.param;

    static const char* const routes[] = { "ByName", "ByRoutine" };
    static const char* const moments[] = { "Pending", "Registered", "Finished", "NeverAdded" };

    return token_label(token) + "_" + routes[static_cast<size_t>(route)] + "_" + moments[static_cast<size_t>(moment)];
}

class CancelMatrixTest : public SchedulerParamTest<CancelParam> { };

TEST_P(CancelMatrixTest, RemovesTheRoutineOrIsHarmless)
{
    const auto& [token, route, moment] = GetParam();
    if (token == SchedToken::FRAME_ACCURATE) {
        use_frame_driver();
    }

    auto count = scheduler_make_count();
    auto routine = moment == Moment::Finished ? make_finished(token) : make_counting(token, count);

    if (moment != Moment::NeverAdded) {
        scheduler->add_task(routine, { .name = "target" });
    }

    if (moment == Moment::Registered || moment == Moment::Finished) {
        step(token, 3);
    }

    const bool active_before = routine->is_active();

    const bool accepted = route == Route::ByName ? scheduler->cancel_task("target") : scheduler->cancel_task(routine);
    EXPECT_TRUE(accepted);

    step(token, 1);

    EXPECT_EQ(scheduler->get_task("target"), nullptr);
    EXPECT_FALSE(listed(token, routine));

    if (moment == Moment::Pending || moment == Moment::Registered) {
        EXPECT_TRUE(routine->get_should_terminate());
    }

    if (moment == Moment::Pending) {
        EXPECT_EQ(count->load(), 0);
    }

    if (moment == Moment::Registered && token != SchedToken::MULTI_RATE) {
        EXPECT_GT(count->load(), 0);
    }

    if (moment == Moment::Registered) {
        const int after = count->load();
        step(token, 10);
        EXPECT_EQ(count->load(), after);
    }

    if (moment == Moment::Finished) {
        EXPECT_FALSE(active_before);
        EXPECT_FALSE(routine->is_active());
    }
}

INSTANTIATE_TEST_SUITE_P(
    Matrix,
    CancelMatrixTest,
    ::testing::Combine(
        ::testing::Values(SchedToken::SAMPLE_ACCURATE, SchedToken::FRAME_ACCURATE, SchedToken::MULTI_RATE),
        ::testing::Values(Route::ByName, Route::ByRoutine),
        ::testing::Values(Moment::Pending, Moment::Registered, Moment::Finished, Moment::NeverAdded)),
    cancel_label);

class CancelOrderTest : public SchedulerParamTest<Route> { };

TEST_P(CancelOrderTest, CancelIssuedBeforeTheAddDoesNotRemoveIt)
{
    const Route route = GetParam();
    auto count = scheduler_make_count();
    auto routine = make_counting(SchedToken::SAMPLE_ACCURATE, count);

    if (route == Route::ByName) {
        scheduler->cancel_task("late");
    } else {
        scheduler->cancel_task(routine);
    }
    scheduler->add_task(routine, { .name = "late" });

    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 5);

    EXPECT_EQ(scheduler->get_task("late"), routine);
    EXPECT_FALSE(routine->get_should_terminate());
    EXPECT_GT(count->load(), 0);
}

TEST_P(CancelOrderTest, CancelRemovesOnlyItsTarget)
{
    const Route route = GetParam();
    auto doomed_count = scheduler_make_count();
    auto kept_count = scheduler_make_count();
    auto doomed = make_counting(SchedToken::SAMPLE_ACCURATE, doomed_count);
    auto kept = make_counting(SchedToken::SAMPLE_ACCURATE, kept_count);

    scheduler->add_task(doomed, { .name = "doomed" });
    scheduler->add_task(kept, { .name = "kept" });

    if (route == Route::ByName) {
        scheduler->cancel_task("doomed");
    } else {
        scheduler->cancel_task(doomed);
    }

    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 5);

    EXPECT_EQ(scheduler->get_task("doomed"), nullptr);
    EXPECT_EQ(scheduler->get_task("kept"), kept);
    EXPECT_EQ(doomed_count->load(), 0);
    EXPECT_GT(kept_count->load(), 0);
}

TEST_P(CancelOrderTest, CancellingTwiceIsHarmless)
{
    const Route route = GetParam();
    auto routine = make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count());

    scheduler->add_task(routine, { .name = "twice" });
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 2);

    for (int i = 0; i < 2; ++i) {
        if (route == Route::ByName) {
            scheduler->cancel_task("twice");
        } else {
            scheduler->cancel_task(routine);
        }
    }
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 2);

    EXPECT_EQ(scheduler->get_task("twice"), nullptr);
    EXPECT_FALSE(scheduler->has_active_tasks(SchedToken::SAMPLE_ACCURATE));
}

INSTANTIATE_TEST_SUITE_P(
    Routes,
    CancelOrderTest,
    ::testing::Values(Route::ByName, Route::ByRoutine),
    [](const ::testing::TestParamInfo<Route>& info) { return info.param == Route::ByName ? "ByName" : "ByRoutine"; });

TEST_F(SchedulerTest, CancelAcceptedForAnyName)
{
    EXPECT_TRUE(scheduler->cancel_task("never_added"));
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);
    EXPECT_TRUE(scheduler->get_task_names().empty());
}

TEST_F(SchedulerTest, ConcurrentSubmissionsFromManyThreadsAreAllAppliedOnce)
{
    constexpr size_t THREADS = 4;
    constexpr size_t PER_THREAD = 40;

    std::atomic<size_t> finished { 0 };
    std::vector<std::thread> producers;
    for (size_t thread = 0; thread < THREADS; ++thread) {
        producers.emplace_back([this, thread, &finished] {
            for (size_t i = 0; i < PER_THREAD; ++i) {
                scheduler->add_task(
                    make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count()),
                    { .name = "t" + std::to_string(thread) + "_" + std::to_string(i) });
            }
            finished.fetch_add(1);
        });
    }

    while (finished.load() < THREADS) {
        scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);
    }
    for (auto& producer : producers) {
        producer.join();
    }
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);

    auto names = scheduler->get_task_names(SchedToken::SAMPLE_ACCURATE);
    std::ranges::sort(names);

    EXPECT_EQ(names.size(), THREADS * PER_THREAD);
    EXPECT_EQ(std::ranges::adjacent_find(names), names.end());
}

TEST_F(SchedulerTest, ResubmissionFromReplacementCallbackWaitsForTheNextDrain)
{
    auto original = make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count());
    auto replacement = make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count());
    auto rearmed = make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count());
    auto fired = scheduler_make_count();

    original->on_complete([this, rearmed, fired] {
        if (fired->fetch_add(1) == 0) {
            scheduler->add_task(rearmed, { .name = "rearm" });
        }
    });

    scheduler->add_task(original, { .name = "rearm" });
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 2);
    ASSERT_EQ(scheduler->get_task("rearm"), original);

    scheduler->add_task(replacement, { .name = "rearm" });
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);

    EXPECT_EQ(fired->load(), 1);
    EXPECT_EQ(scheduler->get_task("rearm"), replacement);
    EXPECT_FALSE(replacement->get_should_terminate());

    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);

    EXPECT_EQ(scheduler->get_task("rearm"), rearmed);
    EXPECT_TRUE(replacement->get_should_terminate());
}

class RoutineCompletionTest : public SchedulerParamTest<SchedToken> { };

TEST_P(RoutineCompletionTest, CompletionFiresAtFinalSuspendOnlyOnce)
{
    const SchedToken token = GetParam();
    auto steps = scheduler_make_count();
    auto completions = scheduler_make_count();
    auto routine = make_single_step(token, steps);
    routine->on_complete([completions] { completions->fetch_add(1); });

    if (token == SchedToken::FRAME_ACCURATE)
        use_frame_driver();

    EXPECT_EQ(completions->load(), 0);
    scheduler->add_task(routine, { .name = "single_step" });

    if (token == SchedToken::CONDITIONAL)
        ASSERT_TRUE(wait_until([&completions] { return completions->load() == 1; }));
    else
        step(token, 2);

    EXPECT_EQ(completions->load(), 1);
    scheduler.reset();
    EXPECT_EQ(steps->load(), 1);
    EXPECT_EQ(completions->load(), 1);
    EXPECT_FALSE(routine->is_active());

    routine.reset();
    EXPECT_EQ(completions->load(), 1);
}

TEST_P(RoutineCompletionTest, CompletionFiresWhenCancellationIsApplied)
{
    const SchedToken token = GetParam();
    auto steps = scheduler_make_count();
    auto completions = scheduler_make_count();
    auto routine = make_counting(token, steps);
    routine->on_complete([completions] { completions->fetch_add(1); });

    if (token == SchedToken::FRAME_ACCURATE)
        use_frame_driver();

    scheduler->add_task(routine, { .name = "cooperative" });
    routine.reset();
    if (token == SchedToken::CONDITIONAL)
        ASSERT_TRUE(wait_until([&steps] { return steps->load() > 0; }));
    else
        step(token, 2);

    scheduler->cancel_task("cooperative");
    if (token == SchedToken::CONDITIONAL)
        ASSERT_TRUE(wait_until([&completions] { return completions->load() == 1; }));
    else {
        EXPECT_EQ(completions->load(), 0);
        step(token, 1);
        EXPECT_EQ(scheduler->get_task("cooperative"), nullptr);
    }

    EXPECT_EQ(completions->load(), 1);
    scheduler.reset();
    EXPECT_EQ(completions->load(), 1);
}

TEST_P(RoutineCompletionTest, CompletionDoesNotWaitForRetainedCancelledRoutine)
{
    const SchedToken token = GetParam();
    auto steps = scheduler_make_count();
    auto completions = scheduler_make_count();
    auto routine = make_counting(token, steps);
    routine->on_complete([completions] { completions->fetch_add(1); });

    if (token == SchedToken::FRAME_ACCURATE)
        use_frame_driver();

    scheduler->add_task(routine, { .name = "retained" });
    if (token == SchedToken::CONDITIONAL)
        ASSERT_TRUE(wait_until([&steps] { return steps->load() > 0; }));

    scheduler->cancel_task("retained");
    if (token == SchedToken::CONDITIONAL)
        ASSERT_TRUE(wait_until([&completions] { return completions->load() == 1; }));
    else {
        EXPECT_EQ(completions->load(), 0);
        step(token, 1);
        EXPECT_EQ(steps->load(), 0);
    }

    EXPECT_EQ(completions->load(), 1);
    scheduler.reset();
    EXPECT_EQ(completions->load(), 1);
    EXPECT_TRUE(routine->is_active());
    EXPECT_TRUE(routine->get_should_terminate());

    routine->set_should_terminate(true);
    EXPECT_EQ(completions->load(), 1);

    routine.reset();
    EXPECT_EQ(completions->load(), 1);
}

TEST_P(RoutineCompletionTest, CallbackAttachedAfterFinalSuspendRunsOnce)
{
    auto completions = scheduler_make_count();
    auto routine = make_finished(GetParam());

    ASSERT_FALSE(routine->is_active());
    routine->on_complete([completions] { completions->fetch_add(1); });
    EXPECT_EQ(completions->load(), 1);

    routine.reset();
    EXPECT_EQ(completions->load(), 1);
}

TEST_P(RoutineCompletionTest, CallbackAttachedAfterTerminationRunsOnce)
{
    auto completions = scheduler_make_count();
    auto routine = make_counting(GetParam(), scheduler_make_count());

    routine->set_should_terminate(true);
    routine->on_complete([completions] { completions->fetch_add(1); });
    EXPECT_EQ(completions->load(), 1);

    routine->set_should_terminate(true);
    routine.reset();
    EXPECT_EQ(completions->load(), 1);
}

TEST_P(RoutineCompletionTest, ThrowingCallbackIsInvokedOnce)
{
    auto completions = scheduler_make_count();
    auto routine = make_counting(GetParam(), scheduler_make_count());
    routine->on_complete([completions] {
        completions->fetch_add(1);
        throw std::runtime_error("completion callback");
    });

    routine->set_should_terminate(true);
    routine->set_should_terminate(true);
    EXPECT_EQ(completions->load(), 1);
}

TEST_P(RoutineCompletionTest, DiscardingUnterminatedRoutineDoesNotComplete)
{
    auto completions = scheduler_make_count();
    auto routine = make_counting(GetParam(), scheduler_make_count());
    routine->on_complete([completions] { completions->fetch_add(1); });

    routine.reset();
    EXPECT_EQ(completions->load(), 0);
}

TEST_P(RoutineCompletionTest, ConcurrentRegistrationAndTerminationNotifyOnce)
{
    for (int attempt = 0; attempt < 100; ++attempt) {
        auto completions = scheduler_make_count();
        auto routine = make_counting(GetParam(), scheduler_make_count());
        std::atomic<bool> start { false };

        std::thread register_callback([&] {
            while (!start.load(std::memory_order_acquire))
                std::this_thread::yield();
            routine->on_complete([completions] { completions->fetch_add(1); });
        });
        std::thread terminate([&] {
            while (!start.load(std::memory_order_acquire))
                std::this_thread::yield();
            routine->set_should_terminate(true);
        });

        start.store(true, std::memory_order_release);
        register_callback.join();
        terminate.join();
        EXPECT_EQ(completions->load(), 1) << "attempt " << attempt;
    }
}

TEST_P(RoutineCompletionTest, CallbackMayReleaseItsLastRoutineReference)
{
    auto completions = scheduler_make_count();
    auto routine = make_counting(GetParam(), scheduler_make_count());
    std::weak_ptr<Vruta::Routine> weak = routine;
    routine->on_complete([&routine, completions] {
        completions->fetch_add(1);
        routine.reset();
    });

    routine.get()->set_should_terminate(true);

    EXPECT_TRUE(weak.expired());
    EXPECT_EQ(completions->load(), 1);
}

TEST_P(RoutineCompletionTest, FinalSuspendCallbackMayReleaseItsLastRoutineReference)
{
    auto steps = scheduler_make_count();
    auto completions = scheduler_make_count();
    auto routine = make_single_step(GetParam(), steps);
    std::weak_ptr<Vruta::Routine> weak = routine;
    routine->on_complete([&routine, completions] {
        completions->fetch_add(1);
        routine.reset();
    });

    routine.get()->force_resume();

    EXPECT_TRUE(weak.expired());
    EXPECT_EQ(steps->load(), 1);
    EXPECT_EQ(completions->load(), 1);
}

TEST_P(RoutineCompletionTest, CallbackMayAddTaskDuringCancellationDrain)
{
    const SchedToken token = GetParam();
    auto original = make_counting(token, scheduler_make_count());
    auto replacement = make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count());
    auto completions = scheduler_make_count();
    original->on_complete([this, replacement, completions] {
        scheduler->add_task(replacement, { .name = "replacement" });
        completions->fetch_add(1);
    });

    scheduler->add_task(original, { .name = "original" });
    if (token != SchedToken::CONDITIONAL)
        step(token, 1);

    ASSERT_TRUE(scheduler->cancel_task("original"));
    if (token == SchedToken::CONDITIONAL)
        ASSERT_TRUE(wait_until([&completions] { return completions->load() == 1; }));
    else
        step(token, 1);

    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);
    EXPECT_EQ(completions->load(), 1);
    EXPECT_EQ(scheduler->get_task("replacement"), replacement);
}

INSTANTIATE_TEST_SUITE_P(
    Tokens,
    RoutineCompletionTest,
    ::testing::Values(
        SchedToken::SAMPLE_ACCURATE,
        SchedToken::FRAME_ACCURATE,
        SchedToken::MULTI_RATE,
        SchedToken::CONDITIONAL),
    [](const ::testing::TestParamInfo<SchedToken>& info) { return token_label(info.param); });

TEST_F(SchedulerTest, FreeRoutineRunsOnItsOwnThreadUntilCancelled)
{
    auto count = scheduler_make_count();
    auto routine = make_counting(SchedToken::CONDITIONAL, count);

    scheduler->add_task(routine, { .name = "free" });

    ASSERT_TRUE(wait_until([&count] { return count->load() >= 3; }));

    EXPECT_TRUE(scheduler->cancel_task("free"));
    EXPECT_TRUE(settles(count));
}

TEST_F(SchedulerTest, AFreeRoutineToldToStopIsNeverResumedAndGivesUpItsName)
{
    auto stopped = scheduler_make_count();
    auto completions = scheduler_make_count();
    auto routine = make_counting(SchedToken::CONDITIONAL, stopped);
    routine->on_complete([completions] { completions->fetch_add(1); });
    scheduler->add_task(routine, { .name = "same" });
    ASSERT_TRUE(wait_until([&stopped] { return stopped->load() >= 3; }));

    routine->set_should_terminate(true);
    EXPECT_TRUE(settles(stopped));
    EXPECT_TRUE(wait_until([&routine] { return routine.use_count() == 1; })) << "the worker still holds it";
    EXPECT_TRUE(scheduler->cancel_task(routine));
    EXPECT_EQ(completions->load(), 1);

    auto next = scheduler_make_count();
    scheduler->add_task(make_counting(SchedToken::CONDITIONAL, next), { .name = "same" });
    EXPECT_TRUE(wait_until([&next] { return next->load() >= 3; }));
}

TEST_F(SchedulerTest, AStoppedFreeRoutineNeitherHoldsBackTheOthersNorCompletesTwiceAtShutdown)
{
    auto stopped = scheduler_make_count();
    auto running = scheduler_make_count();
    auto completions = scheduler_make_count();
    auto routine = make_counting(SchedToken::CONDITIONAL, stopped);
    routine->on_complete([completions] { completions->fetch_add(1); });
    scheduler->add_task(routine, { .name = "stopped" });
    scheduler->add_task(Kriya::metro(0.002, [running] { running->fetch_add(1); }, SchedToken::CONDITIONAL), { .name = "metro" });
    scheduler->add_task(make_counting(SchedToken::CONDITIONAL, running), { .name = "polled" });
    ASSERT_TRUE(wait_until([&stopped] { return stopped->load() >= 3; }));

    routine->set_should_terminate(true);
    EXPECT_TRUE(settles(stopped));
    const int reached = running->load();
    EXPECT_TRUE(wait_until([&] { return running->load() >= reached + 10; }));

    scheduler->terminate_all_tasks();
    EXPECT_EQ(completions->load(), 1);
    EXPECT_TRUE(scheduler->get_task_names(SchedToken::CONDITIONAL).empty());
}

TEST_F(SchedulerTest, FreeRoutineCancelledByRoutineBeforeItIsRegistered)
{
    auto count = scheduler_make_count();
    auto routine = make_counting(SchedToken::CONDITIONAL, count);

    scheduler->add_task(routine, { .name = "free" });
    EXPECT_TRUE(scheduler->cancel_task(routine));

    EXPECT_TRUE(settles(count));
}

//-----------------------------------------------------------------------------
// Pause, resume, terminate, restart
//-----------------------------------------------------------------------------

TEST_F(SchedulerTest, WorkerRoutinesCancelledRightAfterTheyAreAddedAllEndOnceAndAreLetGo)
{
    constexpr int ROUNDS = 400;
    auto steps = scheduler_make_count();
    std::vector<Count> completions;
    for (int i = 0; i < ROUNDS; ++i) {
        auto completed = completions.emplace_back(scheduler_make_count());
        auto routine = make_counting(SchedToken::CONDITIONAL, steps);
        routine->on_complete([completed] { completed->fetch_add(1); });
        scheduler->add_task(routine, { .name = "churn_" + std::to_string(i % 7) });
        if (i % 3 == 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        EXPECT_TRUE(scheduler->cancel_task(routine));
        routine.reset();
        if (i % 16 == 15) {
            ASSERT_TRUE(wait_until([&steps] { return steps.use_count() == 1; })) << "a cancelled routine is still held";
        }
    }
    EXPECT_TRUE(std::ranges::all_of(completions, [](const Count& c) { return c->load() == 1; }));
}

TEST_F(SchedulerTest, ShutdownLetsAWaitingWorkerRoutineCleanUpButNotOneThatWasCancelled)
{
    const auto body = [](Count ready, Count cleaned) -> Vruta::FreeRoutine {
        auto& promise = co_await Kriya::GetFreePromise {};
        ready->fetch_add(1);
        co_await Kriya::SteadyDelay { 30.0 };
        if (promise.should_terminate) {
            cleaned->fetch_add(1);
        }
    };
    auto ready = scheduler_make_count();
    auto waiting = scheduler_make_count();
    auto cancelled = scheduler_make_count();
    const auto routine = std::make_shared<Vruta::FreeRoutine>(body(ready, cancelled));
    scheduler->add_task(std::make_shared<Vruta::FreeRoutine>(body(ready, waiting)), { .name = "waiting" });
    scheduler->add_task(routine, { .name = "cancelled" });
    ASSERT_TRUE(wait_until([&ready] { return ready->load() == 2; }));

    EXPECT_TRUE(scheduler->cancel_task(routine));
    scheduler->terminate_all_tasks();

    EXPECT_EQ(waiting->load(), 1);
    EXPECT_EQ(cancelled->load(), 0);
}

TEST_F(SchedulerTest, CancellingAWorkerRoutineThatWasNeverAddedOrAlreadyEndedIsHarmless)
{
    auto count = scheduler_make_count();
    const auto unknown = make_counting(SchedToken::CONDITIONAL, count);
    EXPECT_TRUE(scheduler->cancel_task(unknown));
    EXPECT_EQ(count->load(), 0);

    auto other = scheduler_make_count();
    scheduler->add_task(make_counting(SchedToken::CONDITIONAL, other), { .name = "other" });
    auto completions = scheduler_make_count();
    const auto brief = Kriya::sequence({ { 0.0, [count] { count->fetch_add(1); } } }, SchedToken::CONDITIONAL);
    brief->on_complete([completions] { completions->fetch_add(1); });
    scheduler->add_task(brief, { .name = "brief" });
    ASSERT_TRUE(wait_until([&completions] { return completions->load() == 1; }));

    EXPECT_TRUE(scheduler->cancel_task(brief));

    EXPECT_EQ(count->load(), 1);
    EXPECT_EQ(completions->load(), 1);
    const int reached = other->load();
    EXPECT_TRUE(wait_until([&] { return other->load() > reached + 3; }));
}

TEST_F(SchedulerTest, CancellingOneOfTwoRoutinesNeverTouchesTheOtherOfTheSameNameOnAnotherWorker)
{
    const auto other = scheduler->add_worker("other");
    auto kept = scheduler_make_count();
    auto gone = scheduler_make_count();
    auto keep = Kriya::metro(0.001, [kept] { kept->fetch_add(1); }, SchedToken::CONDITIONAL, other);
    auto cancel = Kriya::metro(0.001, [gone] { gone->fetch_add(1); }, SchedToken::CONDITIONAL);
    scheduler->add_task(keep, { .name = "same" });
    scheduler->add_task(cancel, { .name = "same" });
    ASSERT_TRUE(wait_until([&] { return kept->load() > 0 && gone->load() > 0; }));

    EXPECT_TRUE(scheduler->cancel_task(cancel));

    EXPECT_TRUE(settles(gone));
    const int reached = kept->load();
    EXPECT_TRUE(wait_until([&] { return kept->load() > reached + 5; }));
}

class PauseTest : public SchedulerParamTest<SchedToken> { };

TEST_P(PauseTest, PauseStopsResumingAndResumeContinues)
{
    const SchedToken token = GetParam();
    if (token == SchedToken::FRAME_ACCURATE) {
        use_frame_driver();
    }

    auto count = scheduler_make_count();
    scheduler->add_task(make_counting(token, count), { .name = "paused" });
    step(token, 3);

    const int running = count->load();
    EXPECT_GT(running, 0);

    scheduler->pause_all_tasks();
    step(token, 10);
    EXPECT_EQ(count->load(), running);

    scheduler->resume_all_tasks();
    step(token, 10);
    EXPECT_GT(count->load(), running);
}

INSTANTIATE_TEST_SUITE_P(
    Tokens,
    PauseTest,
    ::testing::Values(SchedToken::SAMPLE_ACCURATE, SchedToken::FRAME_ACCURATE),
    [](const ::testing::TestParamInfo<SchedToken>& info) { return token_label(info.param); });

TEST_F(SchedulerTest, ResumeRestoresEachRoutinesOwnFlag)
{
    auto resumable = make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count());
    auto held = make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count());
    held->set_auto_resume(false);

    scheduler->add_task(resumable, { .name = "resumable" });
    scheduler->add_task(held, { .name = "held" });
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);

    scheduler->pause_all_tasks();
    EXPECT_FALSE(resumable->get_auto_resume());
    EXPECT_FALSE(held->get_auto_resume());

    scheduler->resume_all_tasks();
    EXPECT_TRUE(resumable->get_auto_resume());
    EXPECT_FALSE(held->get_auto_resume());
}

using TerminateParam = std::tuple<SchedToken, bool>;

std::string terminate_label(const ::testing::TestParamInfo<TerminateParam>& info)
{
    return token_label(std::get<0>(info.param)) + (std::get<1>(info.param) ? "_Registered" : "_Pending");
}

class TerminateAllTest : public SchedulerParamTest<TerminateParam> { };

TEST_P(TerminateAllTest, EndsEveryRoutineAndClearsTheList)
{
    const auto& [token, registered] = GetParam();
    if (token == SchedToken::FRAME_ACCURATE) {
        use_frame_driver();
    }

    auto first_count = scheduler_make_count();
    auto second_count = scheduler_make_count();
    auto first = make_counting(token, first_count);
    auto second = make_counting(token, second_count);

    scheduler->add_task(first, { .name = "first" });
    scheduler->add_task(second, { .name = "second" });

    if (registered) {
        step(token, 3);
    }

    scheduler->terminate_all_tasks();

    EXPECT_TRUE(first->get_should_terminate());
    EXPECT_TRUE(second->get_should_terminate());
    EXPECT_FALSE(first->is_active());
    EXPECT_FALSE(second->is_active());
    EXPECT_TRUE(scheduler->get_task_names().empty());
}

TEST_P(TerminateAllTest, ShutdownNotifiesEachCompletionOnce)
{
    const auto& [token, registered] = GetParam();
    auto first = make_counting(token, scheduler_make_count());
    auto second = make_counting(token, scheduler_make_count());
    auto completions = scheduler_make_count();
    first->on_complete([completions] { completions->fetch_add(1); });
    second->on_complete([completions] { completions->fetch_add(1); });

    scheduler->add_task(first, { .name = "first" });
    scheduler->add_task(second, { .name = "second" });
    if (registered)
        step(token, 1);

    scheduler->terminate_all_tasks();

    EXPECT_EQ(completions->load(), 2);
    EXPECT_TRUE(scheduler->get_task_names().empty());
}

INSTANTIATE_TEST_SUITE_P(
    Cases,
    TerminateAllTest,
    ::testing::Combine(
        ::testing::Values(SchedToken::SAMPLE_ACCURATE, SchedToken::FRAME_ACCURATE, SchedToken::MULTI_RATE),
        ::testing::Bool()),
    terminate_label);

//-----------------------------------------------------------------------------
// Termination barrier
//-----------------------------------------------------------------------------

class TerminationBarrierTest : public SchedulerParamTest<SchedToken> {
protected:
    void seat(const std::shared_ptr<Vruta::Routine>& routine, const std::string& name)
    {
        const SchedToken token = GetParam();
        if (token == SchedToken::FRAME_ACCURATE) {
            use_frame_driver();
        }
        scheduler->add_task(routine, { .name = name });
        if (token == SchedToken::CONDITIONAL) {
            ASSERT_TRUE(wait_until([this, &name] { return scheduler->get_task(name) != nullptr; }));
        } else {
            step(token, 1);
        }
    }
};

TEST_P(TerminationBarrierTest, SubmissionsFromCompletionCallbacksAreRejected)
{
    const SchedToken token = GetParam();
    auto victim = make_counting(token, scheduler_make_count());
    auto trigger = make_counting(token, scheduler_make_count());
    auto intruder_steps = scheduler_make_count();
    auto intruder = make_counting(token, intruder_steps);
    auto fired = scheduler_make_count();
    auto cancel_accepted = scheduler_make_count();
    auto cancel_routine_accepted = scheduler_make_count();
    auto restart_accepted = scheduler_make_count();
    auto saw_terminating = scheduler_make_count();

    trigger->on_complete([&, this] {
        scheduler->add_task(intruder, { .name = "intruder", .initialize = true });
        cancel_accepted->store(scheduler->cancel_task("victim") ? 1 : 0);
        cancel_routine_accepted->store(scheduler->cancel_task(victim) ? 1 : 0);
        restart_accepted->store(scheduler->restart_task("victim") ? 1 : 0);
        saw_terminating->store(scheduler->is_terminating() ? 1 : 0);
        fired->fetch_add(1);
    });

    seat(victim, "victim");
    seat(trigger, "trigger");

    scheduler->terminate_all_tasks();

    EXPECT_EQ(fired->load(), 1);
    EXPECT_EQ(saw_terminating->load(), 1);
    EXPECT_EQ(cancel_accepted->load(), 0);
    EXPECT_EQ(cancel_routine_accepted->load(), 0);
    EXPECT_EQ(restart_accepted->load(), 0);
    EXPECT_EQ(intruder_steps->load(), 0);
    EXPECT_FALSE(scheduler->is_terminating());
    EXPECT_EQ(scheduler->get_task("intruder"), nullptr);

    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 2);
    step(token, 2);
    EXPECT_EQ(scheduler->get_task("intruder"), nullptr);
    EXPECT_TRUE(scheduler->get_task_names(token).empty());
    EXPECT_EQ(intruder_steps->load(), 0);
}

TEST_P(TerminationBarrierTest, RecursiveTerminationFromCallbackReturnsWithoutRepeating)
{
    const SchedToken token = GetParam();
    auto routine = make_counting(token, scheduler_make_count());
    auto other = make_counting(token, scheduler_make_count());
    auto completions = scheduler_make_count();
    auto other_completions = scheduler_make_count();
    routine->on_complete([this, completions] {
        scheduler->terminate_all_tasks();
        completions->fetch_add(1);
    });
    other->on_complete([other_completions] { other_completions->fetch_add(1); });

    seat(routine, "routine");
    seat(other, "other");

    scheduler->terminate_all_tasks();

    EXPECT_EQ(completions->load(), 1);
    EXPECT_EQ(other_completions->load(), 1);
    EXPECT_FALSE(scheduler->is_terminating());
    EXPECT_TRUE(scheduler->get_task_names(token).empty());
}

TEST_P(TerminationBarrierTest, RepeatedTerminationIsHarmlessAndSchedulerIsReusable)
{
    const SchedToken token = GetParam();
    auto first = make_counting(token, scheduler_make_count());
    auto completions = scheduler_make_count();
    first->on_complete([completions] { completions->fetch_add(1); });
    seat(first, "first");

    scheduler->terminate_all_tasks();
    scheduler->terminate_all_tasks();

    EXPECT_EQ(completions->load(), 1);
    EXPECT_FALSE(scheduler->is_terminating());

    auto later_steps = scheduler_make_count();
    auto later = make_counting(token, later_steps);
    seat(later, "later");

    if (token == SchedToken::CONDITIONAL) {
        EXPECT_TRUE(wait_until([&later_steps] { return later_steps->load() > 0; }));
    } else {
        step(token, 3);
        EXPECT_GT(later_steps->load(), 0);
    }
    EXPECT_EQ(scheduler->get_task("later"), later);

    scheduler->terminate_all_tasks();
    EXPECT_TRUE(scheduler->get_task_names(token).empty());
    EXPECT_TRUE(later->get_should_terminate());
}

TEST_P(TerminationBarrierTest, TerminationFromCallbackDuringOrdinaryDrainIsIgnored)
{
    const SchedToken token = GetParam();
    auto cancelled = make_counting(token, scheduler_make_count());
    auto bystander = make_counting(token, scheduler_make_count());
    auto fired = scheduler_make_count();
    cancelled->on_complete([this, fired] {
        scheduler->terminate_all_tasks();
        fired->fetch_add(1);
    });

    seat(cancelled, "cancelled");
    seat(bystander, "bystander");

    ASSERT_TRUE(scheduler->cancel_task("cancelled"));
    if (token == SchedToken::CONDITIONAL) {
        ASSERT_TRUE(wait_until([&] { return fired->load() == 1 && !scheduler->get_task("cancelled"); }));
    } else {
        step(token, 1);
    }

    EXPECT_EQ(fired->load(), 1);
    EXPECT_FALSE(scheduler->is_terminating());
    EXPECT_EQ(scheduler->get_task("bystander"), bystander);
    EXPECT_FALSE(bystander->get_should_terminate());
    EXPECT_EQ(scheduler->get_task("cancelled"), nullptr);
}

TEST_P(TerminationBarrierTest, QueuedCancelAndReplacementAreResolvedBeforeClearing)
{
    const SchedToken token = GetParam();
    if (token == SchedToken::CONDITIONAL) {
        GTEST_SKIP() << "Conditional queue is drained concurrently by its worker";
    }

    auto original = make_counting(token, scheduler_make_count());
    auto replacement = make_counting(token, scheduler_make_count());
    auto cancelled = make_counting(token, scheduler_make_count());
    auto completions = scheduler_make_count();
    original->on_complete([completions] { completions->fetch_add(1); });
    replacement->on_complete([completions] { completions->fetch_add(1); });
    cancelled->on_complete([completions] { completions->fetch_add(1); });

    seat(original, "same");
    seat(cancelled, "cancelled");
    scheduler->add_task(replacement, { .name = "same" });
    ASSERT_TRUE(scheduler->cancel_task("cancelled"));

    scheduler->terminate_all_tasks();

    EXPECT_EQ(completions->load(), 3);
    EXPECT_TRUE(original->get_should_terminate());
    EXPECT_TRUE(replacement->get_should_terminate());
    EXPECT_FALSE(replacement->is_active());
    EXPECT_TRUE(scheduler->get_task_names(token).empty());
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);
    EXPECT_TRUE(scheduler->get_task_names(token).empty());
}

TEST(SchedulerConditionalTermination, WorkerIsQuiescentOnceTerminationReturns)
{
    auto scheduler = std::make_shared<Vruta::TaskScheduler>(SCHEDULER_SAMPLE_RATE);
    auto steps = scheduler_make_count();
    auto completions = scheduler_make_count();
    auto routine = make_counting(SchedToken::CONDITIONAL, steps);
    routine->on_complete([completions] { completions->fetch_add(1); });

    scheduler->add_task(routine, { .name = "free" });
    ASSERT_TRUE(wait_until([&steps] { return steps->load() > 0; }));

    scheduler->terminate_all_tasks();

    const int after = steps->load();
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_EQ(steps->load(), after);
    EXPECT_EQ(completions->load(), 1);
    EXPECT_TRUE(scheduler->get_task_names(SchedToken::CONDITIONAL).empty());
}

TEST(SchedulerConditionalTermination, CallbackOnWorkerThreadCannotDeadlockTermination)
{
    auto scheduler = std::make_shared<Vruta::TaskScheduler>(SCHEDULER_SAMPLE_RATE);
    auto routine = make_counting(SchedToken::CONDITIONAL, scheduler_make_count());
    auto reentered = scheduler_make_count();
    routine->on_complete([&scheduler, reentered] {
        scheduler->terminate_all_tasks();
        reentered->fetch_add(1);
    });

    scheduler->add_task(routine, { .name = "free" });
    ASSERT_TRUE(wait_until([&] { return scheduler->get_task("free") != nullptr; }));
    ASSERT_TRUE(scheduler->cancel_task("free"));

    EXPECT_TRUE(wait_until([&reentered] { return reentered->load() == 1; }));
    scheduler->terminate_all_tasks();
    EXPECT_TRUE(scheduler->get_task_names(SchedToken::CONDITIONAL).empty());
}

TEST_F(SchedulerTest, AddedTasksHasEachFromTheMomentItIsAddedUntilItEnds)
{
    auto clocked = make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count());
    auto worked = make_counting(SchedToken::CONDITIONAL, scheduler_make_count());
    EXPECT_TRUE(scheduler->get_added_tasks().empty());

    scheduler->add_task(clocked);
    scheduler->add_task(worked);
    const auto listed = [this](const std::shared_ptr<Vruta::Routine>& task) {
        return std::ranges::contains(scheduler->get_added_tasks(), task);
    };
    EXPECT_EQ(scheduler->get_added_tasks().size(), 2U) << "before either thread has taken one up";
    EXPECT_TRUE(listed(clocked));
    EXPECT_TRUE(listed(worked));

    worked->set_should_terminate(true);
    EXPECT_FALSE(listed(worked));
    scheduler->cancel_task(clocked);
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);
    EXPECT_FALSE(listed(clocked));

    scheduler->add_task(make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count()));
    scheduler->terminate_all_tasks();
    EXPECT_TRUE(scheduler->get_added_tasks().empty());
}

TEST(SchedulerTerminationRace, AcceptedSubmissionsAreTerminatedAndRejectedOnesNeverStart)
{
    constexpr int ROUTINES = 200;
    auto scheduler = std::make_shared<Vruta::TaskScheduler>(SCHEDULER_SAMPLE_RATE);

    std::vector<std::shared_ptr<Vruta::Routine>> routines;
    std::vector<Count> completions;
    for (int i = 0; i < ROUTINES; ++i) {
        auto done = scheduler_make_count();
        auto routine = make_counting(SchedToken::SAMPLE_ACCURATE, scheduler_make_count());
        routine->on_complete([done] { done->fetch_add(1); });
        routines.push_back(routine);
        completions.push_back(done);
    }

    std::atomic<bool> go { false };
    std::thread adder([&] {
        while (!go.load()) {
            std::this_thread::yield();
        }
        for (int i = 0; i < ROUTINES; ++i) {
            scheduler->add_task(routines[i], { .name = "r" + std::to_string(i) });
        }
    });

    go.store(true);
    scheduler->terminate_all_tasks();
    adder.join();
    scheduler->terminate_all_tasks();

    for (int i = 0; i < ROUTINES; ++i) {
        EXPECT_LE(completions[i]->load(), 1) << "routine " << i;
        EXPECT_EQ(scheduler->get_task("r" + std::to_string(i)), nullptr) << "routine " << i;
    }
    EXPECT_TRUE(scheduler->get_task_names().empty());
    EXPECT_FALSE(scheduler->is_terminating());
}

INSTANTIATE_TEST_SUITE_P(
    Tokens,
    TerminationBarrierTest,
    ::testing::Values(
        SchedToken::SAMPLE_ACCURATE,
        SchedToken::FRAME_ACCURATE,
        SchedToken::MULTI_RATE,
        SchedToken::CONDITIONAL),
    [](const ::testing::TestParamInfo<SchedToken>& info) { return token_label(info.param); });

TEST_F(SchedulerTest, RestartTaskReturnsALineToItsStart)
{
    auto line = std::make_shared<Vruta::SoundRoutine>(Kriya::line(0.0F, 1.0F, 0.1F, 10, true));
    scheduler->add_task(line, { .name = "ramp", .initialize = true });

    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, scheduler->seconds_to_samples(0.1) + 1);

    const auto* ramp = line->get_state<Kriya::LineState>();
    ASSERT_NE(ramp, nullptr);
    EXPECT_NEAR(ramp->value, 1.0F, 0.001F);

    scheduler->restart_task("ramp");
    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 1);

    EXPECT_NEAR(ramp->value, 0.0F, 0.02F);
}

TEST_F(SchedulerTest, RestartOfAnUnknownNameDoesNothing)
{
    EXPECT_FALSE(scheduler->restart_task("nobody"));
}

//-----------------------------------------------------------------------------
// Activity and state
//-----------------------------------------------------------------------------

class ActivityTest : public SchedulerParamTest<SchedToken> { };

TEST_P(ActivityTest, ActiveTasksFollowRegistrationAndCancel)
{
    const SchedToken token = GetParam();
    if (token == SchedToken::FRAME_ACCURATE) {
        use_frame_driver();
    }

    EXPECT_FALSE(scheduler->has_active_tasks(token));

    auto routine = make_counting(token, scheduler_make_count());
    scheduler->add_task(routine, { .name = "activity" });
    EXPECT_FALSE(scheduler->has_active_tasks(token));

    step(token, 1);
    EXPECT_TRUE(scheduler->has_active_tasks(token));

    scheduler->cancel_task(routine);
    step(token, 1);
    EXPECT_FALSE(scheduler->has_active_tasks(token));
}

TEST_P(ActivityTest, FinishedRoutinesAreNotActive)
{
    const SchedToken token = GetParam();

    auto routine = make_finished(token);
    scheduler->add_task(routine, { .name = "done" });
    step(token, 2);

    EXPECT_FALSE(routine->is_active());
    EXPECT_FALSE(scheduler->has_active_tasks(token));
}

INSTANTIATE_TEST_SUITE_P(
    Tokens,
    ActivityTest,
    ::testing::Values(SchedToken::SAMPLE_ACCURATE, SchedToken::FRAME_ACCURATE, SchedToken::MULTI_RATE),
    [](const ::testing::TestParamInfo<SchedToken>& info) { return token_label(info.param); });

//-----------------------------------------------------------------------------
// Token processors
//-----------------------------------------------------------------------------

TEST_F(SchedulerTest, CustomProcessorReceivesOnlyItsTokenTasks)
{
    std::vector<std::shared_ptr<Vruta::Routine>> seen;
    uint64_t seen_units = 0;

    scheduler->register_token_processor(
        SchedToken::FRAME_ACCURATE,
        [&seen, &seen_units](const std::vector<std::shared_ptr<Vruta::Routine>>& tasks, uint64_t units) {
            seen = tasks;
            seen_units = units;
        });

    auto graphics_count = scheduler_make_count();
    auto sound_count = scheduler_make_count();
    auto graphics = make_counting(SchedToken::FRAME_ACCURATE, graphics_count);
    auto sound = make_counting(SchedToken::SAMPLE_ACCURATE, sound_count);

    scheduler->add_task(graphics, { .name = "graphics" });
    scheduler->add_task(sound, { .name = "sound" });

    scheduler->process_token(SchedToken::FRAME_ACCURATE, 3);

    ASSERT_EQ(seen.size(), 1U);
    EXPECT_EQ(seen[0], graphics);
    EXPECT_EQ(seen_units, 3U);
    EXPECT_EQ(graphics_count->load(), 0);

    scheduler->process_token(SchedToken::SAMPLE_ACCURATE, 2);
    EXPECT_EQ(sound_count->load(), 2);
}

TEST_F(SchedulerTest, CustomProcessorReplacesDefaultProcessing)
{
    auto count = scheduler_make_count();
    use_frame_driver();

    scheduler->add_task(make_counting(SchedToken::FRAME_ACCURATE, count), { .name = "driven" });
    scheduler->process_token(SchedToken::FRAME_ACCURATE, 4);

    EXPECT_EQ(count->load(), 4);
    EXPECT_EQ(scheduler->current_units(SchedToken::FRAME_ACCURATE), 0U);
}

TEST_F(SchedulerTest, OnDemandProcessorIsInvokedWithItsUnits)
{
    uint64_t seen_units = 0;

    scheduler->register_token_processor(
        SchedToken::ON_DEMAND,
        [&seen_units](const std::vector<std::shared_ptr<Vruta::Routine>>&, uint64_t units) {
            seen_units = units;
        });

    scheduler->process_token(SchedToken::ON_DEMAND, 4);

    EXPECT_EQ(seen_units, 4U);
}

TEST_F(SchedulerTest, ANameReplacedOnAWorkerCanBeReadThroughout)
{
    const auto add = [this](int index) {
        scheduler->add_task(make_counting(SchedToken::CONDITIONAL, scheduler_make_count()),
            { .name = "churn" + std::to_string(index % 4) });
    };
    for (int i = 0; i < 4; ++i) {
        add(i);
    }
    ASSERT_TRUE(wait_until([this] { return scheduler->get_task("churn3") != nullptr; }));

    int missing = 0;
    for (int i = 0; i < 5000; ++i) {
        add(i);
        for (int read = 0; read < 50; ++read) {
            if (!scheduler->get_task("churn3")) {
                ++missing;
            }
        }
    }
    EXPECT_EQ(missing, 0);

    ASSERT_TRUE(scheduler->cancel_task(scheduler->get_task("churn0")));
    EXPECT_TRUE(wait_until([this] { return scheduler->get_task("churn0") == nullptr; }));

    scheduler->terminate_all_tasks();
    EXPECT_EQ(scheduler->get_task("churn3"), nullptr);
}

} // namespace MayaFlux::Test
