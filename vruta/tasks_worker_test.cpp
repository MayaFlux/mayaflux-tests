#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kriya/Tasks.hpp"
#include "MayaFlux/Vruta/Routine.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    using Events = std::vector<std::pair<double, std::function<void()>>>;

    constexpr auto k_worker = Vruta::ProcessingToken::CONDITIONAL;

    template <typename Predicate>
    bool within(Predicate&& predicate, std::chrono::milliseconds limit = 2000ms)
    {
        const auto deadline = Clock::now() + limit;
        while (Clock::now() < deadline) {
            if (predicate()) {
                return true;
            }
            std::this_thread::sleep_for(1ms);
        }
        return predicate();
    }

    /** metro and sequence on the worker thread, which counts wall-clock seconds and needs nobody to tick it. */
    class TasksOnWorkerTest : public ::testing::Test {
    protected:
        /** What a callback saw. Shared, so one that runs late writes nowhere it should not. */
        struct Seen {
            std::mutex mutex;
            std::vector<int> order;
            std::vector<Clock::time_point> times;
            std::vector<std::thread::id> threads;

            void add(int what)
            {
                const std::scoped_lock lock(mutex);
                order.push_back(what);
                times.push_back(Clock::now());
                threads.push_back(std::this_thread::get_id());
            }

            size_t count()
            {
                const std::scoped_lock lock(mutex);
                return order.size();
            }
        };

        void TearDown() override { scheduler->terminate_all_tasks(); }

        [[nodiscard]] std::function<void()> note(int what) const
        {
            return [seen = seen, what] { seen->add(what); };
        }

        std::shared_ptr<Seen> seen = std::make_shared<Seen>();
        std::shared_ptr<Vruta::TaskScheduler> scheduler = std::make_shared<Vruta::TaskScheduler>(48000U);
    };

    TEST_F(TasksOnWorkerTest, MetroRunsOnOneOtherThreadNoFasterThanItsInterval)
    {
        scheduler->add_task(Kriya::metro(0.01, note(0), k_worker), { .name = "beat" });
        ASSERT_TRUE(within([&] { return seen->count() >= 5; }));
        ASSERT_TRUE(scheduler->cancel_task("beat"));

        const std::scoped_lock lock(seen->mutex);
        for (size_t i = 0; i < 5; ++i) {
            EXPECT_NE(seen->threads[i], std::this_thread::get_id());
            EXPECT_EQ(seen->threads[i], seen->threads[0]);
            if (i > 0) {
                EXPECT_GE(seen->times[i] - seen->times[i - 1], 10ms) << i;
            }
        }
    }

    TEST_F(TasksOnWorkerTest, ACancelledMetroFallsSilentWhileAnotherGoesOn)
    {
        const auto other = std::make_shared<Seen>();
        scheduler->add_task(Kriya::metro(0.002, note(0), k_worker), { .name = "stopped" });
        scheduler->add_task(Kriya::metro(0.002, [other] { other->add(0); }, k_worker), { .name = "running" });
        ASSERT_TRUE(within([&] { return seen->count() >= 2 && other->count() >= 2; }));

        ASSERT_TRUE(scheduler->cancel_task("stopped"));
        std::this_thread::sleep_for(30ms);
        const size_t stopped = seen->count();
        const size_t running = other->count();

        EXPECT_TRUE(within([&] { return other->count() >= running + 5; }));
        EXPECT_EQ(seen->count(), stopped);
    }

    TEST_F(TasksOnWorkerTest, AMetroWithNoRealIntervalPacesItselfAndCanStillBeCancelled)
    {
        for (const double interval : { 0.0, -1.0, std::numeric_limits<double>::quiet_NaN() }) {
            seen = std::make_shared<Seen>();
            scheduler->add_task(Kriya::metro(interval, note(0), k_worker), { .name = "bare" });
            EXPECT_TRUE(within([&] { return seen->count() >= 4; })) << interval;
            EXPECT_TRUE(scheduler->cancel_task("bare")) << interval;
            std::this_thread::sleep_for(20ms);

            const size_t stopped = seen->count();
            std::this_thread::sleep_for(20ms);
            EXPECT_EQ(seen->count(), stopped) << interval;

            const std::scoped_lock lock(seen->mutex);
            for (size_t i = 1; i < 4; ++i) {
                EXPECT_GE(seen->times[i] - seen->times[i - 1], 1ms) << interval;
            }
        }
    }

#ifndef _WIN32
    TEST_F(TasksOnWorkerTest, AMetroStoppedByItsOwnCallbackFallsSilentAndLeavesTheWorkerIdle)
    {
        const auto self = std::make_shared<std::weak_ptr<Vruta::Routine>>();
        const auto routine = Kriya::metro(
            0.001, [self, beat = note(0)] {
                beat();
                if (const auto live = self->lock()) {
                    live->set_should_terminate(true);
                }
            },
            k_worker);
        *self = routine;
        scheduler->add_task(routine, { .name = "stops_itself" });
        ASSERT_TRUE(within([&] { return seen->count() == 1; }));
        std::this_thread::sleep_for(20ms);

        const std::clock_t before = std::clock();
        std::this_thread::sleep_for(200ms);
        const double busy = static_cast<double>(std::clock() - before) / CLOCKS_PER_SEC;

        EXPECT_LT(busy, 0.1) << "the worker spins on a deadline nobody will take";
        EXPECT_EQ(seen->count(), 1U);
    }
#endif

    TEST_F(TasksOnWorkerTest, ARoutineStoppedFromInsideLeavesTheOthersOnItsWorkerRunning)
    {
        const auto self = std::make_shared<std::weak_ptr<Vruta::Routine>>();
        const auto routine = Kriya::each_cycle(
            [self, beat = note(1)] {
                beat();
                if (const auto live = self->lock()) {
                    live->set_should_terminate(true);
                }
            },
            k_worker);
        *self = routine;
        scheduler->add_task(Kriya::metro(0.002, note(0), k_worker), { .name = "goes_on" });
        scheduler->add_task(routine, { .name = "stops_itself" });

        EXPECT_TRUE(within([&] { return seen->count() >= 20; }));
        ASSERT_TRUE(scheduler->cancel_task("stops_itself"));
        const size_t reached = seen->count();
        EXPECT_TRUE(within([&] { return seen->count() >= reached + 5; }));

        const std::scoped_lock lock(seen->mutex);
        EXPECT_EQ(std::ranges::count(seen->order, 1), 1);
    }

    TEST_F(TasksOnWorkerTest, EachCycleLeavesRoomForOthersAndFallsSilentWhenCancelled)
    {
        const auto other = std::make_shared<Seen>();
        scheduler->add_task(Kriya::each_cycle(note(0), k_worker), { .name = "cycle" });
        scheduler->add_task(Kriya::metro(0.005, [other] { other->add(0); }, k_worker), { .name = "beat" });

        ASSERT_TRUE(within([&] { return seen->count() >= 10 && other->count() >= 3; }));
        ASSERT_TRUE(scheduler->cancel_task("cycle"));
        std::this_thread::sleep_for(20ms);
        const size_t stopped = seen->count();
        const size_t running = other->count();

        EXPECT_TRUE(within([&] { return other->count() >= running + 5; }));
        EXPECT_EQ(seen->count(), stopped);
    }

    TEST_F(TasksOnWorkerTest, EachCycleAloneWaitsThePollIntervalBetweenCalls)
    {
        scheduler->set_conditional_poll_interval(10ms);
        scheduler->add_task(Kriya::each_cycle(note(0), k_worker), { .name = "cycle" });
        ASSERT_TRUE(within([&] { return seen->count() >= 10; }));

        const std::scoped_lock lock(seen->mutex);
        for (size_t i = 5; i < 10; ++i) {
            EXPECT_GE(seen->times[i] - seen->times[i - 1], 10ms) << i;
        }
    }

    TEST_F(TasksOnWorkerTest, EachCycleRunsAsOftenAsThePollIntervalAsks)
    {
        scheduler->set_conditional_poll_interval(100us);
        const auto start = Clock::now();
        scheduler->add_task(Kriya::each_cycle(note(0), k_worker), { .name = "cycle" });

        ASSERT_TRUE(within([&] { return seen->count() >= 500; }));

        EXPECT_LT(Clock::now() - start, 400ms);
    }

    TEST_F(TasksOnWorkerTest, EachCycleRunsWhenTheWorkerIsWoken)
    {
        scheduler->set_conditional_poll_interval(1h);
        scheduler->add_task(Kriya::each_cycle(note(0), k_worker), { .name = "cycle" });
        ASSERT_TRUE(within([&] { return seen->count() >= 1; }));
        std::this_thread::sleep_for(50ms);
        const size_t resting = seen->count();

        scheduler->wake_conditional();

        EXPECT_TRUE(within([&] { return seen->count() > resting; }));
    }

    TEST_F(TasksOnWorkerTest, ARestartedEachCycleGoesOn)
    {
        scheduler->set_conditional_poll_interval(1h);
        const auto routine = Kriya::each_cycle(note(0), k_worker);
        scheduler->add_task(routine, { .name = "cycle" });
        ASSERT_TRUE(within([&] { return seen->count() >= 1; }));
        std::this_thread::sleep_for(50ms);

        ASSERT_TRUE(routine->restart());
        const size_t restarted = seen->count();
        scheduler->wake_conditional();

        EXPECT_TRUE(routine->is_active());
        EXPECT_TRUE(within([&] { return seen->count() > restarted; }));
    }

    TEST_F(TasksOnWorkerTest, AnIntervalShorterThanAMillisecondIsKept)
    {
        const auto start = Clock::now();
        scheduler->add_task(Kriya::metro(0.0001, note(0), k_worker), { .name = "fast" });

        ASSERT_TRUE(within([&] { return seen->count() >= 200; }));

        EXPECT_LT(Clock::now() - start, 200ms);
    }

    TEST_F(TasksOnWorkerTest, SequenceFiresInOrderEachAfterTheOneBefore)
    {
        const auto start = Clock::now();
        const auto routine = Kriya::sequence(Events { { 0.0, note(0) }, { 0.02, note(1) }, { 0.0, note(2) }, { 0.03, note(3) } }, k_worker);
        scheduler->add_task(routine, { .name = "steps" });

        ASSERT_TRUE(within([&] { return seen->count() == 4; }));
        EXPECT_TRUE(within([&] { return !routine->is_active(); }));

        const std::scoped_lock lock(seen->mutex);
        EXPECT_EQ(seen->order, (std::vector<int> { 0, 1, 2, 3 }));
        EXPECT_GE(seen->times[1] - start, 20ms);
        EXPECT_GE(seen->times[3] - start, 50ms);
        for (const auto& thread : seen->threads) {
            EXPECT_NE(thread, std::this_thread::get_id());
        }
    }

    TEST_F(TasksOnWorkerTest, ASequenceCancelledPartWayRunsNothingMore)
    {
        scheduler->add_task(Kriya::sequence(Events { { 0.0, note(0) }, { 0.05, note(1) }, { 0.0, note(2) } }, k_worker), { .name = "cut" });
        ASSERT_TRUE(within([&] { return seen->count() == 1; }));

        ASSERT_TRUE(scheduler->cancel_task("cut"));
        std::this_thread::sleep_for(100ms);

        EXPECT_EQ(seen->count(), 1U);
    }

    TEST_F(TasksOnWorkerTest, AnEmptySequenceEnds)
    {
        const auto routine = Kriya::sequence({}, k_worker);
        scheduler->add_task(routine, { .name = "nothing" });

        EXPECT_TRUE(within([&] { return !routine->is_active(); }));
    }

    TEST_F(TasksOnWorkerTest, ShuttingDownDoesNotWaitForWhatIsFarAway)
    {
        scheduler->add_task(Kriya::metro(1000.0, note(0), k_worker), { .name = "slow" });
        scheduler->add_task(Kriya::sequence(Events { { std::numeric_limits<double>::infinity(), note(1) } }, k_worker), { .name = "never" });
        ASSERT_TRUE(within([&] { return seen->count() == 1; }));

        const auto start = Clock::now();
        scheduler->terminate_all_tasks();

        EXPECT_LT(Clock::now() - start, 1s);
        EXPECT_EQ(seen->count(), 1U);
    }

} // namespace
} // namespace MayaFlux::Test
