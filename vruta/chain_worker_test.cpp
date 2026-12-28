#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kriya/Chain.hpp"
#include "MayaFlux/Vruta/BroadcastSource.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

using namespace std::chrono_literals;
using SchedToken = Vruta::ProcessingToken;

namespace {

    constexpr unsigned int CHAIN_WORKER_SAMPLE_RATE = 48000;

    template <typename Predicate>
    bool eventually(Predicate&& predicate, std::chrono::milliseconds limit = 2000ms)
    {
        const auto deadline = std::chrono::steady_clock::now() + limit;
        while (std::chrono::steady_clock::now() < deadline) {
            if (predicate()) {
                return true;
            }
            std::this_thread::sleep_for(1ms);
        }
        return predicate();
    }

} // namespace

class WorkerChainTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        scheduler = std::make_shared<Vruta::TaskScheduler>(CHAIN_WORKER_SAMPLE_RATE);
    }

    void TearDown() override
    {
        scheduler->terminate_all_tasks();
        scheduler.reset();
    }

    Kriya::EventChain make_chain(const std::string& name)
    {
        return Kriya::EventChain(scheduler, name, SchedToken::CONDITIONAL);
    }

    std::shared_ptr<Vruta::TaskScheduler> scheduler;
};

TEST_F(WorkerChainTest, ARunsItsStepsOffTheCreatingThread)
{
    std::atomic<bool> done { false };
    std::thread::id ran_on;

    auto chain = make_chain("off_thread");
    chain.then([&]() {
        ran_on = std::this_thread::get_id();
        done.store(true);
    }).start();

    ASSERT_TRUE(eventually([&] { return done.load(); }));
    EXPECT_NE(ran_on, std::this_thread::get_id());
}

TEST_F(WorkerChainTest, OnWorkerPutsTheChainOnThatWorkersThread)
{
    const auto worker = scheduler->add_worker("chains");
    std::atomic<int> done { 0 };
    std::thread::id on_default;
    std::thread::id on_worker;

    auto home = make_chain("home");
    home.then([&]() {
            on_default = std::this_thread::get_id();
            done.fetch_add(1);
        })
        .start();

    auto away = make_chain("away");
    away.on_worker(worker)
        .then([&]() {
            on_worker = std::this_thread::get_id();
            done.fetch_add(1);
        })
        .start();

    ASSERT_TRUE(eventually([&] { return done.load() == 2; }));
    EXPECT_NE(on_default, on_worker);
}

TEST_F(WorkerChainTest, DelaysAreWallClockSeconds)
{
    std::atomic<bool> done { false };
    const auto start = std::chrono::steady_clock::now();

    auto chain = make_chain("wall_clock");
    chain.then([&]() { done.store(true); }, 0.05).start();

    ASSERT_TRUE(eventually([&] { return done.load(); }));
    EXPECT_GE(std::chrono::steady_clock::now() - start, 50ms);
}

TEST_F(WorkerChainTest, OnRunsTheActionWithTheSignalledValueOnTheWorker)
{
    auto source = std::make_shared<Vruta::BroadcastSource<int>>();
    std::atomic<int> value { 0 };
    std::thread::id ran_on;

    auto chain = make_chain("signal");
    chain.on<int>(source, [&](const int& signalled) {
             ran_on = std::this_thread::get_id();
             value.store(signalled);
         })
        .start();
    std::this_thread::sleep_for(20ms);

    source->signal(7);

    ASSERT_TRUE(eventually([&] { return value.load() == 7; }));
    EXPECT_NE(ran_on, std::this_thread::get_id());
}

TEST_F(WorkerChainTest, WhenRunsOnceTheConditionHolds)
{
    std::atomic<bool> ready { false };
    std::atomic<int> count { 0 };

    auto chain = make_chain("condition");
    chain.when([&]() { return ready.load(); }, [&]() { count.fetch_add(1); }).start();
    std::this_thread::sleep_for(20ms);
    EXPECT_EQ(count.load(), 0);

    ready.store(true);

    EXPECT_TRUE(eventually([&] { return count.load() == 1; }));
}

TEST_F(WorkerChainTest, ForeverWithZeroDelaysPacesItselfAtThePollInterval)
{
    struct Observations {
        std::array<std::chrono::steady_clock::time_point, 4> timestamps {};
        std::atomic<size_t> count { 0 };
    };

    const auto observations = std::make_shared<Observations>();
    scheduler->set_conditional_poll_interval(10ms);
    const auto interval = scheduler->conditional_poll_interval();

    auto chain = make_chain("paced");
    chain.then([observations]() {
             const auto index = observations->count.load(std::memory_order_relaxed);
             if (index < observations->timestamps.size()) {
                 observations->timestamps[index] = std::chrono::steady_clock::now();
             }
             observations->count.store(index + 1, std::memory_order_release);
         })
        .forever()
        .start();

    const bool progressed = eventually([&]() {
        return observations->count.load(std::memory_order_acquire) >= observations->timestamps.size();
    });
    chain.cancel();

    ASSERT_TRUE(progressed);
    for (size_t i = 1; i < observations->timestamps.size(); ++i) {
        EXPECT_GE(observations->timestamps[i] - observations->timestamps[i - 1], interval);
    }

    std::this_thread::sleep_for(50ms);
    const auto stopped = observations->count.load();
    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(observations->count.load(), stopped);
}

TEST_F(WorkerChainTest, UntilEndsTheChain)
{
    std::atomic<int> count { 0 };

    auto chain = make_chain("until");
    chain.then([&]() { count.fetch_add(1); }, 0.005)
        .until([&]() { return count.load() >= 3; })
        .start();

    ASSERT_TRUE(eventually([&] { return !chain.is_active(); }));
    EXPECT_EQ(count.load(), 3);
}

TEST_F(WorkerChainTest, AChainCancelledWhileItWaitsReportsOnceAndCanStartAgain)
{
    std::atomic<int> steps { 0 };
    std::atomic<int> reported { 0 };
    auto chain = make_chain("again");
    chain.then([&steps] { ++steps; }).then([&steps] { steps += 100; }, 30.0).on_complete([&reported] { ++reported; });

    chain.start();
    ASSERT_TRUE(eventually([&] { return steps.load() == 1; }));
    chain.cancel();
    EXPECT_FALSE(chain.is_active());
    EXPECT_TRUE(eventually([&] { return reported.load() == 1; }));

    chain.start();
    EXPECT_TRUE(eventually([&] { return steps.load() == 2; }));
    chain.cancel();
    EXPECT_TRUE(eventually([&] { return reported.load() == 2; }));
    EXPECT_EQ(steps.load(), 2);
}

TEST_F(WorkerChainTest, AChainCancelledJustBeforeShutdownRunsNoFurtherStep)
{
    for (int round = 0; round < 50; ++round) {
        std::atomic<int> steps { 0 };
        const auto local = std::make_shared<Vruta::TaskScheduler>(CHAIN_WORKER_SAMPLE_RATE);
        Kriya::EventChain chain(local, "cut", SchedToken::CONDITIONAL);
        chain.then([&steps] { ++steps; }).then([&steps] { steps += 100; }, 30.0);
        chain.start();
        ASSERT_TRUE(eventually([&] { return steps.load() == 1; }));

        chain.cancel();
        local->terminate_all_tasks();

        ASSERT_EQ(steps.load(), 1) << "round " << round;
    }
}

TEST_F(WorkerChainTest, CancelStopsForkedLanesAfterTheChainItselfEnded)
{
    std::atomic<int> beats { 0 };
    auto chain = make_chain("forking");
    chain.fork({ [&beats](Kriya::EventChain& lane) { lane.then([&beats] { ++beats; }, 0.001).forever(); } });
    chain.start();
    ASSERT_TRUE(eventually([&] { return !chain.is_active() && beats.load() >= 3; }));

    chain.cancel();

    std::this_thread::sleep_for(20ms);
    const int stopped = beats.load();
    std::this_thread::sleep_for(30ms);
    EXPECT_EQ(beats.load(), stopped);
}

TEST_F(WorkerChainTest, CancelReachesLanesOnTwoOtherWorkers)
{
    const auto quick = scheduler->add_worker("quick");
    const auto slow = scheduler->add_worker("slow");
    for (int round = 0; round < 40; ++round) {
        const auto beats = std::make_shared<std::array<std::atomic<int>, 2>>();
        const auto lane_on = [beats](Vruta::WorkerId worker, size_t which) {
            return [beats, worker, which](Kriya::EventChain& lane) {
                lane.on_worker(worker).then([beats, which] { ++(*beats)[which]; }, 0.0003).forever();
            };
        };
        {
            auto chain = make_chain("two");
            chain.parallel({ lane_on(quick, 0), lane_on(slow, 1) }).start();
            ASSERT_TRUE(eventually([&] { return (*beats)[0].load() > 1 && (*beats)[1].load() > 1; }));
            chain.cancel();
        }
        ASSERT_TRUE(eventually([&] { return beats.use_count() == 2; })) << "round " << round << ": a lane is still held";
    }
}

TEST_F(WorkerChainTest, StartingAndCancellingAtAnyMomentLeavesNothingRunning)
{
    const auto beats = std::make_shared<std::atomic<int>>(0);
    std::atomic<int> reported { 0 };
    constexpr int ROUNDS = 300;
    {
        auto chain = make_chain("any_moment");
        chain.then([beats] { ++*beats; }).then([beats] { ++*beats; }, 0.0001).forever().on_complete([&reported] { ++reported; });
        for (int round = 0; round < ROUNDS; ++round) {
            chain.start();
            if (round % 3 != 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(30 * (round % 7)));
            }
            chain.cancel();
        }
    }

    EXPECT_EQ(reported.load(), ROUNDS);
    EXPECT_TRUE(eventually([&] { return beats.use_count() == 1; }));
}

TEST_F(WorkerChainTest, ASchedulerDroppedWhileLanesRunIsDestroyedByItsOwner)
{
    for (int round = 0; round < 40; ++round) {
        const auto beats = std::make_shared<std::atomic<int>>(0);
        auto local = std::make_shared<Vruta::TaskScheduler>(CHAIN_WORKER_SAMPLE_RATE);
        {
            Kriya::EventChain chain(local, "", SchedToken::CONDITIONAL);
            chain.fork({ [beats](Kriya::EventChain& lane) { lane.then([beats] { ++*beats; }, 0.0002); } }).wait(0.0005).forever().start();
        }
        ASSERT_TRUE(eventually([&] { return beats->load() > 1; }));
        const std::weak_ptr<Vruta::TaskScheduler> watched = local;

        local.reset();

        ASSERT_TRUE(watched.expired()) << "round " << round;
        ASSERT_EQ(beats.use_count(), 1) << "round " << round;
    }
}

TEST_F(WorkerChainTest, ParallelLanesStartOnTheParentsWorkerAndTheChainWaitsForThem)
{
    const auto worker = scheduler->add_worker("lanes");
    std::mutex guard;
    std::vector<std::thread::id> threads;
    std::atomic<bool> after { false };

    const auto record = [&]() {
        const std::lock_guard lock(guard);
        threads.push_back(std::this_thread::get_id());
    };

    auto chain = make_chain("lanes");
    chain.on_worker(worker)
        .parallel({ [&](Kriya::EventChain& lane) { lane.then(record, 0.01); },
            [&](Kriya::EventChain& lane) { lane.then(record, 0.02); } })
        .then([&]() {
            record();
            after.store(true);
        })
        .start();

    ASSERT_TRUE(eventually([&] { return after.load(); }));

    const std::lock_guard lock(guard);
    ASSERT_EQ(threads.size(), 3U);
    EXPECT_EQ(threads[0], threads[1]);
    EXPECT_EQ(threads[1], threads[2]);
    EXPECT_NE(threads[0], std::this_thread::get_id());
}

TEST_F(WorkerChainTest, ALaneMayChooseAnotherWorker)
{
    const auto parent_worker = scheduler->add_worker("parent");
    const auto lane_worker = scheduler->add_worker("lane");
    std::atomic<int> done { 0 };
    std::thread::id parent_thread;
    std::thread::id lane_thread;

    auto chain = make_chain("lane_elsewhere");
    chain.on_worker(parent_worker)
        .parallel({ [&](Kriya::EventChain& lane) {
            lane.on_worker(lane_worker).then([&]() {
                lane_thread = std::this_thread::get_id();
                done.fetch_add(1);
            });
        } })
        .then([&]() {
            parent_thread = std::this_thread::get_id();
            done.fetch_add(1);
        })
        .start();

    ASSERT_TRUE(eventually([&] { return done.load() == 2; }));
    EXPECT_NE(parent_thread, lane_thread);
}

}
