#include "gtest/gtest.h"
#include "../support/concurrent_support.hpp"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Kriya/Awaiters/ConditionAwaiter.hpp"
#include "MayaFlux/Kriya/Awaiters/DelayAwaiters.hpp"
#include "MayaFlux/Kriya/Awaiters/GetPromise.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Vruta::TaskScheduler;

    Vruta::SoundRoutine subject_counting(std::shared_ptr<int> count)
    {
        auto& promise = co_await Kriya::GetAudioPromise {};
        while (!promise.should_terminate) {
            ++*count;
            co_await Kriya::SampleDelay { 1 };
        }
    }

    Vruta::SoundRoutine subject_finished()
    {
        co_return;
    }

    Vruta::FreeRoutine subject_waiting()
    {
        co_await Kriya::ConditionAwaiter { [] { return false; } };
    }

    /** @brief Says when it goes, on which thread, and runs what it was given as it does. */
    struct Subject {
        explicit Subject(std::function<void()> leaving = {})
            : on_leaving(std::move(leaving))
        {
        }

        ~Subject()
        {
            if (on_leaving) {
                on_leaving();
            }
            *released_on = std::this_thread::get_id();
        }

        Subject(const Subject&) = delete;
        Subject& operator=(const Subject&) = delete;

        std::function<void()> on_leaving;
        std::shared_ptr<std::thread::id> released_on = std::make_shared<std::thread::id>();
    };

    class TaskSubjectTest : public ::testing::Test {
    protected:
        void TearDown() override { scheduler->terminate_all_tasks(); }

        std::shared_ptr<int> run(std::shared_ptr<void> subject, std::string name = {})
        {
            auto count = std::make_shared<int>(0);
            scheduler->add_task(std::make_shared<Vruta::SoundRoutine>(subject_counting(count)),
                { .name = std::move(name), .subject = std::move(subject) });
            return count;
        }

        void tick(uint64_t samples = 4) { scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, samples); }

        template <typename T>
        [[nodiscard]] static bool goes(const std::weak_ptr<T>& object)
        {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!object.expired() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            return object.expired();
        }

        std::shared_ptr<TaskScheduler> scheduler = std::make_shared<TaskScheduler>(48000);
    };

    TEST_F(TaskSubjectTest, NobodyElseHoldsItAndItStaysUntilItsTaskIsCancelled)
    {
        auto subject = std::make_shared<Subject>();
        const std::weak_ptr<Subject> watched = subject;
        const auto count = run(std::move(subject), "held");
        tick();
        EXPECT_GT(*count, 0);
        ASSERT_FALSE(watched.expired());

        scheduler->cancel_task("held");
        tick();
        const int at_cancel = *count;
        tick();

        EXPECT_TRUE(goes(watched));
        EXPECT_EQ(*count, at_cancel);
    }

    TEST_F(TaskSubjectTest, TheThreadThatRunsTheTasksDoesNotDestroyIt)
    {
        auto subject = std::make_shared<Subject>();
        const auto released_on = subject->released_on;
        const std::weak_ptr<Subject> watched = subject;
        run(std::move(subject), "held");
        tick();

        scheduler->cancel_task("held");
        tick();

        ASSERT_TRUE(goes(watched));
        scheduler->terminate_all_tasks();
        EXPECT_NE(*released_on, std::this_thread::get_id());
    }

    TEST_F(TaskSubjectTest, ATaskOfTheSameNameReleasesWhatTheReplacedOneHeld)
    {
        auto first = std::make_shared<Subject>();
        auto second = std::make_shared<Subject>();
        const std::weak_ptr<Subject> old = first;
        const std::weak_ptr<Subject> current = second;
        run(std::move(first), "one");
        tick();

        run(std::move(second), "one");
        tick();

        EXPECT_TRUE(goes(old));
        EXPECT_FALSE(current.expired());
    }

    TEST_F(TaskSubjectTest, CancellingItEndsEveryTaskItHasAndNoOther)
    {
        struct Whole {
            int part {};
        };
        auto subject = std::make_shared<Whole>();
        const std::weak_ptr<Whole> watched = subject;
        const auto first = run(subject);
        const auto second = run(std::shared_ptr<int>(subject, &subject->part));
        scheduler->add_task(std::make_shared<Vruta::FreeRoutine>(subject_waiting()), { .subject = subject });
        const auto other = run(std::make_shared<Subject>());
        const auto bare = run(nullptr);
        tick();

        EXPECT_TRUE(scheduler->cancel_subject(subject));
        subject.reset();
        tick();
        const std::array ended { *first, *second };
        const std::array running { *other, *bare };
        tick();

        EXPECT_TRUE(goes(watched));
        EXPECT_EQ((std::array { *first, *second }), ended);
        EXPECT_GT(*other, running[0]);
        EXPECT_GT(*bare, running[1]);
    }

    TEST_F(TaskSubjectTest, AnEmptyPointerCancelsNothing)
    {
        const auto bare = run(nullptr);
        tick();

        EXPECT_FALSE(scheduler->cancel_subject(std::shared_ptr<int> {}));
        const int before = *bare;
        tick();

        EXPECT_GT(*bare, before);
    }

    TEST_F(TaskSubjectTest, AFinishedTaskGivesItUp)
    {
        scheduler->set_cleanup_threshold(1);
        auto subject = std::make_shared<Subject>();
        const std::weak_ptr<Subject> watched = subject;
        scheduler->add_task(std::make_shared<Vruta::SoundRoutine>(subject_finished()), { .subject = std::move(subject) });

        for (int i = 0; i < 8; ++i) {
            tick();
        }

        EXPECT_TRUE(goes(watched));
    }

    TEST_F(TaskSubjectTest, ADestructorMayCancelAndAddTasks)
    {
        auto routine = std::make_shared<Vruta::SoundRoutine>(subject_counting(std::make_shared<int>(0)));
        const auto added = std::make_shared<int>(0);
        const auto left = std::make_shared<std::atomic<bool>>(false);
        auto subject = std::make_shared<Subject>([this, routine, added, left] {
            scheduler->cancel_task(routine);
            scheduler->cancel_task("neighbour");
            scheduler->add_task(std::make_shared<Vruta::SoundRoutine>(subject_counting(added)));
            left->store(true);
        });
        scheduler->add_task(routine, { .name = "own", .subject = std::move(subject) });
        const auto neighbour = run(nullptr, "neighbour");
        tick();

        scheduler->cancel_task("own");
        tick();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!left->load() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        ASSERT_TRUE(left->load());
        tick();
        const int stopped = *neighbour;
        tick();

        EXPECT_EQ(*neighbour, stopped);
        EXPECT_GT(*added, 0);
    }

    TEST_F(TaskSubjectTest, TerminatingReleasesWhatIsHeldQueuedAndWaiting)
    {
        std::vector<std::weak_ptr<Subject>> watched;
        const auto make = [&] {
            auto subject = std::make_shared<Subject>([this] { scheduler->cancel_task("anything"); });
            watched.push_back(subject);
            return subject;
        };
        run(make());
        tick();
        scheduler->add_task(std::make_shared<Vruta::FreeRoutine>(subject_waiting()), { .subject = make() });
        run(make());

        scheduler->terminate_all_tasks();

        for (const auto& subject : watched) {
            EXPECT_TRUE(subject.expired());
        }
    }

    TEST_F(TaskSubjectTest, ASchedulerItHoldsGoesOnceTheTasksAreTerminated)
    {
        auto own = std::make_shared<TaskScheduler>(48000);
        const std::weak_ptr<TaskScheduler> watched = own;
        own->add_task(std::make_shared<Vruta::SoundRoutine>(subject_counting(std::make_shared<int>(0))),
            { .subject = std::make_shared<std::shared_ptr<TaskScheduler>>(own) });

        own->terminate_all_tasks();
        own.reset();

        EXPECT_TRUE(watched.expired());
    }

    TEST_F(TaskSubjectTest, TheLastHolderOfItsSchedulerCanGoOnTheSchedulersOwnThread)
    {
        for (int round = 0; round < 200; ++round) {
            auto own = std::make_shared<TaskScheduler>(48000);
            const std::weak_ptr<TaskScheduler> watched = own;
            auto subject = std::make_shared<std::shared_ptr<TaskScheduler>>(own);
            own->add_task(std::make_shared<Vruta::SoundRoutine>(subject_counting(std::make_shared<int>(0))), { .subject = subject });
            own->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, 1);
            own->cancel_subject(subject);
            subject.reset();
            own->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, 1);
            own.reset();

            ASSERT_TRUE(goes(watched)) << round;
        }
    }

    TEST_F(TaskSubjectTest, ThreadsAddingAtOnceLoseNone)
    {
        constexpr size_t k_threads = 8;
        constexpr size_t k_each = 16;
        std::array<std::vector<std::weak_ptr<Subject>>, k_threads> watched;

        run_threads_together(k_threads, [&](size_t t) {
            for (size_t i = 0; i < k_each; ++i) {
                auto subject = std::make_shared<Subject>();
                watched[t].push_back(subject);
                run(subject, std::to_string(t) + "_" + std::to_string(i));
            }
        });
        tick();
        for (const auto& mine : watched) {
            for (const auto& subject : mine) {
                ASSERT_FALSE(subject.expired());
                scheduler->cancel_subject(subject);
            }
        }
        tick();

        for (const auto& mine : watched) {
            for (const auto& subject : mine) {
                EXPECT_TRUE(goes(subject));
            }
        }
    }

}
}
