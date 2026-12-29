#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/frame_scheduler.hpp"
#include "../support/log_capture.hpp"
#include "../support/scripted_window.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Kriya/Awaiters/ConditionAwaiter.hpp"
#include "MayaFlux/Kriya/Awaiters/DelayAwaiters.hpp"
#include "MayaFlux/Kriya/Awaiters/GetPromise.hpp"
#include "MayaFlux/Kriya/Chain.hpp"
#include "MayaFlux/Kriya/Course.hpp"
#include "MayaFlux/Kriya/InputEvents.hpp"
#include "MayaFlux/Nexus/Fabric.hpp"
#include "MayaFlux/Nexus/Principals/Locus.hpp"
#include "MayaFlux/Vruta/Event.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"
#include "MayaFlux/Vruta/NetworkSource.hpp"
#include "MayaFlux/Vruta/Routine.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Nexus::Agent;
    using Nexus::Emitter;
    using Nexus::Fabric;
    using Nexus::InfluenceContext;
    using Nexus::PlacementControls;
    using Nexus::PerceptionContext;
    using Nexus::Sensor;
    using Nexus::Wiring;

    constexpr uint64_t k_interval_samples = 48;

    Vruta::SoundRoutine wiring_counting_routine(int* counter)
    {
        ++*counter;
        co_return;
    }

    class NexusWiringTest : public ::testing::Test {
    protected:
        std::shared_ptr<Emitter> make_counting_emitter()
        {
            return std::make_shared<Emitter>([this](const InfluenceContext& ctx) {
                ++fired;
                last = ctx;
            });
        }

        void run_samples(uint64_t count)
        {
            frames.scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, count);
        }

        void step_samples(uint64_t count)
        {
            for (uint64_t i = 0; i < count; ++i) {
                run_samples(1);
            }
        }

        void step_frames(uint64_t count)
        {
            for (uint64_t i = 0; i < count; ++i) {
                frames.tick(1);
            }
        }

        FrameScheduler frames;
        std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
        std::shared_ptr<Buffers::BufferManager> buffers = std::make_shared<Buffers::BufferManager>();
        Fabric fabric { frames.scheduler, events, buffers, 1.0F };
        int fired {};
        InfluenceContext last;
    };

    TEST_F(NexusWiringTest, EveryFiresOnTheFirstTickAndThenOncePerInterval)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).finalise();

        run_samples(1);
        EXPECT_EQ(fired, 1);

        run_samples(k_interval_samples);
        EXPECT_EQ(fired, 2);

        run_samples(k_interval_samples);
        EXPECT_EQ(fired, 3);
    }

    TEST_F(NexusWiringTest, EveryDoesNotFireOnCommit)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).finalise();

        fabric.commit();
        fabric.commit();

        EXPECT_EQ(fired, 0);
    }

    TEST_F(NexusWiringTest, EveryTokenOnTheSampleTokenFiresOncePerSample)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(Vruta::ProcessingToken::SAMPLE_ACCURATE).finalise();

        run_samples(5);
        EXPECT_EQ(fired, 5);
    }

    TEST_F(NexusWiringTest, EveryTokenStopsAfterTheRequestedCount)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(Vruta::ProcessingToken::SAMPLE_ACCURATE).times(3).finalise();

        run_samples(10);
        EXPECT_EQ(fired, 3);
    }

    TEST_F(NexusWiringTest, WindowEventWiringFiresForMatchingEventsOnly)
    {
        const auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .on(window, Vruta::WindowEventFilter { Core::WindowEventType::MOUSE_MOTION })
            .finalise();

        window->key_down(IO::Keys::A);
        EXPECT_EQ(fired, 0);

        window->move_to_pixel(10.0, 20.0);
        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusWiringTest, FiringsFromDifferentThreadsKeepTheirOwnCursor)
    {
        constexpr int k_rounds = 4000;
        const auto window = std::make_shared<ScriptedWindow>(400U, 300U);

        std::atomic<int> aimed { 0 };
        std::atomic<int> unaimed { 0 };
        std::atomic<int> leaked { 0 };
        const auto main_thread = std::this_thread::get_id();

        const auto emitter = std::make_shared<Emitter>([&](const InfluenceContext& ctx) {
            if (std::this_thread::get_id() != main_thread) {
                ++(ctx.cursor_pos.has_value() ? leaked : unaimed);
            } else if (ctx.cursor_pos.has_value()) {
                ++aimed;
            }
        });
        fabric.wire(emitter)
            .on(window, Vruta::WindowEventFilter { Core::WindowEventType::MOUSE_MOTION })
            .finalise();

        const uint32_t id = emitter->id();
        std::atomic<bool> go { false };
        std::thread worker([&] {
            while (!go.load()) { }
            for (int i = 0; i < k_rounds; ++i) {
                fabric.fire(id);
            }
        });

        go.store(true);
        for (int i = 0; i < k_rounds; ++i) {
            window->move_to_pixel(static_cast<double>(i % 400), static_cast<double>(i % 300));
        }
        worker.join();

        EXPECT_EQ(leaked.load(), 0);
        EXPECT_EQ(aimed.load(), k_rounds);
        EXPECT_EQ(unaimed.load(), k_rounds);
    }

    TEST_F(NexusWiringTest, FinalisedWiringReportsItsConfiguration)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.25).for_duration(2.0).times(3).finalise();

        const Wiring* wiring = fabric.wiring_for(emitter->id());

        ASSERT_NE(wiring, nullptr);
        EXPECT_EQ(wiring->entity_id(), emitter->id());
        ASSERT_TRUE(wiring->interval().has_value());
        EXPECT_DOUBLE_EQ(*wiring->interval(), 0.25);
        ASSERT_TRUE(wiring->duration().has_value());
        EXPECT_DOUBLE_EQ(*wiring->duration(), 2.0);
        EXPECT_EQ(wiring->times_count(), 3U);
        EXPECT_FALSE(wiring->has_bind());
        EXPECT_FALSE(wiring->has_position_fn());
    }

    TEST_F(NexusWiringTest, WiringDefaultsToOneRepetitionAndNoInterval)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).bind([] { }).finalise();

        const Wiring* wiring = fabric.wiring_for(emitter->id());

        ASSERT_NE(wiring, nullptr);
        EXPECT_FALSE(wiring->interval().has_value());
        EXPECT_FALSE(wiring->duration().has_value());
        EXPECT_EQ(wiring->times_count(), 1U);
        EXPECT_TRUE(wiring->move_steps().empty());
    }

    TEST_F(NexusWiringTest, RemoveCancelsTheRecurringTask)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).finalise();
        run_samples(1);
        ASSERT_EQ(fired, 1);

        fabric.remove(emitter->id());
        run_samples(k_interval_samples * 10);

        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusWiringTest, DestroyingTheFabricCancelsTheRecurringTask)
    {
        int local_fired {};
        {
            Fabric local(frames.scheduler, events, buffers, 1.0F);
            auto emitter = std::make_shared<Emitter>([&local_fired](const InfluenceContext&) { ++local_fired; });
            local.wire(emitter).every(0.001).finalise();
            run_samples(1);
            ASSERT_EQ(local_fired, 1);
        }

        run_samples(k_interval_samples * 10);

        EXPECT_EQ(local_fired, 1);
    }

    TEST_F(NexusWiringTest, CancelWiringStopsTheTaskAndKeepsTheEntity)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).finalise();
        run_samples(1);
        ASSERT_EQ(fired, 1);

        fabric.cancel_wiring(emitter->id());
        run_samples(k_interval_samples * 10);

        EXPECT_EQ(fired, 1);
        EXPECT_NE(fabric.get_emitter(emitter->id()), nullptr);
        EXPECT_NE(fabric.wiring_for(emitter->id()), nullptr);
    }

    TEST_F(NexusWiringTest, CancelWiringStopsAChoreography)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).move_to(glm::vec3(1.0F, 0.0F, 0.0F), 0.01).finalise();

        fabric.cancel_wiring(emitter->id());
        run_samples(2000);

        EXPECT_EQ(fired, 0);
    }

    TEST_F(NexusWiringTest, CancelWiringRunsTheBindDetachOnce)
    {
        int attached {};
        int detached {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).bind([&attached] { ++attached; }, [&detached] { ++detached; }).finalise();
        ASSERT_EQ(attached, 1);
        ASSERT_EQ(detached, 0);

        fabric.cancel_wiring(emitter->id());
        fabric.cancel_wiring(emitter->id());

        EXPECT_EQ(detached, 1);
        EXPECT_TRUE(fabric.wiring_for(emitter->id())->has_bind_detach());
    }

    TEST_F(NexusWiringTest, CancelWiringForAnUnknownOrUnwiredIdIsHarmless)
    {
        const auto emitter = make_counting_emitter();
        [[maybe_unused]] auto pending = fabric.wire(emitter);

        EXPECT_NO_THROW(fabric.cancel_wiring(emitter->id()));
        EXPECT_NO_THROW(fabric.cancel_wiring(999));
    }

    TEST_F(NexusWiringTest, CancelWiringStopsCommitFromFiring)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).finalise();
        fabric.commit();
        ASSERT_EQ(fired, 1);

        fabric.cancel_wiring(emitter->id());
        fabric.commit();

        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusWiringTest, CancelledEntitiesCanStillBeFiredById)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).finalise();
        fabric.cancel_wiring(emitter->id());

        fabric.fire(emitter->id());

        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusWiringTest, FinalisedWiringIsOnlyReachableAsConst)
    {
        static_assert(std::is_const_v<std::remove_pointer_t<decltype(fabric.wiring_for(1))>>);
        SUCCEED();
    }

    TEST_F(NexusWiringTest, ForDurationStopsRecurringFiring)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).for_duration(0.005).finalise();

        step_samples(k_interval_samples * 30);

        EXPECT_GE(fired, 4);
        EXPECT_LE(fired, 8);
    }

    TEST_F(NexusWiringTest, ForDurationOnTheFrameTokenFollowsTheFrameClock)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .every(0.05, Vruta::ProcessingToken::FRAME_ACCURATE)
            .for_duration(0.1, Vruta::ProcessingToken::FRAME_ACCURATE)
            .finalise();

        step_frames(30);

        EXPECT_GE(fired, 2);
        EXPECT_LE(fired, 4);
    }

    TEST_F(NexusWiringTest, EveryOnTheFrameTokenFiresOncePerIntervalInFrames)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.05, Vruta::ProcessingToken::FRAME_ACCURATE).finalise();

        frames.tick(1);
        EXPECT_EQ(fired, 1);

        frames.tick(30);
        EXPECT_GE(fired, 9);
        EXPECT_LE(fired, 12);
    }

    TEST_F(NexusWiringTest, TimesLimitsAnEveryWiringToThatManyFirings)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).times(3).finalise();

        step_samples(k_interval_samples * 20);

        EXPECT_EQ(fired, 3);
    }

    TEST_F(NexusWiringTest, TimesIsExactEvenWhenOneCallCoversManyIntervals)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).times(3).finalise();

        run_samples(k_interval_samples * 20);

        EXPECT_EQ(fired, 3);
    }

    TEST_F(NexusWiringTest, TimesOfOneOnEveryStaysUnlimited)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).times(1).finalise();

        step_samples(k_interval_samples * 5);

        EXPECT_GE(fired, 5);
    }

    TEST_F(NexusWiringTest, TimesStopsPositionFromOnTheLastFiring)
    {
        int steps {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .every(0.001)
            .times(2)
            .position_from([&steps] { return glm::vec3(static_cast<float>(++steps), 0.0F, 0.0F); })
            .finalise();

        step_samples(k_interval_samples * 10);

        EXPECT_EQ(fired, 2);
        EXPECT_EQ(steps, 2);
        EXPECT_EQ(*emitter->position(), glm::vec3(2.0F, 0.0F, 0.0F));
    }

    TEST_F(NexusWiringTest, TimesCountsFramesOnTheFrameToken)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.05, Vruta::ProcessingToken::FRAME_ACCURATE).times(3).finalise();

        step_frames(40);

        EXPECT_EQ(fired, 3);
    }

    TEST_F(NexusWiringTest, PositionFromMovesTheEntityBeforeEachFiring)
    {
        int steps {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .every(0.001)
            .position_from("walk", [&steps] { return glm::vec3(static_cast<float>(++steps), 0.0F, 0.0F); })
            .finalise();

        run_samples(1);
        EXPECT_EQ(last.position, glm::vec3(1.0F, 0.0F, 0.0F));

        run_samples(k_interval_samples);
        EXPECT_EQ(last.position, glm::vec3(2.0F, 0.0F, 0.0F));
        ASSERT_TRUE(emitter->position().has_value());
        EXPECT_EQ(*emitter->position(), glm::vec3(2.0F, 0.0F, 0.0F));
        EXPECT_EQ(fabric.wiring_for(emitter->id())->position_fn_name(), "walk");
    }

    TEST_F(NexusWiringTest, ACommitDrivenWiringIsPlacedBeforeItIsIndexed)
    {
        const auto emitter = make_counting_emitter();
        const glm::quat turn(0.5F, 0.5F, 0.5F, 0.5F);
        fabric.wire(emitter)
            .place_from("anchor", [turn] { return PlacementControls { .position = glm::vec3(3.0F), .orientation = turn }; })
            .finalise();

        fabric.commit();

        EXPECT_EQ(fired, 1);
        EXPECT_EQ(last.position, glm::vec3(3.0F));
        EXPECT_EQ(last.orientation, turn);
        EXPECT_EQ(fabric.within_radius(glm::vec3(3.0F), 0.5F).size(), 1U);
        EXPECT_EQ(fabric.wiring_for(emitter->id())->position_fn_name(), "anchor");
    }

    TEST_F(NexusWiringTest, AMemberASourceLeavesEmptyStaysAsItWas)
    {
        const auto emitter = make_counting_emitter();
        const glm::quat turn(0.5F, 0.5F, 0.5F, 0.5F);
        emitter->set({ .orientation = turn });
        fabric.wire(emitter).place_from([] { return PlacementControls { .position = glm::vec3(1.0F) }; }).finalise();

        fabric.fire(emitter->id());

        EXPECT_EQ(emitter->position(), glm::vec3(1.0F));
        EXPECT_EQ(emitter->orientation(), turn);
    }

    TEST_F(NexusWiringTest, ASourceWinsOverMoveTo)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .move_to(glm::vec3(1.0F, 0.0F, 0.0F), 0.01)
            .position_from([] { return glm::vec3(9.0F); })
            .finalise();

        run_samples(1000);

        EXPECT_EQ(fired, 1);
        EXPECT_EQ(last.position, glm::vec3(9.0F));
    }

    TEST_F(NexusWiringTest, CancelWiringStopsThePlacementSource)
    {
        int asked {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .position_from([&asked] {
                ++asked;
                return glm::vec3(1.0F);
            })
            .finalise();

        fabric.cancel_wiring(emitter->id());
        fabric.fire(emitter->id());
        fabric.commit();

        EXPECT_EQ(fired, 1);
        EXPECT_EQ(asked, 0);
    }

    TEST_F(NexusWiringTest, MoveToChoreographsPositionsWithTheirDelays)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .move_to(glm::vec3(1.0F, 0.0F, 0.0F), 0.01)
            .move_to(glm::vec3(2.0F, 0.0F, 0.0F), 0.02)
            .finalise();

        run_samples(300);
        EXPECT_EQ(fired, 0);

        run_samples(300);
        EXPECT_EQ(fired, 1);
        EXPECT_EQ(last.position, glm::vec3(1.0F, 0.0F, 0.0F));

        run_samples(1000);
        EXPECT_EQ(fired, 2);
        EXPECT_EQ(last.position, glm::vec3(2.0F, 0.0F, 0.0F));
        EXPECT_EQ(fabric.wiring_for(emitter->id())->move_steps().size(), 2U);
    }

    TEST_F(NexusWiringTest, TimesRepeatsAChoreography)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .move_to(glm::vec3(1.0F, 0.0F, 0.0F), 0.01)
            .move_to(glm::vec3(2.0F, 0.0F, 0.0F), 0.02)
            .times(2)
            .finalise();

        run_samples(5000);

        EXPECT_EQ(fired, 4);
    }

    TEST_F(NexusWiringTest, BindFiresTheEntityOnceImmediately)
    {
        const auto emitter = make_counting_emitter();

        fabric.wire(emitter).bind().finalise();

        EXPECT_EQ(fired, 1);
        EXPECT_TRUE(fabric.wiring_for(emitter->id())->has_bind());

        fabric.commit();
        run_samples(k_interval_samples * 10);
        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusWiringTest, BindWithAFunctionRunsItInsteadOfTheEntity)
    {
        int custom {};
        const auto emitter = make_counting_emitter();

        fabric.wire(emitter).bind("poke", [&custom] { ++custom; }).finalise();

        EXPECT_EQ(custom, 1);
        EXPECT_EQ(fired, 0);
        EXPECT_EQ(fabric.wiring_for(emitter->id())->bind_attach_name(), "poke");
    }

    TEST_F(NexusWiringTest, BindDetachRunsAfterTheDuration)
    {
        int attached {};
        int detached {};
        const auto emitter = make_counting_emitter();

        fabric.wire(emitter)
            .bind("on", [&attached] { ++attached; }, "off", [&detached] { ++detached; })
            .for_duration(0.005)
            .finalise();

        EXPECT_EQ(attached, 1);
        run_samples(100);
        EXPECT_EQ(detached, 0);

        run_samples(400);
        EXPECT_EQ(detached, 1);

        run_samples(1000);
        EXPECT_EQ(detached, 1);

        const Wiring* wiring = fabric.wiring_for(emitter->id());
        EXPECT_TRUE(wiring->has_bind_detach());
        EXPECT_EQ(wiring->bind_attach_name(), "on");
        EXPECT_EQ(wiring->bind_detach_name(), "off");
    }

    TEST_F(NexusWiringTest, ADurationTimerDoesNotRunTheDetachAgainAfterCancelWiring)
    {
        int detached {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).bind([] { }, [&detached] { ++detached; }).for_duration(0.005).finalise();

        fabric.cancel_wiring(emitter->id());
        ASSERT_EQ(detached, 1);
        run_samples(1000);

        EXPECT_EQ(detached, 1);
    }

    TEST_F(NexusWiringTest, CancellingDuringADurationLeavesNothingScheduled)
    {
        const auto recurring = make_counting_emitter();
        const auto bound = make_counting_emitter();
        fabric.wire(recurring).every(0.001).for_duration(10.0).finalise();
        fabric.wire(bound).bind([] { }, [] { }).for_duration(10.0).finalise();
        run_samples(k_interval_samples);
        ASSERT_FALSE(frames.scheduler->get_all_tasks().empty());

        fabric.cancel_wiring(recurring->id());
        fabric.cancel_wiring(bound->id());

        EXPECT_TRUE(frames.scheduler->get_all_tasks().empty());
    }

    TEST_F(NexusWiringTest, RemovingDuringADurationLeavesNothingScheduled)
    {
        const auto recurring = make_counting_emitter();
        const auto bound = make_counting_emitter();
        fabric.wire(recurring).every(0.001).for_duration(10.0).finalise();
        fabric.wire(bound).bind([] { }, [] { }).for_duration(10.0).finalise();

        fabric.remove(recurring->id());
        fabric.remove(bound->id());

        EXPECT_TRUE(frames.scheduler->get_all_tasks().empty());
    }

    TEST_F(NexusWiringTest, ADetachThatRemovesItsEntityWhenTheDurationEndsLeavesNothingScheduled)
    {
        int detached {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .every(0.001)
            .for_duration(0.005)
            .on_detach([this, &detached, held = std::weak_ptr(emitter)] {
                ++detached;
                fabric.remove(held.lock()->id());
            })
            .finalise();

        step_samples(1000);

        EXPECT_EQ(detached, 1);
        EXPECT_TRUE(fabric.all_ids().empty());
        EXPECT_TRUE(frames.scheduler->get_all_tasks().empty());
    }

    TEST_F(NexusWiringTest, AnUnfinishedDurationDoesNotKeepADroppedSchedulerAlive)
    {
        auto scheduler = std::make_shared<Vruta::TaskScheduler>(48000);
        const std::weak_ptr<Vruta::TaskScheduler> watched = scheduler;
        {
            Fabric local(scheduler, events, buffers, 1.0F);
            local.wire(make_counting_emitter()).every(0.001).for_duration(10.0).finalise();
            local.wire(make_counting_emitter()).bind([] { }, [] { }).for_duration(10.0).finalise();
        }

        scheduler.reset();

        EXPECT_TRUE(watched.expired());
    }

    TEST_F(NexusWiringTest, CancelWiringAfterTheDurationEndedDoesNotRunTheDetachAgain)
    {
        int detached {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).bind([] { }, [&detached] { ++detached; }).for_duration(0.005).finalise();
        run_samples(1000);
        ASSERT_EQ(detached, 1);

        fabric.cancel_wiring(emitter->id());

        EXPECT_EQ(detached, 1);
    }

    TEST_F(NexusWiringTest, RemovingAnEntityRunsTheBindDetachOnce)
    {
        int detached {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).bind([] { }, [&detached] { ++detached; }).finalise();

        fabric.remove(emitter->id());

        EXPECT_EQ(detached, 1);
    }

    TEST_F(NexusWiringTest, RemovingAnEntityBeforeTheDurationEndsRunsTheDetachOnlyOnce)
    {
        int detached {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).bind([] { }, [&detached] { ++detached; }).for_duration(0.005).finalise();

        fabric.remove(emitter->id());
        ASSERT_EQ(detached, 1);
        run_samples(1000);

        EXPECT_EQ(detached, 1);
    }

    TEST_F(NexusWiringTest, RemovingAnEntityAfterCancelWiringDoesNotRunTheDetachAgain)
    {
        int detached {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).bind([] { }, [&detached] { ++detached; }).finalise();
        fabric.cancel_wiring(emitter->id());

        fabric.remove(emitter->id());

        EXPECT_EQ(detached, 1);
    }

    TEST_F(NexusWiringTest, DestroyingTheFabricRunsTheBindDetach)
    {
        int detached {};
        const auto emitter = make_counting_emitter();
        {
            Fabric local(frames.scheduler, events, buffers, 1.0F);
            local.wire(emitter).bind([] { }, [&detached] { ++detached; }).finalise();
        }

        EXPECT_EQ(detached, 1);
    }

    class NexusWiringEndingTest : public NexusWiringTest {
    protected:
        std::function<void()> note_completion()
        {
            return [this] { order.emplace_back("complete"); };
        }

        std::function<void()> note_detach()
        {
            return [this] { order.emplace_back("detach"); };
        }

        const std::vector<std::string> ran_out { "complete", "detach" };
        const std::vector<std::string> taken_away { "detach" };
        std::vector<std::string> order;
    };

    TEST_F(NexusWiringEndingTest, UsingUpTimesCompletesThenDetachesOnce)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).times(3).on_complete(note_completion()).on_detach(note_detach()).finalise();

        step_samples(k_interval_samples * 10);
        EXPECT_EQ(order, ran_out);

        fabric.remove(emitter->id());
        run_samples(k_interval_samples);
        EXPECT_EQ(order, ran_out);
    }

    TEST_F(NexusWiringEndingTest, AnExpiredDurationCompletes)
    {
        fabric.wire(make_counting_emitter())
            .every(0.001)
            .for_duration(0.005)
            .on_complete(note_completion())
            .on_detach(note_detach())
            .finalise();

        step_samples(k_interval_samples * 30);

        EXPECT_EQ(order, ran_out);
    }

    TEST_F(NexusWiringEndingTest, ARepeatedChoreographyCompletesAfterItsLastStep)
    {
        fabric.wire(make_counting_emitter())
            .move_to(glm::vec3(1.0F), 0.01)
            .move_to(glm::vec3(2.0F), 0.01)
            .times(2)
            .on_complete(note_completion())
            .on_detach(note_detach())
            .finalise();

        run_samples(700);
        EXPECT_TRUE(order.empty());

        run_samples(5000);
        EXPECT_EQ(fired, 4);
        EXPECT_EQ(order, ran_out);
    }

    TEST_F(NexusWiringEndingTest, AReturningRoutineCompletes)
    {
        int runs {};
        fabric.wire(make_counting_emitter())
            .use([&runs]() { return wiring_counting_routine(&runs); })
            .on_complete(note_completion())
            .on_detach(note_detach())
            .finalise();

        run_samples(10);

        EXPECT_EQ(runs, 1);
        EXPECT_EQ(order, ran_out);
    }

    TEST_F(NexusWiringEndingTest, CancelWiringDetachesWithoutCompleting)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).on_complete(note_completion()).on_detach(note_detach()).finalise();
        run_samples(1);

        fabric.cancel_wiring(emitter->id());
        fabric.cancel_wiring(emitter->id());
        run_samples(k_interval_samples * 10);

        EXPECT_EQ(order, taken_away);
    }

    TEST_F(NexusWiringEndingTest, RemoveDetachesWithoutCompleting)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(0.001).times(50).on_complete(note_completion()).on_detach(note_detach()).finalise();
        run_samples(1);

        fabric.remove(emitter->id());
        run_samples(k_interval_samples * 100);

        EXPECT_EQ(order, taken_away);
    }

    TEST_F(NexusWiringEndingTest, DestroyingTheFabricDetachesWithoutCompleting)
    {
        {
            Fabric local(frames.scheduler, events, buffers, 1.0F);
            local.wire(make_counting_emitter()).on_complete(note_completion()).on_detach(note_detach()).finalise();
        }

        EXPECT_EQ(order, taken_away);
    }

    TEST_F(NexusWiringEndingTest, TimesOfOneOnEveryNeverCompletes)
    {
        fabric.wire(make_counting_emitter()).every(0.001).times(1).on_complete(note_completion()).finalise();

        step_samples(k_interval_samples * 5);

        EXPECT_TRUE(order.empty());
    }

    TEST_F(NexusWiringEndingTest, ABindDetachRunsBeforeOnDetach)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .bind([] { }, [this] { order.emplace_back("bound"); })
            .on_detach(note_detach())
            .finalise();

        fabric.remove(emitter->id());

        EXPECT_EQ(order, (std::vector<std::string> { "bound", "detach" }));
    }

    class NexusWiringTriggerTest : public NexusWiringTest {
    protected:
        std::shared_ptr<ScriptedWindow> window = std::make_shared<ScriptedWindow>(400U, 300U);
    };

    TEST_F(NexusWiringTriggerTest, SeveralTriggersOnOneWiringReportWhichFired)
    {
        std::vector<int> seen;
        const auto emitter = std::make_shared<Emitter>([&seen](const InfluenceContext& ctx) {
            const auto* key = ctx.input ? std::get_if<Core::WindowEvent::KeyData>(&ctx.input->data) : nullptr;
            if (key) {
                seen.push_back(key->key);
            }
        });
        fabric.wire(emitter).on(window, IO::Keys::A).on(window, IO::Keys::D).finalise();

        window->key_down(IO::Keys::A);
        window->key_down(IO::Keys::S);
        window->key_down(IO::Keys::D);

        EXPECT_EQ(seen, (std::vector<int> { static_cast<int>(IO::Keys::A), static_cast<int>(IO::Keys::D) }));
    }

    TEST_F(NexusWiringTriggerTest, ATriggerCompletesWhenItsTimesAreUsedUp)
    {
        int completed {};
        int detached {};
        fabric.wire(make_counting_emitter())
            .on(window, IO::Keys::Space)
            .times(2)
            .on_complete([&completed] { ++completed; })
            .on_detach([&detached] { ++detached; })
            .finalise();

        window->key_down(IO::Keys::Space);
        EXPECT_EQ(completed, 0);

        window->key_down(IO::Keys::Space);
        window->key_down(IO::Keys::Space);
        EXPECT_EQ(completed, 1);
        EXPECT_EQ(detached, 1);
    }

    TEST_F(NexusWiringTriggerTest, TimesIsSharedAcrossTheTriggersOfOneWiring)
    {
        fabric.wire(make_counting_emitter()).on(window, IO::Keys::A).on(window, IO::Keys::D).times(3).finalise();

        window->key_down(IO::Keys::A);
        window->key_down(IO::Keys::D);
        window->key_down(IO::Keys::A);
        window->key_down(IO::Keys::D);
        window->key_down(IO::Keys::A);

        EXPECT_EQ(fired, 3);
    }

    TEST_F(NexusWiringTriggerTest, CancellingAWiringRemovesEveryTrigger)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).on(window, IO::Keys::A).on(window, IO::Keys::D).finalise();

        fabric.cancel_wiring(emitter->id());
        window->key_down(IO::Keys::A);
        window->key_down(IO::Keys::D);

        EXPECT_EQ(fired, 0);
    }

    TEST_F(NexusWiringTriggerTest, AKeyTriggerFiresOnEveryPressWithoutTimes)
    {
        fabric.wire(make_counting_emitter()).on(window, IO::Keys::Space).finalise();

        for (int i = 0; i < 5; ++i) {
            window->key_down(IO::Keys::Space);
        }

        EXPECT_EQ(fired, 5);
    }

    TEST_F(NexusWiringTriggerTest, AKeyTriggerWithModifiersFiresOnlyWithExactlyThoseHeld)
    {
        fabric.wire(make_counting_emitter()).on(window, IO::Keys::S | IO::Modifiers::Ctrl).finalise();

        window->key_down(IO::Keys::S);
        window->key_down(IO::Keys::S, IO::Modifiers::Shift);
        window->key_down(IO::Keys::S, IO::Modifiers::Ctrl | IO::Modifiers::Shift);
        EXPECT_EQ(fired, 0);

        window->key_down(IO::Keys::S, IO::Modifiers::Ctrl);
        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusWiringTriggerTest, ABareKeyTriggerStillFiresWithAnyModifiers)
    {
        fabric.wire(make_counting_emitter()).on(window, IO::Keys::S).finalise();

        window->key_down(IO::Keys::S);
        window->key_down(IO::Keys::S, IO::Modifiers::Ctrl | IO::Modifiers::Alt);

        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusWiringTriggerTest, AKeyTriggerReleaseCallbackMatchesTheKeyAlone)
    {
        int released = 0;
        fabric.wire(make_counting_emitter())
            .on(window, IO::Keys::S | IO::Modifiers::Ctrl, true, [&released] { ++released; })
            .finalise();

        window->key_down(IO::Keys::S, IO::Modifiers::Ctrl);
        window->key_up(IO::Keys::S);

        EXPECT_EQ(fired, 1);
        EXPECT_EQ(released, 1);
    }

    TEST_F(NexusWiringTriggerTest, AKeyTriggerFiresExactlyTimesThenStops)
    {
        fabric.wire(make_counting_emitter()).on(window, IO::Keys::Space).times(3).finalise();

        for (int i = 0; i < 6; ++i) {
            window->key_down(IO::Keys::Space);
        }

        EXPECT_EQ(fired, 3);
    }

    TEST_F(NexusWiringTriggerTest, AMouseTriggerFiresExactlyTimesThenStops)
    {
        fabric.wire(make_counting_emitter()).on(window, IO::MouseButtons::Left).times(2).finalise();

        for (int i = 0; i < 5; ++i) {
            window->press(IO::MouseButtons::Left);
        }

        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusWiringTriggerTest, AScrollTriggerCallsItsFunctionExactlyTimesThenStops)
    {
        int scrolled {};
        fabric.wire(make_counting_emitter())
            .on_scroll(window, [&scrolled](double, double) { ++scrolled; })
            .times(2)
            .finalise();

        for (int i = 0; i < 5; ++i) {
            window->scroll(0.0, 1.0);
        }

        EXPECT_EQ(scrolled, 2);
    }

    TEST_F(NexusWiringTriggerTest, AWindowEventTriggerFiresExactlyTimesThenStops)
    {
        Vruta::WindowEventFilter filter;
        filter.event_type = Core::WindowEventType::MOUSE_SCROLLED;
        fabric.wire(make_counting_emitter()).on(window, filter).times(2).finalise();

        for (int i = 0; i < 5; ++i) {
            window->scroll(0.0, 1.0);
        }

        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusWiringTriggerTest, AHeldKeyTriggerWithModifiersFiresOnPressAndRepeatWhileThoseAreHeld)
    {
        fabric.wire(make_counting_emitter()).on(window, IO::Keys::S | IO::Modifiers::Ctrl, true).finalise();

        window->key_down(IO::Keys::S, IO::Modifiers::Ctrl);
        window->key_repeat(IO::Keys::S, IO::Modifiers::Ctrl);
        EXPECT_EQ(fired, 2);

        window->key_repeat(IO::Keys::S);
        window->key_repeat(IO::Keys::S, IO::Modifiers::Ctrl | IO::Modifiers::Shift);
        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusWiringTriggerTest, AKeyTriggerWithModifiersCountsOnlyMatchingPressesTowardTimes)
    {
        fabric.wire(make_counting_emitter()).on(window, IO::Keys::S | IO::Modifiers::Ctrl).times(2).finalise();

        window->key_down(IO::Keys::S);
        window->key_down(IO::Keys::S, IO::Modifiers::Ctrl);
        window->key_down(IO::Keys::S, IO::Modifiers::Shift);
        window->key_down(IO::Keys::S, IO::Modifiers::Ctrl);
        window->key_down(IO::Keys::S, IO::Modifiers::Ctrl);

        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusWiringTriggerTest, AWindowEventTriggerFiltersByModifiers)
    {
        Vruta::WindowEventFilter filter { IO::Keys::S | IO::Modifiers::Alt };
        filter.event_type = Core::WindowEventType::KEY_PRESSED;
        fabric.wire(make_counting_emitter()).on(window, filter).finalise();

        window->key_down(IO::Keys::S);
        window->key_down(IO::Keys::S, IO::Modifiers::Ctrl);
        EXPECT_EQ(fired, 0);

        window->key_down(IO::Keys::S, IO::Modifiers::Alt);
        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusWiringTriggerTest, ALimitedTriggerLeavesAnotherWiringOnTheSameWindowRunning)
    {
        int other {};
        fabric.wire(make_counting_emitter()).on(window, IO::Keys::Space).times(2).finalise();
        fabric.wire(std::make_shared<Emitter>([&other](const InfluenceContext&) { ++other; }))
            .on(window, IO::Keys::Space)
            .finalise();

        for (int i = 0; i < 5; ++i) {
            window->key_down(IO::Keys::Space);
        }

        EXPECT_EQ(fired, 2);
        EXPECT_EQ(other, 5);
    }

    TEST_F(NexusWiringTriggerTest, AWindowEventTypeFiresOnThatTypeAloneAndCarriesTheEvent)
    {
        using Type = Core::WindowEventType;
        for (const auto type : { Type::TEXT_INPUT, Type::MOUSE_MOTION, Type::WINDOW_RESIZED, Type::WINDOW_CLOSED }) {
            window = std::make_shared<ScriptedWindow>(400U, 300U);
            std::vector<Type> seen;
            const auto emitter = std::make_shared<Emitter>([&seen](const InfluenceContext& ctx) {
                ASSERT_NE(ctx.input, nullptr);
                seen.push_back(ctx.input->type);
            });
            fabric.wire(emitter).on(window, type).finalise();

            window->type(U'a');
            window->move_to_pixel(3.0, 4.0);
            window->resize(320U, 200U);
            window->close();
            window->key_down(IO::Keys::A);

            EXPECT_EQ(seen, std::vector<Type> { type });
            fabric.remove(emitter->id());
        }
    }

    TEST_F(NexusWiringTriggerTest, AWindowEventTypeSharesTimesWithAKey)
    {
        fabric.wire(make_counting_emitter()).on(window, Core::WindowEventType::TEXT_INPUT).on(window, IO::Keys::A).times(3).finalise();

        window->type(U'a');
        window->key_down(IO::Keys::A);
        window->type(U'b');
        window->type(U'c');
        window->key_down(IO::Keys::A);

        EXPECT_EQ(fired, 3);
    }

    TEST_F(NexusWiringTriggerTest, AMessageFunctionSeesEachMessageBeforeTheFiringAndMayDeclineIt)
    {
        const auto source = std::make_shared<Vruta::NetworkSource>(Core::EndpointInfo {});
        std::vector<std::pair<size_t, int>> seen;
        fabric.wire(make_counting_emitter())
            .on(source, [this, &seen](const Core::NetworkMessage& message) {
                seen.emplace_back(message.data.size(), fired);
                return message.sender_address == "kept";
            })
            .finalise();

        source->signal({ .data = { 1 }, .sender_address = "kept" });
        source->signal({ .data = { 1, 2 }, .sender_address = "other" });
        source->signal({ .data = { 1, 2, 3 }, .sender_address = "kept" });

        EXPECT_EQ(seen, (std::vector<std::pair<size_t, int>> { { 1, 0 }, { 2, 1 }, { 3, 1 } }));
        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusWiringTriggerTest, DeclinedMessagesDoNotCountTowardTimesAndNoneAreShownAfterIt)
    {
        const auto source = std::make_shared<Vruta::NetworkSource>(Core::EndpointInfo {});
        int shown {};
        fabric.wire(make_counting_emitter())
            .on(source, [&shown](const Core::NetworkMessage&) { return ++shown % 2 == 0; })
            .times(2)
            .finalise();

        for (int i = 0; i < 10; ++i) {
            source->signal({ .data = { 1 } });
        }

        EXPECT_EQ(fired, 2);
        EXPECT_EQ(shown, 4);
    }

    TEST_F(NexusWiringTriggerTest, AMessageFunctionIsSilentAfterCancelAndMayCancelItself)
    {
        const auto source = std::make_shared<Vruta::NetworkSource>(Core::EndpointInfo {});
        const auto outside = make_counting_emitter();
        const auto inside = make_counting_emitter();
        int first {};
        int second {};
        fabric.wire(outside).on(source, [&first](const Core::NetworkMessage&) { return ++first > 0; }).finalise();
        fabric.wire(inside)
            .on(source, [&](const Core::NetworkMessage&) {
                ++second;
                fabric.cancel_wiring(inside->id());
                return true;
            })
            .finalise();

        fabric.cancel_wiring(outside->id());
        source->signal({ .data = { 1 } });
        source->signal({ .data = { 2 } });

        EXPECT_EQ(first, 0);
        EXPECT_EQ(second, 1);
        EXPECT_EQ(fired, 0);
    }

    TEST_F(NexusWiringTriggerTest, AnEmptyMessageFunctionFiresOnEveryMessage)
    {
        const auto source = std::make_shared<Vruta::NetworkSource>(Core::EndpointInfo {});
        fabric.wire(make_counting_emitter()).on(source, nullptr).finalise();

        source->signal({ .data = { 1 } });
        source->signal({ .data = { 2 } });

        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusWiringTriggerTest, ABroadcastTriggerFiresOnEverySignalAndStopsWhenCancelled)
    {
        const auto source = std::make_shared<Vruta::BroadcastSource<int>>();
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).on(source).finalise();

        source->signal(1);
        source->signal(2);
        EXPECT_EQ(fired, 2);

        fabric.cancel_wiring(emitter->id());
        source->signal(3);
        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusWiringTriggerTest, ABroadcastValueArrivesBeforeTheFiringItCauses)
    {
        const auto source = std::make_shared<Vruta::BroadcastSource<int>>();
        std::vector<std::pair<int, int>> seen;
        fabric.wire(make_counting_emitter())
            .on(source, [this, &seen](const int& value) { seen.emplace_back(value, fired); })
            .finalise();

        source->signal(7);
        source->signal(9);

        EXPECT_EQ(seen, (std::vector<std::pair<int, int>> { { 7, 0 }, { 9, 1 } }));
        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusWiringTriggerTest, ABroadcastTriggerFiresExactlyTimesThenStops)
    {
        const auto source = std::make_shared<Vruta::BroadcastSource<int>>();
        fabric.wire(make_counting_emitter()).on(source).times(2).finalise();

        for (int i = 0; i < 5; ++i) {
            source->signal(i);
        }

        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusWiringTriggerTest, ACourseEventFiresTheEntityWhenTheCourseFinishes)
    {
        Kriya::CourseSetting setting;
        setting.in = 0.0;
        setting.out = 0.1;
        setting.edge = Kriya::CourseEdge::Once;
        const auto course = Kriya::Course::create(10.0, setting);
        ASSERT_NE(course, nullptr);
        fabric.wire(make_counting_emitter()).on(course->subscribe(Kriya::CourseEventKind::Finished)).finalise();

        for (int i = 0; i < 20; ++i) {
            (void)course->advance();
        }

        EXPECT_TRUE(course->finished());
        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusWiringTriggerTest, TimesOfOneIsNotALimitOnATrigger)
    {
        fabric.wire(make_counting_emitter()).on(window, IO::Keys::Space).times(1).finalise();

        for (int i = 0; i < 4; ++i) {
            window->key_down(IO::Keys::Space);
        }

        EXPECT_EQ(fired, 4);
    }

    class NexusWiringAudioTokenTest : public NexusWiringTest {
    protected:
        void SetUp() override
        {
            LogCapture::install();
            LogCapture::clear();
        }

        std::shared_ptr<Nexus::Locus> make_locus()
        {
            Kinesis::NavigationConfig config;
            config.initial_eye = { 0.0F, 0.0F, 5.0F };
            config.initial_target = { 0.0F, 0.0F, 0.0F };
            return std::make_shared<Nexus::Locus>(
                config, 1.0F,
                [](const PerceptionContext&) { },
                [this](const InfluenceContext&) { ++fired; });
        }

        static constexpr const char* k_warning = "runs on the audio token";
    };

    TEST_F(NexusWiringAudioTokenTest, ALocusDrivenOnTheAudioTokenWarns)
    {
        fabric.wire(make_locus()).every(0.01).finalise();

        EXPECT_TRUE(LogCapture::contains(k_warning));
    }

    TEST_F(NexusWiringAudioTokenTest, ALocusDrivenOnTheGraphicsTokenDoesNotWarn)
    {
        fabric.wire(make_locus()).every(0.01, Vruta::ProcessingToken::FRAME_ACCURATE).finalise();

        EXPECT_FALSE(LogCapture::contains(k_warning));
    }

    TEST_F(NexusWiringAudioTokenTest, ALocusWithoutAnIntervalDoesNotWarn)
    {
        fabric.wire(make_locus()).finalise();

        EXPECT_FALSE(LogCapture::contains(k_warning));
    }

    TEST_F(NexusWiringAudioTokenTest, AnEmitterWithoutRenderSinksOnTheAudioTokenDoesNotWarn)
    {
        fabric.wire(make_counting_emitter()).every(0.01).finalise();

        EXPECT_FALSE(LogCapture::contains(k_warning));
    }

    TEST_F(NexusWiringAudioTokenTest, AnAgentThatIsNotALocusOnTheAudioTokenDoesNotWarn)
    {
        fabric.wire(std::make_shared<Agent>(1.0F)).every(0.01).finalise();

        EXPECT_FALSE(LogCapture::contains(k_warning));
    }

    TEST_F(NexusWiringAudioTokenTest, TheWarningNamesTheEntity)
    {
        const auto locus = make_locus();
        fabric.wire(locus).every(0.01).finalise();

        EXPECT_TRUE(LogCapture::contains("Entity " + std::to_string(locus->id())));
    }

    TEST_F(NexusWiringAudioTokenTest, TheWiringStillRunsAfterTheWarning)
    {
        const auto locus = make_locus();
        fabric.wire(locus).every(0.001).finalise();

        run_samples(1);

        EXPECT_NE(fabric.wiring_for(locus->id()), nullptr);
        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusWiringTest, BindWithADurationButNoDetachSchedulesNothing)
    {
        int attached {};
        const auto emitter = make_counting_emitter();

        fabric.wire(emitter).bind([&attached] { ++attached; }).for_duration(0.005).finalise();
        run_samples(1000);

        EXPECT_EQ(attached, 1);
        EXPECT_FALSE(fabric.wiring_for(emitter->id())->has_bind_detach());
    }

    TEST_F(NexusWiringTest, UseRunsTheSuppliedRoutineAndRecordsItsName)
    {
        int runs {};
        const auto emitter = make_counting_emitter();

        fabric.wire(emitter).use("custom", [&runs]() { return wiring_counting_routine(&runs); }).finalise();
        run_samples(1);

        EXPECT_EQ(runs, 1);
        EXPECT_EQ(fabric.wiring_for(emitter->id())->factory_name(), "custom");
        EXPECT_FALSE(std::holds_alternative<std::monostate>(fabric.wiring_for(emitter->id())->factory()));
    }

    template <typename Predicate>
    bool wiring_within(Predicate&& predicate)
    {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!predicate() && std::chrono::steady_clock::now() < limit) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return predicate();
    }

    TEST_F(NexusWiringTest, AWorkerRoutineRunsOffTheThreadAndCompletesOnce)
    {
        std::atomic<int> completed { 0 };
        std::atomic<int> detached { 0 };
        std::atomic<bool> elsewhere { false };
        const auto here = std::this_thread::get_id();
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .use("worker", [&elsewhere, here]() -> Vruta::FreeRoutine {
                std::ignore = co_await Kriya::GetFreePromise {};
                elsewhere = std::this_thread::get_id() != here;
            })
            .on_complete([&completed] { ++completed; })
            .on_detach([&detached] { ++detached; })
            .finalise();

        EXPECT_TRUE(wiring_within([&] { return detached.load() == 1; }));
        EXPECT_TRUE(elsewhere.load());
        EXPECT_EQ(completed.load(), 1);
        EXPECT_EQ(fabric.wiring_for(emitter->id())->factory_name(), "worker");
        EXPECT_TRUE(std::holds_alternative<Wiring::FreeFactory>(fabric.wiring_for(emitter->id())->factory()));

        fabric.remove(emitter->id());
        EXPECT_EQ(completed.load(), 1);
        EXPECT_EQ(detached.load(), 1);
    }

    TEST_F(NexusWiringTest, EveryWithNoIntervalOnAWorkerFiresWhenTheWorkerIsWoken)
    {
        frames.scheduler->set_conditional_poll_interval(std::chrono::hours(1));
        const auto fired = std::make_shared<std::atomic<int>>(0);
        const auto emitter = std::make_shared<Emitter>([fired](const InfluenceContext&) { ++*fired; });
        fabric.wire(emitter).every(Vruta::ProcessingToken::CONDITIONAL).finalise();
        ASSERT_TRUE(wiring_within([&] { return fired->load() >= 1; }));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const int resting = fired->load();

        frames.scheduler->wake_conditional();
        EXPECT_TRUE(wiring_within([&] { return fired->load() > resting; }));

        fabric.remove(emitter->id());
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const int removed = fired->load();
        frames.scheduler->wake_conditional();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_EQ(fired->load(), removed);
    }

    TEST_F(NexusWiringTest, EveryWithNoIntervalOnAWorkerStopsAfterItsCount)
    {
        const auto fired = std::make_shared<std::atomic<int>>(0);
        const auto emitter = std::make_shared<Emitter>([fired](const InfluenceContext&) { ++*fired; });
        fabric.wire(emitter).every(Vruta::ProcessingToken::CONDITIONAL).times(4).finalise();

        EXPECT_TRUE(wiring_within([&] { return fired->load() >= 4; }));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));

        EXPECT_EQ(fired->load(), 4);
    }

    TEST_F(NexusWiringTest, RemovingAnEntityEndsItsWorkerRoutineWithoutCompletingIt)
    {
        const auto beats = std::make_shared<std::atomic<int>>(0);
        int completed {};
        int detached {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .use([beats]() -> Vruta::FreeRoutine {
                auto& promise = co_await Kriya::GetFreePromise {};
                while (!promise.should_terminate) {
                    beats->fetch_add(1);
                    co_await Kriya::SteadyDelay { 0.001 };
                }
            })
            .on_complete([&completed] { ++completed; })
            .on_detach([&detached] { ++detached; })
            .finalise();
        ASSERT_TRUE(wiring_within([&] { return beats->load() >= 3; }));

        fabric.remove(emitter->id());

        EXPECT_TRUE(wiring_within([&] { return beats.use_count() == 1; })) << "the factory was not let go";
        const int stopped = beats->load();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_EQ(beats->load(), stopped);
        EXPECT_EQ(completed, 0);
        EXPECT_EQ(detached, 1);
    }

    TEST_F(NexusWiringTest, ACoroutineLambdaKeepsWhatItCapturedUntilItEnds)
    {
        std::array<int, 3> runs {};
        const auto emitter = make_counting_emitter();
        const auto evented = make_counting_emitter();
        const auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        const auto finalise = [&](int& sound, int& event) {
            fabric.wire(emitter).use([&sound]() -> Vruta::SoundRoutine {
                for (int i = 0; i < 3; ++i) {
                    co_await Kriya::SampleDelay { 1 };
                    ++sound;
                }
            }).finalise();
            fabric.wire(evented).use(Wiring::EventFactory([window, &event](Vruta::TaskScheduler&) -> Vruta::Event {
                auto& promise = co_await Kriya::GetEventPromise {};
                while (!promise.should_terminate) {
                    co_await window->get_event_source().next_event();
                    if (!promise.should_terminate) {
                        ++event;
                    }
                }
            })).finalise();
        };
        finalise(runs[0], runs[1]);

        step_samples(10);
        window->key_down(IO::Keys::A);
        window->key_down(IO::Keys::B);

        EXPECT_EQ(runs[0], 3);
        EXPECT_EQ(runs[1], 2);
    }

    TEST_F(NexusWiringEndingTest, TheLastFiringReturnsBeforeTheWiringCompletesOnEveryPath)
    {
        const std::vector<std::string> expected { "fired", "fired", "complete", "detach" };
        const auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        const auto source = std::make_shared<Vruta::BroadcastSource<int>>();
        const auto network = std::make_shared<Vruta::NetworkSource>(Core::EndpointInfo {});
        bool holds {};
        const std::vector<std::pair<std::function<void(Wiring&)>, std::function<void()>>> paths {
            { [](Wiring& w) { w.every(0.001); }, [this] { run_samples(k_interval_samples); } },
            { [](Wiring& w) { w.every(Vruta::ProcessingToken::FRAME_ACCURATE); }, [this] { step_frames(1); } },
            { [&](Wiring& w) { w.on(window, IO::Keys::A); }, [&] { window->key_down(IO::Keys::A); } },
            { [&](Wiring& w) { w.on(source); }, [&] { source->signal(1); } },
            { [&](Wiring& w) { w.on(network); }, [&] { network->signal({ .data = { 1 } }); } },
            { [&](Wiring& w) { w.when([&holds] { return holds = !holds; }); }, [this] { step_frames(2); } },
        };

        for (size_t path = 0; path < paths.size(); ++path) {
            order.clear();
            holds = false;
            auto wiring = fabric.wire(std::make_shared<Emitter>([this](const InfluenceContext&) { order.emplace_back("fired"); }));
            paths[path].first(wiring);
            wiring.times(2).on_complete(note_completion()).on_detach(note_detach());
            wiring.finalise();
            for (int i = 0; i < 6; ++i) {
                paths[path].second();
            }
            EXPECT_EQ(order, expected) << "path " << path;
        }
    }

    TEST_F(NexusWiringEndingTest, AFiringCausedByAFiringIsCountedAndCompletionWaitsForTheOuterOne)
    {
        const auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        const auto source = std::make_shared<Vruta::BroadcastSource<int>>();
        int depth {};
        const auto emitter = std::make_shared<Emitter>([&](const InfluenceContext&) {
            order.emplace_back("begin");
            if (++depth == 1) {
                source->signal(1);
            }
            --depth;
            order.emplace_back("end");
        });
        fabric.wire(emitter).on(window, IO::Keys::A).on(source).times(3).on_complete(note_completion()).finalise();

        for (int i = 0; i < 4; ++i) {
            window->key_down(IO::Keys::A);
        }

        EXPECT_EQ(std::ranges::count(order, "begin"), 3);
        EXPECT_EQ(std::ranges::count(order, "complete"), 1);
        ASSERT_FALSE(order.empty());
        EXPECT_EQ(order.back(), "complete");
    }

    TEST_F(NexusWiringTest, APlacementSourceRunsBeforeEveryKindOfFiring)
    {
        const auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        const auto source = std::make_shared<Vruta::BroadcastSource<int>>();
        float x {};
        bool holds {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .on(window, IO::Keys::A)
            .on(source)
            .when([&holds] { return holds; })
            .position_from([&x] { return glm::vec3(++x, 0.0F, 0.0F); })
            .finalise();

        window->key_down(IO::Keys::A);
        EXPECT_EQ(last.position, glm::vec3(1.0F, 0.0F, 0.0F));
        source->signal(1);
        EXPECT_EQ(last.position, glm::vec3(2.0F, 0.0F, 0.0F));
        holds = true;
        step_frames(3);
        EXPECT_EQ(last.position, glm::vec3(3.0F, 0.0F, 0.0F));
        fabric.fire(emitter->id());
        EXPECT_EQ(last.position, glm::vec3(4.0F, 0.0F, 0.0F));
        EXPECT_EQ(fired, 4);
    }

    TEST_F(NexusWiringTest, AnEntityWiredAgainFiresOnlyByItsNewestWiring)
    {
        const auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).every(Vruta::ProcessingToken::SAMPLE_ACCURATE).finalise();
        run_samples(2);
        ASSERT_EQ(fired, 2);

        fabric.remove(emitter->id());
        fabric.wire(emitter).when([] { return true; }).finalise();
        run_samples(5);
        EXPECT_EQ(fired, 2);
        step_frames(5);
        EXPECT_EQ(fired, 3);

        bool asked {};
        fabric.remove(emitter->id());
        fabric.wire(emitter).when([&asked] { return asked = true; }).finalise();
        fabric.remove(emitter->id());
        fabric.wire(emitter).on(window, IO::Keys::A).finalise();
        step_frames(5);
        run_samples(5);
        EXPECT_FALSE(asked);
        EXPECT_EQ(fired, 3);
        window->key_down(IO::Keys::A);
        EXPECT_EQ(fired, 4);
    }

    TEST_F(NexusWiringTest, ACountedWorkerIntervalEndsExactlyAndIsLetGo)
    {
        const auto held = std::make_shared<std::atomic<int>>(0);
        std::atomic<int> completed { 0 };
        const auto emitter = std::make_shared<Emitter>([](const InfluenceContext&) { });
        fabric.wire(emitter)
            .every(0.001, Vruta::ProcessingToken::CONDITIONAL)
            .times(4)
            .position_from([held] { held->fetch_add(1); return glm::vec3(0.0F); })
            .on_complete([&completed] { ++completed; })
            .finalise();

        ASSERT_TRUE(wiring_within([&] { return completed.load() == 1; }));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_EQ(held->load(), 4);
        EXPECT_EQ(completed.load(), 1);
        fabric.remove(emitter->id());
        EXPECT_TRUE(wiring_within([&] { return held.use_count() == 1; }));
    }

    TEST_F(NexusWiringTest, CancellingAgainstTheLastWorkerFiringEndsTheWiringOnce)
    {
        for (int round = 0; round < 300; ++round) {
            std::atomic<int> count { 0 };
            std::atomic<int> completed { 0 };
            std::atomic<int> detached { 0 };
            const auto emitter = std::make_shared<Emitter>([&count](const InfluenceContext&) { ++count; });
            fabric.wire(emitter)
                .every(0.0001, Vruta::ProcessingToken::CONDITIONAL)
                .times(2)
                .on_complete([&completed] { ++completed; })
                .on_detach([&detached] { ++detached; })
                .finalise();
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (count.load() == 0 && std::chrono::steady_clock::now() < limit) { }

            fabric.cancel_wiring(emitter->id());
            fabric.remove(emitter->id());

            ASSERT_TRUE(wiring_within([&] { return emitter->id() == 0U && detached.load() == 1; })) << "round " << round;
            EXPECT_LE(completed.load(), 1);
            EXPECT_LE(count.load(), 2);
        }
    }

    TEST_F(NexusWiringTest, RemovingAnEntityWhileAWorkerFiresItSilencesAndReleasesIt)
    {
        for (int round = 0; round < 40; ++round) {
            const auto count = std::make_shared<std::atomic<int>>(0);
            std::atomic<int> detached { 0 };
            const auto emitter = std::make_shared<Emitter>([count](const InfluenceContext&) { ++*count; });
            fabric.wire(emitter)
                .when([count, state = std::make_shared<bool>(false)] { return *state = !*state; }, Vruta::ProcessingToken::CONDITIONAL)
                .on_detach([&detached] { ++detached; })
                .finalise();
            ASSERT_TRUE(wiring_within([&] { return count->load() > 0; }));

            fabric.remove(emitter->id());

            ASSERT_TRUE(wiring_within([&] { return emitter->id() == 0U; })) << "round " << round;
            EXPECT_EQ(detached.load(), 1);
            const int stopped = count->load();
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            EXPECT_EQ(count->load(), stopped);
        }
    }

    TEST_F(NexusWiringTest, DroppingAFabricWhileAWorkerFiresIsSafe)
    {
        for (int round = 0; round < 100; ++round) {
            const auto count = std::make_shared<std::atomic<int>>(0);
            auto local = std::make_shared<Fabric>(frames.scheduler, events, buffers, 1.0F);
            for (int i = 0; i < 4; ++i) {
                local->wire(std::make_shared<Emitter>([count](const InfluenceContext&) { ++*count; }))
                    .every(0.0001, Vruta::ProcessingToken::CONDITIONAL)
                    .finalise();
            }
            ASSERT_TRUE(wiring_within([&] { return count->load() > 4; }));
            const std::weak_ptr<Fabric> watched = local;
            local.reset();

            ASSERT_TRUE(wiring_within([&] { return watched.expired() && count.use_count() == 1; })) << "round " << round;
        }
    }

    TEST_F(NexusWiringEndingTest, AScriptRunsItsStepsInOrderWithTheFiringAmongThem)
    {
        bool near {};
        const auto emitter = std::make_shared<Emitter>([this](const InfluenceContext&) { order.emplace_back("fired"); });
        fabric.wire(emitter)
            .use([&](Kriya::EventChain& steps, const std::function<void()>& fire) {
                steps.then([this] { order.emplace_back("first"); })
                    .when([&near] { return near; }, fire)
                    .then([this] { order.emplace_back("last"); }, 0.05);
            })
            .on_complete(note_completion())
            .on_detach(note_detach())
            .finalise();

        step_frames(10);
        fabric.commit();
        EXPECT_EQ(order, (std::vector<std::string> { "first" }));
        near = true;
        step_frames(1);
        EXPECT_EQ(order, (std::vector<std::string> { "first", "fired" }));
        step_frames(20);
        EXPECT_EQ(order, (std::vector<std::string> { "first", "fired", "last", "complete", "detach" }));

        fabric.remove(emitter->id());
        EXPECT_EQ(order.size(), 5U);
    }

    TEST_F(NexusWiringEndingTest, TimesEndsAScriptWithTheLastFiringAndRunsNoStepAfterIt)
    {
        const auto emitter = std::make_shared<Emitter>([this](const InfluenceContext&) { order.emplace_back("fired"); });
        fabric.wire(emitter)
            .use([this](Kriya::EventChain& steps, const std::function<void()>& fire) {
                steps.then(fire).then([this] { order.emplace_back("after"); }).forever();
            })
            .times(2)
            .on_complete(note_completion())
            .on_detach(note_detach())
            .finalise();

        step_frames(20);

        EXPECT_EQ(order, (std::vector<std::string> { "fired", "after", "fired", "complete", "detach" }));
    }

    TEST_F(NexusWiringEndingTest, RemovingAnEntityStopsItsScriptAndLanesWithoutCompleting)
    {
        int lanes {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .use([&lanes](Kriya::EventChain& steps, const std::function<void()>& fire) {
                steps.fork({ [&lanes](Kriya::EventChain& lane) { lane.then([&lanes] { ++lanes; }).forever(); } }).then(fire);
                steps.wait(1000.0);
            })
            .on_complete(note_completion())
            .on_detach(note_detach())
            .finalise();
        step_frames(10);
        ASSERT_GT(lanes, 3);
        ASSERT_EQ(fired, 1);

        fabric.remove(emitter->id());
        step_frames(2);
        const int stopped = lanes;
        step_frames(10);

        EXPECT_EQ(lanes, stopped);
        EXPECT_EQ(order, taken_away);
        EXPECT_EQ(emitter->id(), 0U);
    }

    TEST_F(NexusWiringEndingTest, ForkedLanesOfAScriptThatRanOutStopWithTheEntity)
    {
        int lanes {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .use([&lanes](Kriya::EventChain& steps, const std::function<void()>& fire) {
                steps.fork({ [&](Kriya::EventChain& lane) { lane.then([&lanes] { ++lanes; }).then(fire).forever(); } });
            })
            .on_complete(note_completion())
            .finalise();
        step_frames(10);
        ASSERT_GT(lanes, 3);
        EXPECT_EQ(order, (std::vector<std::string> { "complete" }));

        fabric.remove(emitter->id());
        const int silenced = fired;
        step_frames(2);
        const int stopped = lanes;
        step_frames(10);

        EXPECT_EQ(lanes, stopped);
        EXPECT_EQ(fired, silenced);
    }

    TEST_F(NexusWiringEndingTest, AStepMayRemoveItsOwnEntityOrCancelItsWiring)
    {
        for (const bool removes : { true, false }) {
            order.clear();
            fired = 0;
            const auto emitter = make_counting_emitter();
            fabric.wire(emitter)
                .use([&, removes](Kriya::EventChain& steps, const std::function<void()>& fire) {
                    steps.then(fire)
                        .then([&, removes] { removes ? fabric.remove(emitter->id()) : fabric.cancel_wiring(emitter->id()); })
                        .wait(0.05)
                        .then(fire)
                        .forever();
                })
                .on_complete(note_completion())
                .on_detach(note_detach())
                .finalise();

            step_frames(30);

            EXPECT_EQ(fired, 1);
            EXPECT_EQ(order, taken_away);
            fabric.remove(emitter->id());
        }
    }

    TEST_F(NexusWiringTest, AScriptFiresAtTheEntitysPlacementAndHearsASignal)
    {
        const auto hit = std::make_shared<Vruta::BroadcastSource<float>>();
        float x {};
        float force {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .use([&](Kriya::EventChain& steps, const std::function<void()>& fire) {
                steps.on<float>(hit, [&force, fire](const float& value) { force = value; fire(); }).forever();
            })
            .position_from([&x] { return glm::vec3(++x, 0.0F, 0.0F); })
            .finalise();

        step_frames(5);
        EXPECT_EQ(fired, 0);
        hit->signal(0.5F);
        EXPECT_EQ(fired, 0) << "the script hears it on its own clock";
        step_frames(2);
        EXPECT_EQ(fired, 1);
        EXPECT_EQ(force, 0.5F);
        EXPECT_EQ(last.position, glm::vec3(1.0F, 0.0F, 0.0F));
        hit->signal(0.7F);
        step_frames(2);
        EXPECT_EQ(fired, 2);
        EXPECT_EQ(last.position, glm::vec3(2.0F, 0.0F, 0.0F));
    }

    TEST_F(NexusWiringTest, AnEntityWiredAgainLeavesItsFormerScriptBehind)
    {
        int former {};
        int latter {};
        const auto emitter = make_counting_emitter();
        const auto beating = [](int& beats) {
            return [&beats](Kriya::EventChain& steps, const std::function<void()>& fire) { steps.then([&beats] { ++beats; }).then(fire).forever(); };
        };
        fabric.wire(emitter).use(beating(former)).finalise();
        step_frames(5);
        ASSERT_GT(former, 2);

        fabric.remove(emitter->id());
        fabric.wire(emitter).use(beating(latter)).finalise();
        const int stopped = former;
        step_frames(10);

        EXPECT_EQ(former, stopped);
        EXPECT_GT(latter, 2);
    }

    TEST_F(NexusWiringTest, FiringsFromLanesOnTwoWorkersNeverPassTheLimit)
    {
        const auto first = frames.scheduler->add_worker("left");
        const auto second = frames.scheduler->add_worker("right");
        for (int round = 0; round < 40; ++round) {
            const auto count = std::make_shared<std::atomic<int>>(0);
            std::atomic<int> completed { 0 };
            std::atomic<int> detached { 0 };
            const auto emitter = std::make_shared<Emitter>([count](const InfluenceContext&) { ++*count; });
            fabric.wire(emitter)
                .on_worker(first)
                .use([second](Kriya::EventChain& steps, const std::function<void()>& fire) {
                    steps.fork({ [second, fire](Kriya::EventChain& lane) { lane.on_worker(second).then(fire).forever(); } }).then(fire).forever();
                })
                .times(9)
                .on_complete([&completed] { ++completed; })
                .on_detach([&detached] { ++detached; })
                .finalise();

            ASSERT_TRUE(wiring_within([&] { return detached.load() == 1; })) << "round " << round;
            fabric.remove(emitter->id());
            ASSERT_TRUE(wiring_within([&] { return emitter->id() == 0U; }));

            EXPECT_EQ(count->load(), 9);
            EXPECT_EQ(completed.load(), 1);
        }
    }

    TEST_F(NexusWiringTest, DroppingAFabricStopsItsScriptsAndFreesWhatTheyHold)
    {
        const auto worker = frames.scheduler->add_worker("dropped");
        for (int round = 0; round < 60; ++round) {
            const auto beats = std::make_shared<std::atomic<int>>(0);
            auto local = std::make_shared<Fabric>(frames.scheduler, events, buffers, 1.0F);
            for (int i = 0; i < 4; ++i) {
                local->wire(std::make_shared<Emitter>([beats](const InfluenceContext&) { ++*beats; }))
                    .on_worker(worker)
                    .use([beats](Kriya::EventChain& steps, const std::function<void()>& fire) {
                        steps.fork({ [beats](Kriya::EventChain& lane) { lane.then([beats] { ++*beats; }, 0.0002).forever(); } }).then(fire).wait(0.0001).forever();
                    })
                    .finalise();
            }
            ASSERT_TRUE(wiring_within([&] { return beats->load() > 8; }));

            local.reset();

            ASSERT_TRUE(wiring_within([&] { return beats.use_count() == 1; })) << "round " << round;
        }
    }

    TEST_F(NexusWiringTest, AScriptWithoutStepsOrWithoutAFunctionSchedulesNothing)
    {
        const auto idle = make_counting_emitter();
        const auto unset = make_counting_emitter();
        fabric.wire(idle).use([](Kriya::EventChain&, const std::function<void()>&) { }).finalise();
        fabric.wire(unset).use(Wiring::Script {}).finalise();

        step_frames(5);

        EXPECT_EQ(fired, 0);
        fabric.remove(idle->id());
        fabric.remove(unset->id());
    }

    TEST_F(NexusWiringTest, EverythingTimedRunsOnTheWorkerItWasGiven)
    {
        const std::array workers { frames.scheduler->add_worker("first"), frames.scheduler->add_worker("second") };
        using Set = std::function<void(Wiring&)>;
        const std::vector<Set> kinds {
            [](Wiring& w) { w.every(0.001); },
            [](Wiring& w) { w.every(Vruta::ProcessingToken::FRAME_ACCURATE); },
            [](Wiring& w) { w.when([on = std::make_shared<bool>(false)] { return *on = !*on; }); },
            [](Wiring& w) { w.move_to(glm::vec3(1.0F), 0.001).times(50); },
            [](Wiring& w) {
                w.use([](Kriya::EventChain& steps, const std::function<void()>& fire) {
                    steps.parallel({ [fire](Kriya::EventChain& lane) { lane.then(fire, 0.001); } }).then(fire).forever();
                });
            },
        };

        std::array<std::vector<std::thread::id>, 2> threads;
        for (size_t which = 0; which < workers.size(); ++which) {
            for (size_t kind = 0; kind < kinds.size(); ++kind) {
                std::atomic<int> count { 0 };
                std::atomic<std::thread::id> on;
                std::atomic<bool> steady { true };
                const auto emitter = std::make_shared<Emitter>([&](const InfluenceContext&) {
                    const auto self = std::this_thread::get_id();
                    steady = steady && (count == 0 || on.load() == self);
                    on = self;
                    ++count;
                });
                auto wiring = fabric.wire(emitter);
                kinds[kind](wiring);
                wiring.on_worker(workers[which]).finalise();
                EXPECT_TRUE(wiring_within([&] { return count.load() >= 5; })) << "kind " << kind;
                EXPECT_TRUE(steady.load()) << "kind " << kind;
                threads[which].push_back(on.load());
                fabric.remove(emitter->id());
                ASSERT_TRUE(wiring_within([&] { return emitter->id() == 0U; }));
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }

        for (const auto& used : threads) {
            EXPECT_TRUE(std::ranges::all_of(used, [&](const auto& id) { return id == used.front(); }));
            EXPECT_NE(used.front(), std::this_thread::get_id());
        }
        EXPECT_NE(threads[0].front(), threads[1].front());
    }

    TEST_F(NexusWiringTest, AConditionOnAWorkerIsLookedAtAsSoonAsTheWorkerIsWoken)
    {
        frames.scheduler->set_conditional_poll_interval(std::chrono::seconds(30));
        std::atomic<bool> holds { false };
        std::atomic<int> count { 0 };
        const auto emitter = std::make_shared<Emitter>([&count](const InfluenceContext&) { ++count; });
        fabric.wire(emitter).when([&holds] { return holds.load(); }).on_worker({}).finalise();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

        holds = true;
        frames.scheduler->wake_conditional();

        EXPECT_TRUE(wiring_within([&] { return count.load() == 1; }));
        fabric.remove(emitter->id());
        EXPECT_TRUE(wiring_within([&] { return emitter->id() == 0U; }));
    }

    TEST_F(NexusWiringTest, ManyScriptsOnWorkersEndExactlyAndLeaveNothingBehind)
    {
        constexpr int k_entities = 16;
        const auto worker = frames.scheduler->add_worker("crowd");
        std::vector<std::shared_ptr<Emitter>> emitters;
        const auto count = std::make_shared<std::atomic<int>>(0);
        const auto completed = std::make_shared<std::atomic<int>>(0);
        for (int i = 0; i < k_entities; ++i) {
            auto& emitter = emitters.emplace_back(std::make_shared<Emitter>([count](const InfluenceContext&) { ++*count; }));
            fabric.wire(emitter)
                .on_worker(worker)
                .use([](Kriya::EventChain& steps, const std::function<void()>& fire) {
                    steps.fork({ [fire](Kriya::EventChain& lane) { lane.then(fire, 0.001).forever(); } }).then(fire).wait(0.001).forever();
                })
                .times(5)
                .on_complete([completed] { ++*completed; })
                .finalise();
        }

        EXPECT_TRUE(wiring_within([&] { return completed->load() == k_entities; }));
        for (const auto& emitter : emitters) {
            fabric.remove(emitter->id());
        }
        emitters.clear();

        EXPECT_TRUE(wiring_within([&] { return count.use_count() == 1 && completed.use_count() == 1; }));
        EXPECT_EQ(count->load(), k_entities * 5);
    }

    TEST_F(NexusWiringTest, RemovingAnEntityWhileItsScriptForksOnAWorkerStopsEveryLane)
    {
        const auto worker = frames.scheduler->add_worker("forks");
        for (int round = 0; round < 60; ++round) {
            const auto beats = std::make_shared<std::atomic<int>>(0);
            std::atomic<int> detached { 0 };
            const auto emitter = std::make_shared<Emitter>([](const InfluenceContext&) { });
            fabric.wire(emitter)
                .on_worker(worker)
                .use([beats](Kriya::EventChain& steps, const std::function<void()>& fire) {
                    const auto lane = [beats](Kriya::EventChain& steps) { steps.then([beats] { ++*beats; }, 0.0002).forever(); };
                    steps.fork({ lane, lane }).then(fire).forever();
                })
                .on_detach([&detached] { ++detached; })
                .finalise();
            ASSERT_TRUE(wiring_within([&] { return beats->load() > 0; }));

            fabric.remove(emitter->id());

            EXPECT_EQ(detached.load(), 1);
            ASSERT_TRUE(wiring_within([&] { return beats.use_count() == 1; })) << "round " << round << ": a lane still holds its step";
        }
    }

    TEST_F(NexusWiringTest, AConditionFiresEachTimeItTurnsTrueAndNotWhileItStays)
    {
        bool holds = true;
        fabric.wire(make_counting_emitter()).when([&holds] { return holds; }).finalise();
        fabric.commit();
        run_samples(100);
        EXPECT_EQ(fired, 0);

        step_frames(5);
        EXPECT_EQ(fired, 1) << "true at the first check counts as turning true";

        holds = false;
        step_frames(5);
        EXPECT_EQ(fired, 1);

        holds = true;
        step_frames(5);
        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusWiringTest, AConditionSharesTimesWithATriggerAndIsNotAskedAfterwards)
    {
        const auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        int asked {};
        int completed {};
        fabric.wire(make_counting_emitter())
            .when([&asked] { return ++asked % 2 == 1; }, Vruta::ProcessingToken::SAMPLE_ACCURATE)
            .on(window, IO::Keys::A)
            .times(3)
            .on_complete([&completed] { ++completed; })
            .finalise();

        window->key_down(IO::Keys::A);
        step_samples(20);
        window->key_down(IO::Keys::A);

        EXPECT_EQ(fired, 3);
        EXPECT_EQ(asked, 3);
        EXPECT_EQ(completed, 1);
    }

    TEST_F(NexusWiringTest, EveryConditionOfAWiringStopsWithIt)
    {
        std::array<int, 2> asked {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter)
            .when([&asked] { return ++asked[0] < 0; })
            .when([&asked] { return ++asked[1] < 0; }, Vruta::ProcessingToken::SAMPLE_ACCURATE)
            .finalise();
        step_frames(2);
        step_samples(2);
        ASSERT_EQ(asked, (std::array<int, 2> { 2, 2 }));

        fabric.cancel_wiring(emitter->id());
        step_frames(3);
        step_samples(3);

        EXPECT_EQ(asked, (std::array<int, 2> { 2, 2 }));
    }

    TEST_F(NexusWiringTest, AConditionMayRemoveItsOwnEntityAndThenDoesNotFireIt)
    {
        int asked {};
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).when([&] {
            ++asked;
            fabric.remove(emitter->id());
            return true;
        }).finalise();

        step_frames(4);

        EXPECT_EQ(asked, 1);
        EXPECT_EQ(fired, 0);
    }

    TEST_F(NexusWiringTest, AnEmptyConditionIsIgnored)
    {
        const auto emitter = make_counting_emitter();
        fabric.wire(emitter).when(nullptr).finalise();

        step_frames(2);
        EXPECT_EQ(fired, 0);
        EXPECT_TRUE(fabric.wiring_for(emitter->id())->triggers().empty());
    }

    TEST_F(NexusWiringTest, AConditionOnAWorkerFiresThereWithNoClockRunning)
    {
        std::atomic<bool> holds { false };
        std::atomic<int> count { 0 };
        std::atomic<bool> elsewhere { true };
        const auto here = std::this_thread::get_id();
        const auto emitter = std::make_shared<Emitter>([&](const InfluenceContext&) {
            elsewhere = elsewhere && std::this_thread::get_id() != here;
            ++count;
        });
        fabric.wire(emitter).when([&holds] { return holds.load(); }, Vruta::ProcessingToken::CONDITIONAL).finalise();

        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_EQ(count.load(), 0);
        holds = true;
        EXPECT_TRUE(wiring_within([&] { return count.load() == 1; }));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_EQ(count.load(), 1);
        EXPECT_TRUE(elsewhere.load());
        fabric.remove(emitter->id());
    }

    TEST_F(NexusWiringTest, AWorkerAndThisThreadShareTimesExactly)
    {
        constexpr size_t k_times = 40;
        for (int round = 0; round < 20; ++round) {
            const auto window = std::make_shared<ScriptedWindow>(400U, 300U);
            const auto source = std::make_shared<Vruta::BroadcastSource<int>>();
            std::atomic<size_t> count { 0 };
            std::atomic<int> completed { 0 };
            const auto emitter = std::make_shared<Emitter>([&count](const InfluenceContext&) { ++count; });
            fabric.wire(emitter)
                .on(source)
                .on(window, IO::Keys::A)
                .times(k_times)
                .on_complete([&completed] { ++completed; })
                .finalise();

            std::atomic<bool> go { false };
            std::thread other([&] {
                while (!go.load()) { }
                for (size_t i = 0; i < k_times; ++i) {
                    source->signal(1);
                }
            });
            go = true;
            for (size_t i = 0; i < k_times; ++i) {
                window->key_down(IO::Keys::A);
            }
            other.join();

            EXPECT_EQ(count.load(), k_times);
            EXPECT_EQ(completed.load(), 1);
            fabric.remove(emitter->id());
        }
    }

    TEST_F(NexusWiringTest, AnEntityFiredByAWorkerDuringCommitsIsReleasedOnceRemoved)
    {
        for (int round = 0; round < 20; ++round) {
            const auto emitter = std::make_shared<Emitter>([](const InfluenceContext&) { });
            emitter->set({ .position = glm::vec3(0.0F) });
            fabric.wire(emitter).on(std::make_shared<Vruta::BroadcastSource<int>>()).finalise();
            const uint32_t id = emitter->id();

            std::atomic<bool> go { false };
            std::thread other([&] {
                while (!go.load()) { }
                for (int i = 0; i < 2000; ++i) {
                    fabric.fire(id);
                }
            });
            go = true;
            for (int i = 0; i < 2000; ++i) {
                fabric.commit();
            }
            other.join();

            fabric.remove(id);
            EXPECT_EQ(emitter->id(), 0U) << "a lost count keeps the entity from being let go";
        }
    }

    TEST_F(NexusWiringTest, UseDoesNotFireTheEntityOnItsOwn)
    {
        int runs {};
        const auto emitter = make_counting_emitter();

        fabric.wire(emitter).use([&runs]() { return wiring_counting_routine(&runs); }).finalise();
        run_samples(1);
        fabric.commit();

        EXPECT_EQ(fired, 0);
    }

    TEST_F(NexusWiringTest, FinaliseRegistersNamedInfluenceAndPerceptionFunctions)
    {
        int influence_calls {};
        int perception_calls {};
        auto emitter = std::make_shared<Emitter>("pulse", [&influence_calls](const InfluenceContext&) { ++influence_calls; });
        auto sensor = std::make_shared<Sensor>(1.0F, "watch", [&perception_calls](const PerceptionContext&) { ++perception_calls; });
        auto agent = std::make_shared<Agent>(1.0F,
            "see", [&perception_calls](const PerceptionContext&) { ++perception_calls; },
            "act", [&influence_calls](const InfluenceContext&) { ++influence_calls; });

        fabric.wire(emitter).finalise();
        fabric.wire(sensor).finalise();
        fabric.wire(agent).finalise();

        const auto pulse = fabric.resolve_influence_fn("pulse");
        const auto act = fabric.resolve_influence_fn("act");
        const auto watch = fabric.resolve_perception_fn("watch");
        const auto see = fabric.resolve_perception_fn("see");
        ASSERT_NE(pulse, nullptr);
        ASSERT_NE(act, nullptr);
        ASSERT_NE(watch, nullptr);
        ASSERT_NE(see, nullptr);

        (*pulse)({});
        (*act)({});
        (*watch)({});
        (*see)({});

        EXPECT_EQ(influence_calls, 2);
        EXPECT_EQ(perception_calls, 2);
    }

    TEST_F(NexusWiringTest, AnonymousFunctionsAreNotRegistered)
    {
        fabric.wire(make_counting_emitter()).finalise();

        EXPECT_EQ(fabric.resolve_influence_fn(""), nullptr);
        EXPECT_EQ(fabric.resolve_influence_fn("missing"), nullptr);
        EXPECT_EQ(fabric.resolve_perception_fn("missing"), nullptr);
    }

    TEST_F(NexusWiringTest, TheFirstFunctionRegisteredUnderANameWins)
    {
        int first {};
        int second {};
        fabric.wire(std::make_shared<Emitter>("same", [&first](const InfluenceContext&) { ++first; })).finalise();
        fabric.wire(std::make_shared<Emitter>("same", [&second](const InfluenceContext&) { ++second; })).finalise();

        (*fabric.resolve_influence_fn("same"))({});

        EXPECT_EQ(first, 1);
        EXPECT_EQ(second, 0);
    }

    TEST_F(NexusWiringTest, NamesAreRegisteredEvenWhenTheWiringSchedulesNothing)
    {
        auto emitter = std::make_shared<Emitter>("quiet", [](const InfluenceContext&) { });

        fabric.wire(emitter).every(0.5).finalise();

        EXPECT_NE(fabric.resolve_influence_fn("quiet"), nullptr);
    }

}
}
