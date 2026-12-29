#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../support/frame_scheduler.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Nexus/Tapestry.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Nexus::Emitter;
    using Nexus::Fabric;
    using Nexus::InfluenceContext;
    using Nexus::Tapestry;

    constexpr double k_commit_interval_seconds = 0.05;
    constexpr uint64_t k_commit_interval_frames = 3;
    constexpr double k_commit_interval_audio_seconds = 0.001;
    constexpr uint64_t k_commit_interval_samples = 48;

    /** @brief Wires an emitter that commit alone fires, counting each firing. */
    std::shared_ptr<Emitter> wire_commit_counter(Fabric& fabric, int& fired)
    {
        auto emitter = std::make_shared<Emitter>([&fired](const InfluenceContext&) { ++fired; });
        fabric.wire(emitter).finalise();
        return emitter;
    }

    class NexusCommitScheduleTest : public ::testing::Test {
    protected:
        void SetUp() override { frames.scheduler->register_clock(Vruta::ProcessingToken::FRAME_ACCURATE, clock); }

        void step_frames(uint64_t count)
        {
            for (uint64_t i = 0; i < count; ++i) {
                clock->tick(1);
                frames.tick(1);
            }
        }

        void run_samples(uint64_t count)
        {
            frames.scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, count);
        }

        FrameScheduler frames;
        std::shared_ptr<Vruta::FrameClock> clock = std::make_shared<Vruta::FrameClock>(60);
        std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
        std::shared_ptr<Buffers::BufferManager> buffers = std::make_shared<Buffers::BufferManager>();
        int fired {};
    };

    class NexusFabricCommitScheduleTest : public NexusCommitScheduleTest {
    protected:
        Fabric fabric { frames.scheduler, events, buffers, 1.0F };
    };

    class NexusTapestryCommitScheduleTest : public NexusCommitScheduleTest {
    protected:
        std::shared_ptr<Tapestry> tapestry = std::make_shared<Tapestry>(frames.scheduler, events, buffers);
    };

    TEST_F(NexusFabricCommitScheduleTest, ACommitOnAWorkerRunsWhenTheWorkerIsWokenUntilStopped)
    {
        const auto within = [](auto&& predicate) {
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!predicate() && std::chrono::steady_clock::now() < limit) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return predicate();
        };
        frames.scheduler->set_conditional_poll_interval(std::chrono::hours(1));
        std::atomic<int> commits { 0 };
        const auto emitter = std::make_shared<Emitter>([&commits](const InfluenceContext&) { ++commits; });
        fabric.wire(emitter).finalise();

        fabric.commit_every(Vruta::ProcessingToken::CONDITIONAL);
        ASSERT_TRUE(within([&] { return commits.load() >= 1; }));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const int resting = commits.load();

        frames.scheduler->wake_conditional();
        EXPECT_TRUE(within([&] { return commits.load() > resting; }));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

        fabric.stop_commits();
        const int stopped = commits.load();
        frames.scheduler->wake_conditional();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_EQ(commits.load(), stopped);
    }

    TEST_F(NexusFabricCommitScheduleTest, NothingCommitsUntilAScheduleIsAskedFor)
    {
        wire_commit_counter(fabric, fired);

        step_frames(4);

        EXPECT_EQ(fired, 0);
    }

    /** @brief An entity inside a region it lingers in for six frames, or 4800 samples, moved out. */
    struct Lingerer {
        explicit Lingerer(Fabric& fabric)
        {
            zone->set({ .linger = 0.1 });
            entity->set({ .position = glm::vec3(0.0F) });
            fabric.wire(entity).finalise();
            fabric.add_expanse(zone);
            fabric.commit();
            entity->set({ .position = glm::vec3(9.0F) });
        }

        int left {};
        std::shared_ptr<Emitter> entity = std::make_shared<Emitter>();
        std::shared_ptr<Nexus::Expanse> zone = std::make_shared<Nexus::Expanse>(
            Kinesis::AABB3D::from_center(glm::vec3(0.0F), glm::vec3(1.0F)),
            Nexus::Expanse::CrossingFn {}, [this](uint32_t) { ++left; });
    };

    TEST_F(NexusFabricCommitScheduleTest, LingeringGoesByTheFramesTheCommitsRunOn)
    {
        Lingerer lingerer(fabric);
        fabric.commit_every();

        step_frames(5);
        run_samples(48000);
        EXPECT_EQ(lingerer.left, 0);

        step_frames(4);
        EXPECT_EQ(lingerer.left, 1);
    }

    TEST_F(NexusFabricCommitScheduleTest, LingeringGoesByTheSamplesTheCommitsRunOn)
    {
        Lingerer lingerer(fabric);
        fabric.commit_every(k_commit_interval_audio_seconds, Vruta::ProcessingToken::SAMPLE_ACCURATE);

        run_samples(4000);
        step_frames(60);
        EXPECT_EQ(lingerer.left, 0);

        run_samples(2000);
        EXPECT_EQ(lingerer.left, 1);
    }

    TEST_F(NexusTapestryCommitScheduleTest, LingeringGoesByTheTapestrysClockUnlessTheFabricHasItsOwn)
    {
        const auto fabric = tapestry->create_fabric();
        const auto own = tapestry->create_fabric();
        Lingerer follows(*fabric);
        Lingerer keeps(*own);
        own->commit_every();
        tapestry->commit_every(k_commit_interval_audio_seconds, Vruta::ProcessingToken::SAMPLE_ACCURATE);

        run_samples(6000);

        EXPECT_EQ(follows.left, 1);
        EXPECT_EQ(keeps.left, 0);
    }

    TEST_F(NexusFabricCommitScheduleTest, CommitsMadeByHandGoByFrames)
    {
        Lingerer lingerer(fabric);
        fabric.commit();
        run_samples(48000);
        fabric.commit();
        EXPECT_EQ(lingerer.left, 0);

        step_frames(7);
        fabric.commit();
        EXPECT_EQ(lingerer.left, 1);
    }

    TEST_F(NexusFabricCommitScheduleTest, TheDefaultScheduleCommitsOncePerFrame)
    {
        wire_commit_counter(fabric, fired);

        fabric.commit_every();
        step_frames(4);

        EXPECT_EQ(fired, 4);
    }

    TEST_F(NexusFabricCommitScheduleTest, TheSampleTokenCommitsOncePerSample)
    {
        wire_commit_counter(fabric, fired);

        fabric.commit_every(Vruta::ProcessingToken::SAMPLE_ACCURATE);
        run_samples(5);

        EXPECT_EQ(fired, 5);
    }

    TEST_F(NexusFabricCommitScheduleTest, AnIntervalCommitsOnTheFirstFrameAndThenOncePerInterval)
    {
        wire_commit_counter(fabric, fired);

        fabric.commit_every(k_commit_interval_seconds);

        step_frames(1);
        EXPECT_EQ(fired, 1);
        step_frames(k_commit_interval_frames - 1);
        EXPECT_EQ(fired, 1);
        step_frames(1);
        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusFabricCommitScheduleTest, AnIntervalIsMeasuredOnTheGivenClock)
    {
        wire_commit_counter(fabric, fired);

        fabric.commit_every(k_commit_interval_audio_seconds, Vruta::ProcessingToken::SAMPLE_ACCURATE);

        run_samples(1);
        EXPECT_EQ(fired, 1);
        run_samples(k_commit_interval_samples);
        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusFabricCommitScheduleTest, AScheduledCommitPublishesMovedPositions)
    {
        const auto emitter = wire_commit_counter(fabric, fired);
        emitter->set({ .position = glm::vec3(5.0F, 0.0F, 0.0F) });
        fabric.commit_every();

        step_frames(1);

        const auto near = fabric.within_radius(glm::vec3(5.0F, 0.0F, 0.0F), 0.5F);
        ASSERT_EQ(near.size(), 1U);
        EXPECT_EQ(near.front().id, emitter->id());
    }

    TEST_F(NexusFabricCommitScheduleTest, StoppingEndsTheCommits)
    {
        wire_commit_counter(fabric, fired);
        fabric.commit_every();
        step_frames(2);

        fabric.stop_commits();
        step_frames(3);

        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusFabricCommitScheduleTest, StoppingWithNoScheduleIsHarmless)
    {
        EXPECT_NO_THROW(fabric.stop_commits());
        EXPECT_NO_THROW(fabric.stop_commits());
    }

    TEST_F(NexusFabricCommitScheduleTest, ANewScheduleReplacesTheEarlierOne)
    {
        wire_commit_counter(fabric, fired);
        fabric.commit_every();
        step_frames(2);

        fabric.commit_every(k_commit_interval_seconds);
        step_frames(k_commit_interval_frames);

        EXPECT_EQ(fired, 3);
    }

    TEST_F(NexusFabricCommitScheduleTest, ACommitCanStopItsOwnSchedule)
    {
        auto emitter = std::make_shared<Emitter>([this](const InfluenceContext&) {
            ++fired;
            fabric.stop_commits();
        });
        fabric.wire(emitter).finalise();

        fabric.commit_every();
        step_frames(4);

        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusFabricCommitScheduleTest, StoppingFromEarlierInTheSamePassPreventsTheCommit)
    {
        wire_commit_counter(fabric, fired);
        Fabric stopper { frames.scheduler, events, buffers, 1.0F };
        stopper.wire(std::make_shared<Emitter>([this](const InfluenceContext&) { fabric.stop_commits(); })).finalise();

        stopper.commit_every();
        fabric.commit_every();
        step_frames(3);

        EXPECT_EQ(fired, 0);
    }

    TEST_F(NexusCommitScheduleTest, ADestroyedFabricStopsCommitting)
    {
        auto fabric = std::make_unique<Fabric>(frames.scheduler, events, buffers, 1.0F);
        const auto emitter = wire_commit_counter(*fabric, fired);
        fabric->commit_every();
        step_frames(2);

        fabric.reset();
        step_frames(3);

        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusTapestryCommitScheduleTest, OneScheduleCommitsEveryFabric)
    {
        const auto first = tapestry->create_fabric();
        const auto second = tapestry->create_fabric("second");
        wire_commit_counter(*first, fired);
        wire_commit_counter(*second, fired);

        tapestry->commit_every();
        step_frames(3);

        EXPECT_EQ(fired, 6);
    }

    TEST_F(NexusTapestryCommitScheduleTest, AFabricCreatedAfterTheScheduleIsCommitted)
    {
        tapestry->commit_every();
        step_frames(1);

        const auto late = tapestry->create_fabric();
        wire_commit_counter(*late, fired);
        step_frames(2);

        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusTapestryCommitScheduleTest, AnIntervalCommitsOncePerInterval)
    {
        const auto fabric = tapestry->create_fabric();
        wire_commit_counter(*fabric, fired);

        tapestry->commit_every(k_commit_interval_seconds);
        step_frames(k_commit_interval_frames + 1);

        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusTapestryCommitScheduleTest, StoppingTheTapestryLeavesAFabricsOwnSchedule)
    {
        const auto fabric = tapestry->create_fabric();
        wire_commit_counter(*fabric, fired);
        tapestry->commit_every();
        fabric->commit_every();
        step_frames(2);
        ASSERT_EQ(fired, 4);

        tapestry->stop_commits();
        step_frames(2);

        EXPECT_EQ(fired, 6);
    }

    TEST_F(NexusTapestryCommitScheduleTest, ADestroyedTapestryStopsCommittingAHeldFabric)
    {
        const auto fabric = tapestry->create_fabric();
        wire_commit_counter(*fabric, fired);
        tapestry->commit_every();
        step_frames(2);

        tapestry.reset();
        step_frames(3);

        EXPECT_EQ(fired, 2);
    }

    TEST_F(NexusTapestryCommitScheduleTest, TheScheduleDoesNotKeepTheTapestryAlive)
    {
        tapestry->commit_every();
        step_frames(1);
        const std::weak_ptr<Tapestry> watched = tapestry;

        tapestry.reset();

        EXPECT_TRUE(watched.expired());
    }

    TEST_F(NexusTapestryCommitScheduleTest, RemovingAFabricStopsItsOwnSchedule)
    {
        const auto fabric = tapestry->create_fabric();
        fabric->commit_every();
        step_frames(1);

        tapestry->remove_fabric(fabric);
        wire_commit_counter(*fabric, fired);
        step_frames(3);

        EXPECT_EQ(fired, 0);
    }

}
}
