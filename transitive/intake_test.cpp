#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Transitive/Memory/Intake.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Memory::Intake;
    using Batch = std::vector<uint64_t>;
    using Batches = std::vector<Batch>;

    constexpr auto k_patience = std::chrono::seconds(20);

    bool eventually(const std::atomic<bool>& flag)
    {
        const auto deadline = std::chrono::steady_clock::now() + k_patience;
        while (!flag.load()) {
            if (std::chrono::steady_clock::now() > deadline) {
                return false;
            }
            std::this_thread::yield();
        }
        return true;
    }

    void run_at_once(size_t count, const std::function<void(size_t)>& body)
    {
        std::atomic<bool> go { false };
        std::vector<std::jthread> threads;
        threads.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            threads.emplace_back([&go, &body, i] {
                while (!go.load()) {
                    std::this_thread::yield();
                }
                body(i);
            });
        }
        go.store(true);
    }

    struct Later;

    struct HoldsLater {
        HoldsLater();
        ~HoldsLater();
        HoldsLater(const HoldsLater&) = delete;
        HoldsLater& operator=(const HoldsLater&) = delete;
        HoldsLater(HoldsLater&&) = delete;
        HoldsLater& operator=(HoldsLater&&) = delete;

        Intake<Later> intake;
    };

    struct Later {
        std::unique_ptr<uint64_t> id;
    };

    HoldsLater::HoldsLater() = default;
    HoldsLater::~HoldsLater() = default;

}

TEST(IntakeTest, AnEmptyListIsDrainedWithoutApplyingAnything)
{
    Intake<uint64_t> intake;

    EXPECT_TRUE(intake.empty());
    EXPECT_TRUE(intake.drain([](const Batch&) { FAIL(); }));
    EXPECT_TRUE(intake.drain([](const Batch&) { FAIL(); }));
}

TEST(IntakeTest, EachDrainGivesWhatArrivedSinceTheLastOneInOrder)
{
    Intake<uint64_t> intake;
    Batches applied;
    const auto keep = [&applied](Batch batch) { applied.push_back(std::move(batch)); };

    for (const uint64_t id : { 4U, 1U, 3U }) {
        intake.push(id);
    }
    EXPECT_FALSE(intake.empty());
    EXPECT_TRUE(intake.drain(keep));
    EXPECT_TRUE(intake.empty());
    intake.push(2);
    EXPECT_TRUE(intake.drain(keep));

    EXPECT_EQ(applied, (Batches { { 4, 1, 3 }, { 2 } }));
}

TEST(IntakeTest, ALongBacklogIsNeverRefusedAndIsFreedWhetherDrainedOrNot)
{
    constexpr size_t k_backlog = 300000;
    const auto owner = std::make_shared<int>(0);

    {
        Intake<std::shared_ptr<int>> intake;
        for (size_t i = 0; i < k_backlog; ++i) {
            intake.push(owner);
        }
        size_t applied = 0;
        EXPECT_TRUE(intake.drain([&applied](const std::vector<std::shared_ptr<int>>& batch) { applied += batch.size(); }));
        EXPECT_EQ(applied, k_backlog);
        EXPECT_EQ(owner.use_count(), 1);

        for (size_t i = 0; i < k_backlog; ++i) {
            intake.push(owner);
        }
    }
    EXPECT_EQ(owner.use_count(), 1);
}

TEST(IntakeTest, ItemsThatOnlyMoveReachApplyWhole)
{
    Intake<std::unique_ptr<uint64_t>> intake;
    intake.push(std::make_unique<uint64_t>(7));
    intake.push(std::make_unique<uint64_t>(8));

    std::vector<std::unique_ptr<uint64_t>> taken;
    EXPECT_TRUE(intake.drain([&taken](std::vector<std::unique_ptr<uint64_t>> batch) { taken = std::move(batch); }));

    ASSERT_EQ(taken.size(), 2U);
    ASSERT_TRUE(taken[0] && taken[1]);
    EXPECT_EQ(*taken[0], 7U);
    EXPECT_EQ(*taken[1], 8U);
}

TEST(IntakeTest, AMemberMayBeDeclaredBeforeItsItemsAreDefined)
{
    HoldsLater holder;
    holder.intake.push({ .id = std::make_unique<uint64_t>(5) });

    uint64_t seen = 0;
    EXPECT_TRUE(holder.intake.drain([&seen](const std::vector<Later>& batch) { seen = *batch.front().id; }));
    EXPECT_EQ(seen, 5U);
}

TEST(IntakeTest, WhatApplyPushesWaitsSoThatOneDrainCannotFeedItself)
{
    Intake<uint64_t> intake;
    intake.push(0);

    for (uint64_t round = 0; round < 4; ++round) {
        Batches applied;
        EXPECT_TRUE(intake.drain([&](Batch batch) {
            intake.push(batch.back() + 1);
            applied.push_back(std::move(batch));
        }));
        EXPECT_EQ(applied, (Batches { { round } }));
        EXPECT_FALSE(intake.empty());
    }
}

TEST(IntakeTest, ADrainInsideApplyIsTurnedAwayAndItsItemsFollowTheBatch)
{
    Intake<uint64_t> intake;
    intake.push(1);
    Batches applied;
    bool inside = false;

    EXPECT_TRUE(intake.drain([&](Batch batch) {
        EXPECT_FALSE(inside);
        inside = true;
        if (batch.front() == 1) {
            intake.push(2);
            EXPECT_FALSE(intake.drain([](const Batch&) { FAIL(); }));
            EXPECT_TRUE(applied.empty());
        }
        applied.push_back(std::move(batch));
        inside = false;
    }));

    EXPECT_EQ(applied, (Batches { { 1 }, { 2 } }));
    EXPECT_TRUE(intake.empty());
}

TEST(IntakeTest, ADrainThatMeetsARunningOneReturnsAndItsItemsAreApplied)
{
    Intake<uint64_t> intake;
    Batches applied;
    std::atomic<bool> running { false };
    std::atomic<bool> release { false };
    intake.push(1);

    {
        const std::jthread first([&] {
            EXPECT_TRUE(intake.drain([&](Batch batch) {
                applied.push_back(std::move(batch));
                running.store(true);
                EXPECT_TRUE(eventually(release));
            }));
        });
        EXPECT_TRUE(eventually(running));

        intake.push(2);
        EXPECT_FALSE(intake.drain([](const Batch&) { FAIL(); }));
        intake.push(3);
        EXPECT_FALSE(intake.drain([](const Batch&) { FAIL(); }));
        release.store(true);
    }

    EXPECT_EQ(applied, (Batches { { 1 }, { 2, 3 } }));
    EXPECT_TRUE(intake.empty());
}

TEST(IntakeTest, AnExceptionReachesTheCallerAfterTheItemsOfCallsTurnedAway)
{
    Intake<uint64_t> intake;
    intake.push(1);
    Batches applied;

    const auto fail_twice = [&](Batch batch) {
        const uint64_t id = batch.front();
        applied.push_back(std::move(batch));
        if (id < 3) {
            intake.push(id + 1);
            EXPECT_FALSE(intake.drain([](const Batch&) { FAIL(); }));
            throw std::runtime_error(std::to_string(id));
        }
    };

    try {
        intake.drain(fail_twice);
        FAIL() << "the exception was lost";
    } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "1");
    }
    EXPECT_EQ(applied, (Batches { { 1 }, { 2 }, { 3 } }));

    intake.push(4);
    EXPECT_TRUE(intake.drain([&applied](Batch batch) { applied.push_back(std::move(batch)); }));
    EXPECT_EQ(applied.back(), (Batch { 4 }));
}

TEST(IntakeTest, ThreadsThatPushAndDrainLoseNothingAndKeepEveryDependencyInOrder)
{
    struct Piece {
        size_t id;
        std::optional<size_t> after;
    };
    constexpr size_t k_threads = 8;
    constexpr size_t k_each = 5000;
    constexpr size_t k_total = k_threads * k_each;

    Intake<Piece> intake;
    std::vector<uint8_t> done(k_total, 0);
    size_t applied = 0;
    size_t out_of_order = 0;
    std::atomic<int> inside { 0 };
    std::atomic<size_t> overlaps { 0 };
    std::atomic<size_t> latest { k_total };

    run_at_once(k_threads, [&](size_t thread) {
        for (size_t i = 0; i < k_each; ++i) {
            const size_t id = thread * k_each + i;
            std::optional<size_t> after;
            if (const size_t seen = latest.load(); i % 2 == 0 && seen != k_total) {
                after = seen;
            } else if (i > 0) {
                after = id - 1;
            }
            intake.push({ .id = id, .after = after });
            latest.store(id);

            intake.drain([&](const std::vector<Piece>& batch) {
                if (inside.fetch_add(1) != 0) {
                    overlaps.fetch_add(1);
                }
                for (const auto& piece : batch) {
                    if (done[piece.id] != 0 || (piece.after && done[*piece.after] == 0)) {
                        ++out_of_order;
                    }
                    done[piece.id] = 1;
                    ++applied;
                }
                inside.fetch_sub(1);
            });
        }
    });

    EXPECT_EQ(applied, k_total) << "every push was followed by a drain, so none may be left";
    EXPECT_TRUE(intake.empty());
    EXPECT_EQ(overlaps.load(), 0U);
    EXPECT_EQ(out_of_order, 0U);
}

}
