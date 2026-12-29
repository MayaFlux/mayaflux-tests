#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Transitive/Memory/SnapshotMap.hpp"

#include <random>

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace {

    /** @brief Sends every key to one cell, so all of them collide. */
    struct SameHash {
        size_t operator()(int) const { return 0; }
    };

    template <typename Map>
    std::map<int, int> contents(const Map& map)
    {
        std::map<int, int> all;
        map.for_each([&all](int key, int value) { all.emplace(key, value); });
        return all;
    }

}

template <typename Map>
class SnapshotMapTest : public ::testing::Test {
protected:
    Map map;
};

using Maps = ::testing::Types<
    Memory::SnapshotMap<int, int>,
    Memory::SnapshotMap<int, int, 2>,
    Memory::SnapshotMap<int, int, 256, SameHash>>;
TYPED_TEST_SUITE(SnapshotMapTest, Maps);

TYPED_TEST(SnapshotMapTest, AnEmptyMapHasNothingToFindTakeOrVisit)
{
    EXPECT_FALSE(this->map.find(1));
    EXPECT_FALSE(this->map.take(1));
    EXPECT_TRUE(contents(this->map).empty());
    this->map.drain([](int, int) { FAIL(); });
}

TYPED_TEST(SnapshotMapTest, PutReturnsWhatItReplaced)
{
    EXPECT_FALSE(this->map.put(7, 1));
    EXPECT_EQ(this->map.put(7, 2), 1);
    EXPECT_EQ(this->map.find(7), 2);
    EXPECT_EQ(contents(this->map).size(), 1U);
}

TYPED_TEST(SnapshotMapTest, BehavesAsAMapOverManyRandomChanges)
{
    std::mt19937 random(11);
    std::map<int, int> expected;
    for (int i = 0; i < 4000; ++i) {
        const int key = static_cast<int>(random() % 200) - 100;
        if (random() % 2) {
            const auto had = expected.find(key);
            const auto before = had == expected.end() ? std::nullopt : std::optional(had->second);
            ASSERT_EQ(this->map.put(key, i), before);
            expected[key] = i;
        } else {
            const auto had = expected.find(key);
            const auto before = had == expected.end() ? std::nullopt : std::optional(had->second);
            ASSERT_EQ(this->map.take(key), before);
            expected.erase(key);
        }
    }
    EXPECT_EQ(contents(this->map), expected);

    std::map<int, int> drained;
    this->map.drain([&drained](int key, int value) { drained.emplace(key, value); });
    EXPECT_EQ(drained, expected);
    EXPECT_TRUE(contents(this->map).empty());
}

TYPED_TEST(SnapshotMapTest, TakeWithAConditionLeavesWhatItRefuses)
{
    this->map.put(1, 10);
    EXPECT_FALSE(this->map.take(1, [](int value) { return value == 11; }));
    EXPECT_EQ(this->map.find(1), 10);
    EXPECT_EQ(this->map.take(1, [](int value) { return value == 10; }), 10);
    EXPECT_FALSE(this->map.take(1, [](int) { return true; }));
}

TYPED_TEST(SnapshotMapTest, TheMapMayBeChangedWhileItIsVisitedOrDrained)
{
    for (int i = 0; i < 50; ++i) {
        this->map.put(i, i);
    }
    this->map.for_each([this](int key, int) { this->map.take(key); });
    EXPECT_TRUE(contents(this->map).empty());

    this->map.put(1, 1);
    this->map.drain([this](int key, int value) { this->map.put(key, value + 1); });
    EXPECT_EQ(this->map.find(1), 2);
}

TYPED_TEST(SnapshotMapTest, OneOfManyThreadsGetsEachValue)
{
    constexpr int KEYS = 300;
    constexpr int THREADS = 4;
    for (int i = 0; i < KEYS; ++i) {
        this->map.put(i, i);
    }
    std::vector<std::atomic<int>> taken(KEYS);
    {
        std::vector<std::jthread> threads;
        for (int t = 0; t < THREADS; ++t) {
            threads.emplace_back([&] {
                for (int i = 0; i < KEYS; ++i) {
                    if (const auto value = this->map.take(i)) {
                        taken[static_cast<size_t>(*value)].fetch_add(1);
                    }
                }
            });
        }
    }
    EXPECT_TRUE(std::ranges::all_of(taken, [](const auto& count) { return count.load() == 1; }));
}

TYPED_TEST(SnapshotMapTest, EveryValuePutIsReplacedTakenOrStillThereOnce)
{
    constexpr int THREADS = 4;
    constexpr int ROUNDS = 1500;
    std::atomic<int64_t> in { 0 };
    std::atomic<int64_t> out { 0 };
    {
        std::vector<std::jthread> threads;
        for (int t = 0; t < THREADS; ++t) {
            threads.emplace_back([&, t] {
                std::mt19937 random(static_cast<unsigned>(t));
                for (int i = 1; i <= ROUNDS; ++i) {
                    const int key = static_cast<int>(random() % 40);
                    in += i;
                    out += this->map.put(key, i).value_or(0);
                    out += this->map.take(static_cast<int>(random() % 40)).value_or(0);
                    (void)this->map.find(key);
                }
            });
        }
    }
    this->map.drain([&out](int, int value) { out += value; });
    EXPECT_EQ(in.load(), out.load());
}

TEST(SnapshotMapKeysTest, StringsAndPointersSpreadAndAreFound)
{
    Memory::SnapshotMap<std::string, int> named;
    Memory::SnapshotMap<const int*, int> pointed;
    const std::vector<int> values(1000);
    for (int i = 0; i < 1000; ++i) {
        named.put("name_" + std::to_string(i), i);
        pointed.put(&values[static_cast<size_t>(i)], i);
    }
    for (int i = 0; i < 1000; ++i) {
        ASSERT_EQ(named.find("name_" + std::to_string(i)), i);
        ASSERT_EQ(pointed.find(&values[static_cast<size_t>(i)]), i);
    }
}

TEST(SnapshotMapKeysTest, WhatItHoldsIsReleasedWhenTakenDrainedOrDestroyed)
{
    const auto token = std::make_shared<int>(0);
    {
        Memory::SnapshotMap<int, std::shared_ptr<int>> map;
        for (int i = 0; i < 30; ++i) {
            map.put(i, token);
        }
        for (int i = 0; i < 10; ++i) {
            map.take(i);
        }
        EXPECT_EQ(token.use_count(), 21);
        map.drain([](int, const auto&) { });
        EXPECT_EQ(token.use_count(), 1);
        map.put(1, token);
    }
    EXPECT_EQ(token.use_count(), 1);
}

} // namespace MayaFlux::Test
