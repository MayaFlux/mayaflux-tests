#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Transitive/Memory/Persist.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    struct Holder {
        std::shared_ptr<int> held;
    };

    struct StoresWhenDestroyed {
        std::shared_ptr<int> late;

        explicit StoresWhenDestroyed(std::shared_ptr<int> value)
            : late(std::move(value))
        {
        }

        StoresWhenDestroyed(const StoresWhenDestroyed&) = delete;
        StoresWhenDestroyed& operator=(const StoresWhenDestroyed&) = delete;

        ~StoresWhenDestroyed() { MayaFlux::store(late); }
    };

    struct ThrowsOnConstruction {
        ThrowsOnConstruction() { throw std::runtime_error("refused"); }
    };

    struct alignas(64) OverAligned {
        double value {};
    };

    /**
     * @brief Run @p work on several threads released together.
     */
    template <typename Work>
    void race(size_t thread_count, Work work)
    {
        std::atomic<bool> open { false };
        std::vector<std::thread> threads;
        for (size_t t = 0; t < thread_count; ++t) {
            threads.emplace_back([&open, &work, t] {
                while (!open.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                work(t);
            });
        }
        open.store(true, std::memory_order_release);
        for (auto& thread : threads) {
            thread.join();
        }
    }

    class PersistentStoreTest : public ::testing::Test {
    protected:
        void SetUp() override { MayaFlux::internal::cleanup_persistent_store(); }
        void TearDown() override { MayaFlux::internal::cleanup_persistent_store(); }
    };

} // namespace

TEST_F(PersistentStoreTest, EveryStoreCallHoldsItsOwnReference)
{
    auto object = std::make_shared<int>(3);

    MayaFlux::store(object);
    MayaFlux::store(object);
    EXPECT_EQ(object.use_count(), 3);

    MayaFlux::internal::cleanup_persistent_store();
    EXPECT_EQ(object.use_count(), 1);
}

TEST_F(PersistentStoreTest, TheStoreStaysUsableAfterRepeatedCleanup)
{
    MayaFlux::internal::cleanup_persistent_store();
    MayaFlux::internal::cleanup_persistent_store();

    auto object = std::make_shared<int>(4);
    MayaFlux::store(object);
    EXPECT_EQ(object.use_count(), 2);

    MayaFlux::internal::cleanup_persistent_store();
    EXPECT_EQ(object.use_count(), 1);
}

TEST_F(PersistentStoreTest, AStoredValueIsDestroyedByCleanup)
{
    auto token = std::make_shared<int>(5);

    MayaFlux::store(Holder { token });
    EXPECT_EQ(token.use_count(), 2);

    MayaFlux::internal::cleanup_persistent_store();
    EXPECT_EQ(token.use_count(), 1);
}

TEST_F(PersistentStoreTest, WhatADestructorStoresDuringCleanupIsReleasedToo)
{
    auto late = std::make_shared<int>(6);
    for (int i = 0; i < 64; ++i) {
        MayaFlux::store(std::make_shared<StoresWhenDestroyed>(late));
    }

    MayaFlux::internal::cleanup_persistent_store();

    EXPECT_EQ(late.use_count(), 1);
}

TEST_F(PersistentStoreTest, AnExposedObjectOutlivesTheStore)
{
    MayaFlux::internal::enable_live_exposure();
    std::weak_ptr<int> watched = MayaFlux::store("persist_test/outlives", std::make_shared<int>(7));

    MayaFlux::internal::cleanup_persistent_store();

    ASSERT_FALSE(watched.expired());
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_test/outlives").get(), watched.lock().get());
}

TEST(LiveArenaTest, ATakenKeyKeepsItsFirstObject)
{
    auto first = std::make_shared<int>(1);
    auto second = std::make_shared<int>(2);

    ASSERT_TRUE(MayaFlux::expose_live("persist_test/taken", first));
    EXPECT_FALSE(MayaFlux::expose_live("persist_test/taken", second));

    EXPECT_EQ(MayaFlux::live_cast<int>("persist_test/taken").get(), first.get());
    EXPECT_EQ(second.use_count(), 1);
}

TEST(LiveArenaTest, AnUnknownKeyCastsToNothing)
{
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_test/never_exposed"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<int>(""), nullptr);
}

TEST(LiveArenaTest, APrefixDrawsOneSequenceAndSkipsTakenKeys)
{
    auto claimed = std::make_shared<int>(1);
    auto first = std::make_shared<int>(2);
    auto second = std::make_shared<int>(3);

    ASSERT_TRUE(MayaFlux::expose_live("persist_test_seq_1", claimed));
    ASSERT_TRUE(MayaFlux::expose_live_indexed("persist_test_seq", first));
    ASSERT_TRUE(MayaFlux::expose_live_indexed("persist_test_seq", second));

    EXPECT_EQ(MayaFlux::live_cast<int>("persist_test_seq_0").get(), first.get());
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_test_seq_2").get(), second.get());
}

TEST_F(PersistentStoreTest, ASlicedKeyIsExactlyTheSlice)
{
    MayaFlux::internal::enable_live_exposure();
    const std::string_view whole = "persist_slice_tail";
    MayaFlux::store(whole.substr(0, 13), std::make_shared<int>(1));

    EXPECT_NE(MayaFlux::live_cast<int>("persist_slice"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_slice_tail"), nullptr);
}

TEST_F(PersistentStoreTest, AKeyViewWithNoTerminatorIsNotOverrun)
{
    MayaFlux::internal::enable_live_exposure();
    const std::array<char, 3> raw { 'p', 't', 'u' };
    MayaFlux::store(std::string_view(raw.data(), raw.size()), std::make_shared<int>(2));

    EXPECT_NE(MayaFlux::live_cast<int>("ptu"), nullptr);
}

TEST_F(PersistentStoreTest, AKeyWithANullCharacterDoesNotClaimItsPrefix)
{
    MayaFlux::internal::enable_live_exposure();
    auto object = std::make_shared<int>(3);
    MayaFlux::store(std::string_view("persist_nul\0rest", 16), object);

    EXPECT_EQ(MayaFlux::live_cast<int>("persist_nul"), nullptr);
    EXPECT_EQ(object.use_count(), 2);
}

TEST_F(PersistentStoreTest, AnEmptyViewKeyRetainsTheObjectButNamesNothing)
{
    MayaFlux::internal::enable_live_exposure();
    auto object = std::make_shared<int>(4);

    const auto claimed = MayaFlux::internal::live_arena_count();
    MayaFlux::store(std::string_view {}, object);

    EXPECT_EQ(object.use_count(), 2);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), claimed);
}

TEST_F(PersistentStoreTest, ConcurrentStoresAreAllReleased)
{
    auto object = std::make_shared<int>(5);

    race(8, [&object](size_t) {
        for (int i = 0; i < 500; ++i) {
            MayaFlux::store(object);
        }
    });
    EXPECT_EQ(object.use_count(), 4001);

    MayaFlux::internal::cleanup_persistent_store();
    EXPECT_EQ(object.use_count(), 1);
}

TEST(LiveArenaTest, TheLongestKeyWorksAndALongerOneTakesNoSlot)
{
    const std::string longest(MayaFlux::internal::LIVE_ARENA_KEY_MAX - 1, 'k');
    const std::string too_long = longest + 'k';
    auto object = std::make_shared<int>(1);

    ASSERT_TRUE(MayaFlux::expose_live(longest.c_str(), object));
    EXPECT_EQ(MayaFlux::live_cast<int>(longest.c_str()).get(), object.get());

    const auto claimed = MayaFlux::internal::live_arena_count();
    EXPECT_FALSE(MayaFlux::expose_live(too_long.c_str(), object));
    EXPECT_EQ(MayaFlux::live_cast<int>(too_long.c_str()), nullptr);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), claimed);
}

TEST(LiveArenaTest, ANullKeyOrEmptyObjectIsRefusedAndLeavesTheKeyFree)
{
    auto object = std::make_shared<int>(1);
    const char* no_key = nullptr;

    EXPECT_FALSE(MayaFlux::expose_live(no_key, object));
    EXPECT_EQ(MayaFlux::live_cast<int>(no_key), nullptr);
    EXPECT_FALSE(MayaFlux::expose_live("persist_test/empty", std::shared_ptr<int> {}));
    EXPECT_FALSE(MayaFlux::expose_live_indexed("persist_empty_seq", std::shared_ptr<int> {}));
    EXPECT_EQ(MayaFlux::make_live<int>(no_key, 1), nullptr);

    EXPECT_TRUE(MayaFlux::expose_live("persist_test/empty", object));
}

TEST(LiveArenaTest, RefusedDuplicatesTakeNoSlot)
{
    auto object = std::make_shared<int>(1);
    ASSERT_TRUE(MayaFlux::expose_live("persist_test/repeat", object));
    const auto claimed = MayaFlux::internal::live_arena_count();

    for (int i = 0; i < 1000; ++i) {
        EXPECT_FALSE(MayaFlux::expose_live("persist_test/repeat", object));
    }

    EXPECT_EQ(MayaFlux::internal::live_arena_count(), claimed);
}

TEST(LiveArenaTest, ALongPrefixStillNumbersEachObjectApart)
{
    const std::string prefix(200, 'p');
    auto first = std::make_shared<int>(1);
    auto second = std::make_shared<int>(2);

    ASSERT_TRUE(MayaFlux::expose_live_indexed(prefix, first));
    ASSERT_TRUE(MayaFlux::expose_live_indexed(prefix, second));

    const std::string stem(MayaFlux::internal::LIVE_ARENA_KEY_MAX - 3, 'p');
    EXPECT_EQ(MayaFlux::live_cast<int>((stem + "_0").c_str()).get(), first.get());
    EXPECT_EQ(MayaFlux::live_cast<int>((stem + "_1").c_str()).get(), second.get());
}

TEST(LiveArenaTest, AThrowingConstructorLeavesNothingToCast)
{
    EXPECT_THROW((void)MayaFlux::make_live<ThrowsOnConstruction>("persist_test/throws"), std::runtime_error);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_test/throws"), nullptr);

    EXPECT_NE(MayaFlux::make_live<int>("persist_test/throws", 9), nullptr);
    EXPECT_EQ(*MayaFlux::live_cast<int>("persist_test/throws"), 9);
}

TEST(LiveArenaTest, ArenaObjectsAreAlignedForTheirType)
{
    auto small = MayaFlux::make_live<char>("persist_test/misalign", 'a');
    auto aligned = MayaFlux::make_live<OverAligned>("persist_test/aligned");

    ASSERT_NE(small, nullptr);
    ASSERT_NE(aligned, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(aligned.get()) % alignof(OverAligned), 0U);
}

TEST(LiveArenaTest, AnObjectLargerThanTheArenaIsRefused)
{
    using Huge = std::array<char, MayaFlux::internal::LIVE_ARENA_CAPACITY + 1>;
    const auto claimed = MayaFlux::internal::live_arena_count();

    EXPECT_EQ(MayaFlux::make_live<Huge>("persist_test/huge"), nullptr);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), claimed);
}

TEST(LiveArenaTest, ThreadsRacingForOneKeyGetExactlyOneWinner)
{
    constexpr size_t k_threads = 8;
    for (int round = 0; round < 8; ++round) {
        const std::string key = "persist_race_" + std::to_string(round);
        std::array<std::shared_ptr<int>, k_threads> objects;
        std::array<bool, k_threads> won {};
        for (auto& object : objects) {
            object = std::make_shared<int>(round);
        }

        race(k_threads, [&](size_t t) { won[t] = MayaFlux::expose_live(key.c_str(), objects[t]); });

        ASSERT_EQ(std::count(won.begin(), won.end(), true), 1);
        const size_t winner = std::find(won.begin(), won.end(), true) - won.begin();
        EXPECT_EQ(MayaFlux::live_cast<int>(key.c_str()).get(), objects[winner].get());
    }
}

TEST(LiveArenaTest, ConcurrentDistinctKeysAreAllReachableAndDoNotOverlap)
{
    constexpr size_t k_threads = 8;
    constexpr size_t k_each = 3;
    race(k_threads, [](size_t t) {
        for (size_t i = 0; i < k_each; ++i) {
            const std::string key = "persist_many_" + std::to_string(t * k_each + i);
            (void)MayaFlux::make_live<size_t>(key.c_str(), t * k_each + i);
        }
    });

    for (size_t n = 0; n < k_threads * k_each; ++n) {
        const auto found = MayaFlux::live_cast<size_t>(("persist_many_" + std::to_string(n)).c_str());
        ASSERT_NE(found, nullptr) << n;
        EXPECT_EQ(*found, n);
    }
}

} // namespace MayaFlux::Test
