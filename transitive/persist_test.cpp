#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"
#include "../support/concurrent_support.hpp"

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

TEST_F(PersistentStoreTest, HeldObjectsAreListedInOrderOnceForEachTimeAndListingChangesNothing)
{
    std::vector<std::shared_ptr<void>> stored;
    for (int i = 0; i < 20; ++i) {
        stored.push_back(MayaFlux::store(std::make_shared<int>(i)));
    }
    stored.push_back(stored.front());
    MayaFlux::internal::retain_persistent(stored.front());

    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(MayaFlux::internal::held_objects(), stored);
    }
    EXPECT_EQ(stored.back().use_count(), 4);
}

TEST_F(PersistentStoreTest, OnlyTheGivenObjectsAreReleasedAndTheRestKeepTheirOrder)
{
    std::vector<std::weak_ptr<int>> watched;
    for (int i = 0; i < 6; ++i) {
        watched.push_back(MayaFlux::store(std::make_shared<int>(i)));
    }

    std::vector<std::shared_ptr<void>> leaving { watched[4].lock(), watched[1].lock(), std::make_shared<int>(9), nullptr };
    MayaFlux::internal::release_held(leaving);
    leaving.clear();

    EXPECT_TRUE(watched[1].expired());
    EXPECT_TRUE(watched[4].expired());
    const std::vector<std::shared_ptr<void>> rest { watched[0].lock(), watched[2].lock(), watched[3].lock(), watched[5].lock() };
    EXPECT_EQ(MayaFlux::internal::held_objects(), rest);
}

TEST_F(PersistentStoreTest, AnObjectStoredTwiceAndGivenOnceKeepsItsEarlierReference)
{
    const auto twice = std::make_shared<int>(1);
    const auto between = std::make_shared<int>(2);
    MayaFlux::store(twice);
    MayaFlux::store(between);
    MayaFlux::store(twice);

    MayaFlux::internal::release_held(std::vector<std::shared_ptr<void>> { twice });
    EXPECT_EQ(MayaFlux::internal::held_objects(), (std::vector<std::shared_ptr<void>> { twice, between }));

    MayaFlux::internal::release_held(std::vector<std::shared_ptr<void>> { twice, twice });
    EXPECT_EQ(MayaFlux::internal::held_objects(), (std::vector<std::shared_ptr<void>> { between }));
}

TEST_F(PersistentStoreTest, TheNewestGoesFirstHoweverItIsReleasedOrListedBefore)
{
    for (const bool everything : { false, true }) {
        std::vector<int> gone;
        std::vector<std::shared_ptr<void>> given;
        for (int i = 0; i < 4; ++i) {
            const std::shared_ptr<int> object(new int(i), [&gone](int* value) { gone.push_back(*value); delete value; });
            MayaFlux::store(object);
        }
        (void)MayaFlux::internal::held_objects();
        if (everything) {
            MayaFlux::internal::cleanup_persistent_store();
            EXPECT_EQ(gone, (std::vector<int> { 3, 2, 1, 0 }));
            continue;
        }
        given = MayaFlux::internal::held_objects();
        MayaFlux::internal::release_held(given);
        EXPECT_TRUE(gone.empty()) << "whoever asked still holds them";
        given.clear();
        EXPECT_EQ(gone.size(), 4U);
    }
}

TEST_F(PersistentStoreTest, WhatADestructorStoresWhileItIsReleasedStays)
{
    const auto late = std::make_shared<int>(5);
    MayaFlux::store(std::make_shared<StoresWhenDestroyed>(late));

    MayaFlux::internal::release_held(MayaFlux::internal::held_objects());

    EXPECT_EQ(MayaFlux::internal::held_objects(), (std::vector<std::shared_ptr<void>> { late }));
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

    run_threads_together(8, [&object](size_t) {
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

        run_threads_together(k_threads, [&](size_t t) { won[t] = MayaFlux::expose_live(key.c_str(), objects[t]); });

        ASSERT_EQ(std::count(won.begin(), won.end(), true), 1);
        const size_t winner = std::find(won.begin(), won.end(), true) - won.begin();
        EXPECT_EQ(MayaFlux::live_cast<int>(key.c_str()).get(), objects[winner].get());
    }
}

TEST(LiveArenaTest, ConcurrentDistinctKeysAreAllReachableAndDoNotOverlap)
{
    constexpr size_t k_threads = 8;
    constexpr size_t k_each = 3;
    run_threads_together(k_threads, [](size_t t) {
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

namespace {

    struct Shape {
        virtual ~Shape() = default;
        int sides { 0 };
    };

    struct Square : Shape {
        Square() { sides = 4; }
    };

    struct Declared;

    struct Sighting {
        std::string key;
        const std::type_info* type {};
        MayaFlux::LiveArenaKind kind {};
        uint32_t size {};
    };

    const Sighting* sighting(const std::vector<Sighting>& seen, std::string_view key)
    {
        const auto found = std::ranges::find_if(seen, [key](const Sighting& one) { return one.key == key; });
        return found == seen.end() ? nullptr : &*found;
    }

    size_t position(const std::vector<Sighting>& seen, std::string_view key)
    {
        return static_cast<size_t>(std::ranges::find_if(seen, [key](const Sighting& one) { return one.key == key; }) - seen.begin());
    }

    void note_sighting(void* user, const MayaFlux::LiveArenaView& entry)
    {
        static_cast<std::vector<Sighting>*>(user)->push_back(
            { std::string(entry.key), entry.type, entry.kind, entry.size });
    }

    void note_lookup(void* user, const MayaFlux::LiveArenaView& entry)
    {
        *static_cast<bool*>(user) = MayaFlux::live_cast_impl(std::string(entry.key).c_str(), *entry.type) != nullptr;
    }

    void throwing_observer(void*, const MayaFlux::LiveArenaView&)
    {
        throw std::runtime_error("refused");
    }

    void count_prefixed(void* user, const MayaFlux::LiveArenaView& entry)
    {
        if (entry.key.starts_with("persist_obs_")) {
            static_cast<std::atomic<size_t>*>(user)->fetch_add(1);
        }
    }

    struct Echo {
        std::shared_ptr<int> held = std::make_shared<int>(0);
        size_t calls {};
    };

    void expose_echo(void* user, const MayaFlux::LiveArenaView& entry)
    {
        auto* echo = static_cast<Echo*>(user);
        ++echo->calls;
        if (entry.key == "persist_obs/trigger") {
            (void)MayaFlux::expose_live("persist_obs/echo", echo->held);
        }
    }

} // namespace

TEST(LiveArenaTest, ACastToAnotherTypeThanWasExposedFindsNothing)
{
    auto object = std::make_shared<int>(1);
    ASSERT_TRUE(MayaFlux::expose_live("persist_type/int", object));

    EXPECT_EQ(MayaFlux::live_cast<int>("persist_type/int").get(), object.get());
    EXPECT_EQ(MayaFlux::live_cast<unsigned>("persist_type/int"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<long>("persist_type/int"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<float>("persist_type/int"), nullptr);
}

TEST(LiveArenaTest, ABaseAndADerivedClassAreNotInterchangeable)
{
    auto square = std::make_shared<Square>();
    std::shared_ptr<Shape> as_shape = std::make_shared<Square>();
    ASSERT_TRUE(MayaFlux::expose_live("persist_type/square", square));
    ASSERT_TRUE(MayaFlux::expose_live("persist_type/shape", as_shape));

    EXPECT_EQ(MayaFlux::live_cast<Square>("persist_type/square").get(), square.get());
    EXPECT_EQ(MayaFlux::live_cast<Shape>("persist_type/square"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<Shape>("persist_type/shape").get(), as_shape.get());
    EXPECT_EQ(MayaFlux::live_cast<Square>("persist_type/shape"), nullptr);
}

TEST(LiveArenaTest, ATypeThatIsOnlyDeclaredCanBeExposedAndCast)
{
    int storage = 5;
    const std::shared_ptr<Declared> opaque(reinterpret_cast<Declared*>(&storage), [](Declared*) { });
    ASSERT_TRUE(MayaFlux::expose_live("persist_type/declared", opaque));
    ASSERT_TRUE(MayaFlux::expose_live_indexed("persist_type_declared_seq", opaque));

    EXPECT_EQ(MayaFlux::live_cast<Declared>("persist_type/declared").get(), opaque.get());
    EXPECT_EQ(MayaFlux::live_cast<Declared>("persist_type_declared_seq_0").get(), opaque.get());
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_type/declared"), nullptr);
}

TEST(LiveArenaTest, AConstQualifierDoesNotMakeAnotherType)
{
    auto kept = std::make_shared<Square>();
    ASSERT_TRUE(MayaFlux::expose_live("persist_type/const", kept));

    EXPECT_EQ(MayaFlux::live_cast<const Square>("persist_type/const").get(), kept.get());
    EXPECT_EQ(MayaFlux::live_cast<const Shape>("persist_type/const"), nullptr);
}

TEST(LiveArenaTest, ArenaAndBorrowedEntriesAreCheckedToo)
{
    int local = 3;
    ASSERT_NE(MayaFlux::make_live<double>("persist_type/made", 2.5), nullptr);
    ASSERT_TRUE(MayaFlux::expose_live("persist_type/borrowed", &local));

    EXPECT_NE(MayaFlux::live_cast<double>("persist_type/made"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<float>("persist_type/made"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_type/borrowed").get(), &local);
    EXPECT_EQ(MayaFlux::live_cast<long>("persist_type/borrowed"), nullptr);
}

TEST(LiveArenaTest, AnIndexedEntryIsCheckedAgainstItsType)
{
    auto object = std::make_shared<Square>();
    ASSERT_TRUE(MayaFlux::expose_live_indexed("persist_type_seq", object));

    EXPECT_EQ(MayaFlux::live_cast<Square>("persist_type_seq_0").get(), object.get());
    EXPECT_EQ(MayaFlux::live_cast<Shape>("persist_type_seq_0"), nullptr);
}

TEST(LiveArenaTest, EnumerationListsEachLiveEntryWithItsTypeKindAndSize)
{
    auto shared = std::make_shared<Square>();
    char letter = 'x';
    ASSERT_NE(MayaFlux::make_live<int>("persist_enum/made", 4), nullptr);
    ASSERT_TRUE(MayaFlux::expose_live("persist_enum/shared", shared));
    ASSERT_TRUE(MayaFlux::expose_live("persist_enum/borrowed", &letter));
    EXPECT_FALSE(MayaFlux::expose_live("persist_enum/shared", shared));
    EXPECT_THROW((void)MayaFlux::make_live<ThrowsOnConstruction>("persist_enum/throws"), std::runtime_error);

    std::vector<Sighting> seen;
    MayaFlux::live_arena_for_each(note_sighting, &seen);

    const auto made = sighting(seen, "persist_enum/made");
    const auto kept = sighting(seen, "persist_enum/shared");
    const auto borrowed = sighting(seen, "persist_enum/borrowed");
    ASSERT_NE(made, nullptr);
    ASSERT_NE(kept, nullptr);
    ASSERT_NE(borrowed, nullptr);

    EXPECT_TRUE(*made->type == typeid(int*));
    EXPECT_EQ(made->kind, MayaFlux::LiveArenaKind::Arena);
    EXPECT_EQ(made->size, sizeof(int));
    EXPECT_TRUE(*kept->type == typeid(Square*));
    EXPECT_EQ(kept->kind, MayaFlux::LiveArenaKind::Shared);
    EXPECT_EQ(kept->size, 0U);
    EXPECT_TRUE(*borrowed->type == typeid(char*));
    EXPECT_EQ(borrowed->kind, MayaFlux::LiveArenaKind::Borrowed);

    EXPECT_EQ(std::ranges::count_if(seen, [](const Sighting& one) { return one.key == "persist_enum/shared"; }), 1);
    EXPECT_EQ(sighting(seen, "persist_enum/throws"), nullptr);
    EXPECT_LT(position(seen, "persist_enum/made"), position(seen, "persist_enum/shared"));
    EXPECT_LT(position(seen, "persist_enum/shared"), position(seen, "persist_enum/borrowed"));
}

TEST(LiveArenaTest, ANullCallbackIsRefusedAndAnUnknownIdIgnored)
{
    EXPECT_NO_THROW(MayaFlux::live_arena_for_each(nullptr, nullptr));
    EXPECT_EQ(MayaFlux::live_arena_observe(nullptr, nullptr), 0U);

    EXPECT_NO_THROW(MayaFlux::live_arena_unobserve(0));
    EXPECT_NO_THROW(MayaFlux::live_arena_unobserve(~uint64_t {}));

    std::vector<Sighting> seen;
    const auto first = MayaFlux::live_arena_observe(note_sighting, &seen);
    const auto second = MayaFlux::live_arena_observe(note_sighting, &seen);
    EXPECT_NE(first, 0U);
    EXPECT_NE(second, 0U);
    EXPECT_NE(first, second);
    MayaFlux::live_arena_unobserve(first);
    MayaFlux::live_arena_unobserve(second);
}

TEST(LiveArenaTest, AnObserverIsToldOnceOfEachEntryMadeWhileItIsRegistered)
{
    std::vector<Sighting> seen;
    auto object = std::make_shared<Square>();
    ASSERT_TRUE(MayaFlux::expose_live("persist_obs/before", object));

    const auto id = MayaFlux::live_arena_observe(note_sighting, &seen);
    ASSERT_NE(id, 0U);

    ASSERT_TRUE(MayaFlux::expose_live("persist_obs/first", object));
    EXPECT_FALSE(MayaFlux::expose_live("persist_obs/first", object));
    ASSERT_NE(MayaFlux::make_live<int>("persist_obs/second", 7), nullptr);
    EXPECT_THROW((void)MayaFlux::make_live<ThrowsOnConstruction>("persist_obs/throws"), std::runtime_error);
    EXPECT_FALSE(MayaFlux::expose_live("", object));

    MayaFlux::live_arena_unobserve(id);
    ASSERT_TRUE(MayaFlux::expose_live("persist_obs/after", object));

    ASSERT_EQ(seen.size(), 2U);
    EXPECT_EQ(seen[0].key, "persist_obs/first");
    EXPECT_TRUE(*seen[0].type == typeid(Square*));
    EXPECT_EQ(seen[0].kind, MayaFlux::LiveArenaKind::Shared);
    EXPECT_EQ(seen[1].key, "persist_obs/second");
    EXPECT_EQ(seen[1].kind, MayaFlux::LiveArenaKind::Arena);
    EXPECT_EQ(seen[1].size, sizeof(int));
}

TEST(LiveArenaTest, AnObserverCanAlreadyLookTheNewEntryUp)
{
    bool found = false;
    const auto id = MayaFlux::live_arena_observe(note_lookup, &found);

    ASSERT_NE(MayaFlux::make_live<int>("persist_obs/lookup", 1), nullptr);

    MayaFlux::live_arena_unobserve(id);
    EXPECT_TRUE(found);
}

TEST(LiveArenaTest, AnObserverThatThrowsStopsNeitherTheOthersNorTheExposure)
{
    std::vector<Sighting> seen;
    auto object = std::make_shared<Square>();
    const auto thrower = MayaFlux::live_arena_observe(throwing_observer, nullptr);
    const auto counter = MayaFlux::live_arena_observe(note_sighting, &seen);

    EXPECT_TRUE(MayaFlux::expose_live("persist_obs/throwing", object));

    MayaFlux::live_arena_unobserve(thrower);
    MayaFlux::live_arena_unobserve(counter);
    EXPECT_EQ(seen.size(), 1U);
    EXPECT_EQ(MayaFlux::live_cast<Square>("persist_obs/throwing").get(), object.get());
}

TEST(LiveArenaTest, AnObserverMayExposeAndIsToldOfWhatItExposes)
{
    Echo echo;
    const auto id = MayaFlux::live_arena_observe(expose_echo, &echo);

    ASSERT_NE(MayaFlux::make_live<int>("persist_obs/trigger", 1), nullptr);

    MayaFlux::live_arena_unobserve(id);
    EXPECT_EQ(echo.calls, 2U);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_obs/echo").get(), echo.held.get());
}

TEST(LiveArenaTest, ConcurrentExposuresAreEachReportedOnce)
{
    constexpr size_t k_threads = 8;
    constexpr size_t k_each = 5;
    std::atomic<size_t> reported {};
    const auto id = MayaFlux::live_arena_observe(count_prefixed, &reported);

    run_threads_together(k_threads, [](size_t t) {
        for (size_t i = 0; i < k_each; ++i) {
            const std::string key = "persist_obs_race_" + std::to_string(t * k_each + i);
            (void)MayaFlux::make_live<size_t>(key.c_str(), i);
        }
    });

    MayaFlux::live_arena_unobserve(id);
    EXPECT_EQ(reported.load(), k_threads * k_each);
}

TEST(LiveArenaTest, ObserversComingAndGoingDuringExposuresLeaveNoneBehind)
{
    std::atomic<size_t> ignored {};
    run_threads_together(4, [&ignored](size_t t) {
        if (t == 0) {
            for (int i = 0; i < 200; ++i) {
                MayaFlux::live_arena_unobserve(MayaFlux::live_arena_observe(count_prefixed, &ignored));
            }
            return;
        }
        for (size_t i = 0; i < 5; ++i) {
            const std::string key = "persist_obs_churn_" + std::to_string(t) + "_" + std::to_string(i);
            (void)MayaFlux::make_live<size_t>(key.c_str(), i);
        }
    });

    std::atomic<size_t> reported {};
    const auto id = MayaFlux::live_arena_observe(count_prefixed, &reported);
    ASSERT_NE(MayaFlux::make_live<int>("persist_obs_churn_last", 1), nullptr);
    MayaFlux::live_arena_unobserve(id);

    EXPECT_EQ(reported.load(), 1U);
}

namespace {

    struct Tally {
        std::atomic<int>* alive;

        explicit Tally(std::atomic<int>& count)
            : alive(&count)
        {
            alive->fetch_add(1);
        }

        Tally(const Tally&) = delete;
        Tally& operator=(const Tally&) = delete;

        ~Tally() { alive->fetch_sub(1); }
    };

    struct Ordered {
        int id;
        std::vector<int>* log;

        Ordered(int number, std::vector<int>& record)
            : id(number)
            , log(&record)
        {
        }

        ~Ordered() { log->push_back(id); }
    };

    struct Greedy {
        bool* refused;
        bool* neighbour_found;

        Greedy(bool& was_refused, bool& found)
            : refused(&was_refused)
            , neighbour_found(&found)
        {
        }

        ~Greedy()
        {
            *refused = !MayaFlux::expose_live("persist_gen/late", std::make_shared<int>(1));
            *neighbour_found = MayaFlux::live_cast<int>("persist_gen/neighbour") != nullptr;
        }
    };

    uint32_t arena_bump()
    {
        return std::atomic_ref(MayaFlux::internal::g_live_arena_bump).load();
    }

} // namespace

TEST(LiveArenaGenerationTest, RetiringRemovesWhatItMadeAndOnlyThat)
{
    std::atomic<int> alive {};
    auto outside = std::make_shared<int>(1);
    auto shared = std::make_shared<int>(2);
    int local = 3;
    ASSERT_TRUE(MayaFlux::expose_live("persist_gen/outside", outside));

    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_TRUE(MayaFlux::expose_live("persist_gen/shared", shared));
    ASSERT_TRUE(MayaFlux::expose_live("persist_gen/borrowed", &local));
    ASSERT_NE(MayaFlux::make_live<Tally>("persist_gen/made", alive), nullptr);
    EXPECT_EQ(alive.load(), 1);
    EXPECT_EQ(shared.use_count(), 2);

    MayaFlux::live_arena_retire(generation);

    EXPECT_EQ(MayaFlux::live_cast<int>("persist_gen/shared"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_gen/borrowed"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<Tally>("persist_gen/made"), nullptr);
    EXPECT_EQ(alive.load(), 0);
    EXPECT_EQ(shared.use_count(), 1);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_gen/outside").get(), outside.get());
}

TEST(LiveArenaGenerationTest, DestructorsRunNewestFirst)
{
    std::vector<int> log;
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    for (int i = 1; i <= 4; ++i) {
        ASSERT_NE(MayaFlux::make_live<Ordered>(("persist_gen/order_" + std::to_string(i)).c_str(), i, log), nullptr);
    }

    MayaFlux::live_arena_retire(generation);

    EXPECT_EQ(log, (std::vector<int> { 4, 3, 2, 1 }));
}

TEST(LiveArenaGenerationTest, RetiringGivesBackSlotsBytesAndKeysTogether)
{
    std::atomic<int> alive {};
    const auto slots = MayaFlux::internal::live_arena_count();
    const auto bytes = arena_bump();

    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_NE(MayaFlux::make_live<Tally>("persist_gen/reuse_a", alive), nullptr);
    ASSERT_TRUE(MayaFlux::expose_live("persist_gen/reuse_b", std::make_shared<int>(1)));
    EXPECT_FALSE(MayaFlux::expose_live("persist_gen/reuse_b", std::make_shared<int>(2)));
    EXPECT_GT(MayaFlux::internal::live_arena_count(), slots);

    MayaFlux::live_arena_retire(generation);

    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);
    EXPECT_EQ(arena_bump(), bytes);

    auto again = std::make_shared<int>(3);
    EXPECT_TRUE(MayaFlux::expose_live("persist_gen/reuse_b", again));
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_gen/reuse_b").get(), again.get());
    EXPECT_NE(MayaFlux::make_live<Tally>("persist_gen/reuse_a", alive), nullptr);
    EXPECT_EQ(alive.load(), 1);
}

TEST(LiveArenaGenerationTest, AFullDirectoryAndAFullRegionAreEmptiedByRetiring)
{
    const auto slots = MayaFlux::internal::live_arena_count();
    const auto bytes = arena_bump();
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);

    size_t exposed = 0;
    while (MayaFlux::expose_live_indexed("persist_gen_fill", std::make_shared<int>(1))) {
        ++exposed;
    }
    EXPECT_GT(exposed, 0U);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), MayaFlux::internal::LIVE_ARENA_MAX_ENTRIES);
    EXPECT_FALSE(MayaFlux::expose_live("persist_gen/one_more", std::make_shared<int>(1)));

    MayaFlux::live_arena_retire(generation);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);

    using Block = std::array<char, 1024 * 1024>;
    const auto second = MayaFlux::live_arena_begin();
    ASSERT_NE(second, 0U);
    size_t blocks = 0;
    while (MayaFlux::make_live<Block>(("persist_gen/block_" + std::to_string(blocks)).c_str()) != nullptr) {
        ++blocks;
    }
    EXPECT_GT(blocks, 0U);
    EXPECT_EQ(MayaFlux::make_live<Block>("persist_gen/block_last"), nullptr);

    MayaFlux::live_arena_retire(second);
    EXPECT_EQ(arena_bump(), bytes);

    const auto third = MayaFlux::live_arena_begin();
    ASSERT_NE(third, 0U);
    EXPECT_NE(MayaFlux::make_live<Block>("persist_gen/block_again"), nullptr);
    MayaFlux::live_arena_retire(third);
    EXPECT_EQ(arena_bump(), bytes);
}

TEST(LiveArenaGenerationTest, AnEarlierGenerationOutlivesALaterOne)
{
    const auto first = MayaFlux::live_arena_begin();
    ASSERT_NE(first, 0U);
    auto kept = std::make_shared<int>(1);
    ASSERT_TRUE(MayaFlux::expose_live("persist_gen/first", kept));

    const auto second = MayaFlux::live_arena_begin();
    ASSERT_NE(second, 0U);
    ASSERT_NE(second, first);
    ASSERT_TRUE(MayaFlux::expose_live("persist_gen/second", std::make_shared<int>(2)));

    MayaFlux::live_arena_retire(second);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_gen/second"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_gen/first").get(), kept.get());

    MayaFlux::live_arena_retire(first);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_gen/first"), nullptr);
    EXPECT_EQ(kept.use_count(), 1);
}

TEST(LiveArenaGenerationTest, RetiringAGenerationRetiresTheOnesOpenedAfterIt)
{
    const auto first = MayaFlux::live_arena_begin();
    const auto second = MayaFlux::live_arena_begin();
    ASSERT_NE(first, 0U);
    ASSERT_NE(second, 0U);
    ASSERT_TRUE(MayaFlux::expose_live("persist_gen/nested", std::make_shared<int>(1)));

    MayaFlux::live_arena_retire(first);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_gen/nested"), nullptr);

    const auto slots = MayaFlux::internal::live_arena_count();
    MayaFlux::live_arena_retire(second);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);
}

TEST(LiveArenaGenerationTest, AnUnknownOrAlreadyRetiredGenerationDoesNothing)
{
    auto outside = std::make_shared<int>(1);
    ASSERT_TRUE(MayaFlux::expose_live("persist_gen/untouched", outside));
    const auto slots = MayaFlux::internal::live_arena_count();

    MayaFlux::live_arena_retire(0);
    MayaFlux::live_arena_retire(~uint32_t {});

    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    MayaFlux::live_arena_retire(generation);
    MayaFlux::live_arena_retire(generation);

    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_gen/untouched").get(), outside.get());
}

TEST(LiveArenaGenerationTest, AnEmptyGenerationRetiresToNothing)
{
    const auto slots = MayaFlux::internal::live_arena_count();
    const auto bytes = arena_bump();
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);

    MayaFlux::live_arena_retire(generation);

    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);
    EXPECT_EQ(arena_bump(), bytes);
}

TEST(LiveArenaGenerationTest, OnlySixteenGenerationsOpenAtOnce)
{
    std::vector<uint32_t> open;
    for (size_t i = 0; i < MayaFlux::internal::LIVE_ARENA_MAX_GENERATIONS + 4; ++i) {
        const auto generation = MayaFlux::live_arena_begin();
        if (generation == 0) {
            break;
        }
        open.push_back(generation);
    }

    EXPECT_LE(open.size(), MayaFlux::internal::LIVE_ARENA_MAX_GENERATIONS);
    EXPECT_EQ(MayaFlux::live_arena_begin(), 0U);

    ASSERT_FALSE(open.empty());
    MayaFlux::live_arena_retire(open.front());
    const auto again = MayaFlux::live_arena_begin();
    EXPECT_NE(again, 0U);
    MayaFlux::live_arena_retire(again);
}

TEST(LiveArenaGenerationTest, ADestructorCannotExposeWhileItsGenerationRetires)
{
    bool refused = false;
    bool neighbour_found = false;
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_TRUE(MayaFlux::expose_live("persist_gen/neighbour", std::make_shared<int>(1)));
    ASSERT_NE(MayaFlux::make_live<Greedy>("persist_gen/greedy", refused, neighbour_found), nullptr);

    MayaFlux::live_arena_retire(generation);

    EXPECT_TRUE(refused);
    EXPECT_TRUE(neighbour_found);
    const auto again = MayaFlux::live_arena_begin();
    ASSERT_NE(again, 0U);
    EXPECT_TRUE(MayaFlux::expose_live("persist_gen/late", std::make_shared<int>(2)));
    MayaFlux::live_arena_retire(again);
}

TEST(LiveArenaGenerationTest, ARetiredEntryIsNoLongerListedOrReported)
{
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_TRUE(MayaFlux::expose_live("persist_gen/listed", std::make_shared<int>(1)));

    std::vector<Sighting> during;
    MayaFlux::live_arena_for_each(note_sighting, &during);
    EXPECT_NE(sighting(during, "persist_gen/listed"), nullptr);

    MayaFlux::live_arena_retire(generation);

    std::vector<Sighting> after;
    MayaFlux::live_arena_for_each(note_sighting, &after);
    EXPECT_EQ(sighting(after, "persist_gen/listed"), nullptr);
}

TEST(LiveArenaGenerationTest, ExposuresRacingOpeningAndRetiringLeaveNoHalfMadeEntry)
{
    const auto slots = MayaFlux::internal::live_arena_count();
    const auto outer = MayaFlux::live_arena_begin();
    ASSERT_NE(outer, 0U);

    std::atomic<bool> stop { false };
    std::atomic<size_t> exposed {};
    std::vector<std::thread> threads;
    for (size_t t = 0; t < 4; ++t) {
        threads.emplace_back([&stop, &exposed, t] {
            for (size_t i = 0; !stop.load(std::memory_order_acquire) && i < 400; ++i) {
                const std::string key = "persist_gen_race_" + std::to_string(t) + "_" + std::to_string(i % 40);
                if (MayaFlux::expose_live(key.c_str(), std::make_shared<int>(1))) {
                    exposed.fetch_add(1);
                }
                std::this_thread::yield();
            }
        });
    }

    while (exposed.load() == 0) {
        std::this_thread::yield();
    }

    for (int cycle = 0; cycle < 60; ++cycle) {
        const auto inner = MayaFlux::live_arena_begin();
        std::this_thread::yield();
        if (inner != 0) {
            MayaFlux::live_arena_retire(inner);
        }
    }
    stop.store(true, std::memory_order_release);
    for (auto& thread : threads) {
        thread.join();
    }

    std::vector<Sighting> seen;
    MayaFlux::live_arena_for_each(note_sighting, &seen);
    for (const auto& one : seen) {
        EXPECT_NE(MayaFlux::live_cast_impl(one.key.c_str()), nullptr) << one.key;
    }

    MayaFlux::live_arena_retire(outer);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);
    EXPECT_GT(exposed.load(), 0U);
}

TEST(LiveArenaRemovalTest, RemovingASharedEntryReleasesItsReferenceAndTouchesNoOther)
{
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    auto removed = std::make_shared<int>(1);
    auto neighbour = std::make_shared<int>(2);
    ASSERT_TRUE(MayaFlux::expose_live("persist_rm/shared", removed));
    ASSERT_TRUE(MayaFlux::expose_live("persist_rm/neighbour", neighbour));
    ASSERT_EQ(removed.use_count(), 2);

    EXPECT_TRUE(MayaFlux::live_arena_remove("persist_rm/shared"));

    EXPECT_EQ(removed.use_count(), 1);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_rm/shared"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_rm/neighbour").get(), neighbour.get());
    std::vector<Sighting> seen;
    MayaFlux::live_arena_for_each(note_sighting, &seen);
    EXPECT_EQ(sighting(seen, "persist_rm/shared"), nullptr);
    EXPECT_NE(sighting(seen, "persist_rm/neighbour"), nullptr);

    MayaFlux::live_arena_retire(generation);
}

TEST(LiveArenaRemovalTest, RemovingABorrowedEntryLeavesTheObjectAlone)
{
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    int local = 7;
    ASSERT_TRUE(MayaFlux::expose_live("persist_rm/borrowed", &local));

    EXPECT_TRUE(MayaFlux::live_arena_remove("persist_rm/borrowed"));

    EXPECT_EQ(MayaFlux::live_cast<int>("persist_rm/borrowed"), nullptr);
    EXPECT_EQ(local, 7);
    MayaFlux::live_arena_retire(generation);
}

TEST(LiveArenaRemovalTest, AnArenaEntryIsDestroyedOnceWhateverRetiresAfterwards)
{
    std::atomic<int> alive {};
    const auto bytes = arena_bump();
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_NE(MayaFlux::make_live<Tally>("persist_rm/made", alive), nullptr);
    const auto used = arena_bump();
    ASSERT_EQ(alive.load(), 1);

    EXPECT_TRUE(MayaFlux::live_arena_remove("persist_rm/made"));
    EXPECT_EQ(alive.load(), 0);
    EXPECT_EQ(MayaFlux::live_cast<Tally>("persist_rm/made"), nullptr);
    EXPECT_EQ(arena_bump(), used);

    MayaFlux::live_arena_retire(generation);
    EXPECT_EQ(alive.load(), 0);
    EXPECT_EQ(arena_bump(), bytes);
}

TEST(LiveArenaRemovalTest, ARemovedEntryIsSkippedWhenItsGenerationRetires)
{
    std::vector<int> log;
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    for (int i = 1; i <= 4; ++i) {
        ASSERT_NE(MayaFlux::make_live<Ordered>(("persist_rm/order_" + std::to_string(i)).c_str(), i, log), nullptr);
    }

    EXPECT_TRUE(MayaFlux::live_arena_remove("persist_rm/order_2"));
    EXPECT_EQ(log, (std::vector<int> { 2 }));

    MayaFlux::live_arena_retire(generation);
    EXPECT_EQ(log, (std::vector<int> { 2, 4, 3, 1 }));
}

TEST(LiveArenaRemovalTest, TheKeyCanBeExposedAgainAtOnceAndBelongsToTheNewObject)
{
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    auto first = std::make_shared<int>(1);
    auto second = std::make_shared<int>(2);
    ASSERT_TRUE(MayaFlux::expose_live("persist_rm/lead", first));
    EXPECT_FALSE(MayaFlux::expose_live("persist_rm/lead", second));

    ASSERT_TRUE(MayaFlux::live_arena_remove("persist_rm/lead"));
    EXPECT_TRUE(MayaFlux::expose_live("persist_rm/lead", second));

    EXPECT_EQ(MayaFlux::live_cast<int>("persist_rm/lead").get(), second.get());
    EXPECT_EQ(first.use_count(), 1);
    EXPECT_EQ(second.use_count(), 2);
    std::vector<Sighting> seen;
    MayaFlux::live_arena_for_each(note_sighting, &seen);
    EXPECT_EQ(std::ranges::count_if(seen, [](const Sighting& one) { return one.key == "persist_rm/lead"; }), 1);

    MayaFlux::live_arena_retire(generation);
    EXPECT_EQ(second.use_count(), 1);
}

TEST(LiveArenaRemovalTest, ARemovedSlotIsOnlyReusedOnceTheDirectoryIsFull)
{
    const auto slots = MayaFlux::internal::live_arena_count();
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);

    for (uint32_t cycle = 1; cycle <= 5; ++cycle) {
        ASSERT_TRUE(MayaFlux::expose_live("persist_rm/edit", std::make_shared<int>(1)));
        ASSERT_TRUE(MayaFlux::live_arena_remove("persist_rm/edit"));
        EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots + cycle);
    }

    MayaFlux::live_arena_retire(generation);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);
}

TEST(LiveArenaRemovalTest, KeysThatNameNothingAreRefusedAndChangeNothing)
{
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    auto kept = std::make_shared<int>(1);
    ASSERT_TRUE(MayaFlux::expose_live("persist_rm/kept", kept));
    const auto slots = MayaFlux::internal::live_arena_count();

    const std::string too_long(MayaFlux::internal::LIVE_ARENA_KEY_MAX, 'k');
    EXPECT_FALSE(MayaFlux::live_arena_remove(nullptr));
    EXPECT_FALSE(MayaFlux::live_arena_remove(""));
    EXPECT_FALSE(MayaFlux::live_arena_remove(too_long.c_str()));
    EXPECT_FALSE(MayaFlux::live_arena_remove("persist_rm/never_exposed"));
    EXPECT_FALSE(MayaFlux::live_arena_remove("persist_rm/kep"));

    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_rm/kept").get(), kept.get());
    EXPECT_EQ(kept.use_count(), 2);

    EXPECT_TRUE(MayaFlux::live_arena_remove("persist_rm/kept"));
    EXPECT_FALSE(MayaFlux::live_arena_remove("persist_rm/kept"));
    MayaFlux::live_arena_retire(generation);
}

TEST(LiveArenaRemovalTest, AnEntryMadeBeforeAnyGenerationCanBeRemoved)
{
    auto outside = std::make_shared<int>(1);
    ASSERT_TRUE(MayaFlux::expose_live("persist_rm/outside", outside));

    EXPECT_TRUE(MayaFlux::live_arena_remove("persist_rm/outside"));

    EXPECT_EQ(MayaFlux::live_cast<int>("persist_rm/outside"), nullptr);
    EXPECT_EQ(outside.use_count(), 1);
    EXPECT_TRUE(MayaFlux::expose_live("persist_rm/outside", outside));
    EXPECT_TRUE(MayaFlux::live_arena_remove("persist_rm/outside"));
}

TEST(LiveArenaRemovalTest, ADestructorCannotExposeWhileItsEntryIsRemoved)
{
    bool refused = false;
    bool neighbour_found = false;
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_TRUE(MayaFlux::expose_live("persist_gen/neighbour", std::make_shared<int>(1)));
    ASSERT_NE(MayaFlux::make_live<Greedy>("persist_rm/greedy", refused, neighbour_found), nullptr);

    EXPECT_TRUE(MayaFlux::live_arena_remove("persist_rm/greedy"));

    EXPECT_TRUE(refused);
    EXPECT_TRUE(neighbour_found);
    EXPECT_TRUE(MayaFlux::expose_live("persist_gen/late", std::make_shared<int>(2)));
    MayaFlux::live_arena_retire(generation);
}

TEST(LiveArenaRemovalTest, ARemovalInsideAnInnerGenerationLeavesTheOuterOneIntact)
{
    const auto slots = MayaFlux::internal::live_arena_count();
    const auto outer = MayaFlux::live_arena_begin();
    ASSERT_NE(outer, 0U);
    auto kept = std::make_shared<int>(1);
    ASSERT_TRUE(MayaFlux::expose_live("persist_rm/outer", kept));
    const auto inner = MayaFlux::live_arena_begin();
    ASSERT_NE(inner, 0U);
    ASSERT_TRUE(MayaFlux::expose_live("persist_rm/inner", std::make_shared<int>(2)));

    EXPECT_TRUE(MayaFlux::live_arena_remove("persist_rm/inner"));
    MayaFlux::live_arena_retire(inner);

    EXPECT_EQ(MayaFlux::live_cast<int>("persist_rm/outer").get(), kept.get());
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_rm/inner"), nullptr);
    MayaFlux::live_arena_retire(outer);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);
}

TEST(LiveArenaRemovalTest, ThreadsRemovingOneKeyRemoveItExactlyOnce)
{
    std::atomic<int> alive {};
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_TRUE(MayaFlux::expose_live("persist_rm/contended", std::make_shared<Tally>(alive)));
    ASSERT_EQ(alive.load(), 1);

    std::atomic<int> removed {};
    run_threads_together(8, [&removed](size_t) {
        if (MayaFlux::live_arena_remove("persist_rm/contended")) {
            removed.fetch_add(1);
        }
    });

    EXPECT_EQ(removed.load(), 1);
    EXPECT_EQ(alive.load(), 0);
    EXPECT_EQ(MayaFlux::live_cast<Tally>("persist_rm/contended"), nullptr);
    MayaFlux::live_arena_retire(generation);
}

TEST(LiveArenaRemovalTest, ExposuresAndRemovalsRacingLeaveNothingHeldAndNothingHalfMade)
{
    constexpr size_t threads = 3;
    constexpr size_t cycles = 16;
    ASSERT_LT(MayaFlux::internal::live_arena_count() + threads * cycles, MayaFlux::internal::LIVE_ARENA_MAX_ENTRIES);

    std::atomic<int> alive {};
    const auto slots = MayaFlux::internal::live_arena_count();
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);

    run_threads_together(threads, [&alive](size_t t) {
        const std::string key = "persist_rm_race_" + std::to_string(t);
        for (size_t i = 0; i < cycles; ++i) {
            while (!MayaFlux::expose_live(key.c_str(), std::make_shared<Tally>(alive))) {
                std::this_thread::yield();
            }
            while (!MayaFlux::live_arena_remove(key.c_str())) {
                std::this_thread::yield();
            }
        }
    });

    EXPECT_EQ(alive.load(), 0);
    std::vector<Sighting> seen;
    MayaFlux::live_arena_for_each(note_sighting, &seen);
    for (size_t t = 0; t < threads; ++t) {
        EXPECT_EQ(sighting(seen, "persist_rm_race_" + std::to_string(t)), nullptr);
    }

    MayaFlux::live_arena_retire(generation);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);
}

namespace {

    size_t fill_directory(std::string_view prefix)
    {
        size_t made = 0;
        while (MayaFlux::expose_live_indexed(prefix, std::make_shared<int>(1))) {
            ++made;
        }
        return made;
    }

    std::string fill_key(std::string_view prefix, size_t index)
    {
        return std::string(prefix) + "_" + std::to_string(index);
    }

} // namespace

TEST(LiveArenaReuseTest, AFullDirectoryTakesARemovedSlotAndStaysFull)
{
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_GT(fill_directory("persist_reuse_fill"), 4U);
    ASSERT_EQ(MayaFlux::internal::live_arena_count(), MayaFlux::internal::LIVE_ARENA_MAX_ENTRIES);
    EXPECT_FALSE(MayaFlux::expose_live("persist_reuse/refused", std::make_shared<int>(1)));

    ASSERT_TRUE(MayaFlux::live_arena_remove("persist_reuse_fill_3"));
    auto fresh = std::make_shared<int>(7);
    EXPECT_TRUE(MayaFlux::expose_live("persist_reuse/fresh", fresh));

    EXPECT_EQ(MayaFlux::internal::live_arena_count(), MayaFlux::internal::LIVE_ARENA_MAX_ENTRIES);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_reuse/fresh").get(), fresh.get());
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_reuse_fill_3"), nullptr);
    EXPECT_NE(MayaFlux::live_cast<int>("persist_reuse_fill_2"), nullptr);
    EXPECT_NE(MayaFlux::live_cast<int>("persist_reuse_fill_4"), nullptr);
    EXPECT_FALSE(MayaFlux::expose_live("persist_reuse/second", std::make_shared<int>(1)));

    MayaFlux::live_arena_retire(generation);
}

TEST(LiveArenaReuseTest, AThousandEditsOfOneNameNeverRunOutOfSlots)
{
    std::atomic<int> alive {};
    const auto slots = MayaFlux::internal::live_arena_count();
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_GT(fill_directory("persist_reuse_churn"), 0U);
    ASSERT_TRUE(MayaFlux::live_arena_remove("persist_reuse_churn_0"));

    for (int edit = 0; edit < 1000; ++edit) {
        auto object = std::make_shared<Tally>(alive);
        ASSERT_TRUE(MayaFlux::expose_live("persist_reuse/lead", object)) << edit;
        ASSERT_EQ(MayaFlux::live_cast<Tally>("persist_reuse/lead").get(), object.get()) << edit;
        object.reset();
        ASSERT_EQ(alive.load(), 1);
        ASSERT_TRUE(MayaFlux::live_arena_remove("persist_reuse/lead")) << edit;
        ASSERT_EQ(alive.load(), 0);
    }

    EXPECT_EQ(MayaFlux::internal::live_arena_count(), MayaFlux::internal::LIVE_ARENA_MAX_ENTRIES);
    MayaFlux::live_arena_retire(generation);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);
}

TEST(LiveArenaReuseTest, ASlotOfAnOlderGenerationIsNotGivenToANewerOne)
{
    const auto slots = MayaFlux::internal::live_arena_count();
    const auto outer = MayaFlux::live_arena_begin();
    ASSERT_NE(outer, 0U);
    ASSERT_TRUE(MayaFlux::expose_live("persist_reuse/outer", std::make_shared<int>(1)));
    const auto inner = MayaFlux::live_arena_begin();
    ASSERT_NE(inner, 0U);
    ASSERT_GT(fill_directory("persist_reuse_inner"), 0U);

    ASSERT_TRUE(MayaFlux::live_arena_remove("persist_reuse/outer"));
    EXPECT_FALSE(MayaFlux::expose_live("persist_reuse/late", std::make_shared<int>(2)));

    ASSERT_TRUE(MayaFlux::live_arena_remove("persist_reuse_inner_0"));
    EXPECT_TRUE(MayaFlux::expose_live("persist_reuse/late", std::make_shared<int>(2)));

    MayaFlux::live_arena_retire(inner);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_reuse/late"), nullptr);
    EXPECT_TRUE(MayaFlux::expose_live("persist_reuse/after", std::make_shared<int>(3)));
    MayaFlux::live_arena_retire(outer);
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots);
}

TEST(LiveArenaReuseTest, AReusedSlotIsRetiredWithTheGenerationItIsIn)
{
    std::atomic<int> alive {};
    const auto slots = MayaFlux::internal::live_arena_count();
    auto outside = std::make_shared<int>(1);
    ASSERT_TRUE(MayaFlux::expose_live("persist_reuse/outside", outside));
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_GT(fill_directory("persist_reuse_gen"), 0U);
    ASSERT_TRUE(MayaFlux::live_arena_remove("persist_reuse_gen_0"));
    ASSERT_TRUE(MayaFlux::expose_live("persist_reuse/tally", std::make_shared<Tally>(alive)));
    ASSERT_EQ(alive.load(), 1);

    MayaFlux::live_arena_retire(generation);

    EXPECT_EQ(alive.load(), 0);
    EXPECT_EQ(MayaFlux::live_cast<Tally>("persist_reuse/tally"), nullptr);
    EXPECT_EQ(MayaFlux::live_cast<int>("persist_reuse/outside").get(), outside.get());
    EXPECT_EQ(MayaFlux::internal::live_arena_count(), slots + 1);
    EXPECT_TRUE(MayaFlux::live_arena_remove("persist_reuse/outside"));
}

TEST(LiveArenaReuseTest, AnArenaEntryTakesARemovedSlotAndIsDestroyedOnce)
{
    std::atomic<int> alive {};
    const auto bytes = arena_bump();
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_GT(fill_directory("persist_reuse_arena"), 0U);
    ASSERT_TRUE(MayaFlux::live_arena_remove("persist_reuse_arena_0"));

    ASSERT_NE(MayaFlux::make_live<Tally>("persist_reuse/made", alive), nullptr);
    EXPECT_EQ(alive.load(), 1);
    EXPECT_NE(MayaFlux::live_cast<Tally>("persist_reuse/made"), nullptr);
    EXPECT_TRUE(MayaFlux::live_arena_remove("persist_reuse/made"));
    EXPECT_EQ(alive.load(), 0);

    MayaFlux::live_arena_retire(generation);
    EXPECT_EQ(alive.load(), 0);
    EXPECT_EQ(arena_bump(), bytes);
}

TEST(LiveArenaReuseTest, ThreadsExposingOneNewKeyAtAFullDirectoryGetExactlyOneSlot)
{
    std::atomic<int> alive {};
    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    ASSERT_GT(fill_directory("persist_reuse_dup"), 3U);
    for (size_t index = 0; index < 3; ++index) {
        ASSERT_TRUE(MayaFlux::live_arena_remove(fill_key("persist_reuse_dup", index).c_str()));
    }

    std::atomic<int> won {};
    run_threads_together(8, [&alive, &won](size_t) {
        if (MayaFlux::expose_live("persist_reuse/contended", std::make_shared<Tally>(alive))) {
            won.fetch_add(1);
        }
    });

    EXPECT_EQ(won.load(), 1);
    EXPECT_EQ(alive.load(), 1);
    EXPECT_NE(MayaFlux::live_cast<Tally>("persist_reuse/contended"), nullptr);
    std::vector<Sighting> seen;
    MayaFlux::live_arena_for_each(note_sighting, &seen);
    EXPECT_EQ(std::ranges::count_if(seen, [](const Sighting& one) { return one.key == "persist_reuse/contended"; }), 1);
    MayaFlux::live_arena_retire(generation);
    EXPECT_EQ(alive.load(), 0);
}

TEST(LiveArenaReuseTest, ReadersNeverSeeAKeyThatWasNotExposedWhileASlotIsReused)
{
    const std::string first(MayaFlux::internal::LIVE_ARENA_KEY_MAX - 1, 'a');
    const std::string second(MayaFlux::internal::LIVE_ARENA_KEY_MAX - 1, 'b');
    std::vector<std::string> mixed;
    for (size_t front = 1; front < first.size(); ++front) {
        mixed.push_back(std::string(front, 'b') + std::string(first.size() - front, 'a'));
        mixed.push_back(std::string(front, 'a') + std::string(first.size() - front, 'b'));
    }

    const auto generation = MayaFlux::live_arena_begin();
    ASSERT_NE(generation, 0U);
    auto stable = std::make_shared<int>(5);
    ASSERT_TRUE(MayaFlux::expose_live("persist_reuse/stable", stable));
    ASSERT_GT(fill_directory("persist_reuse_read"), 0U);
    ASSERT_TRUE(MayaFlux::live_arena_remove("persist_reuse_read_0"));

    std::atomic<bool> done { false };
    std::atomic<int> invented {};
    std::atomic<int> lost {};
    std::atomic<int> torn {};
    std::atomic<int> refused {};
    std::vector<std::thread> readers;
    const size_t reader_count = std::clamp<size_t>(std::thread::hardware_concurrency() * 2, 8, 48);
    for (size_t t = 0; t < reader_count; ++t) {
        readers.emplace_back([&, t] {
            size_t next = t;
            while (!done.load(std::memory_order_acquire)) {
                if (MayaFlux::live_cast_impl(mixed[next++ % mixed.size()].c_str()) != nullptr) {
                    invented.fetch_add(1);
                }
                if (MayaFlux::live_cast<int>("persist_reuse/stable").get() != stable.get()) {
                    lost.fetch_add(1);
                }
                std::vector<Sighting> seen;
                MayaFlux::live_arena_for_each(note_sighting, &seen);
                for (const auto& one : seen) {
                    if (one.key.find_first_not_of("ab") == std::string::npos && one.key != first && one.key != second) {
                        torn.fetch_add(1);
                    }
                }
            }
        });
    }

    for (int cycle = 0; cycle < 20000; ++cycle) {
        for (const std::string* key : { &first, &second }) {
            if (!MayaFlux::expose_live(key->c_str(), std::make_shared<int>(cycle))) {
                refused.fetch_add(1);
            }
            if (!MayaFlux::live_arena_remove(key->c_str())) {
                refused.fetch_add(1);
            }
        }
    }
    done.store(true, std::memory_order_release);
    for (auto& reader : readers) {
        reader.join();
    }

    EXPECT_EQ(invented.load(), 0);
    EXPECT_EQ(lost.load(), 0);
    EXPECT_EQ(torn.load(), 0);
    EXPECT_EQ(refused.load(), 0);
    MayaFlux::live_arena_retire(generation);
}

TEST(LiveArenaLayoutTest, TheLoadedLibraryReportsTheLayoutTheHeadersCompute)
{
    EXPECT_NE(MayaFlux::internal::live_arena_loaded_layout(), 0U);
    EXPECT_EQ(MayaFlux::internal::live_arena_loaded_layout(), MayaFlux::internal::live_arena_layout());
}

} // namespace MayaFlux::Test
