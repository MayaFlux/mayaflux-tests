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

} // namespace MayaFlux::Test
