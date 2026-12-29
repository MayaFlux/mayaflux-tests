#include "gtest/gtest.h"
#include "../support/concurrent_support.hpp"
#include "../support/test_metadata.hpp"

#include "facet_fixtures.hpp"

#include "MayaFlux/Transitive/Facet/State.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    struct StateSeeded {
        explicit StateSeeded(int value)
            : seed(value)
        {
        }

        int seed;
    };

    struct StateCounted {
        static inline std::atomic<int> alive { 0 };

        StateCounted() { ++alive; }
        ~StateCounted() { --alive; }
        StateCounted(const StateCounted&) = delete;
        StateCounted& operator=(const StateCounted&) = delete;

        int hits {};
    };

    std::vector<std::string>& state_leaving()
    {
        static std::vector<std::string> order;
        return order;
    }

    struct StateInner {
        ~StateInner() { state_leaving().emplace_back("inner"); }
        int value { 4 };
    };

    struct StateOuter {
        StateOuter()
            : inner(MayaFlux::state<StateInner>())
        {
        }

        ~StateOuter() { state_leaving().push_back("outer " + std::to_string(inner.value)); }

        StateInner& inner;
    };

    struct StateLate {
        int value { 1 };
    };

    struct StateAsksWhenLeaving {
        ~StateAsksWhenLeaving() { MayaFlux::state<StateLate>().value = 9; }
    };

    class StateTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            MayaFlux::internal::cleanup_persistent_store();
            state_leaving().clear();
        }

        void TearDown() override { MayaFlux::internal::cleanup_persistent_store(); }
    };

    struct StateRefusesOnce {
        static inline bool refuse { true };

        StateRefusesOnce()
        {
            if (std::exchange(refuse, false)) {
                throw std::runtime_error("refused");
            }
        }

        int value { 3 };
    };

    struct alignas(64) StateAligned {
        std::unique_ptr<int> only { std::make_unique<int>(6) };
    };

    struct StateBase {
        virtual ~StateBase() = default;
        int value { 1 };
    };

    struct StateDerived : StateBase {
        StateDerived() { value = 2; }
    };

    template <int N>
    struct StateNumbered {
        int value { N };
    };

    template <typename T>
    int state_counted_per_type()
    {
        struct {
            int calls = 0;
        }& here = MayaFlux::state();
        return ++here.calls;
    }

    int& state_from_elsewhere()
    {
        return MayaFlux::state<StateCounted>().hits;
    }

} // namespace

TEST_F(StateTest, EveryFunctionThatAsksFindsTheSameObject)
{
    auto& counted = MayaFlux::state<StateCounted>();
    state_from_elsewhere() = 5;

    EXPECT_EQ(counted.hits, 5);
    EXPECT_EQ(&counted, &MayaFlux::state<StateCounted>());
    EXPECT_EQ(StateCounted::alive.load(), 1);
}

TEST_F(StateTest, ArgumentsMakeItOnceAndAreIgnoredAfterwards)
{
    auto& seeded = MayaFlux::state<StateSeeded>(7);
    seeded.seed = 8;

    EXPECT_EQ(MayaFlux::state<StateSeeded>(100).seed, 8);
}

TEST_F(StateTest, StructsOfOneNameInTwoFunctionsAreTwoStates)
{
    const auto first = [] {
        struct Stage {
            int value { 1 };
        };
        return &MayaFlux::state<Stage>().value;
    };
    const auto second = [] {
        struct Stage {
            int value { 2 };
        };
        return &MayaFlux::state<Stage>().value;
    };

    EXPECT_EQ(*first(), 1);
    EXPECT_EQ(*second(), 2);
    EXPECT_EQ(first(), first());
    EXPECT_NE(first(), second());
}

TEST_F(StateTest, ThreadsAskingFirstTogetherShareOneAndTheRestAreDestroyed)
{
    for (int round = 0; round < 50; ++round) {
        std::array<StateCounted*, 8> found {};
        run_threads_together(found.size(), [&found](size_t t) { found[t] = &MayaFlux::state<StateCounted>(); });

        EXPECT_EQ(std::ranges::count(found, found.front()), 8);
        EXPECT_EQ(StateCounted::alive.load(), 1);

        MayaFlux::internal::cleanup_persistent_store();
        ASSERT_EQ(StateCounted::alive.load(), 0);
    }
}

TEST_F(StateTest, OneMadeByAnotherOutlivesIt)
{
    EXPECT_EQ(MayaFlux::state<StateOuter>().inner.value, 4);

    MayaFlux::internal::cleanup_persistent_store();

    EXPECT_EQ(state_leaving(), (std::vector<std::string> { "outer 4", "inner" }));
}

TEST_F(StateTest, AfterACleanupItStartsOver)
{
    MayaFlux::state<StateLate>().value = 50;

    MayaFlux::internal::cleanup_persistent_store();

    EXPECT_EQ(MayaFlux::state<StateLate>().value, 1);
}

TEST_F(StateTest, OneStateIsReleasedAndMadeAgainWhileTheOthersStay)
{
    MayaFlux::state<StateLate>().value = 50;
    auto& stays = MayaFlux::state<StateAligned>();
    const auto stored = MayaFlux::store(std::make_shared<int>(3));

    std::vector<std::shared_ptr<void>> leaving { MayaFlux::internal::held_states().front().object };
    MayaFlux::internal::release_held(leaving);
    leaving.clear();

    EXPECT_EQ(MayaFlux::internal::held_states().size(), 1U);
    EXPECT_EQ(&MayaFlux::state<StateAligned>(), &stays);
    EXPECT_EQ(MayaFlux::internal::held_objects().size(), 1U);
    EXPECT_EQ(MayaFlux::state<StateLate>().value, 1);
}

TEST_F(StateTest, OneAskedForWhileLeavingIsReleasedToo)
{
    (void)MayaFlux::state<StateAsksWhenLeaving>();

    MayaFlux::internal::cleanup_persistent_store();

    EXPECT_TRUE(MayaFlux::internal::held_states().empty());
}

TEST_F(StateTest, AnUnnamedStructIsOneStateHoweverOftenItIsReached)
{
    const auto count = [] {
        struct {
            int calls = 0;
        }& here = MayaFlux::state();
        return ++here.calls;
    };
    for (int i = 1; i <= 5; ++i) {
        EXPECT_EQ(count(), i);
    }
    const auto copied = count;
    EXPECT_EQ(copied(), 6);

    MayaFlux::internal::cleanup_persistent_store();
    EXPECT_EQ(count(), 1);
}

TEST_F(StateTest, UnnamedStructsOfOneShapeInOneFunctionDoNotShare)
{
    struct {
        int value = 0;
    }& first = MayaFlux::state();
    struct {
        int value = 0;
    }& second = MayaFlux::state();

    first.value = 1;

    EXPECT_EQ(second.value, 0);
    EXPECT_EQ(MayaFlux::internal::held_states().size(), 2U);
}

TEST_F(StateTest, EachInstantiationOfATemplateHasItsOwnUnnamedStruct)
{
    EXPECT_EQ(state_counted_per_type<int>(), 1);
    EXPECT_EQ(state_counted_per_type<int>(), 2);
    EXPECT_EQ(state_counted_per_type<float>(), 1);
}

TEST_F(StateTest, AskingFromTheLeftFindsTheStateOfANamedStructAndNeverCopiesIt)
{
    StateLate& late = MayaFlux::state();
    late.value = 12;
    EXPECT_EQ(MayaFlux::state<StateLate>().value, 12);

    static_assert(std::convertible_to<decltype(MayaFlux::state()), StateLate&>);
    static_assert(!std::convertible_to<decltype(MayaFlux::state()), StateLate>);
}

TEST_F(StateTest, AConstructorThatThrowsKeepsNothingAndTheNextCallStartsOver)
{
    StateRefusesOnce::refuse = true;

    EXPECT_THROW((void)MayaFlux::state<StateRefusesOnce>(), std::runtime_error);
    EXPECT_TRUE(MayaFlux::internal::held_states().empty());
    EXPECT_EQ(MayaFlux::state<StateRefusesOnce>().value, 3);
}

TEST_F(StateTest, AMoveOnlyOverAlignedStructIsKeptInPlace)
{
    auto& aligned = MayaFlux::state<StateAligned>();

    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(&aligned) % alignof(StateAligned), 0U);
    EXPECT_EQ(*MayaFlux::state<StateAligned>().only, 6);
}

TEST_F(StateTest, ABaseAndItsDerivedClassAreTwoStates)
{
    EXPECT_EQ(MayaFlux::state<StateDerived>().value, 2);
    EXPECT_EQ(MayaFlux::state<StateBase>().value, 1);
}

TEST_F(StateTest, AReferenceStaysGoodWhileOtherThreadsMakeOtherStates)
{
    auto& late = MayaFlux::state<StateLate>();
    std::atomic<bool> moved { false };

    run_threads_together(8, [&](size_t t) {
        for (int i = 0; i < 2000; ++i) {
            if (&MayaFlux::state<StateLate>() != &late) {
                moved = true;
            }
            if (i % 8 == static_cast<int>(t)) {
                [t]<int... N>(std::integer_sequence<int, N...>) {
                    ((static_cast<size_t>(N) % 8 == t ? void(MayaFlux::state<StateNumbered<N>>()) : void()), ...);
                }(std::make_integer_sequence<int, 64> {});
            }
        }
    });

    EXPECT_FALSE(moved.load());
    EXPECT_EQ(MayaFlux::internal::held_states().size(), 65U);
    EXPECT_EQ(MayaFlux::state<StateNumbered<63>>().value, 63);
}

TEST_F(StateTest, DescribedStatesAreListedInTheOrderTheyWereMadeEvenWithNoMembers)
{
    (void)MayaFlux::state<FacetFromNothing>();
    (void)MayaFlux::state<StateLate>();
    (void)MayaFlux::state<FacetFromSettings>();

    const auto trees = MayaFlux::described_states();

    ASSERT_EQ(trees.size(), 2U);
    EXPECT_EQ(trees[0].name, "FacetFromNothing");
    EXPECT_TRUE(trees[0].values.empty());
    EXPECT_EQ(trees[1].name, "FacetFromSettings");
}

TEST_F(StateTest, TheStoreGoesFirstSoWhatItHeldCanStillReachAState)
{
    struct Reader {
        ~Reader() { state_leaving().push_back("stored " + std::to_string(MayaFlux::state<StateInner>().value)); }
    };
    (void)MayaFlux::state<StateInner>();
    MayaFlux::store(std::make_shared<Reader>());

    MayaFlux::internal::cleanup_persistent_store();

    EXPECT_EQ(state_leaving(), (std::vector<std::string> { "stored 4", "inner" }));
}

TEST_F(StateTest, OnlyADescribedStructIsListedAndItsTreeReachesTheObject)
{
    (void)MayaFlux::state<StateLate>();
    auto& settings = MayaFlux::state<FacetFromSettings>();
    settings.hop = 64;

    const auto trees = MayaFlux::described_states();
    ASSERT_EQ(trees.size(), 1U);
    ASSERT_EQ(trees.front().values.size(), 3U);
    EXPECT_EQ(trees.front().name, "FacetFromSettings");
    EXPECT_EQ(trees.front().values[1].text(), "64");

    EXPECT_TRUE(trees.front().values[0].parse("2048"));
    EXPECT_EQ(settings.window, 2048U);

    MayaFlux::internal::cleanup_persistent_store();
    EXPECT_EQ(trees.front().values[0].text(), "");
}

}
