#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Transitive/Facet/Facets.hpp"
#include "MayaFlux/Transitive/Memory/Identity.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    template <size_t N>
    struct Numbered { };

    template <size_t... N>
    std::vector<const std::type_info*> numbered_types(std::index_sequence<N...>)
    {
        return { &typeid(Numbered<N>)... };
    }

    constexpr size_t TYPE_COUNT = 96;

    const std::vector<const std::type_info*>& types()
    {
        static const auto all = numbered_types(std::make_index_sequence<TYPE_COUNT> {});
        return all;
    }

    struct Base {
        int shared {};
    };

    struct Derived : Base {
        double own {};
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

} // namespace

TEST(CanonicalIdentityTest, AskingAgainGivesTheSameAddress)
{
    const void* first = internal::canonical_identity(typeid(Numbered<1000>));

    EXPECT_NE(first, nullptr);
    EXPECT_EQ(internal::canonical_identity(typeid(Numbered<1000>)), first);
}

TEST(CanonicalIdentityTest, EveryTypeGetsItsOwnAddress)
{
    std::vector<const void*> seen;
    for (const auto* type : types()) {
        seen.push_back(internal::canonical_identity(*type));
    }

    std::ranges::sort(seen);
    EXPECT_EQ(std::ranges::adjacent_find(seen), seen.end());
    EXPECT_NE(seen.front(), nullptr);
}

TEST(CanonicalIdentityTest, AnAddressHandedOutStaysReadableWhileMoreTypesJoin)
{
    const void* early = internal::canonical_identity(typeid(Numbered<2000>));

    for (const auto* type : types()) {
        static_cast<void>(internal::canonical_identity(*type));
    }

    EXPECT_EQ(internal::canonical_identity(typeid(Numbered<2000>)), early);
    EXPECT_EQ(*static_cast<const char*>(early), '\0');
}

TEST(CanonicalIdentityTest, ThreadsAskingAboutOneNewTypeAreAllHandedTheSameAddress)
{
    constexpr size_t threads = 16;
    std::vector<const void*> answers(threads, nullptr);

    race(threads, [&answers](size_t t) { answers[t] = internal::canonical_identity(typeid(Numbered<3000>)); });

    for (const void* answer : answers) {
        EXPECT_EQ(answer, answers.front());
    }
    EXPECT_NE(answers.front(), nullptr);
}

TEST(CanonicalIdentityTest, ThreadsAskingAboutManyTypesInDifferentOrdersAgreeOnEach)
{
    constexpr size_t threads = 12;
    const auto& all = types();
    std::vector<std::vector<const void*>> answers(threads, std::vector<const void*>(all.size(), nullptr));

    race(threads, [&](size_t t) {
        for (size_t i = 0; i < all.size(); ++i) {
            const size_t at = t % 2 == 0 ? i : all.size() - 1 - i;
            answers[t][at] = internal::canonical_identity(*all[at]);
        }
    });

    for (size_t i = 0; i < all.size(); ++i) {
        for (size_t t = 1; t < threads; ++t) {
            EXPECT_EQ(answers[t][i], answers[0][i]) << "type " << i << " thread " << t;
        }
    }
}

TEST(CanonicalIdentityTest, AMemberKeyIsTheAddressOfItsTag)
{
    EXPECT_EQ(FacetMember<&Derived::own>::id(), internal::canonical_identity(typeid(detail::MemberTag<&Derived::own>)));
    EXPECT_NE(FacetMember<&Derived::own>::id(), FacetMember<&Base::shared>::id());
}

TEST(CanonicalIdentityTest, AMemberDeclaredInABaseHasOneKeyWhateverTypeNamesIt)
{
    EXPECT_EQ(FacetMember<&Derived::shared>::id(), FacetMember<&Base::shared>::id());
}

TEST(CanonicalIdentityTest, MemberKeysAskedFromManyThreadsAgree)
{
    constexpr size_t threads = 16;
    std::vector<const void*> own(threads, nullptr);
    std::vector<const void*> shared(threads, nullptr);

    race(threads, [&](size_t t) {
        own[t] = FacetMember<&Derived::own>::id();
        shared[t] = FacetMember<&Derived::shared>::id();
    });

    for (size_t t = 1; t < threads; ++t) {
        EXPECT_EQ(own[t], own[0]);
        EXPECT_EQ(shared[t], shared[0]);
    }
    EXPECT_NE(own[0], shared[0]);
}

} // namespace MayaFlux::Test
