#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/concurrent_support.hpp"

#include "MayaFlux/MayaFlux.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kinesis::Stochastic::Algorithm;
    using Kinesis::Stochastic::Stochastic;

    constexpr size_t k_draws = 40000;
    constexpr size_t k_bins = 4;

    struct HelperCase {
        const char* name;
        double (*draw)(double, double);
    };

    const std::vector<HelperCase> k_other_helpers {
        { "Gaussian", &get_gaussian_random },
        { "Exponential", &get_exponential_random },
        { "Poisson", &get_poisson_random },
        { "Brownian", &get_brownian_motion }
    };

    const std::vector<HelperCase> k_every_helper {
        { "Uniform", &get_uniform_random },
        { "Gaussian", &get_gaussian_random },
        { "Exponential", &get_exponential_random },
        { "Poisson", &get_poisson_random },
        { "Brownian", &get_brownian_motion }
    };

    constexpr double k_step = 0.01 * 1.000001;

    std::array<size_t, k_bins> quartile_counts(const std::vector<double>& values)
    {
        std::array<size_t, k_bins> counts {};
        for (const double v : values) {
            counts[std::min(static_cast<size_t>(v * k_bins), k_bins - 1)]++;
        }
        return counts;
    }

    ::testing::AssertionResult is_flat(const std::vector<double>& values)
    {
        const auto counts = quartile_counts(values);
        for (size_t bin = 0; bin < k_bins; ++bin) {
            const double share = static_cast<double>(counts[bin]) / static_cast<double>(values.size());
            if (share < 0.22 || share > 0.28) {
                return ::testing::AssertionFailure()
                    << "quartile " << bin << " holds " << share << " of " << values.size() << " draws";
            }
        }
        return ::testing::AssertionSuccess();
    }

    class ApiRandomTest : public ::testing::Test {
    protected:
        void SetUp() override { MayaFlux::End(); }
        void TearDown() override { MayaFlux::End(); }
    };

    class ApiRandomInterleaveTest : public ::testing::TestWithParam<HelperCase> {
    protected:
        void SetUp() override { MayaFlux::End(); }
        void TearDown() override { MayaFlux::End(); }
    };

}

TEST_P(ApiRandomInterleaveTest, UniformDrawsStayFlatBetweenCallsOfAnotherHelper)
{
    const auto& other = GetParam();

    std::vector<double> uniform;
    uniform.reserve(k_draws);
    for (size_t i = 0; i < k_draws; ++i) {
        static_cast<void>(other.draw(0.0, 1.0));
        uniform.push_back(get_uniform_random(0.0, 1.0));
    }

    EXPECT_TRUE(is_flat(uniform)) << other.name << " called before every uniform draw";
}

TEST_P(ApiRandomInterleaveTest, UniformCallsDoNotBendTheOtherHelper)
{
    const auto& other = GetParam();

    std::vector<double> drawn;
    drawn.reserve(k_draws);
    for (size_t i = 0; i < k_draws; ++i) {
        static_cast<void>(get_uniform_random(0.0, 1.0));
        drawn.push_back(other.draw(0.0, 1.0));
    }

    const std::string name = other.name;
    const auto counts = quartile_counts(drawn);
    const double low = static_cast<double>(counts[0]) / static_cast<double>(k_draws);
    const double middle = static_cast<double>(counts[1] + counts[2]) / static_cast<double>(k_draws);

    if (name == "Gaussian") {
        EXPECT_GT(middle, 0.6) << "a Gaussian draw gathers around the middle of its range";
    } else if (name == "Exponential") {
        EXPECT_GT(low, 0.5) << "an exponential draw decays from the bottom of its range";
    } else if (name == "Poisson") {
        for (const double v : drawn) {
            ASSERT_EQ(v, std::floor(v)) << "a Poisson draw is a whole count above the bottom of the range";
        }
    } else {
        const auto [lowest, highest] = std::ranges::minmax(drawn);
        EXPECT_GT(highest - lowest, 0.1) << "a walk interrupted by uniform draws still travels";
    }
}

INSTANTIATE_TEST_SUITE_P(Helpers, ApiRandomInterleaveTest, ::testing::ValuesIn(k_other_helpers),
    [](const ::testing::TestParamInfo<HelperCase>& info) { return std::string(info.param.name); });

TEST_F(ApiRandomTest, ABrownianWalkContinuesAcrossOtherHelpers)
{
    constexpr size_t steps = 4000;

    double previous = get_brownian_motion(0.0, 1.0);
    for (size_t i = 0; i < steps; ++i) {
        static_cast<void>(get_gaussian_random(0.0, 1.0));
        static_cast<void>(get_uniform_random(0.0, 1.0));
        const double next = get_brownian_motion(0.0, 1.0);
        ASSERT_LE(std::abs(next - previous), k_step)
            << "a walk moves by a step at most, and a restarted one starts again from the middle";
        previous = next;
    }
}

TEST_F(ApiRandomTest, ANewThreadStartsItsOwnWalkWhateverOtherThreadsHaveDone)
{
    const double limit = k_step;

    double mine = get_brownian_motion(0.0, 1.0);
    for (size_t i = 0; i < 200000 && std::abs(mine - 0.5) < 0.1; ++i) {
        mine = get_brownian_motion(0.0, 1.0);
    }
    ASSERT_GT(std::abs(mine - 0.5), 0.1) << "the walk on this thread never left the middle";

    for (size_t thread_index = 0; thread_index < 3; ++thread_index) {
        double first = 0.0;
        double second = 0.0;
        std::thread([&] {
            first = get_brownian_motion(0.0, 1.0);
            second = get_brownian_motion(0.0, 1.0);
        }).join();

        EXPECT_LE(std::abs(first - 0.5), limit) << "thread " << thread_index << " began from another thread's walk";
        EXPECT_LE(std::abs(second - first), limit) << "thread " << thread_index << " did not continue its own walk";
    }

    const double next = get_brownian_motion(0.0, 1.0);
    EXPECT_LE(std::abs(next - mine), limit) << "other threads moved this thread's walk";
}

TEST_F(ApiRandomTest, ThreadsWalkAtTheSameTimeWithoutSharingAWalk)
{
    constexpr size_t threads = 4;
    constexpr size_t steps = 4000;
    constexpr double limit = k_step;
    std::array<double, threads> largest_jump {};
    std::array<double, threads> first {};

    run_threads_together(threads, [&](size_t index) {
        double previous = get_brownian_motion(0.0, 1.0);
        first[index] = previous;
        for (size_t i = 0; i < steps; ++i) {
            const double next = get_brownian_motion(0.0, 1.0);
            largest_jump[index] = std::max(largest_jump[index], std::abs(next - previous));
            previous = next;
        }
    });

    for (size_t index = 0; index < threads; ++index) {
        EXPECT_LE(std::abs(first[index] - 0.5), limit) << "thread " << index << " did not begin its own walk";
        EXPECT_LE(largest_jump[index], limit) << "thread " << index << " saw steps taken by another thread";
    }
}

TEST_F(ApiRandomTest, ADrawCostsFarLessThanBuildingAGenerator)
{
    using Clock = std::chrono::steady_clock;
    constexpr size_t draws = 200000;
    constexpr size_t builds = 2000;
    constexpr size_t repeats = 3;
    constexpr double margin = 4.0;

    volatile double sink = 0.0;

    const auto nanoseconds_each = [&](size_t count, const auto& operation) {
        double best = std::numeric_limits<double>::max();
        for (size_t repeat = 0; repeat < repeats; ++repeat) {
            const auto begin = Clock::now();
            for (size_t i = 0; i < count; ++i) {
                sink = operation();
            }
            const auto elapsed = std::chrono::duration<double, std::nano>(Clock::now() - begin).count();
            best = std::min(best, elapsed / static_cast<double>(count));
        }
        return best;
    };

    const double build = nanoseconds_each(builds, [] {
        Stochastic generator(Algorithm::UNIFORM);
        return generator(0.0, 1.0);
    });

    for (const auto& helper : k_other_helpers) {
        sink = helper.draw(0.0, 1.0);
        const double draw = nanoseconds_each(draws, [&helper] { return helper.draw(0.0, 1.0); });
        EXPECT_LT(draw * margin, build) << helper.name << " costs " << draw << " ns a call against " << build
                                        << " ns to build a generator, so it is not reusing one";
    }

    sink = get_uniform_random(0.0, 1.0);
    const double uniform = nanoseconds_each(draws, [] { return get_uniform_random(0.0, 1.0); });
    EXPECT_LT(uniform * margin, build) << "Uniform costs " << uniform << " ns a call against " << build << " ns to build a generator";
}

TEST_F(ApiRandomTest, EveryHelperStaysInsideRangesThatAreNarrowOffsetDistantOrEmpty)
{
    struct Range {
        double start;
        double end;
    };
    const std::array<Range, 7> ranges { { { 0.0, 1e-12 }, { -5.0, -4.0 }, { 1e9, 1e9 + 1.0 }, { -1e6, 1e6 }, { 1e15, 1e15 + 3.0 }, { 0.0, 0.0 }, { -1e-9, 1e-9 } } };

    for (const auto& range : ranges) {
        for (const auto& helper : k_every_helper) {
            for (size_t i = 0; i < 20000; ++i) {
                const double v = helper.draw(range.start, range.end);
                ASSERT_TRUE(std::isfinite(v)) << helper.name << " in [" << range.start << ", " << range.end << "]";
                ASSERT_GE(v, range.start) << helper.name << " in [" << range.start << ", " << range.end << "]";
                ASSERT_LE(v, range.end) << helper.name << " in [" << range.start << ", " << range.end << "]";
            }
        }
    }
}

TEST_F(ApiRandomTest, ABrownianWalkCarriedBetweenWildlyDifferentRangesStaysInsideEach)
{
    const std::array<std::array<double, 2>, 5> ranges { { { 0.0, 1.0 }, { 1000.0, 1001.0 }, { -1e6, 1e6 }, { 0.0, 1e-9 }, { -3.0, -2.0 } } };

    for (size_t i = 0; i < 5000; ++i) {
        const auto& range = ranges[i % ranges.size()];
        const double v = get_brownian_motion(range[0], range[1]);
        ASSERT_GE(v, range[0]) << "call " << i;
        ASSERT_LE(v, range[1]) << "call " << i;
    }
}

TEST_F(ApiRandomTest, ARefusedRangeDoesNotMoveAWalkInProgress)
{
    double previous = get_brownian_motion(0.0, 1.0);
    for (size_t i = 0; i < 50; ++i) {
        previous = get_brownian_motion(0.0, 1.0);
    }

    for (size_t refusal = 0; refusal < 5; ++refusal) {
        EXPECT_THROW(static_cast<void>(get_brownian_motion(1.0, 0.0)), std::invalid_argument);
        const double next = get_brownian_motion(0.0, 1.0);
        EXPECT_LE(std::abs(next - previous), k_step) << "refusal " << refusal;
        previous = next;
    }
}

TEST_F(ApiRandomTest, ManyShortLivedThreadsEachGetAFreshWalkAndADifferentStream)
{
    constexpr size_t count = 200;
    std::set<double> first_uniform;

    for (size_t i = 0; i < count; ++i) {
        double uniform = 0.0;
        double walk = 0.0;
        std::thread([&] {
            uniform = get_uniform_random(0.0, 1.0);
            static_cast<void>(get_gaussian_random(0.0, 1.0));
            static_cast<void>(get_exponential_random(0.0, 1.0));
            static_cast<void>(get_poisson_random(0.0, 1.0));
            walk = get_brownian_motion(0.0, 1.0);
        }).join();

        EXPECT_LE(std::abs(walk - 0.5), k_step) << "thread " << i << " began from a walk left by an earlier thread";
        first_uniform.insert(uniform);
    }

    EXPECT_EQ(first_uniform.size(), count) << "threads that came and went repeated one another's streams";
}

TEST_F(ApiRandomTest, ThreadsMakingTheirFirstCallTogetherDrawDifferentStreams)
{
    constexpr size_t threads = 64;
    std::vector<std::array<double, 4>> drawn(threads);

    run_threads_together(threads, [&](size_t index) {
        for (auto& v : drawn[index]) {
            v = get_uniform_random(0.0, 1.0);
        }
    });

    std::set<std::array<double, 4>> distinct(drawn.begin(), drawn.end());
    EXPECT_EQ(distinct.size(), threads);
    for (const auto& stream : drawn) {
        for (const double v : stream) {
            EXPECT_GE(v, 0.0);
            EXPECT_LE(v, 1.0);
        }
    }
}

TEST_F(ApiRandomTest, ThreadsRefusingRangesDoNotDisturbThreadsDrawing)
{
    constexpr size_t threads = 6;
    constexpr size_t k_refusals = 40;
    std::array<std::vector<double>, threads> uniform;
    std::atomic<size_t> refused { 0 };

    run_threads_together(threads, [&](size_t index) {
        if (index % 2 == 0) {
            for (size_t i = 0; i < k_refusals; ++i) {
                for (const auto& helper : k_every_helper) {
                    try {
                        static_cast<void>(helper.draw(1.0, 0.0));
                    } catch (const std::invalid_argument&) {
                        refused.fetch_add(1);
                    }
                }
            }
            return;
        }
        uniform[index].reserve(k_draws);
        for (size_t i = 0; i < k_draws; ++i) {
            static_cast<void>(get_gaussian_random(0.0, 1.0));
            uniform[index].push_back(get_uniform_random(0.0, 1.0));
        }
    });

    EXPECT_EQ(refused.load(), (threads / 2) * k_refusals * k_every_helper.size());
    for (size_t index = 1; index < threads; index += 2) {
        EXPECT_TRUE(is_flat(uniform[index])) << "thread " << index;
    }
}

TEST_F(ApiRandomTest, HelpersKeepDrawingWhileTheEngineIsEndedAndBuiltAgain)
{
    constexpr size_t drawers = 3;
    std::atomic<bool> stop { false };
    std::atomic<size_t> drawn { 0 };
    std::atomic<size_t> outside { 0 };

    std::vector<std::thread> threads;
    threads.reserve(drawers);
    for (size_t i = 0; i < drawers; ++i) {
        threads.emplace_back([&] {
            while (!stop.load()) {
                for (const auto& helper : k_every_helper) {
                    const double v = helper.draw(0.0, 1.0);
                    if (!(v >= 0.0 && v <= 1.0)) {
                        outside.fetch_add(1);
                    }
                }
                drawn.fetch_add(k_every_helper.size());
            }
        });
    }
    while (drawn.load() < 1000) {
        std::this_thread::yield();
    }

    double walk = get_brownian_motion(0.0, 1.0);
    for (size_t cycle = 0; cycle < 25; ++cycle) {
        MayaFlux::End();
        static_cast<void>(&get_random_engine());
        const double next = get_brownian_motion(0.0, 1.0);
        EXPECT_LE(std::abs(next - walk), k_step) << "cycle " << cycle << " restarted the walk";
        walk = next;
    }

    stop.store(true);
    for (auto& thread : threads) {
        thread.join();
    }

    EXPECT_EQ(outside.load(), 0U);
}

TEST_F(ApiRandomTest, HelpersLeaveTheDefaultEngineUntouched)
{
    constexpr uint64_t seed = 7;
    get_random_engine().seed(seed);
    Stochastic reference(Algorithm::UNIFORM, seed);

    for (size_t i = 0; i < 64; ++i) {
        static_cast<void>(get_uniform_random());
        static_cast<void>(get_gaussian_random());
        static_cast<void>(get_exponential_random());
        static_cast<void>(get_poisson_random());
        static_cast<void>(get_brownian_motion(0.0, 1.0));
    }

    EXPECT_EQ(get_random_engine().get_algorithm(), Algorithm::UNIFORM);
    for (size_t i = 0; i < 64; ++i) {
        EXPECT_EQ(get_random_engine()(0.0, 1.0), reference(0.0, 1.0)) << "draw " << i;
    }
}

TEST_F(ApiRandomTest, ADefaultEngineSetToAnotherAlgorithmDoesNotChangeTheHelpers)
{
    get_random_engine().set_algorithm(Algorithm::EXPONENTIAL);

    std::vector<double> uniform;
    uniform.reserve(k_draws);
    for (size_t i = 0; i < k_draws; ++i) {
        uniform.push_back(get_uniform_random(0.0, 1.0));
    }

    EXPECT_TRUE(is_flat(uniform));
}

TEST_F(ApiRandomTest, ConcurrentCallersKeepTheirOwnDistribution)
{
    constexpr size_t threads = 4;
    std::array<std::vector<double>, threads> uniform;
    std::array<std::vector<double>, threads> first_draws;

    run_threads_together(threads, [&](size_t index) {
        auto& mine = uniform[index];
        mine.reserve(k_draws);
        for (size_t i = 0; i < k_draws; ++i) {
            static_cast<void>(get_gaussian_random(0.0, 1.0));
            static_cast<void>(get_exponential_random(0.0, 1.0));
            mine.push_back(get_uniform_random(0.0, 1.0));
            if (i < 8) {
                first_draws[index].push_back(mine.back());
            }
        }
    });

    for (size_t index = 0; index < threads; ++index) {
        EXPECT_TRUE(is_flat(uniform[index])) << "thread " << index;
    }
    for (size_t a = 0; a < threads; ++a) {
        for (size_t b = a + 1; b < threads; ++b) {
            EXPECT_NE(first_draws[a], first_draws[b]) << "threads " << a << " and " << b << " drew one stream";
        }
    }
}

TEST_F(ApiRandomTest, ARangeThatIsInvertedIsRefusedAndOneThatIsEmptyGivesItsBound)
{
    for (const auto& helper : k_other_helpers) {
        EXPECT_THROW(static_cast<void>(helper.draw(1.0, 0.0)), std::invalid_argument) << helper.name;
    }
    EXPECT_THROW(static_cast<void>(get_uniform_random(1.0, 0.0)), std::invalid_argument);

    EXPECT_EQ(get_uniform_random(0.25, 0.25), 0.25);
    EXPECT_EQ(get_gaussian_random(0.25, 0.25), 0.25);
    EXPECT_EQ(get_exponential_random(0.25, 0.25), 0.25);
}

TEST_F(ApiRandomTest, ARefusedRangeLeavesTheGeneratorUsable)
{
    EXPECT_THROW(static_cast<void>(get_gaussian_random(1.0, 0.0)), std::invalid_argument);

    std::vector<double> drawn;
    drawn.reserve(1000);
    for (size_t i = 0; i < 1000; ++i) {
        drawn.push_back(get_gaussian_random(0.0, 1.0));
    }
    EXPECT_TRUE(std::ranges::all_of(drawn, [](double v) { return v >= 0.0 && v <= 1.0; }));
}

}
