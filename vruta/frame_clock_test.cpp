#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include <chrono>
#include <random>
#include <stdexcept>

#include "MayaFlux/Vruta/Clock.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;

    /**
     * @brief Resets a FrameClock and holds the wall time bounds of that reset.
     *
     * The clock's own start lies between the two, so after any tick the position
     * must lie between the whole frames from the later bound to the tick's start
     * and the whole frames from the earlier bound to the tick's end.
     */
    class WallBounds {
    public:
        WallBounds(Vruta::FrameClock& clock, std::chrono::nanoseconds frame)
            : m_clock(clock)
            , m_frame(frame)
        {
            m_before_reset = Clock::now();
            m_clock.reset();
            m_after_reset = Clock::now();
        }

        ::testing::AssertionResult tick()
        {
            const auto before = Clock::now();
            m_clock.tick();
            const auto after = Clock::now();

            const auto least = static_cast<uint64_t>((before - m_after_reset) / m_frame);
            const auto most = static_cast<uint64_t>((after - m_before_reset) / m_frame);
            const uint64_t position = m_clock.current_position();
            if (position < least || position > most) {
                return ::testing::AssertionFailure()
                    << "position " << position << " is outside the wall time frames [" << least << ", " << most << "]";
            }
            return ::testing::AssertionSuccess();
        }

        /**
         * @brief Whether the time left until the next frame ends on the frame grid of the reset.
         */
        ::testing::AssertionResult next_frame_is_on_the_grid() const
        {
            const auto boundary = m_frame * static_cast<int64_t>(m_clock.current_position() + 1);

            const auto before = Clock::now();
            const std::chrono::nanoseconds until = m_clock.time_until_next_frame();
            const auto after = Clock::now();

            const std::chrono::nanoseconds least = std::max<std::chrono::nanoseconds>(0ns, m_before_reset + boundary - after);
            const std::chrono::nanoseconds most = std::max<std::chrono::nanoseconds>(0ns, m_after_reset + boundary - before);
            if (until < least || until > most) {
                return ::testing::AssertionFailure()
                    << until.count() << " ns until the next frame is outside [" << least.count() << ", " << most.count() << "]";
            }
            return ::testing::AssertionSuccess();
        }

    private:
        Vruta::FrameClock& m_clock;
        std::chrono::nanoseconds m_frame;
        Clock::time_point m_before_reset;
        Clock::time_point m_after_reset;
    };

    constexpr std::chrono::nanoseconds frame_of(uint32_t fps)
    {
        return std::chrono::nanoseconds(1'000'000'000LL / fps);
    }

}

TEST(FrameClockTest, TicksLessThanAFrameApartLoseNoTime)
{
    constexpr uint32_t fps = 100;
    Vruta::FrameClock clock(fps);
    WallBounds bounds(clock, frame_of(fps));

    for (int tick = 0; tick < 60; ++tick) {
        std::this_thread::sleep_for(frame_of(fps) * 7 / 10);
        ASSERT_TRUE(bounds.tick()) << "tick " << tick;
    }

    EXPECT_GE(clock.current_position(), 40U);
}

TEST(FrameClockTest, IrregularTicksKeepTheWholeFramesOfWallTimeAtEveryTick)
{
    constexpr uint32_t fps = 100;
    Vruta::FrameClock clock(fps);
    WallBounds bounds(clock, frame_of(fps));

    std::mt19937 random(11);
    std::uniform_int_distribution<int> tenths(3, 17);

    for (int tick = 0; tick < 100; ++tick) {
        std::this_thread::sleep_for(frame_of(fps) * tenths(random) / 10);
        ASSERT_TRUE(bounds.tick()) << "tick " << tick;
    }
}

TEST(FrameClockTest, ALateTickCatchesUpEveryFrameItMissed)
{
    constexpr uint32_t fps = 50;
    Vruta::FrameClock clock(fps);
    WallBounds bounds(clock, frame_of(fps));

    std::this_thread::sleep_for(frame_of(fps) * 11 / 2);
    ASSERT_TRUE(bounds.tick());
    EXPECT_GE(clock.current_position(), 5U);

    std::this_thread::sleep_for(frame_of(fps) * 6 / 10);
    ASSERT_TRUE(bounds.tick());
}

TEST(FrameClockTest, ATickBeforeTheFirstFrameBoundaryAdvancesNothing)
{
    constexpr uint32_t fps = 10;
    Vruta::FrameClock clock(fps);
    clock.reset();

    clock.tick();
    clock.tick();

    EXPECT_EQ(clock.current_position(), 0U);
}

TEST(FrameClockTest, TheNextFrameTimeIsTheNextBoundaryNotATickPlusAFrame)
{
    constexpr uint32_t fps = 10;
    Vruta::FrameClock clock(fps);
    WallBounds bounds(clock, frame_of(fps));

    std::this_thread::sleep_for(frame_of(fps) * 16 / 10);
    ASSERT_TRUE(bounds.tick());
    EXPECT_GE(clock.current_position(), 1U);
    EXPECT_TRUE(bounds.next_frame_is_on_the_grid());
}

TEST(FrameClockTest, AForcedTickAdvancesExactlyAndWallTimeCountsFromItAfterwards)
{
    constexpr uint32_t fps = 50;
    Vruta::FrameClock clock(fps);
    clock.reset();

    std::this_thread::sleep_for(frame_of(fps) * 7 / 2);
    clock.tick(2);
    const auto forced_at = Clock::now();
    EXPECT_EQ(clock.current_position(), 2U);

    clock.tick();
    EXPECT_EQ(clock.current_position(), 2U);

    std::this_thread::sleep_for(frame_of(fps) * 12 / 10);
    const auto before = Clock::now();
    clock.tick();
    const auto after = Clock::now();

    const auto most = 2 + static_cast<uint64_t>((after - forced_at + frame_of(fps)) / frame_of(fps));
    const auto least = 2 + static_cast<uint64_t>((before - forced_at) / frame_of(fps)) - 1;
    EXPECT_GE(clock.current_position(), least);
    EXPECT_LE(clock.current_position(), most);
    EXPECT_GE(clock.current_position(), 3U);
}

TEST(FrameClockTest, ResetStartsCountingAgainFromZero)
{
    constexpr uint32_t fps = 100;
    Vruta::FrameClock clock(fps);
    clock.reset();
    std::this_thread::sleep_for(frame_of(fps) * 5);
    clock.tick();
    ASSERT_GT(clock.current_position(), 0U);

    WallBounds bounds(clock, frame_of(fps));
    EXPECT_EQ(clock.current_position(), 0U);
    std::this_thread::sleep_for(frame_of(fps) * 3 / 2);
    EXPECT_TRUE(bounds.tick());
}

TEST(FrameClockTest, ALoopPacedByWaitingForTheNextFrameAdvancesEveryTickAndKeepsWallTime)
{
    constexpr uint32_t fps = 50;
    Vruta::FrameClock clock(fps);
    WallBounds bounds(clock, frame_of(fps));

    std::this_thread::sleep_for(frame_of(fps) * 11 / 10);
    ASSERT_TRUE(bounds.tick());
    clock.wait_for_next_frame();
    for (int tick = 0; tick < 50; ++tick) {
        const uint64_t before = clock.current_position();
        ASSERT_TRUE(bounds.tick()) << "tick " << tick;
        ASSERT_GE(clock.current_position(), before + 1) << "tick " << tick << " after waiting for the next frame";
        clock.wait_for_next_frame();
    }
}

TEST(FrameClockTest, TheMeasuredRateFollowsTheSpacingOfTheTicks)
{
    constexpr uint32_t fps = 100;
    Vruta::FrameClock clock(fps);
    auto previous = Clock::now();
    clock.reset();

    double slowest = fps;
    for (int tick = 0; tick < 40; ++tick) {
        std::this_thread::sleep_for(50ms);
        const auto before = Clock::now();
        clock.tick();
        const auto after = Clock::now();
        slowest = std::min(slowest, 1.0 / std::chrono::duration<double>(after - previous).count());
        previous = before;
    }

    EXPECT_GE(clock.get_measured_fps(), slowest);
    EXPECT_LT(clock.get_measured_fps(), 25.0) << "ticks at least 50 ms apart are at most 20 a second";
}

TEST(FrameClockTest, ForcedTicksAreExactAndAdditiveWhateverTheWallTime)
{
    Vruta::FrameClock clock(50);
    clock.reset();

    for (int tick = 0; tick < 10; ++tick) {
        clock.tick(1);
    }
    EXPECT_EQ(clock.current_position(), 10U);

    std::this_thread::sleep_for(frame_of(50) * 3);
    clock.tick(30);
    EXPECT_EQ(clock.current_position(), 40U);
}

TEST(FrameClockTest, ANewTargetRateCountsFramesOfTheNewRate)
{
    Vruta::FrameClock clock(10);
    clock.set_target_fps(100);
    ASSERT_EQ(clock.rate(), 100U);
    WallBounds bounds(clock, frame_of(100));

    for (int tick = 0; tick < 20; ++tick) {
        std::this_thread::sleep_for(frame_of(100) * 13 / 10);
        ASSERT_TRUE(bounds.tick()) << "tick " << tick;
    }
}

TEST(FrameClockTest, AnInvalidTargetRateIsRefusedAndTheOldOneKept)
{
    Vruta::FrameClock clock(60);

    EXPECT_THROW(clock.set_target_fps(0), std::runtime_error);
    EXPECT_THROW(clock.set_target_fps(1001), std::runtime_error);
    EXPECT_EQ(clock.rate(), 60U);
}

TEST(FrameClockTest, AStallWithoutTicksIsReportedLateAndATickClearsIt)
{
    constexpr uint32_t fps = 20;
    Vruta::FrameClock clock(fps);
    WallBounds bounds(clock, frame_of(fps));

    std::this_thread::sleep_for(frame_of(fps) * 11 / 10);
    ASSERT_TRUE(bounds.tick());
    std::this_thread::sleep_for(frame_of(fps) * 7 / 2);

    EXPECT_TRUE(clock.is_frame_late());
    EXPECT_GE(clock.get_frame_lag(), 2U);
    EXPECT_LE(clock.get_frame_lag(), 4U);
    EXPECT_EQ(clock.time_until_next_frame(), std::chrono::nanoseconds(0));

    ASSERT_TRUE(bounds.tick());
    EXPECT_FALSE(clock.is_frame_late());
    EXPECT_EQ(clock.get_frame_lag(), 0U);
    EXPECT_GT(clock.time_until_next_frame(), std::chrono::nanoseconds(0));
    EXPECT_LE(clock.time_until_next_frame(), frame_of(fps));
}

TEST(FrameClockTest, TheTimeIsThePositionOverTheRate)
{
    Vruta::FrameClock clock(40);
    clock.reset();
    clock.tick(30);

    EXPECT_DOUBLE_EQ(clock.current_time(), 30.0 / 40.0);
}

}
