#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#if defined(MAYAFLUX_PLATFORM_LINUX) || defined(MAYAFLUX_PLATFORM_MACOS)

#include <chrono>
#include <csignal>
#include <unistd.h>

#include "MayaFlux/Core/Backends/System/SystemBackend.hpp"
#include "MayaFlux/Portal/System/System.hpp"

#ifdef MAYAFLUX_PLATFORM_LINUX
#include "MayaFlux/Core/Backends/System/DBusBackend.hpp"
#endif

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using namespace std::chrono_literals;
    using Core::SystemMessage;
    using Disposition = struct sigaction;

    constexpr std::array k_quit_numbers { SIGINT, SIGTERM, SIGHUP };
    constexpr std::array k_handled_numbers { SIGINT, SIGTERM, SIGHUP, SIGUSR1, SIGUSR2, SIGCONT };

    std::atomic<int> s_absorbed { 0 };

    void absorb_signal(int) { s_absorbed.fetch_add(1); }

    Disposition disposition_of(int signal_number)
    {
        Disposition found {};
        sigaction(signal_number, nullptr, &found);
        return found;
    }

    void set_disposition(int signal_number, void (*handler)(int))
    {
        Disposition wanted {};
        sigemptyset(&wanted.sa_mask);
        wanted.sa_handler = handler;
        sigaction(signal_number, &wanted, nullptr);
    }

    template <typename Predicate>
    bool within_deadline(Predicate predicate)
    {
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (std::chrono::steady_clock::now() < deadline) {
            if (predicate()) {
                return true;
            }
            std::this_thread::sleep_for(1ms);
        }
        return predicate();
    }

    bool send_to_the_previous_handler(int signal_number)
    {
        const int before = s_absorbed.load();
        kill(getpid(), signal_number);
        return within_deadline([before] { return s_absorbed.load() > before; });
    }

    using Count = std::shared_ptr<std::atomic<int>>;

    Count make_count() { return std::make_shared<std::atomic<int>>(0); }

    std::function<void()> count_into(const Count& count)
    {
        return [count] { count->fetch_add(1); };
    }

    bool reaches(const Count& count, int target)
    {
        return within_deadline([&] { return count->load() >= target; });
    }

    /**
     * Every signal a message comes from is given a handler that only counts, so a signal the
     * backend does not take can never end the test process.
     */
    class SystemMessageTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            for (size_t i = 0; i < k_handled_numbers.size(); ++i) {
                original[i] = disposition_of(k_handled_numbers[i]);
                set_disposition(k_handled_numbers[i], absorb_signal);
            }
            s_absorbed.store(0);
        }

        void TearDown() override
        {
            for (size_t i = 0; i < k_handled_numbers.size(); ++i) {
                sigaction(k_handled_numbers[i], &original[i], nullptr);
            }
        }

        static void expect_previous_handlers_back()
        {
            for (const int signal_number : k_handled_numbers) {
                EXPECT_EQ(disposition_of(signal_number).sa_handler, absorb_signal) << "signal " << signal_number;
            }
        }

        std::array<Disposition, k_handled_numbers.size()> original {};
    };

    class SystemMessageSignalTest : public SystemMessageTest, public ::testing::WithParamInterface<int> {
    protected:
        [[nodiscard]] static int another() { return GetParam() == SIGTERM ? SIGINT : SIGTERM; }
    };

    TEST_P(SystemMessageSignalTest, EverySendIsReportedAndNeverReachesThePreviousHandler)
    {
        auto backend = Portal::System::create_backend();
        const auto heard = make_count();
        ASSERT_TRUE(backend->watch(SystemMessage::QUIT, count_into(heard)));

        for (int round = 1; round <= 3; ++round) {
            ASSERT_EQ(kill(getpid(), GetParam()), 0);
            ASSERT_TRUE(reaches(heard, round)) << "send " << round << " was lost";
        }
        EXPECT_EQ(s_absorbed.load(), 0);
    }

    TEST_P(SystemMessageSignalTest, NothingIsReportedAfterUnwatch)
    {
        auto backend = Portal::System::create_backend();
        const auto heard = make_count();
        ASSERT_TRUE(backend->watch(SystemMessage::QUIT, count_into(heard)));
        backend->unwatch(SystemMessage::QUIT);

        ASSERT_TRUE(send_to_the_previous_handler(GetParam()));
        std::this_thread::sleep_for(50ms);
        EXPECT_EQ(heard->load(), 0);
    }

    TEST_P(SystemMessageSignalTest, AnIgnoredSignalStaysIgnoredWhileTheOthersAreHeard)
    {
        set_disposition(GetParam(), SIG_IGN);
        auto backend = Portal::System::create_backend();
        const auto heard = make_count();
        ASSERT_TRUE(backend->watch(SystemMessage::QUIT, count_into(heard)));
        EXPECT_EQ(disposition_of(GetParam()).sa_handler, SIG_IGN);

        ASSERT_EQ(kill(getpid(), GetParam()), 0);
        std::this_thread::sleep_for(50ms);
        EXPECT_EQ(heard->load(), 0);

        ASSERT_EQ(kill(getpid(), another()), 0);
        EXPECT_TRUE(reaches(heard, 1));

        backend->unwatch(SystemMessage::QUIT);
        EXPECT_EQ(disposition_of(GetParam()).sa_handler, SIG_IGN);
        EXPECT_EQ(disposition_of(another()).sa_handler, absorb_signal);
    }

    INSTANTIATE_TEST_SUITE_P(QuitNumbers, SystemMessageSignalTest,
        ::testing::Values(SIGINT, SIGTERM, SIGHUP),
        [](const auto& info) {
            return std::string(info.param == SIGINT ? "Interrupt" : info.param == SIGTERM ? "Terminate" : "Hangup");
        });

#ifdef MAYAFLUX_PLATFORM_LINUX
    TEST_F(SystemMessageTest, WithEveryQuitSignalIgnoredNothingIsHeardOrClaimed)
    {
        for (const int signal_number : k_quit_numbers) {
            set_disposition(signal_number, SIG_IGN);
        }
        auto deaf = Portal::System::create_backend();
        EXPECT_FALSE(deaf->watch(SystemMessage::QUIT, [] { }));

        for (const int signal_number : k_quit_numbers) {
            EXPECT_EQ(disposition_of(signal_number).sa_handler, SIG_IGN);
            set_disposition(signal_number, absorb_signal);
        }
        auto next = Portal::System::create_backend();
        EXPECT_TRUE(next->watch(SystemMessage::QUIT, [] { }));
    }
#endif

    TEST_F(SystemMessageTest, UnwatchPutsBackFlagsAndMaskAndNotOnlyTheHandler)
    {
        Disposition exact {};
        sigemptyset(&exact.sa_mask);
        sigaddset(&exact.sa_mask, SIGUSR1);
        exact.sa_handler = absorb_signal;
        exact.sa_flags = SA_NODEFER;
        ASSERT_EQ(sigaction(SIGTERM, &exact, nullptr), 0);
        set_disposition(SIGHUP, SIG_DFL);

        auto backend = Portal::System::create_backend();
        ASSERT_TRUE(backend->watch(SystemMessage::QUIT, [] { }));
        backend->unwatch(SystemMessage::QUIT);

        const auto restored = disposition_of(SIGTERM);
        EXPECT_EQ(restored.sa_handler, absorb_signal);
        EXPECT_NE(restored.sa_flags & SA_NODEFER, 0);
        EXPECT_EQ(sigismember(&restored.sa_mask, SIGUSR1), 1);
        EXPECT_EQ(disposition_of(SIGHUP).sa_handler, SIG_DFL);
    }

    TEST_F(SystemMessageTest, ASecondWatchReplacesTheCallbackAndKeepsTheOriginalHandlers)
    {
        auto backend = Portal::System::create_backend();
        const auto first = make_count();
        const auto second = make_count();
        ASSERT_TRUE(backend->watch(SystemMessage::QUIT, count_into(first)));
        ASSERT_TRUE(backend->watch(SystemMessage::QUIT, count_into(second)));

        ASSERT_EQ(kill(getpid(), SIGTERM), 0);
        ASSERT_TRUE(reaches(second, 1));
        std::this_thread::sleep_for(50ms);
        EXPECT_EQ(first->load(), 0);

        backend->unwatch(SystemMessage::QUIT);
        expect_previous_handlers_back();
    }

    TEST_F(SystemMessageTest, UnwatchingWhatIsNotWatchedChangesNothing)
    {
        auto backend = Portal::System::create_backend();
        backend->unwatch(SystemMessage::QUIT);
        backend->unwatch(SystemMessage::QUIT);
        expect_previous_handlers_back();

        ASSERT_TRUE(backend->watch(SystemMessage::QUIT, [] { }));
        backend->unwatch(SystemMessage::QUIT);
        backend->unwatch(SystemMessage::QUIT);
        expect_previous_handlers_back();
    }

    TEST_F(SystemMessageTest, UnwatchDoesNotReturnWhileTheCallbackRuns)
    {
        auto backend = Portal::System::create_backend();
        const auto entered = make_count();
        const auto finished = make_count();
        ASSERT_TRUE(backend->watch(SystemMessage::QUIT, [entered, finished] {
            entered->fetch_add(1);
            std::this_thread::sleep_for(200ms);
            finished->fetch_add(1);
        }));

        ASSERT_EQ(kill(getpid(), SIGTERM), 0);
        ASSERT_TRUE(reaches(entered, 1));
        backend->unwatch(SystemMessage::QUIT);
        EXPECT_EQ(finished->load(), 1);
    }

    TEST_F(SystemMessageTest, ASecondBackendIsRefusedAndCannotDisturbTheFirst)
    {
        auto holder = Portal::System::create_backend();
        const auto held = make_count();
        const auto refused = make_count();
        ASSERT_TRUE(holder->watch(SystemMessage::QUIT, count_into(held)));

        {
            auto late = Portal::System::create_backend();
            EXPECT_FALSE(late->watch(SystemMessage::QUIT, count_into(refused)));
            late->unwatch(SystemMessage::QUIT);
        }

        ASSERT_EQ(kill(getpid(), SIGINT), 0);
        EXPECT_TRUE(reaches(held, 1));
        EXPECT_EQ(refused->load(), 0);
        EXPECT_EQ(s_absorbed.load(), 0);

        holder->unwatch(SystemMessage::QUIT);
        auto next = Portal::System::create_backend();
        EXPECT_TRUE(next->watch(SystemMessage::QUIT, [] { }));
    }

    TEST_F(SystemMessageTest, DestroyingAWatchingBackendRestoresTheHandlersAndFreesTheMessage)
    {
        {
            auto backend = Portal::System::create_backend();
            ASSERT_TRUE(backend->watch(SystemMessage::QUIT, [] { }));
        }
        expect_previous_handlers_back();
        EXPECT_TRUE(send_to_the_previous_handler(SIGTERM));

        auto next = Portal::System::create_backend();
        EXPECT_TRUE(next->watch(SystemMessage::QUIT, [] { }));
    }

    TEST_F(SystemMessageTest, ListeningNeedsNoInitializeAndOutlivesShutdown)
    {
        auto backend = Portal::System::create_backend();
        ASSERT_FALSE(backend->is_initialized());
        const auto heard = make_count();
        ASSERT_TRUE(backend->watch(SystemMessage::QUIT, count_into(heard)));
        backend->shutdown();

        ASSERT_EQ(kill(getpid(), SIGTERM), 0);
        EXPECT_TRUE(reaches(heard, 1));
    }

    TEST_F(SystemMessageTest, SignalsArrivingWhileListeningStartsAndStopsAreSafe)
    {
        auto backend = Portal::System::create_backend();
        const auto heard = make_count();

        std::jthread storm([](const std::stop_token& stop) {
            while (!stop.stop_requested()) {
                kill(getpid(), SIGTERM);
                std::this_thread::sleep_for(50us);
            }
        });

        for (int round = 0; round < 300; ++round) {
            ASSERT_TRUE(backend->watch(SystemMessage::QUIT, count_into(heard))) << "round " << round;
            backend->unwatch(SystemMessage::QUIT);
        }
        storm = {};

        std::this_thread::sleep_for(50ms);
        const int settled = heard->load();
        ASSERT_TRUE(send_to_the_previous_handler(SIGTERM));
        std::this_thread::sleep_for(50ms);
        EXPECT_EQ(heard->load(), settled);
        expect_previous_handlers_back();
    }

    using Carried = std::pair<int, SystemMessage>;

    class SystemMessageCarriedTest : public SystemMessageTest, public ::testing::WithParamInterface<Carried> { };

    TEST_P(SystemMessageCarriedTest, IsHeardByItsOwnListenerAndNoOther)
    {
        const auto [signal_number, message] = GetParam();
        auto backend = Portal::System::create_backend();
        const auto own = make_count();
        const auto quit = make_count();
        ASSERT_TRUE(backend->watch(message, count_into(own)));
        ASSERT_TRUE(backend->watch(SystemMessage::QUIT, count_into(quit)));

        ASSERT_EQ(kill(getpid(), signal_number), 0);
        ASSERT_TRUE(reaches(own, 1));
        std::this_thread::sleep_for(50ms);
        EXPECT_EQ(quit->load(), 0);

        ASSERT_EQ(kill(getpid(), SIGTERM), 0);
        ASSERT_TRUE(reaches(quit, 1));
        EXPECT_EQ(own->load(), 1);
        EXPECT_EQ(s_absorbed.load(), 0);
    }

    TEST_P(SystemMessageCarriedTest, UnwatchingItLeavesQuitListening)
    {
        const auto [signal_number, message] = GetParam();
        auto backend = Portal::System::create_backend();
        const auto own = make_count();
        const auto quit = make_count();
        ASSERT_TRUE(backend->watch(message, count_into(own)));
        ASSERT_TRUE(backend->watch(SystemMessage::QUIT, count_into(quit)));
        backend->unwatch(message);

        ASSERT_TRUE(send_to_the_previous_handler(signal_number));
        EXPECT_EQ(own->load(), 0);

        ASSERT_EQ(kill(getpid(), SIGTERM), 0);
        EXPECT_TRUE(reaches(quit, 1));
    }

    TEST_P(SystemMessageCarriedTest, AnIgnoredSignalIsNotHeard)
    {
        const auto [signal_number, message] = GetParam();
        set_disposition(signal_number, SIG_IGN);
        auto backend = Portal::System::create_backend();
        const auto own = make_count();

        EXPECT_FALSE(backend->watch(message, count_into(own)));
        EXPECT_EQ(disposition_of(signal_number).sa_handler, SIG_IGN);
        ASSERT_EQ(kill(getpid(), signal_number), 0);
        std::this_thread::sleep_for(50ms);
        EXPECT_EQ(own->load(), 0);
    }

    INSTANTIATE_TEST_SUITE_P(Carried, SystemMessageCarriedTest,
        ::testing::Values(
            Carried { SIGUSR1, SystemMessage::USER1 },
            Carried { SIGUSR2, SystemMessage::USER2 },
            Carried { SIGCONT, SystemMessage::RESUMED }),
        [](const auto& info) {
            return std::string(info.param.first == SIGUSR1 ? "User1" : info.param.first == SIGUSR2 ? "User2" : "Resumed");
        });

    TEST_F(SystemMessageTest, DifferentBackendsMayHearDifferentMessages)
    {
        auto quitting = Portal::System::create_backend();
        auto user = Portal::System::create_backend();
        const auto quit = make_count();
        const auto own = make_count();
        ASSERT_TRUE(quitting->watch(SystemMessage::QUIT, count_into(quit)));
        ASSERT_TRUE(user->watch(SystemMessage::USER1, count_into(own)));

        ASSERT_EQ(kill(getpid(), SIGUSR1), 0);
        ASSERT_EQ(kill(getpid(), SIGTERM), 0);
        EXPECT_TRUE(reaches(own, 1));
        EXPECT_TRUE(reaches(quit, 1));
    }

    TEST_F(SystemMessageTest, PortalListeningBeforeInitializeIsRefusedAndTouchesNothing)
    {
        ASSERT_FALSE(Portal::System::is_initialized());
        EXPECT_FALSE(Portal::System::watch(SystemMessage::USER1, [] { }));
        Portal::System::unwatch(SystemMessage::USER1);
        expect_previous_handlers_back();
    }

    class SystemPipeTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            original = disposition_of(SIGPIPE);
            set_disposition(SIGPIPE, SIG_DFL);
        }

        void TearDown() override { sigaction(SIGPIPE, &original, nullptr); }

        Disposition original {};
    };

    TEST_F(SystemPipeTest, IsCaughtAndNotIgnoredFromInitializeToShutdown)
    {
        auto backend = Portal::System::create_backend();
        static_cast<void>(backend->initialize());
        static_cast<void>(backend->initialize());
        EXPECT_NE(disposition_of(SIGPIPE).sa_handler, SIG_DFL);
        EXPECT_NE(disposition_of(SIGPIPE).sa_handler, SIG_IGN);

        backend->shutdown();
        EXPECT_EQ(disposition_of(SIGPIPE).sa_handler, SIG_DFL);
    }

    TEST_F(SystemPipeTest, DestroyingAnInitializedBackendGivesTheDefaultBack)
    {
        {
            auto backend = Portal::System::create_backend();
            static_cast<void>(backend->initialize());
        }
        EXPECT_EQ(disposition_of(SIGPIPE).sa_handler, SIG_DFL);
    }

    TEST_F(SystemPipeTest, ABackendThatNeverInitializedTakesNothingAway)
    {
        auto holder = Portal::System::create_backend();
        static_cast<void>(holder->initialize());
        {
            auto idle = Portal::System::create_backend();
            idle->shutdown();
        }
        EXPECT_NE(disposition_of(SIGPIPE).sa_handler, SIG_DFL);
    }

    TEST_F(SystemPipeTest, WhatTheProgramAlreadySetIsKept)
    {
        for (const auto handler : { SIG_IGN, &absorb_signal }) {
            set_disposition(SIGPIPE, handler);
            auto backend = Portal::System::create_backend();
            static_cast<void>(backend->initialize());
            EXPECT_EQ(disposition_of(SIGPIPE).sa_handler, handler);
            backend->shutdown();
            EXPECT_EQ(disposition_of(SIGPIPE).sa_handler, handler);
        }
    }

    TEST_F(SystemPipeTest, AHandlerSetAfterInitializeSurvivesShutdown)
    {
        auto backend = Portal::System::create_backend();
        static_cast<void>(backend->initialize());
        set_disposition(SIGPIPE, absorb_signal);
        backend->shutdown();
        EXPECT_EQ(disposition_of(SIGPIPE).sa_handler, absorb_signal);
    }

    TEST(SystemPipeDeathTest, AWriteToAClosedPipeFailsInsteadOfEndingTheProcess)
    {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(
            {
                set_disposition(SIGPIPE, SIG_DFL);
                auto backend = Portal::System::create_backend();
                static_cast<void>(backend->initialize());
                int ends[2] {};
                if (::pipe(ends) != 0) {
                    std::_Exit(2);
                }
                ::close(ends[0]);
                const auto written = ::write(ends[1], "x", 1);
                const int failure = errno;
                std::_Exit(written == -1 && failure == EPIPE ? 0 : 1);
            },
            ::testing::ExitedWithCode(0), "");
    }

#ifdef MAYAFLUX_PLATFORM_LINUX

    TEST_F(SystemPipeTest, AMovedBackendTakesThePipeHandlerWithIt)
    {
        std::optional<Core::DBusBackend> target;
        {
            Core::DBusBackend source;
            static_cast<void>(source.initialize());
            target.emplace(std::move(source));
        }
        EXPECT_NE(disposition_of(SIGPIPE).sa_handler, SIG_DFL);
        target.reset();
        EXPECT_EQ(disposition_of(SIGPIPE).sa_handler, SIG_DFL);
    }

    size_t open_descriptors()
    {
        return static_cast<size_t>(std::distance(
            std::filesystem::directory_iterator("/proc/self/fd"), std::filesystem::directory_iterator {}));
    }

    TEST_F(SystemMessageTest, RepeatedAndRefusedListeningLeaksNoDescriptor)
    {
        auto holder = Portal::System::create_backend();
        auto late = Portal::System::create_backend();
        const size_t before = open_descriptors();

        for (int round = 0; round < 100; ++round) {
            ASSERT_TRUE(holder->watch(SystemMessage::QUIT, [] { }));
            EXPECT_FALSE(late->watch(SystemMessage::QUIT, [] { }));
            holder->unwatch(SystemMessage::QUIT);
        }
        EXPECT_EQ(open_descriptors(), before);
    }

    TEST_F(SystemMessageTest, AMovedBackendKeepsListeningAfterItsSourceIsDestroyed)
    {
        const auto heard = make_count();
        std::optional<Core::DBusBackend> target;
        {
            Core::DBusBackend source;
            ASSERT_TRUE(source.watch(SystemMessage::QUIT, count_into(heard)));
            target.emplace(std::move(source));
        }

        ASSERT_EQ(kill(getpid(), SIGTERM), 0);
        EXPECT_TRUE(reaches(heard, 1));

        target.reset();
        expect_previous_handlers_back();
    }

    TEST_F(SystemMessageTest, AssigningOverAWatchingBackendStopsItsListening)
    {
        const auto heard = make_count();
        Core::DBusBackend watching;
        ASSERT_TRUE(watching.watch(SystemMessage::QUIT, count_into(heard)));

        watching = Core::DBusBackend {};

        expect_previous_handlers_back();
        ASSERT_TRUE(send_to_the_previous_handler(SIGTERM));
        EXPECT_EQ(heard->load(), 0);
    }

#endif

} // namespace
} // namespace MayaFlux::Test

#endif
