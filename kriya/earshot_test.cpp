#include "gtest/gtest.h"
#include "../support/frame_scheduler.hpp"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/BufferProcessor.hpp"
#include "MayaFlux/Kriya/Earshot.hpp"
#include "MayaFlux/Yantra/Data/DataIO.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract }))

namespace MayaFlux::Test {
namespace {

    using Input = Yantra::Datum<std::vector<Kakshya::DataVariant>>;
    using Kriya::Earshot;

    double first_of(const Input& input)
    {
        return std::get<std::vector<double>>(input.data.front()).front();
    }

    /** Finishes only when told to. */
    struct Stepped {
        using input_type = Input;

        bool submit(const input_type& input)
        {
            if (refuse) {
                return false;
            }
            taken.push_back(first_of(input));
            busy = true;
            return true;
        }
        [[nodiscard]] bool ready() const { return !busy || finish_now; }
        std::optional<double> collect()
        {
            busy = false;
            finish_now = false;
            return taken.back();
        }

        std::vector<double> taken;
        bool busy {};
        bool finish_now {};
        bool refuse {};
    };

    struct Blocking {
        using input_type = Input;

        double apply_operation(const input_type& input)
        {
            if (first_of(input) < 0.0) {
                throw std::runtime_error("refused");
            }
            ran_on = std::this_thread::get_id();
            return first_of(input);
        }

        std::thread::id ran_on;
    };

    /** Stands for a context whose dispatch fails. */
    struct Unready {
        using input_type = Input;
        Portal::Graphics::FenceID dispatch_async(const input_type&) { return Portal::Graphics::INVALID_FENCE; }
        int collect_result() { return 0; }
    };

    class Counting : public Buffers::BufferProcessor {
    public:
        void processing_function(const std::shared_ptr<Buffers::Buffer>& buffer) override
        {
            auto& data = std::dynamic_pointer_cast<Buffers::AudioBuffer>(buffer)->get_data();
            std::ranges::fill(data, static_cast<double>(++runs));
        }

        int runs {};
    };

    static_assert(Kriya::SubmittableConsumer<Stepped>);
    static_assert(Kriya::BlockingConsumer<Blocking>);
    static_assert(Kriya::DispatchableConsumer<Unready>);

    class EarshotTest : public ::testing::Test {
    protected:
        void TearDown() override
        {
            earshot->stop();
        }

        /** One buffer cycle whose block is filled with its own number. */
        void hear(double value)
        {
            std::ranges::fill(source->get_data(), value);
            frames.scheduler->process_buffer_cycle_tasks();
        }

        void hear() { hear(static_cast<double>(heard_blocks++)); }

        void frame(int count = 1) { frames.tick(count); }

        void start()
        {
            earshot->start();
            frame();
            frames.scheduler->process_buffer_cycle_tasks();
        }

        [[nodiscard]] size_t block() const { return source->get_data().size(); }

        FrameScheduler frames;
        std::shared_ptr<Buffers::BufferManager> manager = std::make_shared<Buffers::BufferManager>();
        std::shared_ptr<Buffers::AudioBuffer> source = std::make_shared<Buffers::AudioBuffer>(0);
        std::shared_ptr<Earshot> earshot = std::make_shared<Earshot>(manager, frames.scheduler, source);
        int heard_blocks {};
    };

    TEST_F(EarshotTest, ABusyConsumerTakesLaterDeliveriesInOrderOnceItIsFree)
    {
        const auto consumer = std::make_shared<Stepped>();
        std::vector<double> results;
        earshot->hook(consumer, [&](double value) { results.push_back(value); });
        start();

        for (int i = 0; i < 3; ++i) {
            hear();
            frame();
        }
        EXPECT_EQ(consumer->taken, (std::vector<double> { 0.0 }));
        EXPECT_TRUE(results.empty());

        for (int i = 0; i < 3; ++i) {
            consumer->finish_now = true;
            frame();
        }

        EXPECT_EQ(results, (std::vector<double> { 0.0, 1.0, 2.0 }));
        EXPECT_EQ(earshot->dropped(), 0U);
    }

    TEST_F(EarshotTest, APileUpDropsTheOldestWaitingAndCountsThem)
    {
        const auto consumer = std::make_shared<Stepped>();
        earshot->hook(consumer, [](double) { });
        start();

        const int total = static_cast<int>(Earshot::k_backlog) + 5;
        for (int i = 0; i < total; ++i) {
            hear();
            frame();
        }
        consumer->finish_now = true;
        frame();

        EXPECT_EQ(earshot->dropped(), 4U);
        ASSERT_EQ(consumer->taken.size(), 2U);
        EXPECT_EQ(consumer->taken[1], 5.0);
    }

    TEST_F(EarshotTest, ARefusedSubmissionOrDispatchIsCountedAndDoesNotStallWhatFollows)
    {
        const auto consumer = std::make_shared<Stepped>();
        consumer->refuse = true;
        earshot->hook(consumer, [](double) { });
        earshot->hook(std::make_shared<Unready>(), [](int) { FAIL() << "nothing was dispatched"; });
        start();

        hear();
        frame(2);
        consumer->refuse = false;
        hear();
        frame(2);

        EXPECT_EQ(consumer->taken, (std::vector<double> { 1.0 }));
        EXPECT_EQ(earshot->dropped(), 3U);
    }

    TEST_F(EarshotTest, ABlockingOperationRunsElsewhereAndAFailedRunDoesNotStallTheNext)
    {
        const auto operation = std::make_shared<Blocking>();
        std::vector<double> results;
        std::thread::id handled_on;
        earshot->hook(operation, [&](double value) {
            results.push_back(value);
            handled_on = std::this_thread::get_id();
        });
        start();

        hear(-1.0);
        frame();
        hear(7.0);
        for (int i = 0; i < 2000 && results.empty(); ++i) {
            frame();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        EXPECT_EQ(results, (std::vector<double> { 7.0 }));
        EXPECT_NE(operation->ran_on, std::this_thread::get_id());
        EXPECT_EQ(handled_on, std::this_thread::get_id());
    }

    TEST_F(EarshotTest, ASpanArrivesWholeOnceAfterTheConditionStopsWithWhereItBegan)
    {
        bool open = false;
        std::vector<std::vector<double>> spans;
        std::vector<uint64_t> starts;
        earshot->capture().until_condition([&open] { return open; });
        earshot->on_span([&](std::span<const double> samples, uint64_t first) {
            spans.emplace_back(samples.begin(), samples.end());
            starts.push_back(first);
        });
        start();

        hear(0.0);
        open = true;
        hear(1.0);
        frame();
        frame(3);
        hear(2.0);
        frame();
        EXPECT_TRUE(spans.empty());

        open = false;
        hear(3.0);
        frame(3);

        ASSERT_EQ(spans.size(), 1U);
        ASSERT_EQ(spans[0].size(), 2 * block());
        EXPECT_EQ(spans[0].front(), 1.0);
        EXPECT_EQ(spans[0].back(), 2.0);
        EXPECT_EQ(starts[0] % block(), 0U);
        EXPECT_GE(starts[0], block());
    }

    TEST_F(EarshotTest, ShortSpansWithinOneFrameStaySeparateAndALongOneIsCutAtTheLimit)
    {
        bool open = false;
        std::vector<size_t> sizes;
        earshot->capture().until_condition([&open] { return open; });
        const double two_blocks = 2.0 * static_cast<double>(Buffers::AudioBuffer(0).get_data().size()) / 48000.0;
        earshot->on_span([&](std::span<const double> samples, uint64_t) { sizes.push_back(samples.size()); }, two_blocks);
        start();

        for (const bool state : { true, false, true, true, true, true, true, false }) {
            open = state;
            hear();
        }
        frame(4);

        EXPECT_EQ(sizes, (std::vector<size_t> { block(), 2 * block(), 2 * block(), block() }));
    }

    TEST_F(EarshotTest, ASpanCanFeedAConsumer)
    {
        bool open = true;
        const auto consumer = std::make_shared<Stepped>();
        earshot->capture().until_condition([&open] { return open; });
        earshot->on_span(consumer, [](double) { });
        start();

        hear(4.0);
        frame();
        EXPECT_TRUE(consumer->taken.empty());
        open = false;
        hear(5.0);
        frame(2);

        EXPECT_EQ(consumer->taken, (std::vector<double> { 4.0 }));
    }

    TEST_F(EarshotTest, ASpanWithoutAConditionIsRefusedAndNothingStarts)
    {
        earshot->on_span([](std::span<const double>, uint64_t) { });

        EXPECT_THROW(earshot->start(), std::invalid_argument);
        EXPECT_FALSE(earshot->is_listening());
        EXPECT_THROW(earshot->on_span([](std::span<const double>, uint64_t) { }, 0.0), std::invalid_argument);
    }

    TEST_F(EarshotTest, StopEndsDeliveryAndNeitherItNorTheHooksCanBeUsedAgain)
    {
        const auto consumer = std::make_shared<Stepped>();
        earshot->hook(consumer, [](double) { });
        start();
        earshot->stop();
        earshot->stop();
        hear();
        frame(3);

        EXPECT_TRUE(consumer->taken.empty());
        EXPECT_THROW(earshot->start(), std::logic_error);
        EXPECT_THROW(earshot->hook(consumer, [](double) { }), std::logic_error);
    }

    TEST_F(EarshotTest, AHandlerMayStopTheEarshotThatCalledIt)
    {
        const auto consumer = std::make_shared<Stepped>();
        earshot->hook(consumer, [this](double) { earshot->stop(); });
        start();
        hear();
        frame();
        consumer->finish_now = true;
        hear();
        frame(3);

        EXPECT_FALSE(earshot->is_listening());
        EXPECT_EQ(consumer->taken.size(), 1U);
    }

    TEST_F(EarshotTest, ABufferNothingElseProcessesIsRunBeforeEachReadWhenAsked)
    {
        source->set_default_processor(std::make_shared<Counting>());
        const auto consumer = std::make_shared<Stepped>();
        earshot->capture().on_capture_processing();
        earshot->hook(consumer, [](double) { });
        start();

        frames.scheduler->process_buffer_cycle_tasks();
        frame(2);

        ASSERT_EQ(consumer->taken.size(), 1U);
        EXPECT_GT(consumer->taken.front(), 0.0);
    }

} // namespace
} // namespace MayaFlux::Test
