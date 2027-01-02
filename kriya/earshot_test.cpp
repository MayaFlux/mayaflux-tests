#include "../support/frame_scheduler.hpp"
#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/BufferProcessor.hpp"
#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Kakshya/Source/StreamSlice.hpp"
#include "MayaFlux/Kriya/Earshot.hpp"
#include "MayaFlux/Yantra/Analyzers/EnergyAnalyzer.hpp"
#include "MayaFlux/Yantra/ComputePipeline.hpp"
#include "MayaFlux/Yantra/FunctionalOperation.hpp"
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

    using Stretches = std::vector<std::pair<uint64_t, uint64_t>>;

    /** [first, end) of every region, in order. */
    Stretches spans_of(const Kakshya::RegionGroup& group)
    {
        Stretches out;
        for (const auto& region : group.regions) {
            out.emplace_back(region.start_coordinates[0], region.end_coordinates[0] + 1);
        }
        return out;
    }

    /** A filled mono stream whose frame n holds n. */
    std::shared_ptr<Kakshya::DynamicSoundStream> ramp(size_t frames)
    {
        std::vector<double> values(frames);
        std::iota(values.begin(), values.end(), 0.0);
        auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
        stream->write_frames(std::vector<std::span<const double>> { values }, 0);
        return stream;
    }

    /** Finishes at once and keeps what each delivery held and said about itself. */
    struct Noting {
        using input_type = Input;

        bool submit(const input_type& input)
        {
            taken.push_back(std::get<std::vector<double>>(input.data.front()));
            const auto* heard = input.facets.get(Kriya::heard_regions());
            carried.push_back(heard ? spans_of(*heard) : Stretches {});
            return true;
        }
        [[nodiscard]] bool ready() const { return true; }
        std::optional<int> collect() { return 0; }

        std::vector<std::vector<double>> taken;
        std::vector<Stretches> carried;
    };

    /** Has process and names no input_type, as a grammar does. */
    struct Processing {
        double process(const Input& input) { return first_of(input); }
    };

    /** Stands for a context whose dispatch fails. */
    struct Unready {
        using input_type = Input;
        Core::TimelinePoint dispatch_async(const input_type&) { return {}; }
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

    /** Takes the heard stream itself. */
    struct Contained {
        using input_type = Yantra::ContainerIO;

        bool submit(const input_type& input)
        {
            streams.push_back(std::dynamic_pointer_cast<Kakshya::DynamicSoundStream>(input.data));
            records.push_back(input.facets.get(Kriya::heard_from()));
            return true;
        }
        [[nodiscard]] bool ready() const { return true; }
        std::optional<int> collect() { return 0; }

        std::vector<std::shared_ptr<Kakshya::DynamicSoundStream>> streams;
        std::vector<std::shared_ptr<Kakshya::DynamicSoundStream>> records;
    };

    /** Takes what was heard as regions of its stream. */
    struct Regioned {
        using input_type = Yantra::RegionGroupIO;

        bool submit(const input_type& input)
        {
            covered.push_back(spans_of(input.data));
            frames_held.push_back(input.get_container() ? input.get_container()->get_num_frames() : 0);
            return true;
        }
        [[nodiscard]] bool ready() const { return true; }
        std::optional<int> collect() { return 0; }

        std::vector<Stretches> covered;
        std::vector<uint64_t> frames_held;
    };

    std::vector<double> samples_in(const std::shared_ptr<Kakshya::DynamicSoundStream>& stream, uint32_t channel = 0)
    {
        std::vector<double> out(stream->get_num_frames());
        stream->get_channel_frames(std::span<double>(out), channel, 0);
        return out;
    }

    static_assert(Kriya::EarshotConsumer<Contained>);
    static_assert(Kriya::EarshotConsumer<Regioned>);
    static_assert(Kriya::EarshotConsumer<Yantra::ContainerEnergyAnalyzer>);

    static_assert(Kriya::SubmittableConsumer<Stepped>);
    static_assert(Kriya::BlockingConsumer<Blocking>);
    static_assert(Kriya::DispatchableConsumer<Unready>);
    static_assert(Kriya::BlockingConsumer<Processing>);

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

    /** A submittable consumer that takes its time and keeps every sample it is given. */
    struct SlowListener {
        using input_type = Yantra::Datum<std::vector<Kakshya::DataVariant>>;

        bool submit(const input_type& heard)
        {
            const auto& samples = std::get<std::vector<double>>(heard.data.front());
            taken.insert(taken.end(), samples.begin(), samples.end());
            parts.push_back(samples.size());
            regions.push_back(heard.facets.get(Kriya::heard_regions())->regions.size());
            done = false;
            return true;
        }
        [[nodiscard]] bool ready() const { return done; }
        std::optional<int> collect() { return 0; }

        std::vector<double> taken;
        std::vector<size_t> parts;
        std::vector<size_t> regions;
        bool done { true };
    };

    TEST_F(EarshotTest, ACutThatKeepsAllGivesASlowConsumerEverythingItMissedInOnePart)
    {
        const auto slow = std::make_shared<SlowListener>();
        const auto beside = std::make_shared<SlowListener>();
        earshot->hook(slow, [](int) { });
        earshot->hook(beside, [](int) { });
        beside->done = true;
        earshot->keep_all();
        start();
        EXPECT_THROW(earshot->keep_all(), std::logic_error);

        const int total = static_cast<int>(Earshot::k_backlog) + 12;
        for (int i = 0; i < total; ++i) {
            hear();
            frame();
            beside->done = true;
        }
        slow->done = true;
        frame(2);

        EXPECT_EQ(earshot->dropped(), 0U);
        ASSERT_EQ(slow->parts.size(), 2U) << "the first, and all that waited";
        EXPECT_EQ(slow->parts[1], slow->parts[0] * static_cast<size_t>(total - 1));
        EXPECT_EQ(slow->regions, (std::vector<size_t> { 1, static_cast<size_t>(total - 1) }));
        EXPECT_EQ(slow->taken, beside->taken) << "the same sound as one that kept up";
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

    TEST_F(EarshotTest, ADeliveryThatSpansARefusedBlockSaysBothStretches)
    {
        bool open = true;
        const auto consumer = std::make_shared<Noting>();
        std::vector<Stretches> handled;
        earshot->capture().until_condition([&open] { return open; });
        earshot->hook(consumer, [&](int, const Kakshya::RegionGroup& from) { handled.push_back(spans_of(from)); });
        start();

        for (const bool state : { true, false, true }) {
            open = state;
            hear();
        }
        frame(3);

        ASSERT_EQ(consumer->carried.size(), 1U);
        const auto& stretches = consumer->carried[0];
        ASSERT_EQ(stretches.size(), 2U);
        EXPECT_EQ(stretches[0].second - stretches[0].first, block());
        EXPECT_EQ(stretches[1].first - stretches[0].second, block());
        EXPECT_EQ(stretches[1].second - stretches[1].first, block());
        ASSERT_EQ(handled.size(), 1U);
        EXPECT_EQ(handled[0], stretches);
    }

    TEST_F(EarshotTest, OverlappingWindowsArePlacedAHopApart)
    {
        const auto consumer = std::make_shared<Noting>();
        const auto window = static_cast<uint32_t>(block());
        earshot->capture().with_window(window, 0.5F);
        earshot->hook(consumer, [](int) { });
        start();

        hear();
        hear();
        hear();
        frame(8);

        ASSERT_GE(consumer->carried.size(), 3U);
        for (size_t i = 1; i < consumer->carried.size(); ++i) {
            ASSERT_EQ(consumer->carried[i].size(), 1U);
            EXPECT_EQ(consumer->carried[i][0].first - consumer->carried[i - 1][0].first, window / 2);
            EXPECT_EQ(consumer->carried[i][0].second - consumer->carried[i][0].first, window);
        }
    }

    TEST_F(EarshotTest, ASliceCutHearsItsStreamAndNotTheSourceAndEndsWithIt)
    {
        const size_t size = block();
        const auto stream = ramp(8 * size);
        const auto consumer = std::make_shared<Noting>();
        static_cast<void>(earshot->capture(1, Kakshya::StreamSlice::from_frame_range(stream, 2 * size, 4 * size - 1)));
        earshot->hook(consumer, [](int) { }, 1);
        start();

        for (int i = 0; i < 6; ++i) {
            hear(-1.0);
            frame(2);
        }

        std::vector<double> heard;
        Stretches stretches;
        for (size_t i = 0; i < consumer->taken.size(); ++i) {
            heard.insert(heard.end(), consumer->taken[i].begin(), consumer->taken[i].end());
            stretches.insert(stretches.end(), consumer->carried[i].begin(), consumer->carried[i].end());
        }
        ASSERT_EQ(heard.size(), 2 * size);
        EXPECT_EQ(heard.front(), static_cast<double>(2 * size));
        EXPECT_EQ(heard.back(), static_cast<double>(4 * size - 1));
        ASSERT_FALSE(stretches.empty());
        EXPECT_EQ(stretches.front().first, 2 * size);
        EXPECT_EQ(stretches.back().second, 4 * size);
    }

    TEST_F(EarshotTest, ALoopingSliceThatWrapsInsideABlockSaysBothEndsOfTheWrap)
    {
        const size_t size = block();
        const auto stream = ramp(8 * size);
        const auto consumer = std::make_shared<Noting>();
        static_cast<void>(earshot->capture(1,
            Kakshya::StreamSlice::from_frame_range(stream, 0, 3 * size - 1).with_looping(true).with_speed(2.0)));
        earshot->hook(consumer, [](int) { }, 1);
        start();

        for (int i = 0; i < 4; ++i) {
            hear();
            frame(2);
        }

        const Stretches wrapped { { 2 * size, 3 * size - 1 }, { 0, size - 1 } };
        const bool split = std::ranges::find(consumer->carried, wrapped) != consumer->carried.end();
        EXPECT_TRUE(split);
        for (const auto& stretches : consumer->carried) {
            for (const auto& [first, end] : stretches) {
                EXPECT_LT(first, end);
                EXPECT_LE(end, 3 * size);
            }
        }
    }

    TEST_F(EarshotTest, ASliceChangedWhileListeningCanBeTriggeredFromItsNewRegion)
    {
        const size_t size = block();
        const auto stream = ramp(8 * size);
        const auto consumer = std::make_shared<Noting>();
        static_cast<void>(earshot->capture(1, Kakshya::StreamSlice::from_frame_range(stream, 0, size - 1)));
        earshot->hook(consumer, [](int) { }, 1);
        start();

        for (int i = 0; i < 3; ++i) {
            hear();
            frame(2);
        }
        consumer->taken.clear();
        earshot->slice(1).region = Kakshya::Region::audio_span(5 * size, 6 * size - 1, 0, 0);
        earshot->trigger(1);
        for (int i = 0; i < 3; ++i) {
            hear();
            frame(2);
        }

        ASSERT_EQ(consumer->taken.size(), 1U);
        EXPECT_EQ(consumer->taken[0].front(), static_cast<double>(5 * size));
    }

    TEST_F(EarshotTest, ACutWithNothingDueIsNotHandedAnotherCutsDelivery)
    {
        const auto each = std::make_shared<Stepped>();
        const auto thirds = std::make_shared<Stepped>();
        earshot->capture().for_cycles(3);
        static_cast<void>(earshot->capture(1));
        earshot->hook(thirds, [](double) { });
        earshot->hook(each, [](double) { }, 1);
        start();

        for (int i = 0; i < 2; ++i) {
            hear();
            frame();
            each->finish_now = true;
            frame();
        }

        EXPECT_EQ(each->taken.size(), 2U);
        EXPECT_TRUE(thirds->taken.empty());
    }

    TEST_F(EarshotTest, ACutThatSkipsANumberOrAHookOnAMissingOneIsRefused)
    {
        EXPECT_THROW(static_cast<void>(earshot->capture(2)), std::invalid_argument);
        earshot->hook(std::make_shared<Stepped>(), [](double) { }, 1);

        EXPECT_THROW(earshot->start(), std::invalid_argument);
        EXPECT_FALSE(earshot->is_listening());
    }

    TEST_F(EarshotTest, ASliceCutIsRefusedWithoutAStreamOrOutOfOrderAndALiveCutHasNoSlice)
    {
        EXPECT_THROW(static_cast<void>(earshot->capture(1, Kakshya::StreamSlice {})), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(earshot->capture(2, Kakshya::StreamSlice::from_stream(ramp(64)))), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(earshot->slice(0)), std::invalid_argument);
        EXPECT_THROW(earshot->trigger(1), std::invalid_argument);
        EXPECT_THROW(earshot->record_to(nullptr), std::invalid_argument);
        EXPECT_THROW(earshot->record_to(ramp(64), 3), std::invalid_argument);
    }

    TEST_F(EarshotTest, TheRecordKeepsWhatTheConditionRefused)
    {
        bool open = false;
        const auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
        earshot->capture().until_condition([&open] { return open; });
        earshot->record_to(stream);
        start();

        const auto before = stream->get_write_head(0);
        hear();
        open = true;
        hear();

        EXPECT_EQ(stream->get_write_head(0) - before, 2 * block());
    }

    TEST_F(EarshotTest, ARealPipelineAndGrammarHookAndKeepWhereTheyHeard)
    {
        std::vector<Stretches> piped;
        std::vector<Stretches> ruled;
        const auto note = [](std::vector<Stretches>& into) {
            return [&into](const Input& result) {
                const auto* heard = result.facets.get(Kriya::heard_regions());
                into.push_back(heard ? spans_of(*heard) : Stretches {});
            };
        };
        earshot->hook(std::make_shared<Yantra::ComputationPipeline<>>(), note(piped));
        earshot->hook(std::make_shared<Yantra::ComputationGrammar>(), note(ruled));
        start();

        hear();
        for (int i = 0; i < 2000 && (piped.empty() || ruled.empty()); ++i) {
            frame();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        ASSERT_EQ(piped.size(), 1U);
        ASSERT_EQ(ruled.size(), 1U);
        ASSERT_EQ(piped[0].size(), 1U);
        EXPECT_EQ(piped, ruled);
    }

    TEST_F(EarshotTest, APipelineWhoseDataChangesItsTypeMissesNothingWhereItsCutKeepsAll)
    {
        using Heard = std::vector<Kakshya::DataVariant>;
        using Totals = Eigen::VectorXd;
        auto halved = std::make_shared<Yantra::FunctionalOperation<Heard>>([kept = std::vector<double> {}](const Input& heard) mutable {
            const auto& samples = std::get<std::vector<double>>(heard.data.front());
            kept.insert(kept.end(), samples.begin(), samples.end());
            std::vector<double> every_other;
            size_t at = 0;
            for (; at + 2 <= kept.size(); at += 2) {
                every_other.push_back(kept[at]);
            }
            kept.erase(kept.begin(), kept.begin() + static_cast<std::ptrdiff_t>(at));
            Input out { Heard { std::move(every_other) } };
            out.facets = heard.facets;
            return out;
        });
        auto counted = std::make_shared<Yantra::FunctionalOperation<Heard, Totals>>([](const Input& heard) {
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            return Yantra::Datum<Totals>(Totals::Constant(1, static_cast<double>(std::get<std::vector<double>>(heard.data.front()).size())));
        });
        auto pipeline = std::make_shared<Yantra::ComputationPipeline<Heard, Totals>>();
        pipeline->add_operation(halved).add_operation(counted);

        double total = 0.0;
        earshot->hook(pipeline, [&](const Yantra::Datum<Totals>& result) { total += result.data[0]; });
        earshot->keep_all();
        start();
        const int blocks = static_cast<int>(Earshot::k_backlog) * 4;
        for (int i = 0; i < blocks; ++i) {
            hear();
            frame();
        }
        const double want = static_cast<double>(block()) * blocks / 2.0;
        for (int i = 0; i < 2000 && total < want; ++i) {
            frame();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_EQ(total, want);
        EXPECT_EQ(earshot->dropped(), 0U);
    }

    TEST_F(EarshotTest, AProcessCallAndAMatrixChainBothComeBack)
    {
        const auto matrix = Yantra::ComputeMatrix::create();
        std::vector<double> processed;
        std::vector<double> chained;
        earshot->hook(std::make_shared<Processing>(), [&](double value) { processed.push_back(value); });
        earshot->hook(
            matrix, [](auto chain) { return chain.to_io(); },
            [&](const Input& result) { chained.push_back(first_of(result)); });
        start();

        hear(9.0);
        for (int i = 0; i < 2000 && (processed.empty() || chained.empty()); ++i) {
            frame();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        EXPECT_EQ(processed, (std::vector<double> { 9.0 }));
        EXPECT_EQ(chained, (std::vector<double> { 9.0 }));
    }

    TEST_F(EarshotTest, EveryFormOfADeliveryIsTheSameStreamOfExactlyWhatWasHeard)
    {
        const auto kept = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
        const auto contained = std::make_shared<Contained>();
        const auto regioned = std::make_shared<Regioned>();
        std::vector<std::shared_ptr<Kakshya::DynamicSoundStream>> handled;
        std::vector<std::shared_ptr<Kakshya::DynamicSoundStream>> beside;
        std::vector<Stretches> at;

        earshot->record_to(kept);
        earshot->hook(contained, [&](int, const Kakshya::RegionGroup&, const std::shared_ptr<Kakshya::DynamicSoundStream>& stream) {
            beside.push_back(stream);
        });
        earshot->hook(regioned, [](int) { });
        earshot->on_heard([&](const std::shared_ptr<Kakshya::DynamicSoundStream>& stream, const Kakshya::RegionGroup& where) {
            handled.push_back(stream);
            at.push_back(spans_of(where));
        });
        start();

        hear(5.0);
        frame(3);

        ASSERT_EQ(contained->streams.size(), 1U);
        ASSERT_EQ(handled.size(), 1U);
        ASSERT_EQ(regioned->covered.size(), 1U);
        const auto stream = contained->streams.front();
        ASSERT_TRUE(stream);
        EXPECT_EQ(stream, handled.front());
        EXPECT_EQ(beside, handled);
        EXPECT_EQ(stream->get_sample_rate(), 48000U);
        EXPECT_EQ(samples_in(stream), std::vector<double>(block(), 5.0));
        EXPECT_EQ(contained->records.front(), kept);
        EXPECT_EQ(regioned->covered.front(), (Stretches { { 0, block() } }));
        EXPECT_EQ(regioned->frames_held.front(), block());

        ASSERT_EQ(at.front().size(), 1U);
        std::vector<double> back(block());
        kept->get_channel_frames(std::span<double>(back), 0, at.front().front().first);
        EXPECT_EQ(back, samples_in(stream));
    }

    TEST_F(EarshotTest, SampleConsumersAreGivenTheContainerAndAContainerAnalyzerRuns)
    {
        struct Looking {
            using input_type = Input;
            double apply_operation(const input_type& input)
            {
                const auto container = input.get_container();
                return container ? static_cast<double>(container->get_num_frames()) : -1.0;
            }
        };
        std::vector<double> seen;
        size_t analyzed = 0;
        earshot->hook(std::make_shared<Looking>(), [&](double frames) { seen.push_back(frames); });
        earshot->hook(std::make_shared<Yantra::ContainerEnergyAnalyzer>(), [&](const auto&) { ++analyzed; });
        start();

        hear(1.0);
        for (int i = 0; i < 2000 && (seen.empty() || analyzed == 0); ++i) {
            frame();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        EXPECT_EQ(seen, (std::vector<double> { static_cast<double>(block()) }));
        EXPECT_EQ(analyzed, 1U);
    }

    TEST_F(EarshotTest, EveryCutKeepsItsOwnRecordAndSpansArriveAsStreams)
    {
        const size_t size = block();
        const auto live = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
        const auto sliced = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
        bool open = true;
        std::vector<std::vector<double>> spans;

        earshot->capture().until_condition([&open] { return open; });
        static_cast<void>(earshot->capture(1, Kakshya::StreamSlice::from_frame_range(ramp(8 * size), 2 * size, 4 * size - 1)));
        earshot->record_to(live);
        earshot->record_to(sliced, 0, 1);
        earshot->on_span([&](const std::shared_ptr<Kakshya::DynamicSoundStream>& stream, const Kakshya::RegionGroup&) {
            spans.push_back(samples_in(stream));
        });
        EXPECT_THROW(earshot->record_to(live, 0, 2), std::invalid_argument);
        EXPECT_EQ(earshot->record(1), sliced);
        EXPECT_FALSE(earshot->record(2));
        start();

        hear(1.0);
        hear(2.0);
        open = false;
        hear(3.0);
        frame(4);

        ASSERT_EQ(spans.size(), 1U);
        EXPECT_EQ(spans.front().size(), 2 * size);
        EXPECT_GE(live->get_write_head(0), 3 * size);
        const auto sliced_heard = samples_in(sliced);
        EXPECT_NE(std::ranges::find(sliced_heard, static_cast<double>(2 * size)), sliced_heard.end());
        EXPECT_EQ(std::ranges::find(sliced_heard, 3.0), sliced_heard.end());
    }

    TEST_F(EarshotTest, ASliceCutSaysItWasHeardFromTheStreamItReads)
    {
        const size_t size = block();
        const auto stream = ramp(8 * size);
        const auto consumer = std::make_shared<Contained>();
        static_cast<void>(earshot->capture(1, Kakshya::StreamSlice::from_frame_range(stream, 0, 2 * size - 1)));
        earshot->record_to(std::make_shared<Kakshya::DynamicSoundStream>(48000, 1), 0, 1);
        earshot->hook(consumer, [](int) { }, 1);
        start();

        hear(-1.0);
        frame(3);

        ASSERT_FALSE(consumer->records.empty());
        EXPECT_EQ(consumer->records.front(), stream);
    }

    TEST_F(EarshotTest, SeveralSourcesAreHeardAsChannelsOfOneStreamUnderOneCondition)
    {
        const auto other = std::make_shared<Buffers::AudioBuffer>(1);
        earshot = std::make_shared<Earshot>(manager, frames.scheduler,
            std::vector<std::shared_ptr<Buffers::AudioBuffer>> { source, other });
        const auto kept = std::make_shared<Kakshya::DynamicSoundStream>(48000, 3);
        const auto consumer = std::make_shared<Contained>();
        std::vector<Stretches> at;
        std::vector<uint32_t> last_channels;
        bool open = true;
        int asked = 0;

        earshot->capture().until_condition([&] {
            ++asked;
            return open;
        });
        EXPECT_EQ(earshot->channels(), 2U);
        EXPECT_THROW(earshot->record_to(kept, 2), std::invalid_argument);
        earshot->record_to(kept, 1);
        earshot->hook(consumer, [&](int, const Kakshya::RegionGroup& from) {
            at.push_back(spans_of(from));
            last_channels.push_back(static_cast<uint32_t>(from.regions.front().end_coordinates[1]));
        });
        start();

        const int before = asked;
        std::ranges::fill(other->get_data(), -4.0);
        hear(4.0);
        EXPECT_EQ(asked, before + 1);
        frame(3);

        ASSERT_FALSE(consumer->streams.empty());
        const auto stream = consumer->streams.back();
        ASSERT_EQ(stream->get_num_channels(), 2U);
        EXPECT_EQ(samples_in(stream, 0), std::vector<double>(block(), 4.0));
        EXPECT_EQ(samples_in(stream, 1), std::vector<double>(block(), -4.0));
        EXPECT_EQ(last_channels.back(), 2U);

        std::vector<double> back(block());
        kept->get_channel_frames(std::span<double>(back), 2, at.back().front().first);
        EXPECT_EQ(back, std::vector<double>(block(), -4.0));
    }

    TEST_F(EarshotTest, ASliceOfAMultichannelStreamIsHeardInEveryChannelOrTheOneItNames)
    {
        const size_t size = block();
        const std::vector<double> left(4 * size, 1.0);
        const std::vector<double> right(4 * size, 2.0);
        const auto stereo = std::make_shared<Kakshya::DynamicSoundStream>(48000, 2);
        stereo->write_frames(std::vector<std::span<const double>> { left, right }, 0);

        const auto both = std::make_shared<Contained>();
        const auto one = std::make_shared<Contained>();
        static_cast<void>(earshot->capture(1, Kakshya::StreamSlice::from_stream(stereo)));
        static_cast<void>(earshot->capture(2, Kakshya::StreamSlice::from_stream(stereo).with_source_channel(1)));
        earshot->hook(both, [](int) { }, 1);
        earshot->hook(one, [](int) { }, 2);
        EXPECT_EQ(earshot->channels(1), 2U);
        EXPECT_EQ(earshot->channels(2), 1U);
        EXPECT_THROW(static_cast<void>(earshot->slice(1, 2)), std::invalid_argument);
        start();

        hear(0.0);
        frame(3);

        ASSERT_FALSE(both->streams.empty());
        ASSERT_FALSE(one->streams.empty());
        ASSERT_EQ(both->streams.front()->get_num_channels(), 2U);
        EXPECT_EQ(samples_in(both->streams.front(), 0).front(), 1.0);
        EXPECT_EQ(samples_in(both->streams.front(), 1).front(), 2.0);
        EXPECT_EQ(one->streams.front()->get_num_channels(), 1U);
        EXPECT_EQ(samples_in(one->streams.front()).front(), 2.0);
    }

    TEST_F(EarshotTest, ACutOverAPoolHearsEverySliceSideBySideFromStreamsOfItsOwn)
    {
        const size_t size = block();
        const auto held = [size](double value, uint32_t channels = 1) {
            const auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, channels);
            const std::vector<double> samples(4 * size, value);
            std::vector<std::span<const double>> spans(channels, samples);
            stream->write_frames(spans, 0);
            return stream;
        };
        const auto one = held(1.0);
        const auto two = held(2.0, 2);
        const auto three = held(3.0);

        const auto heard = std::make_shared<Contained>();
        static_cast<void>(earshot->capture(1, std::vector<Kakshya::StreamSlice> {
                                                  Kakshya::StreamSlice::from_stream(one),
                                                  Kakshya::StreamSlice::from_stream(two),
                                                  Kakshya::StreamSlice::from_stream(three).with_source_channel(0) }));
        earshot->hook(heard, [](int) { }, 1);
        EXPECT_EQ(earshot->channels(1), 4U) << "one, the two of the stereo stream, and one";
        EXPECT_EQ(earshot->slice(1, 3).stream, three);
        EXPECT_EQ(earshot->slice(1, 0).stream, one);
        start();

        hear(0.0);
        frame(3);

        ASSERT_FALSE(heard->streams.empty());
        const auto stream = heard->streams.front();
        ASSERT_EQ(stream->get_num_channels(), 4U);
        EXPECT_EQ(samples_in(stream, 0).front(), 1.0);
        EXPECT_EQ(samples_in(stream, 1).front(), 2.0);
        EXPECT_EQ(samples_in(stream, 2).front(), 2.0);
        EXPECT_EQ(samples_in(stream, 3).front(), 3.0);
        ASSERT_FALSE(heard->records.empty());
        EXPECT_EQ(heard->records.front(), nullptr) << "no one stream is read, so none is said";
    }

    TEST_F(EarshotTest, TriggeringAPoolCutStartsEveryVoiceAgain)
    {
        const size_t size = block();
        const auto a = ramp(8 * size);
        const auto b = ramp(8 * size);
        static_cast<void>(earshot->capture(1, std::vector<Kakshya::StreamSlice> {
                                                  Kakshya::StreamSlice::from_stream(a), Kakshya::StreamSlice::from_stream(b) }));
        start();
        EXPECT_NO_THROW(earshot->trigger(1));
    }

    TEST_F(EarshotTest, APoolWithNoSliceOrASliceWithNoStreamIsRefused)
    {
        EXPECT_THROW(static_cast<void>(earshot->capture(1, std::vector<Kakshya::StreamSlice> {})), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(earshot->capture(1, std::vector<Kakshya::StreamSlice> {
                                                               Kakshya::StreamSlice::from_stream(ramp(64)), Kakshya::StreamSlice {} })),
            std::invalid_argument);
        EXPECT_THROW(static_cast<void>(earshot->capture(2, std::vector<Kakshya::StreamSlice> { Kakshya::StreamSlice::from_stream(ramp(64)) })),
            std::invalid_argument);
    }

    TEST_F(EarshotTest, AnEarshotStartedLateInTheSamplePassHearsEveryBufferAfterIt)
    {
        const auto consumer = std::make_shared<Noting>();
        earshot->hook(consumer, [](int) { });
        for (int i = 0; i < 500; ++i) {
            frames.scheduler->process_buffer_cycle_tasks();
            frames.scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, block());
        }
        frames.scheduler->process_buffer_cycle_tasks();
        earshot->start();
        frames.scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, block());
        frame();

        for (int i = 0; i < 6; ++i) {
            hear();
            frame();
        }
        frame(2);

        ASSERT_EQ(consumer->taken.size(), 6U);
        for (size_t i = 0; i < 6; ++i) {
            EXPECT_EQ(consumer->taken[i], std::vector<double>(block(), static_cast<double>(i))) << i;
        }
        EXPECT_EQ(earshot->dropped(), 0U);
    }

} // namespace
} // namespace MayaFlux::Test
