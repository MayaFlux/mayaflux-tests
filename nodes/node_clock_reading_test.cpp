#include "gtest/gtest.h"
#include "../support/registered_rates.hpp"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Buffers/BufferUtils.hpp"
#include "MayaFlux/Nodes/Conduit/NodeChain.hpp"
#include "MayaFlux/Nodes/Conduit/NodeCombine.hpp"
#include "MayaFlux/Nodes/Filters/FIR.hpp"
#include "MayaFlux/Nodes/Filters/IIR.hpp"
#include "MayaFlux/Nodes/Generators/Counter.hpp"
#include "MayaFlux/Nodes/Generators/Impulse.hpp"
#include "MayaFlux/Nodes/Generators/Logic.hpp"
#include "MayaFlux/Nodes/Generators/Phasor.hpp"
#include "MayaFlux/Nodes/Generators/Polynomial.hpp"
#include "MayaFlux/Nodes/Generators/Sine.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Nodes::Node;
    using Nodes::Generator::Counter;
    using Nodes::Generator::Impulse;
    using Nodes::Generator::Logic;
    using Nodes::Generator::Phasor;
    using Nodes::Generator::Polynomial;
    using Nodes::Generator::Sine;

    constexpr auto k_audio = Nodes::ProcessingToken::AUDIO_RATE;
    constexpr auto k_frames = Nodes::ProcessingToken::VISUAL_RATE;
    constexpr int k_samples_a_frame = 20;

    /** What a source gives the nth time it runs: uneven, and 0 now and then so triggers see edges. */
    double nth(int run)
    {
        return run % 3 == 0 ? 0.0 : 0.4 + 0.03 * (run % 11);
    }

    struct ReaderCase {
        const char* name;
        std::function<std::shared_ptr<Node>(const std::shared_ptr<Node>&)> over;
    };

    /** Every place in the library where one node reads another. */
    const std::vector<ReaderCase> k_readers {
        { "PhasorFrequency", [](const auto& in) { return std::make_shared<Phasor>(in, 1000.0F); } },
        { "PhasorAmplitude", [](const auto& in) { return std::make_shared<Phasor>(1000.0F, in); } },
        { "SineFrequency", [](const auto& in) { return std::make_shared<Sine>(in, 1000.0F); } },
        { "SineAmplitude", [](const auto& in) { return std::make_shared<Sine>(1000.0F, in); } },
        { "ImpulseFrequency", [](const auto& in) { return std::make_shared<Impulse>(in, 9000.0F); } },
        { "ImpulseAmplitude", [](const auto& in) { return std::make_shared<Impulse>(9000.0F, in); } },
        { "Polynomial", [](const auto& in) {
             auto node = std::make_shared<Polynomial>([](double x) { return 3.0 * x + 1.0; });
             node->set_input_node(in);
             return node;
         } },
        { "LogicInput", [](const auto& in) {
             auto node = std::make_shared<Logic>(0.55);
             node->set_input_node(in);
             return node;
         } },
        { "LogicSeveralInputs", [](const auto& in) {
             auto node = std::make_shared<Logic>(Logic::MultiInputFunction([](const std::vector<double>& in) { return in[0] > 0.55; }), 1);
             node->set_input_nodes({ in });
             return node;
         } },
        { "CounterTrigger", [](const auto& in) {
             auto node = std::make_shared<Counter>(16);
             node->set_reset_trigger(in);
             return node;
         } },
        { "FIR", [](const auto& in) { return std::make_shared<Nodes::Filters::FIR>(in, std::vector<double> { 0.5, 0.3, 0.2 }); } },
        { "IIR", [](const auto& in) { return std::make_shared<Nodes::Filters::IIR>(in, std::vector<double> { 1.0, -0.4 }, std::vector<double> { 0.6 }); } },
        { "SumLeft", [](const auto& in) {
             return std::make_shared<Nodes::BinaryOpNode>(in, std::make_shared<Polynomial>([](double) { return 2.0; }),
                 [](double a, double b) { return a + b; });
         } },
        { "SumRight", [](const auto& in) {
             return std::make_shared<Nodes::BinaryOpNode>(std::make_shared<Polynomial>([](double) { return 2.0; }), in,
                 [](double a, double b) { return a + b; });
         } },
        { "Composite", [](const auto& in) {
             return std::make_shared<Nodes::CompositeOpNode<>>(
                 std::vector<std::shared_ptr<Node>> { in, std::make_shared<Polynomial>([](double) { return 2.0; }) },
                 [](std::span<const double> values) { return values[0] * values[1]; });
         } },
        { "ChainSource", [](const auto& in) {
             return std::make_shared<Nodes::ChainNode>(in, std::make_shared<Polynomial>([](double x) { return 3.0 * x + 1.0; }));
         } },
    };

    /** A source that counts its runs. */
    struct Source {
        std::shared_ptr<std::atomic<int>> runs = std::make_shared<std::atomic<int>>(0);
        std::shared_ptr<Polynomial> node = std::make_shared<Polynomial>([runs = runs](double) { return nth(++*runs); });
    };

    class ClockReadingTest : public ::testing::TestWithParam<ReaderCase> {
    protected:
        /** A reader like the one under test, over a source that gives exactly what is put in seen. */
        void put_twin(Nodes::ProcessingToken token, uint32_t channel = 0)
        {
            twin = GetParam().over(std::make_shared<Polynomial>([this](double) { return seen; }));
            manager.add_to_root(twin, token, channel);
        }

        std::shared_ptr<Node> put_reader(const std::shared_ptr<Node>& source, Nodes::ProcessingToken token)
        {
            auto node = GetParam().over(source);
            manager.add_to_root(node, token, 0);
            return node;
        }

        void sample() { manager.get_root_node(k_audio, 0).process_sample(); }
        void frame() { manager.get_root_node(k_frames, 0).process_frame(); }

        void cycle(Nodes::ProcessingToken token)
        {
            if (token == k_audio)
                sample();
            else
                frame();
        }

        void expect_as_twin(const std::shared_ptr<Node>& reader, int at) const
        {
            ASSERT_DOUBLE_EQ(reader->get_last_output(), twin->get_last_output()) << "at " << at;
        }

        double seen {};
        std::shared_ptr<Node> twin;
        Nodes::NodeGraphManager manager { 48000, 512, 60 };
    };

    TEST_P(ClockReadingTest, ASourceOutsideTheGraphIsRunOnceForEveryRead)
    {
        for (const auto token : { k_audio, k_frames }) {
            const Source source;
            const auto reader = put_reader(source.node, token);
            put_twin(token);
            for (int n = 1; n <= 60; ++n) {
                seen = nth(n);
                cycle(token);
                ASSERT_EQ(*source.runs, n);
                expect_as_twin(reader, n);
            }
            manager.remove_from_root(reader, token, 0);
            manager.remove_from_root(twin, token, 0);
        }
    }

    TEST_P(ClockReadingTest, ASourceOnTheSameClockRunsOnceACycleInEitherOrder)
    {
        for (const auto token : { k_audio, k_frames }) {
            for (const bool source_first : { true, false }) {
                SCOPED_TRACE(source_first);
                Nodes::NodeGraphManager own { 48000, 512, 60 };
                const Source source;
                const auto reader = GetParam().over(source.node);
                const auto same = GetParam().over(std::make_shared<Polynomial>([this](double) { return seen; }));
                if (source_first)
                    own.add_to_root(source.node, token, 0);
                own.add_to_root(reader, token, 0);
                own.add_to_root(same, token, 0);
                if (!source_first)
                    own.add_to_root(source.node, token, 0);

                for (int n = 1; n <= 60; ++n) {
                    seen = nth(n);
                    if (token == k_audio)
                        own.get_root_node(token, 0).process_sample();
                    else
                        own.get_root_node(token, 0).process_frame();
                    ASSERT_EQ(*source.runs, n);
                    ASSERT_DOUBLE_EQ(reader->get_last_output(), same->get_last_output()) << "at " << n;
                }
            }
        }
    }

    TEST_P(ClockReadingTest, ASourceOnAudioThatFeedsTheGpuIsStillReadFresh)
    {
        for (const bool source_first : { true, false }) {
            SCOPED_TRACE(source_first);
            Nodes::NodeGraphManager own { 48000, 512, 60 };
            const Source source;
            source.node->set_gpu_compatible(true);
            const auto reader = GetParam().over(source.node);
            const auto same = GetParam().over(std::make_shared<Polynomial>([this](double) { return seen; }));
            if (source_first)
                own.add_to_root(source.node, k_audio, 0);
            own.add_to_root(reader, k_audio, 0);
            own.add_to_root(same, k_audio, 0);
            if (!source_first)
                own.add_to_root(source.node, k_audio, 0);

            for (int n = 1; n <= 60; ++n) {
                seen = nth(n);
                own.get_root_node(k_audio, 0).process_sample();
                ASSERT_EQ(*source.runs, n);
                ASSERT_DOUBLE_EQ(reader->get_last_output(), same->get_last_output()) << "at " << n;
            }
        }
    }

    TEST_P(ClockReadingTest, TheTwoClocksMayRunOnTheirOwnThreads)
    {
        const Source source;
        const auto heard = put_reader(source.node, k_audio);
        const auto shown = put_reader(source.node, k_frames);
        manager.add_to_root(source.node, k_frames, 0);
        frame();
        sample();
        auto& audio_root = manager.get_root_node(k_audio, 0);
        auto& frame_root = manager.get_root_node(k_frames, 0);

        std::atomic<bool> done { false };
        std::thread audio([&] {
            while (!done.load())
                audio_root.process_sample();
        });
        for (int f = 0; f < 3000; ++f)
            frame_root.process_frame();
        done = true;
        audio.join();

        EXPECT_GE(*source.runs, 3001);
        EXPECT_EQ(source.node->m_modulator_count.load(), 0U);
        EXPECT_TRUE(std::isfinite(heard->get_last_output()));
    }

    INSTANTIATE_TEST_SUITE_P(Readers, ClockReadingTest, ::testing::ValuesIn(k_readers),
        [](const auto& info) { return std::string(info.param.name); });

    class ClockSnapshotTest : public ::testing::Test {
    protected:
        Nodes::NodeGraphManager manager { 48000, 512, 60 };
    };

    TEST_F(ClockSnapshotTest, ABufferThatReadsACarrierMovesNoModulatorOnAudioEither)
    {
        const auto sway = std::make_shared<Phasor>(1.0F, 200.0);
        const auto carrier = std::make_shared<Phasor>(1000.0F);
        manager.add_to_root(sway, k_audio, 0);
        manager.add_to_root(carrier, k_audio, 0);
        carrier->set_frequency_modulator(sway);
        manager.get_root_node(k_audio, 0).process_sample();
        const double sway_at = sway->get_phase();

        const auto first = Buffers::extract_multiple_samples(carrier, 512);

        EXPECT_EQ(first, Buffers::extract_multiple_samples(carrier, 512));
        EXPECT_DOUBLE_EQ(sway->get_phase(), sway_at);
    }

    TEST(ClockChainTest, ALaterNodeOfAChainKeepsItsInputWhateverClockItIsOn)
    {
        for (const auto token : { k_audio, k_frames }) {
            Nodes::NodeGraphManager manager { 48000, 512, 60 };
            const Source source;
            const auto gain = std::make_shared<Polynomial>([](double x) { return 10.0 * x; });
            const auto chain = std::make_shared<Nodes::ChainNode>(source.node, gain);
            manager.add_to_root(chain, k_audio, 0);
            if (token == k_frames)
                manager.add_to_root(gain, k_frames, 0);

            for (int n = 1; n <= 40; ++n) {
                manager.get_root_node(k_audio, 0).process_sample();
                ASSERT_DOUBLE_EQ(chain->get_last_output(), 10.0 * nth(n)) << n;
            }
        }
    }

    /** Nodes run by whoever holds them, with no manager and no engine. */
    class NodeByHandTest : public ::testing::Test {
    protected:
        static double step_of(const std::shared_ptr<Phasor>& node)
        {
            node->set_phase(0.0);
            node->process_sample(0.0);
            return node->get_phase();
        }
    };

    TEST_F(NodeByHandTest, TheGpuFlagAloneLeavesTheStepAndAFrequencySetAfterItFollowsTheFrames)
    {
        const auto node = std::make_shared<Phasor>(2.0F);
        node->set_frame_rate(50);
        node->set_gpu_compatible(true);
        EXPECT_NEAR(step_of(node), 2.0 / 48000.0, 1e-12);

        node->set_frequency(2.0F);
        EXPECT_NEAR(step_of(node), 2.0 / 50.0, 1e-12);

        node->set_gpu_compatible(false);
        node->set_frequency(2.0F);
        EXPECT_NEAR(step_of(node), 2.0 / 48000.0, 1e-12);
    }

    TEST_F(NodeByHandTest, RefreshTimingTakesUpRatesChangedByHand)
    {
        const auto node = std::make_shared<Phasor>(2.0F);
        node->set_sample_rate(44100);
        node->set_gpu_compatible(false);
        node->refresh_timing();
        EXPECT_NEAR(step_of(node), 2.0 / 44100.0, 1e-12);
    }

    TEST_F(NodeByHandTest, AReaderRunsItsSourceHoweverTheirRatesDiffer)
    {
        for (const auto& [name, over] : k_readers) {
            SCOPED_TRACE(name);
            const Source source;
            source.node->set_gpu_compatible(true);
            const auto reader = over(source.node);
            for (int n = 1; n <= 30; ++n) {
                reader->process_sample(0.0);
                ASSERT_EQ(*source.runs, n);
            }
        }
    }

    TEST_F(NodeByHandTest, ARootOfOnesOwnNeedsNoManager)
    {
        Nodes::RootNode root;
        const auto carrier = std::make_shared<Phasor>(1000.0F);
        const Source loose;
        const Source rooted;
        carrier->set_frequency_modulator(loose.node);
        carrier->set_amplitude_modulator(rooted.node);
        for (const std::shared_ptr<Node>& node : std::vector<std::shared_ptr<Node>> { carrier, rooted.node }) {
            node->register_channel_usage(0);
            root.register_node(node);
        }
        for (int n = 1; n <= 30; ++n) {
            root.process_sample();
            ASSERT_EQ(*loose.runs, n);
            ASSERT_EQ(*rooted.runs, n);
        }
    }

    TEST(GpuOnAudioTest, AGeneratorOnAudioThatFeedsTheGpuKeepsItsFrequency)
    {
        for (const bool flag_first : { true, false }) {
            SCOPED_TRACE(flag_first);
            Nodes::NodeGraphManager manager { 48000, 512, 60 };
            const auto tone = std::make_shared<Phasor>(480.0F);
            if (flag_first)
                tone->set_gpu_compatible(true);
            manager.add_to_root(tone, k_audio, 0);
            if (!flag_first)
                tone->set_gpu_compatible(true);
            for (int n = 0; n < 50; ++n)
                manager.get_root_node(k_audio, 0).process_sample();
            EXPECT_NEAR(tone->get_phase(), 0.5, 1e-9);
        }
    }

    TEST(NodeTimingTest, ANodeOfAUsersOwnHearsItsTimingIsSetOnFrames)
    {
        struct Own : Polynomial {
            using Polynomial::Polynomial;
            void refresh_timing() override { heard = m_timing_rate; }
            uint32_t heard {};
        };
        const RegisteredRates back;
        Nodes::NodeGraphManager manager { 48000, 512, 90 };
        const auto node = std::make_shared<Own>([](double x) { return x; });
        manager.add_to_root(node, k_frames, 0);
        EXPECT_EQ(node->heard, 90U);
    }

} // namespace
} // namespace MayaFlux::Test
