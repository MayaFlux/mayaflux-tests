#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <filesystem>
#include <fstream>
#include <thread>

#include "../../support/frame_scheduler.hpp"
#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Kriya/Earshot.hpp"
#include "MayaFlux/Yantra/Analyzers/PitchAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/VadAnalyzer.hpp"
#include "MayaFlux/Yantra/Extractors/SpeechSegmenter.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Yantra::InferenceGraph;
    using Yantra::PitchAnalysis;
    using Yantra::PitchAnalyzerConfig;
    using Yantra::StandardPitchAnalyzer;
    using Yantra::StandardVadAnalyzer;
    using Yantra::VadAnalyzerConfig;

    const std::string k_streamed_models = "tests/models/exported/";

    std::vector<float> streamed_floats(const std::string& name)
    {
        std::ifstream file(k_streamed_models + name, std::ios::binary);
        const std::string raw { std::istreambuf_iterator<char>(file), {} };
        std::vector<float> out(raw.size() / sizeof(float));
        std::memcpy(out.data(), raw.data(), out.size() * sizeof(float));
        return out;
    }

    std::vector<Kakshya::DataVariant> streamed_input(std::span<const float> samples)
    {
        return { std::vector<double>(samples.begin(), samples.end()) };
    }

    std::vector<float> streamed_tone(double frequency, size_t count)
    {
        std::vector<float> out(count);
        for (size_t i = 0; i < count; ++i)
            out[i] = 0.5F * static_cast<float>(std::sin(2.0 * std::numbers::pi * frequency * static_cast<double>(i) / 4000.0));
        return out;
    }

    /** hears.pt2: a probability for every 160 samples, from 400. */
    VadAnalyzerConfig streamed_voice()
    {
        VadAnalyzerConfig config;
        config.weights_path = k_streamed_models + "hears.pt2";
        config.sample_rate = 8000;
        config.stream = InferenceGraph::Stream { .hop_size = 160, .after = 400 };
        return config;
    }

    /** The pitch_*.pt2 files: 25 scores from 100 to 800 Hz, or a frequency, for every 64 samples of 4 kHz sound. */
    PitchAnalyzerConfig streamed_pitch(const std::string& gives)
    {
        PitchAnalyzerConfig config;
        config.weights_path = k_streamed_models + "pitch_" + gives + ".pt2";
        config.sample_rate = 4000;
        config.stream = InferenceGraph::Stream { .hop_size = 64, .before = 128, .after = 128 };
        config.lowest_score = 100.0;
        config.highest_score = 800.0;
        config.scores_are_probabilities = gives == "probabilities";
        return config;
    }

    template <typename Analyzer>
    auto streamed_collect(Analyzer& analyzer)
    {
        auto result = analyzer.collect();
        for (int attempt = 0; attempt < 5000 && !result; ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            result = analyzer.collect();
        }
        return result;
    }

    void streamed_expect_near(const std::vector<float>& got, const std::vector<float>& want, float tolerance)
    {
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < got.size(); ++i)
            ASSERT_NEAR(got[i], want[i], tolerance) << i;
    }

    template <typename Fixture>
    class StreamedAnalyzersGpuTest : public Fixture { };
    using StreamedHardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(StreamedAnalyzersGpuTest, StreamedHardwareOptions);

    TYPED_TEST(StreamedAnalyzersGpuTest, AnExportedVoiceModelGivesPyTorchsProbabilitiesHoweverTheSoundIsCut)
    {
        const auto audio = streamed_floats("hears.longer.in");
        const auto want = streamed_floats("hears.longer.out");
        ASSERT_EQ(want.size(), 48U);
        StandardVadAnalyzer analyzer(streamed_voice());
        for (const size_t part : { size_t { 37 }, size_t { 1000 }, audio.size() }) {
            SCOPED_TRACE(part);
            std::vector<float> got;
            for (size_t at = 0; at < audio.size(); at += part) {
                const auto some = analyzer.analyze_speech(streamed_input(std::span(audio).subspan(at, std::min(part, audio.size() - at))));
                for (size_t i = 0; i < some.chunk_positions.size(); ++i)
                    EXPECT_EQ(some.chunk_positions[i], (std::pair { (got.size() + i) * 160, (got.size() + i + 1) * 160 }));
                got.insert(got.end(), some.probabilities.begin(), some.probabilities.end());
            }
            ASSERT_NO_FATAL_FAILURE(streamed_expect_near(got, want, 2.0e-6F));
            analyzer.reset();
        }
    }

    TYPED_TEST(StreamedAnalyzersGpuTest, AnEarshotGivesAModelWithStateOneSoundHoweverItsDeliveriesLie)
    {
        const auto audio = streamed_floats("hears.longer.in");
        FrameScheduler frames(8000);
        const auto manager = std::make_shared<Buffers::BufferManager>();
        const auto source = std::make_shared<Buffers::AudioBuffer>(0);
        const auto analyzer = std::make_shared<StandardVadAnalyzer>(streamed_voice());
        const auto earshot = std::make_shared<Kriya::Earshot>(manager, frames.scheduler, source);
        earshot->capture().with_window(1024, 0.0F);

        std::vector<float> heard;
        std::vector<float> got;
        size_t answers = 0;
        size_t deliveries = 0;
        earshot->on_heard([&](const std::shared_ptr<Kakshya::DynamicSoundStream>& stream, const Kakshya::RegionGroup&) {
            std::vector<double> samples(stream->get_num_frames());
            stream->peek_sequential(samples, samples.size());
            heard.insert(heard.end(), samples.begin(), samples.end());
            ++deliveries;
        });
        earshot->hook(analyzer, [&](const Yantra::VadAnalysis& analysis) {
            EXPECT_TRUE(analysis.chunk_positions.empty() || analysis.chunk_positions.front().first == got.size() * 160);
            got.insert(got.end(), analysis.probabilities.begin(), analysis.probabilities.end());
            ++answers;
        });
        earshot->start();
        frames.tick();

        auto& block = source->get_data();
        for (size_t at = 0; at + block.size() <= audio.size(); at += block.size()) {
            std::copy_n(audio.begin() + static_cast<std::ptrdiff_t>(at), block.size(), block.begin());
            frames.scheduler->process_buffer_cycle_tasks();
            for (int i = 0; i < 5000 && answers < deliveries; ++i) {
                frames.tick();
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            frames.tick();
        }
        for (int i = 0; i < 5000 && answers < deliveries; ++i) {
            frames.tick();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        earshot->stop();

        EXPECT_EQ(earshot->dropped(), 0U);
        ASSERT_GE(deliveries, 5U);
        ASSERT_EQ(heard.size(), deliveries * 1024);
        StandardVadAnalyzer whole(streamed_voice());
        ASSERT_NO_FATAL_FAILURE(streamed_expect_near(got, whole.analyze_speech(streamed_input(heard)).probabilities, 2.0e-6F));
        EXPECT_GT(*std::ranges::max_element(got) - *std::ranges::min_element(got), 0.01F) << "the model hears nothing of the sound";
    }

    TYPED_TEST(StreamedAnalyzersGpuTest, AFlushRunsThePartialChunkOfAnExportedVoiceModelAndStartsAnotherStream)
    {
        const auto audio = streamed_floats("hears.longer.in");
        auto padded = std::vector<float>(audio.begin(), audio.begin() + 1000);
        padded.resize(1120 + 400, 0.0F);
        StandardVadAnalyzer whole(streamed_voice());
        auto want = whole.analyze_speech(streamed_input(padded)).probabilities;
        ASSERT_GE(want.size(), 7U);
        want.resize(7);

        auto config = streamed_voice();
        config.flush_tail = true;
        StandardVadAnalyzer analyzer(config);
        for (int again = 0; again < 2; ++again) {
            const auto got = analyzer.analyze_speech(streamed_input(std::span(audio).first(1000)));
            ASSERT_NO_FATAL_FAILURE(streamed_expect_near(got.probabilities, want, 2.0e-6F));
            EXPECT_EQ(got.chunk_positions.back(), (std::pair<size_t, size_t> { 960, 1120 }));
        }
        ASSERT_TRUE(analyzer.submit(streamed_input(std::span(audio).first(1000))));
        const auto submitted = streamed_collect(analyzer);
        ASSERT_TRUE(submitted);
        EXPECT_NO_FATAL_FAILURE(streamed_expect_near(submitted->probabilities, want, 2.0e-6F));
        EXPECT_EQ(submitted->chunk_positions.front().first, 0U);
        EXPECT_TRUE(analyzer.analyze_speech(streamed_input({})).probabilities.empty());
    }

    TYPED_TEST(StreamedAnalyzersGpuTest, ThePitchOfAToneIsFoundByAnExportedModelHoweverItGivesIt)
    {
        const auto audio = streamed_tone(437.0, 8000);
        std::map<std::string, PitchAnalysis> found;
        for (const std::string gives : { "scores", "probabilities", "frequency" }) {
            SCOPED_TRACE(gives);
            auto config = streamed_pitch(gives);
            config.flush_tail = true;
            config.harmonics = 2;
            StandardPitchAnalyzer analyzer(config);
            const auto got = found[gives] = analyzer.analyze_pitch(streamed_input(audio));
            ASSERT_EQ(got.frequencies.size(), 125U);
            for (size_t t = 8; t + 8 < got.frequencies.size(); ++t) {
                ASSERT_EQ(got.positions[t], t * 64);
                ASSERT_NEAR(1200.0 * std::log2(got.network_frequencies[t] / 437.0), 0.0, 60.0) << t;
                ASSERT_NEAR(1200.0 * std::log2(got.frequencies[t] / 437.0), 0.0, 0.5) << t;
                ASSERT_NEAR(got.harmonic_amplitudes[2 * t], 0.5F, 0.02F) << t;
                ASSERT_GT(got.confidence[t], 0.3F) << t;
                ASSERT_LE(got.confidence[t], 1.0F) << t;
            }
        }
        for (size_t t = 8; t < 110; ++t) {
            ASSERT_NEAR(found["scores"].confidence[t], found["probabilities"].confidence[t], 1.0e-4F) << t;
            ASSERT_NEAR(found["scores"].confidence[t], found["frequency"].confidence[t], 1.0e-4F) << t;
            ASSERT_NEAR(found["scores"].network_frequencies[t], found["probabilities"].network_frequencies[t], 0.05F) << t;
        }
    }

    TYPED_TEST(StreamedAnalyzersGpuTest, AnExportedPitchModelStreamsSubmitsAndRecordsAsItAnalyses)
    {
        const auto audio = streamed_tone(300.0, 6000);
        auto config = streamed_pitch("scores");
        config.refine_hop = 25;
        config.candidates = 2;
        StandardPitchAnalyzer whole(config);
        const auto want = whole.analyze_pitch(streamed_input(audio));
        ASSERT_GT(want.frequencies.size(), 80U);

        StandardPitchAnalyzer streamed(config);
        PitchAnalysis got;
        for (size_t at = 0; at < audio.size(); at += 700) {
            ASSERT_TRUE(streamed.submit(streamed_input(std::span(audio).subspan(at, std::min<size_t>(700, audio.size() - at)))));
            const auto part = streamed_collect(streamed);
            ASSERT_TRUE(part);
            const auto join = [](auto& into, const auto& more) { into.insert(into.end(), more.begin(), more.end()); };
            join(got.positions, part->positions);
            join(got.network_frequencies, part->network_frequencies);
            join(got.confidence, part->confidence);
            join(got.fine_positions, part->fine_positions);
            join(got.candidate_strengths, part->candidate_strengths);
        }
        EXPECT_EQ(got.positions, want.positions);
        EXPECT_EQ(got.fine_positions, want.fine_positions);
        streamed_expect_near(got.network_frequencies, want.network_frequencies, 0.01F);
        streamed_expect_near(got.confidence, want.confidence, 1.0e-5F);
        streamed_expect_near(got.candidate_strengths, want.candidate_strengths, 1.0e-5F);

        StandardPitchAnalyzer resident(config);
        ASSERT_TRUE(resident.confidence_buffer());
        const size_t frames = resident.record(audio);
        ASSERT_EQ(frames, want.frequencies.size());
        std::vector<float> confidence(frames);
        ASSERT_TRUE(resident.confidence_buffer().reader()(std::as_writable_bytes(std::span(confidence))));
        streamed_expect_near(confidence, want.confidence, 1.0e-5F);
    }

    TYPED_TEST(StreamedAnalyzersGpuTest, AChangeOfFileStreamOrScoresTakesEffectOnTheNextCall)
    {
        const auto audio = streamed_tone(437.0, 4000);
        StandardPitchAnalyzer analyzer(streamed_pitch("scores"));
        const auto before = analyzer.analyze_pitch(streamed_input(audio));

        auto wider = streamed_pitch("scores");
        wider.refine = false;
        wider.lowest_score = 200.0;
        wider.highest_score = 1600.0;
        analyzer.set_config(wider);
        const auto doubled = analyzer.analyze_pitch(streamed_input(audio));
        ASSERT_EQ(doubled.positions, before.positions);
        EXPECT_NEAR(doubled.frequencies[20] / before.network_frequencies[20], 2.0F, 1.0e-3F);

        auto bounded = streamed_pitch("frequency");
        bounded.stream->max_results = 3;
        analyzer.set_config(bounded);
        EXPECT_EQ(analyzer.record(audio), 3U);
        EXPECT_EQ(analyzer.resident_count(), 3U);
    }

    TYPED_TEST(StreamedAnalyzersGpuTest, FrequencyLimitsHoldForAnExportedModelThatGivesAFrequency)
    {
        auto config = streamed_pitch("frequency");
        config.max_frequency = 300.0;
        StandardPitchAnalyzer analyzer(config);
        const auto got = analyzer.analyze_pitch(streamed_input(streamed_tone(437.0, 4000)));
        ASSERT_GT(got.confidence.size(), 40U);
        EXPECT_EQ(got.confidence[20], 0.0F);
        EXPECT_GT(got.network_frequencies[20], 400.0F);
    }

    TYPED_TEST(StreamedAnalyzersGpuTest, SpeechIsCutWhereTheProbabilitiesOfAnExportedModelCrossTheThreshold)
    {
        const auto audio = streamed_floats("hears.longer.in");
        Yantra::SpeechSegmenterConfig config;
        config.weights_path = streamed_voice().weights_path;
        config.stream = streamed_voice().stream;
        config.sample_rate = 8000;
        config.speech.leave_margin = 0.0;
        config.speech.min_speech = 0;
        config.speech.min_silence = 0;
        config.speech.padding = 0;
        auto sorted = streamed_floats("hears.longer.out");
        std::ranges::sort(sorted);
        config.speech.threshold = 0.5 * (static_cast<double>(sorted[23]) + static_cast<double>(sorted[24]));

        Yantra::RegionSpeechSegmenter segmenter(config);
        const auto got = segmenter.extract_segments(streamed_input(audio));
        ASSERT_EQ(got.probabilities.size(), 50U);
        std::vector<std::pair<size_t, size_t>> want;
        for (size_t i = 0; i < got.probabilities.size(); ++i) {
            if (got.probabilities[i] < config.speech.threshold)
                continue;
            if (want.empty() || want.back().second != i * 160)
                want.emplace_back(i * 160, i * 160);
            want.back().second = (i + 1) * 160;
        }
        ASSERT_GT(want.size(), 2U);
        EXPECT_EQ(got.speech, want);
        double sum = 0.0;
        for (size_t i = want[0].first / 160; i < want[0].second / 160; ++i)
            sum += got.probabilities[i];
        EXPECT_NEAR(got.confidence[0], sum / static_cast<double>((want[0].second - want[0].first) / 160), 1.0e-6);
    }

    template <typename Analyzer, typename Config>
    void streamed_expect_refused(const Config& config, std::string_view reason)
    {
        try {
            Analyzer analyzer(config);
            std::ignore = analyzer.record(std::vector<float>(4000, 0.1F));
            ADD_FAILURE() << "taken, and not refused with: " << reason;
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
        }
    }

    TYPED_TEST(StreamedAnalyzersGpuTest, AnExportThatDoesNotFitIsRefusedWithTheReason)
    {
        auto scores_as_voice = streamed_voice();
        scores_as_voice.weights_path = streamed_pitch("scores").weights_path;
        scores_as_voice.stream = streamed_pitch("scores").stream;
        streamed_expect_refused<StandardVadAnalyzer>(scores_as_voice, "25 values for each result");

        streamed_expect_refused<StandardPitchAnalyzer>(streamed_pitch("frequency_alone"), "no second output");

        auto candidates = streamed_pitch("frequency");
        candidates.candidates = 2;
        streamed_expect_refused<StandardPitchAnalyzer>(candidates, "no scores to find candidates");

        auto outside = streamed_pitch("scores");
        outside.min_frequency = 900.0;
        outside.max_frequency = 1000.0;
        streamed_expect_refused<StandardPitchAnalyzer>(outside, "between 900 and 1000");

        auto wrong_hop = streamed_voice();
        wrong_hop.stream->hop_size = 100;
        streamed_expect_refused<StandardVadAnalyzer>(wrong_hop, "stream");

        auto state_twice = streamed_voice();
        state_twice.stream->context = 2;
        EXPECT_NO_THROW(StandardVadAnalyzer { state_twice }) << "with context every run starts from zero";

        auto kept = streamed_voice();
        kept.keep_embeddings = true;
        streamed_expect_refused<StandardVadAnalyzer>(kept, "keep_embeddings");

        auto missing = streamed_voice();
        missing.weights_path = "tests/models/exported/nowhere.pt2";
        EXPECT_ANY_THROW(StandardVadAnalyzer { missing });

        auto backwards = streamed_pitch("scores");
        std::swap(backwards.lowest_score, backwards.highest_score);
        streamed_expect_refused<StandardPitchAnalyzer>(backwards, "cannot go from");

        auto no_rate = streamed_pitch("scores");
        no_rate.sample_rate = 0.0;
        streamed_expect_refused<StandardPitchAnalyzer>(no_rate, "is not a rate");
    }

    TYPED_TEST(StreamedAnalyzersGpuTest, SettingsLeftOpenAreWorkedOutAndGiveWhatTheWrittenOnesDo)
    {
        const auto audio = streamed_floats("hears.longer.in");
        auto open = streamed_voice();
        open.stream = InferenceGraph::Stream {};
        StandardVadAnalyzer written(streamed_voice());
        StandardVadAnalyzer worked_out(open);
        const auto want = written.analyze_speech(streamed_input(audio));
        const auto got = worked_out.analyze_speech(streamed_input(audio));
        EXPECT_EQ(worked_out.chunk_size(), 160U);
        EXPECT_EQ(got.probabilities, want.probabilities);
        EXPECT_EQ(got.chunk_positions, want.chunk_positions);

        const auto tensor = worked_out.probability_tensor();
        ASSERT_NE(tensor, nullptr);
        worked_out.reset();
        std::ignore = worked_out.analyze_speech(streamed_input(std::vector<float>(2000, 0.0F)));
        EXPECT_EQ(*tensor->get_data().template to_vector<float>(), want.probabilities) << "later runs write elsewhere";

        for (const std::string gives : { "scores", "frequency" }) {
            SCOPED_TRACE(gives);
            auto pitch = streamed_pitch(gives);
            pitch.stream = InferenceGraph::Stream {};
            StandardPitchAnalyzer sings(pitch);
            const auto analysis = sings.analyze_pitch(streamed_input(streamed_tone(220.0, 4000)));
            ASSERT_GT(analysis.positions.size(), 2U);
            EXPECT_EQ(analysis.positions[1] - analysis.positions[0], 64U);
        }
    }

} // namespace
} // namespace MayaFlux::Test
