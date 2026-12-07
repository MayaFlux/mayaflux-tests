#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <filesystem>
#include <fstream>
#include <random>
#include <thread>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/IO/Tensor/TorchFormat.hpp"
#include "MayaFlux/Kriya/Earshot.hpp"
#include "MayaFlux/Yantra/Analyzers/PitchAnalyzer.hpp"
#include "MayaFlux/Yantra/ComputeGrammar.hpp"
#include "MayaFlux/Yantra/Extractors/IntervalExtractor.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::swiftf0_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    namespace fs = std::filesystem;

    using namespace GpuDispatch;
    using Kakshya::TensorSet;
    using Yantra::GpuDispatchRecorder;
    using Yantra::PitchAnalysis;
    using Yantra::PitchAnalyzerConfig;
    using Yantra::StandardPitchAnalyzer;
    using Yantra::SwiftF0Model;

    enum class SwiftF0Stage : uint8_t {
        Pitch
    };

    constexpr size_t k_width = SwiftF0Model::values_per_frame;
    static_assert(Kriya::EarshotConsumer<StandardPitchAnalyzer> && Kriya::SubmittableConsumer<StandardPitchAnalyzer>);

    std::optional<TensorSet> swiftf0_weights()
    {
        const fs::path path = "data/tensors/swiftf0/weights.pt";
        if (!fs::exists(path))
            return std::nullopt;
        IO::TorchCheckpointReader reader;
        if (!reader.open(path.string()))
            return std::nullopt;
        return reader.read_tensors();
    }

    std::vector<float> swiftf0_floats(const fs::path& path)
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file)
            return {};
        std::vector<float> out(static_cast<size_t>(file.tellg()) / sizeof(float));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
        return out;
    }

    std::vector<Kakshya::DataVariant> swiftf0_input(std::span<const float> samples)
    {
        return { std::vector<double>(samples.begin(), samples.end()) };
    }

    std::vector<float> swiftf0_tone(double frequency, size_t count, float amplitude = 0.3F)
    {
        std::vector<float> out(count);
        for (size_t i = 0; i < count; ++i)
            out[i] = amplitude * static_cast<float>(std::sin(2.0 * std::numbers::pi * frequency * static_cast<double>(i) / 16000.0));
        return out;
    }

    std::vector<float> swiftf0_whole(SwiftF0Model& model, std::span<const float> samples)
    {
        auto out = model.process(samples);
        const auto tail = model.flush();
        out.insert(out.end(), tail.begin(), tail.end());
        return out;
    }

    void swiftf0_expect_same(const std::vector<float>& got, const std::vector<float>& want)
    {
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < want.size(); ++i)
            ASSERT_NEAR(got[i], want[i], 2.0e-3F) << "frame " << i / k_width << " value " << i % k_width;
    }

    template <typename Fixture>
    class SwiftF0GpuTest : public Fixture {
    protected:
        void SetUp() override
        {
            Fixture::SetUp();
            if (this->IsSkipped())
                return;
            auto loaded = swiftf0_weights();
            if (!loaded)
                GTEST_SKIP() << "data/tensors/swiftf0/weights.pt is not present";
            weights = std::move(*loaded);
        }

        TensorSet weights;
    };

    using SwiftF0HardwareOptions = ::testing::Types<GpuDispatchFixture<true>>;
    TYPED_TEST_SUITE(SwiftF0GpuTest, SwiftF0HardwareOptions);

    void swiftf0_expect_reference(const TensorSet& weights, const fs::path& audio_path, const fs::path& output_path)
    {
        const auto audio = swiftf0_floats(audio_path);
        const auto reference = swiftf0_floats(output_path);
        ASSERT_FALSE(audio.empty());
        ASSERT_FALSE(reference.empty());

        PitchAnalyzerConfig config;
        config.flush_tail = true;
        config.refine = false;
        StandardPitchAnalyzer analyzer(weights, config);
        const auto got = analyzer.analyze_pitch(swiftf0_input(audio));

        ASSERT_EQ(got.frequencies.size(), reference.size() / 2);
        std::vector<double> cents;
        double worst_confidence = 0.0;
        size_t flips = 0;
        for (size_t t = 0; t < got.frequencies.size(); ++t) {
            const float expected = reference[2 * t + 1];
            worst_confidence = std::max(worst_confidence, static_cast<double>(std::abs(got.confidence[t] - expected)));
            flips += std::abs(expected - 0.5F) > 0.05F && (got.confidence[t] > 0.5F) != (expected > 0.5F) ? 1 : 0;
            if (expected > 0.5F)
                cents.push_back(std::abs(1200.0 * std::log2(static_cast<double>(got.frequencies[t]) / reference[2 * t])));
        }
        ASSERT_GT(cents.size(), 20U);
        std::ranges::sort(cents);
        const double median = cents[cents.size() / 2];
        std::cout << audio_path.filename().string() << ": " << got.frequencies.size() << " frames, " << cents.size()
                  << " pitched, median " << median << " cents, worst " << cents.back() << ", worst confidence difference "
                  << worst_confidence << ", flips " << flips << '\n';
        EXPECT_LT(median, 0.5);
        EXPECT_LT(cents.back(), 12.0);
        EXPECT_LT(worst_confidence, 0.08);
        EXPECT_EQ(flips, 0U);
    }

    TYPED_TEST(SwiftF0GpuTest, AgreesWithThePublishedModelOnSyntheticAudio)
    {
        swiftf0_expect_reference(this->weights, "tests/models/swiftf0/swiftf0_reference_audio.f32", "tests/models/swiftf0/swiftf0_reference_output.f32");
    }

    TYPED_TEST(SwiftF0GpuTest, AgreesWithThePublishedModelOnSpeech)
    {
        swiftf0_expect_reference(this->weights, "tests/models/hubert_phoneme/hubert_speech_audio.f32", "tests/models/swiftf0/swiftf0_speech_output.f32");
    }

    TYPED_TEST(SwiftF0GpuTest, ASignalSplitIntoAnyPiecesGivesTheFramesOfOneCall)
    {
        const auto audio = swiftf0_floats("tests/models/swiftf0/swiftf0_reference_audio.f32");
        ASSERT_FALSE(audio.empty());
        SwiftF0Model model(this->weights);
        const auto whole = swiftf0_whole(model, audio);
        ASSERT_EQ(whole.size() / k_width, audio.size() / SwiftF0Model::hop);

        std::mt19937 engine(3);
        std::uniform_int_distribution<size_t> size(0, 3000);
        std::vector<float> pieces;
        for (size_t at = 0; at < audio.size();) {
            const size_t take = std::min(size(engine), audio.size() - at);
            const auto part = model.process(std::span<const float>(audio).subspan(at, take));
            pieces.insert(pieces.end(), part.begin(), part.end());
            at += take;
        }
        const auto tail = model.flush();
        pieces.insert(pieces.end(), tail.begin(), tail.end());
        swiftf0_expect_same(pieces, whole);
    }

    TYPED_TEST(SwiftF0GpuTest, ASignalLongerThanOneBatchHasNoSeam)
    {
        const auto audio = swiftf0_tone(197.3, 1300 * SwiftF0Model::hop);
        SwiftF0Model model(this->weights);
        const auto whole = swiftf0_whole(model, audio);
        ASSERT_EQ(whole.size() / k_width, 1300U);

        std::vector<float> pieces;
        for (size_t at = 0; at < audio.size(); at += 40000) {
            const auto part = model.process(std::span<const float>(audio).subspan(at, std::min<size_t>(40000, audio.size() - at)));
            pieces.insert(pieces.end(), part.begin(), part.end());
        }
        const auto tail = model.flush();
        pieces.insert(pieces.end(), tail.begin(), tail.end());
        swiftf0_expect_same(pieces, whole);
    }

    TYPED_TEST(SwiftF0GpuTest, AFrameArrivesOnlyAfterItsLookaheadAndShortStreamsStillGiveOne)
    {
        SwiftF0Model model(this->weights);
        const auto audio = swiftf0_tone(220.0, SwiftF0Model::lookahead_samples);
        EXPECT_TRUE(model.process(std::span<const float>(audio).first(audio.size() - 1)).empty());
        EXPECT_EQ(model.process(std::span<const float>(audio).last(1)).size(), k_width);
        model.reset();

        EXPECT_TRUE(model.flush().empty());
        for (const size_t count : { size_t { 1 }, size_t { 255 }, size_t { 256 }, size_t { 511 }, size_t { 512 } }) {
            const auto out = swiftf0_whole(model, std::span<const float>(audio).first(count));
            EXPECT_EQ(out.size() / k_width, std::max<size_t>(count / 256, 1)) << count;
            EXPECT_TRUE(std::ranges::all_of(out, [](float v) { return std::isfinite(v); })) << count;
            EXPECT_EQ(model.next_frame(), 0U);
        }
    }

    TYPED_TEST(SwiftF0GpuTest, OneSubmissionIsOutstandingAndALongTailEndsOverSeveral)
    {
        const auto audio = swiftf0_tone(311.0, 700 * SwiftF0Model::hop);
        SwiftF0Model model(this->weights);
        const auto want = swiftf0_whole(model, audio);

        EXPECT_FALSE(model.collect().has_value());
        ASSERT_TRUE(model.submit(audio, true));
        EXPECT_FALSE(model.submit(audio));
        EXPECT_THROW(std::ignore = model.process(audio), std::logic_error);

        std::vector<float> got;
        const auto take = [&] {
            std::optional<std::vector<float>> part;
            for (int attempt = 0; attempt < 5000 && !part; ++attempt) {
                part = model.collect();
                if (!part)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ASSERT_TRUE(part.has_value());
            got.insert(got.end(), part->begin(), part->end());
        };
        take();
        EXPECT_EQ(got.size() / k_width, 512U);
        EXPECT_THROW(std::ignore = model.submit(audio), std::logic_error);
        ASSERT_TRUE(model.submit({}));
        take();
        swiftf0_expect_same(got, want);
        EXPECT_EQ(model.next_frame(), 0U);
    }

    TYPED_TEST(SwiftF0GpuTest, ResidentConfidencesFeedAnIntervalScanOnTheDevice)
    {
        std::vector<float> audio(16000, 0.0F);
        for (const int k : { 1, 2, 3, 4 }) {
            const auto partial = swiftf0_tone(262.0 * k, 12000, 0.3F / static_cast<float>(k));
            for (size_t i = 0; i < partial.size(); ++i)
                audio[2000 + i] += partial[i];
        }

        SwiftF0Model offline(this->weights);
        const auto results = offline.process(audio);
        const auto frames = static_cast<Eigen::Index>(results.size() / k_width);
        Eigen::MatrixXd column(frames, 1);
        for (Eigen::Index t = 0; t < frames; ++t)
            column(t, 0) = results[static_cast<size_t>(t) * k_width + SwiftF0Model::bins];
        Yantra::IntervalExtractorConfig config;
        config.scan.samples_per_score = SwiftF0Model::hop;
        config.flush = true;
        config.length = static_cast<uint32_t>(audio.size());
        Yantra::MatrixIntervalExtractor reference(config);
        const auto want = reference.extract_intervals(column).channels[0].intervals;
        ASSERT_FALSE(want.empty());

        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        SwiftF0Model model(this->weights, recording);
        Yantra::MatrixIntervalExtractor chained(config);
        chained.share_recording(recording);
        chained.bind_scores(0, model.confidence_buffer());
        const size_t recorded = model.record(audio);
        ASSERT_EQ(recorded, static_cast<size_t>(frames));
        const std::array<uint32_t, 1> counts { static_cast<uint32_t>(recorded) };
        EXPECT_EQ(chained.extract_resident(counts).channels[0].intervals, want);
    }

    TYPED_TEST(SwiftF0GpuTest, RefinementFollowsAGlideThatTheNetworkAloneStaircases)
    {
        constexpr size_t count = 32000;
        std::vector<float> audio(count);
        std::vector<double> truth(count);
        double phase = 0.0;
        for (size_t i = 0; i < count; ++i) {
            truth[i] = 180.0 * std::pow(2.0, 0.6 * static_cast<double>(i) / count);
            phase += 2.0 * std::numbers::pi * truth[i] / 16000.0;
            audio[i] = static_cast<float>(0.2 * (std::sin(phase) + std::sin(2 * phase) / 2 + std::sin(3 * phase) / 3));
        }

        PitchAnalyzerConfig config;
        config.flush_tail = true;
        StandardPitchAnalyzer analyzer(this->weights, config);
        const auto got = analyzer.analyze_pitch(swiftf0_input(audio));
        config.refine = false;
        StandardPitchAnalyzer plain(this->weights, config);
        const auto network = plain.analyze_pitch(swiftf0_input(audio));

        ASSERT_EQ(got.frequencies.size(), network.frequencies.size());
        EXPECT_EQ(got.network_frequencies, network.frequencies);

        double refined_square = 0.0;
        double network_square = 0.0;
        size_t used = 0;
        for (size_t t = 8; t + 8 < got.frequencies.size(); ++t) {
            const double want = truth[got.positions[t]];
            refined_square += std::pow(1200.0 * std::log2(got.frequencies[t] / want), 2);
            network_square += std::pow(1200.0 * std::log2(got.network_frequencies[t] / want), 2);
            ++used;
        }
        const double refined = std::sqrt(refined_square / static_cast<double>(used));
        const double unrefined = std::sqrt(network_square / static_cast<double>(used));
        std::cout << "glide: refined " << refined << " cents rms, network " << unrefined << '\n';
        EXPECT_LT(refined, 1.0);
        EXPECT_LT(refined, unrefined);
    }

    TYPED_TEST(SwiftF0GpuTest, AStreamedAnalysisRefinesAsAWholeOneDoes)
    {
        const auto audio = swiftf0_floats("tests/models/swiftf0/swiftf0_reference_audio.f32");
        ASSERT_FALSE(audio.empty());
        PitchAnalyzerConfig config;
        config.flush_tail = true;
        StandardPitchAnalyzer whole(this->weights, config);
        const auto want = whole.analyze_pitch(swiftf0_input(audio));

        StandardPitchAnalyzer streamed(this->weights);
        std::vector<float> frequencies;
        std::vector<size_t> positions;
        const size_t body = audio.size() - 5000;
        for (size_t at = 0; at < body; at += 1111) {
            const auto part = streamed.analyze_pitch(swiftf0_input(std::span<const float>(audio).subspan(at, std::min<size_t>(1111, body - at))));
            frequencies.insert(frequencies.end(), part.frequencies.begin(), part.frequencies.end());
            positions.insert(positions.end(), part.positions.begin(), part.positions.end());
        }
        streamed.set_config(config);
        const auto last = streamed.analyze_pitch(swiftf0_input(std::span<const float>(audio).subspan(body)));
        frequencies.insert(frequencies.end(), last.frequencies.begin(), last.frequencies.end());
        positions.insert(positions.end(), last.positions.begin(), last.positions.end());

        ASSERT_EQ(positions, want.positions);
        for (size_t t = 0; t < frequencies.size(); ++t) {
            if (want.confidence[t] > 0.5F)
                ASSERT_NEAR(1200.0 * std::log2(frequencies[t] / want.frequencies[t]), 0.0, 0.5) << t;
        }

        const auto again = streamed.analyze_pitch(swiftf0_input(audio));
        EXPECT_EQ(again.positions, want.positions);
    }

    TYPED_TEST(SwiftF0GpuTest, AFinerContourFollowsTheSameStreamWholeOrInPieces)
    {
        const auto signal = swiftf0_tone(220.0, 16000);
        PitchAnalyzerConfig config;
        config.refine_hop = 40;

        auto whole_config = config;
        whole_config.flush_tail = true;
        StandardPitchAnalyzer whole(this->weights, whole_config);
        const auto expected = whole.analyze_pitch(swiftf0_input(signal));
        ASSERT_FALSE(expected.fine_positions.empty());
        ASSERT_EQ(expected.fine_positions.size(), expected.fine_frequencies.size());
        ASSERT_EQ(expected.fine_positions.size(), expected.fine_confidence.size());
        for (size_t i = 0; i < expected.fine_positions.size(); ++i)
            EXPECT_EQ(expected.fine_positions[i], i * 40);

        StandardPitchAnalyzer streamed(this->weights, config);
        std::vector<size_t> positions;
        std::vector<float> frequencies;
        for (size_t at = 0; at < signal.size(); at += 700) {
            const auto part = std::span<const float>(signal).subspan(at, std::min<size_t>(700, signal.size() - at));
            const auto got = streamed.analyze_pitch(swiftf0_input(part));
            positions.insert(positions.end(), got.fine_positions.begin(), got.fine_positions.end());
            frequencies.insert(frequencies.end(), got.fine_frequencies.begin(), got.fine_frequencies.end());
        }
        ASSERT_GT(positions.size(), 100U);
        for (size_t i = 0; i < positions.size(); ++i) {
            ASSERT_EQ(positions[i], expected.fine_positions[i]);
            if (positions[i] > 2000 && positions[i] < 12000)
                EXPECT_NEAR(frequencies[i], 220.0F, 1.0F) << positions[i];
        }
    }

    TYPED_TEST(SwiftF0GpuTest, HarmonicsAndCandidatesAreReportedPerFrameWhenAsked)
    {
        auto signal = swiftf0_tone(200.0, 16000, 0.4F);
        const auto second = swiftf0_tone(400.0, 16000, 0.1F);
        for (size_t i = 0; i < signal.size(); ++i)
            signal[i] += second[i];

        PitchAnalyzerConfig config;
        config.flush_tail = true;
        config.harmonics = 3;
        config.candidates = 3;
        StandardPitchAnalyzer analyzer(this->weights, config);
        const auto got = analyzer.analyze_pitch(swiftf0_input(signal));

        const size_t frames = got.frequencies.size();
        ASSERT_EQ(got.harmonic_amplitudes.size(), frames * 3);
        ASSERT_EQ(got.candidate_frequencies.size(), frames * 3);
        ASSERT_EQ(got.candidate_strengths.size(), frames * 3);
        for (size_t t = 10; t + 10 < frames; ++t) {
            EXPECT_NEAR(got.harmonic_amplitudes[t * 3], 0.4F, 0.02F);
            EXPECT_NEAR(got.harmonic_amplitudes[t * 3 + 1], 0.1F, 0.02F);
            EXPECT_LT(got.harmonic_amplitudes[t * 3 + 2], 0.02F);
            EXPECT_FLOAT_EQ(got.candidate_frequencies[t * 3], got.frequencies[t]);
            EXPECT_FLOAT_EQ(got.candidate_strengths[t * 3], 1.0F);
            EXPECT_LE(got.candidate_strengths[t * 3 + 1], 1.0F);
        }

        PitchAnalyzerConfig bare;
        bare.flush_tail = true;
        StandardPitchAnalyzer plain(this->weights, bare);
        const auto without = plain.analyze_pitch(swiftf0_input(signal));
        EXPECT_TRUE(without.harmonic_amplitudes.empty());
        EXPECT_TRUE(without.candidate_frequencies.empty());
        EXPECT_TRUE(without.fine_positions.empty());
    }

    TYPED_TEST(SwiftF0GpuTest, FrequencyLimitsSilenceWhatLiesOutsideAndImpossibleOnesAreRefused)
    {
        PitchAnalyzerConfig config;
        config.flush_tail = true;
        config.refine = false;
        config.min_frequency = 400.0;
        config.max_frequency = 600.0;
        StandardPitchAnalyzer analyzer(this->weights, config);
        const auto got = analyzer.analyze_pitch(swiftf0_input(swiftf0_tone(150.0, 16000)));
        ASSERT_FALSE(got.frequencies.empty());
        for (size_t t = 4; t + 4 < got.frequencies.size(); ++t) {
            EXPECT_GE(got.frequencies[t], 400.0F);
            EXPECT_LE(got.frequencies[t], 600.0F);
            EXPECT_EQ(got.confidence[t], 0.0F) << t;
        }

        config.min_frequency = 500.0;
        config.max_frequency = 400.0;
        EXPECT_THROW(StandardPitchAnalyzer(this->weights, config), std::invalid_argument);
        config = {};
        config.sample_rate = 48000.0;
        EXPECT_THROW(StandardPitchAnalyzer(this->weights, config), std::invalid_argument);
    }

    TYPED_TEST(SwiftF0GpuTest, BuiltFromItsConfigItRunsAsAGrammarRuleAndFollowsItsPath)
    {
        PitchAnalyzerConfig config;
        config.flush_tail = true;
        const auto analyzer = std::make_shared<StandardPitchAnalyzer>(config);
        const auto grammar = Yantra::ComputationGrammar::Builder()
                                 .rule(SwiftF0Stage::Pitch)
                                 .uses(analyzer)
                                 .build();

        const Yantra::Datum<std::vector<Kakshya::DataVariant>> input { swiftf0_input(swiftf0_tone(220.0, 16000)) };
        const auto out = grammar->template process<Eigen::MatrixXd>(input, SwiftF0Stage::Pitch);
        EXPECT_EQ(out.data.cols(), 2);
        EXPECT_GT(out.data.rows(), 10);

        config.weights_path = "data/tensors/nowhere/missing.pt";
        analyzer->set_config(config);
        EXPECT_THROW(static_cast<void>(analyzer->record(std::vector<float>(1024, 0.0F))), std::runtime_error);
    }

    TYPED_TEST(SwiftF0GpuTest, WeightsMissingOrMisshapenAreRefusedWithTheirName)
    {
        TensorSet missing = this->weights;
        std::erase_if(missing.tensors, [](const auto& t) { return t.spec().name == "blocks.3.n2.running_var"; });
        EXPECT_NE(SwiftF0Model::diagnose(missing).find("blocks.3.n2.running_var"), std::string::npos);
        EXPECT_THROW(SwiftF0Model { missing }, std::invalid_argument);
        EXPECT_FALSE(SwiftF0Model::diagnose(TensorSet {}).empty());
    }

} // namespace
} // namespace MayaFlux::Test
