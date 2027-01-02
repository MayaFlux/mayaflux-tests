#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <filesystem>
#include <fstream>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/IO/Tensor/SafetensorsFormat.hpp"
#include "MayaFlux/Yantra/Analyzers/PhonemeAnalyzer.hpp"
#include "MayaFlux/Yantra/Inference/Models/HubertPhonemeModel.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    namespace fs = std::filesystem;

    using namespace GpuDispatch;
    using IO::SafetensorsReader;
    using Kakshya::TensorSet;
    using Yantra::HubertPhonemeModel;
    using Yantra::PhonemeAnalyzerConfig;
    using Yantra::PhonemeMethod;
    using Yantra::StandardPhonemeAnalyzer;

    const fs::path k_hubert_weights = "data/tensors/hubert_phoneme/hubert_base_phoneme_en.safetensors";
    constexpr size_t k_classes = HubertPhonemeModel::classes;
    constexpr float k_posterior_tolerance = 2.0e-3F;

    const std::optional<TensorSet>& hubert_weights()
    {
        static const std::optional<TensorSet> weights = []() -> std::optional<TensorSet> {
            if (!fs::exists(k_hubert_weights)) {
                return std::nullopt;
            }
            SafetensorsReader reader;
            if (!reader.open(k_hubert_weights.string())) {
                return std::nullopt;
            }
            return reader.read_tensors();
        }();
        return weights;
    }

    std::vector<float> hubert_floats(const fs::path& path)
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            return {};
        }
        std::vector<float> out(static_cast<size_t>(file.tellg()) / sizeof(float));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
        return out;
    }

    std::vector<std::string> phonemes_of(const std::vector<float>& posteriors)
    {
        std::vector<std::string> out;
        uint32_t previous = HubertPhonemeModel::blank_class;
        for (size_t frame = 0; frame < posteriors.size() / k_classes; ++frame) {
            const float* row = posteriors.data() + frame * k_classes;
            const auto top = static_cast<uint32_t>(std::max_element(row, row + k_classes) - row);
            if (top != previous && top < HubertPhonemeModel::phonemes) {
                out.emplace_back(HubertPhonemeModel::label(top));
            }
            previous = top;
        }
        return out;
    }

    std::vector<Kakshya::DataVariant> hubert_input(const std::vector<float>& audio)
    {
        return { std::vector<double>(audio.begin(), audio.end()) };
    }

    template <typename Fixture>
    class HubertPhonemeGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(HubertPhonemeGpuTest, HardwareOptions);

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, PosteriorsMatchTheOriginalNetworkOnTheReferenceSignal, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        const auto audio = hubert_floats("tests/models/hubert_phoneme/hubert_reference_audio.f32");
        const auto want = hubert_floats("tests/models/hubert_phoneme/hubert_reference_posteriors.f32");
        if (!weights || audio.empty() || want.empty()) {
            GTEST_SKIP() << "the HuBERT weights or the reference fixture are not present";
        }
        HubertPhonemeModel model(*weights);

        const auto got = model.process(audio);

        ASSERT_EQ(got.size(), want.size());
        ASSERT_EQ(got.size(), HubertPhonemeModel::frame_count(audio.size()) * k_classes);
        for (size_t n = 0; n < want.size(); ++n) {
            EXPECT_NEAR(got[n], want[n], k_posterior_tolerance) << "frame " << n / k_classes << " class " << n % k_classes;
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, RecordedSpeechGivesTheOriginalNetworksPosteriorsAndPhonemes, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        const auto audio = hubert_floats("tests/models/hubert_phoneme/hubert_speech_audio.f32");
        const auto want = hubert_floats("tests/models/hubert_phoneme/hubert_speech_posteriors.f32");
        if (!weights || audio.empty() || want.empty()) {
            GTEST_SKIP() << "the HuBERT weights or the speech fixture are not present";
        }
        HubertPhonemeModel model(*weights);

        const auto got = model.process(audio);

        ASSERT_EQ(got.size(), want.size());
        for (size_t n = 0; n < want.size(); ++n) {
            EXPECT_NEAR(got[n], want[n], k_posterior_tolerance) << "frame " << n / k_classes << " class " << n % k_classes;
        }
        const auto phonemes = phonemes_of(got);
        EXPECT_EQ(phonemes, phonemes_of(want));
        const std::vector<std::string> opening { "G", "OW", "IH", "NG", "AH", "L", "AO", "NG" };
        ASSERT_GE(phonemes.size(), opening.size());
        EXPECT_TRUE(std::equal(opening.begin(), opening.end(), phonemes.begin()));
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, EveryFrameIsADistributionAndTheStatesHaveOneRowPerFrame, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        const auto audio = hubert_floats("tests/models/hubert_phoneme/hubert_speech_audio.f32");
        if (!weights || audio.empty()) {
            GTEST_SKIP() << "the HuBERT weights or the speech fixture are not present";
        }
        HubertPhonemeModel model(*weights);

        const auto posteriors = model.process(audio);
        const auto states = model.hidden_states();

        const size_t frames = HubertPhonemeModel::frame_count(audio.size());
        ASSERT_EQ(model.resident_frames(), frames);
        ASSERT_EQ(posteriors.size(), frames * k_classes);
        ASSERT_EQ(states.size(), frames * HubertPhonemeModel::hidden_width);
        for (size_t frame = 0; frame < frames; ++frame) {
            const auto row = std::span(posteriors).subspan(frame * k_classes, k_classes);
            EXPECT_NEAR(std::accumulate(row.begin(), row.end(), 0.0), 1.0, 1.0e-4) << "frame " << frame;
        }
        EXPECT_TRUE(std::ranges::all_of(states, [](float value) { return std::isfinite(value); }));
        EXPECT_TRUE(std::ranges::any_of(states, [](float value) { return value != 0.0F; }));
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, ASecondUtteranceIsNotAffectedByTheFirst, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        const auto speech = hubert_floats("tests/models/hubert_phoneme/hubert_speech_audio.f32");
        const auto signal = hubert_floats("tests/models/hubert_phoneme/hubert_reference_audio.f32");
        if (!weights || speech.empty() || signal.empty()) {
            GTEST_SKIP() << "the HuBERT weights or the fixtures are not present";
        }
        HubertPhonemeModel fresh(*weights);
        const auto want = fresh.process(signal);

        HubertPhonemeModel reused(*weights);
        static_cast<void>(reused.process(speech));
        const auto got = reused.process(signal);

        EXPECT_EQ(got, want);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, AnUtteranceShorterThanOneFrameGivesNothingAndOneTooLongIsRefused, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/hubert_phoneme/hubert_base_phoneme_en.safetensors is not present";
        }
        HubertPhonemeModel model(*weights);

        EXPECT_TRUE(model.process(std::vector<float>(HubertPhonemeModel::frame_span - 1, 0.1F)).empty());
        EXPECT_EQ(model.resident_frames(), 0U);
        EXPECT_THROW(static_cast<void>(model.process(std::vector<float>(HubertPhonemeModel::max_samples + 1, 0.0F))), std::invalid_argument);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, TheAnalyzerReportsThePhonemesTheirFramesAndTheBroadClasses, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        const auto audio = hubert_floats("tests/models/hubert_phoneme/hubert_speech_audio.f32");
        const auto want = hubert_floats("tests/models/hubert_phoneme/hubert_speech_posteriors.f32");
        if (!weights || audio.empty() || want.empty()) {
            GTEST_SKIP() << "the HuBERT weights or the speech fixture are not present";
        }
        PhonemeAnalyzerConfig config;
        config.method = PhonemeMethod::BROAD_CLASSES;
        config.keep_embeddings = true;
        StandardPhonemeAnalyzer analyzer(*weights, config);

        const auto output = analyzer.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { hubert_input(audio) });
        const auto analysis = analyzer.get_phoneme_analysis();

        const size_t frames = want.size() / k_classes;
        ASSERT_EQ(analysis.frames, frames);
        ASSERT_EQ(analysis.best.size(), frames);
        ASSERT_EQ(analysis.frame_positions.size(), frames);
        EXPECT_EQ(analysis.frame_positions[1], (std::pair<size_t, size_t> { 320, 720 }));
        EXPECT_EQ(analysis.embeddings.size(), frames * HubertPhonemeModel::hidden_width);

        std::vector<std::string> names;
        for (const auto& event : analysis.events) {
            names.emplace_back(HubertPhonemeModel::label(event.phoneme));
            EXPECT_EQ(event.sample, event.frame * HubertPhonemeModel::frame_hop);
            EXPECT_EQ(analysis.best[event.frame], static_cast<uint32_t>(event.phoneme));
            EXPECT_GT(event.probability, 1.0F / k_classes);
        }
        EXPECT_EQ(names, phonemes_of(want));

        ASSERT_EQ(output.data.cols(), 3);
        ASSERT_EQ(static_cast<size_t>(output.data.rows()), frames);
        for (Eigen::Index frame = 0; frame < output.data.rows(); ++frame) {
            EXPECT_NEAR(output.data.row(frame).sum(), 1.0, 1.0e-4) << "frame " << frame;
        }
        const auto& first = analysis.events.front();
        EXPECT_FALSE(HubertPhonemeModel::is_vowel(first.phoneme));
        EXPECT_GT(output.data(static_cast<Eigen::Index>(first.frame), 1), output.data(static_cast<Eigen::Index>(first.frame), 0));

        EXPECT_EQ(analysis.events.front().start, 0U);
        EXPECT_EQ(analysis.events.back().end, audio.size());
        for (size_t k = 0; k < analysis.events.size(); ++k) {
            const auto& event = analysis.events[k];
            EXPECT_LT(event.start, event.end);
            EXPECT_LE(event.start, event.sample + HubertPhonemeModel::frame_span);
            EXPECT_GT(event.end, event.sample);
            if (k > 0) {
                EXPECT_EQ(event.start, analysis.events[k - 1].end);
            }
        }

        const auto regions = Yantra::phoneme_regions(analysis, 0, 0);
        ASSERT_EQ(regions.regions.size(), analysis.events.size());
        EXPECT_EQ(regions.regions.front().label, std::optional<std::string>("G"));
        ASSERT_NE(regions.regions.front().get<Yantra::PhonemeEvent>(), nullptr);
        EXPECT_EQ(regions.regions.front().get<Yantra::PhonemeEvent>()->phoneme, first.phoneme);
        EXPECT_NE(analysis.posterior_tensor("posteriors"), nullptr);
        EXPECT_NE(analysis.embedding_tensor("states"), nullptr);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, CompositeOutputIsOneRecordPerRecognisedPhoneme, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        const auto audio = hubert_floats("tests/models/hubert_phoneme/hubert_speech_audio.f32");
        const auto want = hubert_floats("tests/models/hubert_phoneme/hubert_speech_posteriors.f32");
        if (!weights || audio.empty() || want.empty()) {
            GTEST_SKIP() << "the HuBERT weights or the speech fixture are not present";
        }
        Yantra::CompositePhonemeAnalyzer analyzer(*weights);

        const auto output = analyzer.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { hubert_input(audio) });
        const auto analysis = analyzer.get_phoneme_analysis();

        const auto names = phonemes_of(want);
        ASSERT_EQ(output.data.size(), names.size());
        ASSERT_EQ(analysis.events.size(), names.size());
        ASSERT_NE(output.facets.template get<Yantra::PhonemeAnalysis>(), nullptr);
        for (size_t row = 0; row < names.size(); ++row) {
            const auto record = output.data.at(row);
            ASSERT_TRUE(record.has_value());
            const auto& event = analysis.events[row];
            EXPECT_EQ(record->text("phoneme"), std::optional<std::string_view>(names[row]));
            EXPECT_EQ(record->template get<uint32_t>("class"), std::optional<uint32_t>(static_cast<uint32_t>(event.phoneme)));
            EXPECT_EQ(record->template get<uint64_t>("frame"), std::optional<uint64_t>(event.frame));
            EXPECT_EQ(record->template get<uint64_t>("sample"), std::optional<uint64_t>(event.frame * HubertPhonemeModel::frame_hop));
            EXPECT_EQ(record->template get<uint64_t>("start"), std::optional<uint64_t>(event.start));
            EXPECT_EQ(record->template get<uint64_t>("end"), std::optional<uint64_t>(event.end));
            EXPECT_EQ(record->template get<double>("probability"), std::optional<double>(event.probability));
            EXPECT_EQ(record->template get<uint8_t>("vowel"), std::optional<uint8_t>(HubertPhonemeModel::is_vowel(event.phoneme) ? 1 : 0));
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, HeldClassesMarkEveryFrameOnceAndFollowTheEstimatedRanges, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        const auto audio = hubert_floats("tests/models/hubert_phoneme/hubert_speech_audio.f32");
        if (!weights || audio.empty()) {
            GTEST_SKIP() << "the HuBERT weights or the speech fixture are not present";
        }
        PhonemeAnalyzerConfig config;
        config.method = PhonemeMethod::HELD_CLASSES;
        StandardPhonemeAnalyzer analyzer(*weights, config);

        const auto output = analyzer.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { hubert_input(audio) });
        const auto analysis = analyzer.get_phoneme_analysis();

        ASSERT_EQ(output.data.cols(), 3);
        ASSERT_EQ(static_cast<size_t>(output.data.rows()), analysis.frames);
        for (Eigen::Index frame = 0; frame < output.data.rows(); ++frame) {
            EXPECT_EQ(output.data.row(frame).sum(), 1.0) << "frame " << frame;
        }
        for (const auto& event : analysis.events) {
            const auto frame = static_cast<Eigen::Index>(event.frame);
            const size_t centre = event.frame * HubertPhonemeModel::frame_hop + HubertPhonemeModel::frame_span / 2;
            if (event.start <= centre && centre < event.end) {
                EXPECT_EQ(output.data(frame, HubertPhonemeModel::is_vowel(event.phoneme) ? 0 : 1), 1.0) << "frame " << frame;
            }
        }
        EXPECT_GT(output.data.col(0).sum(), 0.0);
        EXPECT_GT(output.data.col(1).sum(), 0.0);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, FamilyAndPhonemeColumnsAgreeWithTheBroadOnes, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        const auto audio = hubert_floats("tests/models/hubert_phoneme/hubert_speech_audio.f32");
        if (!weights || audio.empty()) {
            GTEST_SKIP() << "the HuBERT weights or the speech fixture are not present";
        }
        StandardPhonemeAnalyzer analyzer(*weights);
        const auto run = [&](PhonemeMethod method) {
            PhonemeAnalyzerConfig config;
            config.method = method;
            analyzer.set_config(config);
            return analyzer.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { hubert_input(audio) }).data;
        };

        const auto broad = run(PhonemeMethod::BROAD_CLASSES);
        const auto held = run(PhonemeMethod::HELD_CLASSES);
        const auto families = run(PhonemeMethod::FAMILIES);
        const auto held_families = run(PhonemeMethod::HELD_FAMILIES);
        const auto held_phonemes = run(PhonemeMethod::HELD_PHONEMES);

        ASSERT_EQ(families.cols(), 9);
        ASSERT_EQ(held_families.cols(), 9);
        ASSERT_EQ(held_phonemes.cols(), static_cast<Eigen::Index>(HubertPhonemeModel::phonemes) + 1);
        ASSERT_EQ(held_phonemes.rows(), held.rows());
        for (Eigen::Index frame = 0; frame < held.rows(); ++frame) {
            EXPECT_NEAR(families.row(frame).sum(), 1.0, 1.0e-4) << "frame " << frame;
            EXPECT_NEAR(families(frame, 0), broad(frame, 0), 1.0e-9) << "frame " << frame;
            EXPECT_NEAR(families(frame, 8), broad(frame, 2), 1.0e-9) << "frame " << frame;
            EXPECT_EQ(held_families.row(frame).sum(), 1.0) << "frame " << frame;
            EXPECT_EQ(held_phonemes.row(frame).sum(), 1.0) << "frame " << frame;
            EXPECT_EQ(held_families(frame, 0), held(frame, 0)) << "frame " << frame;
            EXPECT_EQ(held_families(frame, 8), held(frame, 2)) << "frame " << frame;
            EXPECT_EQ(held_phonemes(frame, static_cast<Eigen::Index>(HubertPhonemeModel::phonemes)), held(frame, 2)) << "frame " << frame;
            for (uint32_t phoneme = 0; phoneme < HubertPhonemeModel::phonemes; ++phoneme) {
                if (held_phonemes(frame, phoneme) == 1.0) {
                    EXPECT_EQ(held_families(frame, static_cast<Eigen::Index>(Yantra::family_column(Yantra::family_of(static_cast<Yantra::Phoneme>(phoneme))))), 1.0) << "frame " << frame;
                }
            }
        }
    }

    template <typename Source>
    auto hubert_collected(Source& source)
    {
        while (!source.ready()) {
            std::this_thread::yield();
        }
        return source.collect();
    }

    std::vector<float> hubert_wave(size_t samples)
    {
        std::vector<float> out(samples);
        for (size_t i = 0; i < samples; ++i) {
            out[i] = static_cast<float>(0.3 * std::sin(0.07 * static_cast<double>(i)) + 0.2 * std::sin(0.31 * static_cast<double>(i)));
        }
        return out;
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, ASubmittedUtteranceGivesWhatProcessGivesOneAtATime, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/hubert_phoneme/hubert_base_phoneme_en.safetensors is not present";
        }
        const auto audio = hubert_wave(8000);
        HubertPhonemeModel model(*weights);
        const auto want = model.process(audio);
        const auto states = model.hidden_states();
        std::ignore = model.process(hubert_wave(3200));

        EXPECT_TRUE(model.ready());
        EXPECT_FALSE(model.collect().has_value());
        ASSERT_TRUE(model.submit(audio));
        EXPECT_FALSE(model.submit(audio));
        EXPECT_THROW(std::ignore = model.process(audio), std::logic_error);

        const auto got = hubert_collected(model);
        ASSERT_TRUE(got.has_value());
        EXPECT_EQ(*got, want);
        EXPECT_EQ(model.hidden_states(), states);
        EXPECT_FALSE(model.collect().has_value());
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, ASubmissionTooShortIsEmptyAndOneTooLongLeavesNothingOutstanding, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/hubert_phoneme/hubert_base_phoneme_en.safetensors is not present";
        }
        HubertPhonemeModel model(*weights);

        ASSERT_TRUE(model.submit(std::vector<float>(399, 0.0F)));
        const auto none = hubert_collected(model);
        ASSERT_TRUE(none.has_value());
        EXPECT_TRUE(none->empty());
        EXPECT_EQ(model.resident_frames(), 0U);

        EXPECT_THROW(std::ignore = model.submit(std::vector<float>(HubertPhonemeModel::max_samples + 1, 0.0F)), std::invalid_argument);
        EXPECT_FALSE(model.collect().has_value());
        EXPECT_TRUE(model.submit(hubert_wave(3200)));
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, SharedWeightsAreNotCopiedAndAreLetGoOnceTheyAreOnTheDevice, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/hubert_phoneme/hubert_base_phoneme_en.safetensors is not present";
        }
        const auto shared = std::make_shared<const TensorSet>(*weights);
        const auto audio = hubert_wave(8000);
        StandardPhonemeAnalyzer analyzer(shared);
        StandardPhonemeAnalyzer other(shared);
        EXPECT_EQ(shared.use_count(), 3);

        const auto first = analyzer.analyze_phonemes(hubert_input(audio));
        EXPECT_EQ(shared.use_count(), 2);
        EXPECT_EQ(other.analyze_phonemes(hubert_input(audio)).posteriors, first.posteriors);
        EXPECT_EQ(shared.use_count(), 1);
        EXPECT_EQ(analyzer.analyze_phonemes(hubert_input(audio)).posteriors, first.posteriors);

        EXPECT_THROW(StandardPhonemeAnalyzer(std::shared_ptr<const TensorSet> {}), std::invalid_argument);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, HubertPhonemeGpuTest, TheSubmittedAnalysisMatchesTheBlockingOne, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto& weights = hubert_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/hubert_phoneme/hubert_base_phoneme_en.safetensors is not present";
        }
        const auto audio = hubert_wave(8000);
        PhonemeAnalyzerConfig config;
        config.keep_embeddings = true;
        StandardPhonemeAnalyzer analyzer(*weights, config);
        const auto want = analyzer.analyze_phonemes(hubert_input(audio));

        ASSERT_TRUE(analyzer.submit(hubert_input(audio)));
        EXPECT_FALSE(analyzer.submit(hubert_input(audio)));
        const auto got = hubert_collected(analyzer);

        ASSERT_TRUE(got.has_value());
        EXPECT_EQ(got->frames, want.frames);
        EXPECT_EQ(got->posteriors, want.posteriors);
        EXPECT_EQ(got->embeddings, want.embeddings);
        EXPECT_EQ(got->frame_positions, want.frame_positions);
        ASSERT_EQ(got->events.size(), want.events.size());
        for (size_t k = 0; k < want.events.size(); ++k) {
            EXPECT_EQ(got->events[k].start, want.events[k].start);
            EXPECT_EQ(got->events[k].end, want.events[k].end);
        }
        EXPECT_FALSE(analyzer.submit(std::vector<Kakshya::DataVariant> { std::vector<double>(800, 0.0), std::vector<double>(800, 0.0) }));
    }

    TEST(HubertPhonemeLayoutTest, EveryPhonemeIsTheClassTheNetworkNamesIt)
    {
        using Yantra::Phoneme;
        ASSERT_EQ(Reflect::enum_count<Phoneme>(), HubertPhonemeModel::phonemes);
        for (uint32_t index = 0; index < HubertPhonemeModel::phonemes; ++index) {
            const auto phoneme = static_cast<Phoneme>(index);
            EXPECT_EQ(Reflect::enum_to_string(phoneme), HubertPhonemeModel::label(index)) << index;
            EXPECT_EQ(HubertPhonemeModel::label(phoneme), HubertPhonemeModel::label(index)) << index;
            EXPECT_EQ(HubertPhonemeModel::is_vowel(phoneme), HubertPhonemeModel::is_vowel(index)) << index;
        }
        EXPECT_EQ(HubertPhonemeModel::label(Phoneme::NG), "NG");
    }

    TEST(HubertPhonemeLayoutTest, EveryPhonemeHasOneFamilyAndTheVowelFamilyIsTheVowels)
    {
        using Yantra::Phoneme;
        using Yantra::PhonemeFamily;
        const auto vocabulary = HubertPhonemeModel::vocabulary();
        std::array<size_t, Yantra::phoneme_family_columns> counts {};
        for (uint32_t index = 0; index < HubertPhonemeModel::classes; ++index) {
            const auto family = vocabulary.families[index];
            ++counts[Yantra::family_column(family)];
            EXPECT_EQ(family == PhonemeFamily::VOWEL, HubertPhonemeModel::is_vowel(index)) << index;
            EXPECT_EQ(family == PhonemeFamily::NONE, index >= HubertPhonemeModel::phonemes) << index;
        }
        EXPECT_EQ(counts, (std::array<size_t, Yantra::phoneme_family_columns> { 15, 6, 2, 8, 1, 3, 2, 2, 4 }));

        EXPECT_EQ(Yantra::family_of(Phoneme::NG), PhonemeFamily::NASAL);
        EXPECT_EQ(Yantra::family_of(Phoneme::JH), PhonemeFamily::AFFRICATE);
        EXPECT_EQ(Yantra::family_of(Phoneme::HH), PhonemeFamily::ASPIRATE);
        EXPECT_EQ(Yantra::family_of(Phoneme::R), PhonemeFamily::LIQUID);
        EXPECT_EQ(Yantra::family_of(Phoneme::Y), PhonemeFamily::SEMIVOWEL);
        EXPECT_EQ(Yantra::family_of(Phoneme::ZH), PhonemeFamily::FRICATIVE);
        EXPECT_EQ(Yantra::family_of(Phoneme::T), PhonemeFamily::STOP);
    }

    TEST(PhonemeTextTest, SymbolsAndFamilyNamesAreReadInTheOrderWritten)
    {
        using enum Yantra::Phoneme;
        using Phonemes = std::vector<Yantra::Phoneme>;
        EXPECT_EQ(Yantra::phonemes_from_text("HH AH L OW"), std::optional<Phonemes>(Phonemes { HH, AH, L, OW }));
        EXPECT_EQ(Yantra::phonemes_from_text("  S\t\nnasal  "), std::optional<Phonemes>(Phonemes { S, M, N, NG }));
        EXPECT_EQ(Yantra::phonemes_from_text("Liquid"), std::optional<Phonemes>(Phonemes { L, R }));
        EXPECT_EQ(Yantra::phonemes_from_text("semivowel"), std::optional<Phonemes>(Phonemes { W, Y }));
        EXPECT_EQ(Yantra::phonemes_from_text(""), std::optional<Phonemes>(Phonemes {}));
        EXPECT_EQ(Yantra::phonemes_from_text("   "), std::optional<Phonemes>(Phonemes {}));
    }

    TEST(PhonemeTextTest, AWordThatIsNeitherRefusesTheWholeText)
    {
        for (const char* bad : { "XX", "s", "AA1", "[PAD]", "S,SH", "none", "nasal|stop", "S SH hum" }) {
            EXPECT_FALSE(Yantra::phonemes_from_text(bad).has_value()) << bad;
        }
    }

    TEST(PhonemeRecordTest, ColumnsFillTheNumericFieldsInOrderAndLeaveTextAbsent)
    {
        Yantra::DataStructureInfo info;
        info.composite_layout = Yantra::phoneme_record_layout();
        const std::vector<std::vector<double>> columns { { 14.0, 24.0 }, { 9.0, 13.0 }, { 2880.0, 4160.0 }, { 0.0, 3560.0 }, { 3560.0, 4840.0 }, { 0.75, 0.5 }, { 0.0, 1.0 }, { 8.0, 1.0 } };

        const auto records = Yantra::OperationHelper::reconstruct_from_double<Kakshya::CompositeArray>(columns, info);

        ASSERT_EQ(records.size(), 2U);
        EXPECT_FALSE(records.at(0)->has("phoneme"));
        EXPECT_EQ(records.at(1)->get<uint32_t>("class"), std::optional<uint32_t>(24));
        EXPECT_EQ(records.at(1)->get<uint64_t>("sample"), std::optional<uint64_t>(4160));
        EXPECT_EQ(records.at(1)->get<uint64_t>("end"), std::optional<uint64_t>(4840));
        EXPECT_EQ(records.at(0)->get<double>("probability"), std::optional<double>(0.75));
        EXPECT_EQ(records.at(1)->get<uint8_t>("vowel"), std::optional<uint8_t>(1));
        EXPECT_EQ(records.at(0)->get<uint8_t>("family"), std::optional<uint8_t>(8));

        const auto datum = Yantra::OperationHelper::reconstruct_from_double<Yantra::Datum<Kakshya::CompositeArray>>(columns, info);
        EXPECT_EQ(datum.data.size(), 2U);
    }

    TEST(PhonemeRecordTest, ColumnsThatDoNotFitTheLayoutAreRefused)
    {
        Yantra::DataStructureInfo info;
        const std::vector<std::vector<double>> columns { { 1.0 }, { 2.0 } };
        EXPECT_THROW(static_cast<void>(Yantra::OperationHelper::reconstruct_from_double<Kakshya::CompositeArray>(columns, info)), std::runtime_error);

        info.composite_layout = Yantra::phoneme_record_layout();
        const std::vector<std::vector<double>> uneven { { 1.0, 2.0 }, { 3.0 } };
        EXPECT_THROW(static_cast<void>(Yantra::OperationHelper::reconstruct_from_double<Kakshya::CompositeArray>(uneven, info)), std::runtime_error);
        const std::vector<std::vector<double>> many(9, std::vector<double> { 1.0 });
        EXPECT_THROW(static_cast<void>(Yantra::OperationHelper::reconstruct_from_double<Kakshya::CompositeArray>(many, info)), std::runtime_error);
        const std::vector<std::vector<double>> fractional { { 1.5 } };
        EXPECT_THROW(static_cast<void>(Yantra::OperationHelper::reconstruct_from_double<Kakshya::CompositeArray>(fractional, info)), std::invalid_argument);
    }

    TEST(HubertPhonemeLayoutTest, FramesFollowTheConvolutionLengths)
    {
        EXPECT_EQ(HubertPhonemeModel::frame_count(399), 0U);
        EXPECT_EQ(HubertPhonemeModel::frame_count(400), 1U);
        EXPECT_EQ(HubertPhonemeModel::frame_count(719), 1U);
        EXPECT_EQ(HubertPhonemeModel::frame_count(720), 2U);
        EXPECT_EQ(HubertPhonemeModel::frame_count(32000), 99U);
        EXPECT_EQ(HubertPhonemeModel::frame_count(48000), 149U);
    }

    TEST(HubertPhonemeLayoutTest, ClassesAreNamedAndVowelsAreKnown)
    {
        EXPECT_EQ(HubertPhonemeModel::label(0), "AA");
        EXPECT_EQ(HubertPhonemeModel::label(38), "ZH");
        EXPECT_EQ(HubertPhonemeModel::label(HubertPhonemeModel::blank_class), "[PAD]");
        EXPECT_TRUE(HubertPhonemeModel::label(HubertPhonemeModel::classes).empty());
        size_t vowels = 0;
        for (uint32_t index = 0; index < HubertPhonemeModel::classes; ++index) {
            vowels += HubertPhonemeModel::is_vowel(index) ? 1 : 0;
        }
        EXPECT_EQ(vowels, 15U);
        EXPECT_TRUE(HubertPhonemeModel::is_vowel(17));
        EXPECT_FALSE(HubertPhonemeModel::is_vowel(28));
        EXPECT_FALSE(HubertPhonemeModel::is_vowel(HubertPhonemeModel::blank_class));
    }

    MAYAFLUX_TEST_WITH(TEST, HubertPhonemeWeightsTest, DiagnoseNamesTheFirstProblem, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights>() }))
    {
        const auto& weights = hubert_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/hubert_phoneme/hubert_base_phoneme_en.safetensors is not present";
        }
        EXPECT_TRUE(HubertPhonemeModel::diagnose(*weights).empty());
        EXPECT_EQ(weights->tensors.size(), 212U);

        EXPECT_NE(HubertPhonemeModel::diagnose(TensorSet {}).find("missing tensor 'hubert.feature_extractor.conv_layers.0.conv.weight'"), std::string::npos);

        TensorSet incomplete = *weights;
        std::erase_if(incomplete.tensors, [](const Kakshya::TensorData& tensor) {
            return tensor.spec().name == "hubert.encoder.layers.7.attention.k_proj.bias";
        });
        EXPECT_NE(HubertPhonemeModel::diagnose(incomplete).find("hubert.encoder.layers.7.attention.k_proj.bias"), std::string::npos);
    }

    TEST(HubertPhonemeWeightsTest, TheAnalyzerRejectsWeightsThatDoNotFitAndAnotherRate)
    {
        EXPECT_THROW(StandardPhonemeAnalyzer(TensorSet {}), std::invalid_argument);

        PhonemeAnalyzerConfig config;
        EXPECT_TRUE(StandardPhonemeAnalyzer::diagnose(config).empty());
        config.sample_rate = 48000.0;
        EXPECT_NE(StandardPhonemeAnalyzer::diagnose(config).find("48000"), std::string::npos);
        const auto& weights = hubert_weights();
        if (weights) {
            EXPECT_THROW(StandardPhonemeAnalyzer(*weights, config), std::invalid_argument);
        }
    }

} // namespace
} // namespace MayaFlux::Test
