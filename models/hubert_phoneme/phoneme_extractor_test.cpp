#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <filesystem>
#include <fstream>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/IO/Tensor/SafetensorsFormat.hpp"
#include "MayaFlux/Yantra/Extractors/PhonemeExtractor.hpp"
#include "MayaFlux/Yantra/Extractors/SpeechSegmenter.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    namespace fs = std::filesystem;

    using namespace GpuDispatch;
    using IO::SafetensorsReader;
    using Kakshya::TensorSet;
    using Yantra::AudioPhonemeExtractor;
    using Yantra::HubertPhonemeModel;
    using Yantra::PhonemeExtraction;
    using Yantra::PhonemeExtractorConfig;
    using Yantra::PhonemeSelection;
    using Yantra::RegionPhonemeExtractor;
    using Yantra::StandardPhonemeExtractor;

    const fs::path k_vad_weights = "data/tensors/silero/silero_vad_16k.safetensors";
    const fs::path k_phoneme_extractor_hubert_weights = "data/tensors/hubert_phoneme/hubert_base_phoneme_en.safetensors";
    const fs::path k_speech = "tests/models/hubert_phoneme/hubert_speech_audio.f32";
    constexpr size_t k_silence = 16000;

    std::optional<TensorSet> read_weights(const fs::path& path)
    {
        if (!fs::exists(path)) {
            return std::nullopt;
        }
        SafetensorsReader reader;
        if (!reader.open(path.string())) {
            return std::nullopt;
        }
        return reader.read_tensors();
    }

    std::vector<float> read_floats(const fs::path& path)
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

    std::vector<float> speech_then_silence_then_speech(const std::vector<float>& speech)
    {
        std::vector<float> out(speech);
        out.insert(out.end(), k_silence, 0.0F);
        out.insert(out.end(), speech.begin(), speech.end());
        return out;
    }

    std::vector<Kakshya::DataVariant> as_input(const std::vector<float>& audio)
    {
        return { std::vector<double>(audio.begin(), audio.end()) };
    }

    std::vector<std::string> names_in(const PhonemeExtraction& record, uint32_t segment)
    {
        std::vector<std::string> names;
        for (size_t k = 0; k < record.events.size(); ++k) {
            if (record.segments[k] == segment) {
                names.emplace_back(HubertPhonemeModel::label(record.events[k].phoneme));
            }
        }
        return names;
    }

    template <typename Fixture>
    class PhonemeExtractorGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(PhonemeExtractorGpuTest, HardwareOptions);

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, SpeechIsFoundAndTheSilenceBetweenIsLeftOut, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        StandardPhonemeExtractor extractor(*vad, *hubert);

        const auto output = extractor.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { as_input(speech_then_silence_then_speech(speech)) });
        const auto* record = output.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);

        ASSERT_EQ(record->speech.size(), 2U);
        ASSERT_EQ(record->events.size(), record->segments.size());
        ASSERT_EQ(record->confidence.size(), record->speech.size());
        ASSERT_EQ(record->event_confidence.size(), record->events.size());
        EXPECT_FALSE(record->probabilities.empty());
        EXPECT_TRUE(record->speech_embeddings.empty());
        for (size_t k = 0; k < record->events.size(); ++k) {
            const auto& event = record->events[k];
            const auto& interval = record->speech[record->segments[k]];
            EXPECT_LT(event.start, event.end) << "event " << k;
            EXPECT_GE(event.start, interval.first) << "event " << k;
            EXPECT_LE(event.end, interval.second) << "event " << k;
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, EachSpeechIntervalOpensWithTheSameWords, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        StandardPhonemeExtractor extractor(*vad, *hubert);

        const auto output = extractor.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { as_input(speech_then_silence_then_speech(speech)) });
        const auto* record = output.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);

        const std::vector<std::string> opening { "G", "OW", "IH", "NG", "AH", "L", "AO", "NG" };
        for (uint32_t segment = 0; segment < 2; ++segment) {
            const auto names = names_in(*record, segment);
            ASSERT_GE(names.size(), opening.size()) << "segment " << segment;
            EXPECT_TRUE(std::equal(opening.begin(), opening.end(), names.begin())) << "segment " << segment;
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, RangesAreContiguousWithinASpeechInterval, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        StandardPhonemeExtractor extractor(*vad, *hubert);

        const auto output = extractor.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { as_input(speech_then_silence_then_speech(speech)) });
        const auto* record = output.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);

        for (size_t k = 1; k < record->events.size(); ++k) {
            if (record->segments[k] == record->segments[k - 1]) {
                EXPECT_EQ(record->events[k].start, record->events[k - 1].end) << "event " << k;
            }
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, VowelSelectionKeepsOnlyVowelRecords, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        PhonemeExtractorConfig config;
        config.method = PhonemeSelection::VOWELS;
        StandardPhonemeExtractor extractor(*vad, *hubert, config);

        const auto output = extractor.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { as_input(speech_then_silence_then_speech(speech)) });
        const auto* record = output.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);

        size_t vowels = 0;
        for (const auto& event : record->events) {
            vowels += HubertPhonemeModel::is_vowel(event.phoneme) ? 1 : 0;
        }
        ASSERT_GT(vowels, 0U);
        ASSERT_EQ(output.data.size(), vowels);
        for (size_t row = 0; row < output.data.size(); ++row) {
            const auto record_row = output.data.at(row);
            ASSERT_TRUE(record_row.has_value());
            EXPECT_EQ(record_row->template get<uint8_t>("vowel"), std::optional<uint8_t>(1)) << "row " << row;
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, AudioOutputHoldsTheSelectedRanges, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        AudioPhonemeExtractor extractor(*vad, *hubert);

        const auto output = extractor.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { as_input(speech_then_silence_then_speech(speech)) });
        const auto* record = output.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);

        size_t expected = 0;
        for (const auto& event : record->events) {
            expected += event.end - event.start;
        }
        ASSERT_EQ(output.data.size(), 1U);
        const auto* audio = std::get_if<std::vector<double>>(&output.data[0]);
        ASSERT_NE(audio, nullptr);
        EXPECT_EQ(audio->size(), expected);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, RegionOutputHasOneRegionPerPhoneme, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        RegionPhonemeExtractor extractor(*vad, *hubert);

        const auto output = extractor.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { as_input(speech_then_silence_then_speech(speech)) });
        const auto* record = output.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);

        ASSERT_EQ(output.data.regions.size(), record->events.size());
        EXPECT_EQ(output.data.regions.front().label, std::optional<std::string>("G"));
        for (size_t k = 0; k < record->events.size(); ++k) {
            const auto* value = output.data.regions[k].template get<Yantra::SpeechPresence>();
            ASSERT_NE(value, nullptr);
            EXPECT_DOUBLE_EQ(value->probability, record->event_confidence[k]);
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, EveryEventIsFoundInItsIntervalsPosteriors, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        const auto audio = as_input(speech_then_silence_then_speech(speech));
        PhonemeExtractorConfig config;
        config.keep_embeddings = true;
        StandardPhonemeExtractor extractor(*vad, *hubert, config);
        const auto record = extractor.extract_phonemes(audio);

        ASSERT_EQ(record.posteriors.size(), record.speech.size());
        ASSERT_EQ(record.embeddings.size(), record.speech.size());
        for (size_t k = 0; k < record.speech.size(); ++k) {
            const size_t frames = HubertPhonemeModel::frame_count(record.speech[k].second - record.speech[k].first);
            EXPECT_EQ(record.posteriors[k].size(), frames * HubertPhonemeModel::classes);
            EXPECT_EQ(record.embeddings[k].size(), frames * HubertPhonemeModel::hidden_width);
        }
        ASSERT_FALSE(record.events.empty());
        for (size_t k = 0; k < record.events.size(); ++k) {
            const auto& event = record.events[k];
            const auto& rows = record.posteriors[record.segments[k]];
            const size_t at = event.frame * HubertPhonemeModel::classes + static_cast<size_t>(event.phoneme);
            ASSERT_LT(at, rows.size());
            EXPECT_EQ(rows[at], event.probability);
        }

        config.keep_embeddings = false;
        extractor.set_config(config);
        const auto without = extractor.extract_phonemes(audio);
        EXPECT_TRUE(without.embeddings.empty());
        EXPECT_EQ(without.posteriors.size(), without.speech.size());
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, TheListedSelectionHoldsOnlyTheNamedPhonemes, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        const auto audio = as_input(speech_then_silence_then_speech(speech));
        PhonemeExtractorConfig config;
        config.method = PhonemeSelection::LISTED;
        config.phonemes = { Yantra::Phoneme::G, Yantra::Phoneme::NG };
        RegionPhonemeExtractor extractor(*vad, *hubert, config);
        const auto output = extractor.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { audio });
        const auto* record = output.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);

        const auto named = std::ranges::count_if(record->events, [](const auto& event) {
            const auto name = HubertPhonemeModel::label(event.phoneme);
            return name == "G" || name == "NG";
        });
        ASSERT_GT(named, 0);
        EXPECT_GT(record->events.size(), static_cast<size_t>(named));
        ASSERT_EQ(output.data.regions.size(), static_cast<size_t>(named));
        for (const auto& region : output.data.regions) {
            ASSERT_TRUE(region.label.has_value());
            EXPECT_TRUE(*region.label == "G" || *region.label == "NG") << *region.label;
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, AListedFamilyAndANamedPhonemeAreBothHeld, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        const Yantra::Datum<std::vector<Kakshya::DataVariant>> input { as_input(speech_then_silence_then_speech(speech)) };
        PhonemeExtractorConfig config;
        config.method = PhonemeSelection::LISTED;
        config.families = Yantra::PhonemeFamily::NASAL;
        config.phonemes = { Yantra::Phoneme::G };
        StandardPhonemeExtractor extractor(*vad, *hubert, config);
        const auto output = extractor.apply_operation(input);
        const auto* record = output.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);

        const auto wanted = std::ranges::count_if(record->events, [](const auto& event) {
            return Yantra::family_of(event.phoneme) == Yantra::PhonemeFamily::NASAL
                || HubertPhonemeModel::label(event.phoneme) == "G";
        });
        ASSERT_GT(wanted, 0);
        ASSERT_EQ(output.data.size(), static_cast<size_t>(wanted));
        for (size_t row = 0; row < output.data.size(); ++row) {
            const auto record_row = output.data.at(row);
            ASSERT_TRUE(record_row.has_value());
            const auto phoneme = record_row->template get<uint32_t>("class");
            ASSERT_TRUE(phoneme.has_value());
            EXPECT_EQ(record_row->template get<uint8_t>("family"),
                std::optional<uint8_t>(static_cast<uint8_t>(Yantra::family_of(static_cast<Yantra::Phoneme>(*phoneme)))));
            EXPECT_TRUE(record_row->template get<uint32_t>("segment").has_value());
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, TheGateTrimsListedVowelsAndLeavesListedConsonants, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        const Yantra::Datum<std::vector<Kakshya::DataVariant>> input { as_input(speech_then_silence_then_speech(speech)) };
        PhonemeExtractorConfig config;
        config.method = PhonemeSelection::LISTED;
        config.families = Yantra::PhonemeFamily::VOWEL | Yantra::PhonemeFamily::STOP;
        RegionPhonemeExtractor extractor(*vad, *hubert, config);

        const auto consonants_of = [](const auto& output) {
            std::vector<std::pair<uint64_t, uint64_t>> out;
            for (const auto& region : output.data.regions) {
                if (!HubertPhonemeModel::is_vowel(region.template get<Yantra::PhonemeEvent>()->phoneme)) {
                    out.emplace_back(region.start_coordinates[0], region.end_coordinates[0]);
                }
            }
            return out;
        };
        const auto covered = [](const auto& output) {
            uint64_t total = 0;
            for (const auto& region : output.data.regions) {
                total += region.end_coordinates[0] - region.start_coordinates[0] + 1;
            }
            return total;
        };

        const auto plain = extractor.apply_operation(input);
        config.gate.enabled = true;
        extractor.set_config(config);
        const auto gated = extractor.apply_operation(input);
        const auto* record = gated.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);

        EXPECT_FALSE(record->voiced.empty());
        ASSERT_FALSE(consonants_of(plain).empty());
        EXPECT_EQ(consonants_of(gated), consonants_of(plain));
        EXPECT_LE(covered(gated), covered(plain));

        config.families = Yantra::PhonemeFamily::STOP;
        extractor.set_config(config);
        const auto stops = extractor.apply_operation(input);
        const auto* stops_record = stops.facets.template get<PhonemeExtraction>();
        ASSERT_NE(stops_record, nullptr);
        EXPECT_TRUE(stops_record->voiced.empty());
    }

    TYPED_TEST(PhonemeExtractorGpuTest, AListedSelectionNeedsPhonemesOrAFamily)
    {
        PhonemeExtractorConfig config;
        config.method = PhonemeSelection::LISTED;
        EXPECT_FALSE(StandardPhonemeExtractor::diagnose(config).empty());
        config.families = Yantra::PhonemeFamily::NONE;
        EXPECT_FALSE(StandardPhonemeExtractor::diagnose(config).empty());

        config.phonemes = { Yantra::Phoneme::G };
        EXPECT_TRUE(StandardPhonemeExtractor::diagnose(config).empty());

        config.phonemes.clear();
        config.families = Yantra::PhonemeFamily::NASAL | Yantra::PhonemeFamily::LIQUID;
        EXPECT_TRUE(StandardPhonemeExtractor::diagnose(config).empty());
    }

    TYPED_TEST(PhonemeExtractorGpuTest, RefusesAnotherRateAndMissingWeights)
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        if (!vad || !hubert) {
            GTEST_SKIP() << "the Silero or HuBERT weights are not present";
        }
        PhonemeExtractorConfig config;
        config.sample_rate = 8000.0;
        EXPECT_THROW(StandardPhonemeExtractor(*vad, *hubert, config), std::invalid_argument);
        EXPECT_THROW(StandardPhonemeExtractor(TensorSet {}, *hubert), std::invalid_argument);
        EXPECT_THROW(StandardPhonemeExtractor(*vad, TensorSet {}), std::invalid_argument);
    }

    TYPED_TEST(PhonemeExtractorGpuTest, SilenceGivesAnEmptyButValidResult)
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        if (!vad || !hubert) {
            GTEST_SKIP() << "the Silero or HuBERT weights are not present";
        }
        StandardPhonemeExtractor extractor(*vad, *hubert);
        const std::vector<float> silence(2 * k_silence, 0.0F);

        const auto output = extractor.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { as_input(silence) });
        const auto* record = output.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);

        EXPECT_TRUE(record->speech.empty());
        EXPECT_TRUE(record->events.empty());
        EXPECT_TRUE(record->segments.empty());
        EXPECT_EQ(output.data.size(), 0U);
        EXPECT_TRUE(record->confidence.empty());
        EXPECT_TRUE(record->event_confidence.empty());
        EXPECT_EQ(record->probabilities.size(), (silence.size() + 511) / 512);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, MergeAdjacentJoinsTouchingRanges, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        PhonemeExtractorConfig config;
        config.merge_adjacent = true;
        AudioPhonemeExtractor extractor(*vad, *hubert, config);

        const auto output = extractor.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { as_input(speech_then_silence_then_speech(speech)) });
        const auto* record = output.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);

        std::vector<std::pair<size_t, size_t>> ranges;
        for (const auto& event : record->events) {
            ranges.emplace_back(event.start, event.end);
        }
        const auto merged = Kinesis::Discrete::merge_intervals(ranges);
        size_t expected = 0;
        for (const auto& [start, end] : merged) {
            expected += end - start;
        }
        ASSERT_LT(merged.size(), ranges.size());
        ASSERT_EQ(output.data.size(), 1U);
        const auto* audio = std::get_if<std::vector<double>>(&output.data[0]);
        ASSERT_NE(audio, nullptr);
        EXPECT_EQ(audio->size(), expected);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, SpeechIntervalsAreTheSegmentersAndStayWithinTheirBounds, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        const auto audio = as_input(speech_then_silence_then_speech(speech));
        StandardPhonemeExtractor extractor(*vad, *hubert);
        const auto record = extractor.extract_phonemes(audio);

        Yantra::RegionSpeechSegmenter segmenter(*vad);
        Yantra::SpeechSegmenterConfig config;
        config.speech.max_run = HubertPhonemeModel::max_samples;
        const auto& samples = std::get<std::vector<double>>(audio[0]);
        const auto segmentation = segmenter.segment(samples, config);
        const auto& expected = segmentation.speech;
        EXPECT_EQ(record.probabilities, segmentation.probabilities);
        EXPECT_EQ(record.confidence, segmentation.confidence);

        ASSERT_EQ(record.speech.size(), 2U);
        EXPECT_EQ(record.speech, expected);
        const size_t n = speech.size();
        const size_t padding = config.speech.padding;
        EXPECT_LE(record.speech[0].first, n);
        EXPECT_LE(record.speech[0].second, record.speech[1].first);
        EXPECT_GE(record.speech[1].first, n + k_silence - padding);
        EXPECT_LE(record.speech[1].second, samples.size());
        for (const auto& [first, last] : record.speech) {
            EXPECT_LT(first, last);
            EXPECT_LE(last - first, HubertPhonemeModel::max_samples);
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, VoicingGateTrimsVowelAudioToVoicedStretches, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        PhonemeExtractorConfig config;
        config.method = PhonemeSelection::VOWELS;
        AudioPhonemeExtractor extractor(*vad, *hubert, config);
        const Yantra::Datum<std::vector<Kakshya::DataVariant>> input { as_input(speech_then_silence_then_speech(speech)) };

        const auto length_of = [](const auto& output) {
            const auto* audio = output.data.empty() ? nullptr : std::get_if<std::vector<double>>(&output.data[0]);
            return audio ? audio->size() : size_t { 0 };
        };

        const auto plain = extractor.apply_operation(input);
        const auto* plain_record = plain.facets.template get<PhonemeExtraction>();
        ASSERT_NE(plain_record, nullptr);
        EXPECT_TRUE(plain_record->voiced.empty());
        ASSERT_GT(length_of(plain), 0U);

        config.gate.enabled = true;
        extractor.set_config(config);
        const auto gated = extractor.apply_operation(input);
        const auto* gated_record = gated.facets.template get<PhonemeExtraction>();
        ASSERT_NE(gated_record, nullptr);
        EXPECT_FALSE(gated_record->voiced.empty());
        EXPECT_GT(length_of(gated), 0U);
        EXPECT_LE(length_of(gated), length_of(plain));
        EXPECT_EQ(gated_record->events.size(), plain_record->events.size());
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, PhonemeExtractorGpuTest, VoicingGateLeavesOtherSelectionsAndRefusesBadSettings, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::hubert_weights, ::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto vad = read_weights(k_vad_weights);
        const auto hubert = read_weights(k_phoneme_extractor_hubert_weights);
        const auto speech = read_floats(k_speech);
        if (!vad || !hubert || speech.empty()) {
            GTEST_SKIP() << "the Silero or HuBERT weights or the speech fixture are not present";
        }
        PhonemeExtractorConfig config;
        config.method = PhonemeSelection::CONSONANTS;
        config.gate.enabled = true;
        AudioPhonemeExtractor extractor(*vad, *hubert, config);
        const auto output = extractor.apply_operation(Yantra::Datum<std::vector<Kakshya::DataVariant>> { as_input(speech_then_silence_then_speech(speech)) });
        const auto* record = output.facets.template get<PhonemeExtraction>();
        ASSERT_NE(record, nullptr);
        EXPECT_TRUE(record->voiced.empty());

        config.gate.hop = 0;
        EXPECT_THROW(AudioPhonemeExtractor(*vad, *hubert, config), std::invalid_argument);
        config.gate.hop = 64;
        config.gate.threshold = 0.0;
        EXPECT_THROW(AudioPhonemeExtractor(*vad, *hubert, config), std::invalid_argument);
    }

}
}
