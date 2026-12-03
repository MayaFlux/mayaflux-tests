#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include <filesystem>
#include <fstream>

#include "MayaFlux/Yantra/Analyzers/PitchAnalyzer.hpp"
#include "MayaFlux/Yantra/Extractors/PhonemeExtractor.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using namespace Yantra;

    constexpr const char* k_nowhere = "data/tensors/nowhere/missing.safetensors";

    template <typename Op, typename Config>
    void expect_names_the_missing_file(Config config, const std::string& path)
    {
        try {
            Op operation(std::move(config));
            FAIL() << "a missing file was accepted";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find(path), std::string::npos) << e.what();
        }
    }

    TEST(ModelConstructionTest, EveryDefaultWeightsPathIsOneTheManifestPlaces)
    {
        std::ifstream file("data/assets.json");
        if (!file) {
            GTEST_SKIP() << "data/assets.json is not here";
        }
        const std::string manifest((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

        for (const std::string& path : { VadAnalyzerConfig {}.weights_path, PitchAnalyzerConfig {}.weights_path,
                 PhonemeAnalyzerConfig {}.weights_path }) {
            ASSERT_TRUE(path.starts_with("data/")) << path;
            EXPECT_NE(manifest.find("\"to\": \"" + path.substr(5) + "\""), std::string::npos) << path;
        }
        EXPECT_EQ(SpeechSegmenterConfig {}.weights_path, VadAnalyzerConfig {}.weights_path);
        EXPECT_EQ(PhonemeExtractorConfig {}.vad_weights_path, VadAnalyzerConfig {}.weights_path);
        EXPECT_EQ(PhonemeExtractorConfig {}.weights_path, PhonemeAnalyzerConfig {}.weights_path);
    }

    TEST(ModelConstructionTest, EveryModelOperationNamesTheFileItCannotFind)
    {
        VadAnalyzerConfig vad;
        vad.weights_path = k_nowhere;
        expect_names_the_missing_file<StandardVadAnalyzer>(vad, k_nowhere);

        PitchAnalyzerConfig pitch;
        pitch.weights_path = k_nowhere;
        expect_names_the_missing_file<StandardPitchAnalyzer>(pitch, k_nowhere);

        PhonemeAnalyzerConfig phoneme;
        phoneme.weights_path = k_nowhere;
        expect_names_the_missing_file<StandardPhonemeAnalyzer>(phoneme, k_nowhere);

        SpeechSegmenterConfig speech;
        speech.weights_path = k_nowhere;
        expect_names_the_missing_file<RegionSpeechSegmenter>(speech, k_nowhere);

        PhonemeExtractorConfig extractor;
        extractor.vad_weights_path = k_nowhere;
        expect_names_the_missing_file<StandardPhonemeExtractor>(extractor, k_nowhere);
    }

} // namespace
} // namespace MayaFlux::Test
