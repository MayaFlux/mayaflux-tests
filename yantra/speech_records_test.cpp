#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Transitive/Facet/Accessor.hpp"
#include "MayaFlux/Yantra/Analyzers/PhonemeAnalyzer.hpp"
#include "MayaFlux/Yantra/Extractors/SpeechSegmenter.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    Yantra::PhonemeEvent heard(Yantra::Phoneme phoneme, size_t start, size_t end, float probability)
    {
        return { .phoneme = phoneme, .probability = probability, .start = start, .end = end };
    }

    TEST(SpeechRecordsTest, EachPhonemeRegionCarriesItsOwnEventPastAnEmptyOne)
    {
        Yantra::PhonemeAnalysis analysis;
        analysis.events = {
            heard(Yantra::Phoneme::G, 0, 400, 0.9F),
            heard(Yantra::Phoneme::AA, 400, 400, 0.8F),
            heard(Yantra::Phoneme::B, 400, 900, 0.7F),
        };

        const auto group = Yantra::phoneme_regions(analysis, 0, 0);
        ASSERT_EQ(group.regions.size(), 2U);

        const auto* first = group.regions[0].get<Yantra::PhonemeEvent>();
        const auto* second = group.regions[1].get<Yantra::PhonemeEvent>();
        ASSERT_NE(first, nullptr);
        ASSERT_NE(second, nullptr);
        EXPECT_EQ(first->phoneme, Yantra::Phoneme::G);
        EXPECT_EQ(second->phoneme, Yantra::Phoneme::B);
        EXPECT_FLOAT_EQ(second->probability, 0.7F);
        EXPECT_EQ(second->start, group.regions[1].start_coordinates[0]);
        EXPECT_EQ(second->end, group.regions[1].end_coordinates[0] + 1);
    }

    TEST(SpeechRecordsTest, TheEventsOfAnAnalysisOpenOneByOne)
    {
        auto analysis = std::make_shared<Yantra::PhonemeAnalysis>();
        analysis->events = { heard(Yantra::Phoneme::G, 0, 400, 0.9F), heard(Yantra::Phoneme::B, 400, 900, 0.7F) };

        AccessorTree tree = members(analysis);
        AccessorTree* events = tree.subtree(FacetMember<&Yantra::PhonemeAnalysis::events>::id());
        ASSERT_NE(events, nullptr);
        ASSERT_EQ(events->trees.size(), 2U);

        Accessor* phoneme = events->trees[1].find(FacetMember<&Yantra::PhonemeEvent::phoneme>::id());
        ASSERT_NE(phoneme, nullptr);
        EXPECT_EQ(phoneme->text(), "B");
    }

    TEST(SpeechRecordsTest, TheSettingsInsideASegmentationCanBeReached)
    {
        auto record = std::make_shared<Yantra::SpeechSegmentation>();
        AccessorTree tree = members(record);

        Accessor* threshold = tree.find(FacetMember<&Yantra::SpeechSettings::threshold>::id());
        ASSERT_NE(threshold, nullptr);
        EXPECT_TRUE(threshold->parse("0.75"));
        EXPECT_DOUBLE_EQ(record->config.speech.threshold, 0.75);

        EXPECT_NE(tree.find(FacetMember<&Yantra::SpeechSegmenterConfig::sample_rate>::id()), nullptr);
    }

}
}
