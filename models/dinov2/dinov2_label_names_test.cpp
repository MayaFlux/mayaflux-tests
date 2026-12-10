#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <filesystem>
#include <fstream>

#include "MayaFlux/Yantra/Executors/Vision/LabelNames.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::repo_assets>() }))

namespace MayaFlux::Test {
namespace {

    namespace fs = std::filesystem;

    using Kinesis::Vision::label_count;
    using Kinesis::Vision::LabelVocabulary;
    using Yantra::default_label_path;
    using Yantra::find_label;
    using Yantra::read_label_names;

    class ScratchJson {
    public:
        explicit ScratchJson(const std::string& text)
            : m_path(fs::temp_directory_path() / ("mayaflux_label_names_" + std::to_string(++s_counter) + ".json"))
        {
            std::ofstream(m_path) << text;
        }
        ~ScratchJson()
        {
            std::error_code ignored;
            fs::remove(m_path, ignored);
        }
        ScratchJson(const ScratchJson&) = delete;
        ScratchJson& operator=(const ScratchJson&) = delete;

        [[nodiscard]] std::string path() const { return m_path.string(); }

    private:
        static inline int s_counter = 0;
        fs::path m_path;
    };

    std::string id2label_of(uint32_t count, uint32_t skip = std::numeric_limits<uint32_t>::max())
    {
        std::string text = "{\"id2label\":{";
        bool first = true;
        for (uint32_t i = 0; i < count; ++i) {
            if (i == skip) {
                continue;
            }
            text += std::string(first ? "" : ",") + "\"" + std::to_string(i) + "\":\"  class " + std::to_string(i) + " \"";
            first = false;
        }
        return text + "}}";
    }

    MAYAFLUX_TEST_WITH(TEST, LabelNamesTest, TheFetchedFilesGiveEveryClassItsNameInTheOrderTheHeadsScoreThem, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::repo_assets>() }))
    {
        if (!fs::exists(default_label_path(LabelVocabulary::ImageNet1k)) || !fs::exists(default_label_path(LabelVocabulary::Ade20k))) {
            GTEST_SKIP() << "the label files are not present";
        }
        const auto imagenet = read_label_names(LabelVocabulary::ImageNet1k);
        ASSERT_EQ(imagenet.size(), 1000U);
        EXPECT_NE(imagenet[281].find("tabby"), std::string::npos);
        EXPECT_NE(imagenet[285].find("Egyptian cat"), std::string::npos);

        const auto ade = read_label_names(LabelVocabulary::Ade20k);
        ASSERT_EQ(ade.size(), 150U);
        EXPECT_EQ(ade[0], "wall");
        EXPECT_EQ(ade[2], "sky");
        EXPECT_EQ(ade[7], "bed");
        EXPECT_EQ(ade[12], "person");
        EXPECT_EQ(ade[23], "sofa");
        for (const auto& name : ade) {
            EXPECT_FALSE(name.empty());
            EXPECT_NE(name.front(), ' ');
            EXPECT_NE(name.back(), ' ') << name;
        }
    }

    MAYAFLUX_TEST_WITH(TEST, LabelNamesTest, TheVocClassesAreBuiltInAndIgnoreAnyPath, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        const auto names = read_label_names(LabelVocabulary::Voc2012);
        ASSERT_EQ(names.size(), 21U);
        EXPECT_EQ(names[0], "background");
        EXPECT_EQ(names[8], "cat");
        EXPECT_EQ(names[15], "person");
        EXPECT_EQ(names[18], "sofa");
        EXPECT_EQ(names[20], "tvmonitor");
        EXPECT_EQ(read_label_names(LabelVocabulary::Voc2012, "/no/such/file.json"), names);
        EXPECT_TRUE(default_label_path(LabelVocabulary::Voc2012).empty());
    }

    MAYAFLUX_TEST_WITH(TEST, LabelNamesTest, FindLabelMatchesAWholeNameOrOneOfTheNamesJoinedInItIgnoringCase, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        const std::vector<std::string> names { "tench, Tinca tinca", "goldfish, Carassius auratus", "wall", "chest of drawers" };
        EXPECT_EQ(find_label(names, "wall"), 2U);
        EXPECT_EQ(find_label(names, "  WALL "), 2U);
        EXPECT_EQ(find_label(names, "Tinca tinca"), 0U);
        EXPECT_EQ(find_label(names, "goldfish"), 1U);
        EXPECT_EQ(find_label(names, "tench, Tinca tinca"), 0U);
        EXPECT_EQ(find_label(names, "chest of drawers"), 3U);
        EXPECT_FALSE(find_label(names, "chest").has_value());
        EXPECT_FALSE(find_label(names, "").has_value());
        EXPECT_FALSE(find_label(names, "   ").has_value());
        EXPECT_FALSE(find_label({}, "wall").has_value());
        EXPECT_FALSE(find_label(names, "fish, ").has_value());
    }

    MAYAFLUX_TEST_WITH(TEST, LabelNamesTest, AFileThatNamesEveryClassOnceIsReadWithItsNamesTrimmed, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        const ScratchJson file(id2label_of(150));
        const auto names = read_label_names(LabelVocabulary::Ade20k, file.path());
        ASSERT_EQ(names.size(), 150U);
        EXPECT_EQ(names[0], "class 0");
        EXPECT_EQ(names[149], "class 149");
    }

    MAYAFLUX_TEST_WITH(TEST, LabelNamesTest, AFileThatIsMissingMalformedOrIncompleteIsRefusedWithTheFile, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))
    {
        EXPECT_THROW(static_cast<void>(read_label_names(LabelVocabulary::Ade20k, "/no/such/file.json")), std::runtime_error);

        const ScratchJson not_json("this is not json");
        EXPECT_THROW(static_cast<void>(read_label_names(LabelVocabulary::Ade20k, not_json.path())), std::runtime_error);

        const ScratchJson not_object("[1, 2, 3]");
        EXPECT_THROW(static_cast<void>(read_label_names(LabelVocabulary::Ade20k, not_object.path())), std::runtime_error);

        const ScratchJson no_labels("{\"other\": {}}");
        EXPECT_THROW(static_cast<void>(read_label_names(LabelVocabulary::Ade20k, no_labels.path())), std::runtime_error);

        const ScratchJson one_missing(id2label_of(150, 77));
        EXPECT_THROW(static_cast<void>(read_label_names(LabelVocabulary::Ade20k, one_missing.path())), std::runtime_error);

        const ScratchJson too_many(id2label_of(151));
        EXPECT_THROW(static_cast<void>(read_label_names(LabelVocabulary::Ade20k, too_many.path())), std::runtime_error);

        const ScratchJson wrong_vocabulary(id2label_of(150));
        EXPECT_THROW(static_cast<void>(read_label_names(LabelVocabulary::ImageNet1k, wrong_vocabulary.path())), std::runtime_error);

        const ScratchJson bad_key("{\"id2label\":{\"first\":\"wall\"}}");
        EXPECT_THROW(static_cast<void>(read_label_names(LabelVocabulary::Ade20k, bad_key.path())), std::runtime_error);

        const ScratchJson not_a_string("{\"id2label\":{\"0\":5}}");
        EXPECT_THROW(static_cast<void>(read_label_names(LabelVocabulary::Ade20k, not_a_string.path())), std::runtime_error);
    }

} // namespace
} // namespace MayaFlux::Test
