#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/NDData/CompositeAccess.hpp"
#include "MayaFlux/Transitive/Facet/Accessor.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::CompositeArray;
    using Kakshya::CompositeLayout;

    CompositeArray mixed(size_t count)
    {
        CompositeLayout layout;
        layout.add_field<std::string>("name");
        layout.add_field<uint8_t>("flag");
        layout.add_field<int32_t>("signed");
        layout.add_field<double>("score");
        layout.add_field<double>("sometimes");
        layout.add_dynamic_field("any");
        CompositeArray out(std::move(layout));
        for (size_t i = 0; i < count; ++i) {
            out.append();
            out.set_text(i, "name", "item " + std::to_string(i));
            out.set<uint8_t>(i, "flag", static_cast<uint8_t>(i % 2));
            out.set<int32_t>(i, "signed", -static_cast<int32_t>(i));
            out.set<double>(i, "score", 0.1 * static_cast<double>(i));
            if (i != 1) {
                out.set<double>(i, "sometimes", 1.0);
            }
            if (i == 0) {
                out.set_text(i, "any", "word");
            } else {
                out.set<int64_t>(i, "any", static_cast<int64_t>(i));
            }
        }
        return out;
    }

    const Accessor* named(const std::vector<Accessor>& values, std::string_view name)
    {
        const auto found = std::ranges::find(values, name, &Accessor::name);
        return found == values.end() ? nullptr : &*found;
    }

    TEST(CompositeMembersTest, EveryRecordHasEveryFieldAsTextAndOutlivesTheArray)
    {
        AccessorTree tree;
        {
            const auto records = mixed(3);
            tree = members(records);
        }

        ASSERT_EQ(tree.trees.size(), 3U);
        for (const auto& record : tree.trees) {
            ASSERT_EQ(record.values.size(), 6U);
            EXPECT_TRUE(record.trees.empty());
        }
        const auto& second = tree.trees[1];
        EXPECT_EQ(second.name, "1");
        EXPECT_EQ(named(second.values, "name")->text(), "item 1");
        EXPECT_EQ(named(second.values, "flag")->text(), "1");
        EXPECT_EQ(named(second.values, "signed")->text(), "-1");
        EXPECT_EQ(named(second.values, "score")->text(), "0.1");
        EXPECT_EQ(named(second.values, "sometimes")->text(), "");
        EXPECT_EQ(named(tree.trees[0].values, "any")->text(), "word");
        EXPECT_EQ(named(second.values, "any")->text(), "1");
    }

    TEST(CompositeMembersTest, OnlyAFieldThatIsANumberInEveryRecordBecomesAList)
    {
        const auto tree = members(mixed(3));

        EXPECT_EQ(named(tree.values, "name"), nullptr);
        EXPECT_EQ(named(tree.values, "sometimes"), nullptr);
        EXPECT_EQ(named(tree.values, "any"), nullptr) << "one record holds text";
        ASSERT_NE(named(tree.values, "signed"), nullptr);
        ASSERT_NE(named(tree.values, "score"), nullptr);
        ASSERT_TRUE(named(tree.values, "score")->listed());
        const auto lines = named(tree.values, "signed")->numbers();
        ASSERT_TRUE(lines);
        ASSERT_EQ(lines->size(), 1U);
        EXPECT_EQ(lines->front(), (std::vector<double> { 0.0, -1.0, -2.0 }));
    }

    TEST(CompositeMembersTest, NoRecordsGiveNothingAndANumberThatIsNotFiniteHasNoText)
    {
        const auto none = members(mixed(0));
        EXPECT_TRUE(none.values.empty());
        EXPECT_TRUE(none.trees.empty());

        auto records = mixed(1);
        records.set<double>(0, "score", std::numeric_limits<double>::quiet_NaN());
        const auto element = records.at(0);
        const auto& score = records.layout().fields()[*records.layout().find_field("score")];
        EXPECT_FALSE(Kakshya::field_text(*element, score));
        ASSERT_TRUE(Kakshya::field_number(*element, score));
        EXPECT_TRUE(std::isnan(*Kakshya::field_number(*element, score)));
    }

} // namespace
} // namespace MayaFlux::Test
