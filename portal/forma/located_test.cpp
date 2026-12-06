#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Portal/Forma/Primitives/Located.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

namespace {

    Kinesis::AABB2D located_box(float x)
    {
        return { .min = { x, 0.F }, .max = { x + 1.F, 1.F } };
    }

    enum class LocatedPart : uint8_t {
        Close,
        Graph
    };

}

TEST(LocatedTest, FindsAStringKeyByAStringViewAndByAnArrayOfCharacters)
{
    Forma::Located<std::string> parts;
    parts.add("close", located_box(1.F));

    const auto by_view = parts.at(std::string_view("close"));
    const auto by_literal = parts.at("close");

    ASSERT_TRUE(by_view.has_value());
    ASSERT_TRUE(by_literal.has_value());
    EXPECT_EQ(by_view->min.x, 1.F);
    EXPECT_EQ(by_literal->min.x, 1.F);
}

TEST(LocatedTest, ComparesKeysByValueAndNeverByPrefixOrCase)
{
    Forma::Located<std::string> parts;
    parts.add("row 1", located_box(0.F));

    EXPECT_FALSE(parts.at(std::string_view("row")).has_value());
    EXPECT_FALSE(parts.at(std::string_view("row 10")).has_value());
    EXPECT_FALSE(parts.at(std::string_view("Row 1")).has_value());
    EXPECT_FALSE(parts.at(std::string_view("")).has_value());
}

TEST(LocatedTest, TheFirstBoxAddedUnderAKeyIsTheOneFound)
{
    Forma::Located<std::string> parts;
    parts.add("tick", located_box(1.F));
    parts.add("tick", located_box(2.F));

    ASSERT_TRUE(parts.at(std::string_view("tick")).has_value());
    EXPECT_EQ(parts.at(std::string_view("tick"))->min.x, 1.F);
}

TEST(LocatedTest, KeysOfAnyComparableTypeWork)
{
    Forma::Located<LocatedPart> named;
    named.add(LocatedPart::Graph, located_box(3.F));
    Forma::Located<size_t> numbered;
    numbered.add(7U, located_box(4.F));

    EXPECT_EQ(named.at(LocatedPart::Graph)->min.x, 3.F);
    EXPECT_FALSE(named.at(LocatedPart::Close).has_value());
    EXPECT_EQ(numbered.at(size_t { 7 })->min.x, 4.F);
    EXPECT_FALSE(numbered.at(size_t { 0 }).has_value());
}

TEST(LocatedTest, EraseIfForgetsOnlyTheKeysTheTestSaysYesToAndKeepsTheOrderOfTheRest)
{
    Forma::Located<std::string> parts;
    parts.add("up", located_box(1.F));
    parts.add("action a", located_box(2.F));
    parts.add("down", located_box(3.F));
    parts.add("up", located_box(4.F));

    parts.erase_if([](const std::string& key) { return key == "up" || key == "down"; });

    EXPECT_FALSE(parts.at(std::string_view("up")).has_value());
    EXPECT_FALSE(parts.at(std::string_view("down")).has_value());
    EXPECT_EQ(parts.at(std::string_view("action a"))->min.x, 2.F);
}

TEST(LocatedTest, EraseIfOfNothingLeavesEveryPart)
{
    Forma::Located<std::string> parts;
    parts.add("a", located_box(1.F));

    parts.erase_if([](const std::string&) { return false; });

    EXPECT_TRUE(parts.at(std::string_view("a")).has_value());
}

TEST(LocatedTest, ClearForgetsEveryPartAndLetsAKeyBeAddedAgain)
{
    Forma::Located<std::string> parts;
    parts.add("a", located_box(1.F));
    ASSERT_FALSE(parts.empty());

    parts.clear();

    EXPECT_TRUE(parts.empty());
    EXPECT_FALSE(parts.at(std::string_view("a")).has_value());
    parts.add("a", located_box(5.F));
    EXPECT_EQ(parts.at(std::string_view("a"))->min.x, 5.F);
}

TEST(LocatedTest, AnEmptySetFindsNothing)
{
    const Forma::Located<std::string> parts;

    EXPECT_TRUE(parts.empty());
    EXPECT_FALSE(parts.at(std::string_view("anything")).has_value());
}

} // namespace MayaFlux::Test
