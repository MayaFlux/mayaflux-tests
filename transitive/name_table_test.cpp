#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Transitive/Memory/NameTable.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

TEST(NameTableTest, FindTakesAViewAndMissesCleanly)
{
    Memory::NameTable<int> table;
    table.insert_or_assign("b", 2);
    table.insert_or_assign("a", 1);

    EXPECT_EQ(table.find(std::string_view("zz")), nullptr);
    ASSERT_NE(table.find(std::string_view("a")), nullptr);
    EXPECT_EQ(table.names(), (std::vector<std::string> { "a", "b" }));
    EXPECT_TRUE(table.erase(std::string_view("a")));
    EXPECT_FALSE(table.erase(std::string_view("a")));
}

TEST(NameTableTest, ARefusedMergeChangesNothing)
{
    Memory::NameTable<int> into;
    Memory::NameTable<int> from;
    into.insert_or_assign("p.b", 1);
    from.insert_or_assign("a", 2);
    from.insert_or_assign("b", 3);

    std::string error;
    EXPECT_FALSE(into.merge(from, "p.", error));
    EXPECT_FALSE(error.empty());
    EXPECT_FALSE(into.contains("p.a"));
    EXPECT_EQ(*into.find("p.b"), 1);

    EXPECT_TRUE(into.merge(from, "p.", error, true));
    EXPECT_EQ(*into.find("p.b"), 3);
}

}
