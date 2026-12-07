#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Transitive/Reflect/TypeInfo.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace type_info_names {
    struct Plain { };

    template <typename... T>
    struct Holder { };
}

namespace {

    using type_info_names::Holder;
    using type_info_names::Plain;

    TEST(TypeInfoNameTest, ATemplateIsNamedByItselfWhateverItsArgumentsAre)
    {
        EXPECT_EQ(Reflect::short_type_name<Holder<>>('<'), "Holder");
        EXPECT_EQ(Reflect::short_type_name<Holder<int>>('<'), "Holder");
        EXPECT_EQ(Reflect::short_type_name<Holder<Plain>>('<'), "Holder");
        EXPECT_EQ((Reflect::short_type_name<Holder<std::vector<Plain>, std::string>>('<')), "Holder");
        EXPECT_EQ(Reflect::short_type_name<Holder<Holder<Holder<Plain>>>>('<'), "Holder");
        EXPECT_EQ(Reflect::short_type_name<std::vector<std::string>>('<'), "vector");
    }

    TEST(TypeInfoNameTest, UnqualifiedCutsEveryNamespaceAndLeavesAPlainNameAlone)
    {
        static_assert(Reflect::unqualified("MayaFlux::Nexus::follow_buffer") == "follow_buffer");
        EXPECT_EQ(Reflect::unqualified("Outer::Inner::Name"), "Name");
        EXPECT_EQ(Reflect::unqualified("Name"), "Name");
        EXPECT_EQ(Reflect::unqualified(""), "");
        EXPECT_EQ(Reflect::unqualified("::Global"), "Global");
        EXPECT_EQ(Reflect::unqualified("Trailing::"), "");
        EXPECT_EQ(Reflect::short_type_name<Plain>(), "Plain");
    }

    TEST(TypeInfoNameTest, WithoutTheCharacterItIsTheShortName)
    {
        EXPECT_EQ(Reflect::short_type_name<Plain>('<'), Reflect::short_type_name<Plain>());
        EXPECT_EQ(Reflect::short_type_name<int>('<'), Reflect::short_type_name<int>());
        EXPECT_EQ(Reflect::short_type_name<Plain>('<'), "Plain");
    }

}
}
