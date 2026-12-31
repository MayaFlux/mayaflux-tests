#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/IO/Keys.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

TEST(KeysTest, EveryKeyHasANameThatFindsItAgain)
{
    const auto keys = Reflect::get_enum_values<IO::Keys>();
    EXPECT_TRUE(std::ranges::contains(keys, IO::Keys::Space));
    EXPECT_TRUE(std::ranges::contains(keys, IO::Keys::Menu)) << "the last one";
    for (const auto key : keys) {
        const std::string name(IO::to_string(key));
        ASSERT_FALSE(name.empty()) << static_cast<int>(key);
        EXPECT_EQ(IO::from_string(name), key) << name;
        EXPECT_EQ(IO::from_string(IO::to_lowercase_string(key)), key) << name;
    }
    EXPECT_EQ(IO::to_string(IO::Keys::Escape), "Escape");
    EXPECT_EQ(IO::from_string("f12"), IO::Keys::F12);
    EXPECT_EQ(IO::from_string("nothing"), std::nullopt);
}

}
