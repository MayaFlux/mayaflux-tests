#include "../../support/test_metadata.hpp"

#include "MayaFlux/Yantra/Workflows/Common/View/View.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    TEST(ViewShadedRowsTest, EveryOtherValueOfARunIsShadedAndAHeadingEndsTheRun)
    {
        const std::vector<bool> value { true, true, true, false, true, true, false, false, true };
        const std::vector<bool> expected { false, true, false, false, false, true, false, false, false };
        EXPECT_EQ(Yantra::Common::View::shaded_rows(value), expected);
    }

    TEST(ViewShadedRowsTest, NothingOneValueAndOnlyHeadingsShadeNothing)
    {
        EXPECT_TRUE(Yantra::Common::View::shaded_rows({}).empty());
        EXPECT_EQ(Yantra::Common::View::shaded_rows({ true }), std::vector<bool> { false });
        EXPECT_EQ(Yantra::Common::View::shaded_rows({ false, false }), (std::vector<bool> { false, false }));
    }

    TEST(ViewShadedRowsTest, ALongRunKeepsAlternatingAndTheAnswerIsAsLongAsTheInput)
    {
        const std::vector<bool> value(1001, true);
        const auto shaded = Yantra::Common::View::shaded_rows(value);
        ASSERT_EQ(shaded.size(), value.size());
        for (size_t i = 0; i < shaded.size(); ++i) {
            EXPECT_EQ(shaded[i], i % 2 == 1) << i;
        }
    }

}
}
