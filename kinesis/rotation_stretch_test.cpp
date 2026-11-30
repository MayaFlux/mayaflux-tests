#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include "MayaFlux/Kinesis/Polyhedral/AffineBlend.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    class RotationStretchTest : public ::testing::TestWithParam<glm::vec3> { };

    TEST_P(RotationStretchTest, TheRotationAfterTheStretchRebuildsTheTransform)
    {
        const auto source = glm::translate(glm::mat4(1.0F), glm::vec3(1.0F, -2.0F, 3.0F))
            * glm::rotate(glm::mat4(1.0F), 2.4F, glm::normalize(glm::vec3(1.0F, 2.0F, 0.5F)))
            * glm::scale(glm::mat4(1.0F), GetParam())
            * glm::rotate(glm::mat4(1.0F), 0.7F, glm::vec3(0.0F, 0.0F, 1.0F));

        const auto packed = Kinesis::rotation_stretch_factors(std::span(&source, 1));

        ASSERT_EQ(packed.size(), 1U);
        const auto& held = packed.front();
        const glm::mat3 stretch(held);
        const glm::quat turn(held[3].w, held[3].x, held[3].y, held[3].z);
        const glm::mat3 rebuilt = glm::mat3_cast(turn) * stretch;
        for (glm::length_t c = 0; c < 3; ++c) {
            EXPECT_LT(glm::distance(rebuilt[c], glm::vec3(source[c])), 1e-4F) << c;
            EXPECT_FLOAT_EQ(held[c].w, source[3][c]);
        }
        EXPECT_NEAR(glm::length(turn), 1.0F, 1e-5F);
        if (std::abs(GetParam().x * GetParam().y * GetParam().z) > 0.0F) {
            for (glm::length_t c = 0; c < 3; ++c) {
                for (glm::length_t r = 0; r < 3; ++r) {
                    EXPECT_NEAR(stretch[c][r], stretch[r][c], 1e-4F);
                }
            }
        }
    }

    INSTANTIATE_TEST_SUITE_P(Scales, RotationStretchTest,
        ::testing::Values(glm::vec3(1.0F), glm::vec3(2.0F, 0.5F, 3.0F), glm::vec3(-1.0F, 1.0F, 1.0F),
            glm::vec3(1.0F, 0.0F, 1.0F)));

    TEST(RotationStretchIdentityTest, TheIdentityPacksToItself)
    {
        const glm::mat4 identity(1.0F);

        EXPECT_EQ(Kinesis::rotation_stretch_factors(std::span(&identity, 1)).front(), identity);
    }

} // namespace
} // namespace MayaFlux::Test
