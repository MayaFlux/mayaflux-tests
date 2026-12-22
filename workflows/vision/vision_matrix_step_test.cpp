#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../../support/vision_test_support.hpp"

#include "MayaFlux/Kinesis/Vision/VisionAssembly.hpp"
#include "MayaFlux/Yantra/Workflows/Vision/VisionMatrix.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test::Vision {

namespace KV = MayaFlux::Kinesis::Vision;
using Yantra::VisionAnalyzer;
using Yantra::Vision::VisionMatrix;

namespace {

    class VisionMatrixStepTest : public VisionGpuFixture { };

    KV::VisionQuery elements()
    {
        KV::VisionQuery query;
        query.intents = KV::VisionIntent::FindElements;
        query.find_elements = KV::FindElementsParams {};
        return query;
    }

    std::optional<KV::VisionAnalysis> step_to_end(VisionMatrix& matrix, const ImageHandle& image)
    {
        auto result = matrix.advance(image);
        while (!result) {
            std::this_thread::yield();
            result = matrix.advance(image);
        }
        return result;
    }

    TEST_F(VisionMatrixStepTest, WithoutAddedOperationsMatchesABareAnalyzer)
    {
        const auto image = solid_region_frame(64, { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.5F, 0.25F + 0.5F } }, glm::vec4(1.0F));
        VisionAnalyzer analyzer(analyzer_config(elements()));
        const auto want = analyzer.analyze_vision(image);
        ASSERT_FALSE(Kinesis::Vision::vision_boxes(want.assembly).empty());

        auto matrix = VisionMatrix::create(elements());
        for (const auto& got : { std::optional(matrix->analyze(image)), step_to_end(*matrix, image) }) {
            ASSERT_TRUE(got->assembly);
            EXPECT_EQ(Kinesis::Vision::vision_boxes(got->assembly).size(), Kinesis::Vision::vision_boxes(want.assembly).size());
            EXPECT_EQ(Kinesis::Vision::vision_contours(got->assembly).size(), Kinesis::Vision::vision_contours(want.assembly).size());
            EXPECT_FALSE(got->pose);
        }
    }

    TEST_F(VisionMatrixStepTest, ResetAfterAStepStartsAfresh)
    {
        const auto image = solid_region_frame(64, { .min = { 0.25F, 0.25F }, .max = { 0.25F + 0.5F, 0.25F + 0.5F } }, glm::vec4(1.0F));
        auto matrix = VisionMatrix::create(elements());
        static_cast<void>(matrix->advance(image));
        matrix->reset();
        const auto got = step_to_end(*matrix, image);
        ASSERT_TRUE(got->assembly);
        EXPECT_EQ(Kinesis::Vision::vision_boxes(got->assembly).size(), 1U);
    }

    TEST_F(VisionMatrixStepTest, NullImageGivesNothing)
    {
        auto matrix = VisionMatrix::create(elements());
        EXPECT_FALSE(matrix->advance(nullptr));
        EXPECT_FALSE(matrix->analyze(ImageHandle {}).assembly);
    }

}

} // namespace MayaFlux::Test::Vision
