#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include <fstream>

#include "../../support/vision_test_support.hpp"

#include "MayaFlux/Kriya/PipelineHelpers/EarshotConsumer.hpp"
#include "MayaFlux/Yantra/Executors/PixelExchange.hpp"
#include "MayaFlux/Yantra/Inference/InferenceOperation.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::SignalSourceContainer;
    using Kakshya::TensorContainer;
    using Kakshya::TextureContainer;
    using Portal::Graphics::FitMode;
    using Portal::Graphics::ImageFormat;
    using Yantra::ContainerInferenceOperation;
    using Yantra::Datum;
    using Yantra::InferenceConfig;
    using Yantra::PictureInferenceOperation;
    using Yantra::PixelExchange;
    using Yantra::PixelLayout;
    using Picture = std::shared_ptr<SignalSourceContainer>;
    using Shape = std::vector<uint64_t>;

    static_assert(Kriya::SubmittableConsumer<Yantra::DataInferenceOperation>);

    constexpr uint32_t k_pixels_wide = 120;
    constexpr uint32_t k_pixels_high = 60;

    template <typename T>
    std::vector<T> pixel_file(const std::string& name)
    {
        std::ifstream file("tests/models/pixels/" + name, std::ios::binary);
        const std::string raw { std::istreambuf_iterator<char>(file), {} };
        std::vector<T> out(raw.size() / sizeof(T));
        std::memcpy(out.data(), raw.data(), out.size() * sizeof(T));
        return out;
    }

    std::shared_ptr<Core::VKImage> pixel_image(ImageFormat format)
    {
        const auto rgb = pixel_file<uint8_t>("picture.u8");
        std::vector<uint8_t> rgba;
        for (size_t i = 0; i + 2 < rgb.size(); i += 3) {
            rgba.insert(rgba.end(), { rgb[i], rgb[i + 1], rgb[i + 2], 255 });
        }
        return Portal::Graphics::TextureLoom::instance().create_2d(k_pixels_wide, k_pixels_high, format, rgba.data());
    }

    /** Values as the file holds them. */
    PixelLayout plain_pixels(uint32_t width, uint32_t height, FitMode fit = FitMode::STRETCH, bool cubic = false)
    {
        return { .width = width, .height = height, .fit = fit, .cubic = cubic, .mean = glm::vec3(0.0F), .deviation = glm::vec3(1.0F) };
    }

    std::vector<float> pixel_values(const std::shared_ptr<TensorContainer>& tensor)
    {
        return tensor->get_data().to_vector<float>().value_or(std::vector<float> {});
    }

    void expect_pixels(const std::vector<float>& got, const std::vector<float>& want, float tolerance)
    {
        ASSERT_FALSE(want.empty());
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < got.size(); ++i) {
            ASSERT_NEAR(got[i], want[i], tolerance) << "element " << i;
        }
    }

    InferenceConfig pixel_model(const std::string& name, PixelLayout pixels = {})
    {
        return { {}, "tests/models/exported/" + name + ".pt2", false, pixels };
    }

    class PixelExchangeGpuTest : public Vision::VisionGpuFixture { };

    TEST_F(PixelExchangeGpuTest, EveryFitAndFilterReadsThePictureAsPyTorchDoes)
    {
        const auto image = pixel_image(ImageFormat::RGBA8);
        ASSERT_TRUE(image);
        PixelExchange pixels;
        const std::vector<std::pair<std::string, PixelLayout>> cases {
            { "smaller", plain_pixels(37, 23) }, { "larger", plain_pixels(170, 100) }, { "cubic", plain_pixels(37, 23, FitMode::STRETCH, true) },
            { "cubic_larger", plain_pixels(170, 100, FitMode::STRETCH, true) }, { "cover", plain_pixels(20, 20, FitMode::COVER) }, { "contain", plain_pixels(40, 40, FitMode::CONTAIN) }
        };
        for (const auto& [name, layout] : cases) {
            SCOPED_TRACE(name);
            const auto tensor = pixels.tensor(image, layout);
            EXPECT_TRUE(tensor->is_held());
            EXPECT_EQ(tensor->spec().shape, (Shape { 1, 3, layout.height, layout.width }));
            ASSERT_NO_FATAL_FAILURE(expect_pixels(pixel_values(tensor), pixel_file<float>(name + ".f32"), 3.0e-6F));
        }
    }

    TEST_F(PixelExchangeGpuTest, APictureStoredAsSrgbGivesTheValuesItsFileHolds)
    {
        PixelExchange pixels;
        const auto want = pixel_values(pixels.tensor(pixel_image(ImageFormat::RGBA8), plain_pixels(37, 23)));
        ASSERT_NO_FATAL_FAILURE(expect_pixels(pixel_values(pixels.tensor(pixel_image(ImageFormat::RGBA8_SRGB), plain_pixels(37, 23))), want, 2.0e-3F));
    }

    TEST_F(PixelExchangeGpuTest, ValuesAreScaledAndGreyIsOnePlane)
    {
        const auto image = pixel_image(ImageFormat::RGBA8);
        PixelExchange pixels;
        const auto plain = pixel_values(pixels.tensor(image, plain_pixels(37, 23)));
        auto layout = plain_pixels(37, 23);
        layout.mean = { 0.1F, 0.2F, 0.3F };
        layout.deviation = { 0.5F, 0.25F, 2.0F };
        const auto scaled = pixel_values(pixels.tensor(image, layout));
        const auto grey = pixel_values(pixels.tensor(image, plain_pixels(37, 23), 1));
        const size_t plane = size_t { 37 } * 23;
        ASSERT_EQ(grey.size(), plane);
        for (size_t i = 0; i < plane; ++i) {
            for (size_t c = 0; c < 3; ++c) {
                const auto axis = static_cast<glm::length_t>(c);
                ASSERT_NEAR(scaled[c * plane + i], (plain[c * plane + i] - layout.mean[axis]) / layout.deviation[axis], 2.0e-6F);
            }
            ASSERT_NEAR(grey[i], 0.299F * plain[i] + 0.587F * plain[plane + i] + 0.114F * plain[2 * plane + i], 2.0e-6F);
        }
    }

    TEST_F(PixelExchangeGpuTest, ATensorThatIsHeldIsNotWrittenOverAndOneLetGoIsUsedAgain)
    {
        const auto image = pixel_image(ImageFormat::RGBA8);
        PixelExchange pixels;
        auto layout = plain_pixels(37, 23);
        const auto first = pixels.tensor(image, layout);
        layout.mean = glm::vec3(1.0F);
        const auto second = pixels.tensor(image, layout);
        EXPECT_NE(first->device_address(), second->device_address());
        ASSERT_NO_FATAL_FAILURE(expect_pixels(pixel_values(first), pixel_file<float>("smaller.f32"), 3.0e-6F));

        std::set<uint64_t> places;
        for (int i = 0; i < 6; ++i) {
            const auto next = pixels.tensor(image, layout);
            ASSERT_TRUE(next->wait());
            places.insert(next->device_address());
        }
        EXPECT_EQ(places.size(), 1U);
    }

    TEST_F(PixelExchangeGpuTest, APictureGoesIntoAModelInTheSizeTheModelHas)
    {
        const auto image = pixel_image(ImageFormat::RGBA8);
        const Picture picture = TextureContainer::holding(image);
        ASSERT_TRUE(picture);
        ContainerInferenceOperation operation(pixel_model("vit"));
        const auto got = pixel_values(operation.apply_operation(Datum<Picture>(picture)).data);

        PixelExchange pixels;
        const auto given = pixels.tensor(image, { .width = 21, .height = 14 });
        const auto host = std::make_shared<TensorContainer>(given->get_data());
        Yantra::TensorInferenceOperation reference(pixel_model("vit"));
        const auto want = pixel_values(reference.apply_operation(Datum<std::shared_ptr<TensorContainer>>(host)).data);
        ASSERT_NO_FATAL_FAILURE(expect_pixels(got, want, 2.0e-6F));
    }

    TEST_F(PixelExchangeGpuTest, WhatAModelGivesIsAPictureForTheNextOperation)
    {
        const Picture picture = TextureContainer::holding(pixel_image(ImageFormat::RGBA8));
        for (const std::string name : { "shade", "shades" }) {
            SCOPED_TRACE(name);
            const PixelLayout layout = name == "shades" ? PixelLayout { .width = 30 } : PixelLayout {};
            const uint32_t width = name == "shades" ? 30 : 20;
            ContainerInferenceOperation planes(pixel_model(name, layout));
            const auto want = pixel_values(planes.apply_operation(Datum<Picture>(picture)).data);

            PictureInferenceOperation operation(pixel_model(name, layout));
            const auto seen = operation.apply_operation(Datum<Picture>(picture));
            EXPECT_EQ(seen.get_container(), seen.data);
            const auto texture = std::dynamic_pointer_cast<TextureContainer>(seen.data);
            ASSERT_TRUE(texture);
            ASSERT_EQ(texture->get_width(), width);
            ASSERT_EQ(texture->get_height(), 12U);
            EXPECT_EQ(texture->get_format(), name == "shade" ? ImageFormat::R32F : ImageFormat::RGBA32F);
            EXPECT_EQ(texture->to_image()->get_current_layout(), vk::ImageLayout::eShaderReadOnlyOptimal);

            const auto texels = texture->as_float();
            const size_t channels = texture->get_channel_count();
            const size_t plane = size_t { width } * 12;
            ASSERT_EQ(texels.size(), channels * plane);
            for (size_t i = 0; i < want.size(); ++i) {
                ASSERT_NEAR(texels[i % plane * channels + i / plane], want[i], 1.0e-6F) << i;
            }
        }
    }

    TEST_F(PixelExchangeGpuTest, ARunThatIsNotWaitedForGivesWhatOneThatIsDoes)
    {
        const Picture picture = TextureContainer::holding(pixel_image(ImageFormat::RGBA8));
        PictureInferenceOperation waited(pixel_model("shade"));
        const auto want = std::dynamic_pointer_cast<TextureContainer>(waited.apply_operation(Datum<Picture>(picture)).data);
        const std::vector<float> expected(want->as_float().begin(), want->as_float().end());

        PictureInferenceOperation operation(pixel_model("shade"));
        EXPECT_TRUE(operation.ready());
        EXPECT_FALSE(operation.collect());
        Datum<Picture> frame(picture);
        frame.metadata["frame"] = 7;
        for (int again = 0; again < 5; ++again) {
            ASSERT_TRUE(operation.submit(frame));
            EXPECT_FALSE(operation.submit(frame)) << "one run is outstanding";
            auto seen = operation.collect();
            for (int attempt = 0; attempt < 5000 && !seen; ++attempt) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                seen = operation.collect();
            }
            ASSERT_TRUE(seen);
            EXPECT_EQ(std::any_cast<int>(seen->metadata.at("frame")), 7);
            const auto texture = std::dynamic_pointer_cast<TextureContainer>(seen->data);
            ASSERT_NO_FATAL_FAILURE(expect_pixels({ texture->as_float().begin(), texture->as_float().end() }, expected, 1.0e-6F));
        }
    }

    TEST_F(PixelExchangeGpuTest, WhatIsNoPictureOrTakesNoneIsRefusedWithTheReason)
    {
        const Picture picture = TextureContainer::holding(pixel_image(ImageFormat::RGBA8));
        const auto reason = [&](auto run) {
            try {
                run();
            } catch (const std::exception& e) {
                return std::string(e.what());
            }
            return std::string("it was accepted");
        };
        EXPECT_NE(reason([&] { std::ignore = ContainerInferenceOperation(pixel_model("detector")).apply_operation(Datum<Picture>(picture)); }).find("a picture is [1, 3, height, width]"), std::string::npos);
        EXPECT_NE(reason([&] { std::ignore = PictureInferenceOperation(pixel_model("vit")).apply_operation(Datum<Picture>(picture)); }).find("is no picture"), std::string::npos);
        PixelExchange pixels;
        EXPECT_NE(reason([&] { std::ignore = pixels.tensor(nullptr, {}); }).find("no image"), std::string::npos);
    }

    MAYAFLUX_TEST_WITH(TEST, PixelLayoutTest, SidesThatAreNotGivenFollowThePictureInWholeMultiples,
        (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        using Yantra::pixel_cells;
        EXPECT_EQ(pixel_cells({}, 640, 480).resolution, glm::uvec2(640, 480));
        EXPECT_EQ(pixel_cells({ .multiple = 14 }, 640, 480).resolution, glm::uvec2(644, 476));
        EXPECT_EQ(pixel_cells({ .width = 518, .multiple = 14 }, 640, 480).resolution, glm::uvec2(518, 392));
        EXPECT_EQ(pixel_cells({ .height = 224 }, 100, 400).resolution, glm::uvec2(56, 224));
        EXPECT_EQ(pixel_cells({ .multiple = 32 }, 5, 5).resolution, glm::uvec2(32, 32)) << "never nothing";
        EXPECT_THROW(std::ignore = pixel_cells({ .multiple = 0 }, 5, 5), std::invalid_argument);
        EXPECT_THROW(std::ignore = pixel_cells({ .fit = FitMode::TILE }, 5, 5), std::invalid_argument);
        EXPECT_THROW(std::ignore = pixel_cells({ .deviation = glm::vec3(0.0F) }, 5, 5), std::invalid_argument);
        EXPECT_THROW(std::ignore = pixel_cells({}, 0, 5), std::invalid_argument);
    }

} // namespace
} // namespace MayaFlux::Test
