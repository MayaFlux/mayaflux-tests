#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include <stdexcept>
#include <string_view>

#include "../../support/vulkan_test_support.hpp"

#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/Kakshya/NDData/DataAccess.hpp"
#include "MayaFlux/Kakshya/Region/Region.hpp"
#include "MayaFlux/Kakshya/Region/RegionSegment.hpp"
#include "MayaFlux/Kakshya/Source/TextureCollection.hpp"
#include "MayaFlux/Kakshya/Source/TextureContainer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::ImageFormat;
    using Kakshya::ProcessingState;
    using Kakshya::Region;
    using Kakshya::TextureContainer;
    using Portal::Graphics::TextureLoom;

    TextureLoom& texture_container_loom()
    {
        return TextureLoom::instance();
    }

    class TextureContainerGpuTest : public ::testing::Test {
    protected:
        static void SetUpTestSuite()
        {
            if (!vulkan_unavailable_reason().empty())
                return;
            s_backend = std::make_shared<Core::VulkanBackend>();
            if (!s_backend->initialize(headless_graphics_config()))
                s_backend.reset();
        }

        static void TearDownTestSuite()
        {
            s_backend.reset();
        }

        void SetUp() override
        {
            if (!s_backend)
                GTEST_SKIP() << "No usable Vulkan device: " << vulkan_unavailable_reason();
            texture_container_loom().shutdown();
            ASSERT_TRUE(texture_container_loom().initialize(s_backend));
        }

        void TearDown() override
        {
            texture_container_loom().shutdown();
        }

        static std::vector<uint8_t> read_image(
            const std::shared_ptr<Core::VKImage>& image, size_t byte_count)
        {
            std::vector<uint8_t> bytes(byte_count);
            texture_container_loom().download_data(image, bytes.data(), bytes.size());
            return bytes;
        }

        static inline std::shared_ptr<Core::VulkanBackend> s_backend;
    };

    Region box(std::vector<uint64_t> start, std::vector<uint64_t> end)
    {
        return Region(std::move(start), std::move(end));
    }

    std::vector<uint8_t> texture_container_ramp(size_t n, uint8_t seed = 0)
    {
        std::vector<uint8_t> out(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<uint8_t>((i * 5 + seed) & 0xFF);
        }
        return out;
    }

    // ------------------------------------------------------------------
    // Construction per format
    // ------------------------------------------------------------------

    enum class Storage : uint8_t {
        U8,
        U16,
        F32
    };

    struct TextureContainerFormatCase {
        std::string_view name;
        ImageFormat format;
        uint32_t channels;
        Storage storage;
    };

    class TextureContainerFormatTest : public ::testing::TestWithParam<TextureContainerFormatCase> { };

    TEST_P(TextureContainerFormatTest, StorageMatchesTheFormat)
    {
        const auto& c = GetParam();
        TextureContainer tc(5, 3, c.format);
        const size_t elements = size_t { 5 } * 3 * c.channels;

        EXPECT_EQ(tc.get_width(), 5U);
        EXPECT_EQ(tc.get_height(), 3U);
        EXPECT_EQ(tc.get_format(), c.format);
        EXPECT_EQ(tc.get_channel_count(), c.channels);
        EXPECT_EQ(tc.get_layer_count(), 1U);
        EXPECT_EQ(tc.row_stride() * 3, tc.byte_size());
        EXPECT_EQ(tc.pixel_bytes(0).size(), tc.byte_size());

        EXPECT_EQ(tc.as_uint8(0).size(), c.storage == Storage::U8 ? elements : 0U);
        EXPECT_EQ(tc.as_uint16(0).size(), c.storage == Storage::U16 ? elements : 0U);
        EXPECT_EQ(tc.as_float(0).size(), c.storage == Storage::F32 ? elements : 0U);

        const std::type_index expected = c.storage == Storage::U8 ? std::type_index(typeid(uint8_t))
            : c.storage == Storage::U16                           ? std::type_index(typeid(uint16_t))
                                                                  : std::type_index(typeid(float));
        EXPECT_EQ(tc.value_element_type(), expected);

        const auto bytes = tc.pixel_bytes(0);
        EXPECT_TRUE(std::all_of(bytes.begin(), bytes.end(), [](uint8_t v) { return v == 0; }));
    }

    INSTANTIATE_TEST_SUITE_P(
        Formats, TextureContainerFormatTest,
        ::testing::Values(
            TextureContainerFormatCase { "R8", ImageFormat::R8, 1, Storage::U8 },
            TextureContainerFormatCase { "RG8", ImageFormat::RG8, 2, Storage::U8 },
            TextureContainerFormatCase { "RGBA8", ImageFormat::RGBA8, 4, Storage::U8 },
            TextureContainerFormatCase { "R16", ImageFormat::R16, 1, Storage::U16 },
            TextureContainerFormatCase { "RGBA16", ImageFormat::RGBA16, 4, Storage::U16 },
            TextureContainerFormatCase { "R32F", ImageFormat::R32F, 1, Storage::F32 },
            TextureContainerFormatCase { "RGBA32F", ImageFormat::RGBA32F, 4, Storage::F32 }),
        [](const ::testing::TestParamInfo<TextureContainerFormatCase>& info) {
            return std::string(info.param.name);
        });

    TEST(TextureContainerConstructionTest, ZeroLayersIsClampedToOne)
    {
        TextureContainer tc(4, 4, ImageFormat::RGBA8, 0U);
        EXPECT_EQ(tc.get_layer_count(), 1U);
    }

    TEST(TextureContainerConstructionTest, SingleLayerDescribesHeightWidthChannels)
    {
        TextureContainer tc(6, 4, ImageFormat::RGBA8);
        const auto dims = tc.get_dimensions();

        ASSERT_EQ(dims.size(), 3U);
        EXPECT_EQ(dims[0].size, 4U);
        EXPECT_EQ(dims[1].size, 6U);
        EXPECT_EQ(dims[2].size, 4U);
        EXPECT_EQ(tc.get_total_elements(), 6U * 4U * 4U);
        EXPECT_EQ(tc.get_frame_size(), 6U * 4U);
        EXPECT_EQ(tc.get_num_frames(), 4U);
    }

    TEST(TextureContainerConstructionTest, MultipleLayersPrependALayerDimension)
    {
        TextureContainer tc(6, 4, ImageFormat::RGBA8, 3U);
        const auto dims = tc.get_dimensions();

        ASSERT_EQ(dims.size(), 4U);
        EXPECT_EQ(dims[0].size, 3U);
        EXPECT_EQ(dims[1].size, 4U);
        EXPECT_EQ(dims[2].size, 6U);
        EXPECT_EQ(dims[3].size, 4U);
        EXPECT_EQ(tc.get_layer_count(), 3U);
        EXPECT_EQ(tc.get_total_elements(), 3U * 6U * 4U * 4U);
    }

    TEST(TextureContainerConstructionTest, StartsReadyAndIdleWithData)
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8);
        EXPECT_TRUE(tc.is_ready_for_processing());
        EXPECT_EQ(tc.get_processing_state(), ProcessingState::IDLE);
        EXPECT_TRUE(tc.has_data());
        EXPECT_NE(tc.get_raw_data(), nullptr);
    }

    // ------------------------------------------------------------------
    // Pixel access
    // ------------------------------------------------------------------

    class TextureContainerPixelTest : public ::testing::Test {
    protected:
        TextureContainer tc { 2, 2, ImageFormat::RGBA8, 2U };
    };

    TEST_F(TextureContainerPixelTest, SetPixelsWritesOnlyTheAddressedLayer)
    {
        const auto first = texture_container_ramp(16, 1);
        const auto second = texture_container_ramp(16, 100);

        tc.set_pixels(std::span<const uint8_t>(first), 0);
        tc.set_pixels(std::span<const uint8_t>(second), 1);

        EXPECT_TRUE(std::ranges::equal(tc.as_uint8(0), first));
        EXPECT_TRUE(std::ranges::equal(tc.as_uint8(1), second));
    }

    TEST_F(TextureContainerPixelTest, SetPixelsRejectsWrongSizeWrongTypeAndBadLayer)
    {
        const auto good = texture_container_ramp(16, 7);
        tc.set_pixels(std::span<const uint8_t>(good), 0);

        const auto short_data = texture_container_ramp(8, 99);
        const std::vector<uint16_t> wide(16, 1);
        const std::vector<float> floats(16, 1.F);
        tc.set_pixels(std::span<const uint8_t>(short_data), 0);
        tc.set_pixels(std::span<const uint16_t>(wide), 0);
        tc.set_pixels(std::span<const float>(floats), 0);
        tc.set_pixels(std::span<const uint8_t>(good), 5);

        EXPECT_TRUE(std::ranges::equal(tc.as_uint8(0), good));
        EXPECT_TRUE(std::ranges::all_of(tc.as_uint8(1), [](uint8_t v) { return v == 0; }));
    }

    TEST_F(TextureContainerPixelTest, MutableBytesAliasTheStoredPixels)
    {
        tc.pixel_bytes(1)[3] = 0x42;
        EXPECT_EQ(tc.as_uint8(1)[3], 0x42);
        EXPECT_EQ(tc.as_uint8(0)[3], 0);
    }

    TEST_F(TextureContainerPixelTest, OutOfRangeLayersYieldEmptySpans)
    {
        EXPECT_TRUE(tc.pixel_bytes(2).empty());
        EXPECT_TRUE(std::as_const(tc).pixel_bytes(2).empty());
        EXPECT_TRUE(tc.as_uint8(2).empty());
        EXPECT_TRUE(tc.as_uint16(2).empty());
        EXPECT_TRUE(tc.as_float(2).empty());
        EXPECT_TRUE(tc.as_normalised_float(2).empty());
    }

    TEST_F(TextureContainerPixelTest, NormalisedViewScalesBytesAndTracksWrites)
    {
        std::vector<uint8_t> px(16, 0);
        px[0] = 255;
        px[1] = 51;
        tc.set_pixels(std::span<const uint8_t>(px), 0);

        auto norm = tc.as_normalised_float(0);
        ASSERT_EQ(norm.size(), 16U);
        EXPECT_FLOAT_EQ(norm[0], 1.F);
        EXPECT_FLOAT_EQ(norm[1], 0.2F);
        EXPECT_FLOAT_EQ(norm[2], 0.F);

        px[0] = 0;
        px[2] = 255;
        tc.set_pixels(std::span<const uint8_t>(px), 0);
        norm = tc.as_normalised_float(0);
        EXPECT_FLOAT_EQ(norm[0], 0.F);
        EXPECT_FLOAT_EQ(norm[2], 1.F);
    }

    TEST(TextureContainerNormalisedTest, SixteenBitScalesByFullRangeAndFloatPassesThrough)
    {
        TextureContainer u16(1, 1, ImageFormat::R16);
        const std::vector<uint16_t> wide { 65535 };
        u16.set_pixels(std::span<const uint16_t>(wide), 0);
        ASSERT_EQ(u16.as_normalised_float(0).size(), 1U);
        EXPECT_FLOAT_EQ(u16.as_normalised_float(0)[0], 1.F);

        TextureContainer f32(1, 1, ImageFormat::R32F);
        const std::vector<float> value { 0.375F };
        f32.set_pixels(std::span<const float>(value), 0);
        ASSERT_EQ(f32.as_normalised_float(0).size(), 1U);
        EXPECT_FLOAT_EQ(f32.as_normalised_float(0)[0], 0.375F);
    }

    TEST_F(TextureContainerPixelTest, ClearZeroesEveryLayerAndReturnsToIdle)
    {
        tc.set_pixels(std::span<const uint8_t>(texture_container_ramp(16, 3)), 0);
        tc.set_pixels(std::span<const uint8_t>(texture_container_ramp(16, 9)), 1);
        tc.update_processing_state(ProcessingState::READY);

        tc.clear();

        EXPECT_TRUE(std::ranges::all_of(tc.as_uint8(0), [](uint8_t v) { return v == 0; }));
        EXPECT_TRUE(std::ranges::all_of(tc.as_uint8(1), [](uint8_t v) { return v == 0; }));
        EXPECT_EQ(tc.get_processing_state(), ProcessingState::IDLE);
        EXPECT_EQ(tc.as_uint8(0).size(), 16U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, ToImageRefreshesLayerAndFromImageReadsItBack, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        TextureContainer source(2, 2, ImageFormat::RGBA8, 2U);
        const auto first = texture_container_ramp(16, 3);
        const auto updated = texture_container_ramp(16, 91);
        source.set_pixels(std::span<const uint8_t>(first), 1);

        const auto image = source.to_image(1);
        ASSERT_NE(image, nullptr);
        EXPECT_EQ(read_image(image, first.size()), first);

        source.set_pixels(std::span<const uint8_t>(updated), 1);
        const auto refreshed = source.to_image(1);
        EXPECT_EQ(refreshed, image);
        EXPECT_EQ(read_image(refreshed, updated.size()), updated);

        TextureContainer destination(2, 2, ImageFormat::RGBA8);
        destination.from_image(refreshed);
        EXPECT_TRUE(std::ranges::equal(destination.as_uint8(0), updated));
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, ToImageArrayAndFromImageArrayPreserveLayerOrder, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        TextureContainer source(2, 2, ImageFormat::RGBA8, 3U);
        const auto first = texture_container_ramp(16, 5);
        const auto second = texture_container_ramp(16, 55);
        const auto third = texture_container_ramp(16, 105);
        source.set_pixels(std::span<const uint8_t>(first), 0);
        source.set_pixels(std::span<const uint8_t>(second), 1);
        source.set_pixels(std::span<const uint8_t>(third), 2);

        const auto image = source.to_image_array();
        ASSERT_NE(image, nullptr);
        EXPECT_EQ(image->get_array_layers(), 3U);

        std::vector<uint8_t> expected;
        expected.insert(expected.end(), first.begin(), first.end());
        expected.insert(expected.end(), second.begin(), second.end());
        expected.insert(expected.end(), third.begin(), third.end());
        EXPECT_EQ(read_image(image, expected.size()), expected);

        TextureContainer destination(2, 2, ImageFormat::RGBA8, 3U);
        destination.from_image_array(image);
        EXPECT_TRUE(std::ranges::equal(destination.as_uint8(0), first));
        EXPECT_TRUE(std::ranges::equal(destination.as_uint8(1), second));
        EXPECT_TRUE(std::ranges::equal(destination.as_uint8(2), third));
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, UploadImageWritesTheSelectedLayerToAnExistingImage, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        TextureContainer source(2, 2, ImageFormat::RGBA8, 2U);
        const auto first = texture_container_ramp(16, 15);
        const auto second = texture_container_ramp(16, 75);
        source.set_pixels(std::span<const uint8_t>(first), 0);
        source.set_pixels(std::span<const uint8_t>(second), 1);
        const auto image = texture_container_loom().create_2d_uninitialized(2, 2, ImageFormat::RGBA8);
        ASSERT_NE(image, nullptr);

        EXPECT_TRUE(source.upload_image(image, 1));
        EXPECT_EQ(read_image(image, second.size()), second);
        EXPECT_FALSE(source.upload_image(image, 2));
        EXPECT_FALSE(source.upload_image(nullptr, 0));
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, UploadImageArrayWritesAllLayersToAnExistingImage, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        TextureContainer source(2, 2, ImageFormat::RGBA8, 2U);
        const auto first = texture_container_ramp(16, 25);
        const auto second = texture_container_ramp(16, 125);
        source.set_pixels(std::span<const uint8_t>(first), 0);
        source.set_pixels(std::span<const uint8_t>(second), 1);
        const auto image = texture_container_loom().create_2d_array(2, 2, 2, ImageFormat::RGBA8);
        ASSERT_NE(image, nullptr);

        EXPECT_TRUE(source.upload_image_array(image));
        std::vector<uint8_t> expected;
        expected.insert(expected.end(), first.begin(), first.end());
        expected.insert(expected.end(), second.begin(), second.end());
        EXPECT_EQ(read_image(image, expected.size()), expected);
        EXPECT_FALSE(source.upload_image_array(nullptr));
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, TypedSixteenBitAndFloatPixelsSurviveGpuRoundTrips, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        TextureContainer u16(4, 1, ImageFormat::R16);
        const std::vector<uint16_t> wide { 0, 1, 32768, 65535 };
        u16.set_pixels(std::span<const uint16_t>(wide), 0);
        const auto u16_image = u16.to_image();
        ASSERT_NE(u16_image, nullptr);
        TextureContainer u16_copy(4, 1, ImageFormat::R16);
        u16_copy.from_image(u16_image);
        EXPECT_TRUE(std::ranges::equal(u16_copy.as_uint16(0), wide));

        TextureContainer f32(4, 1, ImageFormat::R32F);
        const std::vector<float> floats { -1.25F, 0.0F, 0.375F, 12.5F };
        f32.set_pixels(std::span<const float>(floats), 0);
        const auto f32_image = f32.to_image();
        ASSERT_NE(f32_image, nullptr);
        TextureContainer f32_copy(4, 1, ImageFormat::R32F);
        f32_copy.from_image(f32_image);
        EXPECT_TRUE(std::ranges::equal(f32_copy.as_float(0), floats));
    }

    // ------------------------------------------------------------------
    // Coordinate access
    // ------------------------------------------------------------------

    TEST(TextureContainerValueTest, ValueAccessAddressesRowColumnChannel)
    {
        TextureContainer tc(3, 2, ImageFormat::RGBA8);
        tc.set_value_at<uint8_t>({ 1, 2, 3 }, 200);

        EXPECT_EQ(tc.get_value_at<uint8_t>({ 1, 2, 3 }), 200);
        EXPECT_EQ(tc.as_uint8(0)[(1 * 3 + 2) * 4 + 3], 200);
        EXPECT_EQ(tc.get_value_at<uint8_t>({ 0, 0, 0 }), 0);
    }

    TEST(TextureContainerValueTest, MultiLayerValueAccessLeadsWithTheLayer)
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8, 2U);
        tc.set_value_at<uint8_t>({ 1, 0, 1, 2 }, 77);

        EXPECT_EQ(tc.get_value_at<uint8_t>({ 1, 0, 1, 2 }), 77);
        EXPECT_EQ(tc.as_uint8(1)[(0 * 2 + 1) * 4 + 2], 77);
        EXPECT_EQ(tc.as_uint8(0)[(0 * 2 + 1) * 4 + 2], 0);
    }

    TEST(TextureContainerValueTest, WrongTypeOrShortCoordinatesAreIgnored)
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8);
        tc.set_value_at<float>({ 0, 0, 0 }, 1.F);
        tc.set_value_at<uint8_t>({ 0, 0 }, 9);
        tc.set_value_at<uint8_t>({ 9, 9, 9 }, 9);

        EXPECT_TRUE(std::ranges::all_of(tc.as_uint8(0), [](uint8_t v) { return v == 0; }));
        EXPECT_EQ(tc.get_value_at<float>({ 0, 0, 0 }), 0.F);
    }

    // ------------------------------------------------------------------
    // Frames (one frame per layer)
    // ------------------------------------------------------------------

    TEST(TextureContainerFrameTest, FramesAreLayersAndPadWithZeros)
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8, 2U);
        const auto first = texture_container_ramp(16, 1);
        const auto second = texture_container_ramp(16, 50);
        tc.set_pixels(std::span<const uint8_t>(first), 0);
        tc.set_pixels(std::span<const uint8_t>(second), 1);

        EXPECT_TRUE(std::ranges::equal(tc.get_frame_as<uint8_t>(1), second));
        EXPECT_TRUE(tc.get_frame_as<uint8_t>(2).empty());

        std::vector<uint8_t> out(40, 0xEE);
        tc.get_frames_as(out, 0, 2);
        EXPECT_TRUE(std::equal(first.begin(), first.end(), out.begin()));
        EXPECT_TRUE(std::equal(second.begin(), second.end(), out.begin() + 16));
        EXPECT_TRUE(std::all_of(out.begin() + 32, out.end(), [](uint8_t v) { return v == 0; }));
    }

    TEST(TextureContainerFrameTest, UnsupportedElementTypeThrows)
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8);
        std::vector<double> out(16);
        EXPECT_THROW(tc.get_frames<double>(std::span<double>(out), 0, 1), std::runtime_error);
    }

    // ------------------------------------------------------------------
    // Regions
    // ------------------------------------------------------------------

    TEST(TextureContainerRegionTest, GetRegionDataReturnsTheInclusiveBox)
    {
        TextureContainer tc(3, 3, ImageFormat::RGBA8);
        const auto pixels = texture_container_ramp(36, 2);
        tc.set_pixels(std::span<const uint8_t>(pixels), 0);

        const auto data = tc.get_region_data(box({ 1, 1, 0 }, { 1, 2, 3 }));

        ASSERT_EQ(data.size(), 1U);
        const auto* values = std::get_if<std::vector<uint8_t>>(&data[0]);
        ASSERT_NE(values, nullptr);
        ASSERT_EQ(values->size(), 8U);
        for (size_t i = 0; i < 8; ++i) {
            EXPECT_EQ((*values)[i], pixels[size_t { 1 } * 3 * 4 + size_t { 1 } * 4 + i]) << i;
        }
    }

    TEST(TextureContainerRegionTest, GetRegionDataReadsTheNamedLayerOfAMultiLayerTexture)
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8, 3U);
        std::vector<std::vector<uint8_t>> layers;
        for (uint32_t layer = 0; layer < 3; ++layer) {
            layers.push_back(texture_container_ramp(16, static_cast<uint8_t>(30 * (layer + 1))));
            tc.set_pixels(std::span<const uint8_t>(layers.back()), layer);
        }

        for (uint64_t layer = 0; layer < 3; ++layer) {
            const auto data = tc.get_region_data(box({ layer, 0, 1, 0 }, { layer, 1, 1, 3 }));

            ASSERT_EQ(data.size(), 1U) << "layer " << layer;
            std::vector<uint8_t> expected;
            for (size_t y = 0; y < 2; ++y) {
                for (size_t c = 0; c < 4; ++c) {
                    expected.push_back(layers[layer][(y * 2 + 1) * 4 + c]);
                }
            }
            EXPECT_EQ(std::get<std::vector<uint8_t>>(data[0]), expected) << "layer " << layer;
        }
    }

    TEST(TextureContainerRegionTest, SetRegionDataFillsTheBoxInReadingOrder)
    {
        TextureContainer tc(3, 3, ImageFormat::RGBA8);
        std::vector<uint8_t> src(16);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = static_cast<uint8_t>(100 + i);
        }

        tc.set_region_data(box({ 1, 1 }, { 2, 2 }), { Kakshya::DataVariant(src) });

        const auto px = tc.as_uint8(0);
        for (uint32_t c = 0; c < 4; ++c) {
            EXPECT_EQ(px[(1 * 3 + 1) * 4 + c], src[0 * 4 + c]);
            EXPECT_EQ(px[(1 * 3 + 2) * 4 + c], src[1 * 4 + c]);
            EXPECT_EQ(px[(2 * 3 + 1) * 4 + c], src[2 * 4 + c]);
            EXPECT_EQ(px[(2 * 3 + 2) * 4 + c], src[3 * 4 + c]);
        }
        EXPECT_EQ(px[0], 0);
        EXPECT_EQ(px[size_t { 2 } * 4], 0);
    }

    TEST(TextureContainerRegionTest, SetRegionDataIgnoresMismatchedTypeAndShortRegions)
    {
        TextureContainer tc(3, 3, ImageFormat::RGBA8);
        tc.set_region_data(box({ 0, 0 }, { 1, 1 }), { Kakshya::DataVariant(std::vector<float>(16, 1.F)) });
        tc.set_region_data(box({ 0 }, { 1 }), { Kakshya::DataVariant(std::vector<uint8_t>(16, 5)) });
        tc.set_region_data(box({ 0, 0 }, { 1, 1 }), {});

        EXPECT_TRUE(std::ranges::all_of(tc.as_uint8(0), [](uint8_t v) { return v == 0; }));
    }

    TEST(TextureContainerRegionTest, SegmentsDataReturnsEveryLayer)
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8, 3U);
        EXPECT_EQ(tc.get_segments_data({}).size(), 3U);
        EXPECT_EQ(tc.get_data().size(), 3U);
    }

    TEST(TextureContainerRegionGroupTest, GroupsAreStoredRetrievedAndRemoved)
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8);
        Kakshya::RegionGroup group;
        group.name = "marks";

        tc.add_region_group(group);
        EXPECT_EQ(tc.get_region_group("marks").name, "marks");
        EXPECT_EQ(tc.get_all_region_groups().size(), 1U);
        EXPECT_TRUE(tc.get_region_group("absent").name.empty());

        tc.remove_region_group("marks");
        EXPECT_TRUE(tc.get_all_region_groups().empty());
    }

    // ------------------------------------------------------------------
    // Signal source behaviour
    // ------------------------------------------------------------------

    TEST(TextureContainerStateTest, CallbackFiresOnStateChangesOnly)
    {
        auto tc = std::make_shared<TextureContainer>(2, 2, ImageFormat::RGBA8);
        std::vector<ProcessingState> seen;
        tc->register_state_change_callback(
            [&seen](const std::shared_ptr<Kakshya::SignalSourceContainer>&, ProcessingState s) {
                seen.push_back(s);
            });

        tc->update_processing_state(ProcessingState::READY);
        tc->update_processing_state(ProcessingState::READY);
        tc->update_processing_state(ProcessingState::IDLE);

        ASSERT_EQ(seen.size(), 2U);
        EXPECT_EQ(seen[0], ProcessingState::READY);
        EXPECT_EQ(seen[1], ProcessingState::IDLE);

        tc->unregister_state_change_callback();
        tc->update_processing_state(ProcessingState::READY);
        EXPECT_EQ(seen.size(), 2U);
        EXPECT_EQ(tc->get_processing_state(), ProcessingState::READY);
    }

    TEST(TextureContainerStateTest, ReadyFlagAndProcessingTokenToggle)
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8);
        tc.mark_ready_for_processing(false);
        EXPECT_FALSE(tc.is_ready_for_processing());
        tc.mark_ready_for_processing(true);
        EXPECT_TRUE(tc.is_ready_for_processing());

        EXPECT_TRUE(tc.try_acquire_processing_token(1));
        EXPECT_FALSE(tc.try_acquire_processing_token(2));
        EXPECT_TRUE(tc.has_processing_token(1));
        tc.reset_processing_token();
        EXPECT_TRUE(tc.try_acquire_processing_token(2));
    }

    TEST(TextureContainerStateTest, ProcessingChainIsCreatedOnDemand)
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8);
        const auto chain = tc.get_processing_chain();
        ASSERT_NE(chain, nullptr);
        EXPECT_EQ(tc.get_processing_chain(), chain);
    }

    TEST(TextureContainerHalfFloatTest, HalfFloatFormatsUseSixteenBitStorage)
    {
        TextureContainer half(3, 2, ImageFormat::RGBA16F);
        EXPECT_EQ(half.get_channel_count(), 4U);
        EXPECT_EQ(half.as_uint16(0).size(), 3U * 2U * 4U);
        EXPECT_TRUE(half.as_uint8(0).empty());
        EXPECT_TRUE(half.as_float(0).empty());
        EXPECT_EQ(half.value_element_type(), std::type_index(typeid(uint16_t)));

        TextureContainer single(3, 2, ImageFormat::R16F);
        EXPECT_EQ(single.get_channel_count(), 1U);
        EXPECT_EQ(single.as_uint16(0).size(), 3U * 2U);
    }

    TEST(TextureContainerHalfFloatTest, HalfFloatBitsRoundTripThroughSetPixels)
    {
        TextureContainer half(2, 1, ImageFormat::RG16F);
        const std::vector<uint16_t> bits { 0x3C00, 0x4000, 0xBC00, 0x0000 };
        half.set_pixels(std::span<const uint16_t>(bits), 0);
        EXPECT_TRUE(std::ranges::equal(half.as_uint16(0), bits));
    }

    TEST(TextureContainerTypedFrameTest, SixteenBitLayersKeepTheirOwnPixels)
    {
        TextureContainer tc(2, 1, ImageFormat::RGBA16, 2U);
        const std::vector<uint16_t> first { 1, 2, 3, 4, 5, 6, 7, 8 };
        const std::vector<uint16_t> second { 9, 10, 11, 12, 13, 14, 15, 16 };
        tc.set_pixels(std::span<const uint16_t>(first), 0);
        tc.set_pixels(std::span<const uint16_t>(second), 1);

        EXPECT_TRUE(std::ranges::equal(tc.as_uint16(0), first));
        EXPECT_TRUE(std::ranges::equal(tc.as_uint16(1), second));
        EXPECT_TRUE(tc.as_uint8(1).empty());
    }

    TEST(TextureContainerTypedFrameTest, FloatPixelsAreReadBackAsFloats)
    {
        TextureContainer tc(1, 2, ImageFormat::RGBA32F, 1U);
        const std::vector<float> values { 0.5F, -1.F, 2.F, 4.F, 8.F, 16.F, 32.F, 64.F };
        tc.set_pixels(std::span<const float>(values), 0);

        EXPECT_TRUE(std::ranges::equal(tc.as_float(0), values));
        EXPECT_TRUE(tc.as_uint16(0).empty());
    }

    TEST(TextureContainerLayerRegionTest, RegionWriteTargetsTheLayerNamedByTheFirstCoordinate)
    {
        TextureContainer tc(3, 3, ImageFormat::RGBA8, 2U);
        const std::vector<uint8_t> marks(16, 9);
        tc.set_region_data(box({ 1, 0, 0 }, { 1, 1, 1 }), { Kakshya::DataVariant(marks) });

        EXPECT_TRUE(std::ranges::all_of(tc.as_uint8(0), [](uint8_t v) { return v == 0; }));

        const auto layer = tc.as_uint8(1);
        for (size_t y = 0; y < 2; ++y) {
            for (size_t x = 0; x < 2; ++x) {
                for (size_t c = 0; c < 4; ++c) {
                    EXPECT_EQ(layer[(y * 3 + x) * 4 + c], 9) << y << ' ' << x << ' ' << c;
                }
            }
        }
        EXPECT_EQ(layer[size_t { 2 } * 3 * 4 + size_t { 2 } * 4], 0);
    }

    TEST(TextureContainerAccessTest, AllChannelDataHasOneEntryPerChannel)
    {
        TextureContainer rgba(2, 2, ImageFormat::RGBA8);
        EXPECT_EQ(rgba.all_channel_data().size(), 4U);

        TextureContainer single(2, 2, ImageFormat::R32F);
        EXPECT_EQ(single.all_channel_data().size(), 1U);
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, ImageConstructorReadsTheImagePixels, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto pixels = texture_container_ramp(16, 21);
        const auto image = texture_container_loom().create_2d(2, 2, ImageFormat::RGBA8, pixels.data());
        ASSERT_NE(image, nullptr);

        TextureContainer tc(image, ImageFormat::RGBA8);
        EXPECT_EQ(tc.get_width(), 2U);
        EXPECT_EQ(tc.get_height(), 2U);
        EXPECT_TRUE(std::ranges::equal(tc.as_uint8(0), pixels));
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, FromImageOutOfRangeLayerLeavesTheContainerUnchanged, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8, 2U);
        const auto kept = texture_container_ramp(16, 4);
        tc.set_pixels(std::span<const uint8_t>(kept), 0);

        const auto other = texture_container_ramp(16, 77);
        const auto image = texture_container_loom().create_2d(2, 2, ImageFormat::RGBA8, other.data());
        ASSERT_NE(image, nullptr);

        tc.from_image(image, 5);
        EXPECT_TRUE(std::ranges::equal(tc.as_uint8(0), kept));
        EXPECT_TRUE(std::ranges::all_of(tc.as_uint8(1), [](uint8_t v) { return v == 0; }));
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, FromImageArrayWithTooFewLayersLeavesEveryLayerUnchanged, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        TextureContainer tc(2, 2, ImageFormat::RGBA8, 3U);
        const auto first = texture_container_ramp(16, 5);
        const auto second = texture_container_ramp(16, 55);
        tc.set_pixels(std::span<const uint8_t>(first), 0);
        tc.set_pixels(std::span<const uint8_t>(second), 1);

        const auto image = texture_container_loom().create_2d_array(2, 2, 2, ImageFormat::RGBA8);
        ASSERT_NE(image, nullptr);

        tc.from_image_array(image);
        EXPECT_TRUE(std::ranges::equal(tc.as_uint8(0), first));
        EXPECT_TRUE(std::ranges::equal(tc.as_uint8(1), second));
        EXPECT_TRUE(std::ranges::all_of(tc.as_uint8(2), [](uint8_t v) { return v == 0; }));
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, GpuHeldLayerIsDownloadedOnTheFirstCpuRead, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto pixels = texture_container_ramp(16, 31);
        const auto source = texture_container_loom().create_2d(2, 2, ImageFormat::RGBA8, pixels.data());
        ASSERT_NE(source, nullptr);

        Kakshya::TextureCollection collection(Kakshya::TextureCollectionSpec { .width = 2, .height = 2, .format = ImageFormat::RGBA8 });
        ASSERT_TRUE(collection.append(source));

        EXPECT_TRUE(std::ranges::equal(collection.as_uint8(0), pixels));
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, CpuWriteReplacesAGpuHeldLayer, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto before = texture_container_ramp(16, 41);
        const auto source = texture_container_loom().create_2d(2, 2, ImageFormat::RGBA8, before.data());
        ASSERT_NE(source, nullptr);

        Kakshya::TextureCollection collection(Kakshya::TextureCollectionSpec { .width = 2, .height = 2, .format = ImageFormat::RGBA8 });
        ASSERT_TRUE(collection.append(source));

        const auto after = texture_container_ramp(16, 141);
        collection.set_pixels(std::span<const uint8_t>(after), 0);

        EXPECT_TRUE(std::ranges::equal(collection.as_uint8(0), after));
        const auto image = collection.to_image(0);
        ASSERT_NE(image, nullptr);
        EXPECT_EQ(read_image(image, after.size()), after);
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, ClearZeroesALayerHeldOnlyOnTheGpu, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto pixels = texture_container_ramp(16, 51);
        const auto source = texture_container_loom().create_2d(2, 2, ImageFormat::RGBA8, pixels.data());
        ASSERT_NE(source, nullptr);

        Kakshya::TextureCollection collection(Kakshya::TextureCollectionSpec { .width = 2, .height = 2, .format = ImageFormat::RGBA8 });
        ASSERT_TRUE(collection.append(source));

        collection.clear();

        EXPECT_TRUE(std::ranges::all_of(collection.as_uint8(0), [](uint8_t v) { return v == 0; }));
        EXPECT_EQ(collection.get_processing_state(), ProcessingState::IDLE);
        const auto image = collection.to_image(0);
        ASSERT_NE(image, nullptr);
        EXPECT_EQ(read_image(image, pixels.size()), std::vector<uint8_t>(pixels.size(), 0));
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, HoldingKeepsTheImageWhereItIsUntilTheCpuReads, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const std::vector<uint8_t> pixels { 1, 2, 3, 4, 5, 6, 7, 8 };
        const auto image = texture_container_loom().create_2d(2, 1, ImageFormat::RGBA8, pixels.data());
        ASSERT_TRUE(image);

        const auto container = TextureContainer::holding(image);
        ASSERT_TRUE(container);
        EXPECT_EQ(container->get_width(), 2U);
        EXPECT_EQ(container->get_height(), 1U);
        EXPECT_EQ(container->get_format(), ImageFormat::RGBA8);
        EXPECT_EQ(container->get_layer_count(), 1U);
        EXPECT_TRUE(container->is_held(0));
        EXPECT_FALSE(container->is_held(1));
        EXPECT_EQ(container->to_image().get(), image.get());
        EXPECT_TRUE(container->is_held(0));

        const auto normalised = container->as_normalised_float(0);
        ASSERT_EQ(normalised.size(), pixels.size());
        EXPECT_NEAR(normalised[4], 5.0F / 255.0F, 1e-6F);
        EXPECT_FALSE(container->is_held(0));
        texture_container_loom().release_image(image);
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, HoldingAgainReusesTheContainerOnlyForItsOwnImage, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const std::vector<uint8_t> first { 10, 20, 30, 40 };
        const std::vector<uint8_t> second { 50, 60, 70, 80 };
        const auto image = texture_container_loom().create_2d(1, 1, ImageFormat::RGBA8, first.data());
        const auto other = texture_container_loom().create_2d(1, 1, ImageFormat::RGBA8, first.data());
        ASSERT_TRUE(image && other);

        const auto container = TextureContainer::holding(image);
        ASSERT_TRUE(container);
        ASSERT_NEAR(container->as_normalised_float(0)[0], 10.0F / 255.0F, 1e-6F);

        texture_container_loom().upload_data(image, second.data(), second.size());
        const auto again = TextureContainer::holding(image, container);
        EXPECT_EQ(again, container);
        EXPECT_TRUE(again->is_held(0));
        EXPECT_NEAR(again->as_normalised_float(0)[0], 50.0F / 255.0F, 1e-6F);

        const auto elsewhere = TextureContainer::holding(other, container);
        ASSERT_TRUE(elsewhere);
        EXPECT_NE(elsewhere, container);
        EXPECT_EQ(container->to_image().get(), image.get());
        EXPECT_EQ(elsewhere->to_image().get(), other.get());
        texture_container_loom().release_image(image);
        texture_container_loom().release_image(other);
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, AHoldingContainerReleasesOnlyItsOwnHold, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto image = texture_container_loom().create_2d(1, 1, ImageFormat::RGBA8, nullptr);
        ASSERT_TRUE(image);
        {
            const auto container = TextureContainer::holding(image);
            ASSERT_TRUE(container);
        }
        EXPECT_TRUE(image->is_initialized());

        const auto container = TextureContainer::holding(image);
        texture_container_loom().release_image(image);
        EXPECT_TRUE(image->is_initialized());
        EXPECT_EQ(container->to_image().get(), image.get());
    }

    MAYAFLUX_TEST_WITH(TEST_F, TextureContainerGpuTest, HoldingNothingGivesNothing, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        EXPECT_FALSE(TextureContainer::holding(nullptr));
        const auto layered = texture_container_loom().create_2d_array(2, 2, 2, ImageFormat::RGBA8, nullptr);
        ASSERT_TRUE(layered);
        EXPECT_FALSE(TextureContainer::holding(layered));
        texture_container_loom().release_image(layered);
    }

} // namespace
} // namespace MayaFlux::Test
