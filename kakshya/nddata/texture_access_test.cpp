#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Kakshya/NDData/ImageData.hpp"
#include "MayaFlux/Kakshya/NDData/Tensor.hpp"
#include "MayaFlux/Kakshya/NDData/TextureAccess.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::DataVariant;
    using Kakshya::GpuDataFormat;
    using Kakshya::TextureAccess;

    TEST(TextureAccessTest, DefaultAccessIsAnEmptyVec4Float)
    {
        const TextureAccess access;

        EXPECT_EQ(access.data_ptr, nullptr);
        EXPECT_EQ(access.byte_count, 0U);
        EXPECT_EQ(access.format, GpuDataFormat::VEC4_F32);
        EXPECT_EQ(access.bytes_per_texel(), 16U);
        EXPECT_FALSE(access.was_promoted());
    }

    struct TextureAccessFormatCase {
        GpuDataFormat format;
        uint32_t channels;
        size_t bytes;
    };

    class TextureAccessFormatTest : public ::testing::TestWithParam<TextureAccessFormatCase> { };

    TEST_P(TextureAccessFormatTest, ChannelCountMatchesTheFormat)
    {
        TextureAccess access;
        access.format = GetParam().format;

        EXPECT_EQ(access.channel_count(), GetParam().channels);
    }

    TEST_P(TextureAccessFormatTest, BytesPerTexelMatchesTheFormat)
    {
        TextureAccess access;
        access.format = GetParam().format;

        EXPECT_EQ(access.bytes_per_texel(), GetParam().bytes);
    }

    INSTANTIATE_TEST_SUITE_P(Formats, TextureAccessFormatTest,
        ::testing::Values(
            TextureAccessFormatCase { GpuDataFormat::UINT8, 1, 1 },
            TextureAccessFormatCase { GpuDataFormat::UINT16, 1, 2 },
            TextureAccessFormatCase { GpuDataFormat::UINT32, 1, 4 },
            TextureAccessFormatCase { GpuDataFormat::INT32, 1, 4 },
            TextureAccessFormatCase { GpuDataFormat::FLOAT32, 1, 4 },
            TextureAccessFormatCase { GpuDataFormat::FLOAT64, 1, 8 },
            TextureAccessFormatCase { GpuDataFormat::VEC2_F32, 2, 8 },
            TextureAccessFormatCase { GpuDataFormat::VEC2_F64, 2, 16 },
            TextureAccessFormatCase { GpuDataFormat::VEC3_F32, 3, 12 },
            TextureAccessFormatCase { GpuDataFormat::VEC3_F64, 3, 24 },
            TextureAccessFormatCase { GpuDataFormat::VEC4_F32, 4, 16 },
            TextureAccessFormatCase { GpuDataFormat::VEC4_F64, 4, 32 }));

    template <typename T>
    void expect_zero_copy(std::vector<T> source, GpuDataFormat format)
    {
        const DataVariant variant = std::move(source);
        const auto& stored = std::get<std::vector<T>>(variant);

        const auto access = Kakshya::as_texture_access(variant);

        ASSERT_TRUE(access.has_value());
        EXPECT_EQ(access->format, format);
        EXPECT_EQ(access->data_ptr, static_cast<const void*>(stored.data()));
        EXPECT_EQ(access->byte_count, stored.size() * sizeof(T));
        EXPECT_FALSE(access->was_promoted());
        EXPECT_EQ(access->byte_count, stored.size() * access->bytes_per_texel());
    }

    TEST(AsTextureAccessTest, BytesMapDirectly)
    {
        expect_zero_copy<uint8_t>({ 1, 2, 3, 4 }, GpuDataFormat::UINT8);
    }

    TEST(AsTextureAccessTest, HalfWordsMapDirectly)
    {
        expect_zero_copy<uint16_t>({ 1, 2, 3 }, GpuDataFormat::UINT16);
    }

    TEST(AsTextureAccessTest, WordsMapDirectly)
    {
        expect_zero_copy<uint32_t>({ 1, 2, 3 }, GpuDataFormat::UINT32);
    }

    TEST(AsTextureAccessTest, FloatsMapDirectly)
    {
        expect_zero_copy<float>({ 0.5F, 1.5F }, GpuDataFormat::FLOAT32);
    }

    TEST(AsTextureAccessTest, Vec2MapsDirectly)
    {
        expect_zero_copy<glm::vec2>({ { 1, 2 }, { 3, 4 } }, GpuDataFormat::VEC2_F32);
    }

    TEST(AsTextureAccessTest, Vec4MapsDirectly)
    {
        expect_zero_copy<glm::vec4>({ { 1, 2, 3, 4 } }, GpuDataFormat::VEC4_F32);
    }

    TEST(AsTextureAccessTest, ComplexFloatMapsToTwoChannelsWithoutCopying)
    {
        expect_zero_copy<std::complex<float>>({ { 1.0F, 2.0F }, { 3.0F, 4.0F } }, GpuDataFormat::VEC2_F32);
    }

    TEST(AsTextureAccessTest, ComplexFloatKeepsRealThenImaginaryTexels)
    {
        const DataVariant variant = std::vector<std::complex<float>> { { 1.0F, 2.0F } };

        const auto access = Kakshya::as_texture_access(variant);

        ASSERT_TRUE(access.has_value());
        float texel[2] {};
        std::memcpy(texel, access->data_ptr, sizeof(texel));
        EXPECT_FLOAT_EQ(texel[0], 1.0F);
        EXPECT_FLOAT_EQ(texel[1], 2.0F);
    }

    TEST(AsTextureAccessTest, DoublesAreNarrowedIntoAConversionBuffer)
    {
        const DataVariant variant = std::vector<double> { 0.5, -1.25, 3.0 };

        const auto access = Kakshya::as_texture_access(variant);

        ASSERT_TRUE(access.has_value());
        EXPECT_EQ(access->format, GpuDataFormat::FLOAT32);
        EXPECT_EQ(access->byte_count, 3U * sizeof(float));
        EXPECT_EQ(access->data_ptr, access->conversion_buffer.data());
        EXPECT_NE(access->data_ptr, static_cast<const void*>(std::get<std::vector<double>>(variant).data()));
        float texels[3] {};
        std::memcpy(texels, access->data_ptr, sizeof(texels));
        EXPECT_FLOAT_EQ(texels[0], 0.5F);
        EXPECT_FLOAT_EQ(texels[1], -1.25F);
        EXPECT_FLOAT_EQ(texels[2], 3.0F);
    }

    TEST(AsTextureAccessTest, Vec3IsPromotedToVec4WithZeroW)
    {
        const DataVariant variant = std::vector<glm::vec3> { { 1, 2, 3 }, { 4, 5, 6 } };

        const auto access = Kakshya::as_texture_access(variant);

        ASSERT_TRUE(access.has_value());
        EXPECT_EQ(access->format, GpuDataFormat::VEC4_F32);
        EXPECT_TRUE(access->was_promoted());
        EXPECT_EQ(access->byte_count, 2U * sizeof(glm::vec4));
        EXPECT_EQ(access->data_ptr, access->conversion_buffer.data());
        glm::vec4 texels[2] {};
        std::memcpy(texels, access->data_ptr, sizeof(texels));
        EXPECT_EQ(texels[0], glm::vec4(1, 2, 3, 0));
        EXPECT_EQ(texels[1], glm::vec4(4, 5, 6, 0));
    }

    TEST(AsTextureAccessTest, PromotedBufferIsOwnedByTheAccess)
    {
        std::optional<TextureAccess> access;
        {
            const DataVariant variant = std::vector<glm::vec3> { { 1, 2, 3 } };
            access = Kakshya::as_texture_access(variant);
        }

        ASSERT_TRUE(access.has_value());
        glm::vec4 texel {};
        std::memcpy(&texel, access->data_ptr, sizeof(texel));
        EXPECT_EQ(texel, glm::vec4(1, 2, 3, 0));
    }

    TEST(AsTextureAccessTest, MovingAnAccessKeepsItsBufferAlive)
    {
        const DataVariant variant = std::vector<double> { 2.0, 4.0 };
        auto first = Kakshya::as_texture_access(variant);
        ASSERT_TRUE(first.has_value());

        const TextureAccess moved = std::move(*first);

        float texels[2] {};
        std::memcpy(texels, moved.conversion_buffer.data(), sizeof(texels));
        EXPECT_FLOAT_EQ(texels[1], 4.0F);
        EXPECT_EQ(moved.byte_count, 2U * sizeof(float));
    }

    TEST(AsTextureAccessTest, DoublePrecisionComplexIsRejected)
    {
        const DataVariant variant = std::vector<std::complex<double>> { { 1.0, 2.0 } };

        EXPECT_FALSE(Kakshya::as_texture_access(variant).has_value());
    }

    TEST(AsTextureAccessTest, MatricesAreRejected)
    {
        const DataVariant variant = std::vector<glm::mat4> { glm::mat4(1.0F) };

        EXPECT_FALSE(Kakshya::as_texture_access(variant).has_value());
    }

    TEST(AsTextureAccessTest, EmptyVariantsAreRejected)
    {
        EXPECT_FALSE(Kakshya::as_texture_access(DataVariant { std::vector<uint8_t> {} }).has_value());
        EXPECT_FALSE(Kakshya::as_texture_access(DataVariant { std::vector<float> {} }).has_value());
        EXPECT_FALSE(Kakshya::as_texture_access(DataVariant { std::vector<double> {} }).has_value());
        EXPECT_FALSE(Kakshya::as_texture_access(DataVariant { std::vector<glm::vec3> {} }).has_value());
        EXPECT_FALSE(Kakshya::as_texture_access(DataVariant { std::vector<glm::vec4> {} }).has_value());
    }

    TEST(AsTextureAccessTest, EveryAcceptedFormatCarriesWholeTexels)
    {
        const std::vector<DataVariant> variants {
            std::vector<uint8_t>(8, 1),
            std::vector<uint16_t>(8, 1),
            std::vector<uint32_t>(8, 1),
            std::vector<float>(8, 1.0F),
            std::vector<double>(8, 1.0),
            std::vector<std::complex<float>>(8, { 1.0F, 1.0F }),
            std::vector<glm::vec2>(8, glm::vec2(1.0F)),
            std::vector<glm::vec3>(8, glm::vec3(1.0F)),
            std::vector<glm::vec4>(8, glm::vec4(1.0F)),
        };

        for (const auto& variant : variants) {
            const auto access = Kakshya::as_texture_access(variant);

            ASSERT_TRUE(access.has_value()) << variant.index();
            EXPECT_EQ(access->byte_count, 8U * access->bytes_per_texel()) << variant.index();
            EXPECT_NE(access->data_ptr, nullptr) << variant.index();
        }
    }

} // namespace

TEST(TextureAccessTest, PixelsOfAnImageAreATensorAndATensorIsTexelsWithoutACopy)
{
    using namespace Kakshya;
    const std::vector<uint8_t> bytes { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 };
    const auto image = ImageData::from_bytes(3, 2, 4, ImageFormat::RGBA8, bytes);
    ASSERT_TRUE(image);
    const auto tensor = as_tensor_access(*image);
    ASSERT_TRUE(tensor);
    EXPECT_EQ(tensor->spec().shape, (std::vector<uint64_t> { 2, 3, 4 }));
    EXPECT_EQ(tensor->spec().axes.back().role, DataDimension::Role::CHANNEL);
    EXPECT_EQ(static_cast<const void*>(tensor->element_data()), image->data());

    const auto texels = as_texture_access(*tensor);
    ASSERT_TRUE(texels);
    EXPECT_EQ(texels->data_ptr, image->data());
    EXPECT_EQ(texels->byte_count, bytes.size());
    EXPECT_EQ(texels->format, GpuDataFormat::UINT8);

    auto broken = *image;
    broken.height = 3;
    EXPECT_FALSE(as_tensor_access(broken));
    const auto half = ImageData::allocate(2, 2, 1, ImageFormat::R16F);
    ASSERT_TRUE(half);
    EXPECT_EQ(as_tensor_access(*half)->spec().dtype, TensorDType::float16());
}

TEST(TextureAccessTest, FloatTensorsAreFormattedByTheirChannelsAndPlanesAreRefused)
{
    using namespace Kakshya;
    std::vector<float> values(24);
    std::iota(values.begin(), values.end(), 0.0F);
    const auto access_of = [&](std::vector<uint64_t> shape) {
        const auto tensor = TensorData::from_values<float>(values, std::move(shape));
        const auto texels = as_texture_access(*tensor->access());
        return texels ? std::optional(std::tuple { texels->format, texels->byte_count, texels->was_promoted() }) : std::nullopt;
    };
    EXPECT_EQ(access_of({ 4, 6 }), (std::tuple { GpuDataFormat::FLOAT32, size_t { 96 }, false }));
    EXPECT_EQ(access_of({ 4, 3, 2 }), (std::tuple { GpuDataFormat::VEC2_F32, size_t { 96 }, false }));
    EXPECT_EQ(access_of({ 4, 2, 3 }), (std::tuple { GpuDataFormat::VEC4_F32, size_t { 128 }, true }));
    EXPECT_EQ(access_of({ 3, 2, 4 }), (std::tuple { GpuDataFormat::VEC4_F32, size_t { 96 }, false }));
    EXPECT_FALSE(access_of({ 2, 2, 6 }));
    EXPECT_FALSE(access_of({ 24 }));

    const auto tensor = TensorData::from_values<float>(values, { 4, 2, 3 });
    const auto promoted = as_texture_access(*tensor->access());
    const auto* texel = static_cast<const float*>(promoted->data_ptr) + 4;
    EXPECT_EQ((std::array { texel[0], texel[1], texel[2], texel[3] }), (std::array { 3.0F, 4.0F, 5.0F, 0.0F }));
}

} // namespace MayaFlux::Test
