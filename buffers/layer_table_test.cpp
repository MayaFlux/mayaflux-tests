#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/dds_support.hpp"
#include "../support/layer_draw_support.hpp"
#include "../support/vulkan_test_support.hpp"

#include "MayaFlux/Buffers/Textures/LayerTable.hpp"
#include "MayaFlux/Buffers/VKBuffer.hpp"
#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/Kakshya/NDData/MeshAssemblyData.hpp"
#include "MayaFlux/Portal/Graphics/PrimitiveMill.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::LayerTable;
    using Portal::Graphics::ImageFormat;
    using Portal::Graphics::TextureLoom;

    using LayerImage = std::shared_ptr<Core::VKImage>;

    constexpr uint32_t k_none = 0xFFFFFFFFU;

    class LayerTableTest : public VulkanDeviceTest {
    protected:
        void SetUp() override
        {
            VulkanDeviceTest::SetUp();
            if (IsSkipped())
                return;
            auto borrowed = std::shared_ptr<Core::VulkanBackend>(&backend(), [](Core::VulkanBackend*) { });
            loom().shutdown();
            ASSERT_TRUE(loom().initialize(borrowed));
        }

        void TearDown() override
        {
            loom().shutdown();
            VulkanDeviceTest::TearDown();
        }

        static TextureLoom& loom() { return Portal::Graphics::get_texture_manager(); }

        /** An RGBA8 image filled with one colour. */
        static LayerImage solid(uint32_t extent, std::array<uint8_t, 4> color,
            ImageFormat format = ImageFormat::RGBA8)
        {
            std::vector<uint8_t> pixels;
            pixels.reserve(static_cast<size_t>(extent) * extent * 4);
            for (uint32_t i = 0; i < extent * extent; ++i) {
                pixels.insert(pixels.end(), color.begin(), color.end());
            }
            auto image = loom().create_2d(extent, extent, format, pixels.data());
            EXPECT_NE(image, nullptr);
            return image;
        }

        static std::vector<uint32_t> record_words(const std::shared_ptr<LayerTable>& table, size_t count)
        {
            std::vector<uint32_t> words(count);
            std::memcpy(words.data(), table->records().mapped_ptr, count * sizeof(uint32_t));
            return words;
        }
    };

    TEST_F(LayerTableTest, NoEntriesAreRefused)
    {
        EXPECT_EQ(LayerTable::create({}), nullptr);
    }

    TEST_F(LayerTableTest, EntriesWithDifferentCountsAreRefused)
    {
        const auto image = solid(2, { 1, 2, 3, 4 });

        EXPECT_EQ(LayerTable::create({ { { image }, {} }, { { image, image }, {} } }), nullptr);
        EXPECT_EQ(LayerTable::create({ { { image }, {} }, { { image }, { glm::vec4(1.0F) } } }), nullptr);
    }

    TEST_F(LayerTableTest, ImagesOfOneFormatShareAnArrayAndARepeatedImageTakesOneLayer)
    {
        const auto first = solid(2, { 10, 0, 0, 255 });
        const auto second = solid(2, { 20, 0, 0, 255 });

        const auto table = LayerTable::create({ { { first }, {} }, { { second }, {} }, { { first }, {} } });
        ASSERT_NE(table, nullptr);

        EXPECT_EQ(table->entry_count(), 3U);
        EXPECT_EQ(table->images_per_entry(), 1U);
        EXPECT_EQ(table->values_per_entry(), 0U);
        EXPECT_EQ(table->location(0, 0), (std::pair<uint32_t, uint32_t> { 0, 0 }));
        EXPECT_EQ(table->location(1, 0), (std::pair<uint32_t, uint32_t> { 0, 1 }));
        EXPECT_EQ(table->location(2, 0), (std::pair<uint32_t, uint32_t> { 0, 0 }));
        EXPECT_EQ(table->arrays()[0]->get_array_layers(), 2U);
    }

    TEST_F(LayerTableTest, EachSourceFormatGetsItsOwnArrayAndTheRestSharePlaceholder)
    {
        const auto plain = solid(2, { 1, 1, 1, 255 });
        const auto encoded = solid(2, { 2, 2, 2, 255 }, ImageFormat::RGBA8_SRGB);

        const auto table = LayerTable::create({ { { plain, encoded }, {} } });
        ASSERT_NE(table, nullptr);

        EXPECT_EQ(table->location(0, 0), (std::pair<uint32_t, uint32_t> { 0, 0 }));
        EXPECT_EQ(table->location(0, 1), (std::pair<uint32_t, uint32_t> { 1, 0 }));
        const auto& arrays = table->arrays();
        EXPECT_EQ(arrays[0]->get_format(), plain->get_format());
        EXPECT_EQ(arrays[1]->get_format(), encoded->get_format());
        ASSERT_NE(arrays[2], nullptr);
        for (uint32_t i = 3; i < LayerTable::k_arrays; ++i) {
            EXPECT_EQ(arrays[i], arrays[2]) << "array " << i;
        }
    }

    TEST_F(LayerTableTest, AnArrayOfOneImageStillHasTwoLayers)
    {
        const auto table = LayerTable::create({ { { solid(2, { 1, 2, 3, 255 }) }, {} } });
        ASSERT_NE(table, nullptr);

        for (const auto& array : table->arrays()) {
            ASSERT_NE(array, nullptr);
            EXPECT_GE(array->get_array_layers(), 2U);
        }
    }

    TEST_F(LayerTableTest, EachSizeGetsItsOwnArrayUnlessCappedTogether)
    {
        const auto small = solid(2, { 1, 0, 0, 255 });
        const auto large = solid(8, { 2, 0, 0, 255 });

        const auto whole = LayerTable::create({ { { small }, {} }, { { large }, {} } });
        ASSERT_NE(whole, nullptr);
        EXPECT_EQ(whole->arrays()[0]->get_width(), 2U);
        EXPECT_EQ(whole->arrays()[1]->get_width(), 8U);
        EXPECT_EQ(whole->location(1, 0), (std::pair<uint32_t, uint32_t> { 1, 0 }));

        const auto capped = LayerTable::create({ { { small }, {} }, { { large }, {} } }, 2);
        ASSERT_NE(capped, nullptr);
        EXPECT_EQ(capped->arrays()[0]->get_width(), 2U);
        EXPECT_EQ(capped->location(1, 0), (std::pair<uint32_t, uint32_t> { 0, 1 }));
    }

    TEST_F(LayerTableTest, MoreSizesThanArraysShareOneArrayAtTheLargest)
    {
        std::vector<LayerTable::Entry> entries;
        for (uint32_t extent = 1; extent <= LayerTable::k_arrays + 1; ++extent) {
            entries.push_back({ { solid(extent, { 1, 0, 0, 255 }) }, {} });
        }

        const auto table = LayerTable::create(entries);
        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->arrays()[0]->get_width(), LayerTable::k_arrays + 1);
        EXPECT_EQ(table->arrays()[0]->get_array_layers(), LayerTable::k_arrays + 1);
    }

    TEST_F(LayerTableTest, AnArrayHoldsAFullMipChain)
    {
        const auto table = LayerTable::create({ { { solid(8, { 9, 9, 9, 255 }) }, {} } });
        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->arrays()[0]->get_mip_levels(), 4U);
    }

    TEST_F(LayerTableTest, BlockCompressedSourcesAreCopiedWithTheirLevels)
    {
        if (!loom().supports_block_compression()) {
            GTEST_SKIP() << "the device samples no BC formats";
        }
        const auto file = bc1_file(8, 8, { 0xF800, 0xF800, 0xF800, 0xF800 });
        const auto source = loom().create_2d(8, 8, ImageFormat::BC1, file.data() + 128, 4);
        ASSERT_NE(source, nullptr);

        const auto table = LayerTable::create({ { { source }, {} } });
        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->arrays()[0]->get_format(), source->get_format());
        EXPECT_EQ(table->arrays()[0]->get_mip_levels(), 4U);

        const auto pixels = table->download_image(0, 0);
        ASSERT_TRUE(pixels.has_value());
        ASSERT_NE(pixels->as_uint8(), nullptr);
        EXPECT_EQ((*pixels->as_uint8())[0], 255U);
        EXPECT_EQ((*pixels->as_uint8())[1], 0U);
    }

    TEST_F(LayerTableTest, ABlockCompressedSourceOverTheCapIsDecompressed)
    {
        if (!loom().supports_block_compression()) {
            GTEST_SKIP() << "the device samples no BC formats";
        }
        const auto file = bc1_file(8, 8, { 0x07E0 });
        const auto source = loom().create_2d(8, 8, ImageFormat::BC1, file.data() + 128);
        ASSERT_NE(source, nullptr);

        const auto table = LayerTable::create({ { { source }, {} } }, 4);
        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->arrays()[0]->get_format(), vk::Format::eR8G8B8A8Unorm);
        EXPECT_EQ(table->arrays()[0]->get_width(), 4U);
    }

    TEST_F(LayerTableTest, EachLayerHoldsItsSourcePixels)
    {
        const auto first = solid(2, { 11, 12, 13, 14 });
        const auto second = solid(2, { 21, 22, 23, 24 });

        const auto table = LayerTable::create({ { { first }, {} }, { { second }, {} } });
        ASSERT_NE(table, nullptr);

        std::vector<uint8_t> bytes(2 * 2 * 4 * 2);
        loom().download_data(table->arrays()[0], bytes.data(), bytes.size());

        EXPECT_EQ(bytes[0], 11U);
        EXPECT_EQ(bytes[3], 14U);
        EXPECT_EQ(bytes[16], 21U);
        EXPECT_EQ(bytes[19], 24U);
    }

    TEST_F(LayerTableTest, AnEntrysImageIsCopiedOutWithItsLevelsInItsLinearFormat)
    {
        const auto source = solid(8, { 40, 50, 60, 255 }, ImageFormat::RGBA8_SRGB);
        const auto table = LayerTable::create({ { { source, nullptr }, {} } });
        ASSERT_NE(table, nullptr);

        const auto copy = table->copy_image(0, 0);

        ASSERT_NE(copy, nullptr);
        EXPECT_EQ(copy->get_format(), vk::Format::eR8G8B8A8Unorm);
        EXPECT_EQ(copy->get_mip_levels(), 4U);
        const auto pixels = loom().download_image(copy);
        ASSERT_TRUE(pixels.has_value());
        ASSERT_NE(pixels->as_uint8(), nullptr);
        EXPECT_EQ((*pixels->as_uint8())[0], 40U);
        EXPECT_EQ((*pixels->as_uint8())[2], 60U);
        EXPECT_EQ(table->copy_image(0, 1), nullptr);
        loom().release_image(copy);
    }

    TEST_F(LayerTableTest, AMissingImageOrAPositionPastTheEndHasNoLocation)
    {
        const auto table = LayerTable::create({ { { nullptr, solid(2, { 1, 0, 0, 255 }) }, {} } });
        ASSERT_NE(table, nullptr);

        EXPECT_FALSE(table->location(0, 0).has_value());
        EXPECT_TRUE(table->location(0, 1).has_value());
        EXPECT_FALSE(table->location(0, 2).has_value());
        EXPECT_FALSE(table->location(1, 0).has_value());
    }

    TEST_F(LayerTableTest, RecordsHoldTheHeaderThenEachEntrysReferencesAndValues)
    {
        const auto image = solid(2, { 1, 0, 0, 255 });
        const auto table = LayerTable::create({
            { { image, nullptr }, { glm::vec4(1.0F, 2.0F, 3.0F, 4.0F) } },
            { { nullptr, image }, { glm::vec4(5.0F, 6.0F, 7.0F, 8.0F) } },
        });
        ASSERT_NE(table, nullptr);

        const auto words = record_words(table, 20);

        EXPECT_EQ((std::vector<uint32_t> { words.begin(), words.begin() + 4 }), (std::vector<uint32_t> { 2, 2, 1, 2 }));
        EXPECT_EQ(words[4], 0U);
        EXPECT_EQ(words[5], k_none);
        EXPECT_EQ(std::bit_cast<float>(words[8]), 1.0F);
        EXPECT_EQ(std::bit_cast<float>(words[11]), 4.0F);
        EXPECT_EQ(words[12], k_none);
        EXPECT_EQ(words[13], 0U);
        EXPECT_EQ(std::bit_cast<float>(words[16]), 5.0F);
        EXPECT_EQ(std::bit_cast<float>(words[19]), 8.0F);
    }

    TEST_F(LayerTableTest, SettingValuesOverwritesOnlyTheLeadingOnesOfThatEntry)
    {
        const auto table = LayerTable::create({
            { {}, { glm::vec4(1.0F), glm::vec4(2.0F) } },
            { {}, { glm::vec4(3.0F), glm::vec4(4.0F) } },
        });
        ASSERT_NE(table, nullptr);

        const std::array<glm::vec4, 1> replacement { glm::vec4(9.0F) };
        EXPECT_TRUE(table->set_values(0, replacement));

        EXPECT_EQ(table->get_values(0), (std::vector<glm::vec4> { glm::vec4(9.0F), glm::vec4(2.0F) }));
        EXPECT_EQ(table->get_values(1), (std::vector<glm::vec4> { glm::vec4(3.0F), glm::vec4(4.0F) }));
    }

    TEST_F(LayerTableTest, ValuesPastAnEntryOrTheTableAreNotWritten)
    {
        const auto table = LayerTable::create({ { {}, { glm::vec4(1.0F) } } });
        ASSERT_NE(table, nullptr);

        const std::array<glm::vec4, 2> too_many { glm::vec4(9.0F), glm::vec4(9.0F) };
        const std::array<glm::vec4, 1> one { glm::vec4(9.0F) };

        EXPECT_FALSE(table->set_values(0, too_many));
        EXPECT_FALSE(table->set_values(1, one));
        EXPECT_TRUE(table->get_values(1).empty());
        EXPECT_EQ(table->get_values(0), (std::vector<glm::vec4> { glm::vec4(1.0F) }));
    }

    TEST_F(LayerTableTest, TheTableKeepsItsArraysAndNotItsSources)
    {
        const auto source = solid(2, { 1, 0, 0, 255 });
        const auto table = LayerTable::create({ { { source }, {} } });
        ASSERT_NE(table, nullptr);

        loom().release_image(source);

        EXPECT_FALSE(source->is_initialized());
        EXPECT_TRUE(table->arrays()[0]->is_initialized());
    }

    TEST_F(LayerTableTest, EndingTheTableReleasesItsArrays)
    {
        auto table = LayerTable::create({ { { solid(2, { 1, 0, 0, 255 }) }, {} } });
        ASSERT_NE(table, nullptr);
        const auto filled = table->arrays()[0];
        const auto placeholder = table->arrays()[1];

        table.reset();

        EXPECT_FALSE(filled->is_initialized());
        EXPECT_FALSE(placeholder->is_initialized());
    }

    TEST_F(LayerTableTest, ADepthImageOrAnArrayImageIsRefused)
    {
        const auto depth = loom().create_depth_buffer(2, 2);
        const auto layered = loom().create_2d_array(2, 2, 2, ImageFormat::RGBA8);
        ASSERT_NE(depth, nullptr);
        ASSERT_NE(layered, nullptr);

        EXPECT_EQ(LayerTable::create({ { { depth }, {} } }), nullptr);
        EXPECT_EQ(LayerTable::create({ { { layered }, {} } }), nullptr);
    }

    TEST_F(LayerTableTest, MoreFormatsThanArraysAreRefused)
    {
        constexpr std::array formats {
            ImageFormat::R8, ImageFormat::RG8, ImageFormat::RGBA8,
            ImageFormat::RGBA8_SRGB, ImageFormat::BGRA8, ImageFormat::R16F,
            ImageFormat::RG16F, ImageFormat::RGBA16F, ImageFormat::R32F
        };
        static_assert(formats.size() == LayerTable::k_arrays + 1);

        LayerTable::Entry entry;
        for (const auto format : formats) {
            entry.first.push_back(loom().create_2d(2, 2, format));
            ASSERT_NE(entry.first.back(), nullptr);
        }

        EXPECT_EQ(LayerTable::create({ entry }), nullptr);
    }

    TEST_F(LayerTableTest, DeclaringAddsTheArraysAndRecordsAddressAndKeepsOtherBindings)
    {
        const auto table = LayerTable::create({ { { solid(2, { 1, 0, 0, 255 }) }, {} } });
        ASSERT_NE(table, nullptr);
        Buffers::ShaderConfig config { "triangle.vert.spv" };
        config.bindings["other"] = Buffers::ShaderBinding(0, 1, vk::DescriptorType::eStorageBuffer);
        config.specialization_constants[2U] = 7U;

        table->declare_bindings(config);

        LayerDraw::expect_table_declared(config, *table);
        EXPECT_TRUE(config.bindings.contains("other"));
        EXPECT_EQ(config.bindings.size(), 4U + LayerTable::k_arrays);
        EXPECT_EQ(config.bindings.at("layerBackdrop").binding, LayerTable::k_backdrop_binding);
        EXPECT_EQ(config.bindings.at("extraUvs").binding, LayerTable::k_uv_stream_binding);
        EXPECT_EQ(config.bindings.at("millSources").binding, Portal::Graphics::PrimitiveMill::k_source_binding);
        EXPECT_EQ(config.specialization_constants.at(2U), 7U);
        EXPECT_EQ(config.specialization_constants.at(LayerTable::k_features_constant), 0U);
        EXPECT_EQ(config.specialization_constants.size(), 4U);
    }

    TEST_F(LayerTableTest, DeclaringASecondTableReplacesTheAddressOfTheFirst)
    {
        const auto first = LayerTable::create({ { { solid(2, { 1, 0, 0, 255 }) }, {} } });
        const auto second = LayerTable::create({ { { solid(2, { 2, 0, 0, 255 }) }, {} } });
        ASSERT_NE(first, nullptr);
        ASSERT_NE(second, nullptr);
        Buffers::ShaderConfig config { "triangle.vert.spv" };

        first->declare_bindings(config);
        second->declare_bindings(config);

        EXPECT_TRUE(LayerDraw::reads_records_of(config, *second));
        EXPECT_FALSE(LayerDraw::reads_records_of(config, *first));
    }

    TEST(LayerTableUvStreamTest, EveryFurtherSetOfEveryVertexIsHeldInDrawOrder)
    {
        std::vector<Kakshya::MeshVertex> first(2);
        first[0].uv = { 0.1F, 0.2F };
        first[1].uv = { 0.3F, 0.4F };
        std::vector<Kakshya::MeshVertex> second(1);
        second[0].uv = { 0.5F, 0.6F };
        Kakshya::MeshAssemblyVertexSets sets;
        sets.uvs = { { { 1.0F, 2.0F }, { 3.0F, 4.0F } }, { { 5.0F, 6.0F }, { 7.0F, 8.0F } }, { { 9.0F, 10.0F } } };
        const std::array<LayerTable::UvPart, 2> parts { { { first, &sets }, { second, nullptr } } };

        const auto stream = LayerTable::pack_extra_uvs(parts);

        ASSERT_EQ(stream.size(), 4U + 3U * 3U * 2U);
        EXPECT_EQ(stream[0], 3U);
        EXPECT_EQ(stream[1], 3U);
        std::vector<float> values;
        for (size_t i = 4; i < stream.size(); ++i) {
            values.push_back(std::bit_cast<float>(stream[i]));
        }
        EXPECT_EQ(values, (std::vector<float> {
                              1.0F, 2.0F, 5.0F, 6.0F, 0.1F, 0.2F,
                              3.0F, 4.0F, 7.0F, 8.0F, 0.3F, 0.4F,
                              0.5F, 0.6F, 0.5F, 0.6F, 0.5F, 0.6F }));
    }

    TEST(LayerTableUvStreamTest, GeometryWithoutFurtherSetsStillMakesAStream)
    {
        const std::vector<Kakshya::MeshVertex> vertices(3);
        const LayerTable::UvPart part { vertices, nullptr };

        const auto stream = LayerTable::pack_extra_uvs({ &part, 1 });

        ASSERT_EQ(stream.size(), 6U);
        EXPECT_EQ(stream[0], 0U);
        EXPECT_EQ(stream[1], 3U);
    }

} // namespace
} // namespace MayaFlux::Test
