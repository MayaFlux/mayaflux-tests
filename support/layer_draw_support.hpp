#pragma once

#include "gtest/gtest.h"

#include "vulkan_test_support.hpp"

#include "MayaFlux/Buffers/Root/RootGraphicsBuffer.hpp"
#include "MayaFlux/Buffers/Shaders/ShaderProcessor.hpp"
#include "MayaFlux/Buffers/Textures/LayerTable.hpp"
#include "MayaFlux/Core/Backends/Graphics/Vulkan/VKImage.hpp"
#include "MayaFlux/Kakshya/NDData/MeshAssemblyData.hpp"
#include "MayaFlux/Portal/Graphics/ImageTarget.hpp"
#include "MayaFlux/Portal/Graphics/PassMontage.hpp"
#include "MayaFlux/Portal/Graphics/RenderFlow.hpp"
#include "MayaFlux/Portal/Graphics/SamplerForge.hpp"
#include "MayaFlux/Portal/Graphics/TextureLoom.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/BufferService.hpp"

/** What the tests of buffers drawn from a LayerTable share. */
namespace MayaFlux::Test::LayerDraw {

inline constexpr uint32_t k_extent = 64;

inline Portal::Graphics::TextureLoom& loom() { return Portal::Graphics::get_texture_manager(); }

/** Bring up what sampling and drawing need beyond the shader foundry. */
inline void start_drawing(Core::VulkanBackend& backend)
{
    auto borrowed = std::shared_ptr<Core::VulkanBackend>(&backend, [](Core::VulkanBackend*) { });
    Portal::Graphics::get_pass_montage().shutdown();
    loom().shutdown();
    Portal::Graphics::SamplerForge::instance().shutdown();
    Portal::Graphics::get_render_flow().shutdown();
    ASSERT_TRUE(loom().initialize(borrowed));
    ASSERT_TRUE(Portal::Graphics::SamplerForge::instance().initialize(borrowed));
    ASSERT_TRUE(Portal::Graphics::get_render_flow().initialize());
    ASSERT_TRUE(Portal::Graphics::get_pass_montage().initialize());
}

inline void stop_drawing()
{
    Portal::Graphics::get_pass_montage().shutdown();
    Portal::Graphics::get_render_flow().shutdown();
    Portal::Graphics::SamplerForge::instance().shutdown();
    loom().shutdown();
}

/** A one texel RGBA8 image. */
inline std::shared_ptr<Core::VKImage> texel_image(std::array<uint8_t, 4> color)
{
    auto image = loom().create_2d(1, 1, Portal::Graphics::ImageFormat::RGBA8, color.data());
    EXPECT_NE(image, nullptr);
    return image;
}

/** Entry 0 red, entry 1 green, entry 2 without an image. */
inline std::shared_ptr<Buffers::LayerTable> red_green_none()
{
    return Buffers::LayerTable::create({
        { { texel_image({ 255, 0, 0, 255 }) }, {} },
        { { texel_image({ 0, 255, 0, 255 }) }, {} },
        { { nullptr }, {} },
    });
}

/** The values of an imported surface that states nothing, as make_layer_table lays them out. */
inline std::vector<glm::vec4> surface_values()
{
    std::vector<glm::vec4> values(49, glm::vec4(0.0F));
    values[0] = glm::vec4(1.0F);
    values[2] = { 0.0F, 1.0F, 0.0F, 0.0F };
    for (size_t position = 0; position < 19; ++position) {
        values[position < 6 ? 3 + 2 * position : 23 + 2 * (position - 6)] = { 1.0F, 0.0F, 0.0F, 1.0F };
    }
    values[15] = { 1.0F, 1.0F, 0.0F, 0.0F };
    values[16] = { 1.5F, 0.0F, 0.0F, 1.0F };
    values[17] = { 1.0F, 1.0F, 1.0F, 0.0F };
    values[18] = { 0.0F, 1.0F, 0.0F, 0.0F };
    values[20] = { 1.0F, 1.0F, 1.0F, 0.0F };
    values[21] = { 1.3F, 100.0F, 400.0F, 0.0F };
    return values;
}

/** The images of an imported surface, those given first and none after. */
inline std::vector<std::shared_ptr<Core::VKImage>> surface_images(
    std::vector<std::shared_ptr<Core::VKImage>> leading = {})
{
    leading.resize(19);
    return leading;
}

/**
 * One imported surface entry whose base colour image, red then green, is read
 * through a UV set. Vertices left at their default coordinate read red.
 */
inline std::shared_ptr<Buffers::LayerTable> red_green_through_set(uint32_t set)
{
    const std::array<uint8_t, 8> pixels { 255, 0, 0, 255, 0, 255, 0, 255 };
    auto image = loom().create_2d(2, 1, Portal::Graphics::ImageFormat::RGBA8, pixels.data());
    auto values = surface_values();
    values[4] = { 0.0F, 0.0F, 5.0F, set > 0 ? 4.0F : 0.0F };
    values[22] = { static_cast<float>(set), 0.0F, 0.0F, 0.0F };
    return Buffers::LayerTable::create({ { surface_images({ image }), values } });
}

/** Three further UV sets, of which only the third reads green. */
inline std::shared_ptr<const Kakshya::MeshAssemblyVertexSets> green_third_set(size_t vertices)
{
    auto sets = std::make_shared<Kakshya::MeshAssemblyVertexSets>();
    sets->uvs = {
        std::vector<glm::vec2>(vertices, { 0.25F, 0.5F }),
        std::vector<glm::vec2>(vertices, { 0.25F, 0.5F }),
        std::vector<glm::vec2>(vertices, { 0.75F, 0.5F }),
    };
    return sets;
}

inline std::shared_ptr<Portal::Graphics::ImageTarget> square_target()
{
    auto target = loom().create_image_target({ .width = k_extent, .height = k_extent, .depth = true });
    EXPECT_NE(target, nullptr);
    return target;
}

/** One graphics cycle of everything under a root, then its draws. */
inline std::vector<uint8_t> draw_cycle(
    const std::shared_ptr<Buffers::RootGraphicsBuffer>& root,
    const std::shared_ptr<Portal::Graphics::ImageTarget>& target)
{
    root->process_default();
    Buffers::PresentProcessor presenter;
    presenter.processing_function(root);

    std::vector<uint8_t> pixels(static_cast<size_t>(k_extent) * k_extent * 4);
    loom().download_data(target->image(), pixels.data(), pixels.size());
    return pixels;
}

inline std::array<uint8_t, 4> texel_at(const std::vector<uint8_t>& pixels, uint32_t x, uint32_t y)
{
    const size_t offset = (static_cast<size_t>(y) * k_extent + x) * 4;
    return { pixels[offset], pixels[offset + 1], pixels[offset + 2], pixels[offset + 3] };
}

/** The set 0 storage binding a buffer's draws carry at an index, or nullptr. */
inline const Portal::Graphics::DescriptorBindingInfo* draw_binding(
    const std::shared_ptr<Buffers::VKBuffer>& buffer, uint32_t binding)
{
    const auto& bindings = buffer->get_engine_context().ssbo_bindings;
    const auto found = std::ranges::find_if(bindings, [binding](const auto& held) {
        return held.set == 0 && held.binding == binding;
    });
    return found != bindings.end() ? &*found : nullptr;
}

/** The first word of what a draw binding points at. */
inline uint32_t first_word(Core::VulkanBackend& backend, const Portal::Graphics::DescriptorBindingInfo& binding)
{
    const auto service = Registry::BackendRegistry::instance().get_service<Registry::Service::BufferService>();
    RawVulkanBuffer destination(backend, sizeof(uint32_t), vk::BufferUsageFlagBits::eTransferDst, true);
    service->copy_buffer(
        static_cast<void*>(static_cast<VkBuffer>(binding.buffer_info.buffer)),
        static_cast<void*>(static_cast<VkBuffer>(destination.buffer())),
        sizeof(uint32_t), binding.buffer_info.offset, 0);
    uint32_t word {};
    std::memcpy(&word, destination.mapped(), sizeof(word));
    return word;
}

/** Whether a shader config reads the records of a table by their address. */
inline bool reads_records_of(const Buffers::ShaderConfig& config, const Buffers::LayerTable& table)
{
    const auto low = config.specialization_constants.find(Buffers::LayerTable::k_records_constant);
    const auto high = config.specialization_constants.find(Buffers::LayerTable::k_records_constant + 1);
    if (low == config.specialization_constants.end() || high == config.specialization_constants.end()) {
        return false;
    }
    const uint64_t address = (static_cast<uint64_t>(high->second) << 32U) | low->second;
    return address == table.records_address();
}

/** What a shader config declares for a table: its records address and its arrays. */
inline void expect_table_declared(const Buffers::ShaderConfig& config, const Buffers::LayerTable& table)
{
    using Buffers::LayerTable;

    EXPECT_NE(table.records_address(), 0U);
    EXPECT_TRUE(reads_records_of(config, table));
    for (uint32_t i = 0; i < LayerTable::k_arrays; ++i) {
        const auto name = "layerArray" + std::to_string(i);
        ASSERT_TRUE(config.bindings.contains(name)) << name;
        EXPECT_EQ(config.bindings.at(name).set, 0U) << name;
        EXPECT_EQ(config.bindings.at(name).binding, LayerTable::k_first_array_binding + i) << name;
        EXPECT_EQ(config.bindings.at(name).type, vk::DescriptorType::eCombinedImageSampler) << name;
    }
}

} // namespace MayaFlux::Test::LayerDraw
