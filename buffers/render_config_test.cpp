#include "../support/forma_rig.hpp"
#include "../support/live_commands.hpp"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Buffers/Geometry/ComputeMeshBuffer.hpp"
#include "MayaFlux/Buffers/Geometry/MeshBuffer.hpp"
#include "MayaFlux/Buffers/State/RelaxationGridBuffer.hpp"
#include "MayaFlux/Buffers/State/VolumeGridBuffer.hpp"
#include "MayaFlux/Buffers/Textures/TextureBuffer.hpp"
#include "MayaFlux/Kakshya/NDData/MeshData.hpp"
#include "MayaFlux/Portal/Forma/PickImage.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

class RenderConfigCarryTest : public FormaRigTest {
protected:
    Portal::Graphics::RenderConfig declared(Portal::Graphics::PrimitiveTopology topology) const
    {
        return { .target_window = window,
            .topology = topology,
            .depth_test = Portal::Graphics::CompareOp::LESS_OR_EQUAL,
            .depth_write = false,
            .view_pinned = true,
            .scissor = Kinesis::Scissor::from(Kinesis::AABB2D { .min = { -0.5F, -0.5F }, .max = { 0.5F, 0.5F } }),
            .draw_band = Portal::Graphics::DrawBand::FOREMOST,
            .draw_priority = 11 };
    }

    static void expect_carried(const std::shared_ptr<Buffers::VKBuffer>& buffer)
    {
        const auto config = buffer->get_render_config();
        EXPECT_EQ(config.depth_test, Portal::Graphics::CompareOp::LESS_OR_EQUAL);
        EXPECT_FALSE(config.depth_write);
        EXPECT_TRUE(config.view_pinned);
        EXPECT_EQ(config.draw_band, Portal::Graphics::DrawBand::FOREMOST);
        ASSERT_NE(buffer->get_render_processor(), nullptr);
        EXPECT_TRUE(buffer->get_render_processor()->view_pinned());
        EXPECT_EQ(config.draw_priority, 11);
        EXPECT_TRUE(config.scissor.has_value());
        EXPECT_EQ(buffer->get_render_processor()->get_scissor(), config.scissor);
    }

    static std::shared_ptr<Buffers::MeshBuffer> triangle()
    {
        const std::vector<glm::vec3> positions { { 0.F, 0.F, 0.F }, { 1.F, 0.F, 0.F }, { 0.F, 1.F, 0.F } };
        auto data = Kakshya::MeshData::from_positions(positions, std::vector<uint32_t> { 0, 1, 2 });
        return data ? std::make_shared<Buffers::MeshBuffer>(std::move(*data)) : nullptr;
    }
};

TEST_F(RenderConfigCarryTest, ATextureBufferKeepsTheDrawMembersItWasGiven)
{
    auto buffer = std::make_shared<Buffers::TextureBuffer>(4, 4, Portal::Graphics::ImageFormat::RGBA8);
    buffer_manager->add_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);

    buffer->setup_rendering(declared(Portal::Graphics::PrimitiveTopology::TRIANGLE_STRIP));

    expect_carried(buffer);
}

TEST_F(RenderConfigCarryTest, AMeshBufferKeepsTheDrawMembersItWasGiven)
{
    auto buffer = triangle();
    ASSERT_NE(buffer, nullptr);
    buffer_manager->add_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);

    buffer->setup_rendering(declared(Portal::Graphics::PrimitiveTopology::TRIANGLE_LIST));

    expect_carried(buffer);
}

TEST_F(RenderConfigCarryTest, AComputeMeshBufferKeepsTheDrawMembersItWasGiven)
{
    auto buffer = std::make_shared<Buffers::ComputeMeshBuffer>(Buffers::ComputeMeshBuffer::Config {
        .source = Kinesis::SpatialField { [](const glm::vec3& p) { return glm::length(p) - 0.5F; } } });
    buffer_manager->add_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);

    buffer->setup_rendering(declared(Portal::Graphics::PrimitiveTopology::POINT_LIST));

    expect_carried(buffer);
    const auto config = buffer->get_render_config();
    EXPECT_EQ(config.target_window, window);
    EXPECT_EQ(config.topology, Portal::Graphics::PrimitiveTopology::TRIANGLE_LIST) << "what it draws with, not what was asked for";
}

TEST_F(RenderConfigCarryTest, AVolumeGridBufferKeepsTheDrawMembersItWasGiven)
{
    auto buffer = std::make_shared<Buffers::VolumeGridBuffer>(
        Kinesis::Lattice3D { .resolution = glm::uvec3(4U) },
        std::vector<Buffers::VolumeGridBuffer::FieldDecl> { { .name = "density", .stride_bytes = sizeof(float) } },
        Buffers::VolumeGridBuffer::SurfaceConfig { .field_name = "density", .resolution = glm::uvec3(4U), .threshold = 0.5F });
    buffer_manager->add_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);

    buffer->setup_rendering(declared(Portal::Graphics::PrimitiveTopology::TRIANGLE_LIST));

    expect_carried(buffer);
    EXPECT_EQ(buffer->get_render_config().target_window, window);
}

TEST_F(RenderConfigCarryTest, ARelaxationGridBufferKeepsTheDrawMembersItWasGiven)
{
    auto buffer = std::make_shared<Buffers::RelaxationGridBuffer>(
        8U, 8U, sizeof(uint32_t), std::string("relax_conway_rule.comp"), std::string("relax_vertex_emit.comp"));
    buffer_manager->add_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);

    buffer->setup_rendering(declared(Portal::Graphics::PrimitiveTopology::TRIANGLE_LIST));

    expect_carried(buffer);
    const auto config = buffer->get_render_config();
    EXPECT_EQ(config.target_window, window);
    EXPECT_EQ(config.topology, Portal::Graphics::PrimitiveTopology::POINT_LIST);
}

TEST_F(RenderConfigCarryTest, LeftUnsaidTheMembersLeaveTheProcessorUnpinnedAndTheBandUnset)
{
    auto buffer = triangle();
    ASSERT_NE(buffer, nullptr);
    buffer_manager->add_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);

    buffer->setup_rendering({ .target_window = window });

    const auto config = buffer->get_render_config();
    EXPECT_FALSE(config.depth_test.has_value());
    EXPECT_FALSE(config.draw_band.has_value());
    EXPECT_FALSE(buffer->get_render_processor()->view_pinned());
}

TEST_F(RenderConfigCarryTest, ALaterConfigPushesOnlyWhatChangedToTheProcessor)
{
    auto buffer = triangle();
    ASSERT_NE(buffer, nullptr);
    buffer_manager->add_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);
    buffer->setup_rendering({ .target_window = window });
    const auto processor = buffer->get_render_processor();
    const auto own_scissor = Kinesis::Scissor::from(Kinesis::AABB2D { .min = { 0.F, 0.F }, .max = { 1.F, 1.F } });
    processor->set_scissor(own_scissor);

    auto config = buffer->get_render_config();
    config.view_pinned = true;
    buffer->set_render_config(config);

    EXPECT_TRUE(processor->view_pinned());
    EXPECT_EQ(processor->get_scissor(), own_scissor);

    config.scissor = Kinesis::Scissor::from(Kinesis::AABB2D { .min = { -1.F, -1.F }, .max = { 0.F, 0.F } });
    config.view_pinned = false;
    buffer->set_render_config(config);

    EXPECT_FALSE(processor->view_pinned());
    EXPECT_EQ(processor->get_scissor(), config.scissor);
}

TEST_F(RenderConfigCarryTest, PickImageRefusesABufferThatDoesNotRenderAndNeverHitsForIt)
{
    Portal::Forma::PickImage picking(64, 64);
    auto buffer = triangle();
    ASSERT_NE(buffer, nullptr);

    EXPECT_FALSE(picking.add(buffer));
    EXPECT_FALSE(picking.add(nullptr));

    const auto to_local = picking.to_local(
        buffer, [] { return Kinesis::ViewTransform {}; }, { .min = glm::vec2(-1.F), .max = glm::vec2(1.F) });
    EXPECT_FALSE(to_local({ 0.F, 0.F }).has_value());
}

TEST_F(RenderConfigCarryTest, PickImageTakesAnOccluderAndLetsItBecomePickable)
{
    Portal::Forma::PickImage picking(64, 64);
    auto buffer = triangle();
    ASSERT_NE(buffer, nullptr);
    EXPECT_FALSE(picking.occlude(buffer));
    EXPECT_FALSE(picking.occlude(nullptr));

    buffer_manager->add_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);
    buffer->setup_rendering({ .target_window = window });
    const auto view = [] { return Kinesis::ViewTransform {}; };
    const Kinesis::AABB2D bounds { .min = glm::vec2(-1.F), .max = glm::vec2(1.F) };

    EXPECT_TRUE(picking.occlude(buffer));
    EXPECT_TRUE(picking.occlude(buffer));
    EXPECT_FALSE(picking.to_local(buffer, view, bounds)({ 0.F, 0.F }).has_value());
    EXPECT_TRUE(picking.add(buffer));
    EXPECT_TRUE(picking.occlude(buffer));
    EXPECT_NO_THROW(picking.remove(buffer));
}

TEST_F(RenderConfigCarryTest, PickImageAskedOverAndOverKeepsAtMostTheCopyItWaitsFor)
{
    auto buffer = triangle();
    ASSERT_NE(buffer, nullptr);
    buffer_manager->add_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);
    buffer->setup_rendering({ .target_window = window });
    const auto view = [] { return Kinesis::ViewTransform {}; };
    const Kinesis::AABB2D bounds { .min = glm::vec2(-1.F), .max = glm::vec2(1.F) };
    const LiveCommands commands;

    {
        Portal::Forma::PickImage picking(64, 64);
        ASSERT_TRUE(picking.add(buffer));
        const auto to_local = picking.to_local(buffer, view, bounds);
        for (int i = 0; i < 40; ++i) {
            static_cast<void>(to_local({ 0.F, 0.F }));
            static_cast<void>(to_local({ 0.1F, 0.F }));
            Portal::Graphics::get_shader_foundry().wait_submitted();
        }
        EXPECT_LE(commands.count(), 1U);
        static_cast<void>(to_local({ 0.2F, 0.F }));
    }
    EXPECT_EQ(commands.count(), 0U) << "destroyed with a copy in flight";
}

}
