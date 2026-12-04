#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/frame_scheduler.hpp"
#include "../../support/vulkan_test_support.hpp"

#include "MayaFlux/Core/GlobalInputConfig.hpp"
#include "MayaFlux/Portal/Forma/ControlSource.hpp"
#include "MayaFlux/Portal/Forma/Mirrored.hpp"
#include "MayaFlux/Transitive/Facet/Accessor.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/BufferProcessingChain.hpp"
#include "MayaFlux/Buffers/Forma/FormaBuffer.hpp"
#include "MayaFlux/Buffers/Staging/AudioWriteProcessor.hpp"
#include "MayaFlux/Buffers/Staging/DataWriteProcessor.hpp"
#include "MayaFlux/Nodes/Conduit/Constant.hpp"
#include "MayaFlux/Portal/Forma/Bridge.hpp"
#include "MayaFlux/Portal/Forma/Layer.hpp"
#include "MayaFlux/Portal/Graphics/ShaderFoundry.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/BufferService.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
using Kinesis::AABB2D;
using Portal::Graphics::PrimitiveTopology;

namespace {

    struct BridgeRig {
        FrameScheduler frames;
        std::shared_ptr<Buffers::BufferManager> buffers = std::make_shared<Buffers::BufferManager>();
        Forma::Bridge bridge { frames.scheduler, buffers };
        std::shared_ptr<Forma::Layer> layer = std::make_shared<Forma::Layer>();

        [[nodiscard]] Forma::ElementRef ref(uint32_t id) const { return { layer, id }; }

        template <typename T>
        std::shared_ptr<Forma::MappedState<T>> add(uint32_t id, T initial = {}, std::function<float(T)> project = {})
        {
            auto state = std::make_shared<Forma::MappedState<T>>();
            state->write(std::move(initial));
            bridge.register_element<T>(ref(id), state, std::shared_ptr<Buffers::FormaBuffer> {}, std::move(project));
            return state;
        }
    };

    Forma::GeometryFn<float> sliding_geometry(std::shared_ptr<int> calls)
    {
        return [calls = std::move(calls)](float value, std::vector<uint8_t>& bytes, Forma::Element& element) {
            ++*calls;
            bytes.assign(16, 0);
            element.bounds_hint = AABB2D { .min = { value - 0.1F, -0.1F }, .max = { value + 0.1F, 0.1F } };
        };
    }

    Forma::Mapped<float> add_slider(BridgeRig& rig, Forma::Layer& layer, std::shared_ptr<int> calls, float initial)
    {
        auto buffer = std::make_shared<Buffers::FormaBuffer>(256, PrimitiveTopology::TRIANGLE_STRIP);
        auto mapped = Forma::make_mapped<float>(initial, sliding_geometry(std::move(calls)), std::move(buffer));
        mapped.element.id = layer.add(mapped.element);
        rig.bridge.register_element(layer, mapped);
        return mapped;
    }

}

class FormaBridgeTest : public ::testing::Test {
protected:
    BridgeRig rig;
    Forma::Layer& layer { *rig.layer };
};

// =============================================================================
// Inbound
// =============================================================================

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, BindingACallableWritesIntoTheStateEveryFrame, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<float>(1, 0.F);
    float source = 0.25F;
    rig.bridge.bind(rig.ref(1), std::function<float()>([&] { return source; }));

    rig.frames.tick();
    EXPECT_FLOAT_EQ(state->value, 0.25F);

    source = 0.5F;
    rig.frames.tick();
    EXPECT_FLOAT_EQ(state->value, 0.5F);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, BindingAnIntegerStateCastsTheFloat, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<int>(2, 0);
    rig.bridge.bind(rig.ref(2), std::function<float()>([] { return 3.7F; }));

    rig.frames.tick();

    EXPECT_EQ(state->value, 3);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, BindingANodeReadsItsLastOutputAndAppliesTheProjection, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto plain = rig.add<float>(3, 0.F);
    auto projected = rig.add<float>(4, 0.F);
    auto node = std::make_shared<Nodes::Constant>(2.0);
    node->process_sample(0.0);

    rig.bridge.bind(rig.ref(3), node);
    rig.bridge.bind(rig.ref(4), node, [](double value) { return static_cast<float>(value * 2.0); });
    rig.frames.tick();

    EXPECT_FLOAT_EQ(plain->value, 2.0F);
    EXPECT_FLOAT_EQ(projected->value, 4.0F);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, ABindingReplacesTheElementsPreviousInboundBinding, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<float>(5, 0.F);
    int first_calls = 0;
    rig.bridge.bind(rig.ref(5), std::function<float()>([&] {
        ++first_calls;
        return 1.F;
    }));
    rig.frames.tick();
    ASSERT_EQ(first_calls, 1);

    rig.bridge.bind(rig.ref(5), std::function<float()>([] { return 2.F; }));
    rig.frames.tick(3);

    EXPECT_EQ(first_calls, 1);
    EXPECT_FLOAT_EQ(state->value, 2.F);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, UnbindStopsTheInboundBinding, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<float>(6, 0.F);
    int calls = 0;
    rig.bridge.bind(rig.ref(6), std::function<float()>([&] {
        ++calls;
        return 1.F;
    }));
    rig.frames.tick();
    ASSERT_EQ(calls, 1);

    rig.bridge.unbind(rig.ref(6));
    rig.frames.tick(3);

    EXPECT_EQ(calls, 1);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, UnknownIdsAreIgnoredAcrossBindAndUnbind, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    int calls = 0;

    rig.bridge.bind(rig.ref(99), std::function<float()>([&] {
        ++calls;
        return 1.F;
    }));
    rig.bridge.unbind(rig.ref(99));
    rig.frames.tick(2);

    EXPECT_EQ(calls, 0);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AStateWithNoFloatConversionIgnoresInboundWrites, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<std::string>(7, "keep");
    rig.bridge.bind(rig.ref(7), std::function<float()>([] { return 1.F; }));

    rig.frames.tick(2);

    EXPECT_EQ(state->value, "keep");
}

// =============================================================================
// Presentation sync
// =============================================================================

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, LayerSyncFollowsTheGeometryHitRegionEveryFrame, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto calls = std::make_shared<int>(0);
    auto mapped = add_slider(rig, layer, calls, 0.F);

    rig.frames.tick(2);
    EXPECT_EQ(layer.hit_test({ 0.F, 0.F }), mapped.element.id);
    EXPECT_FALSE(layer.hit_test({ 0.8F, 0.F }).has_value());

    mapped.state->write(0.8F);
    rig.frames.tick(2);

    EXPECT_EQ(layer.hit_test({ 0.8F, 0.F }), mapped.element.id);
    EXPECT_FALSE(layer.hit_test({ 0.F, 0.F }).has_value());
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, UnbindStopsThePresentationSync, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto calls = std::make_shared<int>(0);
    auto mapped = add_slider(rig, layer, calls, 0.F);
    rig.frames.tick(2);
    ASSERT_EQ(*calls, 1);

    rig.bridge.unbind(rig.ref(mapped.element.id));
    mapped.state->write(0.5F);
    rig.frames.tick(3);

    EXPECT_EQ(*calls, 1);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, StopSyncCancelsEveryTaskOwnedByTheLayer, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto calls = std::make_shared<int>(0);
    auto mapped = add_slider(rig, layer, calls, 0.F);
    auto aggregate_state = std::make_shared<Forma::MappedState<float>>();
    int sink_calls = 0;
    rig.bridge.write(layer, { aggregate_state }, [&](std::span<const float>) { ++sink_calls; });
    rig.frames.tick(2);
    ASSERT_EQ(*calls, 1);
    ASSERT_GT(sink_calls, 0);
    const int sink_before = sink_calls;

    rig.bridge.stop_sync(layer);
    mapped.state->write(0.5F);
    rig.frames.tick(3);

    EXPECT_EQ(*calls, 1);
    EXPECT_EQ(sink_calls, sink_before);

    rig.bridge.stop_sync(layer);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, StopSyncLeavesOtherLayersRunning, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto other = std::make_shared<Forma::Layer>();
    auto first_calls = std::make_shared<int>(0);
    auto second_calls = std::make_shared<int>(0);
    auto first = add_slider(rig, layer, first_calls, 0.F);
    auto second = add_slider(rig, *other, second_calls, 0.F);
    rig.frames.tick(2);

    rig.bridge.stop_sync(layer);
    first.state->write(0.5F);
    second.state->write(0.5F);
    rig.frames.tick(2);

    EXPECT_EQ(*first_calls, 1);
    EXPECT_EQ(*second_calls, 2);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, OneTaskRunsEverySyncOfALayerInOrder, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    std::vector<uint32_t> order;
    for (const uint32_t id : { 1U, 2U, 3U })
        rig.bridge.spawn_sync(layer, id, [&order, id] { order.push_back(id); });
    rig.frames.tick(3);
    const size_t one_layer = rig.frames.scheduler->get_task_names().size();
    rig.bridge.spawn_sync(layer, 4U, [] { });
    rig.frames.tick(3);

    EXPECT_EQ(rig.frames.scheduler->get_task_names().size(), one_layer);
    ASSERT_GE(order.size(), 3U);
    EXPECT_EQ(std::vector<uint32_t>(order.begin(), order.begin() + 3), (std::vector<uint32_t> { 1U, 2U, 3U }));
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, ASyncMayUnbindItselfAndALaterOne, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    int first = 0;
    int second = 0;
    int third = 0;
    rig.bridge.spawn_sync(layer, 1U, [&] {
        ++first;
        rig.bridge.unbind(rig.ref(2U));
        rig.bridge.unbind(rig.ref(1U));
    });
    rig.bridge.spawn_sync(layer, 2U, [&] { ++second; });
    rig.bridge.spawn_sync(layer, 3U, [&] { ++third; });

    rig.frames.tick(3);

    EXPECT_EQ(first, 1);
    EXPECT_EQ(second, 0);
    EXPECT_GE(third, 2);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, ASyncMayAddAnotherWhichStartsTheNextFrame, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    int passes = 0;
    int first_added_pass = 0;
    rig.bridge.spawn_sync(layer, 1U, [&] {
        if (++passes > 1)
            return;
        rig.bridge.spawn_sync(layer, 2U, [&] {
            if (first_added_pass == 0)
                first_added_pass = passes;
        });
    });

    rig.frames.tick(4);

    EXPECT_EQ(first_added_pass, 2);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, ASyncMayStopItsLayer, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    int first = 0;
    int second = 0;
    rig.bridge.spawn_sync(layer, 1U, [&] {
        ++first;
        rig.bridge.stop_sync(layer);
    });
    rig.bridge.spawn_sync(layer, 2U, [&] { ++second; });

    rig.frames.tick(3);

    EXPECT_EQ(first, 1);
    EXPECT_EQ(second, 0);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, StopSyncOnALayerWithNoTasksIsHarmless, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    Forma::Layer untouched;

    EXPECT_NO_THROW(rig.bridge.stop_sync(untouched));
}

// =============================================================================
// Outbound routes
// =============================================================================

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, ASinkReceivesTheScalarValueAsOneElement, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<float>(10, 0.5F);
    std::vector<float> received;
    rig.bridge.write(rig.ref(10), std::function<void(std::span<const float>)>([&](std::span<const float> values) {
        received.assign(values.begin(), values.end());
    }));

    rig.frames.tick();

    EXPECT_EQ(received, std::vector<float> { 0.5F });
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, ASinkReceivesTheWholeVectorOfAVectorState, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto floats = rig.add<std::vector<float>>(11, std::vector<float> { 1.F, 2.F, 3.F });
    auto doubles = rig.add<std::vector<double>>(12, std::vector<double> { 4.0, 5.0 });
    std::vector<float> from_floats;
    std::vector<float> from_doubles;
    rig.bridge.write(rig.ref(11), std::function<void(std::span<const float>)>([&](std::span<const float> values) {
        from_floats.assign(values.begin(), values.end());
    }));
    rig.bridge.write(rig.ref(12), std::function<void(std::span<const float>)>([&](std::span<const float> values) {
        from_doubles.assign(values.begin(), values.end());
    }));

    rig.frames.tick();

    EXPECT_EQ(from_floats, (std::vector<float> { 1.F, 2.F, 3.F }));
    EXPECT_EQ(from_doubles, (std::vector<float> { 4.F, 5.F }));
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, ASinkReceivesTheComponentsOfAGlmVectorState, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto position = rig.add<glm::vec2>(30, glm::vec2(0.25F, 0.75F));
    auto colour = rig.add<glm::vec3>(31, glm::vec3(0.1F, 0.2F, 0.3F));
    std::vector<float> from_position;
    std::vector<float> from_colour;
    rig.bridge.write(rig.ref(30), std::function<void(std::span<const float>)>([&](std::span<const float> values) {
        from_position.assign(values.begin(), values.end());
    }));
    rig.bridge.write(rig.ref(31), std::function<void(std::span<const float>)>([&](std::span<const float> values) {
        from_colour.assign(values.begin(), values.end());
    }));

    rig.frames.tick();

    EXPECT_EQ(from_position, (std::vector<float> { 0.25F, 0.75F }));
    EXPECT_EQ(from_colour, (std::vector<float> { 0.1F, 0.2F, 0.3F }));
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AConstantNodeFollowsTheStateEveryFrame, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<float>(13, 0.75F);
    auto node = std::make_shared<Nodes::Constant>(0.0);
    rig.bridge.write(rig.ref(13), node);

    rig.frames.tick();
    EXPECT_DOUBLE_EQ(node->get_constant(), 0.75);

    state->write(-0.5F);
    rig.frames.tick();
    EXPECT_DOUBLE_EQ(node->get_constant(), -0.5);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, UnbindStopsOutboundSinksAndConstants, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<float>(14, 1.F);
    auto node = std::make_shared<Nodes::Constant>(0.0);
    int sink_calls = 0;
    rig.bridge.write(rig.ref(14), node);
    rig.bridge.write(rig.ref(14), std::function<void(std::span<const float>)>([&](std::span<const float>) { ++sink_calls; }));
    rig.frames.tick();
    ASSERT_EQ(sink_calls, 1);

    rig.bridge.unbind(rig.ref(14));
    state->write(9.F);
    rig.frames.tick(3);

    EXPECT_EQ(sink_calls, 1);
    EXPECT_DOUBLE_EQ(node->get_constant(), 1.0);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AggregateRoutesSampleStatesInTheOrderGiven, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto a = std::make_shared<Forma::MappedState<float>>();
    auto b = std::make_shared<Forma::MappedState<float>>();
    auto c = std::make_shared<Forma::MappedState<float>>();
    a->write(1.F);
    b->write(2.F);
    c->write(3.F);
    std::vector<float> received;
    rig.bridge.write(layer, { c, a, b }, [&](std::span<const float> values) {
        received.assign(values.begin(), values.end());
    });

    rig.frames.tick();

    EXPECT_EQ(received, (std::vector<float> { 3.F, 1.F, 2.F }));
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AnAggregateRouteSurvivesUnbindingAnElement, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<float>(15, 1.F);
    int sink_calls = 0;
    rig.bridge.write(layer, { state }, [&](std::span<const float>) { ++sink_calls; });
    rig.frames.tick();
    ASSERT_EQ(sink_calls, 1);

    rig.bridge.unbind(rig.ref(15));
    rig.frames.tick(2);

    EXPECT_EQ(sink_calls, 3);
}

namespace {
    struct RecordingTarget {
        std::vector<std::vector<float>> received;

        void set_data(Kakshya::DataVariant data)
        {
            if (const auto* values = std::get_if<std::vector<float>>(&data))
                received.push_back(*values);
        }
    };
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AnAssembledAggregateDeliversTheAuthoredDataVariant, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto a = std::make_shared<Forma::MappedState<float>>();
    auto b = std::make_shared<Forma::MappedState<float>>();
    a->write(1.F);
    b->write(2.F);
    auto target = std::make_shared<RecordingTarget>();

    rig.bridge.write<float>(layer, { a, b },
        [](std::span<const float> values) {
            std::vector<float> doubled;
            for (float v : values)
                doubled.push_back(v * 2.F);
            return Kakshya::DataVariant { std::move(doubled) };
        },
        target);
    rig.frames.tick();

    ASSERT_EQ(target->received.size(), 1U);
    EXPECT_EQ(target->received.front(), (std::vector<float> { 2.F, 4.F }));

    rig.bridge.stop_sync(layer);
    rig.frames.tick(2);
    EXPECT_EQ(target->received.size(), 1U);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, ABindingHandleForwardsEveryOperationToItsElement, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<float>(16, 0.F);
    std::vector<float> received;

    auto handle = rig.bridge.at(state);
    EXPECT_EQ(handle.id(), 16U);

    handle.bind(std::function<float()>([] { return 0.5F; }))
        .write(std::function<void(std::span<const float>)>([&](std::span<const float> values) {
            received.assign(values.begin(), values.end());
        }));
    rig.frames.tick(2);

    EXPECT_FLOAT_EQ(state->value, 0.5F);
    EXPECT_EQ(received, std::vector<float> { 0.5F });

    handle.unbind();
    received.clear();
    rig.frames.tick(2);
    EXPECT_TRUE(received.empty());
}

// =============================================================================
// Shader writes (device)
// =============================================================================

class FormaBridgeDeviceTest : public VulkanDeviceTest {
protected:
    static void SetUpTestSuite()
    {
        VulkanDeviceTest::SetUpTestSuite();
        if (!vulkan_unavailable_reason().empty())
            return;

        auto borrowed = std::shared_ptr<Core::VulkanBackend>(&backend(), [](Core::VulkanBackend*) {});
        Portal::Graphics::get_shader_foundry().shutdown();
        s_foundry_ready = Portal::Graphics::get_shader_foundry().initialize(borrowed);
    }

    static void TearDownTestSuite()
    {
        if (s_foundry_ready)
            Portal::Graphics::get_shader_foundry().shutdown();
        s_foundry_ready = false;
        VulkanDeviceTest::TearDownTestSuite();
    }

    void SetUp() override
    {
        VulkanDeviceTest::SetUp();
        if (IsSkipped())
            return;
        ASSERT_TRUE(s_foundry_ready);
    }

    void TearDown() override
    {
        auto* service = Registry::BackendRegistry::instance()
                            .get_service<Registry::Service::BufferService>();
        for (auto& buffer : created) {
            rig.buffers->remove_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);
            buffer->set_default_processor(nullptr);
            if (service && buffer->is_initialized())
                service->destroy_buffer(buffer);
        }
        created.clear();
    }

    std::shared_ptr<Buffers::FormaBuffer> make_buffer()
    {
        auto buffer = std::make_shared<Buffers::FormaBuffer>(256, PrimitiveTopology::POINT_LIST);
        rig.buffers->add_buffer(buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);
        created.push_back(buffer);
        return buffer;
    }

    static void tick(const std::shared_ptr<Buffers::FormaBuffer>& buffer)
    {
        buffer->get_processing_chain()->process(buffer);
    }

    static std::optional<float> staged_push(const std::shared_ptr<Buffers::FormaBuffer>& buffer, uint32_t offset)
    {
        for (const auto& entry : buffer->get_pipeline_context().push_constant_bindings) {
            if (entry.offset == offset && entry.data.size() == sizeof(float)) {
                float value {};
                std::memcpy(&value, entry.data.data(), sizeof(value));
                return value;
            }
        }
        return std::nullopt;
    }

    template <typename T>
    static std::optional<T> staged_as(const std::shared_ptr<Buffers::FormaBuffer>& buffer, uint32_t offset)
    {
        for (const auto& entry : buffer->get_pipeline_context().push_constant_bindings) {
            if (entry.offset == offset && entry.data.size() == sizeof(T)) {
                T value {};
                std::memcpy(&value, entry.data.data(), sizeof(value));
                return value;
            }
        }
        return std::nullopt;
    }

    BridgeRig rig;
    std::vector<std::shared_ptr<Buffers::FormaBuffer>> created;

private:
    static inline bool s_foundry_ready {};
};

TEST_F(FormaBridgeDeviceTest, APushConstantWriteStagesTheElementValueEveryTick)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(20, 0.5F);
    rig.bridge.write(rig.ref(20), buffer, "point.vert.spv", 8);

    tick(buffer);
    EXPECT_EQ(staged_push(buffer, 8), 0.5F);

    state->write(0.25F);
    tick(buffer);
    EXPECT_EQ(staged_push(buffer, 8), 0.25F);
}

TEST_F(FormaBridgeDeviceTest, SeveralWritesOfOneElementShareOneBindingsProcessor)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(21, 0.75F);
    rig.bridge.write(rig.ref(21), buffer, "point.vert.spv", 8);
    rig.bridge.write(rig.ref(21), buffer, "point.vert.spv", 16);

    tick(buffer);

    EXPECT_EQ(staged_push(buffer, 8), 0.75F);
    EXPECT_EQ(staged_push(buffer, 16), 0.75F);
}

TEST_F(FormaBridgeDeviceTest, ADescriptorWriteStagesItsSlotOnTheTargetBuffer)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(22, 0.5F);
    rig.bridge.write(rig.ref(22), buffer, "point.vert.spv", "gain", 2, 1);

    tick(buffer);

    const auto& entries = buffer->get_pipeline_context().descriptor_buffer_bindings;
    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entries.front().set, 1U);
    EXPECT_EQ(entries.front().binding, 2U);
    EXPECT_EQ(entries.front().type, vk::DescriptorType::eUniformBuffer);
}

TEST_F(FormaBridgeDeviceTest, AShaderWriteForAnUnknownIdStagesNothing)
{
    auto buffer = make_buffer();

    rig.bridge.write(rig.ref(77), buffer, "point.vert.spv", 0);
    tick(buffer);

    EXPECT_TRUE(buffer->get_pipeline_context().push_constant_bindings.empty());
}

TEST_F(FormaBridgeDeviceTest, ASecondTargetBufferIsNeverAttached)
{
    auto first = make_buffer();
    auto second = make_buffer();
    auto state = rig.add<float>(23, 0.5F);
    rig.bridge.write(rig.ref(23), first, "point.vert.spv", 8);
    rig.bridge.write(rig.ref(23), second, "point.vert.spv", 16);

    tick(first);
    tick(second);

    EXPECT_EQ(staged_push(first, 8), 0.5F);
    EXPECT_EQ(staged_push(first, 16), 0.5F);
    EXPECT_TRUE(second->get_pipeline_context().push_constant_bindings.empty());
}

TEST_F(FormaBridgeDeviceTest, AFormatWriteStagesTheConvertedValueEveryTick)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(40, 3.9F);
    rig.bridge.write(rig.ref(40), buffer, "point.vert.spv", 8, Kakshya::GpuDataFormat::UINT32);

    tick(buffer);
    EXPECT_EQ(staged_as<uint32_t>(buffer, 8), 3U);

    state->write(5.2F);
    tick(buffer);
    EXPECT_EQ(staged_as<uint32_t>(buffer, 8), 5U);
}

TEST_F(FormaBridgeDeviceTest, AFormatWriteKeepsTheFormatsWidth)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(41, 2.5F);
    rig.bridge.write(rig.ref(41), buffer, "point.vert.spv", 8, Kakshya::GpuDataFormat::FLOAT64);

    tick(buffer);

    EXPECT_EQ(staged_as<double>(buffer, 8), 2.5);
    EXPECT_FALSE(staged_as<float>(buffer, 8).has_value());
}

TEST_F(FormaBridgeDeviceTest, AFormatWriteSaturatesIntegerFormats)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(42, -1.0F);
    rig.bridge.write(rig.ref(42), buffer, "point.vert.spv", 8, Kakshya::GpuDataFormat::UINT16);

    tick(buffer);
    EXPECT_EQ(staged_as<uint16_t>(buffer, 8), 0U);

    state->write(100000.0F);
    tick(buffer);
    EXPECT_EQ(staged_as<uint16_t>(buffer, 8), 65535U);
}

TEST_F(FormaBridgeDeviceTest, AMappedStateFormatWriteFollowsTheState)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(43, 7.0F);
    rig.bridge.write(state, buffer, "point.vert.spv", 12, Kakshya::GpuDataFormat::INT32);

    tick(buffer);

    EXPECT_EQ(staged_as<int32_t>(buffer, 12), 7);
}

TEST_F(FormaBridgeDeviceTest, ABindingHandleForwardsAFormatWrite)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(44, 9.0F);
    rig.bridge.at(rig.ref(44)).write(buffer, "point.vert.spv", 8, Kakshya::GpuDataFormat::UINT32);

    tick(buffer);

    EXPECT_EQ(staged_as<uint32_t>(buffer, 8), 9U);
}

TEST_F(FormaBridgeDeviceTest, FormatAndWidthWritesOfOneElementShareOneBindingsProcessor)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(45, 1.5F);
    rig.bridge.write(rig.ref(45), buffer, "point.vert.spv", 8);
    rig.bridge.write(rig.ref(45), buffer, "point.vert.spv", 16, Kakshya::GpuDataFormat::UINT32);

    tick(buffer);

    EXPECT_EQ(staged_as<float>(buffer, 8), 1.5F);
    EXPECT_EQ(staged_as<uint32_t>(buffer, 16), 1U);
}

TEST_F(FormaBridgeDeviceTest, AMultiComponentFormatWriteStagesNothing)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(46, 1.0F);
    rig.bridge.write(rig.ref(46), buffer, "point.vert.spv", 8, Kakshya::GpuDataFormat::VEC3_F32);

    tick(buffer);

    EXPECT_TRUE(buffer->get_pipeline_context().push_constant_bindings.empty());
}

TEST_F(FormaBridgeDeviceTest, AFormatWriteMatchingAVec3StateKeepsEveryComponent)
{
    auto buffer = make_buffer();
    auto state = rig.add<glm::vec3>(60, glm::vec3 { 1.0F, 2.0F, 3.0F });
    rig.bridge.write(state, buffer, "point.vert.spv", 16, Kakshya::GpuDataFormat::VEC3_F32);

    tick(buffer);
    EXPECT_EQ(staged_as<glm::vec3>(buffer, 16), (glm::vec3 { 1.0F, 2.0F, 3.0F }));

    state->write(glm::vec3 { -4.0F, 5.0F, 6.0F });
    tick(buffer);
    EXPECT_EQ(staged_as<glm::vec3>(buffer, 16), (glm::vec3 { -4.0F, 5.0F, 6.0F }));
}

TEST_F(FormaBridgeDeviceTest, AFormatWriteMatchingAMatrixStateKeepsTheWholeMatrix)
{
    auto buffer = make_buffer();
    glm::mat4 value(1.0F);
    value[3][0] = 7.0F;
    auto state = rig.add<glm::mat4>(61, value);
    rig.bridge.write(rig.ref(61), buffer, "point.vert.spv", 0, Kakshya::GpuDataFormat::MAT4_F32);

    tick(buffer);

    EXPECT_EQ(staged_as<glm::mat4>(buffer, 0), value);
}

TEST_F(FormaBridgeDeviceTest, AFormatWriteMatchingAnIntegerStateIsExactBeyondFloatPrecision)
{
    auto buffer = make_buffer();
    auto state = rig.add<int32_t>(62, 16777217);
    rig.bridge.write(rig.ref(62), buffer, "point.vert.spv", 8, Kakshya::GpuDataFormat::INT32);

    tick(buffer);

    EXPECT_EQ(staged_as<int32_t>(buffer, 8), 16777217);
}

TEST_F(FormaBridgeDeviceTest, AFormatWriteDifferingFromTheStatesTypeStillConvertsItsFloat)
{
    auto buffer = make_buffer();
    auto state = rig.add<int32_t>(63, 7);
    rig.bridge.write(rig.ref(63), buffer, "point.vert.spv", 8, Kakshya::GpuDataFormat::UINT32);

    tick(buffer);

    EXPECT_EQ(staged_as<uint32_t>(buffer, 8), 7U);
}

TEST_F(FormaBridgeDeviceTest, AMultiComponentFormatForAStateOfAnotherTypeStagesNothing)
{
    auto buffer = make_buffer();
    auto state = rig.add<glm::vec3>(64, glm::vec3 { 1.0F });
    rig.bridge.write(rig.ref(64), buffer, "point.vert.spv", 8, Kakshya::GpuDataFormat::VEC4_F32);

    tick(buffer);

    EXPECT_TRUE(buffer->get_pipeline_context().push_constant_bindings.empty());
}

TEST_F(FormaBridgeDeviceTest, UnbindRemovesAStagedTypedWrite)
{
    auto buffer = make_buffer();
    auto state = rig.add<glm::vec3>(65, glm::vec3 { 1.0F, 2.0F, 3.0F });
    rig.bridge.write(state, buffer, "point.vert.spv", 8, Kakshya::GpuDataFormat::VEC3_F32);
    tick(buffer);
    ASSERT_TRUE(staged_as<glm::vec3>(buffer, 8).has_value());

    rig.bridge.unbind(rig.ref(65));
    tick(buffer);

    EXPECT_FALSE(staged_as<glm::vec3>(buffer, 8).has_value());
}

TEST_F(FormaBridgeDeviceTest, AFormatWriteForAnUnknownIdStagesNothing)
{
    auto buffer = make_buffer();
    rig.bridge.write(rig.ref(78), buffer, "point.vert.spv", 0, Kakshya::GpuDataFormat::UINT32);

    tick(buffer);

    EXPECT_TRUE(buffer->get_pipeline_context().push_constant_bindings.empty());
}

TEST_F(FormaBridgeDeviceTest, UnbindRemovesAStagedFormatWrite)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(47, 4.0F);
    rig.bridge.write(rig.ref(47), buffer, "point.vert.spv", 8, Kakshya::GpuDataFormat::UINT32);
    tick(buffer);
    ASSERT_EQ(staged_as<uint32_t>(buffer, 8), 4U);

    rig.bridge.unbind(rig.ref(47));
    state->write(8.0F);
    tick(buffer);

    EXPECT_FALSE(staged_as<uint32_t>(buffer, 8).has_value());
}

TEST_F(FormaBridgeDeviceTest, UnbindRemovesTheStagedPushConstantAndStopsFollowingTheState)
{
    auto buffer = make_buffer();
    auto state = rig.add<float>(24, 0.5F);
    rig.bridge.write(rig.ref(24), buffer, "point.vert.spv", 8);
    tick(buffer);
    ASSERT_EQ(staged_push(buffer, 8), 0.5F);

    rig.bridge.unbind(rig.ref(24));
    state->write(0.9F);
    tick(buffer);

    EXPECT_FALSE(staged_push(buffer, 8).has_value());
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AnAudioWriteProcessorReceivesTheValueEachFrameUntilUnbound, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<float>(20, 0.5F);
    auto processor = std::make_shared<Buffers::AudioWriteProcessor>();
    ASSERT_FALSE(processor->has_pending());
    rig.frames.tick();
    const size_t before = rig.frames.scheduler->get_task_names().size();

    rig.bridge.write(rig.ref(20), processor);
    rig.frames.tick(2);
    EXPECT_TRUE(processor->has_pending());
    EXPECT_EQ(rig.frames.scheduler->get_task_names().size(), before + 1);

    rig.bridge.unbind(rig.ref(20));
    rig.frames.tick(2);
    EXPECT_EQ(rig.frames.scheduler->get_task_names().size(), before);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, ADataWriteProcessorReceivesTheValue, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<float>(21, 0.25F);
    auto processor = std::make_shared<Buffers::DataWriteProcessor>();
    ASSERT_FALSE(processor->has_pending());

    rig.bridge.write(rig.ref(21), processor);
    rig.frames.tick(2);

    EXPECT_TRUE(processor->has_pending());
}

// =============================================================================
// Typed chain
// =============================================================================

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, StagesRunInOrderOverAnyValueTypeAndWriteOnce, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<std::string>(20, "a");
    ASSERT_TRUE(rig.bridge.feed(state, [](const std::string& v) { return v.size() < 3 ? std::optional(v + "b") : std::nullopt; }));
    ASSERT_TRUE(rig.bridge.feed(state, [](const std::string& v) { return std::optional(v.size() < 3 ? v + "c" : v); }));
    const auto before = state->version;

    rig.frames.tick();

    EXPECT_EQ(state->value, "abc");
    EXPECT_EQ(state->version, before + 1);

    rig.frames.tick(3);
    EXPECT_EQ(state->value, "abc");
    EXPECT_EQ(state->version, before + 1);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, ASinkHearsTheValueOnceThenOnlyOnChange, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<double>(21, 2.0);
    std::vector<double> heard;
    rig.bridge.deliver(state, [&](const double& v) { heard.push_back(v); });

    rig.frames.tick(3);
    state->write(2.0);
    rig.frames.tick();
    state->write(5.0);
    rig.frames.tick(2);

    EXPECT_EQ(heard, (std::vector<double> { 2.0, 2.0, 5.0 }));
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AStageMayReleaseItselfAndTheRestStillRun, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<int>(22, 0);
    auto once = std::make_shared<Forma::BindingHandle>();
    *once = rig.bridge.feed(state, [this, once](const int& v) {
        rig.bridge.release(*once);
        return std::optional(v + 100);
    });
    rig.bridge.feed(state, [](const int& v) { return std::optional(v + 1); });

    rig.frames.tick();
    EXPECT_EQ(state->value, 101);
    rig.frames.tick();
    EXPECT_EQ(state->value, 102);
    rig.bridge.release(*once);
    rig.frames.tick();
    EXPECT_EQ(state->value, 103);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, ASinkAddedFromASinkStartsNextFrame, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<int>(23, 7);
    int inner = 0;
    bool added = false;
    rig.bridge.deliver(state, [&](const int&) {
        if (!std::exchange(added, true))
            rig.bridge.deliver(state, [&](const int&) { ++inner; });
    });

    rig.frames.tick();
    EXPECT_EQ(inner, 0);
    rig.frames.tick();
    EXPECT_EQ(inner, 1);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, UnbindDropsTheChainAndTheFloatBindingIsSeparate, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = rig.add<float>(24, 0.F);
    rig.bridge.bind(rig.ref(24), std::function<float()>([] { return 1.F; }));
    const auto handle = rig.bridge.feed(state, [](const float& v) { return std::optional(v + 10.F); });
    rig.frames.tick();
    EXPECT_GE(state->value, 1.F);

    rig.bridge.unbind(rig.ref(24));
    const float held = state->value;
    rig.frames.tick(3);
    rig.bridge.release(handle);

    EXPECT_EQ(state->value, held);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AnUnregisteredStateBindsNothing, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto loose = std::make_shared<Forma::MappedState<int>>();
    int calls = 0;

    EXPECT_FALSE(rig.bridge.deliver(loose, [&](const int&) { ++calls; }));
    EXPECT_FALSE(rig.bridge.feed(std::shared_ptr<Forma::MappedState<int>> {}, [](const int& v) { return std::optional(v); }));
    rig.frames.tick();

    EXPECT_EQ(calls, 0);
}

// =============================================================================
// attach and mirror
// =============================================================================

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AttachedStatesNeedNoElementAndKeepApart, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto first = std::make_shared<Forma::MappedState<int>>();
    auto second = std::make_shared<Forma::MappedState<int>>();
    rig.bridge.attach(layer, first);
    rig.bridge.attach(layer, second);
    ASSERT_TRUE(rig.bridge.feed(first, [](const int& v) { return std::optional(v + 1); }));
    ASSERT_TRUE(rig.bridge.feed(second, [](const int& v) { return std::optional(v + 10); }));

    rig.frames.tick();
    EXPECT_EQ(first->value, 1);
    EXPECT_EQ(second->value, 10);

    rig.bridge.unbind(first);
    rig.frames.tick();
    EXPECT_EQ(first->value, 1);
    EXPECT_EQ(second->value, 20);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AMirrorTakesReadsWritesChangesAndDoesNotEcho, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = std::make_shared<Forma::MappedState<double>>();
    rig.bridge.attach(layer, state);
    auto held = std::make_shared<double>(3.0);
    int writes = 0;
    const auto handles = rig.bridge.mirror(state,
        { .read = [held]() -> std::optional<double> { return *held; },
            .write = [&](const double&) { ++writes; } });
    EXPECT_TRUE(handles[0]);
    EXPECT_TRUE(handles[1]);
    EXPECT_EQ(state->value, 3.0);

    rig.frames.tick(2);
    *held = 4.0;
    rig.frames.tick(2);
    EXPECT_EQ(state->value, 4.0);
    EXPECT_EQ(writes, 0);

    state->write(5.0);
    rig.frames.tick(3);
    EXPECT_EQ(writes, 1);
    EXPECT_EQ(state->value, 5.0);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AMirrorOfNothingReadableWritesOnlyWhatChanges, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = std::make_shared<Forma::MappedState<int>>();
    rig.bridge.attach(layer, state);
    std::vector<int> written;
    const auto handles = rig.bridge.mirror(state, { .write = [&](const int& v) { written.push_back(v); } });

    EXPECT_FALSE(handles[0]);
    rig.frames.tick(2);
    EXPECT_TRUE(written.empty());
    state->write(7);
    rig.frames.tick(2);

    EXPECT_EQ(written, (std::vector<int> { 7 }));
}

// =============================================================================
// Mirrored trees and control sources
// =============================================================================

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AMirroredTreeNeedsNoLayerAndFollowsBothWays, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto config = std::make_shared<Core::GlobalInputConfig>();
    auto mirrored = rig.bridge.mirror(members(config));
    const auto enabled = mirrored->value<bool>(FacetMember<&Core::HIDBackendInfo::enabled>::id());
    ASSERT_NE(enabled, nullptr);
    EXPECT_EQ(mirrored->value<int>(FacetMember<&Core::HIDBackendInfo::enabled>::id()), nullptr);

    config->hid.enabled = true;
    rig.frames.tick(2);
    EXPECT_TRUE(enabled->value);

    enabled->write(false);
    rig.frames.tick(2);
    EXPECT_FALSE(config->hid.enabled);

    mirrored->close();
    mirrored->close();
    config->hid.enabled = true;
    rig.frames.tick(2);
    EXPECT_FALSE(enabled->value);
    EXPECT_EQ(mirrored->value<bool>(FacetMember<&Core::HIDBackendInfo::enabled>::id()), nullptr);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AMirroredContainerIsRemadeAndItsOldValuesLetGo, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto config = std::make_shared<Core::GlobalInputConfig>();
    config->hid.filters.resize(1);
    auto mirrored = rig.bridge.mirror(members(config));
    int reshaped = 0;
    mirrored->on_reshape([&](AccessorTree&) { ++reshaped; });
    const auto old = mirrored->value<std::optional<uint16_t>>(FacetMember<&Core::HIDDeviceFilter::vendor_id>::id());
    ASSERT_NE(old, nullptr);

    config->hid.filters.resize(3);
    rig.frames.tick(2);
    EXPECT_EQ(reshaped, 1);
    EXPECT_EQ(mirrored->tree().subtree(FacetMember<&Core::HIDBackendInfo::filters>::id())->trees.size(), 3U);

    old->write(std::optional<uint16_t>(55));
    rig.frames.tick(2);
    EXPECT_FALSE(config->hid.filters[0].vendor_id.has_value());
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBridgeTest, AStateDrivesAControlThroughItsOwnCopy, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
{
    auto state = std::make_shared<Forma::MappedState<double>>();
    state->write(0.5);
    rig.bridge.attach(state);
    Nodes::Network::Control control = Forma::control_source(rig.bridge, state);

    EXPECT_TRUE(control.sourced());
    EXPECT_EQ(control.pending<double>(), 0.5);
    rig.frames.tick();
    state->write(0.9);
    control.refresh();
    EXPECT_EQ(control.pending<double>(), 0.5);
    rig.frames.tick();
    control.refresh();
    EXPECT_EQ(control.pending<double>(), 0.9);
}

}
