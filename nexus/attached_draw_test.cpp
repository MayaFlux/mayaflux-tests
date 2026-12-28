#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include <thread>

#include "../buffers/compute/volume_grid_fixture.hpp"
#include "../support/layer_draw_support.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/Geometry/GeometryBuffer.hpp"
#include "MayaFlux/Buffers/Geometry/MeshBuffer.hpp"
#include "MayaFlux/Buffers/Network/InstanceNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Network/MeshNetworkBuffer.hpp"
#include "MayaFlux/Buffers/Shaders/RenderProcessor.hpp"
#include "MayaFlux/Buffers/Shaders/VertexFieldProcessor.hpp"
#include "MayaFlux/Buffers/State/RaymarchBuffer.hpp"
#include "MayaFlux/Buffers/State/RaymarchProcessor.hpp"
#include "MayaFlux/Kinesis/Tendency/ShaderCompat.hpp"
#include "MayaFlux/Kinesis/Tendency/DualField.hpp"
#include "MayaFlux/Kinesis/Viewport/ViewTransform.hpp"
#include "MayaFlux/Nexus/Expanses/Hull.hpp"
#include "MayaFlux/Nexus/Expanses/Mantle.hpp"
#include "MayaFlux/Nexus/Fabric.hpp"
#include "MayaFlux/Nexus/Pheme/Survey.hpp"
#include "MayaFlux/Nexus/Principals/Locus.hpp"
#include "MayaFlux/Nodes/Graphics/MeshWriterNode.hpp"
#include "MayaFlux/Nodes/Graphics/PathGeneratorNode.hpp"
#include "MayaFlux/Nodes/Graphics/PointCollectionNode.hpp"
#include "MayaFlux/Nodes/Network/InstanceNetwork.hpp"
#include "MayaFlux/Nodes/Network/MeshNetwork.hpp"
#include "MayaFlux/Nodes/Network/Operators/GpuFieldOperator.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Buffers::ProcessingToken;
    using Nexus::Agent;
    using Nexus::AttachConfig;
    using Nexus::Fabric;

    namespace cloud_fields {

        using namespace MayaFlux::ShaderCompat;

        const auto nexus_cloud_shift = MF_FIELD(nexus_cloud_shift, [](vec3 p) -> vec3 {
            return p * 0.0f + vec3(10.0f, 0.0f, 0.0f);
        });

    }

    constexpr float k_side = 0.5F;
    constexpr float k_half = 0.2F;
    constexpr int k_drawn = 5;

    enum class Look : uint8_t {
        Mesh,
        MilledMesh,
        MeshNetwork,
        MilledMeshNetwork,
        Instances,
        MilledInstances,
        Volume
    };

    const char* name_of(Look look)
    {
        switch (look) {
        case Look::Mesh:
            return "Mesh";
        case Look::MilledMesh:
            return "MilledMesh";
        case Look::MeshNetwork:
            return "MeshNetwork";
        case Look::MilledMeshNetwork:
            return "MilledMeshNetwork";
        case Look::Instances:
            return "Instances";
        case Look::MilledInstances:
            return "MilledInstances";
        case Look::Volume:
            return "Volume";
        }
        return "Unknown";
    }

    /** A white square facing the eye, left of the middle of the picture. */
    std::vector<Kakshya::MeshVertex> left_square()
    {
        std::vector<Kakshya::MeshVertex> vertices(4);
        vertices[0].position = { -k_side - k_half, -k_half, 0.0F };
        vertices[1].position = { -k_side + k_half, -k_half, 0.0F };
        vertices[2].position = { -k_side + k_half, k_half, 0.0F };
        vertices[3].position = { -k_side - k_half, k_half, 0.0F };
        return vertices;
    }

    const std::vector<uint32_t> k_square_faces { 0, 1, 2, 0, 2, 3 };

    std::shared_ptr<Nodes::GpuSync::MeshWriterNode> square_node()
    {
        const auto vertices = left_square();
        auto node = std::make_shared<Nodes::GpuSync::MeshWriterNode>(vertices.size());
        node->set_mesh(vertices, k_square_faces);
        node->compute_frame();
        return node;
    }

    /**
     * Draws a buffer an Agent is attached to and reads the picture, so a shader that
     * ignores the placement fails here and not only on screen.
     */
    class NexusAttachedDrawTest
        : public VolumeGridDeviceFixture,
          public ::testing::WithParamInterface<Look> {
    protected:
        void SetUp() override
        {
            VolumeGridDeviceFixture::SetUp();
            if (IsSkipped())
                return;
            LayerDraw::start_drawing(backend());
            target = LayerDraw::square_target();
            ASSERT_NE(target, nullptr);
            target->set_continuous(true);
            build(GetParam());
            if (HasFatalFailure())
                return;
            ASSERT_NE(buffer->get_render_processor(), nullptr);

            const auto view = Kinesis::look_at_perspective(
                glm::vec3(0.0F, 0.0F, 3.0F), glm::vec3(0.0F), glm::radians(45.0F), 1.0F, 0.05F, 20.0F);
            const bool volume = GetParam() == Look::Volume;
            if (viewed()) {
                buffer->get_render_processor()->set_view_transform(view, !volume,
                    volume ? Portal::Graphics::CullMode::FRONT : Portal::Graphics::CullMode::NONE);
            }

            root = std::make_shared<Buffers::RootGraphicsBuffer>();
            root->initialize();
            root->add_child_buffer(buffer);
        }

        void TearDown() override
        {
            const bool drawing = target != nullptr;
            root.reset();
            release();
            target.reset();
            VolumeGridDeviceFixture::TearDown();
            if (drawing)
                LayerDraw::stop_drawing();
        }

        void prepare(const std::shared_ptr<Buffers::VKBuffer>& made)
        {
            buffer = made;
            service->initialize_buffer(buffer);
            ASSERT_TRUE(buffer->is_initialized());
            buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
        }

        void build(Look look)
        {
            Portal::Graphics::RenderConfig config;
            config.target_images = { target };
            config.triangulate = look == Look::MilledMesh || look == Look::MilledMeshNetwork || look == Look::MilledInstances;

            switch (look) {
            case Look::Mesh:
            case Look::MilledMesh: {
                const auto mesh = std::make_shared<Buffers::MeshBuffer>(
                    Kakshya::MeshData::from_vertices(left_square(), std::span<const uint32_t>(k_square_faces)).value());
                prepare(mesh);
                mesh->setup_rendering(config);
                break;
            }
            case Look::MeshNetwork:
            case Look::MilledMeshNetwork: {
                auto network = std::make_shared<Nodes::Network::MeshNetwork>();
                network->add_slot("only", square_node());
                network->process_batch(1);
                const auto meshes = std::make_shared<Buffers::MeshNetworkBuffer>(network);
                prepare(meshes);
                meshes->setup_rendering(config);
                break;
            }
            case Look::Instances:
            case Look::MilledInstances: {
                auto network = std::make_shared<Nodes::Network::InstanceNetwork>();
                network->add_slot("only", square_node());
                const auto instances = std::make_shared<Buffers::InstanceNetworkBuffer>(network);
                prepare(instances);
                instances->setup_rendering(config);
                break;
            }
            case Look::Volume: {
                const glm::vec3 center { -k_side, 0.0F, 0.0F };
                const Kinesis::Lattice3D lattice {
                    .resolution = { 4U, 4U, 4U },
                    .bounds = { .min = center - k_half, .max = center + k_half },
                };
                const auto field = attach({ scalar_decl("density") }, lattice);
                fill(field, "density", 1.0F);
                const auto marcher = std::make_shared<Buffers::RaymarchBuffer>(
                    lattice, [field] { return field->read_handle("density"); }, field->get_field_bytes("density"));
                prepare(marcher);
                marcher->setup_rendering(config);
                marcher->march_processor()->configure({ .absorption = 0.5F, .emission = 10.0F, .cool = glm::vec3(1.0F), .hot = glm::vec3(1.0F) });
                break;
            }
            }
        }

        void release()
        {
            if (!buffer)
                return;
            if (const auto chain = buffer->get_processing_chain()) {
                const auto processors = chain->get_processors(buffer);
                for (const auto& processor : processors)
                    chain->remove_processor_anywhere(processor, buffer);
                if (const auto processor = chain->get_final_processor(buffer))
                    chain->remove_processor_anywhere(processor, buffer);
            }
            buffer->set_default_processor(nullptr);
            buffer->set_processing_chain(nullptr, true);
            if (buffer->is_initialized() && service)
                service->destroy_buffer(buffer);
            buffer.reset();
        }

        /** The brightest channel left and right of the middle, where the square can stand. */
        std::pair<int, int> draw()
        {
            const auto pixels = LayerDraw::draw_cycle(root, target);
            const auto brightness = [&pixels](uint32_t x) {
                const auto texel = LayerDraw::texel_at(pixels, x, LayerDraw::k_extent / 2);
                return static_cast<int>(std::max({ texel[0], texel[1], texel[2] }));
            };
            constexpr uint32_t k_shift = 13;
            return { brightness(LayerDraw::k_extent / 2 - k_shift), brightness(LayerDraw::k_extent / 2 + k_shift) };
        }

        /** Whether the renderer is given a view of the scene. */
        [[nodiscard]] virtual bool viewed() const { return true; }

        void expect_drawn_where_carried(const std::shared_ptr<Agent>& agent)
        {
            const auto [left_at_first, right_at_first] = draw();
            ASSERT_GT(left_at_first, k_drawn);
            ASSERT_EQ(right_at_first, 0);

            Fabric fabric(scheduler, events, manager, 1.0F);
            agent->attach(buffer, { .on_move = AttachConfig::OnMove::Carry });
            ASSERT_TRUE(agent->position().has_value());
            EXPECT_NEAR(agent->position()->x, -k_side, 1e-4F);
            fabric.wire(agent).finalise();

            agent->set({ .position = glm::vec3(k_side, 0.0F, 0.0F) });
            fabric.commit();
            const auto [left_when_moved, right_when_moved] = draw();
            EXPECT_EQ(left_when_moved, 0);
            EXPECT_GT(right_when_moved, k_drawn);

            fabric.remove(agent->id());
            const auto [left_at_last, right_at_last] = draw();
            EXPECT_GT(left_at_last, k_drawn);
            EXPECT_EQ(right_at_last, 0);
        }

        std::shared_ptr<Buffers::VKBuffer> buffer;
        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::shared_ptr<Buffers::RootGraphicsBuffer> root;
        std::shared_ptr<Vruta::TaskScheduler> scheduler = std::make_shared<Vruta::TaskScheduler>(48000);
        std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
        std::shared_ptr<Buffers::BufferManager> manager = std::make_shared<Buffers::BufferManager>();
    };

    TEST_P(NexusAttachedDrawTest, IsDrawnWhereItsAgentGoesAndBackWhereItWasOnceRemoved)
    {
        expect_drawn_where_carried(std::make_shared<Agent>(1.0F));
    }

    TEST_P(NexusAttachedDrawTest, IsDrawnWhereALocusCarriesIt)
    {
        const auto locus = std::make_shared<Nexus::Locus>(
            Kinesis::NavigationConfig {}, 1.0F, [](const Nexus::PerceptionContext&) { }, [](const Nexus::InfluenceContext&) { });
        locus->set({ .position = Nexus::Quantity::unset() });
        expect_drawn_where_carried(locus);
    }

    /** A render processor given no view draws in the coordinates of the picture itself. */
    class NexusUnviewedDrawTest : public NexusAttachedDrawTest {
    protected:
        [[nodiscard]] bool viewed() const override { return false; }
    };

    TEST_P(NexusUnviewedDrawTest, IsDrawnWhereItsAgentGoesAndBackWhereItWasOnceRemoved)
    {
        expect_drawn_where_carried(std::make_shared<Agent>(1.0F));
    }

    INSTANTIATE_TEST_SUITE_P(Looks, NexusAttachedDrawTest,
        ::testing::Values(Look::Mesh, Look::MilledMesh, Look::MeshNetwork, Look::MilledMeshNetwork,
            Look::Instances, Look::MilledInstances, Look::Volume),
        [](const auto& info) { return std::string(name_of(info.param)); });

    INSTANTIATE_TEST_SUITE_P(Looks, NexusUnviewedDrawTest,
        ::testing::Values(Look::Mesh, Look::MilledMesh, Look::MeshNetwork, Look::MilledMeshNetwork,
            Look::Instances, Look::MilledInstances),
        [](const auto& info) { return std::string(name_of(info.param)); });

    // =========================================================================
    // Hull and Mantle around points and paths a field moves
    // =========================================================================

    enum class Cloud : uint8_t {
        Points,
        Path
    };

    constexpr float k_shift = 10.0F;

    /** A buffer on a point or path node from 0 to 4 on every axis, that a GPU field moves by k_shift along x as drawn. */
    class NexusFieldCloudTest
        : public VolumeGridDeviceFixture,
          public ::testing::WithParamInterface<Cloud> {
    protected:
        void SetUp() override
        {
            VolumeGridDeviceFixture::SetUp();
            if (IsSkipped())
                return;
            show(0.0F);
            buffer = std::make_shared<Buffers::GeometryBuffer>(node());
            service->initialize_buffer(buffer);
            ASSERT_TRUE(buffer->is_initialized());
            buffer->setup_processors(ProcessingToken::GRAPHICS_BACKEND);
            renderer = std::make_shared<Buffers::RenderProcessor>(Buffers::ShaderConfig { "triangle.vert.spv" });
            buffer->set_render_processor(renderer);

            op = std::make_shared<Nodes::Network::GpuFieldOperator>(node()->get_vertex_layout().value());
            op->bind(Kinesis::FieldTarget::POSITION, cloud_fields::nexus_cloud_shift);
            const auto pass = std::make_shared<Buffers::VertexFieldProcessor>(op);
            if (GetParam() == Cloud::Points) {
                buffer->get_processing_chain()->add_postprocessor(pass, buffer);
            } else {
                buffer->get_processing_chain()->add_processor(pass, buffer);
            }
        }

        void TearDown() override
        {
            if (buffer) {
                const auto chain = buffer->get_processing_chain();
                for (const auto& processor : std::vector(chain->get_processors(buffer)))
                    chain->remove_processor_anywhere(processor, buffer);
                if (const auto processor = chain->get_postprocessor(buffer))
                    chain->remove_processor_anywhere(processor, buffer);
                buffer->set_render_processor(nullptr);
                buffer->set_default_processor(nullptr);
                buffer->set_processing_chain(nullptr, true);
                service->destroy_buffer(buffer);
            }
            buffer.reset();
            renderer.reset();
            op.reset();
            VolumeGridDeviceFixture::TearDown();
        }

        [[nodiscard]] std::shared_ptr<Nodes::GpuSync::GeometryWriterNode> node() const
        {
            return GetParam() == Cloud::Points ? std::static_pointer_cast<Nodes::GpuSync::GeometryWriterNode>(points)
                                               : std::static_pointer_cast<Nodes::GpuSync::GeometryWriterNode>(path);
        }

        /** Put the geometry @p up along y and hand it to the node. */
        void show(float up)
        {
            const std::array corners { glm::vec3(0.0F, up, 0.0F), glm::vec3(4.0F, up, 0.0F), glm::vec3(4.0F, up + 4.0F, 4.0F) };
            if (GetParam() == Cloud::Points) {
                std::vector<Nodes::PointVertex> vertices;
                for (const auto& corner : corners)
                    vertices.push_back({ .position = corner });
                points->set_points(vertices);
            } else {
                std::vector<Nodes::LineVertex> vertices;
                for (const auto& corner : corners)
                    vertices.push_back({ .position = corner });
                path->set_control_points(vertices);
            }
            node()->compute_frame();
        }

        /** One graphics cycle: the node's records are uploaded and the field moves them. */
        void cycle()
        {
            buffer->process_default();
            buffer->get_processing_chain()->process_complete(buffer);
        }

        /** Try @p done until it holds, for at most two seconds. */
        static bool until(const std::function<bool()>& done)
        {
            for (int i = 0; i < 2000; ++i) {
                if (done())
                    return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return false;
        }

        /** Counts the copies and the waits for them, and until release() lets none be seen to finish. */
        class Held {
        public:
            explicit Held(Registry::Service::BufferService& service)
                : m_service(service)
                , m_copy(service.copy_buffer_fenced)
                , m_wait(service.wait_fenced)
                , m_complete(service.fenced_complete)
            {
                service.copy_buffer_fenced = [counts = m_counts, copy = m_copy](void* from, void* to, size_t size, size_t at, size_t into) {
                    ++counts->copies;
                    return copy(from, to, size, at, into);
                };
                service.wait_fenced = [counts = m_counts, wait = m_wait, complete = m_complete](const std::shared_ptr<void>& handle) {
                    if (complete(handle)) {
                        ++counts->taken;
                    } else {
                        ++counts->waits;
                    }
                    wait(handle);
                };
                service.fenced_complete = [counts = m_counts, complete = m_complete](const std::shared_ptr<void>& handle) {
                    return !counts->holding && complete(handle);
                };
            }
            ~Held()
            {
                m_service.copy_buffer_fenced = m_copy;
                m_service.wait_fenced = m_wait;
                m_service.fenced_complete = m_complete;
            }
            Held(const Held&) = delete;
            Held& operator=(const Held&) = delete;
            Held(Held&&) = delete;
            Held& operator=(Held&&) = delete;

            void release() const { m_counts->holding = false; }
            [[nodiscard]] int copies() const { return m_counts->copies; }
            [[nodiscard]] int waits() const { return m_counts->waits + (m_counts->holding ? m_counts->taken : 0); }
            [[nodiscard]] int taken() const { return m_counts->taken; }

        private:
            struct Counts {
                int copies {};
                int waits {};
                int taken {};
                bool holding { true };
            };
            std::shared_ptr<Counts> m_counts = std::make_shared<Counts>();
            Registry::Service::BufferService& m_service;
            decltype(Registry::Service::BufferService::copy_buffer_fenced) m_copy;
            decltype(Registry::Service::BufferService::wait_fenced) m_wait;
            decltype(Registry::Service::BufferService::fenced_complete) m_complete;
        };

        std::shared_ptr<Nodes::GpuSync::PointCollectionNode> points = std::make_shared<Nodes::GpuSync::PointCollectionNode>();
        std::shared_ptr<Nodes::GpuSync::PathGeneratorNode> path = std::make_shared<Nodes::GpuSync::PathGeneratorNode>(Kinesis::InterpolationMode::LINEAR);
        std::shared_ptr<Buffers::GeometryBuffer> buffer;
        std::shared_ptr<Buffers::RenderProcessor> renderer;
        std::shared_ptr<Nodes::Network::GpuFieldOperator> op;
    };

    TEST_P(NexusFieldCloudTest, AHullIsWhereTheFieldPutsThePointsAndMovesOnRefit)
    {
        cycle();
        Nexus::Hull hull(buffer);
        EXPECT_TRUE(hull.contains({ k_shift + 2.0F, 2.0F, 2.0F }));
        EXPECT_FALSE(hull.contains({ 2.0F, 2.0F, 2.0F }));

        show(20.0F);
        cycle();
        hull.evaluate(1U, {});
        EXPECT_TRUE(hull.contains({ k_shift + 2.0F, 2.0F, 2.0F }));

        hull.refit();
        EXPECT_TRUE(until([&] { hull.evaluate(1U, {}); return hull.contains({ k_shift + 2.0F, 22.0F, 2.0F }); }));
        EXPECT_FALSE(hull.contains({ k_shift + 2.0F, 2.0F, 2.0F }));
    }

    TEST_P(NexusFieldCloudTest, ARefitNeverWaitsForTheDeviceAndKeepsTheOldBoundsMeanwhile)
    {
        cycle();
        Nexus::Hull hull(buffer);
        show(20.0F);
        cycle();
        const Held held(*service);

        hull.refit();
        for (int i = 0; i < 20; ++i) {
            hull.evaluate(1U, {});
        }

        EXPECT_EQ(held.waits(), 0);
        EXPECT_EQ(held.copies(), 1);
        EXPECT_TRUE(hull.contains({ k_shift + 2.0F, 2.0F, 2.0F }));
        held.release();
        EXPECT_TRUE(until([&] { hull.evaluate(1U, {}); return hull.contains({ k_shift + 2.0F, 22.0F, 2.0F }); }));
    }

    TEST_P(NexusFieldCloudTest, ARefitAskedDuringACopyAnswersWithWhatCameAfterIt)
    {
        cycle();
        Nexus::Hull hull(buffer);
        const Held held(*service);
        hull.refit();
        hull.evaluate(1U, {});

        show(20.0F);
        cycle();
        hull.refit();
        hull.evaluate(1U, {});
        held.release();

        EXPECT_TRUE(until([&] { hull.evaluate(1U, {}); return hull.contains({ k_shift + 2.0F, 22.0F, 2.0F }); }));
        for (int i = 0; i < 5; ++i) {
            hull.evaluate(1U, {});
        }
        EXPECT_TRUE(hull.contains({ k_shift + 2.0F, 22.0F, 2.0F }));
    }

    TEST_P(NexusFieldCloudTest, AnAgeOfZeroKeepsUpUntilItIsUnset)
    {
        cycle();
        Nexus::Hull hull(buffer);
        hull.set(Nexus::HullControls { .max_age = 0.0 });
        for (const float up : { 20.0F, 40.0F }) {
            show(up);
            cycle();
            EXPECT_TRUE(until([&] { hull.evaluate(1U, {}); return hull.contains({ k_shift + 2.0F, up + 2.0F, 2.0F }); })) << up;
        }

        hull.set(Nexus::HullControls { .max_age = Nexus::Quantity::unset() });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        hull.evaluate(1U, {});
        const Held held(*service);
        for (int i = 0; i < 5; ++i) {
            hull.evaluate(1U, {});
        }
        EXPECT_EQ(held.copies(), 0);
    }

    TEST_P(NexusFieldCloudTest, ARefitAtEveryEvaluationStillArrivesWhenCopiesTakeLonger)
    {
        cycle();
        Nexus::Hull hull(buffer);
        show(20.0F);
        cycle();
        const Held held(*service);
        held.release();
        const auto complete = service->fenced_complete;
        int asked = 0;
        service->fenced_complete = [&asked, complete](const std::shared_ptr<void>& handle) {
            return ++asked % 4 == 0 && complete(handle);
        };

        for (int i = 0; i < 40 && !hull.contains({ k_shift + 2.0F, 22.0F, 2.0F }); ++i) {
            hull.refit();
            hull.evaluate(1U, {});
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        EXPECT_TRUE(hull.contains({ k_shift + 2.0F, 22.0F, 2.0F }));
    }

    TEST_P(NexusFieldCloudTest, ManyHullsOfOneBufferShareItsCopies)
    {
        cycle();
        std::vector<std::unique_ptr<Nexus::Hull>> hulls;
        for (int i = 0; i < 8; ++i) {
            hulls.push_back(std::make_unique<Nexus::Hull>(buffer));
        }
        show(20.0F);
        cycle();
        const Held held(*service);
        for (const auto& hull : hulls) {
            hull->refit();
        }
        for (const auto& hull : hulls) {
            hull->evaluate(1U, {});
        }
        EXPECT_EQ(held.copies(), 1);
        held.release();

        EXPECT_TRUE(until([&] {
            for (const auto& hull : hulls)
                hull->evaluate(1U, {});
            return std::ranges::all_of(hulls, [](const auto& hull) { return hull->contains({ k_shift + 2.0F, 22.0F, 2.0F }); });
        }));
        EXPECT_EQ(held.copies(), 2);
    }

    TEST_P(NexusFieldCloudTest, AHullDroppedDuringItsCopyLeavesTheNextOneWorking)
    {
        cycle();
        {
            Nexus::Hull dropped(buffer);
            dropped.refit();
            dropped.evaluate(1U, {});
        }
        Nexus::Hull hull(buffer);
        show(20.0F);
        cycle();
        hull.refit();

        EXPECT_TRUE(until([&] { hull.evaluate(1U, {}); return hull.contains({ k_shift + 2.0F, 22.0F, 2.0F }); }));
    }

    TEST_P(NexusFieldCloudTest, ARiderFollowsAVertexTheFieldMoves)
    {
        cycle();
        Fabric fabric(std::make_shared<Vruta::TaskScheduler>(48000), std::make_shared<Vruta::EventManager>(),
            std::make_shared<Buffers::BufferManager>(), 1.0F);
        const auto holder = std::make_shared<Agent>(1.0F);
        const auto rider = std::make_shared<Agent>(1.0F);
        fabric.wire(holder).finalise();
        fabric.wire(rider).finalise();
        holder->attach(buffer);
        rider->attach(holder, { .index = 0U });
        const glm::vec3 began = *rider->position();
        EXPECT_GE(began.x, k_shift - 1e-3F);

        show(20.0F);
        cycle();

        EXPECT_TRUE(until([&] { fabric.commit(); return glm::distance(*rider->position(), began + glm::vec3(0.0F, 20.0F, 0.0F)) < 1e-3F; }));
        fabric.shutdown();
    }

    TEST_P(NexusFieldCloudTest, AMantleHoldsTheMovedPointsInItsBoxOnceRefitted)
    {
        cycle();
        const Kinesis::AABB3D box { .min = glm::vec3(100.0F), .max = glm::vec3(108.0F) };
        Nexus::Mantle mantle(box, buffer);
        for (int round = 0; round < 3; ++round) {
            show(0.0F);
            cycle();
            const Held held(*service);
            held.release();
            mantle.refit();
            mantle.evaluate(0, {});
            EXPECT_TRUE(until([&] { mantle.evaluate(0, {}); return held.taken() > 0; }));
        }
        show(0.0F);
        cycle();

        const auto local = Nexus::read_bounds(buffer);
        ASSERT_TRUE(local.has_value());
        const glm::mat4 drawn = Nexus::read_placement(buffer);
        const glm::vec3 low = glm::vec3(drawn * glm::vec4(local->min, 1.0F));
        const glm::vec3 high = glm::vec3(drawn * glm::vec4(local->max, 1.0F));
        for (int axis = 0; axis < 3; ++axis) {
            EXPECT_NEAR(low[axis], 100.0F, 1e-2F) << axis;
            EXPECT_NEAR(high[axis], 108.0F, 1e-2F) << axis;
        }
    }

    INSTANTIATE_TEST_SUITE_P(Clouds, NexusFieldCloudTest, ::testing::Values(Cloud::Points, Cloud::Path),
        [](const auto& info) { return std::string(info.param == Cloud::Points ? "Points" : "Path"); });

}
}
