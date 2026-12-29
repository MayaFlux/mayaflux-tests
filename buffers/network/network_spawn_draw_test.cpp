#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/layer_draw_support.hpp"
#include "network_buffer_fixture.hpp"

#include "MayaFlux/Buffers/BufferProcessingChain.hpp"
#include "MayaFlux/Nodes/Network/Operators/GpuFieldOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/PhysicsOperator.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Nodes::Network::GpuFieldOperator;
    using Nodes::Network::PhysicsOperator;
    using Nodes::Network::SpatialFieldConfig;

    constexpr float k_never = 1.0e9F;

    /** A few large points on the left of an image, with a population stage and room for copies. */
    class NetworkSpawnDrawTest : public NetworkBufferDeviceTest {
    protected:
        void SetUp() override
        {
            NetworkBufferDeviceTest::SetUp();
            if (IsSkipped()) {
                return;
            }
            LayerDraw::start_drawing(backend());
            target = LayerDraw::square_target();
            root = std::make_shared<Buffers::RootGraphicsBuffer>();
            root->initialize();
        }

        void TearDown() override
        {
            root.reset();
            target.reset();
            const bool skipped = IsSkipped();
            NetworkBufferDeviceTest::TearDown();
            if (!skipped) {
                LayerDraw::stop_drawing();
            }
        }

        /** Five points in a column, spacing apart. */
        void make(float reserve_fraction, bool triangulate = false, float spacing = 0.01F, float absorb_radius = 0.0001F, float capture_growth = 0.0F)
        {
            const glm::vec3 corner(-0.5F, 0.0F, 0.5F);
            auto particles = make_particles(1, corner, corner);
            physics = particles->create_operator<PhysicsOperator>();
            physics->set({ .gravity = glm::vec3(0.0F),
                .drag = 0.0F,
                .bounds = Kinesis::SamplerBounds { .min = glm::vec3(-2.0F), .max = glm::vec3(2.0F) } });
            std::vector<Nodes::PointVertex> points(4);
            for (size_t i = 0; i < points.size(); ++i) {
                points[i].position = corner + glm::vec3(0.0F, spacing * (static_cast<float>(i) - (i < 2 ? 2.0F : 1.0F)), 0.0F);
                points[i].color = glm::vec4(1.0F);
                points[i].size = 16.0F;
            }
            physics->initialize_collections({ points });
            field_op = particles->get_operator_chain()->emplace<GpuFieldOperator>(
                Kakshya::VertexLayout::for_points(),
                SpatialFieldConfig {
                    .cell_size = 0.5F,
                    .absorb_radius = absorb_radius,
                    .capture_growth = capture_growth,
                    .cosmetic_swallow = false,
                    .reserve_fraction = reserve_fraction,
                    .spawn_density_threshold = k_never });
            attach(particles);
            Buffers::NetworkGeometryBuffer::RenderConfig config;
            config.target_images = { target };
            config.triangulate = triangulate;
            buffer->setup_rendering(config);
            root->add_child_buffer(buffer);
        }

        std::vector<uint8_t> draw()
        {
            target->request_redraw();
            return LayerDraw::draw_cycle(root, target);
        }

        /** Draw once with spawning on, then move every simulated point to the right. */
        void spawn_and_move()
        {
            field_op->set({ .spawn_density_threshold = 1.0F });
            field_op->process(0.0F);
            (void)draw();
            field_op->set({ .spawn_density_threshold = k_never });
            field_op->process(0.0F);
            physics->apply_global_impulse(glm::vec3(1.0F, 0.0F, 0.0F));
            physics->process(1.0F);
        }

        /** Whether anything is drawn in the column of the image nearest a horizontal position from -1 to 1. */
        static bool lit(const std::vector<uint8_t>& pixels, float x)
        {
            const auto column = static_cast<uint32_t>((x + 1.0F) * 0.5F * static_cast<float>(LayerDraw::k_extent));
            for (uint32_t row = 0; row < LayerDraw::k_extent; ++row) {
                if (LayerDraw::texel_at(pixels, column, row)[0] > 0) {
                    return true;
                }
            }
            return false;
        }

        [[nodiscard]] size_t live_copies()
        {
            const auto alive = read_state<uint32_t>("mutation_alive");
            return static_cast<size_t>(std::count(
                alive.begin() + static_cast<std::ptrdiff_t>(physics->get_vertex_count()), alive.end(), 1U));
        }

        /** Distance of every live copy to the simulated point nearest to it. */
        [[nodiscard]] std::vector<float> copy_distances()
        {
            const auto alive = read_state<uint32_t>("mutation_alive");
            const auto bytes = read_vertices(alive.size() * sizeof(Kakshya::Vertex));
            const auto position = [&bytes](size_t record) {
                Kakshya::Vertex vertex;
                std::memcpy(&vertex, bytes.data() + record * sizeof(vertex), sizeof(vertex));
                return vertex.position;
            };
            const size_t simulated = physics->get_vertex_count();
            std::vector<float> distances;
            for (size_t copy = simulated; copy < alive.size(); ++copy) {
                if (alive[copy] == 0) {
                    continue;
                }
                float nearest = std::numeric_limits<float>::max();
                for (size_t i = 0; i < simulated; ++i) {
                    nearest = std::min<float>(nearest, glm::distance(position(copy), position(i)));
                }
                distances.push_back(nearest);
            }
            return distances;
        }

        void spawn_once()
        {
            field_op->set({ .spawn_density_threshold = 1.0F });
            field_op->process(0.0F);
            (void)draw();
            field_op->set({ .spawn_density_threshold = k_never });
            field_op->process(0.0F);
        }

        PhysicsOperator* physics {};
        std::shared_ptr<GpuFieldOperator> field_op;
        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::shared_ptr<Buffers::RootGraphicsBuffer> root;
    };

    TEST_F(NetworkSpawnDrawTest, SpawnedPointsAreDrawnWhereTheyWereLeft)
    {
        make(1.0F);
        const auto before = draw();
        EXPECT_TRUE(lit(before, -0.5F));
        EXPECT_FALSE(lit(before, 0.5F));

        spawn_and_move();
        const auto after = draw();

        ASSERT_GT(live_copies(), 0U);
        EXPECT_TRUE(lit(after, -0.5F)) << "the copies are not drawn";
        EXPECT_TRUE(lit(after, 0.5F)) << "the simulated points are not drawn";
    }

    TEST_F(NetworkSpawnDrawTest, SpawnedPointsAreDrawnWhenPointsAreMadeIntoTriangles)
    {
        make(1.0F, true);
        (void)draw();

        spawn_and_move();
        const auto after = draw();

        ASSERT_GT(live_copies(), 0U);
        EXPECT_TRUE(lit(after, -0.5F));
        EXPECT_TRUE(lit(after, 0.5F));
    }

    TEST_F(NetworkSpawnDrawTest, CopiesOfPointsThatHoldStillAreNotAbsorbed)
    {
        make(1.0F, false, 0.3F, 0.05F);

        spawn_once();
        for (int i = 0; i < 5; ++i) {
            (void)draw();
        }

        const auto distances = copy_distances();
        ASSERT_EQ(distances.size(), 5U);
        for (const float distance : distances) {
            EXPECT_GT(distance, 0.05F);
            EXPECT_LT(distance, 0.06F);
        }
    }

    TEST_F(NetworkSpawnDrawTest, CopiesStartClearOfARadiusThatHasGrown)
    {
        make(1.0F, false, 0.4F, 0.01F, 0.1F);
        (void)draw();
        constexpr float captured = 0.1F;

        spawn_once();
        for (int i = 0; i < 5; ++i) {
            (void)draw();
        }

        const auto distances = copy_distances();
        ASSERT_EQ(distances.size(), 5U);
        for (const float distance : distances) {
            EXPECT_GT(distance, captured);
            EXPECT_LT(distance, captured * 1.1F);
        }
    }

    TEST_F(NetworkSpawnDrawTest, AReserveNothingSpawnedIntoDrawsNothing)
    {
        make(1.0F);

        const auto pixels = draw();

        EXPECT_EQ(live_copies(), 0U);
        EXPECT_FALSE(lit(pixels, 0.0F));
        EXPECT_FALSE(lit(pixels, 0.5F));
    }

    TEST_F(NetworkSpawnDrawTest, WithoutAReserveOnlyTheSimulatedPointsAreDrawn)
    {
        make(0.0F);
        EXPECT_EQ(buffer->get_record_count(), buffer->get_vertex_count());

        spawn_and_move();
        const auto after = draw();

        EXPECT_FALSE(lit(after, -0.5F));
        EXPECT_TRUE(lit(after, 0.5F));
    }

    TEST_F(NetworkSpawnDrawTest, TheReserveIsCountedFromTheStartAndHoldsNothingLive)
    {
        make(1.0F);

        EXPECT_EQ(buffer->get_vertex_count(), 5U);
        EXPECT_EQ(buffer->get_record_count(), 10U);
        EXPECT_EQ(read_state<uint32_t>("mutation_alive"), (std::vector<uint32_t> { 1, 1, 1, 1, 1, 0, 0, 0, 0, 0 }));
    }

    TEST_F(NetworkSpawnDrawTest, ManyDrawsKeepTheCopiesInPlace)
    {
        make(1.0F);
        (void)draw();
        spawn_and_move();
        std::vector<uint8_t> pixels;
        for (int i = 0; i < 6; ++i) {
            pixels = draw();
        }

        EXPECT_TRUE(lit(pixels, -0.5F));
        EXPECT_TRUE(lit(pixels, 0.5F));
    }

} // namespace
} // namespace MayaFlux::Test
