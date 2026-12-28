#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../buffers/network/network_buffer_fixture.hpp"
#include "../support/io_roundtrip_support.hpp"
#include "../support/scoped_working_dir.hpp"

#include "MayaFlux/IO/Spatial/SpatialExport.hpp"
#include "MayaFlux/IO/Spatial/SpatialSequence.hpp"
#include "MayaFlux/Kakshya/NDData/VertexFormats.hpp"
#include "MayaFlux/Nodes/Network/Operators/GpuFieldOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/PhysicsOperator.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Nodes::Network::GpuFieldOperator;
    using Nodes::Network::PhysicsOperator;
    using Nodes::Network::SpatialFieldConfig;
    using RoundTrip::path_in_cwd;

    /** @brief Captures of a network whose vertices a GpuFieldOperator owns on the device. */
    class NetworkCaptureDeviceTest : public NetworkBufferDeviceTest {
    protected:
        static std::vector<Nodes::PointVertex> row(size_t count, float height)
        {
            std::vector<Nodes::PointVertex> out(count);
            for (size_t i = 0; i < count; ++i) {
                out[i].position = { -0.9F + 0.2F * static_cast<float>(i), height, 0.0F };
            }
            return out;
        }

        /** Three collections of 1, 5 and 7 points, every point with a velocity of its own. */
        void make(const SpatialFieldConfig& config)
        {
            auto particles = make_particles(1);
            physics = particles->create_operator<PhysicsOperator>();
            physics->initialize_collections({ row(5, -0.5F), row(7, 0.5F) });
            for (size_t i = 0; i < physics->get_vertex_count(); ++i) {
                physics->apply_impulse(i, glm::vec3(1.0F + static_cast<float>(i), 0.5F, -static_cast<float>(i)));
            }
            particles->get_operator_chain()->emplace<GpuFieldOperator>(Kakshya::VertexLayout::for_points(), config);
            attach(particles);
            buffer->process_default();
        }

        std::shared_ptr<const IO::SpatialFileFrames> capture(const std::string& name, int samples)
        {
            const auto path = path_in_cwd(name);
            IO::SpatialCache cache;
            EXPECT_TRUE(cache.open(path));
            for (int i = 0; i < samples; ++i) {
                if (i > 0) {
                    physics->apply_global_impulse(glm::vec3(0.0F, 3.0F, 0.0F));
                }
                expected_velocities.push_back(physics->extract_vertex_velocities());
                EXPECT_TRUE(IO::write_network_geometry_buffer_sample(cache, "net", buffer)) << i;
            }
            cache.close();
            return IO::SpatialFileFrames::create(path);
        }

        static std::vector<uint32_t> clusters_of(const Kakshya::SpatialData& frame)
        {
            for (const auto& attribute : frame.attributes) {
                if (attribute.name == "cluster") {
                    if (const auto* ids = std::get_if<std::vector<uint32_t>>(&attribute.values)) {
                        return *ids;
                    }
                }
            }
            return {};
        }

        ScopedWorkingDir m_files;
        PhysicsOperator* physics {};
        std::vector<std::vector<glm::vec3>> expected_velocities;
    };

    TEST_F(NetworkCaptureDeviceTest, VelocitiesOfEverySampleAreTheOnesTheOperatorHeld)
    {
        make({ .cell_size = 0.5F, .density_color = true });

        const auto frames = capture("velocities.abc", 3);

        ASSERT_NE(frames, nullptr);
        ASSERT_EQ(frames->count(), 3U);
        ASSERT_NE(expected_velocities[0], expected_velocities[2]);
        ASSERT_NE(expected_velocities[0].front(), expected_velocities[0].back());
        for (size_t i = 0; i < 3; ++i) {
            const auto frame = frames->read(i);
            ASSERT_NE(frame, nullptr) << i;
            EXPECT_EQ(frame->velocities, expected_velocities[i]) << i;
        }
    }

    TEST_F(NetworkCaptureDeviceTest, ClusterIdsSurviveAReserveAndLeaveItOut)
    {
        make({ .cell_size = 0.5F, .absorb_radius = 0.001F, .reserve_fraction = 0.5F });
        const auto count = physics->get_vertex_count();
        ASSERT_EQ(count, 13U);
        ASSERT_GT(buffer->get_state_bytes("hash_cluster_id"), count * sizeof(uint32_t));

        const auto frames = capture("reserve.abc", 1);

        ASSERT_NE(frames, nullptr);
        const auto frame = frames->read(0);
        ASSERT_NE(frame, nullptr);
        EXPECT_EQ(clusters_of(*frame), physics->build_cluster_ids());
        EXPECT_EQ(clusters_of(*frame).back(), 2U);
        EXPECT_EQ(frame->ids.size(), count);
        EXPECT_EQ(frame->velocities, expected_velocities[0]);
    }

    TEST_F(NetworkCaptureDeviceTest, LiveCopiesFollowTheOperatorsPointsAndEmptySlotsAreLeftOut)
    {
        make({ .cell_size = 0.5F, .absorb_radius = 0.001F, .reserve_fraction = 1.0F });
        const auto count = physics->get_vertex_count();
        ASSERT_EQ(buffer->get_record_count(), 2 * count);
        std::vector<uint32_t> alive(2 * count, 0U);
        std::fill_n(alive.begin(), count, 1U);
        alive[count + 2] = 1U;
        alive[count + 7] = 1U;
        write_state("mutation_alive", alive);
        std::vector<uint32_t> clusters(2 * count, 9U);
        clusters[count + 2] = 1U;
        clusters[count + 7] = 2U;
        write_state("hash_cluster_id", clusters);
        std::vector<uint8_t> bytes(buffer->get_size_bytes());
        Buffers::download_from_gpu(buffer, bytes.data(), bytes.size());
        const auto place = [&bytes](size_t record, const glm::vec3& position) {
            Kakshya::Vertex vertex;
            vertex.position = position;
            std::memcpy(bytes.data() + record * sizeof(vertex), &vertex, sizeof(vertex));
        };
        place(count + 2, { 0.25F, 0.5F, 0.75F });
        place(count + 7, { -0.25F, -0.5F, -0.75F });
        Buffers::upload_to_gpu(bytes.data(), bytes.size(), buffer);

        const auto frames = capture("copies.abc", 1);

        ASSERT_NE(frames, nullptr);
        const auto frame = frames->read(0);
        ASSERT_NE(frame, nullptr);
        ASSERT_EQ(frame->ids.size(), count + 2);
        EXPECT_EQ(frame->ids[count - 1], count - 1);
        EXPECT_EQ(frame->ids[count], count + 2);
        EXPECT_EQ(frame->ids[count + 1], count + 7);
        const auto positions = frame->vertices | std::views::transform(&Kakshya::Vertex::position) | std::ranges::to<std::vector>();
        ASSERT_EQ(positions.size(), count + 2);
        EXPECT_EQ(positions[count], glm::vec3(0.25F, 0.5F, 0.75F));
        EXPECT_EQ(positions[count + 1], glm::vec3(-0.25F, -0.5F, -0.75F));
        ASSERT_EQ(frame->velocities.size(), count + 2);
        EXPECT_EQ(frame->velocities[count - 1], expected_velocities[0].back());
        EXPECT_EQ(frame->velocities[count], glm::vec3(0.0F));
        const auto ids = clusters_of(*frame);
        ASSERT_EQ(ids.size(), count + 2);
        EXPECT_EQ(ids[count], 1U);
        EXPECT_EQ(ids[count + 1], 2U);
    }

    TEST_F(NetworkCaptureDeviceTest, WithoutAReserveTheClusterIdsAreAsBefore)
    {
        make({ .cell_size = 0.5F, .density_color = true });
        ASSERT_EQ(buffer->get_state_bytes("hash_cluster_id"), physics->get_vertex_count() * sizeof(uint32_t));

        const auto frames = capture("plain.abc", 1);

        ASSERT_NE(frames, nullptr);
        const auto frame = frames->read(0);
        ASSERT_NE(frame, nullptr);
        EXPECT_EQ(clusters_of(*frame), physics->build_cluster_ids());
    }

    TEST_F(NetworkCaptureDeviceTest, AFieldWithNoHashWritesNoClusterIdsAndStillItsVelocities)
    {
        make({});
        ASSERT_FALSE(buffer->has_state("hash_cluster_id"));

        const auto frames = capture("no_hash.abc", 1);

        ASSERT_NE(frames, nullptr);
        const auto frame = frames->read(0);
        ASSERT_NE(frame, nullptr);
        EXPECT_TRUE(clusters_of(*frame).empty());
        EXPECT_EQ(frame->velocities, expected_velocities[0]);
    }

} // namespace
} // namespace MayaFlux::Test
