#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/io_roundtrip_support.hpp"
#include "../support/log_capture.hpp"
#include "../support/scoped_working_dir.hpp"

#include "MayaFlux/IO/Spatial/SpatialSequence.hpp"
#include "MayaFlux/Portal/Graphics/GraphicsUtils.hpp"

#ifdef MAYAFLUX_PLATFORM_WINDOWS
#include <windows.h>
#endif

#include <Alembic/Abc/All.h>
#include <Alembic/AbcCoreOgawa/All.h>
#include <Alembic/AbcGeom/All.h>
#if __has_include(<Alembic/AbcCoreHDF5/All.h>)
#include <Alembic/AbcCoreHDF5/All.h>
#define MAYAFLUX_TEST_HAS_ALEMBIC_HDF5 1
#endif

#ifdef MAYAFLUX_PLATFORM_WINDOWS
#ifdef ERROR
#undef ERROR
#endif
#ifdef PASSTHROUGH
#undef PASSTHROUGH
#endif
#ifdef STRICT
#undef STRICT
#endif
#ifdef IGNORE
#undef IGNORE
#endif
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#endif

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {
namespace {

    using Portal::Graphics::PrimitiveTopology;
    using RoundTrip::path_in_cwd;
    using Scope = Kakshya::SpatialScope;

    struct SpatialSequenceOwned {
        PrimitiveTopology topology { PrimitiveTopology::POINT_LIST };
        std::vector<glm::vec3> positions;
        std::vector<int32_t> counts;
        std::vector<uint64_t> ids;
        std::vector<glm::vec3> velocities;
        std::vector<Kakshya::SpatialAttribute> attributes;

        [[nodiscard]] IO::SpatialSample view() const
        {
            return {
                .topology = topology,
                .positions = positions,
                .vertex_counts_per_curve = counts,
                .ids = ids,
                .velocities = velocities,
                .attributes = attributes
            };
        }
    };

    std::vector<glm::vec3> spatial_sequence_points(size_t count, float offset = 0.0F)
    {
        std::vector<glm::vec3> out;
        out.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto f = static_cast<float>(i);
            out.emplace_back(f + offset, 0.5F * f, 0.25F - f);
        }
        return out;
    }

    std::vector<glm::vec3> sequence_positions_of(const Kakshya::SpatialData& frame)
    {
        return frame.vertices | std::views::transform(&Kakshya::Vertex::position) | std::ranges::to<std::vector>();
    }

    std::vector<float> spatial_sequence_floats(size_t count, float scale = 1.0F)
    {
        std::vector<float> out(count);
        for (size_t i = 0; i < count; ++i) {
            out[i] = scale * static_cast<float>(i + 1);
        }
        return out;
    }

    template <class T>
    Kakshya::SpatialAttribute spatial_sequence_attribute(const std::string& name, Scope scope, std::vector<T> values)
    {
        return { .name = name, .scope = scope, .values = Kakshya::DataVariant { std::move(values) } };
    }

    const Kakshya::SpatialAttribute* find_attribute(const Kakshya::SpatialData& frame, const std::string& name)
    {
        for (const auto& candidate : frame.attributes) {
            if (candidate.name == name) {
                return &candidate;
            }
        }
        return nullptr;
    }

    SpatialSequenceOwned cloud(size_t count, float offset = 0.0F)
    {
        SpatialSequenceOwned owned;
        owned.positions = spatial_sequence_points(count, offset);
        owned.ids.resize(count);
        std::iota(owned.ids.begin(), owned.ids.end(), uint64_t { 100 });
        owned.velocities = spatial_sequence_points(count, offset + 5.0F);
        owned.attributes = { spatial_sequence_attribute<float>("mass", Scope::Varying, spatial_sequence_floats(count)) };
        return owned;
    }

    SpatialSequenceOwned spatial_sequence_strips(const std::vector<int32_t>& counts)
    {
        SpatialSequenceOwned owned;
        owned.topology = PrimitiveTopology::LINE_STRIP;
        owned.counts = counts;
        owned.positions = spatial_sequence_points(static_cast<size_t>(std::accumulate(counts.begin(), counts.end(), 0)));
        return owned;
    }

    constexpr std::array<size_t, 3> k_sizes { 4, 5, 6 };

    class SpatialSequenceTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            LogCapture::install();
            LogCapture::clear();
        }

        static bool write_all(const std::string& path, const std::function<bool(IO::SpatialCache&)>& body)
        {
            IO::SpatialCache cache;
            if (!cache.open(path)) {
                ADD_FAILURE() << cache.get_last_error();
                return false;
            }
            const bool ok = body(cache);
            cache.close();
            return ok;
        }

        std::string write_growing_cloud(const std::string& name)
        {
            const auto path = path_in_cwd(name);
            const bool written = write_all(path, [](IO::SpatialCache& cache) {
                for (size_t s = 0; s < k_sizes.size(); ++s) {
                    if (!cache.write("swarm", cloud(k_sizes[s], static_cast<float>(s)).view())) {
                        return false;
                    }
                }
                return true;
            });
            EXPECT_TRUE(written);
            return path;
        }

        ScopedWorkingDir m_files;
    };

    TEST_F(SpatialSequenceTest, ASampleBecomesDataThatOutlivesWhatItBorrowed)
    {
        auto source = cloud(4);
        const auto data = source.view().to_data();

        source.positions.assign(4, glm::vec3(9.0F));
        source.ids.clear();
        source.velocities.clear();
        source.attributes.clear();

        EXPECT_EQ(data.topology, PrimitiveTopology::POINT_LIST);
        EXPECT_EQ(sequence_positions_of(data), spatial_sequence_points(4));
        EXPECT_EQ(data.ids, (std::vector<uint64_t> { 100, 101, 102, 103 }));
        EXPECT_EQ(data.velocities, spatial_sequence_points(4, 5.0F));
        ASSERT_EQ(data.attributes.size(), 1U);
        EXPECT_EQ(data.attributes.front().name, "mass");
        EXPECT_EQ(std::get<std::vector<float>>(data.attributes.front().values), spatial_sequence_floats(4));
    }

    TEST_F(SpatialSequenceTest, AStreamIsServedFrameByFrameAndTimedByTheArchive)
    {
        const auto path = write_growing_cloud("swarm.abc");

        const auto frames = IO::SpatialFileFrames::create(path);

        ASSERT_NE(frames, nullptr);
        EXPECT_EQ(frames->count(), 3U);
        EXPECT_EQ(frames->stream(), "swarm");
        EXPECT_EQ(frames->topology(), PrimitiveTopology::POINT_LIST);
        for (size_t i = 0; i < k_sizes.size(); ++i) {
            const auto frame = frames->read(i);
            ASSERT_NE(frame, nullptr) << i;
            EXPECT_EQ(sequence_positions_of(*frame), spatial_sequence_points(k_sizes[i], static_cast<float>(i))) << i;
            EXPECT_EQ(frame->ids.size(), k_sizes[i]) << i;
            EXPECT_EQ(frame->velocities.size(), k_sizes[i]) << i;
            EXPECT_TRUE(frame->vertex_counts_per_curve.empty()) << i;
            ASSERT_TRUE(frames->time_sampling().time(i).has_value()) << i;
            EXPECT_DOUBLE_EQ(*frames->time_sampling().time(i), static_cast<double>(i)) << i;
        }
        EXPECT_EQ(frames->time_sampling().floor_index(1.5, frames->count()), std::optional<size_t> { 1 });
    }

    TEST_F(SpatialSequenceTest, TimesSetForAStreamReachItsPositionsAndEveryAttribute)
    {
        const std::vector<Kinesis::TimeSampling> shapes {
            *Kinesis::TimeSampling::uniform(0.25, 2.0),
            *Kinesis::TimeSampling::uniform_rate({ 30000, 1001 }, 10),
            *Kinesis::TimeSampling::cyclic({ 0.0, 0.1 }, 1.0),
            *Kinesis::TimeSampling::acyclic({ -1.0, 0.5, 0.75, 9.0 })
        };

        for (size_t shape = 0; shape < shapes.size(); ++shape) {
            const auto& times = shapes[shape];
            const auto path = path_in_cwd("timed_" + std::to_string(shape) + ".abc");
            ASSERT_TRUE(write_all(path, [&times](IO::SpatialCache& cache) {
                bool ok = cache.set_times("points", times) && cache.set_times("lines", times);
                for (size_t s = 0; s < 4; ++s) {
                    auto points = cloud(3 + s);
                    points.attributes.push_back(spatial_sequence_attribute<glm::vec4>("tangent", Scope::Varying,
                        std::vector<glm::vec4>(3 + s, glm::vec4(1.0F))));
                    ok = ok && cache.write("points", points.view());
                    ok = ok && cache.write("lines", spatial_sequence_strips({ 2, 3 }).view());
                }
                return ok;
            }));

            for (const auto* stream : { "points", "lines" }) {
                const auto frames = IO::SpatialFileFrames::create(path, stream);
                ASSERT_NE(frames, nullptr) << stream << " shape " << shape;
                ASSERT_EQ(frames->count(), 4U);
                for (size_t i = 0; i < 4; ++i) {
                    EXPECT_NEAR(*frames->time_sampling().time(i), *times.time(i), 1e-9) << stream << " shape " << shape << " sample " << i;
                }
            }

            Alembic::Abc::IArchive archive(Alembic::AbcCoreOgawa::ReadArchive(), path);
            Alembic::AbcGeom::IPoints points(archive.getTop(), "points");
            auto attributes = points.getSchema().getArbGeomParams();
            const Alembic::AbcGeom::IFloatGeomParam mass(attributes, "mass");
            const Alembic::AbcGeom::IFloatGeomParam tangent(attributes, "tangent");
            const auto velocities = points.getSchema().getVelocitiesProperty();
            ASSERT_EQ(mass.getNumSamples(), 4U);
            ASSERT_EQ(tangent.getNumSamples(), 4U);
            ASSERT_EQ(velocities.getNumSamples(), 4U);
            for (size_t i = 0; i < 4; ++i) {
                const auto index = static_cast<Alembic::Abc::index_t>(i);
                EXPECT_NEAR(mass.getTimeSampling()->getSampleTime(index), *times.time(i), 1e-9) << "mass, shape " << shape << " sample " << i;
                EXPECT_NEAR(tangent.getTimeSampling()->getSampleTime(index), *times.time(i), 1e-9) << "tangent, shape " << shape << " sample " << i;
                EXPECT_NEAR(velocities.getTimeSampling()->getSampleTime(index), *times.time(i), 1e-9) << "velocities, shape " << shape << " sample " << i;
            }
        }
    }

    TEST_F(SpatialSequenceTest, TimesOfOneStreamLeaveTheOthersASecondApart)
    {
        const auto path = path_in_cwd("mixed.abc");
        ASSERT_TRUE(write_all(path, [](IO::SpatialCache& cache) {
            bool ok = cache.set_times("fast", *Kinesis::TimeSampling::uniform(0.1));
            for (size_t s = 0; s < 3; ++s) {
                ok = ok && cache.write("fast", cloud(3).view()) && cache.write("plain", cloud(3).view());
            }
            return ok;
        }));

        const auto fast = IO::SpatialFileFrames::create(path, "fast");
        const auto plain = IO::SpatialFileFrames::create(path, "plain");

        ASSERT_NE(fast, nullptr);
        ASSERT_NE(plain, nullptr);
        EXPECT_DOUBLE_EQ(*fast->time_sampling().time(2), 0.2);
        EXPECT_DOUBLE_EQ(*plain->time_sampling().time(2), 2.0);
    }

    TEST_F(SpatialSequenceTest, TimesAfterTheFirstSampleAreRefusedAndChangeNothing)
    {
        const auto path = path_in_cwd("late.abc");
        ASSERT_TRUE(write_all(path, [](IO::SpatialCache& cache) {
            bool ok = cache.write("swarm", cloud(3).view());
            EXPECT_FALSE(cache.set_times("swarm", *Kinesis::TimeSampling::uniform(0.1)));
            EXPECT_FALSE(cache.get_last_error().empty());
            EXPECT_FALSE(cache.times("swarm").has_value());
            return ok && cache.write("swarm", cloud(3).view());
        }));

        const auto frames = IO::SpatialFileFrames::create(path);
        ASSERT_NE(frames, nullptr);
        EXPECT_DOUBLE_EQ(*frames->time_sampling().time(1), 1.0);
    }

    TEST_F(SpatialSequenceTest, ASamplePastTheEndOfItsTimesIsRefusedAndTheRestSurvive)
    {
        const auto path = path_in_cwd("short.abc");
        ASSERT_TRUE(write_all(path, [](IO::SpatialCache& cache) {
            bool ok = cache.set_times("swarm", *Kinesis::TimeSampling::acyclic({ 0.0, 0.5 }));
            ok = ok && cache.write("swarm", cloud(3).view()) && cache.write("swarm", cloud(4).view());
            const LogCapture log;
            EXPECT_FALSE(cache.write("swarm", cloud(5).view()));
            return ok;
        }));

        const auto frames = IO::SpatialFileFrames::create(path);
        ASSERT_NE(frames, nullptr);
        EXPECT_EQ(frames->count(), 2U);
        EXPECT_DOUBLE_EQ(*frames->time_sampling().time(1), 0.5);
        ASSERT_NE(frames->read(1), nullptr);
    }

    TEST_F(SpatialSequenceTest, TimesDoNotCarryOverToTheNextArchiveOfACache)
    {
        const auto first = path_in_cwd("first.abc");
        const auto second = path_in_cwd("second.abc");
        IO::SpatialCache cache;
        ASSERT_TRUE(cache.open(first));
        ASSERT_TRUE(cache.set_times("swarm", *Kinesis::TimeSampling::uniform(0.1)));
        ASSERT_TRUE(cache.write("swarm", cloud(3).view()));
        cache.close();
        ASSERT_TRUE(cache.open(second));
        ASSERT_TRUE(cache.write("swarm", cloud(3).view()));
        ASSERT_TRUE(cache.write("swarm", cloud(3).view()));
        cache.close();

        const auto frames = IO::SpatialFileFrames::create(second);
        ASSERT_NE(frames, nullptr);
        EXPECT_DOUBLE_EQ(*frames->time_sampling().time(1), 1.0);
    }

    TEST_F(SpatialSequenceTest, GivenTimesReplaceTheFilesAndLeaveTheFramesAlone)
    {
        const auto path = write_growing_cloud("swarm.abc");
        const auto times = *Kinesis::TimeSampling::uniform(1.0 / 30.0, 4.0);

        const auto frames = IO::SpatialFileFrames::create(path, {}, times);
        const auto container = IO::open_spatial_sequence(path, {}, times);
        const auto as_recorded = IO::SpatialFileFrames::create(path);

        ASSERT_NE(frames, nullptr);
        ASSERT_NE(container, nullptr);
        ASSERT_NE(as_recorded, nullptr);
        EXPECT_EQ(frames->time_sampling(), times);
        EXPECT_EQ(frames->count(), k_sizes.size());
        for (size_t i = 0; i < k_sizes.size(); ++i) {
            const auto frame = frames->read(i);
            ASSERT_NE(frame, nullptr) << i;
            EXPECT_EQ(sequence_positions_of(*frame), spatial_sequence_points(k_sizes[i], static_cast<float>(i))) << i;
        }
        EXPECT_DOUBLE_EQ(*as_recorded->time_sampling().time(2), 2.0);
    }

    TEST_F(SpatialSequenceTest, GivenTimesMustReachTheLastSample)
    {
        const auto path = write_growing_cloud("swarm.abc");

        {
            const LogCapture log;
            EXPECT_EQ(IO::SpatialFileFrames::create(path, {}, Kinesis::TimeSampling::acyclic({ 0.0, 0.5 })), nullptr);
            EXPECT_EQ(IO::open_spatial_sequence(path, {}, Kinesis::TimeSampling::acyclic({ 0.0, 0.5 })), nullptr);
        }
        EXPECT_NE(IO::SpatialFileFrames::create(path, {}, Kinesis::TimeSampling::acyclic({ 0.0, 0.5, 0.6 })), nullptr);
        EXPECT_NE(IO::SpatialFileFrames::create(path, {}, Kinesis::TimeSampling::acyclic({ 0.0, 0.5, 0.6, 8.0 })), nullptr);
    }

    TEST_F(SpatialSequenceTest, ACurvesStreamKeepsItsCountsAndHasNoIds)
    {
        const auto path = path_in_cwd("curves.abc");
        const auto source = spatial_sequence_strips({ 3, 4, 2 });
        ASSERT_TRUE(write_all(path, [&](IO::SpatialCache& cache) { return cache.write("web", source.view()); }));

        const auto frames = IO::SpatialFileFrames::create(path);

        ASSERT_NE(frames, nullptr);
        EXPECT_EQ(frames->topology(), PrimitiveTopology::LINE_STRIP);
        const auto frame = frames->read(0);
        ASSERT_NE(frame, nullptr);
        EXPECT_EQ(frame->topology, PrimitiveTopology::LINE_STRIP);
        EXPECT_EQ(frame->vertex_counts_per_curve, (std::vector<int32_t> { 3, 4, 2 }));
        EXPECT_EQ(sequence_positions_of(*frame), source.positions);
        EXPECT_TRUE(frame->ids.empty());
        EXPECT_TRUE(frame->velocities.empty());
    }

    TEST_F(SpatialSequenceTest, TheLargestFrameOfAStreamIsFoundWithoutReadingAny)
    {
        const auto frames = IO::SpatialFileFrames::create(write_growing_cloud("swarm.abc"));
        ASSERT_NE(frames, nullptr);

        EXPECT_EQ(frames->max_vertex_count(), std::optional<uint32_t> { 6 });
        EXPECT_EQ(frames->max_vertex_count(), std::optional<uint32_t> { 6 });
    }

    TEST_F(SpatialSequenceTest, TheLargestFrameOfACurvesStreamCountsEveryCurve)
    {
        const auto path = path_in_cwd("curves_max.abc");
        ASSERT_TRUE(write_all(path, [&](IO::SpatialCache& cache) {
            return cache.write("web", spatial_sequence_strips({ 3, 4 }).view()) && cache.write("web", spatial_sequence_strips({ 5, 5, 5 }).view())
                && cache.write("web", spatial_sequence_strips({ 2 }).view());
        }));

        const auto frames = IO::SpatialFileFrames::create(path);

        ASSERT_NE(frames, nullptr);
        EXPECT_EQ(frames->max_vertex_count(), std::optional<uint32_t> { 15 });
    }

    TEST_F(SpatialSequenceTest, AStreamWithNoAttributesGivesFramesWithNone)
    {
        const auto path = path_in_cwd("bare.abc");
        SpatialSequenceOwned bare;
        bare.positions = spatial_sequence_points(3);
        ASSERT_TRUE(write_all(path, [&](IO::SpatialCache& cache) { return cache.write("bare", bare.view()); }));

        const auto frames = IO::SpatialFileFrames::create(path);

        ASSERT_NE(frames, nullptr);
        const auto frame = frames->read(0);
        ASSERT_NE(frame, nullptr);
        EXPECT_EQ(sequence_positions_of(*frame), spatial_sequence_points(3));
        EXPECT_TRUE(frame->attributes.empty());
        EXPECT_TRUE(frame->ids.empty());
    }

    TEST_F(SpatialSequenceTest, ConstantAndUniformAttributesKeepTheirScope)
    {
        const auto path = path_in_cwd("scopes.abc");
        auto source = cloud(4);
        source.attributes = {
            spatial_sequence_attribute<float>("mass", Scope::Varying, spatial_sequence_floats(4)),
            spatial_sequence_attribute<float>("gravity", Scope::Constant, { 9.5F }),
            spatial_sequence_attribute<float>("group", Scope::Uniform, { 3.0F }),
        };
        ASSERT_TRUE(write_all(path, [&](IO::SpatialCache& cache) { return cache.write("scoped", source.view()); }));

        const auto frames = IO::SpatialFileFrames::create(path);

        ASSERT_NE(frames, nullptr);
        const auto frame = frames->read(0);
        ASSERT_NE(frame, nullptr);
        const auto* mass = find_attribute(*frame, "mass");
        const auto* gravity = find_attribute(*frame, "gravity");
        const auto* group = find_attribute(*frame, "group");
        ASSERT_NE(mass, nullptr);
        ASSERT_NE(gravity, nullptr);
        ASSERT_NE(group, nullptr);
        EXPECT_EQ(mass->scope, Scope::Varying);
        EXPECT_EQ(std::get<std::vector<float>>(mass->values), spatial_sequence_floats(4));
        EXPECT_EQ(gravity->scope, Scope::Constant);
        EXPECT_EQ(std::get<std::vector<float>>(gravity->values), std::vector<float> { 9.5F });
        EXPECT_EQ(group->scope, Scope::Uniform);
        EXPECT_EQ(std::get<std::vector<float>>(group->values), std::vector<float> { 3.0F });
    }

    TEST_F(SpatialSequenceTest, AContainerServesTheSameFramesAsItsSource)
    {
        const auto path = write_growing_cloud("container.abc");

        const auto container = IO::open_spatial_sequence(path);

        ASSERT_NE(container, nullptr);
        EXPECT_EQ(container->count(), 3U);
        EXPECT_EQ(container->get_num_frames(), 3U);
        for (size_t i = 0; i < k_sizes.size(); ++i) {
            const auto frame = container->read(i);
            ASSERT_NE(frame, nullptr) << i;
            EXPECT_EQ(std::views::transform(frame->vertices, &Kakshya::Vertex::position).size(), k_sizes[i]) << i;
        }
        EXPECT_EQ(container->read(3), nullptr);
    }

    TEST_F(SpatialSequenceTest, AFileWithSeveralStreamsNeedsOneNamed)
    {
        const auto path = path_in_cwd("streams.abc");
        const auto first = cloud(4);
        const auto second = cloud(7);
        ASSERT_TRUE(write_all(path, [&](IO::SpatialCache& cache) {
            return cache.write("first", first.view()) && cache.write("second", second.view());
        }));

        EXPECT_EQ(IO::SpatialFileFrames::create(path), nullptr);
        EXPECT_EQ(IO::SpatialFileFrames::create(path, "missing"), nullptr);

        const auto chosen = IO::SpatialFileFrames::create(path, "second");
        ASSERT_NE(chosen, nullptr);
        EXPECT_EQ(chosen->stream(), "second");
        ASSERT_NE(chosen->read(0), nullptr);
        EXPECT_EQ(std::views::transform(chosen->read(0)->vertices, &Kakshya::Vertex::position).size(), 7U);
    }

    TEST_F(SpatialSequenceTest, AFileThatCannotBeOpenedGivesNothingAndSaysWhy)
    {
        EXPECT_EQ(IO::SpatialFileFrames::create(path_in_cwd("absent.abc")), nullptr);

        const auto plain = path_in_cwd("plain.abc");
        std::ofstream(plain) << "not an archive";
        EXPECT_EQ(IO::SpatialFileFrames::create(plain), nullptr);
        EXPECT_EQ(IO::open_spatial_sequence(plain), nullptr);

        EXPECT_FALSE(LogCapture::messages().empty());
    }

    TEST_F(SpatialSequenceTest, ReadingAnIndexAgainSharesTheFrameWhileSomeoneHoldsIt)
    {
        const auto path = write_growing_cloud("shared.abc");
        const auto frames = IO::SpatialFileFrames::create(path);
        ASSERT_NE(frames, nullptr);

        auto held = frames->read(1);
        const auto again = frames->read(1);

        ASSERT_NE(held, nullptr);
        EXPECT_EQ(held, again);
        EXPECT_EQ(frames->read(3), nullptr);

        const auto expected = sequence_positions_of(*held);
        held.reset();
        const auto reread = frames->read(1);
        ASSERT_NE(reread, nullptr);
        EXPECT_EQ(sequence_positions_of(*reread), expected);
    }

    TEST_F(SpatialSequenceTest, SeveralThreadsReadDifferentFramesAndEachGetsItsOwn)
    {
        const auto path = write_growing_cloud("threads.abc");
        const auto frames = IO::SpatialFileFrames::create(path);
        ASSERT_NE(frames, nullptr);

        std::atomic<int> wrong { 0 };
        std::vector<std::thread> readers;
        readers.reserve(4);
        for (size_t t = 0; t < 4; ++t) {
            readers.emplace_back([&frames, &wrong, t] {
                for (size_t pass = 0; pass < 50; ++pass) {
                    const size_t index = (t + pass) % k_sizes.size();
                    const auto frame = frames->read(index);
                    if (!frame || sequence_positions_of(*frame) != spatial_sequence_points(k_sizes[index], static_cast<float>(index))) {
                        ++wrong;
                    }
                }
            });
        }
        for (auto& reader : readers) {
            reader.join();
        }

        EXPECT_EQ(wrong.load(), 0);
    }

#ifdef MAYAFLUX_TEST_HAS_ALEMBIC_HDF5
    TEST_F(SpatialSequenceTest, AnHdf5ArchiveIsServedLikeAnOgawaOne)
    {
        const auto path = path_in_cwd("cloud.abc");
        {
            using namespace Alembic::AbcGeom;
            OArchive archive(Alembic::AbcCoreHDF5::WriteArchive(), path);
            OPoints cloud_object(archive.getTop(), "cloud");
            for (size_t s = 0; s < 2; ++s) {
                const std::vector<V3f> positions(3 + s, V3f(static_cast<float>(s), 1.0F, 2.0F));
                const std::vector<uint64_t> ids(3 + s, 7);
                cloud_object.getSchema().set(OPointsSchema::Sample(
                    P3fArraySample(positions.data(), positions.size()),
                    UInt64ArraySample(ids.data(), ids.size())));
            }
        }

        const auto frames = IO::SpatialFileFrames::create(path, "cloud");

        ASSERT_NE(frames, nullptr);
        EXPECT_EQ(frames->count(), 2U);
        ASSERT_NE(frames->read(1), nullptr);
        EXPECT_EQ(std::views::transform(frames->read(1)->vertices, &Kakshya::Vertex::position).size(), 4U);
        EXPECT_EQ(frames->read(1)->ids, std::vector<uint64_t>(4, 7));
    }
#endif

} // namespace
} // namespace MayaFlux::Test
