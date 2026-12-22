#include "MayaFlux/Yantra/Workflows/Granular/Grains.hpp"
#include "../../support/audio_container.hpp"

#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Yantra/Workflows/Common/Audio/AudioSourceUtils.hpp"

#include <gtest/gtest.h>
#include "../../support/test_metadata.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::Granular::GrainOrder;
    using Yantra::Granular::GrainSequence;
    using Yantra::Granular::GrainSorterConfig;
    using GrainChain = Yantra::Granular::Grains;
    using Yantra::Granular::ScatterTransformerConfig;

    constexpr uint32_t k_grains_rate = 1000;

    /** Each frame holds its own index, so any sample names where it was read from. */
    std::shared_ptr<Kakshya::SoundFileContainer> grains_indexed_sound(size_t frames)
    {
        std::vector<double> data(frames);
        for (size_t i = 0; i < frames; ++i) {
            data[i] = static_cast<double>(i);
        }
        return make_audio_container(data, k_grains_rate);
    }

    Kakshya::RegionGroup grains_spans(const std::vector<std::pair<uint64_t, uint64_t>>& spans)
    {
        Kakshya::RegionGroup group("given");
        for (const auto& [first, last] : spans) {
            group.add_region(Kakshya::Region::audio_span(first, last, 0, 0));
        }
        return group;
    }

    std::vector<double> grains_heard(const std::shared_ptr<Kakshya::DynamicSoundStream>& stream, uint32_t channel = 0)
    {
        std::vector<double> out(Yantra::Common::frames_in(*stream));
        stream->get_channel_frames(std::span<double>(out), channel, 0);
        return out;
    }

    std::vector<uint64_t> grains_starts(const Yantra::Datum<Kakshya::RegionGroup>& found)
    {
        std::vector<uint64_t> out;
        for (const auto& region : found.data.regions) {
            out.push_back(region.start_coordinates[0]);
        }
        return out;
    }

    GrainSorterConfig grains_walk(uint32_t count, uint64_t seed)
    {
        GrainSorterConfig config;
        config.method = GrainOrder::WALK;
        config.count = count;
        config.seed = seed;
        return config;
    }

    TEST(GrainsWayInTest, AStageOutOfOrderThrowsWhereItIsAdded)
    {
        const auto sound = grains_indexed_sound(40);

        EXPECT_THROW(GrainChain(sound).order(grains_walk(2, 1)), std::logic_error) << "nothing to order before a cut";
        EXPECT_THROW(GrainChain(sound).joined(), std::logic_error) << "nothing to sound before a cut";
        EXPECT_THROW(GrainChain(sound).windows(10, 10).windows(5, 5), std::logic_error) << "a second cut";
        EXPECT_THROW(GrainChain(sound).windows(10, 10).joined().order(grains_walk(2, 1)), std::logic_error)
            << "a stage after the sounding one";
        EXPECT_THROW(GrainChain(sound).windows(10, 10).joined().spaced(0.01), std::logic_error) << "a second sounding";
        EXPECT_THROW(GrainChain(Yantra::RegionGroupIO { grains_spans({ { 0, 9 } }), sound }).windows(10, 10), std::logic_error)
            << "grains already cut are not cut again";
    }

    TEST(GrainsWayInTest, SettingsAreRefusedWhereTheyAreAdded)
    {
        const auto sound = grains_indexed_sound(40);

        EXPECT_THROW(GrainChain(sound).windows(0, 1), std::invalid_argument);
        EXPECT_THROW(GrainChain(sound).windows(10, 0), std::invalid_argument);
        EXPECT_THROW(GrainChain(sound).windows(10, 11), std::invalid_argument);
        EXPECT_THROW(GrainChain(sound).windows(10, 10).spaced(-0.001), std::invalid_argument);
        EXPECT_THROW(GrainChain(sound).windows(10, 10).spaced(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
        EXPECT_THROW(GrainChain(sound).windows(10, 10).spaced(std::numeric_limits<double>::infinity()), std::invalid_argument);

        auto no_stride = grains_walk(2, 1);
        no_stride.method = GrainOrder::THIN;
        no_stride.stride = 0;
        EXPECT_THROW(GrainChain(sound).windows(10, 10).order(no_stride), std::invalid_argument) << "GrainSorter's own refusal, at the call";

        Yantra::RegionSelectorConfig nothing_measured;
        nothing_measured.measures.clear();
        EXPECT_THROW(GrainChain(sound).windows(10, 10).select(nothing_measured), std::invalid_argument);

        EXPECT_THROW(GrainChain(std::shared_ptr<Kakshya::SignalSourceContainer> {}), std::invalid_argument);
    }

    TEST(GrainsWayInTest, RefusedStagesLeaveTheChainAsItWas)
    {
        const auto sound = grains_indexed_sound(40);
        GrainChain chain(sound);
        chain.windows(10, 10);
        EXPECT_THROW(chain.spaced(-1.0), std::invalid_argument);

        const auto heard = grains_heard(chain.joined().to_stream());

        ASSERT_EQ(heard.size(), 40U) << "the refused spacing added no stage, so joined() still applies";
        EXPECT_DOUBLE_EQ(heard[39], 39.0);
    }

    TEST(GrainsWayInTest, NothingSoundedHasNoAnswerAndFoundNeedsACut)
    {
        const auto sound = grains_indexed_sound(40);
        const auto work = std::make_shared<Parallel::AsyncGroup<>>();
        bool called = false;

        EXPECT_THROW((void)GrainChain(sound).found(), std::logic_error);
        EXPECT_THROW((void)GrainChain(sound).windows(10, 10).to_stream(), std::logic_error);
        EXPECT_THROW((void)GrainChain(sound).windows(10, 10).to_container(), std::logic_error);
        EXPECT_THROW(GrainChain(sound).windows(10, 10).to_stream_async(work,
                         [&called](std::shared_ptr<Kakshya::DynamicSoundStream>) { called = true; }),
            std::logic_error);
        work->drain();
        EXPECT_FALSE(called);
    }

    TEST(GrainsWayInTest, WindowsStartEveryHopFramesWhateverTheRatio)
    {
        const auto sound = grains_indexed_sound(1000);

        for (const auto& [size, hop] : { std::pair<uint32_t, uint32_t> { 10, 3 }, { 100, 7 }, { 330, 110 }, { 49, 49 }, { 1000, 1 } }) {
            const auto found = GrainChain(sound).windows(size, hop).found();

            std::vector<uint64_t> wanted;
            for (uint64_t start = 0; start + size <= 1000; start += hop) {
                wanted.push_back(start);
            }
            EXPECT_EQ(grains_starts(found), wanted) << size << " every " << hop;
            for (const auto& region : found.data.regions) {
                EXPECT_EQ(region.end_coordinates[0] - region.start_coordinates[0] + 1, size);
            }
        }
    }

    TEST(GrainsWayInTest, AnInterleavedSoundIsCutInFramesOverEveryChannel)
    {
        std::vector<double> left(20);
        std::vector<double> right(20);
        for (size_t i = 0; i < 20; ++i) {
            left[i] = static_cast<double>(i);
            right[i] = -static_cast<double>(i);
        }
        const auto sound = make_audio_container({ left, right }, k_grains_rate, Kakshya::OrganizationStrategy::INTERLEAVED);

        const auto found = GrainChain(sound).windows(10, 10).found();

        ASSERT_EQ(found.data.regions.size(), 2U) << "20 frames are two windows of 10, not four of 40 interleaved samples";
        EXPECT_EQ(found.data.regions[1].start_coordinates[0], 10U);
        EXPECT_EQ(found.data.regions[1].end_coordinates[0], 19U);
        EXPECT_EQ(found.data.regions[0].end_coordinates[1], 1U) << "each window spans both channels";

        const auto stream = GrainChain(sound).windows(10, 10).joined().to_stream();
        const auto heard_left = grains_heard(stream, 0);
        const auto heard_right = grains_heard(stream, 1);
        ASSERT_EQ(heard_left.size(), 20U);
        EXPECT_DOUBLE_EQ(heard_left[13], 13.0);
        EXPECT_DOUBLE_EQ(heard_right[13], -13.0);
    }

    TEST(GrainsWayInTest, JoinedGrainsAreTheirOwnSamplesEndToEndInTheOrderGiven)
    {
        const auto sound = grains_indexed_sound(40);
        const Yantra::RegionGroupIO given { grains_spans({ { 20, 29 }, { 0, 4 }, { 30, 32 } }), sound };

        const auto heard = grains_heard(GrainChain(given).joined().to_stream());

        const std::vector<double> wanted { 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 0, 1, 2, 3, 4, 30, 31, 32 };
        EXPECT_EQ(heard, wanted);
    }

    TEST(GrainsWayInTest, SpacedGrainsStartEverySpacingAndSumWhereTheyOverlap)
    {
        const auto sound = make_audio_container(std::vector<double>(30, 1.0), k_grains_rate);
        ScatterTransformerConfig flat;
        flat.shape = { 1.0 };

        const auto heard = grains_heard(GrainChain(sound).windows(10, 10).spaced(0.005, flat).to_stream());

        ASSERT_EQ(heard.size(), 20U) << "starts at 0, 5 and 10 frames, the last reaching 20";
        EXPECT_DOUBLE_EQ(heard[0], 1.0);
        EXPECT_DOUBLE_EQ(heard[7], 2.0);
        EXPECT_DOUBLE_EQ(heard[12], 2.0);
        EXPECT_DOUBLE_EQ(heard[17], 1.0);
    }

    TEST(GrainsWayInTest, EveryRunStartsFromTheSameSettingsNotFromTheRunBefore)
    {
        const auto sound = grains_indexed_sound(80);
        GrainChain chain(sound);
        chain.windows(10, 10).order(grains_walk(12, 7));

        const auto first = chain.found();
        const auto second = chain.found();
        const auto* first_taken = first.facets.get<GrainSequence>();
        const auto* second_taken = second.facets.get<GrainSequence>();

        ASSERT_NE(first_taken, nullptr);
        ASSERT_NE(second_taken, nullptr);
        EXPECT_EQ(first_taken->taken, second_taken->taken) << "a walk drawn again from its seed, not continued";

        chain.joined();
        const auto once = grains_heard(chain.to_stream());
        EXPECT_EQ(once, grains_heard(chain.to_stream()));
    }

    TEST(GrainsWayInTest, TheGrammarGivenIsWhatTheEndingsRun)
    {
        const auto sound = grains_indexed_sound(60);
        GrainChain chain(sound);
        chain.windows(10, 5).order(grains_walk(8, 3)).joined();

        const auto grammar = chain.grammar();
        const auto by_hand = grammar->process<std::vector<Kakshya::DataVariant>>(Yantra::ContainerIO { sound }, grammar->signature());

        EXPECT_EQ(Yantra::Common::planar_of(by_hand).front(), grains_heard(chain.to_stream()));
    }

    TEST(GrainsWayInTest, GrainsWithNoStageAreFoundAsGiven)
    {
        const auto sound = grains_indexed_sound(40);
        const Yantra::RegionGroupIO given { grains_spans({ { 30, 39 }, { 0, 9 } }), sound };

        const auto found = GrainChain(given).found();

        EXPECT_EQ(grains_starts(found), (std::vector<uint64_t> { 30, 0 }));
        EXPECT_EQ(found.get_container(), given.get_container());
    }

    TEST(GrainsWayInTest, GrainsLyingInNoSoundCannotBeSounded)
    {
        const Yantra::RegionGroupIO bare { grains_spans({ { 0, 9 } }) };

        EXPECT_THROW((void)GrainChain(bare).joined().to_stream(), std::runtime_error);
    }

    TEST(GrainsWayInTest, ARunOffTheThreadHandsBackWhatTheSameRunHereGives)
    {
        const auto sound = grains_indexed_sound(60);
        GrainChain chain(sound);
        chain.windows(10, 10).order(grains_walk(6, 11)).joined();

        std::vector<std::exception_ptr> failures;
        const auto work = std::make_shared<Parallel::AsyncGroup<>>([&failures](std::exception_ptr failure) { failures.push_back(failure); });
        std::shared_ptr<Kakshya::DynamicSoundStream> handed;
        std::shared_ptr<Kakshya::SoundFileContainer> contained;
        chain.to_stream_async(work, [&handed](std::shared_ptr<Kakshya::DynamicSoundStream> stream) { handed = std::move(stream); });
        chain.to_container_async(work, [&contained](std::shared_ptr<Kakshya::SoundFileContainer> made) { contained = std::move(made); });

        bool called = false;
        GrainChain(Yantra::RegionGroupIO { grains_spans({ { 0, 9 } }) }).joined().to_stream_async(work,
            [&called](std::shared_ptr<Kakshya::DynamicSoundStream>) { called = true; });
        work->drain();

        ASSERT_NE(handed, nullptr);
        ASSERT_NE(contained, nullptr);
        EXPECT_EQ(grains_heard(handed), grains_heard(chain.to_stream()));
        EXPECT_EQ(contained->get_num_frames(), Yantra::Common::frames_in(*handed));
        EXPECT_FALSE(called) << "a run that throws hands nothing back";
        EXPECT_EQ(failures.size(), 1U) << "its exception reaches the group";
    }

}
}
