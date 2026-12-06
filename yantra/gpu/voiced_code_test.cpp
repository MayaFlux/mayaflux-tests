#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Portal/Forma/Forma.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"
#include "MayaFlux/Portal/Graphics/ImageTarget.hpp"
#include "MayaFlux/Yantra/Analyzers/EnergyAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/SpectralAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/StatisticalAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/WaveformAnalyzer.hpp"
#include "MayaFlux/Yantra/Transformers/SpectralTransformer.hpp"
#include "MayaFlux/Yantra/Transformers/TemporalTransformer.hpp"
#include "MayaFlux/Yantra/Workflows/Common/AudioPlayer.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/GranularWorkflow.hpp"
#include "MayaFlux/Yantra/Workflows/Voiced/VoicedWorkflow.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::Voiced::VoicedWorkflow;
    using Held = std::shared_ptr<Yantra::Common::AudioSource>;

    constexpr uint64_t k_length = 8192;

    class VoicedCodeTest : public FormaRigTest {
    protected:
        void SetUp() override
        {
            FormaRigTest::SetUp();
            if (IsSkipped())
                return;

            Portal::Graphics::get_render_flow().shutdown();
            ASSERT_TRUE(Portal::Graphics::get_render_flow().initialize());
            Portal::Graphics::get_compute_press().shutdown();
            ASSERT_TRUE(Portal::Graphics::get_compute_press().initialize());
            Portal::Forma::shutdown();

            options.pitch_weights = "data/tensors/none/missing.pt";
            voiced = std::make_unique<VoicedWorkflow>(frames.scheduler, buffer_manager, options);
        }

        void TearDown() override
        {
            voiced.reset();
            FormaRigTest::TearDown();
            if (!IsSkipped()) {
                Portal::Graphics::get_compute_press().shutdown();
                Portal::Graphics::get_render_flow().shutdown();
            }
        }

        /** Sample n of channel c is (n + 1) / k_length, negated on odd channels. */
        static std::shared_ptr<Kakshya::DynamicSoundStream> ramp(uint32_t channels = 1)
        {
            std::vector<std::vector<double>> data(channels, std::vector<double>(k_length));
            for (uint32_t c = 0; c < channels; ++c) {
                for (uint64_t n = 0; n < k_length; ++n) {
                    data[c][n] = (c % 2 ? -1.0 : 1.0) * static_cast<double>(n + 1) / k_length;
                }
            }
            auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, channels);
            stream->write_frames(std::vector<std::span<const double>>(data.begin(), data.end()), 0);
            return stream;
        }

        static std::vector<double> channel(const Held& source, uint32_t index = 0)
        {
            std::vector<double> out(source->length);
            source->stream->get_channel_frames(std::span<double>(out), index, 0);
            return out;
        }

        static double step(uint64_t n) { return static_cast<double>(n + 1) / k_length; }

        static std::shared_ptr<Yantra::SpectralTransformerConfig> spectral_of(const Kakshya::Region& region)
        {
            return std::get<0>(region.get<std::vector<Yantra::Common::EditConfig>>()->front());
        }

        static Kakshya::Region frames_of(uint64_t first, uint64_t end)
        {
            return Kakshya::Region::audio_span(first, end - 1, 0, 0);
        }

        static Yantra::DataIO channels_answer(std::vector<std::vector<double>> channels)
        {
            return Yantra::DataIO { std::vector<Kakshya::DataVariant>(channels.begin(), channels.end()) };
        }

        static constexpr uint64_t k_tone_length = 16384;
        static constexpr double k_rate = 48000.0;

        static double low_tone(uint64_t n) { return 0.5 * std::sin(2.0 * std::numbers::pi * 440.0 * static_cast<double>(n) / k_rate); }
        static double high_tone(uint64_t n) { return 0.25 * std::sin(2.0 * std::numbers::pi * 3000.0 * static_cast<double>(n) / k_rate); }

        /** A 440 Hz tone with a 3 kHz tone over it, the same in every channel. */
        static std::shared_ptr<Kakshya::DynamicSoundStream> tones(uint32_t channels = 1, bool with_high = true)
        {
            std::vector<double> one(k_tone_length);
            for (uint64_t n = 0; n < k_tone_length; ++n) {
                one[n] = low_tone(n) + (with_high ? high_tone(n) : 0.0);
            }
            auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, channels);
            const std::vector<std::span<const double>> given(channels, std::span<const double>(one));
            stream->write_frames(given, 0);
            return stream;
        }

        static constexpr uint64_t k_band_first = 56;
        static constexpr uint64_t k_band_end = 73;

        Yantra::Voiced::VoicedOptions options;
        std::unique_ptr<VoicedWorkflow> voiced;
    };

    TEST_F(VoicedCodeTest, ItHoldsMarksAndPlaysWithNoViewAndNoForma)
    {
        ASSERT_FALSE(Portal::Forma::is_initialized());
        const auto take = voiced->add(ramp(), "take");

        ASSERT_NE(take, nullptr);
        EXPECT_FALSE(voiced->has_view());
        ASSERT_EQ(voiced->sources(), std::vector<Held> { take });
        EXPECT_EQ(voiced->active(), take);

        voiced->select(100, 300);
        voiced->mark();
        ASSERT_NE(take->marked, nullptr);
        ASSERT_EQ(take->marked->regions.size(), 1U);
        voiced->erase();
        EXPECT_TRUE(take->marked->regions.empty());

        const auto voice = take->add_voice({ 0, 4096 });
        ASSERT_TRUE(voice.has_value());
        take->play_voice(*voice);
        EXPECT_TRUE(take->voice_sounding(*voice));
        voiced->stop_all();
        EXPECT_FALSE(take->voice_sounding(*voice));

        EXPECT_EQ(voiced->view(take), nullptr);
        EXPECT_EQ(voiced->operations(), nullptr);
        EXPECT_EQ(voiced->apply_operation(), nullptr);
        EXPECT_EQ(voiced->capture(), nullptr);
        EXPECT_TRUE(voiced->records().trees.empty());
        EXPECT_THROW(static_cast<void>(voiced->surface()), std::runtime_error);
        EXPECT_THROW(voiced->show(), std::runtime_error);
        EXPECT_FALSE(voiced->has_view());
    }

    TEST_F(VoicedCodeTest, MoreSourcesThanAFrameCouldQueueAreAllHeld)
    {
        for (int i = 0; i < 80; ++i) {
            ASSERT_NE(voiced->add(ramp(), "n"), nullptr) << i;
        }
        EXPECT_EQ(voiced->sources().size(), 80U);
        EXPECT_EQ(voiced->active(), voiced->sources().front());
    }

    TEST_F(VoicedCodeTest, SamplesOfAStretchComeWithAContainerOfTheSameFrames)
    {
        const auto take = voiced->add(ramp(2), "take");

        const auto whole = voiced->samples(take);
        ASSERT_EQ(whole.data.size(), 2U);
        EXPECT_EQ(whole.get_container(), take->stream);

        const auto part = voiced->samples(take, VoicedWorkflow::Stretch { 100, k_length + 500 });
        ASSERT_EQ(part.data.size(), 2U);
        const auto& right = std::get<std::vector<double>>(part.data[1]);
        ASSERT_EQ(right.size(), k_length - 100);
        EXPECT_DOUBLE_EQ(right.front(), -step(100));
        const auto held = std::dynamic_pointer_cast<Kakshya::DynamicSoundStream>(part.get_container());
        ASSERT_NE(held, nullptr);
        EXPECT_EQ(held->get_num_frames(), k_length - 100);

        EXPECT_TRUE(voiced->samples(take, VoicedWorkflow::Stretch { k_length, k_length + 1 }).data.empty());
        EXPECT_TRUE(voiced->samples(take, VoicedWorkflow::Stretch { 200, 100 }).data.empty());
        EXPECT_TRUE(voiced->samples(std::make_shared<Yantra::Common::AudioSource>()).data.empty());
    }

    TEST_F(VoicedCodeTest, AnAnswerOfTheSameLengthReplacesItsStretchAndKeepsTheRegions)
    {
        const auto take = voiced->add(ramp(2), "take");
        auto group = std::make_shared<Kakshya::RegionGroup>("found");
        group->add_region(frames_of(150, 250));
        take->groups.push_back(group);

        const auto made = voiced->splice(take,
            channels_answer({ std::vector<double>(100, 0.5), std::vector<double>(100, 0.25) }),
            "flat", VoicedWorkflow::Stretch { 200, 300 });

        ASSERT_NE(made, nullptr);
        EXPECT_EQ(made->length, k_length);
        EXPECT_EQ(voiced->active(), made);
        const auto left = channel(made, 0);
        EXPECT_DOUBLE_EQ(left[199], step(199));
        EXPECT_DOUBLE_EQ(left[200], 0.5);
        EXPECT_DOUBLE_EQ(left[299], 0.5);
        EXPECT_DOUBLE_EQ(left[300], step(300));
        EXPECT_DOUBLE_EQ(channel(made, 1)[250], 0.25);
        EXPECT_DOUBLE_EQ(channel(take, 0)[250], step(250));

        ASSERT_EQ(made->groups.size(), 1U);
        EXPECT_NE(made->groups.front(), group);
        EXPECT_EQ(made->groups.front()->regions.size(), 1U);
    }

    TEST_F(VoicedCodeTest, AShorterAnswerDropsTheRegionsThatReachTheChange)
    {
        const auto take = voiced->add(ramp(), "take");
        auto group = std::make_shared<Kakshya::RegionGroup>("found");
        group->add_region(frames_of(0, 100));
        group->add_region(frames_of(150, 250));
        take->groups.push_back(group);

        const auto made = voiced->splice(take, channels_answer({ std::vector<double>(10, 0.5) }),
            "cut", VoicedWorkflow::Stretch { 200, 1200 });

        ASSERT_NE(made, nullptr);
        EXPECT_EQ(made->length, k_length - 990);
        EXPECT_DOUBLE_EQ(channel(made)[210], step(1200));
        ASSERT_EQ(made->groups.size(), 1U);
        ASSERT_EQ(made->groups.front()->regions.size(), 1U);
        EXPECT_EQ(made->groups.front()->regions.front().end_coordinates[0], 99U);
        EXPECT_EQ(group->regions.size(), 2U);
    }

    TEST_F(VoicedCodeTest, AnAnswerWithAnotherChannelCountStandsAlone)
    {
        const auto take = voiced->add(ramp(), "take");

        const auto made = voiced->splice(take,
            channels_answer({ std::vector<double>(64, 0.5), std::vector<double>(32, 0.25) }),
            "two", VoicedWorkflow::Stretch { 200, 300 });

        ASSERT_NE(made, nullptr);
        EXPECT_EQ(made->stream->get_num_channels(), 2U);
        EXPECT_EQ(made->length, 64U);
        EXPECT_DOUBLE_EQ(channel(made, 1)[40], 0.0);
        EXPECT_TRUE(made->groups.empty());
    }

    TEST_F(VoicedCodeTest, NothingIsAddedForWhatCannotBeHeld)
    {
        const auto take = voiced->add(ramp(), "take");

        EXPECT_EQ(voiced->splice(take, channels_answer({}), "none"), nullptr);
        EXPECT_EQ(voiced->splice(take, channels_answer({ {} }), "empty"), nullptr);
        EXPECT_EQ(voiced->splice(take, channels_answer({ { 0.5 } }), "one frame"), nullptr);
        EXPECT_EQ(voiced->splice(std::make_shared<Yantra::Common::AudioSource>(), channels_answer({ { 0.5, 0.5 } }), "unheld"), nullptr);
        EXPECT_EQ(voiced->splice(take, channels_answer({ { 0.5, 0.5 } }), "past", VoicedWorkflow::Stretch { k_length, k_length + 2 }), nullptr);
        EXPECT_THROW(voiced->add(Yantra::ContainerIO {}, "no stream"), std::invalid_argument);

        EXPECT_EQ(voiced->sources().size(), 1U);
    }

    TEST_F(VoicedCodeTest, ATransformerRunsOnSamplesAndItsAnswerIsHeld)
    {
        const auto take = voiced->add(ramp(), "take");
        Yantra::TemporalTransformerConfig config;
        config.operation = Yantra::TemporalOperation::TIME_REVERSE;
        Yantra::TemporalTransformer<> reverse(config);

        const auto made = voiced->splice(take, reverse.apply_operation(voiced->samples(take)), "reversed");

        ASSERT_NE(made, nullptr);
        EXPECT_DOUBLE_EQ(channel(made).front(), step(k_length - 1));
        EXPECT_DOUBLE_EQ(channel(made).back(), step(0));
    }

    TEST_F(VoicedCodeTest, RegionsPickedInAnyOrderGoThroughAMatrixAndComeBackAsASource)
    {
        namespace Granular = Yantra::Granular;
        const auto take = voiced->add(ramp(), "take");
        Kakshya::RegionGroup picked("picked");
        picked.add_region(frames_of(6000, 6100));
        picked.add_region(frames_of(1000, 1100));
        picked.add_region(frames_of(3000, 3100));

        auto matrix = Granular::make_granular_matrix(Granular::GranularOutput::STREAM);
        const auto ctx = Granular::make_granular_context(Granular::GranularConfig {},
            Granular::AttributeExecutor([](std::span<const double> samples, const Yantra::ExecutionContext&) -> double {
                return samples.front();
            }));
        Yantra::apply_context_parameters(matrix->attribute(), ctx);
        Yantra::apply_context_parameters(matrix->sort(), ctx);
        const auto sorted = matrix->sort()->apply_operation(
            matrix->attribute()->apply_operation(Yantra::RegionGroupIO { picked, take->stream }));
        const auto out = safe_any_cast_or_throw<Yantra::ContainerIO>(
            Granular::reconstruct_grains_stream(std::any(sorted), ctx));

        const auto made = voiced->add(out, "ordered");

        ASSERT_NE(made, nullptr);
        ASSERT_EQ(made->length, 300U);
        const auto heard = channel(made);
        EXPECT_DOUBLE_EQ(heard[0], step(1000));
        EXPECT_DOUBLE_EQ(heard[100], step(3000));
        EXPECT_DOUBLE_EQ(heard[200], step(6000));
        EXPECT_EQ(voiced->sources().size(), 2U);
    }

    TEST_F(VoicedCodeTest, ACurveDrawnInCodeIsRendered)
    {
        const auto take = voiced->add(ramp(), "take");
        voiced->draw_level(0, 0.5, k_length, 0.5);

        const auto made = voiced->apply();

        ASSERT_NE(made, nullptr);
        EXPECT_NEAR(channel(made)[4000], 0.5 * step(4000), 1e-9);
        EXPECT_DOUBLE_EQ(channel(take)[4000], step(4000));
    }

    TEST_F(VoicedCodeTest, AnEditNeedsBothATimeSelectionAndABandAndAddsNoRowWithoutThem)
    {
        const auto take = voiced->add(tones(), "tones");

        EXPECT_FALSE(voiced->edit(0.0, 1.0));
        voiced->select(2048, 6144);
        EXPECT_FALSE(voiced->edit(0.0, 1.0));
        voiced->select_band(k_band_first, k_band_end);
        EXPECT_EQ(voiced->band(), (std::pair<uint64_t, uint64_t> { k_band_first, k_band_end }));
        voiced->select_band(30, 30);
        EXPECT_EQ(voiced->band(), std::nullopt);
        voiced->select_band(40, 20);
        EXPECT_EQ(voiced->band(), std::nullopt);
        voiced->select_band(0, 100000);
        EXPECT_EQ(voiced->band(), std::nullopt);
        voiced->select_band(0, 513);
        EXPECT_TRUE(voiced->band().has_value());

        voiced->select_band(40, 20);
        EXPECT_FALSE(voiced->edit(0.0, 1.0));
        EXPECT_TRUE(voiced->stack().empty());
        EXPECT_EQ(voiced->apply(), nullptr);
        EXPECT_EQ(voiced->sources(), std::vector<Held> { take });
    }

    TEST_F(VoicedCodeTest, AnEditIsOnlyARowUntilAppliedAndTheApplyKeepsTheOriginalAndTheRow)
    {
        const auto take = voiced->add(tones(), "tones");
        voiced->select(4096, 12288);
        voiced->select_band(k_band_first, k_band_end);

        ASSERT_TRUE(voiced->edit(0.0, 1.0));

        EXPECT_EQ(voiced->stack(), (std::vector<std::pair<Yantra::Common::AudioAction, bool>> { { Yantra::Common::AudioAction::Edit, true } }));
        EXPECT_EQ(voiced->sources().size(), 1U);
        ASSERT_NE(take->queued, nullptr);
        EXPECT_EQ(std::ranges::count(take->groups, take->queued), 1);
        const auto made = voiced->apply();

        ASSERT_NE(made, nullptr);
        EXPECT_EQ(voiced->active(), made);
        EXPECT_EQ(made->length, take->length);
        EXPECT_EQ(voiced->stack().size(), 0U) << "the new stream, which is active, holds no rows";
        EXPECT_EQ(made->queued, nullptr);
        EXPECT_EQ(take->stack.size(), 1U);
        const auto got = channel(made);
        const auto before = channel(take);
        for (uint64_t n = 0; n < k_tone_length; ++n) {
            EXPECT_DOUBLE_EQ(before[n], low_tone(n) + high_tone(n)) << n;
            const bool inside = n >= 4096 + 1024 && n < 12288 - 1024;
            const bool outside = n + 1024 < 4096 || n >= 12288 + 1024;
            if (inside) {
                EXPECT_NEAR(got[n], low_tone(n), 2e-3) << n;
            } else if (outside) {
                EXPECT_NEAR(got[n], low_tone(n) + high_tone(n), 2e-3) << n;
            }
        }
    }

    TEST_F(VoicedCodeTest, KeepingABandRemovesEverythingElseInTheStretchAndNothingOutsideIt)
    {
        voiced->add(tones(), "tones");
        voiced->select(4096, 12288);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(1.0, 0.0));

        const auto made = voiced->apply();

        ASSERT_NE(made, nullptr);
        const auto got = channel(made);
        for (uint64_t n = 4096 + 1024; n < 12288 - 1024; ++n) {
            EXPECT_NEAR(got[n], high_tone(n), 2e-3) << n;
        }
    }

    TEST_F(VoicedCodeTest, ABandThatHoldsNothingTheSignalHasChangesNothing)
    {
        voiced->add(tones(1, false), "low");
        voiced->select(2048, 14336);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));

        const auto made = voiced->apply();

        ASSERT_NE(made, nullptr);
        const auto got = channel(made);
        for (uint64_t n = 0; n < k_tone_length; ++n) {
            EXPECT_NEAR(got[n], low_tone(n), 1e-3) << n;
        }
    }

    TEST_F(VoicedCodeTest, ASelectionOfTheWholeSourceEditsItsFirstAndLastSamplesToo)
    {
        voiced->add(tones(), "tones");
        voiced->select(0, k_tone_length);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));

        const auto made = voiced->apply();

        ASSERT_NE(made, nullptr);
        const auto got = channel(made);
        for (uint64_t n = 0; n < k_tone_length; ++n) {
            EXPECT_NEAR(got[n], low_tone(n), 2e-3) << n;
        }
    }

    TEST_F(VoicedCodeTest, EveryChannelIsEdited)
    {
        voiced->add(tones(3), "tones");
        voiced->select(0, k_tone_length);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));

        const auto made = voiced->apply();

        ASSERT_NE(made, nullptr);
        for (uint32_t c = 0; c < 3; ++c) {
            const auto got = channel(made, c);
            for (uint64_t n = 2048; n < k_tone_length - 2048; ++n) {
                ASSERT_NEAR(got[n], low_tone(n), 2e-3) << "channel " << c << " sample " << n;
            }
        }
    }

    TEST_F(VoicedCodeTest, RowsRenderInTheOrderMadeAndAPrefixRendersOnlyTheFirstOfThem)
    {
        const auto take = voiced->add(tones(), "tones");
        voiced->select(0, k_tone_length);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.5, 1.0));
        ASSERT_TRUE(voiced->edit(0.5, 1.0));
        ASSERT_EQ(voiced->stack().size(), 2U);

        const auto first = voiced->apply(1);
        voiced->activate(take);
        const auto both = voiced->apply(2);
        voiced->activate(take);
        const auto all = voiced->apply();

        ASSERT_NE(first, nullptr);
        ASSERT_NE(both, nullptr);
        ASSERT_NE(all, nullptr);
        voiced->activate(take);
        EXPECT_EQ(voiced->apply(0), nullptr);
        EXPECT_EQ(take->stack.size(), 2U) << "applying leaves the rows for a longer prefix";
        const auto one = channel(first);
        const auto two = channel(both);
        const auto last = channel(all);
        for (uint64_t n = 2048; n < k_tone_length - 2048; ++n) {
            ASSERT_NEAR(one[n], low_tone(n) + 0.5 * high_tone(n), 3e-3) << n;
            ASSERT_NEAR(two[n], low_tone(n) + 0.25 * high_tone(n), 3e-3) << n;
            ASSERT_NEAR(last[n], two[n], 1e-9) << n;
        }
    }

    TEST_F(VoicedCodeTest, ACurveAndAnEditAreRowsInTheOrderTheyWereMadeAndAPrefixLeavesTheLaterOneOut)
    {
        const auto take = voiced->add(tones(), "tones");
        voiced->draw_level(0, 0.5, k_tone_length, 0.5);
        voiced->select(0, k_tone_length);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));

        using Kind = Yantra::Common::AudioAction;
        EXPECT_EQ(voiced->stack(), (std::vector<std::pair<Kind, bool>> { { Kind::Level, true }, { Kind::Edit, true } }));
        const auto level_only = voiced->apply(1);
        voiced->activate(take);
        const auto both = voiced->apply();

        ASSERT_NE(level_only, nullptr);
        ASSERT_NE(both, nullptr);
        const auto got = channel(level_only);
        const auto more = channel(both);
        for (uint64_t n = 2048; n < k_tone_length - 2048; ++n) {
            ASSERT_NEAR(got[n], 0.5 * (low_tone(n) + high_tone(n)), 1e-9) << n;
            ASSERT_NEAR(more[n], 0.5 * low_tone(n), 3e-3) << n;
        }
    }

    TEST_F(VoicedCodeTest, ADisabledRowIsSkippedAndAStackOfOnlyDisabledRowsRendersNothing)
    {
        const auto take = voiced->add(tones(), "tones");
        voiced->select(0, k_tone_length);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));
        ASSERT_TRUE(voiced->edit(0.5, 1.0));

        voiced->enable_row(0, false);
        const auto half = voiced->apply();
        voiced->activate(take);
        voiced->enable_row(1, false);
        const auto none = voiced->apply();
        voiced->enable_row(5, false);

        ASSERT_NE(half, nullptr);
        EXPECT_EQ(none, nullptr);
        EXPECT_FALSE(voiced->stack()[0].second);
        EXPECT_FALSE(voiced->stack()[1].second);
        const auto got = channel(half);
        for (uint64_t n = 2048; n < k_tone_length - 2048; ++n) {
            ASSERT_NEAR(got[n], low_tone(n) + 0.5 * high_tone(n), 3e-3) << n;
        }
    }

    TEST_F(VoicedCodeTest, RemovingARowTakesItsRegionOrItsCurveAndTheLastEditTakesTheGroup)
    {
        const auto take = voiced->add(tones(), "tones");
        voiced->draw_level(0, 0.5, k_tone_length, 0.5);
        voiced->select(0, k_tone_length);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));
        ASSERT_TRUE(voiced->edit(1.0, 0.0));
        ASSERT_EQ(take->queued->regions.size(), 2U);

        voiced->remove_row(1);
        EXPECT_EQ(take->queued->regions.size(), 1U);
        EXPECT_EQ(spectral_of(take->queued->regions.front())->inside_gain, 1.0);

        voiced->remove_row(0);
        EXPECT_FALSE(take->level.drawn);
        EXPECT_EQ(voiced->stack().size(), 1U);

        voiced->remove_row(9);
        voiced->remove_row(0);
        EXPECT_TRUE(voiced->stack().empty());
        EXPECT_EQ(take->queued, nullptr);
        EXPECT_EQ(std::ranges::count_if(take->groups, [](const auto& group) { return group->name == "edits"; }), 0);
        EXPECT_EQ(voiced->apply(), nullptr);
    }

    TEST_F(VoicedCodeTest, RevertDropsEveryRow)
    {
        const auto take = voiced->add(tones(), "tones");
        voiced->draw_pitch(0, 440.0, k_tone_length, 880.0);
        voiced->select(0, 8192);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));
        ASSERT_EQ(voiced->stack().size(), 2U);

        voiced->revert();

        EXPECT_TRUE(voiced->stack().empty());
        EXPECT_FALSE(take->target.drawn);
        EXPECT_EQ(voiced->apply(), nullptr);
        EXPECT_EQ(voiced->sources().size(), 1U);
    }

    TEST_F(VoicedCodeTest, TheConfigOfARowIsLiveSoChangingItChangesTheResult)
    {
        const auto take = voiced->add(tones(), "tones");
        voiced->select(0, k_tone_length);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));

        const auto config = spectral_of(take->queued->regions.front());
        config->inside_gain = 0.5;
        const auto made = voiced->apply();

        ASSERT_NE(made, nullptr);
        const auto got = channel(made);
        for (uint64_t n = 2048; n < k_tone_length - 2048; ++n) {
            ASSERT_NEAR(got[n], low_tone(n) + 0.5 * high_tone(n), 3e-3) << n;
        }
    }

    TEST_F(VoicedCodeTest, AnotherOperationInARowRunsOnTheSelectedSamplesAloneAndLeavesTheRest)
    {
        const auto take = voiced->add(tones(), "tones");
        voiced->select(4096, 12288);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));

        const auto config = spectral_of(take->queued->regions.front());
        config->operation = Yantra::SpectralOperation::SPECTRAL_FILTER;
        config->low_freq = 2500.0;
        config->high_freq = 3500.0;
        const auto made = voiced->apply();

        ASSERT_NE(made, nullptr);
        ASSERT_EQ(made->length, take->length);
        const auto got = channel(made);
        for (uint64_t n = 0; n < k_tone_length; ++n) {
            if (n >= 4096 + 1024 && n <= 12288 - 1024) {
                ASSERT_NEAR(got[n], high_tone(n), 5e-3) << "only the passband remains in the stretch " << n;
            } else if (n + 1024 < 4096 || n > 12288 + 1024) {
                ASSERT_NEAR(got[n], low_tone(n) + high_tone(n), 1e-9) << "nothing outside it changes " << n;
            }
        }
    }

    static std::shared_ptr<Yantra::MathematicalTransformerConfig> math_config(Yantra::MathematicalOperation operation, double value)
    {
        auto config = std::make_shared<Yantra::MathematicalTransformerConfig>();
        config->operation = operation;
        config->gain_factor = value;
        config->offset_value = value;
        return config;
    }

    TEST_F(VoicedCodeTest, AnEditOfAnyTransformerRunsOnTheSelectedSamplesAloneAndLeavesTheRest)
    {
        const auto take = voiced->add(ramp(), "take");
        voiced->select(100, 200);

        ASSERT_TRUE(voiced->edit(std::vector<Yantra::Common::EditConfig> { math_config(Yantra::MathematicalOperation::GAIN, 2.0) }));
        EXPECT_EQ(voiced->stack().size(), 1U);
        const auto made = voiced->apply();

        ASSERT_NE(made, nullptr);
        ASSERT_EQ(made->length, k_length);
        const auto got = channel(made);
        EXPECT_DOUBLE_EQ(got[99], step(99));
        EXPECT_DOUBLE_EQ(got[100], 2.0 * step(100));
        EXPECT_DOUBLE_EQ(got[199], 2.0 * step(199));
        EXPECT_DOUBLE_EQ(got[200], step(200));
        EXPECT_DOUBLE_EQ(channel(take)[150], step(150));
    }

    TEST_F(VoicedCodeTest, ARowOfSeveralOperationsRunsThemInTheOrderGiven)
    {
        const auto take = voiced->add(ramp(), "take");
        voiced->select(100, 200);

        ASSERT_TRUE(voiced->edit(std::vector<Yantra::Common::EditConfig> {
            math_config(Yantra::MathematicalOperation::GAIN, 2.0), math_config(Yantra::MathematicalOperation::OFFSET, 1.0) }));
        const auto first_gain = voiced->apply();
        ASSERT_NE(first_gain, nullptr);
        EXPECT_DOUBLE_EQ(channel(first_gain)[150], 2.0 * step(150) + 1.0);

        voiced->activate(take);
        voiced->revert();
        voiced->select(100, 200);
        ASSERT_TRUE(voiced->edit(std::vector<Yantra::Common::EditConfig> {
            math_config(Yantra::MathematicalOperation::OFFSET, 1.0), math_config(Yantra::MathematicalOperation::GAIN, 2.0) }));
        EXPECT_EQ(voiced->stack().size(), 1U) << "a row of several is one row";
        const auto first_offset = voiced->apply();
        ASSERT_NE(first_offset, nullptr);
        EXPECT_DOUBLE_EQ(channel(first_offset)[150], 2.0 * (step(150) + 1.0));
    }

    TEST_F(VoicedCodeTest, AnEditNeedsASelectionOrABandAndTakesTheWholeSourceForTheOneThatIsMissing)
    {
        const auto take = voiced->add(ramp(), "take");
        const std::vector<Yantra::Common::EditConfig> double_it { math_config(Yantra::MathematicalOperation::GAIN, 2.0) };

        EXPECT_FALSE(voiced->edit(double_it)) << "nothing is selected";
        EXPECT_FALSE(voiced->edit(std::vector<Yantra::Common::EditConfig> {})) << "nothing is asked for";
        EXPECT_TRUE(voiced->stack().empty());

        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(double_it)) << "a band alone is the whole of the source in time";
        const auto made = voiced->apply();

        ASSERT_NE(made, nullptr);
        const auto got = channel(made);
        EXPECT_DOUBLE_EQ(got[0], 2.0 * step(0));
        EXPECT_DOUBLE_EQ(got[k_length - 1], 2.0 * step(k_length - 1));
    }

    TEST_F(VoicedCodeTest, AnEditedStreamKeepsTheMarksOfItsSource)
    {
        const auto take = voiced->add(tones(), "tones");
        voiced->select(100, 300);
        voiced->mark();
        voiced->select(2048, 12288);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));

        const auto made = voiced->apply();

        ASSERT_NE(made, nullptr);
        ASSERT_NE(made->marked, nullptr);
        EXPECT_EQ(made->marked->regions.size(), 1U);
        EXPECT_NE(made->marked, take->marked);
        EXPECT_TRUE(std::ranges::none_of(made->groups, [](const auto& group) { return group->name == "edits"; }));
    }

    TEST_F(VoicedCodeTest, AViewShownLaterHasWhatCodeAlreadyHeld)
    {
        const auto take = voiced->add(ramp(), "take");
        voiced->select(100, 3000);
        voiced->mark();

        ASSERT_TRUE(start_forma());
        const auto target = Portal::Graphics::get_texture_manager().create_image_target({ .width = 1200, .height = 700 });
        ASSERT_NE(target, nullptr);
        voiced->show(Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }));
        const auto later = voiced->add(ramp(), "later");
        frames.tick(3);

        EXPECT_TRUE(voiced->has_view());
        EXPECT_NE(voiced->view(take), nullptr);
        ASSERT_EQ(voiced->sources(), (std::vector<Held> { take, later }));
        EXPECT_EQ(voiced->active(), take);
        EXPECT_EQ(take->marked->regions.size(), 1U);
        EXPECT_EQ(voiced->selection(), (std::optional<VoicedWorkflow::Stretch> { { 100, 3000 } }));
        voiced.reset();
    }

    TEST_F(VoicedCodeTest, AViewShownLaterStartsWhereTheActiveSourceIs)
    {
        for (int i = 0; i < 12; ++i) {
            ASSERT_NE(voiced->add(ramp(), "n"), nullptr);
        }
        const auto chosen = voiced->sources()[6];
        voiced->activate(chosen);

        ASSERT_TRUE(start_forma());
        const auto target = Portal::Graphics::get_texture_manager().create_image_target({ .width = 1200, .height = 700 });
        ASSERT_NE(target, nullptr);
        voiced->show(Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }));
        frames.tick(3);

        EXPECT_EQ(voiced->active(), chosen);
        EXPECT_NE(voiced->view(chosen), nullptr);
        EXPECT_EQ(voiced->view(voiced->sources().front()), nullptr);
        voiced.reset();
    }

    TEST_F(VoicedCodeTest, RemovingASourceStopsItAndLetsGoOfWhatItHeld)
    {
        const auto first = voiced->add(ramp(), "first");
        const auto second = voiced->add(ramp(), "second");
        const auto third = voiced->add(ramp(), "third");
        voiced->activate(second);
        voiced->select(100, 3000);
        voiced->mark();
        const auto voice = second->add_voice({ 0, 4096 });
        ASSERT_TRUE(voice.has_value());
        second->play_voice(*voice);
        voiced->play();
        const std::weak_ptr<Kakshya::DynamicSoundStream> stream = second->stream;

        ASSERT_TRUE(voiced->remove(voiced->active()));
        frames.tick(2);

        EXPECT_EQ(voiced->sources(), (std::vector<Held> { first, third }));
        EXPECT_EQ(voiced->active(), third);
        EXPECT_FALSE(second->sounding());
        EXPECT_TRUE(second->voices.empty());
        EXPECT_TRUE(second->samplers.empty());
        EXPECT_TRUE(second->groups.empty());
        EXPECT_EQ(second->stream, nullptr);
        EXPECT_TRUE(stream.expired()) << "something still holds the removed stream";
        EXPECT_FALSE(second->add_voice({ 0, 4096 }).has_value());
        EXPECT_TRUE(voiced->samples(second).data.empty());
        EXPECT_FALSE(voiced->remove(second));

        EXPECT_TRUE(voiced->remove(third));
        EXPECT_EQ(voiced->active(), first);
        EXPECT_TRUE(voiced->remove(first));
        EXPECT_EQ(voiced->active(), nullptr);
        EXPECT_TRUE(voiced->sources().empty());
        voiced->play();
        voiced->mark();
        EXPECT_EQ(voiced->apply(), nullptr);
    }

    TEST_F(VoicedCodeTest, RemovingFromAViewTakesItOffBeforeItIsReleased)
    {
        const auto first = voiced->add(ramp(), "first");
        const auto second = voiced->add(ramp(), "second");
        ASSERT_TRUE(start_forma());
        const auto target = Portal::Graphics::get_texture_manager().create_image_target({ .width = 1200, .height = 700 });
        ASSERT_NE(target, nullptr);
        voiced->show(Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }));
        frames.tick(3);
        ASSERT_NE(voiced->view(first), nullptr);

        ASSERT_TRUE(voiced->remove(first));
        EXPECT_NE(first->stream, nullptr) << "released while a view may still draw it";
        frames.tick(2);

        EXPECT_EQ(first->stream, nullptr);
        EXPECT_EQ(voiced->view(first), nullptr);
        EXPECT_NE(voiced->view(second), nullptr);
        EXPECT_EQ(voiced->active(), second);

        ASSERT_TRUE(voiced->remove(second));
        frames.tick(2);
        EXPECT_TRUE(voiced->sources().empty());
        EXPECT_EQ(second->stream, nullptr);
        voiced.reset();
    }

    TEST_F(VoicedCodeTest, WhatCanBePlottedIsAnAudioAnalyzersOwnMethods)
    {
        const auto offered = voiced->measures();
        const auto of = [&offered](const std::string& analyzer) {
            return static_cast<size_t>(std::ranges::count(offered, analyzer, &std::pair<std::string, std::string>::first));
        };

        EXPECT_EQ(of("energy"), Reflect::enum_count<Yantra::EnergyMethod>());
        EXPECT_EQ(of("statistics"), Reflect::enum_count<Yantra::StatisticalMethod>());
        EXPECT_EQ(of("spectral"), Reflect::enum_count<Yantra::SpectralMethod>());
        EXPECT_EQ(of("waveform"), Reflect::enum_count<Yantra::WaveformMethod>());
        EXPECT_EQ(offered.size(), of("energy") + of("statistics") + of("spectral") + of("waveform"));
    }

    TEST_F(VoicedCodeTest, EveryOfferedMeasureGivesOneValueForEachOfItsWindows)
    {
        const auto take = voiced->add(ramp(2), "take");
        const auto offered = voiced->measures();

        for (size_t i = 0; i < offered.size(); ++i) {
            const auto curves = voiced->add_measure(take, i);
            ASSERT_NE(curves, nullptr) << offered[i].first << " " << offered[i].second;
            ASSERT_EQ(curves->lines.size(), 1U);
            EXPECT_EQ(curves->lines.front().size(), curves->positions.size()) << offered[i].first << " " << offered[i].second;
            EXPECT_TRUE(std::ranges::is_sorted(curves->positions));
            EXPECT_LT(curves->positions.back(), k_length);
        }
        EXPECT_EQ(take->curves.size(), offered.size());
    }

    TEST_F(VoicedCodeTest, TheMethodPickedIsTheOnePlotted)
    {
        const auto take = voiced->add(ramp(), "take");
        const auto offered = voiced->measures();
        const auto index = [&offered](const std::string& method) {
            return static_cast<size_t>(std::ranges::find(offered, std::pair { std::string("energy"), method }) - offered.begin());
        };

        const auto peak = voiced->add_measure(take, index("PEAK"));
        const auto rms = voiced->add_measure(take, index("RMS"));
        ASSERT_NE(peak, nullptr);
        ASSERT_NE(rms, nullptr);
        ASSERT_EQ(peak->positions, rms->positions);
        ASSERT_GT(peak->positions.size(), 1U);
        for (size_t i = 0; i < peak->positions.size(); ++i) {
            EXPECT_GT(peak->lines.front()[i], rms->lines.front()[i]) << i;
            EXPECT_GE(peak->lines.front()[i], step(peak->positions[i])) << i;
        }

        EXPECT_EQ(voiced->add_measure(take, offered.size()), nullptr);
        EXPECT_EQ(voiced->add_measure(std::make_shared<Yantra::Common::AudioSource>(), 0), nullptr);
        EXPECT_EQ(take->curves.size(), 2U);
    }

    TEST_F(VoicedCodeTest, CurvesTakeALaneInAnEditorAndLeaveWithTheLastOne)
    {
        const auto take = voiced->add(ramp(), "take");
        ASSERT_TRUE(start_forma());
        const auto target = Portal::Graphics::get_texture_manager().create_image_target({ .width = 1200, .height = 900 });
        ASSERT_NE(target, nullptr);
        voiced->show(Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }));
        voiced->set_editing(take, true);
        frames.tick(3);
        const auto lane = [&] { return voiced->view(take)->area(Yantra::Common::AudioLane::Curves); };
        ASSERT_FALSE(lane());

        using Yantra::Common::AudioCurves;
        take->curves.push_back(std::make_shared<AudioCurves>(AudioCurves { "rising", { 0, 4000 }, { { 0.0, 1.0 } } }));
        take->curves.push_back(std::make_shared<AudioCurves>(
            AudioCurves { "nothing finite", { 0 }, { { std::numeric_limits<double>::quiet_NaN() } } }));
        take->curves.push_back(std::make_shared<AudioCurves>(AudioCurves { "empty", {}, { {} } }));
        frames.tick(2);
        EXPECT_TRUE(lane());
        const auto plain = lane();

        take->guides.fill({ true, true, true });
        for (const auto& curves : take->curves) {
            curves->guides = { true, true, true };
        }
        frames.tick(2);
        ASSERT_TRUE(lane());
        EXPECT_EQ(lane()->min, plain->min) << "guides take no room of their own";
        EXPECT_EQ(lane()->max, plain->max);

        take->curves.clear();
        frames.tick(2);
        EXPECT_FALSE(lane());
        voiced.reset();
    }

    using Over = std::vector<std::pair<uint64_t, uint64_t>>;

    std::shared_ptr<Kakshya::RegionGroup> group_of(const std::string& name, const Over& over)
    {
        auto group = std::make_shared<Kakshya::RegionGroup>(name);
        for (const auto& [first, end] : over) {
            group->add_region(Kakshya::Region::audio_span(first, end - 1, 0, 0));
        }
        return group;
    }

    std::vector<double> frames_of_stream(const Kakshya::DynamicSoundStream& stream, uint64_t count, uint32_t channel = 0)
    {
        std::vector<double> out(count);
        stream.get_channel_frames(std::span<double>(out), channel, 0);
        return out;
    }

    TEST_F(VoicedCodeTest, AGroupIsReadOneRegionAtATimeOrJoinedAndWhatLiesOutsideIsClipped)
    {
        const auto take = voiced->add(ramp(2), "take");
        auto group = group_of("g", { { 100, 200 }, { 300, 350 }, { k_length - 10, k_length + 100 }, { k_length + 5, k_length + 9 } });
        group->regions.emplace_back();

        const auto each = voiced->samples(take, group, true);
        ASSERT_EQ(each.size(), 3U) << "the region past the end and the one with no coordinates are left out";
        EXPECT_EQ(std::get<std::vector<double>>(each[0].data[0]).size(), 100U);
        EXPECT_EQ(std::get<std::vector<double>>(each[1].data[1]).size(), 50U);
        EXPECT_EQ(std::get<std::vector<double>>(each[2].data[0]).size(), 10U);
        EXPECT_DOUBLE_EQ(std::get<std::vector<double>>(each[1].data[1]).front(), -step(300));
        const auto held = std::dynamic_pointer_cast<Kakshya::DynamicSoundStream>(each[1].get_container());
        ASSERT_NE(held, nullptr);
        EXPECT_EQ(held->get_num_frames(), 50U);

        const auto joined = voiced->samples(take, group, false);
        ASSERT_EQ(joined.size(), 1U);
        const auto& left = std::get<std::vector<double>>(joined.front().data[0]);
        ASSERT_EQ(left.size(), 160U);
        EXPECT_DOUBLE_EQ(left[99], step(199));
        EXPECT_DOUBLE_EQ(left[100], step(300));

        EXPECT_TRUE(voiced->samples(take, nullptr, true).empty());
        EXPECT_TRUE(voiced->samples(take, std::make_shared<Kakshya::RegionGroup>("empty"), true).empty());
        EXPECT_TRUE(voiced->samples(std::make_shared<Yantra::Common::AudioSource>(), group, true).empty());
    }

    TEST_F(VoicedCodeTest, AnswersForEachRegionAreJoinedIntoAStreamAndEachRegionSaysWhatItCameFrom)
    {
        const auto take = voiced->add(ramp(), "take");
        const auto group = group_of("g", { { 100, 200 }, { 1000, 1050 } });
        const std::vector<Yantra::DataIO> answers {
            channels_answer({ std::vector<double>(100, 0.5) }), channels_answer({ std::vector<double>(30, 0.25) })
        };

        const auto answer = voiced->answered(take, group, answers, true, "out");

        EXPECT_EQ(answer.data.name, "out");
        ASSERT_EQ(answer.data.regions.size(), 2U);
        EXPECT_EQ(answer.data.regions[0].start_coordinates[0], 0U);
        EXPECT_EQ(answer.data.regions[0].end_coordinates[0], 99U);
        EXPECT_EQ(answer.data.regions[1].start_coordinates[0], 100U);
        EXPECT_EQ(answer.data.regions[1].end_coordinates[0], 129U);
        ASSERT_NE(answer.data.regions[0].get(Yantra::Voiced::replaces), nullptr);
        EXPECT_EQ(*answer.data.regions[0].get(Yantra::Voiced::replaces), (VoicedWorkflow::Stretch { 100, 200 }));
        EXPECT_EQ(*answer.data.regions[1].get(Yantra::Voiced::replaces), (VoicedWorkflow::Stretch { 1000, 1050 }));
        const auto stream = std::dynamic_pointer_cast<Kakshya::DynamicSoundStream>(answer.get_container());
        ASSERT_NE(stream, nullptr);
        const auto heard = frames_of_stream(*stream, 130);
        EXPECT_DOUBLE_EQ(heard[99], 0.5);
        EXPECT_DOUBLE_EQ(heard[100], 0.25);

        EXPECT_THROW(static_cast<void>(voiced->answered(take, group, { answers[0] }, true, "x")), std::invalid_argument);
        EXPECT_THROW(static_cast<void>(voiced->answered(take, group, { answers[0], channels_answer({ std::vector<double> {} }) }, true, "x")),
            std::invalid_argument);
        EXPECT_THROW(static_cast<void>(voiced->answered(take, group, answers, false, "x")), std::invalid_argument);
    }

    TEST_F(VoicedCodeTest, ASingleAnswerToJoinedRegionsIsCutBackOnlyWhenItFits)
    {
        const auto take = voiced->add(ramp(), "take");
        const auto group = group_of("g", { { 100, 200 }, { 1000, 1050 } });

        const auto fits = voiced->answered(take, group, { channels_answer({ std::vector<double>(150, 0.5) }) }, false, "out");
        ASSERT_EQ(fits.data.regions.size(), 2U);
        EXPECT_EQ(*fits.data.regions[1].get(Yantra::Voiced::replaces), (VoicedWorkflow::Stretch { 1000, 1050 }));
        EXPECT_EQ(fits.data.regions[1].start_coordinates[0], 100U);

        const auto other = voiced->answered(take, group, { channels_answer({ std::vector<double>(80, 0.5) }) }, false, "out");
        ASSERT_EQ(other.data.regions.size(), 1U);
        EXPECT_EQ(other.data.regions[0].end_coordinates[0], 79U);
        EXPECT_EQ(other.data.regions[0].get(Yantra::Voiced::replaces), nullptr);
    }

    TEST_F(VoicedCodeTest, PiecesWrittenInPlaceReplaceOnlyTheirStretchesWhateverOrderTheGroupIsIn)
    {
        const auto take = voiced->add(ramp(2), "take");
        const auto group = group_of("g", { { 1000, 1050 }, { 100, 200 } });
        Yantra::TemporalTransformerConfig config;
        config.operation = Yantra::TemporalOperation::TIME_REVERSE;
        Yantra::TemporalTransformer<> reverse(config);
        std::vector<Yantra::DataIO> answers;
        for (const auto& given : voiced->samples(take, group, true)) {
            answers.push_back(reverse.apply_operation(given));
        }

        const auto made = voiced->place(take, voiced->answered(take, group, answers, true, "reversed"), true, 0, "reversed");

        ASSERT_NE(made, nullptr);
        EXPECT_EQ(made->length, k_length);
        EXPECT_EQ(voiced->active(), made);
        for (uint32_t c = 0; c < 2; ++c) {
            const double sign = c ? -1.0 : 1.0;
            const auto heard = channel(made, c);
            EXPECT_DOUBLE_EQ(heard[99], sign * step(99));
            EXPECT_DOUBLE_EQ(heard[100], sign * step(199));
            EXPECT_DOUBLE_EQ(heard[199], sign * step(100));
            EXPECT_DOUBLE_EQ(heard[200], sign * step(200));
            EXPECT_DOUBLE_EQ(heard[1000], sign * step(1049));
            EXPECT_DOUBLE_EQ(heard[1049], sign * step(1000));
            EXPECT_DOUBLE_EQ(heard[1050], sign * step(1050));
        }
        EXPECT_DOUBLE_EQ(channel(take)[100], step(100));
        EXPECT_EQ(voiced->sources().size(), 2U);
    }

    TEST_F(VoicedCodeTest, AChangeOfLengthMovesLaterRegionsOfOtherGroupsAndDropsThoseItCutsThrough)
    {
        const auto take = voiced->add(ramp(), "take");
        const auto pieces = group_of("pieces", { { 200, 300 } });
        const auto others = group_of("others", { { 0, 50 }, { 200, 300 }, { 250, 260 }, { 400, 450 }, { 150, 250 } });
        take->groups.push_back(pieces);
        take->groups.push_back(others);
        voiced->select(10, 20);
        voiced->mark();
        const auto answer = voiced->answered(take, pieces, { channels_answer({ std::vector<double>(40, 0.5) }) }, true, "short");

        const auto made = voiced->place(take, answer, true, 0, "short");

        ASSERT_NE(made, nullptr);
        EXPECT_EQ(made->length, k_length - 60);
        const auto found = [&](const std::string& name) {
            const auto it = std::ranges::find_if(made->groups, [&](const auto& group) { return group->name == name; });
            return it == made->groups.end() ? nullptr : *it;
        };
        const auto moved = found("others");
        ASSERT_NE(moved, nullptr);
        ASSERT_EQ(moved->regions.size(), 3U) << "the partly overlapped and the enclosed regions are gone";
        EXPECT_EQ(moved->regions[0].end_coordinates[0], 49U);
        EXPECT_EQ(moved->regions[1].start_coordinates[0], 200U);
        EXPECT_EQ(moved->regions[1].end_coordinates[0], 239U) << "a region of exactly a stretch takes the piece's length";
        EXPECT_EQ(moved->regions[2].start_coordinates[0], 340U);
        EXPECT_EQ(moved->regions[2].end_coordinates[0], 389U);
        const auto own = found("pieces");
        ASSERT_NE(own, nullptr);
        EXPECT_EQ(own->regions.front().end_coordinates[0], 239U);
        ASSERT_NE(made->marked, nullptr);
        EXPECT_EQ(made->marked->regions.size(), 1U);
        EXPECT_EQ(others->regions[3].start_coordinates[0], 400U) << "the source's own groups are left alone";
    }

    TEST_F(VoicedCodeTest, ACrossfadeBlendsEachEndOfAStretchAndAChangeOfLengthIsJoinedHard)
    {
        const auto take = voiced->add(ramp(), "take");
        const auto group = group_of("g", { { 1000, 1100 } });
        const auto silent = voiced->answered(take, group, { channels_answer({ std::vector<double>(100, 0.0) }) }, true, "s");

        const auto soft = voiced->place(take, silent, true, 10, "soft");

        ASSERT_NE(soft, nullptr);
        const auto heard = channel(soft);
        EXPECT_DOUBLE_EQ(heard[1000], step(1000)) << "the stretch begins as the old samples";
        EXPECT_NEAR(heard[1005], 0.5 * step(1005), 1e-12);
        EXPECT_DOUBLE_EQ(heard[1010], 0.0);
        EXPECT_DOUBLE_EQ(heard[1050], 0.0);
        EXPECT_NEAR(heard[1094], 0.5 * step(1094), 1e-12);
        EXPECT_DOUBLE_EQ(heard[1099], step(1099));
        EXPECT_DOUBLE_EQ(heard[1100], step(1100));

        const auto hard = voiced->place(take, silent, true, 0, "hard");
        ASSERT_NE(hard, nullptr);
        EXPECT_DOUBLE_EQ(channel(hard)[1000], 0.0);
        EXPECT_DOUBLE_EQ(channel(hard)[1099], 0.0);

        const auto shorter = voiced->answered(take, group, { channels_answer({ std::vector<double>(50, 0.7) }) }, true, "s");
        const auto joined = voiced->place(take, shorter, true, 10, "shorter");
        ASSERT_NE(joined, nullptr);
        EXPECT_EQ(joined->length, k_length - 50);
        EXPECT_DOUBLE_EQ(channel(joined)[1000], 0.7);
        EXPECT_DOUBLE_EQ(channel(joined)[1050], step(1100));
    }

    TEST_F(VoicedCodeTest, WhatCannotBeWrittenInPlaceIsRefusedAndStillMakesALane)
    {
        const auto take = voiced->add(ramp(2), "take");
        const auto crossing = group_of("g", { { 100, 300 }, { 200, 400 } });
        const auto apart = group_of("h", { { 100, 200 }, { 1000, 1050 } });
        const auto mono = [](std::vector<size_t> lengths) {
            std::vector<Yantra::DataIO> out;
            for (const auto length : lengths) {
                out.push_back(channels_answer({ std::vector<double>(length, 0.5) }));
            }
            return out;
        };
        const auto stereo = [](std::vector<size_t> lengths) {
            std::vector<Yantra::DataIO> out;
            for (const auto length : lengths) {
                out.push_back(channels_answer({ std::vector<double>(length, 0.5), std::vector<double>(length, 0.25) }));
            }
            return out;
        };

        const auto overlapping = voiced->answered(take, crossing, stereo({ 200, 200 }), true, "o");
        EXPECT_EQ(voiced->place(take, overlapping, true, 0, "o"), nullptr);
        EXPECT_EQ(voiced->sources().size(), 1U);

        const auto fewer = voiced->answered(take, apart, mono({ 100, 50 }), true, "m");
        EXPECT_EQ(voiced->place(take, fewer, true, 0, "m"), nullptr) << "one channel cannot be written over two";
        EXPECT_EQ(voiced->sources().size(), 1U);

        auto unknown = voiced->answered(take, apart, stereo({ 150 }), false, "u");
        ASSERT_EQ(unknown.data.regions.size(), 2U);
        unknown.data.regions[0].replace(Facets {});
        EXPECT_EQ(voiced->place(take, unknown, true, 0, "u"), nullptr) << "a region that does not say what it replaces";

        auto past = voiced->answered(take, apart, stereo({ 100, 50 }), true, "p");
        past.data.regions[1].set(Yantra::Voiced::replaces, VoicedWorkflow::Stretch { k_length - 10, k_length + 10 });
        EXPECT_EQ(voiced->place(take, past, true, 0, "p"), nullptr);
        EXPECT_EQ(voiced->sources().size(), 1U);

        EXPECT_EQ(voiced->place(std::make_shared<Yantra::Common::AudioSource>(), unknown, true, 0, "n"), nullptr);
        EXPECT_NE(voiced->place(take, unknown, false, 0, "lane"), nullptr) << "a lane needs nothing of where the pieces came from";
        EXPECT_NE(voiced->place(take, overlapping, false, 0, "lane"), nullptr) << "overlapping regions are only a problem in place";
        EXPECT_NE(voiced->place(take, fewer, false, 0, "lane"), nullptr);
    }

    TEST_F(VoicedCodeTest, APlacedLaneIsTheJoinedPiecesWithTheAnswersGroupAndLeavesTheSourceAsItWas)
    {
        const auto take = voiced->add(ramp(), "take");
        const auto group = group_of("g", { { 100, 200 }, { 1000, 1050 } });
        const auto answer = voiced->answered(take, group,
            { channels_answer({ std::vector<double>(100, 0.5) }), channels_answer({ std::vector<double>(30, 0.25) }) }, true, "lane");

        const auto made = voiced->place(take, answer, false, 0, "lane");

        ASSERT_NE(made, nullptr);
        EXPECT_EQ(made->length, 130U);
        EXPECT_DOUBLE_EQ(channel(made)[0], 0.5);
        EXPECT_DOUBLE_EQ(channel(made)[100], 0.25);
        ASSERT_EQ(made->groups.size(), 1U);
        EXPECT_EQ(made->groups.front()->name, "lane");
        ASSERT_EQ(made->groups.front()->regions.size(), 2U);
        EXPECT_EQ(made->groups.front()->regions[1].start_coordinates[0], 100U);
        EXPECT_EQ(made->marked, nullptr);
        EXPECT_EQ(take->length, k_length);
        EXPECT_TRUE(take->groups.empty());
        EXPECT_DOUBLE_EQ(channel(take)[100], step(100));
    }

    TEST_F(VoicedCodeTest, MarkingChoosesTheMarksAndTheChoiceFollowsToWhatIsMadeFromTheSource)
    {
        const auto take = voiced->add(tones(), "tones");
        EXPECT_EQ(take->chosen, nullptr);

        voiced->select(100, 300);
        voiced->mark();
        ASSERT_NE(take->chosen, nullptr);
        EXPECT_EQ(take->chosen, take->marked);

        const auto other = group_of("other", { { 400, 500 } });
        take->groups.push_back(other);
        take->chosen = other;
        voiced->select(600, 700);
        voiced->mark();
        EXPECT_EQ(take->chosen, other) << "marking again leaves a choice that was made";

        voiced->select(2048, 12288);
        voiced->select_band(k_band_first, k_band_end);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));
        const auto made = voiced->apply();
        ASSERT_NE(made, nullptr);
        ASSERT_NE(made->chosen, nullptr);
        EXPECT_NE(made->chosen, other);
        EXPECT_EQ(made->chosen->name, "other");
        EXPECT_TRUE(std::ranges::find(made->groups, made->chosen) != made->groups.end());
    }

    TEST_F(VoicedCodeTest, OverlapAddedPiecesAreSummedWhereTheirRegionsLieAndTheLengthIsWhatTheWorkGave)
    {
        const auto take = voiced->add(ramp(), "take");
        const auto group = group_of("g", { { 1000, 1100 }, { 1050, 1150 } });
        const auto answer = voiced->answered(take, group,
            { channels_answer({ std::vector<double>(100, 0.5) }), channels_answer({ std::vector<double>(100, 0.25) }) }, true, "ola");

        const auto made = voiced->place(take, answer, false, 0, "ola", true);

        ASSERT_NE(made, nullptr);
        EXPECT_EQ(made->length, 150U) << "the earliest region's start to the latest piece's end, and no more";
        const auto heard = channel(made);
        EXPECT_DOUBLE_EQ(heard[0], 0.5);
        EXPECT_DOUBLE_EQ(heard[49], 0.5);
        EXPECT_DOUBLE_EQ(heard[50], 0.75);
        EXPECT_DOUBLE_EQ(heard[99], 0.75);
        EXPECT_DOUBLE_EQ(heard[100], 0.25);
        EXPECT_DOUBLE_EQ(heard[149], 0.25);
        ASSERT_EQ(made->groups.size(), 1U);
        ASSERT_EQ(made->groups.front()->regions.size(), 2U);
        EXPECT_EQ(made->groups.front()->regions[1].start_coordinates[0], 50U);
        EXPECT_EQ(made->groups.front()->regions[1].end_coordinates[0], 149U);
        EXPECT_EQ(take->length, k_length);

        const auto tapered = voiced->place(take, answer, false, 10, "ola", true);
        ASSERT_NE(tapered, nullptr);
        EXPECT_DOUBLE_EQ(channel(tapered)[0], 0.0);
        EXPECT_DOUBLE_EQ(channel(tapered)[10], 0.5);

        const auto joined = voiced->answered(take, group, { channels_answer({ std::vector<double>(80, 0.5) }) }, false, "x");
        EXPECT_EQ(voiced->place(take, joined, false, 0, "x", true), nullptr) << "a piece that does not say where it lies cannot be summed there";
        EXPECT_NE(voiced->place(take, joined, false, 0, "x"), nullptr);
    }

    TEST_F(VoicedCodeTest, OverlapAddingSumsOnlyWhatOverlapsAndJoinsTheRestWithNoGap)
    {
        const auto take = voiced->add(ramp(), "take");
        const auto group = group_of("g", { { 5000, 5050 }, { 1000, 1100 }, { 1050, 1150 } });
        const auto answer = voiced->answered(take, group,
            { channels_answer({ std::vector<double>(50, 0.125) }), channels_answer({ std::vector<double>(100, 0.5) }),
                channels_answer({ std::vector<double>(100, 0.25) }) },
            true, "ola");

        const auto made = voiced->place(take, answer, false, 0, "ola", true);

        ASSERT_NE(made, nullptr);
        EXPECT_EQ(made->length, 200U) << "the cluster of 150 frames and the 50 that follow it, nothing for the gap";
        const auto heard = channel(made);
        EXPECT_DOUBLE_EQ(heard[49], 0.5);
        EXPECT_DOUBLE_EQ(heard[50], 0.75);
        EXPECT_DOUBLE_EQ(heard[149], 0.25);
        EXPECT_DOUBLE_EQ(heard[150], 0.125);
        EXPECT_DOUBLE_EQ(heard[199], 0.125);
        ASSERT_EQ(made->groups.front()->regions.size(), 3U);
        EXPECT_EQ(made->groups.front()->regions[2].start_coordinates[0], 150U);
    }

    TEST_F(VoicedCodeTest, PickedOperationsOnAGroupDoNothingWithoutAView)
    {
        const auto take = voiced->add(ramp(), "take");
        const auto group = group_of("g", { { 100, 200 } });

        EXPECT_EQ(voiced->apply_operation(group), nullptr);
        EXPECT_EQ(voiced->apply_operation(nullptr), nullptr);
        EXPECT_EQ(voiced->sources().size(), 1U);
    }

} // namespace
} // namespace MayaFlux::Test
