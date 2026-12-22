#include "../../support/forma_rig.hpp"
#include "../../support/module_ids.hpp"
#include "../../support/test_metadata.hpp"
#include "../common/config_note_support.hpp"

#include "MayaFlux/Portal/Forma/Forma.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"
#include "MayaFlux/Portal/Graphics/ImageTarget.hpp"
#include "MayaFlux/Kriya/SamplingPipeline.hpp"
#include "MayaFlux/Yantra/Analyzers/PhonemeAnalyzer.hpp"
#include "MayaFlux/Yantra/Extractors/SpeechSegmenter.hpp"
#include "MayaFlux/Yantra/Sorters/RegionSelector.hpp"
#include "MayaFlux/Yantra/Transformers/TemporalTransformer.hpp"
#include "MayaFlux/Yantra/Workflows/Common/Audio/AnalysisView.hpp"
#include "MayaFlux/Yantra/Workflows/Common/Audio/AudioPlayer.hpp"
#include "MayaFlux/Yantra/Workflows/Common/View/OperationsView.hpp"
#include "MayaFlux/Yantra/Workflows/Common/View/RegionView.hpp"
#include "MayaFlux/Yantra/Workflows/Common/Audio/StackView.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/GrainNotes.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/GrainOperations.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/GrainView.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/ScatterTransformer.hpp"
#include "MayaFlux/Yantra/Workflows/Voiced/VoicedWorkflow.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::Voiced::VoicedWorkflow;
    using Stretch = VoicedWorkflow::Stretch;
    using Source = std::shared_ptr<Yantra::Common::AudioSource>;
    using Lane = Yantra::Common::AudioLane;
    using Part = Yantra::Common::AudioPart;
    using Tap = Yantra::Common::TapPart;
    using Map = Yantra::Common::TimeMapPart;
    using Shape = Yantra::Common::TimeShape;

    constexpr uint32_t k_voiced_view_wide = 1200;
    constexpr uint32_t k_voiced_view_tall = 700;
    constexpr uint64_t k_frames = 48000;

    class VoicedViewTest : public FormaRigTest {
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

            target =Portal::Graphics::get_texture_manager().create_image_target({ .width = k_voiced_view_wide, .height = k_voiced_view_tall });
            ASSERT_NE(target, nullptr);
            Yantra::Voiced::VoicedOptions options;
            options.pitch_weights = "data/tensors/none/missing.pt";
            voiced = std::make_unique<VoicedWorkflow>(frames.scheduler, buffer_manager,
                Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }), options);
        }

        void TearDown() override
        {
            take.reset();
            voiced.reset();
            target.reset();
            FormaRigTest::TearDown();
            if (!IsSkipped()) {
                Portal::Graphics::get_compute_press().shutdown();
                Portal::Graphics::get_render_flow().shutdown();
            }
        }

        static std::vector<Kakshya::Region> marks_of(const Source& source)
        {
            return source->marked ? source->marked->regions : std::vector<Kakshya::Region> {};
        }

        static std::shared_ptr<Kakshya::DynamicSoundStream> tone(uint32_t channels = 1)
        {
            std::vector<double> samples(k_frames);
            for (size_t i = 0; i < samples.size(); ++i) {
                samples[i] = 0.5 * std::sin(0.01 * static_cast<double>(i));
            }
            auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, channels);
            stream->write_frames(std::vector<std::span<const double>>(channels, std::span<const double>(samples)), 0);
            return stream;
        }

        /** Frames until @p done holds, as long as work on another thread may take, then two to lay out what it made. */
        template <typename Done>
        bool until(Done done)
        {
            for (int i = 0; i < 2000 && !done(); ++i) {
                frames.tick(1);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const bool held = done();
            frames.tick(2);
            return held;
        }

        /** Frames until every one of @p wanted is held, each measured on another thread. */
        void arrive(const std::vector<Source>& wanted)
        {
            EXPECT_TRUE(until([&] {
                const auto now = voiced->sources();
                return std::ranges::all_of(wanted, [&now](const Source& one) { return std::ranges::find(now, one) != now.end(); });
            })) << "a source made did not arrive";
        }

        /** As above, until @p count sources are held, for those made by a press. */
        void arrive(size_t count)
        {
            EXPECT_TRUE(until([&] { return voiced->sources().size() >= count; })) << "a source made did not arrive";
        }

        /** A left press and release in the middle of @p box, with no frame after it. */
        void feed_click(const Kinesis::AABB2D& box)
        {
            auto& ctx = voiced->surface().ctx();
            const double x = (box.center().x + 1.0) * 0.5 * k_voiced_view_wide;
            const double y = (1.0 - box.center().y) * 0.5 * k_voiced_view_tall;
            ctx.feed_move(x, y);
            ctx.feed_press(x, y, IO::MouseButtons::Left);
            ctx.feed_release(x, y, IO::MouseButtons::Left);
        }

        void open(uint32_t channels = 1)
        {
            take = voiced->add(tone(channels), "take");
            arrive({ take });
            frames.tick(1);
            voiced->set_editing(take, true);
            frames.tick(3);
        }

        template <typename... A>
        std::optional<Kinesis::AABB2D> area(const Source& source, A... part) const
        {
            const auto view = voiced->view(source);
            return view ? view->area(part...) : std::nullopt;
        }

        template <typename... A>
        void click(A... part)
        {
            const auto box = area(take, part...).value();
            const std::pair<double, double> middle {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
            drag(middle, middle, IO::MouseButtons::Left);
            frames.tick(3);
        }

        std::pair<double, double> over(const std::optional<Kinesis::AABB2D>& lane, uint64_t frame, float up = 0.5F) const
        {
            const auto time = area(take, Part::Time).value();
            const float x = time.min.x + time.width() * static_cast<float>(frame) / static_cast<float>(k_frames);
            const float y = lane.value().min.y + lane->height() * up;
            return { (x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - y) * 0.5 * k_voiced_view_tall };
        }

        std::pair<double, double> at(Lane lane, uint64_t frame, float up = 0.5F) const
        {
            return over(area(take, lane), frame, up);
        }

        void drag(std::pair<double, double> from, std::pair<double, double> to, IO::MouseButtons button)
        {
            auto& ctx = voiced->surface().ctx();
            ctx.feed_move(from.first, from.second);
            ctx.feed_press(from.first, from.second, button);
            ctx.feed_move(to.first, to.second);
            ctx.feed_release(to.first, to.second, button);
            frames.tick(1);
        }

        void click_view()
        {
            const auto where = at(Lane::Waveform, 20000, 0.5F);
            drag(where, where, IO::MouseButtons::Left);
            frames.tick(3);
        }

        void draw(std::pair<double, double> from, std::pair<double, double> to)
        {
            auto& ctx = voiced->surface().ctx();
            ctx.feed_modifiers(IO::Modifiers::Shift);
            drag(from, to, IO::MouseButtons::Left);
            ctx.feed_modifiers(IO::Modifiers {});
        }

        static std::vector<double> samples_of(const std::shared_ptr<Kakshya::DynamicSoundStream>& stream, uint32_t channel = 0)
        {
            std::vector<double> out(stream->get_num_frames());
            stream->get_channel_frames(std::span<double>(out), channel, 0);
            return out;
        }

        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::unique_ptr<VoicedWorkflow> voiced;
        Source take;
    };

    TEST_F(VoicedViewTest, ArrivingIsTheViewAndWhatIsAddedAppearsOnceMeasured)
    {
        frames.tick(3);
        EXPECT_TRUE(voiced->sources().empty());
        EXPECT_FALSE(voiced->active());
        voiced->play();
        voiced->mark();
        EXPECT_FALSE(voiced->apply());

        take = voiced->add(tone(), "take");
        const auto second = voiced->add(tone(), "take");
        EXPECT_TRUE(voiced->sources().empty()) << "nothing is held before a frame takes it in";
        arrive({ take, second });

        EXPECT_EQ(voiced->sources().size(), 2U);
        ASSERT_TRUE(voiced->active());
        EXPECT_TRUE(voiced->active() == take || voiced->active() == second) << "the first to arrive is active";
        voiced->activate(take);
        frames.tick(2);
        EXPECT_TRUE(area(take, Part::Time));
        EXPECT_TRUE(area(take, Part::Play));
        EXPECT_TRUE(area(take, Part::Switch));
        EXPECT_TRUE(area(take, Lane::Waveform));
        EXPECT_TRUE(area(take, Lane::Regions));
        EXPECT_FALSE(take->editing);
        EXPECT_FALSE(area(take, Lane::Spectrogram));
        EXPECT_FALSE(area(take, Lane::Pitch));
        EXPECT_FALSE(voiced->view(nullptr));
        EXPECT_TRUE(voiced->pitch(take).empty());

        EXPECT_THROW(voiced->add(nullptr, "none"), std::invalid_argument);
        EXPECT_THROW(voiced->add(std::make_shared<Kakshya::DynamicSoundStream>(48000, 1), "empty"), std::invalid_argument);
    }

    TEST_F(VoicedViewTest, ASourceThatIsNotHeldChangesNothing)
    {
        open();
        const auto foreign = std::make_shared<Yantra::Common::AudioSource>();
        foreign->name = take->name;
        foreign->stream = tone();

        voiced->activate(foreign);
        voiced->set_editing(foreign, true);
        voiced->set_visible(foreign, Yantra::Voiced::VoicedPlot::Waveform, false);
        voiced->activate(nullptr);
        voiced->set_editing(nullptr, true);
        frames.tick(3);

        EXPECT_EQ(voiced->active(), take);
        EXPECT_FALSE(foreign->editing);
        EXPECT_FALSE(foreign->hidden[0]);
        EXPECT_FALSE(voiced->visible(foreign, Yantra::Voiced::VoicedPlot::Waveform));
        EXPECT_FALSE(voiced->view(foreign));
        EXPECT_TRUE(voiced->pitch(foreign).empty());
        EXPECT_FALSE(voiced->capture(foreign));
        EXPECT_EQ(voiced->sources(), (std::vector<Source> { take }));
    }

    TEST_F(VoicedViewTest, TheLaneChainRunsOnAllOfTheSourceUntilAPartIsSelectedAndSaysWhichInTheDock)
    {
        open();
        const auto view = voiced->operations();
        ASSERT_NE(view, nullptr);
        frames.tick(3);
        EXPECT_TRUE(view->area("scope"));
        EXPECT_EQ(view->scope(), (std::pair<float, float> { 0.0F, 1.0F }));

        const auto length = static_cast<double>(voiced->active()->length);
        voiced->select(1000, 2000);
        frames.tick(3);
        EXPECT_NEAR(view->scope().first, 1000.0 / length, 1e-6);
        EXPECT_NEAR(view->scope().second, 2000.0 / length, 1e-6);

        voiced->select(500, 400);
        frames.tick(3);
        EXPECT_EQ(view->scope(), (std::pair<float, float> { 0.0F, 1.0F }));
    }

    TEST_F(VoicedViewTest, SourcesThatReadAlikeStaySeparate)
    {
        const auto first = voiced->add(tone(), "same");
        const auto second = voiced->add(tone(), "same");
        arrive({ first, second });
        ASSERT_NE(first, second);
        EXPECT_EQ(first->name, second->name);

        voiced->activate(second);
        voiced->select(1000, 2000);
        voiced->mark();
        voiced->set_editing(second, true);
        frames.tick(3);

        EXPECT_TRUE(marks_of(first).empty());
        EXPECT_EQ(marks_of(second).size(), 1U);
        EXPECT_FALSE(first->editing);
        EXPECT_FALSE(area(first, Lane::Spectrogram));
        EXPECT_TRUE(area(second, Lane::Spectrogram));
        ASSERT_TRUE(voiced->view(first));
        EXPECT_EQ(voiced->view(first)->source(), first);
        EXPECT_EQ(voiced->view(second)->source(), second);
    }

    TEST_F(VoicedViewTest, ManyAddedFromSeveralThreadsAtOnceAllArriveOnce)
    {
        constexpr size_t threads = 4;
        constexpr size_t each = 50;
        std::vector<std::vector<Source>> made(threads);
        std::vector<std::thread> adding;
        for (size_t t = 0; t < threads; ++t) {
            adding.emplace_back([this, &made, t] {
                for (size_t i = 0; i < each; ++i) {
                    auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
                    const std::vector<double> samples(512, 0.25);
                    stream->write_frames(std::vector<std::span<const double>> { samples }, 0);
                    made[t].push_back(voiced->add(stream, "n"));
                }
            });
        }
        for (auto& one : adding) {
            one.join();
        }
        std::vector<Source> taken;
        for (const auto& some : made) {
            taken.insert(taken.end(), some.begin(), some.end());
        }
        ASSERT_EQ(taken.size(), threads * each);
        EXPECT_TRUE(std::ranges::none_of(taken, [](const Source& one) { return !one; }));

        arrive(taken);
        auto held = voiced->sources();
        EXPECT_EQ(held.size(), taken.size()) << "none arrives twice";
        std::ranges::sort(held);
        std::ranges::sort(taken);
        EXPECT_EQ(held, taken);
    }

    TEST_F(VoicedViewTest, APartThatIsNotShownHasNoArea)
    {
        open();
        EXPECT_FALSE(area(take, Tap::Play, size_t { 0 }));
        EXPECT_FALSE(voiced->view(take)->output_area(0, 0));
        EXPECT_FALSE(area(take, Map::Graph));
        EXPECT_FALSE(area(take, Shape::Linear));

        click(Part::AddTap);
        EXPECT_TRUE(area(take, Tap::Play, size_t { 0 }));
        EXPECT_FALSE(area(take, Tap::Play, size_t { 1 }));
        EXPECT_FALSE(voiced->view(take)->output_area(1, 0));
        EXPECT_FALSE(voiced->view(take)->output_area(0, take->outputs));
        EXPECT_FALSE(area(take, Map::Graph));

        const auto box = voiced->view(take)->output_area(0, 0);
        ASSERT_TRUE(box);
        ASSERT_TRUE(take->tap_routed(0, 0));
        const std::pair<double, double> middle {
            (box->center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box->center().y) * 0.5 * k_voiced_view_tall
        };
        drag(middle, middle, IO::MouseButtons::Left);
        frames.tick(3);
        EXPECT_FALSE(take->tap_routed(0, 0));
    }

    TEST_F(VoicedViewTest, TheRightButtonSelectsAndTheLeftOneDoesNot)
    {
        open();

        drag(at(Lane::Waveform, 12000), at(Lane::Waveform, 24000), IO::MouseButtons::Left);
        EXPECT_FALSE(voiced->selection());
        voiced->revert();

        drag(at(Lane::Spectrogram, 12000), at(Lane::Spectrogram, 24000), IO::MouseButtons::Right);
        ASSERT_TRUE(voiced->selection());
        EXPECT_NEAR(static_cast<double>(voiced->selection()->first), 12000.0, 100.0);
        EXPECT_NEAR(static_cast<double>(voiced->selection()->second), 24000.0, 100.0);

        voiced->zoom_to_selection();
        EXPECT_NEAR(static_cast<double>(voiced->shown().first), 12000.0, 100.0);
        voiced->show_all();
        EXPECT_EQ(voiced->shown(), (Stretch { 0, k_frames }));

        voiced->select(500, 400);
        EXPECT_FALSE(voiced->selection());
        voiced->select(100, k_frames * 4);
        EXPECT_EQ(voiced->selection(), (Stretch { 100, k_frames }));
    }

    TEST_F(VoicedViewTest, ARightDragInTheSpectrogramSelectsTheBinsItSpansAndOneOnTheWaveformSelectsNone)
    {
        open();
        const auto bins_at = [](double fraction) {
            const double band = fraction * Yantra::Common::k_audio_bands;
            const auto index = std::min<size_t>(static_cast<size_t>(band), Yantra::Common::k_audio_bands - 1);
            const auto& edges = Yantra::Common::band_bins();
            return std::lerp(static_cast<double>(edges[index]), static_cast<double>(edges[index + 1]), band - static_cast<double>(index));
        };

        drag(at(Lane::Waveform, 12000, 0.2F), at(Lane::Waveform, 24000, 0.8F), IO::MouseButtons::Right);
        ASSERT_TRUE(voiced->selection());
        EXPECT_EQ(voiced->band(), std::nullopt);

        drag(at(Lane::Spectrogram, 12000, 0.25F), at(Lane::Spectrogram, 24000, 0.5F), IO::MouseButtons::Right);
        ASSERT_TRUE(voiced->selection());
        ASSERT_TRUE(voiced->band());
        EXPECT_NEAR(static_cast<double>(voiced->band()->first), bins_at(0.25), 4.0);
        EXPECT_NEAR(static_cast<double>(voiced->band()->second), bins_at(0.5), 4.0);
        EXPECT_GT(voiced->band()->second, voiced->band()->first);

        drag(at(Lane::Waveform, 6000, 0.2F), at(Lane::Waveform, 9000, 0.8F), IO::MouseButtons::Right);
        EXPECT_EQ(voiced->band(), std::nullopt) << "a new selection that does not reach the spectrogram drops the band";

        drag(at(Lane::Spectrogram, 12000, 0.25F), at(Lane::Spectrogram, 24000, 0.5F), IO::MouseButtons::Right);
        ASSERT_TRUE(voiced->band());
        const auto here = at(Lane::Spectrogram, 30000, 0.9F);
        drag(here, here, IO::MouseButtons::Right);
        EXPECT_FALSE(voiced->selection());
        EXPECT_EQ(voiced->band(), std::nullopt) << "a click clears the band with the selection";
    }

    TEST_F(VoicedViewTest, AZoomedSpectrogramMapsTheSamePointerToAHigherBand)
    {
        open();
        const auto drag_band = [this] {
            drag(at(Lane::Spectrogram, 12000, 0.25F), at(Lane::Spectrogram, 24000, 0.5F), IO::MouseButtons::Right);
            return voiced->band();
        };
        const auto whole = drag_band();
        ASSERT_TRUE(whole);

        take->shown[static_cast<size_t>(Lane::Spectrogram)] = { .min = 0.5, .max = 1.0 };
        frames.tick(3);
        const auto zoomed = drag_band();

        ASSERT_TRUE(zoomed);
        EXPECT_GT(zoomed->first, whole->first);
        EXPECT_GT(zoomed->second, whole->second);
        EXPECT_LE(zoomed->second, Yantra::Common::k_audio_window / 2 + 1);
    }

    TEST_F(VoicedViewTest, AnEditFromTheViewsSelectionIsARowWithTheTimeAndBinsItWasDraggedOver)
    {
        open();
        drag(at(Lane::Spectrogram, 12000, 0.25F), at(Lane::Spectrogram, 24000, 0.5F), IO::MouseButtons::Right);
        ASSERT_TRUE(voiced->band());

        ASSERT_TRUE(voiced->edit(0.0, 1.0));

        ASSERT_NE(take->queued, nullptr);
        const auto& region = take->queued->regions.front();
        EXPECT_EQ(region.start_coordinates.at(0), voiced->selection()->first);
        EXPECT_EQ(region.end_coordinates.at(0), voiced->selection()->second - 1);
        EXPECT_EQ(region.start_coordinates.at(1), voiced->band()->first);
        EXPECT_EQ(region.end_coordinates.at(1), voiced->band()->second - 1);
        EXPECT_EQ(voiced->sources().size(), 1U);
        const auto made = voiced->apply();
        ASSERT_NE(made, nullptr);
        EXPECT_EQ(voiced->sources().size(), 1U) << "held only once measured";
        arrive({ made });
        EXPECT_EQ(voiced->sources().size(), 2U);
    }

    TEST_F(VoicedViewTest, TheStackPanelTakesTheColumnListsTheRowsAndItsButtonsDoWhatTheySay)
    {
        open();
        drag(at(Lane::Spectrogram, 12000, 0.25F), at(Lane::Spectrogram, 24000, 0.5F), IO::MouseButtons::Right);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));
        voiced->draw_level(0, 0.5, k_frames, 0.5);
        ASSERT_TRUE(voiced->edit(0.5, 1.0));
        EXPECT_EQ(voiced->stack_panel(), nullptr);

        voiced->show_stack(true);
        frames.tick(3);
        const auto panel = voiced->stack_panel();
        ASSERT_NE(panel, nullptr);

        for (const char* part : { "row 0", "row 1", "row 2", "enable 2", "to here 2", "remove 2", "apply all", "clear" }) {
            EXPECT_TRUE(panel->area(part)) << part;
        }
        EXPECT_FALSE(panel->area("row 3"));

        const auto press = [&](std::string_view part) {
            const auto box = panel->area(part).value();
            const std::pair<double, double> middle {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
            drag(middle, middle, IO::MouseButtons::Left);
            frames.tick(2);
        };

        press("enable 1");
        EXPECT_FALSE(voiced->stack()[1].second);
        press("enable 1");
        EXPECT_TRUE(voiced->stack()[1].second);

        press("to here 0");
        arrive(2);
        EXPECT_EQ(voiced->sources().size(), 2U) << "the first row alone made a stream";
        voiced->activate(take);
        frames.tick(2);

        press("remove 1");
        EXPECT_EQ(voiced->stack().size(), 2U);
        EXPECT_FALSE(take->level.drawn);
        EXPECT_FALSE(panel->area("row 2")) << "the panel follows a row going";

        press("apply all");
        arrive(3);
        EXPECT_EQ(voiced->sources().size(), 3U);
        voiced->activate(take);
        frames.tick(2);

        press("clear");
        EXPECT_TRUE(voiced->stack().empty());
        EXPECT_FALSE(panel->area("row 0"));
        EXPECT_TRUE(panel->area("apply all"));

        voiced->show_stack(false);
        frames.tick(3);
        EXPECT_EQ(voiced->stack_panel(), nullptr);
    }

    TEST_F(VoicedViewTest, TheRegionsPanelOffersWhereToRunAndHowToPlaceAndSharesItsPlaceWithTheOtherPanels)
    {
        open();
        EXPECT_EQ(voiced->regions_panel(), nullptr);
        EXPECT_FALSE(voiced->regions_shown());

        voiced->show_regions(true);
        frames.tick(3);
        const auto panel = voiced->regions_panel();
        ASSERT_NE(panel, nullptr);
        for (const char* part : { "row on", "row each", "row in_place", "row crossfade" }) {
            EXPECT_TRUE(panel->area(part)) << part;
        }

        voiced->show_stack(true);
        frames.tick(3);
        EXPECT_FALSE(voiced->regions_shown());
        EXPECT_EQ(voiced->regions_panel(), nullptr);
        EXPECT_NE(voiced->stack_panel(), nullptr);

        voiced->show_regions(true);
        frames.tick(3);
        EXPECT_FALSE(voiced->stack_shown());
        EXPECT_NE(voiced->regions_panel(), nullptr);

        voiced->show_analysis(true);
        frames.tick(3);
        EXPECT_FALSE(voiced->regions_shown());

        voiced->show_regions(true);
        voiced->show_regions(false);
        frames.tick(3);
        EXPECT_EQ(voiced->regions_panel(), nullptr);
    }

    TEST_F(VoicedViewTest, ASelectedEditShowsItsConfigAndACurveRowOrADroppedRowShowsNone)
    {
        open();
        drag(at(Lane::Spectrogram, 12000, 0.25F), at(Lane::Spectrogram, 24000, 0.5F), IO::MouseButtons::Right);
        ASSERT_TRUE(voiced->edit(0.0, 1.0));
        voiced->draw_level(0, 0.5, k_frames, 0.5);
        voiced->show_stack(true);
        frames.tick(3);
        const auto panel = voiced->stack_panel();
        ASSERT_NE(panel, nullptr);
        EXPECT_EQ(panel->config(), nullptr);

        panel->select(0);
        frames.tick(2);
        EXPECT_NE(panel->config(), nullptr);

        panel->select(1);
        frames.tick(2);
        EXPECT_EQ(panel->config(), nullptr) << "a curve has no config";

        panel->select(0);
        frames.tick(2);
        ASSERT_NE(panel->config(), nullptr);
        voiced->remove_row(0);
        frames.tick(2);
        EXPECT_FALSE(panel->selected() && *panel->selected() >= voiced->stack().size());
        EXPECT_FALSE(panel->area("row 1"));
        EXPECT_EQ(panel->config(), nullptr);

        panel->select(7);
        EXPECT_EQ(panel->selected(), std::nullopt);
    }

    TEST_F(VoicedViewTest, MarkAndUnmarkAreOneButtonThatReadsAsWhatItWillDo)
    {
        open();
        const auto press = [this](std::string_view part) {
            const auto box = voiced->toolbar_area(part).value();
            const std::pair<double, double> middle {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
            drag(middle, middle, IO::MouseButtons::Left);
            frames.tick(3);
        };

        EXPECT_FALSE(voiced->toolbar_area("Mark")) << "nothing is selected to mark";
        EXPECT_FALSE(voiced->toolbar_area("Unmark"));
        EXPECT_FALSE(voiced->toolbar_area("Delete Mark"));
        voiced->select_band(40, 60);
        frames.tick(3);
        EXPECT_FALSE(voiced->toolbar_area("Mark")) << "a band alone is no stretch of time to mark";
        voiced->select_band(40, 40);

        voiced->select(12000, 24000);
        frames.tick(3);
        ASSERT_TRUE(voiced->toolbar_area("Mark"));
        press("Mark");
        ASSERT_EQ(marks_of(take).size(), 1U);
        EXPECT_TRUE(take->taken) << "a mark just made is the one taken";
        EXPECT_TRUE(voiced->toolbar_area("Unmark"));
        EXPECT_FALSE(voiced->toolbar_area("Mark"));

        press("Unmark");
        EXPECT_TRUE(marks_of(take).empty());
        EXPECT_FALSE(take->taken);
        EXPECT_TRUE(voiced->toolbar_area("Mark"));
        EXPECT_FALSE(voiced->toolbar_area("Unmark"));

        voiced->select(12000, 24000);
        frames.tick(3);
        press("Mark");
        voiced->select(30000, 40000);
        frames.tick(3);
        EXPECT_TRUE(voiced->toolbar_area("Mark")) << "another stretch is selected, so it marks again";
        press("Mark");
        ASSERT_EQ(marks_of(take).size(), 2U);
        EXPECT_TRUE(voiced->toolbar_area("Unmark"));

        voiced->select(100, 200);
        frames.tick(3);
        EXPECT_TRUE(voiced->toolbar_area("Mark")) << "a selection that is not the taken mark never unmarks it";
        voiced->select(30000, 40000);
        frames.tick(3);
        press("Unmark");
        EXPECT_EQ(marks_of(take).size(), 1U) << "only the taken one goes";
        EXPECT_EQ(marks_of(take).front().start_coordinates[0], 12000U);
        EXPECT_TRUE(voiced->toolbar_area("Mark"));
    }

    TEST_F(VoicedViewTest, ThePlotsMenuTogglesEachPlotAndStaysOpenAndTheOldButtonsAreGone)
    {
        open();
        const auto press = [this](std::string_view part) {
            const auto box = voiced->toolbar_area(part).value();
            const std::pair<double, double> middle {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
            drag(middle, middle, IO::MouseButtons::Left);
            frames.tick(3);
        };
        for (const char* gone : { "waveform", "spectrogram", "pitch", "Apply", "Revert", "Stack", "Delete Mark", "plot" }) {
            EXPECT_FALSE(voiced->toolbar_area(gone)) << gone << " is not a button while no menu is open";
        }

        press("Plots");
        for (const char* row : { "waveform", "spectrogram", "pitch", "analysis" }) {
            EXPECT_TRUE(voiced->toolbar_area(row)) << row;
        }
        EXPECT_FALSE(voiced->toolbar_area("Apply")) << "only the open menu's rows show";

        press("pitch");
        EXPECT_FALSE(voiced->plot_shown(Yantra::Voiced::VoicedPlot::Pitch));
        EXPECT_TRUE(voiced->plot_shown(Yantra::Voiced::VoicedPlot::Waveform));
        EXPECT_TRUE(voiced->toolbar_area("spectrogram")) << "the menu stays open for the next toggle";
        press("spectrogram");
        EXPECT_FALSE(voiced->plot_shown(Yantra::Voiced::VoicedPlot::Spectrogram));
        press("pitch");
        press("spectrogram");
        EXPECT_TRUE(voiced->plot_shown(Yantra::Voiced::VoicedPlot::Pitch));
        EXPECT_TRUE(voiced->plot_shown(Yantra::Voiced::VoicedPlot::Spectrogram));

        press("analysis");
        EXPECT_FALSE(voiced->toolbar_area("waveform")) << "choosing a row that opens something closes the menu";
        EXPECT_TRUE(voiced->analysis_shown());
        EXPECT_NE(voiced->analysis_panel(), nullptr);
        press("Plots");
        EXPECT_TRUE(voiced->toolbar_area("waveform"));
        press("Plots");
        EXPECT_FALSE(voiced->toolbar_area("waveform")) << "the same button closes it";
    }

    TEST_F(VoicedViewTest, TheActionsMenuHoldsStackApplyAndRevertAndOnlyOneMenuIsOpen)
    {
        open();
        const auto press = [this](std::string_view part) {
            const auto box = voiced->toolbar_area(part).value();
            const std::pair<double, double> middle {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
            drag(middle, middle, IO::MouseButtons::Left);
            frames.tick(3);
        };

        voiced->select(12000, 24000);
        frames.tick(3);
        press("Actions");
        for (const char* row : { "Stack", "Apply", "Revert" }) {
            EXPECT_TRUE(voiced->toolbar_area(row)) << row;
        }
        EXPECT_FALSE(voiced->toolbar_area("waveform"));
        press("Plots");
        EXPECT_TRUE(voiced->toolbar_area("waveform"));
        EXPECT_FALSE(voiced->toolbar_area("Apply")) << "opening one closes the other";

        press("Actions");
        press("Stack");
        EXPECT_TRUE(voiced->stack_shown());
        EXPECT_FALSE(voiced->toolbar_area("Apply")) << "choosing closes the menu";
        press("Actions");
        press("Stack");
        EXPECT_FALSE(voiced->stack_shown());

        voiced->draw_level(0, 0.5, k_frames, 0.5);
        press("Actions");
        press("Apply");
        arrive(2);
        EXPECT_EQ(voiced->sources().size(), 2U);
        voiced->activate(take);
        frames.tick(2);

        press("Actions");
        press("Revert");
        EXPECT_FALSE(take->level.drawn);
        EXPECT_TRUE(voiced->stack().empty());
        press("Actions");
        press("Apply");
        EXPECT_EQ(voiced->sources().size(), 2U) << "nothing left to apply";
    }

    TEST_F(VoicedViewTest, ActionsIsOnTheToolbarWhileSomethingIsSelectedDrawnOrMarked)
    {
        open();
        const auto press = [this](std::string_view part) {
            const auto box = voiced->toolbar_area(part).value();
            const std::pair<double, double> middle {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
            drag(middle, middle, IO::MouseButtons::Left);
            frames.tick(3);
        };

        EXPECT_FALSE(voiced->toolbar_area("Actions")) << "nothing to act on";
        EXPECT_TRUE(voiced->toolbar_area("Plots")) << "the rest of the editor's toolbar is there";

        voiced->select(12000, 24000);
        frames.tick(3);
        ASSERT_TRUE(voiced->toolbar_area("Actions")) << "a selection";
        press("Actions");
        EXPECT_TRUE(voiced->toolbar_area("Stack"));

        voiced->select(500, 400);
        frames.tick(3);
        EXPECT_FALSE(voiced->toolbar_area("Actions")) << "the selection went";
        EXPECT_FALSE(voiced->toolbar_area("Stack")) << "and the open menu closed with it";

        voiced->draw_level(0, 0.5, k_frames, 0.5);
        frames.tick(3);
        EXPECT_TRUE(voiced->toolbar_area("Actions")) << "a drawn curve";

        voiced->revert();
        frames.tick(3);
        EXPECT_FALSE(voiced->toolbar_area("Actions")) << "the curve was dropped";

        voiced->select(12000, 24000);
        voiced->select_band(40, 60);
        ASSERT_TRUE(voiced->edit(0.2, 1.0));
        voiced->select_band(40, 40);
        voiced->select(500, 400);
        frames.tick(3);
        EXPECT_FALSE(voiced->stack().empty());
        EXPECT_FALSE(voiced->toolbar_area("Actions")) << "an edit waiting in the stack is not a selection, a curve or a mark";
        voiced->revert();

        auto found = std::make_shared<Kakshya::RegionGroup>("found");
        found->add_region(Kakshya::Region::audio_span(1000, 2000, 0, 0));
        take->groups.push_back(found);
        frames.tick(3);
        EXPECT_FALSE(voiced->toolbar_area("Actions")) << "a group an operation found is not a mark";

        voiced->select(12000, 24000);
        voiced->mark();
        voiced->select(500, 400);
        frames.tick(3);
        EXPECT_TRUE(voiced->toolbar_area("Actions")) << "a marked region";
    }

    TEST_F(VoicedViewTest, FocusIsOnTheToolbarWhileTheLaneIsZoomedInTime)
    {
        open();
        EXPECT_FALSE(voiced->toolbar_area("Focus")) << "the whole lane is shown";

        voiced->select(12000, 14000);
        voiced->zoom_to_selection();
        frames.tick(3);
        EXPECT_TRUE(voiced->toolbar_area("Focus")) << "zoomed to the selection";

        voiced->select(500, 400);
        frames.tick(3);
        EXPECT_TRUE(voiced->toolbar_area("Focus")) << "the zoom stays when the selection goes";

        voiced->show_all();
        frames.tick(3);
        EXPECT_FALSE(voiced->toolbar_area("Focus")) << "the whole lane again";
    }

    TEST_F(VoicedViewTest, ARightDragKeepsGoingWhileTheToolbarChangesUnderIt)
    {
        open();
        auto& ctx = voiced->surface().ctx();
        const auto view = voiced->view(take);
        ASSERT_TRUE(view);
        const uint64_t slack = 2 * k_frames / k_voiced_view_wide;
        const auto from = at(Lane::Waveform, 12000);
        const auto first = at(Lane::Waveform, 20000);
        const auto last = at(Lane::Waveform, 36000);

        ctx.feed_press(from.first, from.second, IO::MouseButtons::Right);
        ctx.feed_move(first.first, first.second);
        frames.tick(2);
        ASSERT_TRUE(voiced->toolbar_area("Edit")) << "the selection made so far brings Edit";
        ASSERT_TRUE(voiced->toolbar_area("Actions"));

        ctx.feed_move(last.first, last.second);
        frames.tick(1);
        EXPECT_EQ(view->pointer(), Yantra::Common::AudioPointer::Selecting) << "the drag is still held";
        ctx.feed_release(last.first, last.second, IO::MouseButtons::Right);
        frames.tick(2);

        ASSERT_TRUE(voiced->selection());
        EXPECT_NEAR(static_cast<double>(voiced->selection()->first), 12000.0, static_cast<double>(slack));
        EXPECT_NEAR(static_cast<double>(voiced->selection()->second), 36000.0, static_cast<double>(slack)) << "the drag reached where it was let go";
    }

    TEST_F(VoicedViewTest, PiecesAChainLaidOnAGroupBecomeALaneWithARegionEachSayingWhereItCameFrom)
    {
        auto registry = Yantra::make_default_registry();
        registry.add<Yantra::Granular::ScatterTransformer>();
        Yantra::Voiced::VoicedOptions options;
        options.pitch_weights = "data/tensors/none/missing.pt";
        options.operations = std::make_shared<const Yantra::OperationRegistry>(std::move(registry));
        voiced.reset();
        voiced = std::make_unique<VoicedWorkflow>(frames.scheduler, buffer_manager,
            Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }), options);
        open();

        const std::vector<std::pair<uint64_t, uint64_t>> marked { { 1000, 5000 }, { 20000, 24000 }, { 30000, 34000 } };
        for (const auto& [first, end] : marked) {
            voiced->select(first, end);
            voiced->mark();
        }
        ASSERT_TRUE(take->marked);
        ASSERT_EQ(take->marked->regions.size(), 3U);

        const auto chain = voiced->open_regions_operations();
        frames.tick(3);
        ASSERT_NE(chain, nullptr);
        ASSERT_TRUE(chain->add("ScatterTransformer"));

        const auto made = voiced->apply_operation(take->marked, false);
        ASSERT_NE(made, nullptr);
        constexpr uint64_t gap = 1200;
        EXPECT_EQ(made->length, 2 * gap + 4000) << "a grain every 25 ms, each 4000 frames";

        const auto lane = std::ranges::find(made->groups, std::string("ScatterTransformer"),
            [](const auto& group) { return group->name; });
        ASSERT_NE(lane, made->groups.end()) << "the pieces are a lane of the new source";
        const auto& pieces = (*lane)->regions;
        ASSERT_EQ(pieces.size(), 3U);
        for (size_t i = 0; i < pieces.size(); ++i) {
            EXPECT_EQ(pieces[i].start_coordinates[0], i * gap) << i;
            EXPECT_EQ(pieces[i].end_coordinates[0], i * gap + 4000 - 1) << i;
            const auto* from = pieces[i].get(Yantra::Common::replaces());
            ASSERT_NE(from, nullptr) << i;
            EXPECT_EQ(*from, marked[i]) << "each piece says the stretch of the lane it was read from";
        }
    }

    TEST_F(VoicedViewTest, WhilePreviewingEachRunReplacesTheStreamTheRunBeforeMade)
    {
        open();
        const auto view = voiced->operations();
        ASSERT_NE(view, nullptr);
        ASSERT_TRUE(view->add("TemporalTransformer"));
        voiced->select(12000, 24000);
        frames.tick(3);
        const auto press = [this, &view](std::string_view part) {
            const auto box = view->area(part);
            ASSERT_TRUE(box) << part;
            feed_click(*box);
            frames.tick(3);
        };

        press("preview");
        const auto first = voiced->apply_operation();
        ASSERT_NE(first, nullptr) << view->problem();
        arrive({ first });
        const auto second = voiced->apply_operation();
        ASSERT_NE(second, nullptr);
        arrive({ second });

        auto held = voiced->sources();
        EXPECT_EQ(held.size(), 2U) << "the first preview made way for the second";
        EXPECT_EQ(std::ranges::find(held, first), held.end());
        EXPECT_NE(std::ranges::find(held, take), held.end()) << "what the runs were made from is never replaced";

        press("preview");
        const auto third = voiced->apply_operation();
        ASSERT_NE(third, nullptr);
        arrive({ third });
        held = voiced->sources();
        EXPECT_EQ(held.size(), 3U);
        EXPECT_NE(std::ranges::find(held, second), held.end()) << "turned off, the last preview stays";
    }

    TEST_F(VoicedViewTest, RenderIsOneToolbarButtonThatOpensAndClosesTheRenderPane)
    {
        open();
        const auto press = [this](std::string_view part) {
            const auto box = voiced->toolbar_area(part).value();
            const std::pair<double, double> middle {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
            drag(middle, middle, IO::MouseButtons::Left);
            frames.tick(3);
        };

        ASSERT_TRUE(voiced->toolbar_area("Render"));
        press("Render");
        EXPECT_TRUE(voiced->render_shown());
        EXPECT_FALSE(voiced->recording()) << "opening the pane records nothing";
        press("Render");
        EXPECT_FALSE(voiced->render_shown());
        EXPECT_FALSE(voiced->recording());
    }

    TEST_F(VoicedViewTest, APressInAViewClosesAnOpenMenuWithoutAnythingElseHappening)
    {
        open();
        const auto box = voiced->toolbar_area("Plots").value();
        drag({ (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall },
            { (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall }, IO::MouseButtons::Left);
        frames.tick(3);
        ASSERT_TRUE(voiced->toolbar_area("waveform"));

        const auto where = at(Lane::Spectrogram, 20000, 0.5F);
        drag(where, where, IO::MouseButtons::Left);
        frames.tick(3);

        EXPECT_FALSE(voiced->toolbar_area("waveform"));
        EXPECT_TRUE(voiced->plot_shown(Yantra::Voiced::VoicedPlot::Waveform));
    }

    TEST_F(VoicedViewTest, TheAnalysisSidebarListsEveryMethodAndTogglesItsCurveAndStaysOpen)
    {
        open();
        const auto offered = voiced->measures();
        ASSERT_FALSE(offered.empty());
        voiced->show_analysis(true);
        frames.tick(3);
        const auto panel = voiced->analysis_panel();
        ASSERT_NE(panel, nullptr);

        const auto press_box = [&](const Kinesis::AABB2D& box) {
            const std::pair<double, double> middle {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
            drag(middle, middle, IO::MouseButtons::Left);
            frames.tick(3);
        };
        const auto press = [&](size_t method) { press_box(panel->area(method).value()); };

        for (size_t i = 0; i < offered.size(); ++i) {
            EXPECT_FALSE(panel->area(i)) << "an analyzer is closed until it is pressed: " << offered[i].first;
        }
        EXPECT_TRUE(panel->area(offered.front().first));
        EXPECT_FALSE(panel->opened(offered.front().first));
        for (size_t i = 0; i < offered.size(); ++i) {
            if (i == 0 || offered[i].first != offered[i - 1].first) {
                press_box(panel->area(offered[i].first).value());
                EXPECT_TRUE(panel->opened(offered[i].first));
            }
        }
        for (size_t i = 0; i < offered.size(); ++i) {
            ASSERT_TRUE(panel->area(i)) << offered[i].first << " " << offered[i].second;
        }
        EXPECT_FALSE(panel->area(offered.size()));
        EXPECT_FALSE(panel->area("no such analyzer"));

        press_box(panel->area(offered.front().first).value());
        EXPECT_FALSE(panel->opened(offered.front().first));
        EXPECT_FALSE(panel->area(size_t { 0 })) << "pressing an analyzer again closes it";
        press_box(panel->area(offered.front().first).value());

        EXPECT_TRUE(take->curves.empty());
        press(0);
        ASSERT_TRUE(until([&] { return take->curves.size() == 1; })) << "the curve is measured off the frame and lands";
        EXPECT_EQ(take->curves[0]->name, offered[0].first + " " + offered[0].second);
        EXPECT_TRUE(voiced->analysis_shown()) << "the sidebar stays open";
        press(1);
        EXPECT_TRUE(until([&] { return take->curves.size() == 2; }));
        press(0);
        ASSERT_EQ(take->curves.size(), 1U) << "a method that is drawn is taken away by pressing it again";
        EXPECT_EQ(take->curves[0]->name, offered[1].first + " " + offered[1].second);
        EXPECT_TRUE(panel->area(0)) << "the panel was laid out again, not lost";

        ASSERT_TRUE(panel->clear_area());
        press_box(*panel->clear_area());
        EXPECT_TRUE(take->curves.empty()) << "clear takes every curve away";
        EXPECT_TRUE(voiced->analysis_shown()) << "and keeps the sidebar";
        EXPECT_TRUE(panel->area(0));
    }

    TEST_F(VoicedViewTest, APlotPressedAgainBeforeItLandsIsTakenBack)
    {
        open();
        const auto offered = voiced->measures();
        ASSERT_GE(offered.size(), 2U);
        voiced->show_analysis(true);
        frames.tick(3);
        const auto panel = voiced->analysis_panel();
        ASSERT_NE(panel, nullptr);
        feed_click(panel->area(offered.front().first).value());
        frames.tick(3);
        ASSERT_TRUE(panel->area(size_t { 0 }));
        ASSERT_TRUE(panel->area(size_t { 1 }));

        feed_click(panel->area(size_t { 0 }).value());
        feed_click(panel->area(size_t { 0 }).value());
        EXPECT_TRUE(take->curves.empty()) << "nothing is drawn in line";
        feed_click(panel->area(size_t { 1 }).value());

        ASSERT_TRUE(until([&] { return !take->curves.empty(); }));
        for (int i = 0; i < 100; ++i) {
            frames.tick(1);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        ASSERT_EQ(take->curves.size(), 1U) << "the method pressed twice never lands";
        EXPECT_EQ(take->curves[0]->name, offered[1].first + " " + offered[1].second);
    }

    TEST_F(VoicedViewTest, TheAnalysisSidebarAndTheStackShareTheColumnAndShowingOneHidesTheOther)
    {
        open();
        voiced->show_stack(true);
        frames.tick(3);
        EXPECT_NE(voiced->stack_panel(), nullptr);
        EXPECT_EQ(voiced->analysis_panel(), nullptr);

        voiced->show_analysis(true);
        frames.tick(3);
        EXPECT_FALSE(voiced->stack_shown());
        EXPECT_EQ(voiced->stack_panel(), nullptr);
        EXPECT_NE(voiced->analysis_panel(), nullptr);

        voiced->show_stack(true);
        frames.tick(3);
        EXPECT_FALSE(voiced->analysis_shown());
        EXPECT_NE(voiced->stack_panel(), nullptr);

        voiced->show_stack(false);
        voiced->show_analysis(false);
        frames.tick(3);
        EXPECT_EQ(voiced->stack_panel(), nullptr);
        EXPECT_EQ(voiced->analysis_panel(), nullptr);
    }

    TEST_F(VoicedViewTest, BothSidePanelsHaveACloseButtonAndEscapeClosesTheMenuFirstThenThePanel)
    {
        open();
        const auto press_at = [this](const Kinesis::AABB2D& box) {
            const std::pair<double, double> middle {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
            drag(middle, middle, IO::MouseButtons::Left);
            frames.tick(3);
        };

        voiced->show_stack(true);
        frames.tick(3);
        ASSERT_NE(voiced->stack_panel(), nullptr);
        press_at(voiced->stack_panel()->area("close").value());
        EXPECT_FALSE(voiced->stack_shown());
        EXPECT_EQ(voiced->stack_panel(), nullptr);

        voiced->show_analysis(true);
        frames.tick(3);
        ASSERT_NE(voiced->analysis_panel(), nullptr);
        ASSERT_TRUE(voiced->analysis_panel()->close_area());
        press_at(*voiced->analysis_panel()->close_area());
        EXPECT_FALSE(voiced->analysis_shown());
        EXPECT_EQ(voiced->analysis_panel(), nullptr);

        voiced->show_stack(true);
        frames.tick(3);
        press_at(voiced->toolbar_area("Plots").value());
        ASSERT_TRUE(voiced->toolbar_area("waveform"));
        click_view();
        press_at(voiced->toolbar_area("Plots").value());
        ASSERT_TRUE(voiced->toolbar_area("waveform"));
        voiced->surface().ctx().feed_key(IO::Keys::Escape, Core::WindowEventType::KEY_PRESSED);
        frames.tick(3);
        EXPECT_FALSE(voiced->toolbar_area("waveform")) << "the first Escape closes the menu";
        EXPECT_TRUE(voiced->stack_shown());
        voiced->surface().ctx().feed_key(IO::Keys::Escape, Core::WindowEventType::KEY_PRESSED);
        frames.tick(3);
        EXPECT_FALSE(voiced->stack_shown()) << "the next closes the panel";
        voiced->surface().ctx().feed_key(IO::Keys::Escape, Core::WindowEventType::KEY_PRESSED);
        frames.tick(3);
        EXPECT_FALSE(voiced->stack_shown());
        EXPECT_FALSE(voiced->analysis_shown());
    }

    TEST_F(VoicedViewTest, EditIsOnTheToolbarWhileATimeOrABandIsSelected)
    {
        open();
        const auto press = [this](std::string_view part) {
            const auto box = voiced->toolbar_area(part).value();
            const std::pair<double, double> middle {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
            drag(middle, middle, IO::MouseButtons::Left);
            frames.tick(3);
        };

        EXPECT_FALSE(voiced->toolbar_area("Edit")) << "nothing is selected";
        EXPECT_TRUE(voiced->toolbar_area("Plots")) << "the rest of the toolbar is there";

        voiced->select(12000, 24000);
        frames.tick(3);
        EXPECT_TRUE(voiced->toolbar_area("Edit")) << "a time alone is an edit over every frequency";

        voiced->select_band(40, 60);
        frames.tick(3);
        EXPECT_TRUE(voiced->toolbar_area("Edit"));

        voiced->select_band(40, 40);
        frames.tick(3);
        EXPECT_FALSE(voiced->band()) << "a band that is not one is no band";
        EXPECT_TRUE(voiced->toolbar_area("Edit")) << "the time is still selected";

        voiced->select(500, 400);
        frames.tick(3);
        EXPECT_FALSE(voiced->toolbar_area("Edit")) << "neither a time nor a band";

        voiced->select_band(40, 60);
        frames.tick(3);
        EXPECT_TRUE(voiced->toolbar_area("Edit")) << "a band alone is an edit over the whole time";

        const auto clear = at(Lane::Spectrogram, 30000, 0.9F);
        drag(clear, clear, IO::MouseButtons::Right);
        frames.tick(3);
        drag(at(Lane::Waveform, 12000, 0.3F), at(Lane::Waveform, 24000, 0.7F), IO::MouseButtons::Right);
        frames.tick(3);
        ASSERT_TRUE(voiced->selection());
        EXPECT_FALSE(voiced->band()) << "a drag on the waveform selects time only";
        EXPECT_TRUE(voiced->toolbar_area("Edit"));

        drag(at(Lane::Spectrogram, 12000, 0.25F), at(Lane::Spectrogram, 24000, 0.5F), IO::MouseButtons::Right);
        frames.tick(3);
        ASSERT_TRUE(voiced->band());
        ASSERT_TRUE(voiced->toolbar_area("Edit"));

        press("Edit");
        EXPECT_TRUE(voiced->edit_shown());
        EXPECT_TRUE(voiced->stack().empty()) << "pressing Edit opens what an edit is made of and adds nothing";
        const auto panel = voiced->edit_panel();
        ASSERT_NE(panel, nullptr);
        const auto press_box = [this](const Kinesis::AABB2D& box) {
            const std::pair<double, double> middle {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
            drag(middle, middle, IO::MouseButtons::Left);
            frames.tick(3);
        };
        ASSERT_TRUE(panel->add_area());
        press_box(*panel->add_area());
        EXPECT_TRUE(voiced->stack().empty()) << "nothing picked makes no row";

        constexpr size_t selection_gain = 7;
        EXPECT_FALSE(panel->area(selection_gain)) << "a class is closed until it is pressed";
        ASSERT_TRUE(panel->area("SpectralTransformer"));
        press_box(*panel->area("SpectralTransformer"));
        ASSERT_TRUE(panel->area(selection_gain));
        press_box(*panel->area(selection_gain));
        ASSERT_TRUE(panel->clear_area());
        press_box(*panel->clear_area());
        EXPECT_TRUE(voiced->edit_shown()) << "clearing what is picked keeps the panel";
        press_box(*panel->add_area());
        EXPECT_TRUE(voiced->stack().empty()) << "what was cleared is not added";

        press_box(*panel->area(selection_gain));
        press_box(*panel->add_area());
        EXPECT_EQ(voiced->stack().size(), 1U);
        EXPECT_TRUE(voiced->stack_shown()) << "the stack is shown with the new row";
        EXPECT_FALSE(voiced->edit_shown());

        const auto stack = voiced->stack_panel();
        ASSERT_NE(stack, nullptr);
        ASSERT_TRUE(stack->area("edit")) << "the way back to the operations is in the stack's heading";
        press_box(*stack->area("edit"));
        EXPECT_TRUE(voiced->edit_shown());
        EXPECT_FALSE(voiced->stack_shown());
        EXPECT_EQ(voiced->stack().size(), 1U) << "going back leaves the row";
        EXPECT_TRUE(voiced->toolbar_area("Edit")) << "the selection is still there, so another edit can be made";

        const auto where = at(Lane::Spectrogram, 30000, 0.9F);
        drag(where, where, IO::MouseButtons::Right);
        frames.tick(3);
        EXPECT_FALSE(voiced->selection());
        EXPECT_FALSE(voiced->toolbar_area("Edit")) << "a click clears the selection and with it the button";
    }

    TEST_F(VoicedViewTest, DraggingTheEdgeOfTheColumnResizesItAndSoTheViewsBesideIt)
    {
        open();
        voiced->show_stack(true);
        frames.tick(3);
        const auto panel = voiced->stack_panel();
        ASSERT_NE(panel, nullptr);
        const float before = panel->area("apply all").value().min.x;
        const auto metrics = Yantra::Common::View::Metrics::of(voiced->surface());
        const std::pair<double, double> grab { (before - metrics.gap.x + 1.0) * 0.5 * k_voiced_view_wide, 0.5 * k_voiced_view_tall };

        drag(grab, { grab.first - 150.0, grab.second }, IO::MouseButtons::Left);
        frames.tick(3);

        const float wider = voiced->stack_panel()->area("apply all").value().min.x;
        EXPECT_LT(wider, before) << "the column took room from the views";

        const std::pair<double, double> again { (wider - metrics.gap.x + 1.0) * 0.5 * k_voiced_view_wide, 0.5 * k_voiced_view_tall };
        drag(again, { again.first + 400.0, again.second }, IO::MouseButtons::Left);
        frames.tick(3);
        const float narrower = voiced->stack_panel()->area("apply all").value().min.x;
        EXPECT_GT(narrower, wider) << "and gave it back";
    }

    TEST_F(VoicedViewTest, TheRenderPaneShowsItsSettingsAndSharesItsPlaceWithTheOtherPanes)
    {
        open();
        EXPECT_EQ(voiced->render_panel(), nullptr);

        voiced->show_render(true);
        frames.tick(3);
        const auto panel = voiced->render_panel();
        ASSERT_NE(panel, nullptr);
        for (const char* part : { "row path", "row separate", "row codec", "row bit_depth", "row bit_rate" }) {
            EXPECT_TRUE(panel->area(part)) << part;
        }

        voiced->show_stack(true);
        frames.tick(3);
        EXPECT_FALSE(voiced->render_shown());
        EXPECT_EQ(voiced->render_panel(), nullptr);

        voiced->show_render(true);
        frames.tick(3);
        EXPECT_FALSE(voiced->stack_shown());
        EXPECT_NE(voiced->render_panel(), nullptr);
        voiced->show_edit(true);
        frames.tick(3);
        EXPECT_FALSE(voiced->render_shown());

        EXPECT_FALSE(voiced->toolbar_area("Record")) << "recording starts in the render pane, not the toolbar";
    }

    TEST_F(VoicedViewTest, ThePointerShowsWhatIsUnderItAndWhatAHeldShiftWouldDo)
    {
        open();
        auto& ctx = voiced->surface().ctx();
        const auto view = voiced->view(take);
        ASSERT_TRUE(view);
        const auto move = [&](std::pair<double, double> to) {
            ctx.feed_move(to.first, to.second);
            frames.tick(1);
        };
        using Pointer = Yantra::Common::AudioPointer;
        EXPECT_EQ(view->pointer(), Pointer::Arrow);

        move(at(Lane::Waveform, 12000));
        EXPECT_EQ(view->pointer(), Pointer::Select) << "a right drag selects there";
        move(at(Lane::Spectrogram, 12000));
        EXPECT_EQ(view->pointer(), Pointer::Select);
        move(at(Lane::Pitch, 12000));
        EXPECT_EQ(view->pointer(), Pointer::Select);

        ctx.feed_modifiers(IO::Modifiers::Shift);
        move(at(Lane::Waveform, 13000));
        EXPECT_EQ(view->pointer(), Pointer::Edit) << "a Shift press there draws";
        move(at(Lane::Spectrogram, 13000));
        EXPECT_EQ(view->pointer(), Pointer::Select) << "the spectrogram is not drawn on";
        move(at(Lane::Pitch, 13000));
        EXPECT_EQ(view->pointer(), Pointer::Edit);
        ctx.feed_modifiers(IO::Modifiers {});
        move(at(Lane::Pitch, 14000));
        EXPECT_EQ(view->pointer(), Pointer::Select) << "and Shift let go takes it back";

        const auto where = at(Lane::Waveform, 20000);
        ctx.feed_move(where.first, where.second);
        ctx.feed_press(where.first, where.second, IO::MouseButtons::Middle);
        ctx.feed_move(where.first + 40.0, where.second);
        frames.tick(1);
        EXPECT_EQ(view->pointer(), Pointer::Move) << "a middle drag moves the view";
        ctx.feed_release(where.first + 40.0, where.second, IO::MouseButtons::Middle);
        frames.tick(1);

        ctx.feed_leave();
        frames.tick(1);
        EXPECT_EQ(view->pointer(), Pointer::Arrow) << "off the view it is the system's";
        if (voiced->surface().window() && Portal::Text::icon(Portal::Text::Icon::Crosshair)) {
            move(at(Lane::Waveform, 12000));
            EXPECT_TRUE(voiced->surface().cursor()) << "a picture is on the window";
            ctx.feed_leave();
            frames.tick(1);
            EXPECT_FALSE(voiced->surface().cursor()) << "and gone with the pointer";
        }
    }

    TEST_F(VoicedViewTest, TheEdgeKeysWorkRightAfterASelectionIsDraggedOut)
    {
        open();
        auto& ctx = voiced->surface().ctx();
        drag(at(Lane::Spectrogram, 12000, 0.3F), at(Lane::Spectrogram, 30000, 0.6F), IO::MouseButtons::Right);
        frames.tick(3);
        ASSERT_TRUE(voiced->band());
        const auto before = *voiced->band();
        const auto first = *voiced->selection();

        const auto where = at(Lane::Spectrogram, 40000, 0.8F);
        ctx.feed_move(where.first, where.second);
        frames.tick(1);
        ctx.feed_key(IO::Keys::RightBracket, Core::WindowEventType::KEY_PRESSED, IO::Modifiers::Shift);
        ctx.feed_modifiers(IO::Modifiers {});
        frames.tick(3);
        EXPECT_GT(voiced->band()->second, before.second) << "Shift ] raises the upper edge to the pointer";
        EXPECT_EQ(voiced->band()->first, before.first);

        ctx.feed_key(IO::Keys::RightBracket, Core::WindowEventType::KEY_PRESSED, IO::Modifiers::None);
        frames.tick(3);
        EXPECT_NEAR(static_cast<double>(voiced->selection()->second), 40000.0, 2.0 * k_frames / k_voiced_view_wide) << "] the later edge in time";
        EXPECT_EQ(voiced->selection()->first, first.first);
    }

    TEST_F(VoicedViewTest, ThePointerChangesWithAHeldShiftWithoutMovingAndWithTheDragThatIsGoing)
    {
        open();
        click_view();
        auto& ctx = voiced->surface().ctx();
        const auto view = voiced->view(take);
        ASSERT_TRUE(view);
        using Pointer = Yantra::Common::AudioPointer;
        const auto where = at(Lane::Waveform, 12000);
        ctx.feed_move(where.first, where.second);
        frames.tick(1);
        ASSERT_EQ(view->pointer(), Pointer::Select);

        ctx.feed_key(IO::Keys::LShift, Core::WindowEventType::KEY_PRESSED, IO::Modifiers::Shift);
        frames.tick(1);
        EXPECT_EQ(view->pointer(), Pointer::Edit) << "on the key, not the next move";
        ctx.feed_key(IO::Keys::LShift, Core::WindowEventType::KEY_RELEASED, IO::Modifiers::None);
        frames.tick(1);
        EXPECT_EQ(view->pointer(), Pointer::Select) << "and back on its release";

        ctx.feed_press(where.first, where.second, IO::MouseButtons::Left);
        frames.tick(1);
        EXPECT_EQ(view->pointer(), Pointer::Seeking) << "a left press on a plot carries the playhead";
        const auto along = at(Lane::Waveform, 20000);
        ctx.feed_move(along.first, along.second);
        EXPECT_EQ(view->pointer(), Pointer::Seeking) << "wherever it goes";
        ctx.feed_release(along.first, along.second, IO::MouseButtons::Left);
        frames.tick(1);
        EXPECT_EQ(view->pointer(), Pointer::Select);

        ctx.feed_press(where.first, where.second, IO::MouseButtons::Right);
        ctx.feed_move(along.first, along.second);
        frames.tick(1);
        EXPECT_EQ(view->pointer(), Pointer::Selecting) << "a right drag marks out a selection";
        ctx.feed_release(along.first, along.second, IO::MouseButtons::Right);
        frames.tick(1);
        EXPECT_EQ(view->pointer(), Pointer::Select);
        EXPECT_NE(Pointer::Seeking, Pointer::Selecting);
    }

    TEST_F(VoicedViewTest, TheBracketKeysPutAnEdgeOfTheSelectionWhereThePointerIs)
    {
        open();
        auto& ctx = voiced->surface().ctx();
        const auto press = [&](IO::Keys key, bool shift = false) {
            ctx.feed_key(key, Core::WindowEventType::KEY_PRESSED, shift ? IO::Modifiers::Shift : IO::Modifiers::None);
            ctx.feed_modifiers(IO::Modifiers {});
            frames.tick(3);
        };
        const auto hover = [&](std::pair<double, double> to) {
            ctx.feed_move(to.first, to.second);
            frames.tick(1);
        };
        const uint64_t slack = 2 * k_frames / k_voiced_view_wide;

        hover(at(Lane::Waveform, 30000));
        press(IO::Keys::RightBracket);
        ASSERT_TRUE(voiced->selection());
        EXPECT_EQ(voiced->selection()->first, 0U) << "with nothing selected the other edge is the start";
        EXPECT_NEAR(static_cast<double>(voiced->selection()->second), 30000.0, static_cast<double>(slack));

        hover(at(Lane::Waveform, 10000));
        press(IO::Keys::LeftBracket);
        EXPECT_NEAR(static_cast<double>(voiced->selection()->first), 10000.0, static_cast<double>(slack));
        EXPECT_NEAR(static_cast<double>(voiced->selection()->second), 30000.0, static_cast<double>(slack)) << "the other edge stays";
        EXPECT_FALSE(voiced->band()) << "a time edge is not a band";

        hover(at(Lane::Waveform, 40000));
        press(IO::Keys::LeftBracket);
        EXPECT_NEAR(static_cast<double>(voiced->selection()->first), 30000.0, static_cast<double>(slack)) << "edges that cross change places";
        EXPECT_NEAR(static_cast<double>(voiced->selection()->second), 40000.0, static_cast<double>(slack));

        hover(at(Lane::Spectrogram, 20000, 0.25F));
        press(IO::Keys::LeftBracket, true);
        ASSERT_TRUE(voiced->band());
        const auto low = *voiced->band();
        hover(at(Lane::Spectrogram, 20000, 0.5F));
        press(IO::Keys::RightBracket, true);
        ASSERT_TRUE(voiced->band());
        EXPECT_EQ(voiced->band()->first, low.first) << "the other band edge stays";
        EXPECT_LT(voiced->band()->second, low.second) << "the higher edge came down from the top";
        EXPECT_NEAR(static_cast<double>(voiced->selection()->first), 30000.0, static_cast<double>(slack)) << "time is as it was";
        EXPECT_TRUE(voiced->toolbar_area("Edit")) << "a time and a band make an edit";

        const auto fine = voiced->band();
        hover(at(Lane::Spectrogram, 20000, 0.5F));
        press(IO::Keys::RightBracket, true);
        EXPECT_EQ(voiced->band(), fine) << "an edge where it is already is no change";

        ctx.feed_leave();
        frames.tick(1);
        const auto held = voiced->selection();
        press(IO::Keys::LeftBracket);
        EXPECT_EQ(voiced->selection(), held) << "off the view there is no place to put it";
    }

    TEST_F(VoicedViewTest, ADrawnLevelRendersIntoANewStreamInEveryChannelAndKeepsTheOld)
    {
        open(2);
        const auto before = samples_of(take->stream);
        EXPECT_FALSE(voiced->apply());

        draw(at(Lane::Waveform, 12000, 0.02F), at(Lane::Waveform, 24000, 0.02F));
        const auto made = voiced->apply();
        ASSERT_TRUE(made);
        EXPECT_NE(made, take);
        arrive({ made });
        EXPECT_EQ(made->name, "take edit");
        EXPECT_EQ(voiced->active(), made);
        EXPECT_TRUE(area(made, Part::Time));

        const auto out = made->stream;
        ASSERT_TRUE(out);
        ASSERT_EQ(out->get_num_channels(), 2U);
        ASSERT_EQ(out->get_num_frames(), k_frames);
        for (uint32_t channel = 0; channel < 2; ++channel) {
            const auto after = samples_of(out, channel);
            EXPECT_NEAR(after[18000], 0.0, 0.03);
            EXPECT_DOUBLE_EQ(after[6000], before[6000]);
            EXPECT_DOUBLE_EQ(after[40000], before[40000]);
            EXPECT_LT(std::abs(after[18000]), std::abs(before[18000]) * 0.1 + 1.0e-9);
        }
        EXPECT_EQ(samples_of(take->stream), before);

        voiced->revert();
        EXPECT_FALSE(voiced->apply());
    }

    TEST_F(VoicedViewTest, MarksAreMadeFromTheSelectionTakenByALeftPressAndRemoved)
    {
        open();
        voiced->mark();
        EXPECT_TRUE(marks_of(take).empty());

        voiced->select(1000, 2000);
        voiced->mark();
        voiced->select(30000, 36000);
        voiced->mark();
        ASSERT_EQ(marks_of(take).size(), 2U);
        frames.tick(2);

        drag(at(Lane::Regions, 1500), at(Lane::Regions, 1500), IO::MouseButtons::Left);
        EXPECT_EQ(voiced->selection(), (Stretch { 1000, 2000 }));
        drag(at(Lane::Regions, 20000), at(Lane::Regions, 20000), IO::MouseButtons::Left);
        EXPECT_EQ(voiced->selection(), (Stretch { 1000, 2000 }));
        drag(at(Lane::Regions, 1500), at(Lane::Regions, 1500), IO::MouseButtons::Left);
        voiced->erase();
        ASSERT_EQ(marks_of(take).size(), 1U);
        EXPECT_EQ(marks_of(take).front().start_coordinates[0], 30000U);
        voiced->erase();
        EXPECT_EQ(marks_of(take).size(), 1U);
    }

    TEST_F(VoicedViewTest, EachPlotHidesAndReturnsAndAHiddenOneTakesNoDrawing)
    {
        using Yantra::Voiced::VoicedPlot;
        open();
        const auto tall = area(take, Lane::Waveform)->height();

        voiced->show_plot(VoicedPlot::Spectrogram, false);
        voiced->show_plot(VoicedPlot::Pitch, false);
        frames.tick(2);
        EXPECT_FALSE(voiced->plot_shown(VoicedPlot::Pitch));
        EXPECT_FALSE(area(take, Lane::Spectrogram));
        EXPECT_FALSE(area(take, Lane::Pitch));
        EXPECT_GT(area(take, Lane::Waveform)->height(), tall);

        voiced->show_plot(VoicedPlot::Waveform, false);
        frames.tick(2);
        EXPECT_FALSE(area(take, Lane::Waveform));
        ASSERT_TRUE(area(take, Lane::Regions));
        drag(at(Lane::Regions, 12000), at(Lane::Regions, 24000), IO::MouseButtons::Left);
        EXPECT_FALSE(voiced->apply());

        for (const auto plot : { VoicedPlot::Waveform, VoicedPlot::Spectrogram, VoicedPlot::Pitch }) {
            voiced->show_plot(plot, true);
        }
        frames.tick(2);
        for (const auto lane : { Lane::Waveform, Lane::Spectrogram, Lane::Pitch }) {
            EXPECT_TRUE(area(take, lane));
        }
    }

    TEST_F(VoicedViewTest, OneStreamsHiddenPlotGivesItsRoomToTheRestAndTakesItBack)
    {
        using Yantra::Voiced::VoicedPlot;
        const auto other_source = voiced->add(tone(), "other");
        arrive({ other_source });
        open();
        voiced->set_editing(other_source, true);
        frames.tick(3);
        const std::array<Lane, 3> lanes { Lane::Waveform, Lane::Spectrogram, Lane::Pitch };
        const std::array<VoicedPlot, 3> plots { VoicedPlot::Waveform, VoicedPlot::Spectrogram, VoicedPlot::Pitch };
        const auto box = [this](Lane lane) { return area(take, lane).value(); };
        std::array<Kinesis::AABB2D, 3> before {};
        for (size_t i = 0; i < lanes.size(); ++i) {
            before[i] = box(lanes[i]);
        }
        const auto other = area(other_source, Lane::Waveform)->height();

        for (size_t gone = 0; gone < plots.size(); ++gone) {
            voiced->set_visible(take, plots[gone], false);
            frames.tick(2);
            EXPECT_FALSE(area(take, lanes[gone])) << gone;
            EXPECT_FLOAT_EQ(area(other_source, Lane::Waveform)->height(), other);
            for (size_t i = 0; i < lanes.size(); ++i) {
                if (i == gone) {
                    continue;
                }
                EXPECT_GT(box(lanes[i]).height(), before[i].height()) << gone << " " << i;
                if (i > gone) {
                    EXPECT_GT(box(lanes[i]).max.y, before[i].max.y) << gone << " " << i;
                }
            }

            voiced->set_visible(take, plots[gone], true);
            frames.tick(2);
            for (size_t i = 0; i < lanes.size(); ++i) {
                EXPECT_FLOAT_EQ(box(lanes[i]).max.y, before[i].max.y) << i;
                EXPECT_FLOAT_EQ(box(lanes[i]).height(), before[i].height()) << i;
            }
        }
        voiced->set_visible(nullptr, VoicedPlot::Pitch, false);
    }

    TEST_F(VoicedViewTest, FocusAnalyzesTheShownStretchAndNeedsASpectrogramToDoIt)
    {
        using Yantra::Voiced::VoicedPlot;
        EXPECT_FALSE(voiced->focus());
        open();

        voiced->select(12000, 14000);
        voiced->zoom_to_selection();
        frames.tick(1);
        EXPECT_TRUE(voiced->focus());
        frames.tick(2);
        voiced->show_all();
        EXPECT_TRUE(voiced->focus());

        voiced->set_visible(take, VoicedPlot::Spectrogram, false);
        EXPECT_FALSE(voiced->focus());
        voiced->show_plot(VoicedPlot::Spectrogram, false);
        frames.tick(2);
        EXPECT_FALSE(voiced->focus());
    }

    TEST_F(VoicedViewTest, AnAnalysisAddsNoStreamAndSaysWhereItWent)
    {
        open(2);
        const auto view = voiced->operations();
        ASSERT_TRUE(view->add("EnergyAnalyzer"));
        frames.tick(3);

        EXPECT_FALSE(voiced->apply_operation());
        frames.tick(3);

        EXPECT_EQ(voiced->sources().size(), 1U);
        EXPECT_EQ(view->drawn(), 1U);
        EXPECT_NE(view->problem().find("plotted"), std::string::npos) << view->problem();
    }

    TEST_F(VoicedViewTest, RegionsFoundMakeTheirOwnGroupWhereTheyWereFound)
    {
        open(2);
        const auto view = voiced->operations();
        ASSERT_TRUE(view->add("RegionKeySorter"));
        voiced->select(12000, 24000);

        static_cast<void>(voiced->apply_operation());
        frames.tick(3);

        ASSERT_EQ(take->groups.size(), 1U) << view->problem();
        EXPECT_FALSE(take->marked);
        const auto found = take->groups.front();
        ASSERT_EQ(found->regions.size(), 1U);
        EXPECT_EQ(found->regions.front().start_coordinates[0], 12000U);
        EXPECT_EQ(found->regions.front().end_coordinates[0], 23999U);

        voiced->select(30000, 36000);
        voiced->mark();
        frames.tick(3);
        ASSERT_EQ(take->groups.size(), 2U);
        EXPECT_EQ(found->regions.size(), 1U);
        EXPECT_EQ(marks_of(take).size(), 1U);

        drag(at(Lane::Regions, 15000, 0.75F), at(Lane::Regions, 15000, 0.75F), IO::MouseButtons::Left);
        ASSERT_TRUE(take->taken);
        EXPECT_EQ(take->taken->first, found);
        voiced->erase();
        frames.tick(3);
        EXPECT_EQ(take->groups, (std::vector { take->marked }));
    }

    struct RunRecord {
        int run { 0 };
    };

    TEST_F(VoicedViewTest, ANewStreamHoldsItsOwnCopyOfTheGroups)
    {
        open();
        voiced->select(1000, 2000);
        voiced->mark();
        auto found = std::make_shared<Kakshya::RegionGroup>("found");
        found->add_region(Kakshya::Region::audio_span(3000, 3999, 0, 0));
        found->set(RunRecord { 7 });
        take->groups.push_back(found);

        voiced->draw_level(12000, 0.5, 24000, 0.5);
        const auto made = voiced->apply();
        ASSERT_TRUE(made);
        arrive({ made });

        ASSERT_EQ(made->groups.size(), 2U);
        ASSERT_TRUE(made->marked);
        EXPECT_EQ(made->marked, made->groups[0]);
        EXPECT_NE(made->marked, take->marked);
        EXPECT_NE(made->groups[1], found);
        EXPECT_EQ(made->groups[1]->name, "found");
        ASSERT_NE(made->groups[1]->get<RunRecord>(), nullptr);
        EXPECT_EQ(made->groups[1]->get<RunRecord>()->run, 7);

        made->marked->regions.clear();
        made->groups[1]->regions.front().start_coordinates[0] = 0;
        EXPECT_EQ(marks_of(take).size(), 1U);
        EXPECT_EQ(found->regions.front().start_coordinates[0], 3000U);
    }

    TEST_F(VoicedViewTest, AChangeOfLengthDropsTheRegionsThatReachIt)
    {
        MAYAFLUX_SKIP_WHERE_MEMBER_IDS_DIFFER();
        open(2);
        for (const auto& [first, end] : { Stretch { 1000, 2000 }, Stretch { 11000, 12000 }, Stretch { 11500, 12001 }, Stretch { 30000, 36000 } }) {
            voiced->select(first, end);
            voiced->mark();
        }
        auto later = std::make_shared<Kakshya::RegionGroup>("later");
        later->add_region(Kakshya::Region::audio_span(40000, 41000, 0, 1));
        take->groups.push_back(later);

        const auto view = voiced->operations();
        ASSERT_TRUE(view->add("TemporalTransformer"));
        frames.tick(3);
        auto controls = view->controls(0);
        auto* operation = controls.find(FacetMember<&Yantra::TemporalTransformerConfig::operation>::id());
        auto* factor = controls.find(FacetMember<&Yantra::TemporalTransformerConfig::stretch_factor>::id());
        ASSERT_TRUE(operation && factor);
        ASSERT_TRUE(operation->parse("TIME_STRETCH"));
        ASSERT_TRUE(factor->parse("0.5"));

        voiced->select(12000, 24000);
        const auto made = voiced->apply_operation();
        ASSERT_TRUE(made) << view->problem();
        arrive({ made });
        ASSERT_NE(made->length, take->length);

        const auto kept = marks_of(made);
        ASSERT_EQ(kept.size(), 2U);
        EXPECT_EQ(kept[0].start_coordinates[0], 1000U);
        EXPECT_EQ(kept[1].start_coordinates[0], 11000U);
        EXPECT_EQ(made->groups, (std::vector { made->marked }));
        EXPECT_EQ(marks_of(take).size(), 4U);
        EXPECT_EQ(later->regions.size(), 1U);
    }

    TEST_F(VoicedViewTest, TheMarkedGroupStaysWhenItsLastRegionGoes)
    {
        open();
        voiced->select(1000, 2000);
        voiced->mark();
        const auto marked = take->marked;
        voiced->erase();
        frames.tick(2);

        EXPECT_EQ(take->groups, (std::vector { marked }));
        EXPECT_TRUE(marked->regions.empty());
        EXPECT_FALSE(take->taken);
        voiced->erase();

        voiced->mark();
        frames.tick(2);
        EXPECT_EQ(take->marked, marked);
        EXPECT_EQ(take->groups.size(), 1U);
        EXPECT_EQ(marked->regions.size(), 1U);
    }

    TEST_F(VoicedViewTest, ARegionViewStacksOverlapsAndFindsOnlyWhatIsUnderAPoint)
    {
        using Yantra::Common::RegionView;
        EXPECT_EQ(RegionView::rows(Kakshya::RegionGroup("empty")), 1U);

        auto group = std::make_shared<Kakshya::RegionGroup>("lane");
        group->add_region(Kakshya::Region {});
        group->add_region(Kakshya::Region::time_span(0, 199));
        group->add_region(Kakshya::Region::time_span(300, 699));
        group->add_region(Kakshya::Region::time_span(2000, 2999));
        EXPECT_EQ(RegionView::rows(*group), 1U);
        group->add_region(Kakshya::Region::time_span(500, 899));
        ASSERT_EQ(RegionView::rows(*group), 2U);

        RegionView lane(voiced->surface(), group);
        lane.build(Yantra::Common::View::Metrics::of(voiced->surface()),
            { .min = { -0.5F, -0.1F }, .max = { 0.5F, 0.1F } });
        const Stretch shown { 0, 1000 };
        lane.draw(shown, size_t { 99 });

        const auto under = [&](float frame, float y) { return lane.at({ -0.5F + frame / 1000.0F, y }, shown); };
        EXPECT_EQ(under(100.0F, 0.05F), 1U);
        EXPECT_EQ(under(400.0F, 0.05F), 2U);
        EXPECT_EQ(under(600.0F, 0.05F), 2U);
        EXPECT_EQ(under(600.0F, -0.05F), 4U);
        EXPECT_FALSE(under(250.0F, 0.05F));
        EXPECT_FALSE(under(100.0F, -0.05F));
        EXPECT_FALSE(lane.at({ -0.6F, 0.05F }, shown));
        EXPECT_FALSE(lane.at({ -0.4F, 0.2F }, shown));
        EXPECT_FALSE(lane.at({ -0.4F, -0.1F }, shown));
        EXPECT_EQ(lane.at({ 0.0F, 0.05F }, { 2000, 3000 }), 3U);
        EXPECT_FALSE(lane.at({ 0.0F, 0.05F }, { 5000, 6000 }));

        lane.clear();
        lane.draw(shown, std::nullopt);
        lane.clear();
    }

    TEST_F(VoicedViewTest, TheTakenRegionGivesWhatItCarriesAndNothingElse)
    {
        MAYAFLUX_SKIP_WHERE_MEMBER_IDS_DIFFER();
        open();
        EXPECT_TRUE(voiced->records().trees.empty());

        auto found = std::make_shared<Kakshya::RegionGroup>("found");
        auto region = Kakshya::Region::audio_span(1000, 1999, 0, 0, "G");
        region.set(Yantra::SpeechPresence { 0.25 });
        region.set(RunRecord { 3 });
        found->add_region(region);
        take->groups.push_back(found);

        take->taken.emplace(found, size_t { 0 });
        auto one = voiced->records();
        EXPECT_EQ(one.name, "G");
        ASSERT_EQ(one.trees.size(), 1U);
        auto* probability = one.find(FacetMember<&Yantra::SpeechPresence::probability>::id());
        ASSERT_NE(probability, nullptr);
        EXPECT_EQ(probability->number(), 0.25);

        found->regions.front().set(Yantra::PhonemeEvent { .phoneme = Yantra::Phoneme::G });
        EXPECT_EQ(voiced->records().trees.size(), 2U);

        take->taken.emplace(found, size_t { 5 });
        EXPECT_TRUE(voiced->records().trees.empty());

        voiced->select(30000, 36000);
        voiced->mark();
        EXPECT_TRUE(voiced->records().trees.empty());
    }

    TEST_F(VoicedViewTest, PickedOperationsTakeRoomAndReplaceOnlyTheSelection)
    {
        open(2);
        const auto wide = area(take, Lane::Waveform)->width();
        EXPECT_FALSE(voiced->apply_operation());

        const auto view = voiced->operations();
        ASSERT_NE(view, nullptr);
        EXPECT_FALSE(view->add("nothing"));
        EXPECT_FALSE(voiced->apply_operation());

        ASSERT_TRUE(view->add("TemporalTransformer"));
        frames.tick(3);
        EXPECT_LT(area(take, Lane::Waveform)->width(), wide);
        EXPECT_FALSE(view->controls(0).trees.empty());

        const auto before = samples_of(take->stream, 1);
        voiced->select(12000, 24000);
        const auto made = voiced->apply_operation();
        ASSERT_TRUE(made);
        arrive({ made });
        const auto after = samples_of(made->stream, 1);
        ASSERT_EQ(after.size(), before.size());
        EXPECT_DOUBLE_EQ(after[11999], before[11999]);
        EXPECT_DOUBLE_EQ(after[12000], before[23999]);
        EXPECT_DOUBLE_EQ(after[23999], before[12000]);
        EXPECT_DOUBLE_EQ(after[24000], before[24000]);
        EXPECT_EQ(samples_of(take->stream, 1), before);

        voiced->close_operations();
        frames.tick(3);
        EXPECT_FLOAT_EQ(area(made, Lane::Waveform)->width(), wide);
    }

    TEST_F(VoicedViewTest, APressedApplyRunsOffTheFrameAndASecondWaitsItsTurn)
    {
        open(2);
        const auto view = voiced->operations();
        ASSERT_TRUE(view->add("TemporalTransformer"));
        frames.tick(3);
        const auto before = samples_of(take->stream, 1);
        voiced->select(12000, 24000);
        ASSERT_TRUE(view->area("apply"));

        feed_click(view->area("apply").value());
        feed_click(view->area("apply").value());
        EXPECT_EQ(voiced->sources().size(), 1U) << "nothing is made in line";
        EXPECT_NE(view->problem().find("waiting"), std::string::npos) << view->problem();

        ASSERT_TRUE(until([&] { return voiced->sources().size() == 3; })) << view->problem();
        for (const auto& made : voiced->sources()) {
            if (made == take) {
                continue;
            }
            const auto after = samples_of(made->stream, 1);
            ASSERT_EQ(after.size(), before.size());
            EXPECT_DOUBLE_EQ(after[11999], before[11999]);
            EXPECT_DOUBLE_EQ(after[12000], before[23999]);
            EXPECT_DOUBLE_EQ(after[23999], before[12000]);
        }
        EXPECT_EQ(samples_of(take->stream, 1), before);
    }

    TEST_F(VoicedViewTest, AnAnswerForASourceRemovedMeanwhileIsDroppedAndSaid)
    {
        open(2);
        const auto view = voiced->operations();
        ASSERT_TRUE(view->add("TemporalTransformer"));
        frames.tick(3);
        voiced->select(12000, 24000);

        feed_click(view->area("apply").value());
        ASSERT_TRUE(voiced->remove(take));
        ASSERT_TRUE(until([&] { return view->problem().find("went away") != std::string::npos; })) << view->problem();
        EXPECT_TRUE(voiced->sources().empty());
        EXPECT_FALSE(voiced->active());
    }

    TEST_F(VoicedViewTest, APlayerTurnsIntoAnEditorAndBackKeepingWhatWasDone)
    {
        take = voiced->add(tone(), "take");
        arrive({ take });
        voiced->select(12000, 24000);
        voiced->mark();
        voiced->zoom_to_selection();
        frames.tick(1);
        const auto stretch = voiced->shown();

        const auto middle = [this] {
            const auto box = area(take, Part::Switch).value();
            return std::pair<double, double> { (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall };
        };
        drag(middle(), middle(), IO::MouseButtons::Left);
        frames.tick(3);
        EXPECT_TRUE(take->editing);
        EXPECT_TRUE(area(take, Lane::Spectrogram));
        EXPECT_EQ(voiced->selection(), (Stretch { 12000, 24000 }));
        EXPECT_EQ(voiced->shown(), stretch);
        EXPECT_EQ(marks_of(take).size(), 1U);

        drag(middle(), middle(), IO::MouseButtons::Left);
        frames.tick(3);
        EXPECT_FALSE(take->editing);
        EXPECT_FALSE(area(take, Lane::Spectrogram));
        EXPECT_EQ(voiced->selection(), (Stretch { 12000, 24000 }));
        EXPECT_EQ(voiced->shown(), stretch);

        const auto before = samples_of(take->stream);
        draw(at(Lane::Waveform, 14000, 0.02F), at(Lane::Waveform, 18000, 0.02F));
        EXPECT_FALSE(voiced->apply());
        EXPECT_EQ(samples_of(take->stream), before);
    }

    TEST_F(VoicedViewTest, OverlappingMarksStackInRowsAndEachIsTakenInItsOwn)
    {
        open();
        voiced->select(2000, 30000);
        voiced->mark();
        frames.tick(2);
        const auto one_row = area(take, Lane::Regions)->height();

        voiced->select(10000, 20000);
        voiced->mark();
        voiced->select(40000, 44000);
        voiced->mark();
        frames.tick(2);
        EXPECT_GT(area(take, Lane::Regions)->height(), one_row);

        drag(at(Lane::Regions, 25000, 0.25F), at(Lane::Regions, 25000, 0.25F), IO::MouseButtons::Left);
        voiced->erase();
        EXPECT_EQ(marks_of(take).size(), 3U);

        drag(at(Lane::Regions, 15000, 0.75F), at(Lane::Regions, 15000, 0.75F), IO::MouseButtons::Left);
        voiced->erase();
        ASSERT_EQ(marks_of(take).size(), 2U);
        EXPECT_EQ(marks_of(take).front().start_coordinates[0], 10000U);

        frames.tick(2);
        EXPECT_FLOAT_EQ(area(take, Lane::Regions)->height(), one_row);
    }

    TEST_F(VoicedViewTest, TheTimeSliderZoomsAboutTheMiddleAndStopsAtTheWhole)
    {
        open();
        const auto box = area(take, Part::Zoom).value();
        const auto along = [&box](float share) {
            return std::pair<double, double> {
                (box.min.x + box.width() * share + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - box.center().y) * 0.5 * k_voiced_view_tall
            };
        };

        drag(along(0.05F), along(0.5F), IO::MouseButtons::Left);
        frames.tick(2);
        const auto shown = voiced->shown();
        EXPECT_LT(shown.second - shown.first, k_frames / 4);
        EXPECT_NEAR(0.5 * static_cast<double>(shown.first + shown.second), 0.5 * k_frames, 2.0);

        drag(along(0.5F), along(-0.2F), IO::MouseButtons::Left);
        frames.tick(2);
        EXPECT_NEAR(static_cast<double>(voiced->shown().second - voiced->shown().first), static_cast<double>(k_frames), 0.05 * k_frames);
    }

    TEST_F(VoicedViewTest, ATapIsMadeFromTheSelectionAndShapedByItsBar)
    {
        open();
        const auto source = take;
        voiced->select(12000, 24000);
        click(Part::AddTap);
        ASSERT_EQ(source->taps.size(), 1U);
        EXPECT_EQ(source->taps[0].setting.start_frame, 12000U);
        EXPECT_EQ(source->taps[0].setting.end_frame, 24000U);

        drag(over(area(take, Tap::Bar, size_t { 0 }), 18000), over(area(take, Tap::Bar, size_t { 0 }), 24000), IO::MouseButtons::Left);
        EXPECT_NEAR(static_cast<double>(source->taps[0].setting.start_frame), 18000.0, 200.0);
        EXPECT_EQ(source->taps[0].setting.end_frame - source->taps[0].setting.start_frame, 12000U);

        const auto end = source->taps[0].setting.end_frame;
        drag(over(area(take, Tap::Bar, size_t { 0 }), end), over(area(take, Tap::Bar, size_t { 0 }), 40000), IO::MouseButtons::Left);
        EXPECT_NEAR(static_cast<double>(source->taps[0].setting.end_frame), 40000.0, 200.0);
        EXPECT_NEAR(static_cast<double>(source->taps[0].setting.start_frame), 18000.0, 200.0);
    }

    TEST_F(VoicedViewTest, ATapPlaysLoopsAndIsRemovedFromItsRow)
    {
        open();
        const auto source = take;
        click(Part::AddTap);
        click(Part::AddTap);
        ASSERT_EQ(source->taps.size(), 2U);
        EXPECT_FALSE(source->tap_sounding(0));

        click(Tap::Play, size_t { 0 });
        EXPECT_TRUE(source->tap_sounding(0));
        EXPECT_FALSE(source->tap_sounding(1));
        click(Tap::Loop, size_t { 0 });
        EXPECT_FALSE(source->taps[0].setting.loop);

        click(Part::PlayTaps);
        EXPECT_FALSE(source->tap_sounding(0));
        click(Part::PlayTaps);
        EXPECT_TRUE(source->tap_sounding(0));
        EXPECT_TRUE(source->tap_sounding(1));

        voiced->set_editing(take, false);
        frames.tick(3);
        EXPECT_TRUE(source->tap_sounding(1));
        voiced->stop_all();
        EXPECT_FALSE(source->tap_sounding(1));

        click(Tap::Remove, size_t { 0 });
        ASSERT_EQ(source->taps.size(), 1U);
        EXPECT_TRUE(source->taps[0].setting.loop);
        click(Part::AddTap);
        EXPECT_EQ(source->taps.size(), 2U);
        EXPECT_NE(source->taps[0].seats[0].slot, source->taps[1].seats[0].slot);
    }

    TEST_F(VoicedViewTest, ATapIsReversedAndItsTimeMapChosenAndShapedInItsDrawer)
    {
        open();
        const auto source = take;
        click(Part::AddTap);
        click(Tap::Reverse, size_t { 0 });
        EXPECT_TRUE(source->taps[0].setting.backward);
        EXPECT_LT(*source->taps[0].velocity, 0.0);

        click(Tap::Map, size_t { 0 });
        ASSERT_TRUE(area(take, Map::Graph));
        EXPECT_FALSE(source->taps[0].curve);
        click(Shape::Linear);
        ASSERT_TRUE(source->taps[0].curve);
        EXPECT_EQ(source->taps[0].curve->shape, Yantra::Common::TimeShape::Linear);
        EXPECT_NEAR(source->taps[0].curve->seconds, 1.0, 1.0e-6);

        const auto graph = area(take, Map::Graph).value();
        const auto pixel = [](glm::vec2 at) {
            return std::pair<double, double> { (at.x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - at.y) * 0.5 * k_voiced_view_tall };
        };
        drag(pixel(graph.max), pixel({ graph.min.x + graph.width() * 0.5F, graph.min.y + graph.height() * 0.5F }), IO::MouseButtons::Left);
        frames.tick(3);
        EXPECT_NEAR(source->taps[0].curve->points[1].x, 0.5F, 0.02F);
        EXPECT_NEAR(source->taps[0].curve->points[1].y, 0.5F, 0.02F);

        click(Map::Longer);
        EXPECT_NEAR(source->taps[0].curve->seconds, 1.25, 1.0e-6);
        click(Shape::Points);
        EXPECT_EQ(source->taps[0].curve->points.size(), 5U);
        click(Shape::Drawn);
        ASSERT_EQ(source->taps[0].curve->drawn.size(), Yantra::Common::TimeCurve::k_samples);
        EXPECT_NEAR(source->taps[0].curve->drawn.back(), 0.5F, 0.02F);

        click(Tap::Play, size_t { 0 });
        EXPECT_TRUE(source->tap_sounding(0));
        EXPECT_TRUE(source->tap_elapsed(0));
        click(Map::Off);
        EXPECT_FALSE(source->taps[0].curve);
        EXPECT_TRUE(source->tap_sounding(0));

        click(Map::Close);
        EXPECT_FALSE(area(take, Map::Graph));
    }

    TEST_F(VoicedViewTest, PointsAreAddedAndRemovedOnTheGraphAndTheirOptionsToggled)
    {
        open();
        const auto source = take;
        click(Part::AddTap);
        click(Tap::Map, size_t { 0 });
        click(Shape::Points);
        ASSERT_TRUE(source->taps[0].curve);
        ASSERT_EQ(source->taps[0].curve->points.size(), 2U);

        const auto graph = area(take, Map::Graph).value();
        const auto unit = [&graph](float x, float y) {
            const glm::vec2 at = graph.min + glm::vec2(x * graph.width(), y * graph.height());
            return std::pair<double, double> { (at.x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - at.y) * 0.5 * k_voiced_view_tall };
        };
        drag(unit(0.125F, 0.9F), unit(0.125F, 0.9F), IO::MouseButtons::Left);
        frames.tick(3);
        ASSERT_EQ(source->taps[0].curve->points.size(), 3U);
        EXPECT_NEAR(source->taps[0].curve->points[1].y, 0.9F, 0.02F);

        drag(unit(0.125F, 0.9F), unit(0.125F, 0.9F), IO::MouseButtons::Right);
        frames.tick(3);
        EXPECT_EQ(source->taps[0].curve->points.size(), 2U);

        drag(unit(0.0F, 0.0F), unit(0.0F, 0.0F), IO::MouseButtons::Right);
        frames.tick(3);
        EXPECT_EQ(source->taps[0].curve->points.size(), 2U);

        EXPECT_FALSE(source->taps[0].curve->smooth);
        click(Map::Smooth);
        EXPECT_TRUE(source->taps[0].curve->smooth);
        EXPECT_TRUE(source->taps[0].curve->cycle);
        click(Map::After);
        EXPECT_FALSE(source->taps[0].curve->cycle);
        click(Map::Shorter);
        EXPECT_LT(source->taps[0].curve->seconds, 1.0);
        click(Map::Natural);
        EXPECT_NEAR(source->taps[0].curve->seconds, 1.0, 1.0e-6);
    }

    TEST_F(VoicedViewTest, DrawingFreehandWritesTheStretchPassedOverOnRelease)
    {
        open();
        const auto source = take;
        click(Part::AddTap);
        click(Tap::Map, size_t { 0 });
        click(Shape::Drawn);
        ASSERT_TRUE(source->taps[0].curve);

        const auto graph = area(take, Map::Graph).value();
        const auto unit = [&graph](float x, float y) {
            const glm::vec2 at = graph.min + glm::vec2(x * graph.width(), y * graph.height());
            return std::pair<double, double> { (at.x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - at.y) * 0.5 * k_voiced_view_tall };
        };
        drag(unit(0.25F, 0.9F), unit(0.75F, 0.9F), IO::MouseButtons::Left);
        frames.tick(3);

        const auto& drawn = source->taps[0].curve->drawn;
        const auto at = [&drawn](double along) { return drawn[static_cast<size_t>(along * static_cast<double>(drawn.size() - 1))]; };
        EXPECT_NEAR(at(0.5), 0.9F, 0.02F);
        EXPECT_NEAR(at(0.1), 0.1F, 0.02F);
        EXPECT_NEAR(at(0.9), 0.9F, 0.02F);
    }

    TEST_F(VoicedViewTest, ADrawerStaysWithTheSourceAcrossViewsAndTakesRoomOfItsOwn)
    {
        open();
        const auto source = take;
        click(Part::AddTap);
        const auto before = area(take, Lane::Waveform)->height();
        click(Tap::Map, size_t { 0 });
        EXPECT_LT(area(take, Lane::Waveform)->height(), before);
        EXPECT_LE(area(take, Map::Graph)->max.y, area(take, Lane::Regions)->min.y);

        voiced->set_editing(take, false);
        frames.tick(3);
        EXPECT_TRUE(area(take, Map::Graph));
        EXPECT_EQ(source->mapped, source->taps[0].id);

        click(Tap::Map, size_t { 0 });
        EXPECT_FALSE(area(take, Map::Graph));
        EXPECT_FALSE(source->mapped);
    }

    TEST_F(VoicedViewTest, ThePlayButtonAuditionsWithoutTouchingTheTaps)
    {
        open();
        const auto source = take;
        click(Part::AddTap);
        click(Part::Play);
        EXPECT_TRUE(voiced->playing());
        EXPECT_FALSE(source->tap_sounding(0));
        click(Part::Play);
        EXPECT_FALSE(voiced->playing());
    }

    TEST_F(VoicedViewTest, APlainLeftOnAPlotSetsThePositionAndDrawsNothing)
    {
        open();
        for (const auto lane : { Lane::Waveform, Lane::Spectrogram, Lane::Pitch }) {
            take->position.reset();
            drag(at(lane, 12000, 0.02F), at(lane, 24000, 0.02F), IO::MouseButtons::Left);
            ASSERT_TRUE(take->position);
            EXPECT_NEAR(static_cast<double>(*take->position), 24000.0, 100.0);
        }
        EXPECT_FALSE(take->level.drawn);
        EXPECT_FALSE(take->target.drawn);
        EXPECT_FALSE(voiced->playing()) << "a scrub of a stopped source leaves it stopped";

        take->position.reset();
        draw(at(Lane::Waveform, 12000, 0.02F), at(Lane::Waveform, 24000, 0.02F));
        EXPECT_FALSE(take->position);
        EXPECT_TRUE(take->level.drawn);
    }

    TEST_F(VoicedViewTest, PlayingStartsAtThePositionAndLoopsTheSelectionItLiesIn)
    {
        open();
        voiced->select(6000, 30000);
        drag(at(Lane::Waveform, 12000), at(Lane::Waveform, 12000), IO::MouseButtons::Left);
        ASSERT_TRUE(take->position);
        const uint64_t chosen = *take->position;

        voiced->play();
        ASSERT_TRUE(voiced->playing());
        EXPECT_EQ(take->audition.front()->position(0), chosen);
        EXPECT_EQ(take->audition.front()->slice(0).start_frame(), 6000U);
        EXPECT_EQ(take->audition.front()->slice(0).end_frame(), 29999U);

        drag(at(Lane::Waveform, 40000), at(Lane::Waveform, 40000), IO::MouseButtons::Left);
        EXPECT_TRUE(voiced->playing()) << "playing carries on from a new position";
        EXPECT_EQ(take->audition.front()->position(0), take->position);
        EXPECT_EQ(take->audition.front()->slice(0).end_frame(), k_frames - 1);
        voiced->stop();
        EXPECT_FALSE(voiced->playing());

        voiced->select(1000, 5000);
        EXPECT_FALSE(take->position) << "the newer selection takes over";
        voiced->play();
        EXPECT_EQ(take->audition.front()->position(0), 1000U);
    }

    TEST_F(VoicedViewTest, ShiftScrollZoomsThePlotUnderThePointerAndLeavesTimeAlone)
    {
        open();
        auto& ctx = voiced->surface().ctx();
        const auto spot = at(Lane::Waveform, 24000);
        const Stretch before = voiced->shown();
        ctx.feed_move(spot.first, spot.second);

        ctx.feed_modifiers(IO::Modifiers::Shift);
        ctx.feed_scroll(0.0, 3.0);
        frames.tick(1);
        EXPECT_LT(take->shown[0].max - take->shown[0].min, 0.9);
        EXPECT_DOUBLE_EQ(take->shown[1].max - take->shown[1].min, 1.0);
        EXPECT_EQ(voiced->shown(), before);

        const auto zoomed = take->shown[0];
        ctx.feed_press(spot.first, spot.second, IO::MouseButtons::Middle);
        ctx.feed_move(spot.first, spot.second + 40.0);
        ctx.feed_release(spot.first, spot.second + 40.0, IO::MouseButtons::Middle);
        EXPECT_NE(take->shown[0].min, zoomed.min);
        EXPECT_NEAR(take->shown[0].max - take->shown[0].min, zoomed.max - zoomed.min, 1e-9);
        EXPECT_EQ(voiced->shown(), before);

        ctx.feed_move(spot.first, spot.second);
        ctx.feed_scroll(0.0, -50.0);
        EXPECT_DOUBLE_EQ(take->shown[0].min, 0.0);
        EXPECT_DOUBLE_EQ(take->shown[0].max, 1.0);

        ctx.feed_modifiers(IO::Modifiers {});
        ctx.feed_scroll(0.0, 3.0);
        frames.tick(1);
        EXPECT_LT(voiced->shown().second - voiced->shown().first, before.second - before.first);
        EXPECT_DOUBLE_EQ(take->shown[0].max, 1.0);
    }

    TEST_F(VoicedViewTest, TheHeightSliderZoomsEveryPlotAndLeavesTimeAlone)
    {
        open();
        const Stretch before = voiced->shown();
        const auto box = area(take, Part::Height).value();
        EXPECT_GT(box.height() * k_voiced_view_tall, box.width() * k_voiced_view_wide) << "it stands up";
        const auto along = [&box](float share) {
            return std::pair<double, double> {
                (box.center().x + 1.0) * 0.5 * k_voiced_view_wide, (1.0 - (box.min.y + box.height() * share)) * 0.5 * k_voiced_view_tall
            };
        };

        drag(along(0.1F), along(0.5F), IO::MouseButtons::Left);
        frames.tick(2);
        for (const auto& shown : take->shown) {
            EXPECT_LT(shown.max - shown.min, 0.5);
            EXPECT_NEAR(0.5 * (shown.min + shown.max), 0.5, 1e-6);
        }
        EXPECT_EQ(voiced->shown(), before);

        drag(along(0.5F), along(-0.2F), IO::MouseButtons::Left);
        frames.tick(2);
        EXPECT_NEAR(take->shown[0].max - take->shown[0].min, 1.0, 0.05);
    }

    TEST_F(VoicedViewTest, AStrokeOnAZoomedPlotLandsAtTheValueUnderThePointer)
    {
        open();
        take->shown[0] = { .min = 0.5, .max = 0.75 };
        take->level.clear();

        draw(at(Lane::Waveform, 12000, 0.5F), at(Lane::Waveform, 24000, 0.5F));

        const auto level = take->level.at(18000);
        ASSERT_TRUE(level.has_value());
        EXPECT_NEAR(*level, 2.0 * 0.625, 0.02);
    }

    TEST_F(VoicedViewTest, SourcesThatDoNotFitArePagedAndNeverSquashed)
    {
        std::vector<Source> made;
        for (int i = 0; i < 8; ++i) {
            made.push_back(voiced->add(tone(), "n"));
        }
        arrive(made);
        const auto added = voiced->sources();
        frames.tick(1);

        const auto first = area(added.front(), Lane::Regions);
        ASSERT_TRUE(first);
        EXPECT_GT(first->height() * 0.5F * k_voiced_view_tall, 12.0F);
        EXPECT_FALSE(voiced->view(added.back()));

        voiced->activate(added.back());
        EXPECT_EQ(voiced->active(), added.back());
        const auto last = area(added.back(), Lane::Regions);
        ASSERT_TRUE(last);
        EXPECT_GE(last->min.y, -1.0F);
        EXPECT_FALSE(voiced->view(added.front()));
        frames.tick(2);
        EXPECT_TRUE(voiced->view(added.back()));
    }

    /** A list of grains of a lane of @p length frames, one over each span, each marked with its place. */
    std::shared_ptr<std::vector<Kakshya::RegionSegment>> marked_grains(const std::vector<Stretch>& spans, uint64_t length)
    {
        auto out = std::make_shared<std::vector<Kakshya::RegionSegment>>();
        for (size_t i = 0; i < spans.size(); ++i) {
            Kakshya::RegionSegment grain(Kakshya::Region::audio_span(0, length - 1, 0, 0),
                { spans[i].first, 0 }, { spans[i].second - spans[i].first, 0 });
            grain.set(RunRecord { static_cast<int>(i) });
            out->push_back(std::move(grain));
        }
        return out;
    }

    Stretch grain_span(const Kakshya::RegionSegment& grain)
    {
        const auto covered = grain.covered();
        return { covered.start_coordinates[0], covered.end_coordinates[0] + 1 };
    }

    TEST_F(VoicedViewTest, AGrainLaneIsDrawnAfterTheGroupsAndAPressTakesAGrainOrARegionButNotBoth)
    {
        open();
        voiced->select(1000, 2000);
        voiced->mark();
        const auto grains = marked_grains({ { 20000, 24000 }, { 30000, 34000 } }, k_frames);
        take->grains.emplace_back("hand", grains);
        frames.tick(3);

        drag(at(Lane::Regions, 21000, 0.25F), at(Lane::Regions, 21000, 0.25F), IO::MouseButtons::Left);
        frames.tick(3);

        ASSERT_TRUE(take->grain_taken);
        EXPECT_EQ(take->grain_taken->first, grains);
        EXPECT_EQ(take->grain_taken->second, 0U);
        EXPECT_FALSE(take->taken);
        EXPECT_EQ(take->selected, (std::optional<Stretch> { Stretch { 20000, 24000 } }));

        drag(at(Lane::Regions, 1500, 0.75F), at(Lane::Regions, 1500, 0.75F), IO::MouseButtons::Left);
        frames.tick(3);

        EXPECT_TRUE(take->taken);
        EXPECT_FALSE(take->grain_taken);
        EXPECT_EQ(take->selected, (std::optional<Stretch> { Stretch { 1000, 2000 } }));
    }

    TEST_F(VoicedViewTest, OperationsOnAGrainLaneAnswerAGrainLaneWhoseGrainsKeepTheirValues)
    {
        auto registry = std::make_shared<Yantra::OperationRegistry>();
        registry->add<Yantra::SegmentSelector>();
        Yantra::Voiced::VoicedOptions options;
        options.pitch_weights = "data/tensors/none/missing.pt";
        options.operations = registry;
        voiced.reset();
        voiced = std::make_unique<VoicedWorkflow>(frames.scheduler, buffer_manager,
            Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }), options);
        open();

        const std::vector<Stretch> spans { { 1000, 5000 }, { 20000, 24000 }, { 30000, 34000 } };
        const auto grains = marked_grains(spans, take->length);
        take->grains.emplace_back("hand", grains);
        const auto chain = voiced->open_regions_operations();
        frames.tick(3);
        ASSERT_NE(chain, nullptr);
        ASSERT_TRUE(chain->add("RegionSelector"));

        EXPECT_EQ(voiced->apply_operation(grains, false), nullptr) << "grains answered are a lane, not a stream";

        ASSERT_EQ(take->grains.size(), 2U) << chain->problem();
        EXPECT_EQ(take->grains[1].first, "RegionSelector");
        const auto& answered = *take->grains[1].second;
        ASSERT_EQ(answered.size(), spans.size());
        for (const auto& grain : answered) {
            const auto* record = grain.get<RunRecord>();
            ASSERT_NE(record, nullptr) << "a grain's own values travel through the operation";
            ASSERT_LT(static_cast<size_t>(record->run), spans.size());
            EXPECT_EQ(grain_span(grain), spans[static_cast<size_t>(record->run)]);
        }
        EXPECT_EQ(grains->size(), spans.size()) << "the lane run on is left as it was";
    }

    TEST_F(VoicedViewTest, GrainsReachingPastTheStreamAreLeftOutOfARunAndNoneLeftSaysSo)
    {
        auto registry = std::make_shared<Yantra::OperationRegistry>();
        registry->add<Yantra::SegmentSelector>();
        Yantra::Voiced::VoicedOptions options;
        options.pitch_weights = "data/tensors/none/missing.pt";
        options.operations = registry;
        voiced.reset();
        voiced = std::make_unique<VoicedWorkflow>(frames.scheduler, buffer_manager,
            Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }), options);
        open();

        const auto past = marked_grains({ { take->length - 100, take->length + 100 } }, take->length + 1000);
        const auto chain = voiced->open_regions_operations();
        frames.tick(3);
        ASSERT_TRUE(chain->add("RegionSelector"));

        EXPECT_EQ(voiced->apply_operation(past, false), nullptr);
        EXPECT_TRUE(take->grains.empty());
        EXPECT_FALSE(chain->problem().empty());
    }

    TEST_F(VoicedViewTest, ANewStreamCarriesItsGrainsWithTheirValuesAndWithoutWhatTheyCached)
    {
        open();
        const auto grains = marked_grains({ { 3000, 4000 } }, k_frames);
        (*grains)[0].mark_cached(std::vector<Kakshya::DataVariant> { std::vector<double>(1000, 0.5) });
        take->grains.emplace_back("hand", grains);

        voiced->draw_level(12000, 0.5, 24000, 0.5);
        const auto made = voiced->apply();
        ASSERT_TRUE(made);
        arrive({ made });

        ASSERT_EQ(made->grains.size(), 1U);
        EXPECT_EQ(made->grains[0].first, "hand");
        ASSERT_NE(made->grains[0].second, grains);
        ASSERT_EQ(made->grains[0].second->size(), 1U);
        const auto& carried = made->grains[0].second->front();
        EXPECT_EQ(grain_span(carried), (Stretch { 3000, 4000 }));
        ASSERT_NE(carried.get<RunRecord>(), nullptr);
        EXPECT_EQ(carried.get<RunRecord>()->run, 0);
        EXPECT_FALSE(carried.is_cached);
        EXPECT_TRUE((*grains)[0].is_cached);
    }

    TEST_F(VoicedViewTest, ARegionViewOfGrainsLaysThemInOneRowAndFindsTheLaterWhereTheyOverlap)
    {
        using Yantra::Common::RegionView;
        auto grains = std::make_shared<std::vector<Kakshya::RegionSegment>>();
        EXPECT_EQ(RegionView::rows(*grains), 1U);
        const auto lane = Kakshya::Region::time_span(0, 2999);
        grains->emplace_back(lane, std::vector<uint64_t> { 0 }, std::vector<uint64_t> { 200 });
        grains->emplace_back(lane, std::vector<uint64_t> { 300 }, std::vector<uint64_t> { 400 });
        grains->emplace_back(lane, std::vector<uint64_t> { 500 }, std::vector<uint64_t> { 400 });
        EXPECT_EQ(RegionView::rows(*grains), 1U) << "grains overlap as a rule, so they are not stacked";

        int tinted = 0;
        RegionView view(voiced->surface(), grains, [&tinted](uint64_t, uint64_t) {
            ++tinted;
            return glm::vec3(0.5F);
        });
        EXPECT_EQ(view.group(), nullptr);
        EXPECT_EQ(view.segments(), grains);
        view.build(Yantra::Common::View::Metrics::of(voiced->surface()),
            { .min = { -0.5F, -0.1F }, .max = { 0.5F, 0.1F } });
        const Stretch shown { 0, 1000 };
        view.draw(shown, size_t { 1 });
        EXPECT_EQ(tinted, 2) << "every grain shown is tinted but the one taken";

        const auto under = [&](float frame, float y) { return view.at({ -0.5F + frame / 1000.0F, y }, shown); };
        EXPECT_EQ(under(100.0F, 0.05F), 0U);
        EXPECT_EQ(under(400.0F, -0.05F), 1U);
        EXPECT_EQ(under(600.0F, 0.05F), 2U) << "where two overlap, the later one is found";
        EXPECT_FALSE(under(250.0F, 0.05F));
        view.clear();
    }

    TEST_F(VoicedViewTest, AViewOfferedBesideTheOperationsOpensOnTheActiveSourceAndKeepsWhatItMakes)
    {
        Source seen;
        Yantra::Voiced::VoicedOptions::Keep kept;
        Yantra::Voiced::VoicedOptions options;
        options.pitch_weights = "data/tensors/none/missing.pt";
        options.views.emplace_back("probe", [&seen, &kept](const Source& source, Yantra::Voiced::VoicedOptions::Keep keep) {
            seen = source;
            kept = std::move(keep);
        });
        voiced.reset();
        voiced = std::make_unique<VoicedWorkflow>(frames.scheduler, buffer_manager,
            Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }), options);
        open();
        const auto view = voiced->operations();
        ASSERT_NE(view, nullptr);
        frames.tick(3);

        const auto box = view->area("probe");
        ASSERT_TRUE(box) << "the view is offered by its name beside the operations";
        feed_click(*box);
        frames.tick(3);

        EXPECT_EQ(seen, take);
        ASSERT_TRUE(kept);
        EXPECT_NO_THROW(kept(std::make_shared<Kakshya::DynamicSoundStream>(48000, 1), "nothing"));
        kept(tone(1), "made");
        arrive(2);
        ASSERT_EQ(voiced->sources().size(), 2U) << "an empty stream is said and not held; one with frames is";
        EXPECT_EQ(voiced->sources().back()->name, "made");
    }
    TEST_F(VoicedViewTest, TheRegionsPaneOffersTheListsOfGrainsBesideTheGroupsAndRunsOnTheOneChosen)
    {
        auto registry = std::make_shared<Yantra::OperationRegistry>();
        registry->add<Yantra::SegmentSelector>();
        Yantra::Voiced::VoicedOptions options;
        options.pitch_weights = "data/tensors/none/missing.pt";
        options.operations = registry;
        voiced.reset();
        voiced = std::make_unique<VoicedWorkflow>(frames.scheduler, buffer_manager,
            Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }), options);
        open();

        voiced->select(1000, 2000);
        voiced->mark();
        const std::vector<Stretch> spans { { 1000, 5000 }, { 20000, 24000 }, { 30000, 34000 } };
        const auto grains = marked_grains(spans, take->length);
        take->grains.emplace_back("hand", grains);
        voiced->show_regions(true);
        frames.tick(3);

        const auto panel = voiced->regions_panel();
        ASSERT_NE(panel, nullptr);
        panel->select("on");
        frames.tick(3);
        ASSERT_TRUE(panel->area("stage hand")) << "the list is offered by the name of its lane";
        ASSERT_TRUE(panel->area("stage none"));

        feed_click(*panel->area("stage hand"));
        frames.tick(3);
        EXPECT_EQ(take->chosen_grains, grains);
        EXPECT_EQ(take->chosen, nullptr) << "a list and a group are not both chosen";

        const auto chain = voiced->open_regions_operations();
        frames.tick(3);
        ASSERT_NE(chain, nullptr);
        ASSERT_TRUE(chain->add("RegionSelector"));
        const size_t lanes = take->grains.size();
        const auto apply = chain->area("apply");
        ASSERT_TRUE(apply);
        feed_click(*apply);
        for (int i = 0; i < 3000 && take->grains.size() == lanes; ++i) {
            frames.tick(1);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_GT(take->grains.size(), lanes) << chain->problem() << ": the grains chosen were run on and answered a lane";
        EXPECT_EQ(take->grains.back().second->size(), spans.size());

        frames.tick(10);
        const auto again = voiced->regions_panel();
        ASSERT_NE(again, nullptr) << "the pane is made again for the lane the run added";
        again->select("on");
        frames.tick(5);
        ASSERT_TRUE(again->area("stage none")) << "selected '" << again->selected() << "', row on " << again->area("row on").has_value();
        feed_click(*again->area("stage none"));
        frames.tick(3);
        EXPECT_EQ(take->chosen_grains, nullptr);
        EXPECT_EQ(take->chosen, nullptr);
    }

    TEST_F(VoicedViewTest, TheListChosenGoesWithItsCopyToAnotherSourceAndIsLetGoOfWithTheSource)
    {
        open();
        const auto grains = marked_grains({ { 1000, 5000 } }, take->length);
        take->grains.emplace_back("hand", grains);
        take->chosen_grains = grains;
        auto other = std::make_shared<Yantra::Common::AudioSource>();
        other->length = take->length;
        other->rate = take->rate;
        other->stream = take->stream;
        Yantra::Common::carry_groups(*take, *other, {});
        ASSERT_EQ(other->grains.size(), 1U);
        EXPECT_EQ(other->chosen_grains, other->grains.front().second) << "the copy is the one chosen in the copy";
        EXPECT_NE(other->chosen_grains, grains);

        other->release();
        EXPECT_EQ(other->chosen_grains, nullptr) << "a released source holds no choice";
    }

    TEST_F(VoicedViewTest, TheOptionsHookIsGivenToTheOperationsViewAndExplainsTheConfigsOfAPickedOperation)
    {
        int explained = 0;
        Yantra::Voiced::VoicedOptions options;
        options.pitch_weights = "data/tensors/none/missing.pt";
        options.explain = [&explained](AccessorTree& tree) {
            ++explained;
            NoteSupport::note_all(tree);
        };
        voiced.reset();
        voiced = std::make_unique<VoicedWorkflow>(frames.scheduler, buffer_manager,
            Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }), options);
        open();
        const auto view = voiced->operations();
        ASSERT_NE(view, nullptr);
        frames.tick(3);
        ASSERT_TRUE(view->add("EnergyAnalyzer"));

        const auto configs = view->controls(0);
        EXPECT_GE(explained, 1);
        const auto* value = NoteSupport::first_value(configs);
        ASSERT_NE(value, nullptr);
        EXPECT_NE(value->facets.get<Yantra::Common::ConfigNote>(), nullptr);
    }

    TEST_F(VoicedViewTest, GranularExplainsTheSettingsOfTheOperationsItAddsAndLeavesOthersAlone)
    {
        auto registry = Yantra::make_default_registry();
        Yantra::Granular::add_operations(registry);
        Yantra::Voiced::VoicedOptions options;
        options.pitch_weights = "data/tensors/none/missing.pt";
        options.operations = std::make_shared<const Yantra::OperationRegistry>(std::move(registry));
        options.explain = Yantra::Granular::explain;
        voiced.reset();
        voiced = std::make_unique<VoicedWorkflow>(frames.scheduler, buffer_manager,
            Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }), options);
        open();
        const auto chain = voiced->open_regions_operations();
        frames.tick(3);
        ASSERT_NE(chain, nullptr);

        ASSERT_TRUE(chain->add("ScatterTransformer"));
        const auto scatter = chain->controls(0);
        const size_t scatter_notes = NoteSupport::noted_values(scatter);
        EXPECT_GT(scatter_notes, 0U);

        ASSERT_TRUE(chain->add("RegionSelector"));
        EXPECT_GT(NoteSupport::noted_values(chain->controls(1)), 0U);

        EXPECT_EQ(NoteSupport::noted_values(chain->controls(0)), scatter_notes) << "explaining again changes nothing";

        const auto other = voiced->operations();
        ASSERT_NE(other, nullptr);
        frames.tick(3);
        ASSERT_TRUE(other->add("EnergyAnalyzer"));
        EXPECT_EQ(NoteSupport::noted_values(other->controls(0)), 0U) << "an operation Granular did not add is left as it is";
    }

}
}
