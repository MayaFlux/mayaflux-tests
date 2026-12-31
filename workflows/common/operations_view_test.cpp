#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"
#include "config_note_support.hpp"
#include "../../yantra/transformer_helpers.hpp"

#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Portal/Forma/Forma.hpp"
#include "MayaFlux/Portal/Forma/Internal/TextSlice.hpp"
#include "MayaFlux/Portal/Text/TextRun.hpp"
#include "MayaFlux/Portal/Graphics/ImageTarget.hpp"
#include "MayaFlux/Yantra/Analyzers/EnergyAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/PitchAnalyzer.hpp"
#include "MayaFlux/Yantra/Extractors/FeatureExtractor.hpp"
#include "MayaFlux/Kinesis/Discrete/Extract.hpp"
#include "MayaFlux/Yantra/Transformers/MathematicalTransformer.hpp"
#include "MayaFlux/Yantra/Transformers/TemporalTransformer.hpp"
#include "MayaFlux/Yantra/Workflows/Common/View/ConfigView.hpp"
#include "MayaFlux/Yantra/Workflows/Common/View/OperationsView.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/ScatterTransformer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::DataIO;
    using Yantra::MathematicalOperation;
    using Yantra::MathematicalTransformer;
    using Yantra::MathematicalTransformerConfig;
    using Yantra::Common::OperationsAs;
    using Yantra::Common::OperationsView;
    using Samples = std::vector<double>;

    constexpr uint32_t k_operations_view_wide = 1500;
    constexpr uint32_t k_operations_view_tall = 900;

    class OperationsViewTest : public FormaRigTest {
    protected:
        void SetUp() override
        {
            FormaRigTest::SetUp();
            if (IsSkipped())
                return;
            target = Portal::Graphics::get_texture_manager().create_image_target({ .width = k_operations_view_wide, .height = k_operations_view_tall });
            ASSERT_NE(target, nullptr);
            surface = std::make_unique<Portal::Forma::Surface>(
                Portal::Forma::create_surface(Portal::Forma::SurfaceConfig { .image = target }));
            view = std::make_shared<OperationsView>(*surface, nullptr);
            view->build({ .min = { -0.98F, -0.98F }, .max = { 0.98F, 0.98F } });
            step();
        }

        void TearDown() override
        {
            if (view)
                view->clear();
            view.reset();
            surface.reset();
            target.reset();
            FormaRigTest::TearDown();
        }

        void step()
        {
            for (int i = 0; i < 3; ++i) {
                frames.tick(1);
                view->follow();
            }
        }

        static std::pair<double, double> pixel(glm::vec2 at)
        {
            return { (at.x + 1.0) * 0.5 * k_operations_view_wide, (1.0 - at.y) * 0.5 * k_operations_view_tall };
        }

        void click(std::string_view part)
        {
            const auto box = view->area(part);
            ASSERT_TRUE(box) << part;
            const auto at = pixel(box->center());
            auto& ctx = surface->ctx();
            ctx.feed_move(at.first, at.second);
            ctx.feed_press(at.first, at.second, IO::MouseButtons::Left);
            ctx.feed_release(at.first, at.second, IO::MouseButtons::Left);
            step();
        }

        /** Wheel the headings and offers until a part is shown. */
        void reveal(const std::string& part)
        {
            for (int i = 0; i < 100 && !view->area(part); ++i) {
                const auto over = view->area("close").value();
                const auto at = pixel({ over.center().x, over.min.y - 3.0F * over.height() });
                surface->ctx().feed_move(at.first, at.second);
                surface->ctx().feed_scroll(0.0, -1.0);
                step();
            }
            ASSERT_TRUE(view->area(part)) << part;
        }

        /** Add by pressing: the button, a heading, then an offer under it. */
        void pick(const std::string& category, const std::string& name)
        {
            const auto offered = view->offered();
            const auto found = std::ranges::find(offered, name);
            ASSERT_NE(found, offered.end()) << name;
            const auto part = "offer " + std::to_string(found - offered.begin());

            click("add");
            if (!view->area(part)) {
                reveal("category " + category);
                click("category " + category);
            }
            reveal(part);
            click(part);
        }

        std::shared_ptr<MathematicalTransformer<>> math(const std::string& name)
        {
            return view->pipeline().get_operation<MathematicalTransformer<>>(name);
        }

        void set_math(const std::string& name, MathematicalOperation operation, double value)
        {
            const auto held = math(name);
            ASSERT_NE(held, nullptr) << name;
            MathematicalTransformerConfig config;
            config.operation = operation;
            config.offset_value = value;
            config.gain_factor = value;
            held->set_config(config);
        }

        void offset_then_gain()
        {
            ASSERT_TRUE(view->add("MathematicalTransformer"));
            ASSERT_TRUE(view->add("MathematicalTransformer"));
            set_math("MathematicalTransformer", MathematicalOperation::OFFSET, 10.0);
            set_math("MathematicalTransformer 2", MathematicalOperation::GAIN, 2.0);
        }

        static std::any input()
        {
            return std::any(to_datum({ { 1.0, 2.0, 3.0 } }));
        }

        /** A swelling tone held in a stream, as a container datum. */
        static std::any sound(uint32_t channels = 1)
        {
            std::vector<double> samples(8192);
            for (size_t i = 0; i < samples.size(); ++i) {
                samples[i] = (static_cast<double>(i) / 8192.0) * std::sin(0.05 * static_cast<double>(i));
            }
            auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, channels);
            stream->write_frames(std::vector<std::span<const double>>(channels, std::span<const double>(samples)), 0);
            const std::shared_ptr<Kakshya::SignalSourceContainer> container = stream;
            return std::any(Yantra::ContainerIO { std::shared_ptr<Kakshya::SignalSourceContainer>(stream), container });
        }

        static Eigen::MatrixXd matrix_of(const std::any& answer)
        {
            const auto* held = std::any_cast<Yantra::Datum<Eigen::MatrixXd>>(&answer);
            return held ? held->data : Eigen::MatrixXd {};
        }

        static Samples channels_of(const std::any& answer)
        {
            const auto* data = std::any_cast<DataIO>(&answer);
            return data ? channel_samples(*data, 0) : Samples {};
        }

        std::shared_ptr<Portal::Graphics::ImageTarget> target;
        std::unique_ptr<Portal::Forma::Surface> surface;
        std::shared_ptr<OperationsView> view;
    };

    TEST_F(OperationsViewTest, RegionsOfAnInterleavedStreamKeepTheirChannelsAndTheirLengthThroughAnOperation)
    {
        ASSERT_TRUE(view->add("MathematicalTransformer"));
        set_math("MathematicalTransformer", MathematicalOperation::GAIN, 2.0);

        auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 2);
        stream->get_structure().organization = Kakshya::OrganizationStrategy::INTERLEAVED;
        Samples interleaved(2000);
        for (size_t n = 0; n < 1000; ++n) {
            interleaved[2 * n] = static_cast<double>(n + 1);
            interleaved[2 * n + 1] = -static_cast<double>(n + 1);
        }
        stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(interleaved) }, 0);

        Kakshya::RegionGroup group("g");
        group.add_region(Kakshya::Region::audio_span(100, 199, 0, 1));
        group.add_region(Kakshya::Region::audio_span(500, 549, 0, 1));
        const std::shared_ptr<Kakshya::SignalSourceContainer> container = stream;

        const auto answer = view->run(std::any(Yantra::RegionGroupIO { group, container }));

        const auto* data = std::any_cast<DataIO>(&answer);
        ASSERT_NE(data, nullptr);
        ASSERT_EQ(data->data.size(), 2U);
        const auto left = channel_samples(*data, 0);
        const auto right = channel_samples(*data, 1);
        ASSERT_EQ(left.size(), 150U) << "the regions' frames, not their samples of every channel";
        ASSERT_EQ(right.size(), 150U);
        EXPECT_DOUBLE_EQ(left[0], 2.0 * 101.0);
        EXPECT_DOUBLE_EQ(left[99], 2.0 * 200.0);
        EXPECT_DOUBLE_EQ(left[100], 2.0 * 501.0);
        EXPECT_DOUBLE_EQ(right[0], -2.0 * 101.0);
        EXPECT_DOUBLE_EQ(right[149], -2.0 * 550.0);
    }

    TEST_F(OperationsViewTest, ATensorRunsThePickedOperationWithItsSettings)
    {
        ASSERT_TRUE(view->add("MathematicalTransformer"));
        set_math("MathematicalTransformer", MathematicalOperation::GAIN, 2.0);
        const auto tensor = std::make_shared<Kakshya::TensorContainer>(
            *Kakshya::TensorData::from_values<float>(std::vector<float> { 1.0F, 2.0F, 3.0F }));

        const auto answer = view->run(std::any(Yantra::TensorContainerIO { tensor }));

        const auto* scaled = std::any_cast<Yantra::TensorContainerIO>(&answer);
        ASSERT_NE(scaled, nullptr);
        EXPECT_EQ(scaled->data->get_data().to_vector<double>(), (std::vector<double> { 2.0, 4.0, 6.0 }));
    }

    TEST_F(OperationsViewTest, AScopeIsDrawnBesideAddAndIsLaidOutAgainWhenWhatItReadsChanges)
    {
        EXPECT_FALSE(view->area("scope")) << "nothing says what the chain runs on";

        const auto part = std::make_shared<std::pair<float, float>>(0.0F, 1.0F);
        int reads = 0;
        view->set_scope([part, &reads] {
            ++reads;
            return *part;
        });
        step();
        const auto whole = view->area("scope");
        ASSERT_TRUE(whole);
        const auto add = view->area("add");
        ASSERT_TRUE(add);
        EXPECT_GE(whole->min.x, add->max.x) << "beside the add button, not over it";
        EXPECT_GT(whole->width(), 0.0F);

        const int before = reads;
        step();
        EXPECT_GT(reads, before) << "read on every follow";

        *part = { 0.25F, 0.5F };
        step();
        const auto narrowed = view->area("scope");
        ASSERT_TRUE(narrowed);
        EXPECT_FLOAT_EQ(narrowed->min.x, whole->min.x);
        EXPECT_FLOAT_EQ(narrowed->max.x, whole->max.x) << "the track is the whole, whatever part is in scope";

        view->set_scope({});
        step();
        EXPECT_FALSE(view->area("scope"));
    }

    TEST_F(OperationsViewTest, OffersWhatTheRegistryListsAndWhatItDoesNotWithModelsLast)
    {
        const auto offered = view->offered();
        const auto registry = Yantra::make_default_registry();
        for (const auto& entry : registry.entries()) {
            const auto found = std::ranges::find(offered, entry.name);
            ASSERT_NE(found, offered.end()) << entry.name;
            EXPECT_FALSE(view->needs_assets(static_cast<size_t>(found - offered.begin()))) << entry.name;
        }
        EXPECT_EQ(std::ranges::count(offered, "EnergyAnalyzer"), 1);
        EXPECT_EQ(std::ranges::find(offered, "WindowedKernelAnalyzer"), offered.end());

        for (const auto& name : offered) {
            EXPECT_EQ(name.find_first_of(":<> ,"), std::string::npos) << name;
        }
        for (const std::string name : { "EnergyAnalyzer", "StatisticalAnalyzer", "SpectralAnalyzer" }) {
            EXPECT_NE(std::ranges::find(offered, name), offered.end()) << name;
        }

        bool models_began = false;
        for (size_t i = 0; i < offered.size(); ++i) {
            const bool fixed_weights = offered[i].starts_with("Pitch") || offered[i].starts_with("Vad")
                || offered[i].starts_with("Phoneme") || offered[i].starts_with("Speech")
                || offered[i] == "PoseAnalyzer";
            const bool model = fixed_weights || offered[i] == "InferenceOperation";
            EXPECT_FALSE(models_began && !model) << offered[i];
            models_began = models_began || model;
            EXPECT_EQ(view->needs_assets(i), fixed_weights) << offered[i];
        }
        for (const std::string name : { "PitchAnalyzer", "VadAnalyzer", "PhonemeAnalyzer", "PhonemeExtractor",
                 "SpeechSegmenter", "PoseAnalyzer", "InferenceOperation", "RegionKeySorter", "TensorConverter" }) {
            EXPECT_NE(std::ranges::find(offered, name), offered.end()) << name;
        }
    }

    TEST_F(OperationsViewTest, NothingPickedRefusesToRunAndIgnoresWhatPointsAtNothing)
    {
        EXPECT_FALSE(view->add("nothing"));
        EXPECT_FALSE(view->add(view->offered().size()));
        view->remove(0);
        view->move(0, 1);
        view->choose(7);
        step();

        EXPECT_TRUE(view->picked().empty());
        EXPECT_TRUE(view->controls(0).trees.empty());
        EXPECT_EQ(view->pipeline().operation_count(), 0U);
        EXPECT_EQ(view->grammar()->get_rule_count(), 0U);
        EXPECT_THROW(static_cast<void>(view->run(input())), std::runtime_error);
    }

    TEST_F(OperationsViewTest, EachPickIsItsOwnInstanceAndTheSameOneCodeIsGiven)
    {
        offset_then_gain();
        EXPECT_EQ(view->picked(), (std::vector<std::string> { "MathematicalTransformer", "MathematicalTransformer 2" }));
        EXPECT_NE(math("MathematicalTransformer"), math("MathematicalTransformer 2"));
        EXPECT_EQ(math("MathematicalTransformer"), math("MathematicalTransformer"));
        EXPECT_FALSE(view->controls(0).trees.empty());

        const auto rules = view->grammar();
        EXPECT_EQ(rules->get_all_rule_names(), view->picked());
        EXPECT_EQ(rules->rules().front().operation<MathematicalTransformer<>>(), math("MathematicalTransformer"));
        EXPECT_EQ(view->matrix()->list_operations().size(), 2U);
    }

    TEST_F(OperationsViewTest, OrderDecidesTheResultHoweverTheyAreMeant)
    {
        offset_then_gain();
        for (const auto as : { OperationsAs::Pipeline, OperationsAs::Matrix, OperationsAs::Grammar }) {
            view->run_as(as);
            EXPECT_EQ(channels_of(view->run(input())), (Samples { 22.0, 24.0, 26.0 }));
        }

        view->move(1, -9);
        EXPECT_EQ(view->picked().front(), "MathematicalTransformer 2");
        EXPECT_EQ(channels_of(view->run(input())), (Samples { 12.0, 14.0, 16.0 }));

        view->remove(0);
        EXPECT_EQ(channels_of(view->run(input())), (Samples { 11.0, 12.0, 13.0 }));
    }

    TEST_F(OperationsViewTest, AClassIsOfferedOnceForWhatItGivesWhateverItTakes)
    {
        const auto offered = view->offered();
        for (const std::string name : { "EnergyAnalyzer", "StatisticalAnalyzer",
                 "IntervalExtractor", "StandardSorter", "PitchAnalyzer" }) {
            EXPECT_EQ(std::ranges::count(offered, name), 1) << name;
        }
        EXPECT_EQ(std::ranges::count(offered, "FeatureExtractor"), 3) << "samples out, regions out and segments out";
        EXPECT_GT(std::ranges::count(offered, "PhonemeExtractor"), 1);
    }

    TEST_F(OperationsViewTest, ContainersAndPlainChannelsBothReachAnAnalyzer)
    {
        ASSERT_TRUE(view->add("EnergyAnalyzer"));
        const auto from_container = matrix_of(view->run(sound()));
        const auto from_channels = matrix_of(view->run(to_datum({ ramp_samples(8192) })));

        EXPECT_GT(from_container.rows(), 1);
        EXPECT_EQ(from_container.cols(), 1);
        EXPECT_GT(from_channels.rows(), 1);
    }

    TEST_F(OperationsViewTest, WhatATransformerMadeIsWhatTheNextOneReads)
    {
        ASSERT_TRUE(view->add("EnergyAnalyzer"));
        const auto alone = matrix_of(view->run(sound()));
        ASSERT_GT(alone.rows(), 1);

        view->remove(0);
        ASSERT_TRUE(view->add("MathematicalTransformer"));
        set_math("MathematicalTransformer", MathematicalOperation::GAIN, 4.0);
        ASSERT_TRUE(view->add("EnergyAnalyzer"));
        const auto after = matrix_of(view->run(sound()));

        ASSERT_EQ(after.rows(), alone.rows());
        EXPECT_GT(after.maxCoeff(), 2.0 * alone.maxCoeff());
    }

    TEST_F(OperationsViewTest, AnAnalysisFlowsIntoWhatTakesItAndAudioIntoWhatDoesNot)
    {
        ASSERT_TRUE(view->add("EnergyAnalyzer"));
        const auto energy = matrix_of(view->run(sound()));

        ASSERT_TRUE(view->add("StandardSorter"));
        const auto sorted = matrix_of(view->run(sound()));
        ASSERT_EQ(sorted.rows(), energy.rows());
        EXPECT_TRUE(std::ranges::is_sorted(std::span<const double>(sorted.data(), static_cast<size_t>(sorted.rows()))));

        view->remove(1);
        ASSERT_TRUE(view->add("TemporalTransformer"));
        EXPECT_EQ(channels_of(view->run(sound())).size(), 8192U);
    }

    TEST_F(OperationsViewTest, WhatWasExtractedIsWhatTheNextOneWorksOn)
    {
        using RowsDatum = Yantra::Datum<std::vector<std::vector<double>>>;
        ASSERT_TRUE(view->add("FeatureExtractor"));
        const auto found = view->run(sound());
        const auto* extracted = std::any_cast<RowsDatum>(&found);
        ASSERT_NE(extracted, nullptr);
        ASSERT_FALSE(extracted->data.empty());
        const auto taken = extracted->data.front();
        ASSERT_LT(taken.size(), 8192U);
        ASSERT_FALSE(taken.empty());

        ASSERT_TRUE(view->add("MathematicalTransformer"));
        set_math("MathematicalTransformer", MathematicalOperation::GAIN, 2.0);
        const auto gained = channels_of(view->run(sound()));
        ASSERT_EQ(gained.size(), taken.size());
        EXPECT_DOUBLE_EQ(gained.back(), 2.0 * taken.back());
    }

    TEST_F(OperationsViewTest, AMeasurementBetweenLeavesWhatWasMadeToBeWorkedOn)
    {
        ASSERT_TRUE(view->add("MathematicalTransformer"));
        set_math("MathematicalTransformer", MathematicalOperation::GAIN, 4.0);
        const auto once = channels_of(view->run(sound()));

        ASSERT_TRUE(view->add("EnergyAnalyzer"));
        ASSERT_TRUE(view->add("MathematicalTransformer"));
        set_math("MathematicalTransformer 2", MathematicalOperation::GAIN, 1.0);
        EXPECT_EQ(channels_of(view->run(sound())), once);
    }

    TEST_F(OperationsViewTest, EachStepKeepsWhatItGaveAndAttachedUntilThePicksChange)
    {
        ASSERT_TRUE(view->add("EnergyAnalyzer"));
        ASSERT_TRUE(view->add("MathematicalTransformer"));
        EXPECT_TRUE(view->results(0).values.empty());
        EXPECT_FALSE(view->show_results(0));

        static_cast<void>(view->run(sound()));
        const auto measured = view->results(0);
        ASSERT_EQ(measured.values.size(), 1U);
        EXPECT_TRUE(measured.values.front().listed());
        ASSERT_EQ(measured.trees.size(), 1U);
        EXPECT_EQ(measured.trees.front().name, "EnergyAnalysis");
        EXPECT_FALSE(view->results(1).values.empty());
        EXPECT_TRUE(view->results(2).values.empty());

        view->remove(1);
        EXPECT_TRUE(view->results(0).values.empty());
    }

    TEST_F(OperationsViewTest, SettingsShownReachWhicheverFormRuns)
    {
        ASSERT_TRUE(view->add("EnergyAnalyzer"));
        const auto channels = std::any(to_datum({ ramp_samples(8192) }));
        const auto before = matrix_of(view->run(channels)).rows();

        const auto tree = view->controls(0);
        bool set = false;
        for (const auto& config : tree.trees) {
            for (const auto& value : config.values) {
                if (value.name == "hop_size") {
                    set = value.parse("2048");
                }
            }
        }
        ASSERT_TRUE(set);

        EXPECT_LT(matrix_of(view->run(channels)).rows(), before);
        EXPECT_LT(matrix_of(view->run(sound())).rows(), before);
    }

    TEST_F(OperationsViewTest, AFailureNamesTheOperationThatCouldNotTakeWhatItWasGiven)
    {
        ASSERT_TRUE(view->add("TensorConverter"));
        try {
            static_cast<void>(view->run(sound()));
            FAIL() << "a tensor converter took audio";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("TensorConverter"), std::string::npos) << e.what();
        }
        EXPECT_THROW(static_cast<void>(view->run(std::any(42))), std::runtime_error);
        EXPECT_THROW(static_cast<void>(view->run(std::any())), std::runtime_error);
    }

    TEST_F(OperationsViewTest, NumbersAreDrawnUntilWhatIsPickedChanges)
    {
        ASSERT_TRUE(view->add("EnergyAnalyzer"));
        static_cast<void>(view->run(sound(2)));
        step();
        EXPECT_EQ(view->drawn(), 1U);

        ASSERT_TRUE(view->add("TemporalTransformer"));
        step();
        EXPECT_EQ(view->drawn(), 0U);
        view->remove(0);
        static_cast<void>(view->run(sound()));
        EXPECT_EQ(view->drawn(), 0U);
        EXPECT_FALSE(view->takes_one_channel());
    }

    TEST_F(OperationsViewTest, PicksMoveToAnotherViewWithTheirSettings)
    {
        offset_then_gain();
        view->run_as(OperationsAs::Matrix);
        const auto held = math("MathematicalTransformer");

        auto other = std::make_shared<OperationsView>(*surface, nullptr);
        other->take_picks(*view);
        step();

        EXPECT_TRUE(view->picked().empty());
        EXPECT_EQ(other->running_as(), OperationsAs::Matrix);
        EXPECT_EQ(other->pipeline().get_operation<MathematicalTransformer<>>("MathematicalTransformer"), held);
        EXPECT_EQ(channels_of(other->run(input())), (Samples { 22.0, 24.0, 26.0 }));
    }

    TEST_F(OperationsViewTest, PressesPickChooseReorderAndRemove)
    {
        pick("Transformer", "MathematicalTransformer");
        pick("Transformer", "TemporalTransformer");
        ASSERT_EQ(view->picked().size(), 2U);
        const auto first = view->picked();

        click("picked 1");
        click("up");
        EXPECT_EQ(view->picked(), (std::vector<std::string> { first[1], first[0] }));
        click("down");
        EXPECT_EQ(view->picked(), first);

        click("matrix");
        EXPECT_EQ(view->running_as(), OperationsAs::Matrix);
        click("grammar");
        EXPECT_EQ(view->running_as(), OperationsAs::Grammar);

        click("remove");
        click("remove");
        EXPECT_TRUE(view->picked().empty());
        EXPECT_FALSE(view->area("remove"));
    }

    TEST_F(OperationsViewTest, AModelOperationWithItsWeightsIsAddedAndOneWithoutIsWarnedOf)
    {
        const bool there = std::filesystem::exists(Yantra::PitchAnalyzerConfig {}.weights_path);
        pick("Analyzer", "PitchAnalyzer");
        if (there) {
            EXPECT_EQ(view->picked().size(), 1U) << view->problem();
            EXPECT_TRUE(view->takes_one_channel());
            return;
        }
        EXPECT_TRUE(view->picked().empty());
        EXPECT_NE(view->problem().find("no weights"), std::string::npos);
        click("add anyway");
        EXPECT_NE(view->problem().find("could not be made"), std::string::npos) << view->problem();
    }

    TEST_F(OperationsViewTest, TheAddPanelTakesThePickedOnesPlaceUntilChosenOrClosed)
    {
        ASSERT_TRUE(view->add("TemporalTransformer"));
        step();
        click("add");
        EXPECT_FALSE(view->area("picked 0"));
        EXPECT_FALSE(view->area("offer 0"));
        for (const std::string category : { "Analyzer", "Extractor", "Sorter", "Transformer" }) {
            EXPECT_TRUE(view->area("category " + category)) << category;
        }

        click("close");
        EXPECT_TRUE(view->area("picked 0"));
        EXPECT_EQ(view->picked().size(), 1U);
    }

    TEST_F(OperationsViewTest, ANarrowBoxStacksWithinIt)
    {
        const Kinesis::AABB2D narrow { .min = { -0.98F, -0.98F }, .max = { -0.4F, 0.98F } };
        ASSERT_TRUE(view->add("TemporalTransformer"));
        view->build(narrow);
        step();

        for (const std::string part : { "add", "picked 0", "pipeline", "grammar", "remove" }) {
            const auto box = view->area(part);
            ASSERT_TRUE(box) << part;
            EXPECT_GE(box->min.x, narrow.min.x) << part;
            EXPECT_LE(box->max.x, narrow.max.x) << part;
        }
        EXPECT_GT(view->area("add")->min.y, view->area("picked 0")->max.y);

        view->clear();
        EXPECT_FALSE(view->area("add"));
        view->follow();
    }

    TEST_F(OperationsViewTest, RegionsFoundInJoinedSamplesSayWhereTheyWereJoinedFrom)
    {
        auto registry = std::make_shared<Yantra::OperationRegistry>();
        registry->add<Yantra::GroupFeatureExtractor>();
        view->clear();
        view = std::make_shared<OperationsView>(*surface, registry);
        view->build({ .min = { -0.98F, -0.98F }, .max = { 0.98F, 0.98F } });
        step();
        ASSERT_TRUE(view->add("FeatureExtractor"));

        Samples samples(8000, 0.0);
        for (const auto& [first, end] : { std::pair<size_t, size_t> { 1200, 1700 }, { 5300, 5800 } }) {
            for (size_t i = first; i < end; ++i) {
                samples[i] = 0.5 * std::sin(static_cast<double>(i) * 0.1);
            }
        }
        auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
        stream->write_frames(std::vector<std::span<const double>> { samples }, 0);
        Kakshya::RegionGroup group("marks");
        group.add_region(Kakshya::Region::audio_span(1000, 1999, 0, 0));
        group.add_region(Kakshya::Region::audio_span(5000, 5999, 0, 0));

        const std::shared_ptr<Kakshya::SignalSourceContainer> container = stream;
        const auto answer = view->run(std::any(Yantra::RegionGroupIO { group, container }));
        const auto* found = std::any_cast<Yantra::RegionGroupIO>(&answer);
        ASSERT_NE(found, nullptr);
        const auto* joined = found->facets.get(Yantra::Common::joined_from());
        ASSERT_NE(joined, nullptr) << "the regions were found in the marks' samples joined";
        EXPECT_EQ(*joined, (std::vector<std::pair<size_t, size_t>> { { 1000, 2000 }, { 5000, 6000 } }));

        ASSERT_FALSE(found->data.regions.empty());
        std::vector<std::pair<size_t, size_t>> inside;
        for (const auto& region : found->data.regions) {
            inside.emplace_back(region.start_coordinates[0], region.end_coordinates[0] + 1);
        }
        const auto placed = Kinesis::Discrete::unjoin_intervals(inside, *joined);
        bool first_heard = false;
        bool second_heard = false;
        for (const auto& [first, end] : placed) {
            EXPECT_TRUE((first >= 1000 && end <= 2000) || (first >= 5000 && end <= 6000)) << first << " to " << end;
            first_heard = first_heard || (first <= 1450 && 1450 < end);
            second_heard = second_heard || (first <= 5550 && 5550 < end);
        }
        EXPECT_TRUE(first_heard);
        EXPECT_TRUE(second_heard);
    }

    TEST_F(OperationsViewTest, RegionsFoundInAWholeStreamCarryNoJoin)
    {
        auto registry = std::make_shared<Yantra::OperationRegistry>();
        registry->add<Yantra::GroupFeatureExtractor>();
        view->clear();
        view = std::make_shared<OperationsView>(*surface, registry);
        view->build({ .min = { -0.98F, -0.98F }, .max = { 0.98F, 0.98F } });
        step();
        ASSERT_TRUE(view->add("FeatureExtractor"));

        Samples samples(4000, 0.0);
        for (size_t i = 1000; i < 2000; ++i) {
            samples[i] = 0.5 * std::sin(static_cast<double>(i) * 0.1);
        }
        auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
        stream->write_frames(std::vector<std::span<const double>> { samples }, 0);
        const std::shared_ptr<Kakshya::SignalSourceContainer> container = stream;

        const auto answer = view->run(std::any(Yantra::ContainerIO { container, container }));
        const auto* found = std::any_cast<Yantra::RegionGroupIO>(&answer);
        ASSERT_NE(found, nullptr);
        EXPECT_EQ(found->facets.get(Yantra::Common::joined_from()), nullptr);
        ASSERT_FALSE(found->data.regions.empty());
        EXPECT_LE(found->data.regions.front().start_coordinates[0], 1000U);
    }

    namespace {

        /** A lane of @p samples in a stream of its own, with a grain over each span. */
        std::pair<std::shared_ptr<Kakshya::SignalSourceContainer>, std::vector<Kakshya::RegionSegment>> grains_over(
            const Samples& samples, const std::vector<std::pair<uint64_t, uint64_t>>& spans)
        {
            auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
            stream->write_frames(std::vector<std::span<const double>> { samples }, 0);
            std::vector<Kakshya::RegionSegment> grains;
            for (const auto& [first, end] : spans) {
                grains.emplace_back(Kakshya::Region::audio_span(0, samples.size() - 1, 0, 0),
                    std::vector<uint64_t> { first, 0 }, std::vector<uint64_t> { end - first, 0 });
            }
            return { stream, std::move(grains) };
        }

    }

    TEST_F(OperationsViewTest, SegmentsCutFromAStreamKeepItAndAreShownAsSegments)
    {
        auto registry = std::make_shared<Yantra::OperationRegistry>();
        registry->add<Yantra::ContainerSegmentFeatureExtractor>();
        view->clear();
        view = std::make_shared<OperationsView>(*surface, registry);
        view->build({ .min = { -0.98F, -0.98F }, .max = { 0.98F, 0.98F } });
        step();
        ASSERT_TRUE(view->add("FeatureExtractor"));

        Samples samples(4000, 0.0);
        for (size_t i = 1000; i < 2000; ++i) {
            samples[i] = 0.5 * std::sin(static_cast<double>(i) * 0.1);
        }
        auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
        stream->write_frames(std::vector<std::span<const double>> { samples }, 0);
        const std::shared_ptr<Kakshya::SignalSourceContainer> container = stream;

        const auto answer = view->run(std::any(Yantra::ContainerIO { container, container }));

        const auto* found = std::any_cast<Yantra::SegmentIO>(&answer);
        ASSERT_NE(found, nullptr) << view->problem();
        EXPECT_EQ(found->get_container(), container);
        ASSERT_FALSE(found->data.empty());
        for (const auto& segment : found->data) {
            EXPECT_TRUE(segment.lies_inside());
        }
        const auto results = view->results(0);
        EXPECT_NE(std::ranges::find(results.values, std::string("segments"), &Accessor::name), results.values.end());
    }

    TEST_F(OperationsViewTest, AClassWithNoFormForSegmentsReadsTheSamplesTheyCoverJoined)
    {
        ASSERT_TRUE(view->add("MathematicalTransformer"));
        set_math("MathematicalTransformer", MathematicalOperation::GAIN, 2.0);
        const Samples samples = ramp_samples(1000);
        auto [container, grains] = grains_over(samples, { { 100, 300 }, { 500, 600 } });

        const auto heard = channels_of(view->run(std::any(Yantra::SegmentIO { grains, container })));

        ASSERT_EQ(heard.size(), 300U);
        EXPECT_NEAR(heard[0], 2.0 * samples[100], 1e-9);
        EXPECT_NEAR(heard[199], 2.0 * samples[299], 1e-9);
        EXPECT_NEAR(heard[200], 2.0 * samples[500], 1e-9);
        EXPECT_NEAR(heard[299], 2.0 * samples[599], 1e-9);
    }

    TEST_F(OperationsViewTest, AClassWithAFormForRegionsOnlyIsGivenTheSpansSegmentsCover)
    {
        ASSERT_TRUE(view->add("RegionKeySorter"));
        auto [container, grains] = grains_over(ramp_samples(1000), { { 100, 300 }, { 500, 600 } });

        const auto answer = view->run(std::any(Yantra::SegmentIO { grains, container }));

        const auto* sorted = std::any_cast<Yantra::RegionGroupIO>(&answer);
        ASSERT_NE(sorted, nullptr) << view->problem();
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        for (const auto& region : sorted->data.regions) {
            spans.emplace_back(region.start_coordinates[0], region.end_coordinates[0] + 1);
        }
        std::ranges::sort(spans);
        EXPECT_EQ(spans, (std::vector<std::pair<uint64_t, uint64_t>> { { 100, 300 }, { 500, 600 } }));
    }

    TEST_F(OperationsViewTest, EmptySegmentsAreNotTakenAsSamples)
    {
        ASSERT_TRUE(view->add("MathematicalTransformer"));
        auto [container, grains] = grains_over(ramp_samples(1000), {});

        EXPECT_THROW(static_cast<void>(view->run(std::any(Yantra::SegmentIO { grains, container }))), std::runtime_error);
    }

    TEST_F(OperationsViewTest, PointingAtAnOfferSaysWhatItTakesAndGivesAndLeavingItSaysNothing)
    {
        const auto offered = view->offered();
        const auto found = std::ranges::find(offered, "EnergyAnalyzer");
        ASSERT_NE(found, offered.end());
        const auto part = "offer " + std::to_string(found - offered.begin());

        click("add");
        if (!view->area(part)) {
            reveal("category Analyzer");
            click("category Analyzer");
        }
        reveal(part);
        const auto offer = view->area(part);
        ASSERT_TRUE(offer);

        const auto says = [this] {
            std::vector<std::string> out;
            for (const auto& one : surface->layer().elements()) {
                if (one.text_slice && one.text_slice->run().text().starts_with("EnergyAnalyzer takes")) {
                    out.push_back(one.text_slice->run().text());
                }
            }
            return out;
        };
        EXPECT_TRUE(says().empty());

        const auto at = pixel(offer->center());
        surface->ctx().feed_move(at.first, at.second);
        step();
        EXPECT_EQ(says().size(), 1U) << "the offer says what it takes, and what it gives follows in the lines beneath";

        const auto away = pixel({ -0.99F, 0.99F });
        surface->ctx().feed_move(away.first, away.second);
        step();
        EXPECT_TRUE(says().empty());
    }

    TEST_F(OperationsViewTest, ATransformerThatTakesAGroupAndAnswersChannelsIsInTheMatrix)
    {
        auto registry = Yantra::make_default_registry();
        registry.add<Yantra::Granular::ScatterTransformer>();
        auto own = std::make_shared<OperationsView>(*surface, std::make_shared<const Yantra::OperationRegistry>(std::move(registry)));

        ASSERT_TRUE(own->add("ScatterTransformer"));
        ASSERT_EQ(own->picked().size(), 1U);
        EXPECT_EQ(own->matrix()->list_operations().size(), 1U) << "a group in and channels out is joined, not left out";
        EXPECT_EQ(own->matrix()->list_operations().front(), own->picked().front());
    }

    TEST_F(OperationsViewTest, TheHookIsCalledOnTheConfigsAndTheResultsBeforeTheyAreShownAndWhatItAddsIsKept)
    {
        int explained = 0;
        auto own = std::make_shared<OperationsView>(*surface, nullptr, std::vector<Yantra::Common::ConfigAction> {},
            [&explained](AccessorTree& tree) {
                ++explained;
                NoteSupport::note_all(tree);
            });
        ASSERT_TRUE(own->add("EnergyAnalyzer"));

        const auto configs = own->controls(0);
        EXPECT_GE(explained, 1);
        const auto* value = NoteSupport::first_value(configs);
        ASSERT_NE(value, nullptr);
        const auto* note = value->facets.get<Yantra::Common::ConfigNote>();
        ASSERT_NE(note, nullptr);
        EXPECT_EQ(note->text, "said");

        const int before = explained;
        static_cast<void>(own->results(0));
        EXPECT_EQ(explained, before + 1) << "what a step gave is explained as it is asked for";

        const int after = explained;
        static_cast<void>(own->controls(7));
        EXPECT_EQ(explained, after + 1) << "even a place with nothing in it, which stays empty";
        EXPECT_TRUE(own->controls(7).values.empty());
    }

    TEST_F(OperationsViewTest, WithNoHookNothingIsAddedToWhatIsShown)
    {
        ASSERT_TRUE(view->add("EnergyAnalyzer"));
        const auto configs = view->controls(0);
        const auto* value = NoteSupport::first_value(configs);
        ASSERT_NE(value, nullptr);
        EXPECT_EQ(value->facets.get<Yantra::Common::ConfigNote>(), nullptr) << value->name;
    }

} // namespace
} // namespace MayaFlux::Test
