#include "../../kakshya/video_test_support.hpp"
#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/Textures/TextureArrayBuffer.hpp"
#include "MayaFlux/Kakshya/Source/DynamicVideoStream.hpp"
#include "MayaFlux/Kakshya/Source/StreamSlice.hpp"
#include "MayaFlux/Kriya/BufferPipeline.hpp"
#include "MayaFlux/Kriya/Chimera.hpp"
#include "MayaFlux/Kriya/Earshot.hpp"
#include "MayaFlux/Portal/Forma/Inspect/ChimeraInspect.hpp"
#include "MayaFlux/Portal/Forma/Inspect/EarshotInspect.hpp"
#include "MayaFlux/Portal/Forma/Inspect/RoutineInspect.hpp"
#include "MayaFlux/Vruta/ChronUtils.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

namespace {

    using Buffers::TextureArrayBuffer;
    using Kakshya::DynamicVideoStream;
    using Kakshya::ImageData;
    using Kriya::Chimera;
    using Kriya::ChimeraBuilder;
    using Kriya::Earshot;

    using Names = std::vector<std::string>;
    using Joins = std::vector<std::pair<std::string, std::string>>;
    using HeardInput = Yantra::Datum<std::vector<Kakshya::DataVariant>>;

    std::string layers_text(const AccessorTree& tree, std::string_view name)
    {
        const auto found = std::ranges::find(tree.values, name, &Accessor::name);
        return found == tree.values.end() ? "(absent)" : found->text();
    }

    const AccessorTree& layers_below(const AccessorTree& tree, std::string_view name)
    {
        static const AccessorTree none { .name = "(absent)" };
        const auto found = std::ranges::find(tree.trees, name, &AccessorTree::name);
        return found == tree.trees.end() ? none : *found;
    }

    Joins layers_joins(const Forma::Diagram& diagram)
    {
        Joins out;
        for (const auto& wire : diagram.wires)
            out.emplace_back(diagram.boxes[wire.from].name, diagram.boxes[wire.to].name);
        std::ranges::sort(out);
        return out;
    }

    /** The marked boxes of the first diagram in a tree. */
    Names layers_marks(const AccessorTree& tree)
    {
        Names out;
        for (const auto& value : tree.values) {
            const auto* drawn = value.as<Forma::Diagram>();
            const auto diagram = drawn ? drawn->read() : std::nullopt;
            if (!diagram)
                continue;
            for (const auto& box : diagram->boxes) {
                if (box.marked && box.marked())
                    out.push_back(box.name);
            }
        }
        return out;
    }

    ImageData still(uint64_t seed)
    {
        return *ImageData::from_bytes(VideoSupport::k_width, VideoSupport::k_height, 4, Kakshya::ImageFormat::RGBA8, VideoSupport::frame_bytes(seed));
    }

    class ChimeraTreeTest : public ::testing::Test {
    protected:
        void TearDown() override
        {
            if (pipeline)
                pipeline->end();
        }

        ChimeraBuilder builder(uint32_t layers)
        {
            array = std::make_shared<TextureArrayBuffer>(VideoSupport::rgba8_spec(layers), Portal::Graphics::FitMode::STRETCH);
            pipeline = Kriya::BufferPipeline::create(frames.scheduler, manager);
            return { array, pipeline };
        }

        [[nodiscard]] std::shared_ptr<DynamicVideoStream> make_ring(uint64_t written) const
        {
            auto ring = std::make_shared<DynamicVideoStream>(VideoSupport::rgba8_spec(64, rate));
            (void)VideoSupport::append_ramp(*ring, written);
            return ring;
        }

        AccessorTree tree_of_task()
        {
            return Forma::routine_tree(pipeline->routine());
        }

        double rate = static_cast<double>(Vruta::s_registered_frame_rate);
        FrameScheduler frames;
        std::shared_ptr<Buffers::BufferManager> manager = std::make_shared<Buffers::BufferManager>();
        std::shared_ptr<TextureArrayBuffer> array;
        std::shared_ptr<Kriya::BufferPipeline> pipeline;
    };

    /** Finishes only when told to. */
    struct Stepped {
        using input_type = HeardInput;

        bool submit(const input_type&)
        {
            busy = true;
            return true;
        }
        [[nodiscard]] bool ready() const { return !busy || finish_now; }
        std::optional<int> collect()
        {
            busy = false;
            finish_now = false;
            return 0;
        }

        bool busy {};
        bool finish_now {};
    };

    class EarshotTreeTest : public ::testing::Test {
    protected:
        void TearDown() override { earshot->stop(); }

        void start()
        {
            earshot->start();
            frames.tick();
            frames.scheduler->process_buffer_cycle_tasks();
        }

        void hear(int blocks = 1)
        {
            for (int i = 0; i < blocks; ++i) {
                frames.scheduler->process_buffer_cycle_tasks();
                frames.tick();
            }
        }

        FrameScheduler frames;
        std::shared_ptr<Buffers::BufferManager> manager = std::make_shared<Buffers::BufferManager>();
        std::shared_ptr<Buffers::AudioBuffer> source = std::make_shared<Buffers::AudioBuffer>(0);
        std::shared_ptr<Earshot> earshot = std::make_shared<Earshot>(manager, frames.scheduler, source);
    };

}

TEST_F(ChimeraTreeTest, ASourceOfSeveralLayersIsOneBoxAndEveryLayerGoesToTheBuffer)
{
    const auto ring = make_ring(20);
    const auto set = builder(3).layer().from(ring).layer().from(ring).lag(0.1).layer().from(still(1)).start();
    ASSERT_TRUE(set.state());
    EXPECT_EQ(layers_joins(Forma::chimera_diagram(*set.state())),
        (Joins {
            { "DynamicVideoStream", "layer 0" },
            { "DynamicVideoStream", "layer 1" },
            { "layer 0", "TextureArrayBuffer" },
            { "layer 1", "TextureArrayBuffer" },
            { "layer 2", "TextureArrayBuffer" },
            { "still", "layer 2" },
        }));
}

TEST_F(ChimeraTreeTest, ALayerWaitsForItsDelayThenShowsAndIsMarked)
{
    const auto set = builder(2).layer().from(make_ring(20)).layer().from(make_ring(20)).enters_after(10.0 / rate).start();
    const auto tree = tree_of_task();
    ASSERT_EQ(tree.name, "Chimera");
    frames.tick(5);
    EXPECT_EQ(layers_text(layers_below(tree, "layer 0"), "now"), "shows");
    EXPECT_EQ(layers_text(layers_below(tree, "layer 1"), "now"), "waits");
    EXPECT_EQ(layers_marks(tree), Names { "layer 0" });

    frames.tick(12);
    EXPECT_EQ(layers_text(layers_below(tree, "layer 1"), "now"), "shows");
    EXPECT_EQ(layers_marks(tree), (Names { "layer 0", "layer 1" }));

    pipeline->end();
    EXPECT_TRUE(layers_marks(tree).empty());
    EXPECT_EQ(layers_text(tree, "now"), "holds its last frames");
}

TEST_F(ChimeraTreeTest, ALayerPastWhatIsKeptSaysThatItHolds)
{
    const auto ring = make_ring(200);
    const auto set = builder(2).layer().from(ring).lag(150.0 / rate).layer().from(ring).lag(10.0 / rate).start();
    const auto tree = tree_of_task();
    frames.tick(4);
    EXPECT_EQ(layers_text(layers_below(tree, "layer 0"), "now"), "holds, its moment is not there");
    EXPECT_EQ(layers_text(layers_below(tree, "layer 1"), "now"), "shows");
    EXPECT_EQ(layers_text(layers_below(tree, "layer 1"), "reads"), std::format("{:.3g} s behind", 10.0 / rate));
    EXPECT_EQ(layers_text(layers_below(tree, "layer 1"), "frame"), "190.0 of 200");
}

TEST_F(ChimeraTreeTest, WhatTheProgramChangesIsFollowed)
{
    auto set = builder(1).layer().from(make_ring(20)).level(0.5).start();
    const auto tree = tree_of_task();
    frames.tick(3);
    const auto& layer = layers_below(tree, "layer 0");
    EXPECT_EQ(layers_text(layer, "level"), "0.5");
    EXPECT_EQ(layers_text(layer, "reads"), "speed 1");

    set.level(0, 0.25);
    set.speed(0, -2.0);
    EXPECT_EQ(layers_text(layer, "level"), "0.25");
    EXPECT_EQ(layers_text(layer, "reads"), "speed -2");
    set.set(0, still(3));
    EXPECT_EQ(layers_text(layer, "from"), "still");
    EXPECT_NO_THROW(set.level(99, 1.0));
}

TEST_F(ChimeraTreeTest, AnEmptySetHasNoState)
{
    EXPECT_FALSE(Chimera {}.state());
    EXPECT_TRUE(Forma::chimera_tree([] { return std::optional<Kriya::ChimeraState> {}; }).values.empty());
}

TEST_F(EarshotTreeTest, EveryCutGoesFromItsBuffersToItsRecordAndToAllThatIsGivenIt)
{
    const auto record = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
    record->enable_circular_buffer(48000);
    earshot->capture().with_window(1024, 0.5F);
    static_cast<void>(earshot->capture(1));
    earshot->record_to(record);
    earshot->hook(std::make_shared<Stepped>(), [](int) { }, 1);
    earshot->on_heard([](const auto&, const Kakshya::RegionGroup&) { });

    const auto state = earshot->state();
    EXPECT_FALSE(state.listening);
    EXPECT_EQ(layers_joins(Forma::earshot_diagram(state)),
        (Joins {
            { "AudioBuffer", "cut 0: CAPTURE, window 1024, overlap 0.5" },
            { "AudioBuffer", "cut 1: CAPTURE" },
            { "cut 0: CAPTURE, window 1024, overlap 0.5", "DynamicSoundStream" },
            { "cut 0: CAPTURE, window 1024, overlap 0.5", "function" },
            { "cut 1: CAPTURE", "Stepped" },
        }));
}

TEST_F(EarshotTreeTest, ASliceCutHearsItsOwnVoicesAndNotTheSource)
{
    auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
    const std::vector<double> samples(4096, 0.5);
    stream->write_frames(std::vector<std::span<const double>> { samples }, 0);
    earshot->capture(1, Kakshya::StreamSlice::from_stream(stream));

    const auto state = earshot->state();
    ASSERT_EQ(state.cuts->size(), 2U);
    EXPECT_FALSE((*state.cuts)[0].sliced);
    EXPECT_TRUE((*state.cuts)[1].sliced);
    EXPECT_EQ((*state.cuts)[0].buffers.front(), source);
    EXPECT_NE((*state.cuts)[1].buffers.front(), source);
}

TEST_F(EarshotTreeTest, ABusyConsumerIsMarkedAndSaysHowManyWaitAndWhatWasDropped)
{
    const auto consumer = std::make_shared<Stepped>();
    earshot->hook(consumer, [](int) { });
    const auto tree = Forma::earshot_tree([this] { return std::optional(earshot->state()); });
    EXPECT_EQ(layers_text(tree, "now"), "does not listen");
    start();
    EXPECT_EQ(layers_text(tree, "now"), "listens");
    const auto& hook = layers_below(tree, "Stepped");
    EXPECT_EQ(layers_text(hook, "now"), "is free");
    EXPECT_TRUE(layers_marks(tree).empty());

    hear(5);
    EXPECT_EQ(layers_text(hook, "now"), "runs");
    EXPECT_EQ(layers_marks(tree), Names { "Stepped" });
    const auto waiting = earshot->state().hooks.front().waiting;
    EXPECT_GT(waiting, 0U);
    EXPECT_EQ(layers_text(hook, "waiting"), std::format("{} of 8", waiting));

    hear(12);
    EXPECT_EQ(layers_text(hook, "waiting"), "8 of 8");
    EXPECT_GT(earshot->dropped(), 0U);
    EXPECT_EQ(layers_text(tree, "dropped"), std::format("{} deliveries, 0 samples", earshot->dropped()));
}

TEST_F(EarshotTreeTest, ASpanIsOpenWhileItsConditionHolds)
{
    bool loud = false;
    earshot->capture().until_condition([&loud] { return loud; });
    earshot->on_span([](std::span<const double>, uint64_t) { });
    const auto tree = Forma::earshot_tree([this] { return std::optional(earshot->state()); });
    start();
    hear(2);
    EXPECT_EQ(layers_text(tree, "span"), "none open");
    loud = true;
    hear(10);
    const double open = earshot->state().open_seconds;
    EXPECT_GT(open, 0.0);
    EXPECT_EQ(layers_text(tree, "span"), std::format("open for {:.2f} s", open));
    loud = false;
    hear(2);
    EXPECT_EQ(layers_text(tree, "span"), "none open");
}

TEST_F(EarshotTreeTest, TheSchedulerListsItBesideItsPipelineAndLetsItGo)
{
    earshot->hook(std::make_shared<Stepped>(), [](int) { });
    start();
    const auto tree = Forma::tasks_tree(frames.scheduler);
    Names names;
    for (const auto& one : tree.trees)
        names.push_back(one.name);
    std::ranges::sort(names);
    EXPECT_EQ(names, (Names { "BufferPipeline", "Earshot" }));
    EXPECT_EQ(layers_text(layers_below(tree, "Earshot"), "now"), "listens");

    earshot->stop();
    EXPECT_EQ(layers_text(layers_below(tree, "Earshot"), "now"), "does not listen");
    frames.tick(2);
    EXPECT_TRUE(tree.stale());
}

TEST_F(EarshotTreeTest, AHookAddedBeforeItStartsIsFollowed)
{
    const auto tree = Forma::earshot_tree([this] { return std::optional(earshot->state()); });
    EXPECT_FALSE(tree.stale());
    earshot->hook(std::make_shared<Stepped>(), [](int) { });
    ASSERT_TRUE(tree.stale());
    EXPECT_EQ(layers_below(tree.remake(), "Stepped").name, "Stepped");
}

}
