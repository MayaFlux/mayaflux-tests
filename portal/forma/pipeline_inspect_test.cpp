#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/Container/StreamSliceProcessor.hpp"
#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Kriya/SamplingPipeline.hpp"
#include "MayaFlux/Portal/Forma/Inspect/BufferInspect.hpp"
#include "MayaFlux/Portal/Forma/Inspect/PipelineInspect.hpp"
#include "MayaFlux/Portal/Forma/Inspect/RoutineInspect.hpp"
#include "MayaFlux/Portal/Forma/Internal/TextSlice.hpp"
#include "MayaFlux/Portal/Text/TextRun.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

namespace {

    using Buffers::AudioBuffer;
    using Kakshya::DataVariant;
    using Kakshya::DynamicSoundStream;
    using Kriya::BufferOperation;
    using Kriya::BufferPipeline;

    using Names = std::vector<std::string>;
    using Joins = std::vector<std::pair<std::string, std::string>>;

    std::string pipeline_text(const AccessorTree& tree, std::string_view name)
    {
        const auto found = std::ranges::find(tree.values, name, &Accessor::name);
        return found == tree.values.end() ? "(absent)" : found->text();
    }

    Joins pipeline_joins(const Forma::Diagram& diagram)
    {
        Joins out;
        for (const auto& wire : diagram.wires)
            out.emplace_back(diagram.boxes[wire.from].name, diagram.boxes[wire.to].name);
        std::ranges::sort(out);
        return out;
    }

    Names pipeline_marks(const Forma::Diagram& diagram)
    {
        Names out;
        for (const auto& box : diagram.boxes) {
            if (box.marked && box.marked())
                out.push_back(box.name);
        }
        return out;
    }

    BufferOperation passing()
    {
        return BufferOperation::transform([](DataVariant& data, uint32_t) { return data; });
    }

    class PipelineTreeTest : public ::testing::Test {
    protected:
        void TearDown() override
        {
            for (const auto& pipeline : pipelines)
                pipeline->end();
        }

        std::shared_ptr<BufferPipeline> make_pipeline()
        {
            return pipelines.emplace_back(BufferPipeline::create(scheduler, manager));
        }

        [[nodiscard]] std::shared_ptr<AudioBuffer> make_buffer() const { return std::make_shared<AudioBuffer>(0, block); }

        [[nodiscard]] std::shared_ptr<DynamicSoundStream> make_stream(size_t blocks) const
        {
            auto stream = std::make_shared<DynamicSoundStream>(48000, 1);
            const std::vector<double> samples(blocks * block, 0.5);
            stream->write_frames(std::vector<std::span<const double>> { samples }, 0);
            return stream;
        }

        void tick(int count = 1)
        {
            for (int i = 0; i < count; ++i) {
                scheduler->process_buffer_cycle_tasks();
                scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, block);
            }
        }

        uint32_t block = Buffers::s_preferred_buffer_size;
        std::shared_ptr<Vruta::TaskScheduler> scheduler = std::make_shared<Vruta::TaskScheduler>(48000);
        std::shared_ptr<Buffers::BufferManager> manager = std::make_shared<Buffers::BufferManager>();
        std::vector<std::shared_ptr<BufferPipeline>> pipelines;
    };

}

TEST_F(PipelineTreeTest, DataIsJoinedFromTheNearestOperationThatLeftSomeAndNotFromOneThatDidNot)
{
    const auto pipeline = make_pipeline();
    const auto source = make_buffer();
    const auto other = make_buffer();
    *pipeline
        >> BufferOperation::capture_from(source).for_cycles(4)
        >> BufferOperation::modify_buffer(other, [](const std::shared_ptr<AudioBuffer>&) { })
        >> BufferOperation::dispatch_to([](DataVariant&, uint32_t) { })
        >> passing()
        >> BufferOperation::route_to_container(make_stream(1));

    EXPECT_EQ(pipeline_joins(Forma::pipeline_diagram(pipeline)),
        (Joins {
            { "AudioBuffer", "CAPTURE, 4 blocks" },
            { "CAPTURE, 4 blocks", "DISPATCH" },
            { "CAPTURE, 4 blocks", "TRANSFORM" },
            { "MODIFY", "AudioBuffer" },
            { "ROUTE", "DynamicSoundStream" },
            { "TRANSFORM", "ROUTE" },
        }));
}

TEST_F(PipelineTreeTest, WhatTheDiagramJoinsIsWhatAnOperationIsReallyGiven)
{
    const auto pipeline = make_pipeline();
    const auto source = make_buffer();
    source->get_data().assign(block, 1.0);
    std::vector<double> first_given;
    std::vector<double> last_given;
    *pipeline
        >> BufferOperation::capture_from(source)
        >> BufferOperation::dispatch_to([&](DataVariant& data, uint32_t) { first_given = std::get<std::vector<double>>(data); })
        >> BufferOperation::transform([](DataVariant&, uint32_t) { return DataVariant(std::vector<double> { 7.0 }); })
        >> BufferOperation::dispatch_to([&](DataVariant& data, uint32_t) { last_given = std::get<std::vector<double>>(data); })
        >> BufferOperation::route_to_container(make_stream(1));

    const auto& operations = pipeline->operations();
    EXPECT_TRUE(operations[0].leaves_data());
    EXPECT_FALSE(operations[1].leaves_data());
    EXPECT_TRUE(operations[2].leaves_data());
    pipeline->execute_for_cycles(1);
    tick(4);
    EXPECT_EQ(first_given.size(), block) << "from the capture";
    EXPECT_EQ(last_given, std::vector<double> { 7.0 }) << "from the transform, past the first dispatch";
}

TEST_F(PipelineTreeTest, AHandlerOfTheCycleAloneIsGivenNoData)
{
    const auto pipeline = make_pipeline();
    *pipeline >> BufferOperation::capture_from(make_buffer()) >> BufferOperation::dispatch_to([](uint32_t) { });
    EXPECT_FALSE(pipeline->operations()[1].takes_data());
    EXPECT_EQ(pipeline_joins(Forma::pipeline_diagram(pipeline)), (Joins { { "AudioBuffer", "CAPTURE" } }));
}

TEST_F(PipelineTreeTest, ABufferReadAndWrittenIsOneBox)
{
    const auto pipeline = make_pipeline();
    const auto buffer = make_buffer();
    *pipeline >> BufferOperation::capture_from(buffer) >> BufferOperation::route_to_buffer(buffer);

    const auto diagram = Forma::pipeline_diagram(pipeline);
    EXPECT_EQ(std::ranges::count(diagram.boxes, static_cast<const void*>(buffer.get()), &Forma::Diagram::Box::of), 1);
    EXPECT_EQ(pipeline_joins(diagram), (Joins { { "AudioBuffer", "CAPTURE" }, { "CAPTURE", "ROUTE" }, { "ROUTE", "AudioBuffer" } }));
    EXPECT_EQ(Forma::pipeline_tree(pipeline).trees.size(), 1U);
}

TEST_F(PipelineTreeTest, ACaptureSaysHowItIsSet)
{
    const auto named = [this](const Kriya::CaptureBuilder& capture) {
        const auto pipeline = make_pipeline();
        auto built = capture;
        *pipeline >> static_cast<BufferOperation>(built);
        return Forma::pipeline_diagram(pipeline).boxes.back().name;
    };
    EXPECT_EQ(named(BufferOperation::capture_from(make_buffer()).with_window(1024, 0.5F)), "CAPTURE, window 1024, overlap 0.5");
    EXPECT_EQ(named(BufferOperation::capture_from(make_buffer()).as_circular(4096)), "CAPTURE, the last 4096");
    EXPECT_EQ(named(BufferOperation::capture_from(make_buffer()).until_condition([] { return true; })), "CAPTURE, on a condition");
}

TEST_F(PipelineTreeTest, OnlyWhatRanInTheLastCycleIsMarkedAndNothingOnceItEnded)
{
    const auto pipeline = make_pipeline();
    auto seldom = passing();
    seldom.every_n_cycles(1000);
    *pipeline >> BufferOperation::capture_from(make_buffer()) >> std::move(seldom) >> BufferOperation::route_to_container(make_stream(1));
    const auto diagram = Forma::pipeline_diagram(pipeline);
    const auto tree = Forma::pipeline_tree(pipeline);
    EXPECT_TRUE(pipeline_marks(diagram).empty());
    EXPECT_EQ(pipeline_text(tree, "now"), "does not run");

    pipeline->execute_continuous();
    tick(5);
    EXPECT_EQ(pipeline_marks(diagram), (Names { "CAPTURE", "ROUTE" }));
    EXPECT_FALSE(pipeline->ran(1));
    EXPECT_FALSE(pipeline->ran(99));
    EXPECT_EQ(pipeline_text(tree, "now"), "runs");
    EXPECT_EQ(pipeline_text(tree, "strategy"), "PHASED");
    for (int i = 0; i < 6; ++i) {
        tick(1);
        EXPECT_EQ(pipeline_marks(diagram).size(), 2U) << "whenever it is looked at, " << i;
    }

    pipeline->end();
    EXPECT_TRUE(pipeline_marks(diagram).empty());
}

TEST_F(PipelineTreeTest, WhatAConditionHoldsBackIsJoinedToItAndIsMarkedOnlyWhileItIsOpen)
{
    const auto pipeline = make_pipeline();
    bool open = true;
    *pipeline
        >> BufferOperation::capture_from(make_buffer())
        >> BufferOperation::when([&open](uint32_t) { return open; })
        >> passing()
        >> BufferOperation::dispatch_to([](uint32_t) { });
    const auto diagram = Forma::pipeline_diagram(pipeline);
    EXPECT_EQ(pipeline_joins(diagram),
        (Joins { { "AudioBuffer", "CAPTURE" }, { "CAPTURE", "CONDITION" }, { "CONDITION", "DISPATCH" }, { "CONDITION", "TRANSFORM" } }));

    pipeline->execute_continuous();
    tick(4);
    EXPECT_EQ(pipeline_marks(diagram), (Names { "CAPTURE", "CONDITION", "TRANSFORM", "DISPATCH" }));
    open = false;
    tick(2);
    EXPECT_EQ(pipeline_marks(diagram), Names { "CAPTURE" });
}

TEST_F(PipelineTreeTest, ABranchIsATreeOfItsOwnAndAddingOneMakesTheTreeStale)
{
    const auto pipeline = make_pipeline();
    *pipeline >> BufferOperation::capture_from(make_buffer());
    const auto tree = Forma::pipeline_tree(pipeline);
    EXPECT_FALSE(tree.stale());

    pipeline->branch_if([](uint32_t) { return true; }, [](BufferPipeline& branch) { branch >> BufferOperation::dispatch_to([](uint32_t) { }); });
    ASSERT_TRUE(tree.stale());
    const auto again = tree.remake();
    ASSERT_EQ(again.trees.size(), 2U);
    EXPECT_EQ(again.trees.back().name, "branch");
    EXPECT_EQ(again.trees.back().key, pipeline->branches().front().get());
}

TEST_F(PipelineTreeTest, TheSchedulerListsAPipelineOnceHoweverOftenItBranches)
{
    const auto pipeline = make_pipeline();
    *pipeline >> BufferOperation::capture_from(make_buffer());
    pipeline->branch_if([](uint32_t) { return true; }, [](BufferPipeline& branch) { branch >> BufferOperation::dispatch_to([](uint32_t) { }); });
    pipeline->execute_continuous();
    tick(1);

    const auto tree = Forma::tasks_tree(scheduler);
    ASSERT_EQ(tree.trees.size(), 1U);
    EXPECT_EQ(tree.trees.front().name, "BufferPipeline");
    for (int i = 0; i < 8; ++i) {
        tick(1);
        EXPECT_FALSE(tree.stale()) << i;
    }
    pipeline->end();
    tick(1);
    EXPECT_TRUE(tree.stale());
}

TEST_F(PipelineTreeTest, ThePipelineIsNotKeptAlive)
{
    auto pipeline = BufferPipeline::create(scheduler, manager);
    *pipeline >> BufferOperation::capture_from(make_buffer());
    const auto tree = Forma::pipeline_tree(pipeline);
    const auto diagram = Forma::pipeline_diagram(pipeline);
    const std::weak_ptr<BufferPipeline> weak = pipeline;
    pipeline.reset();

    EXPECT_TRUE(weak.expired());
    EXPECT_EQ(pipeline_text(tree, "cycle"), "");
    EXPECT_FALSE(tree.stale());
    EXPECT_TRUE(pipeline_marks(diagram).empty());
    EXPECT_TRUE(Forma::pipeline_tree(nullptr).values.empty());
}

TEST_F(PipelineTreeTest, TheVoicesOfASamplerSayWhereTheyRead)
{
    const auto stream = make_stream(8);
    const auto sampler = std::make_shared<Kriya::SamplingPipeline>(stream, *manager, scheduler, 0, block);
    sampler->load(0, sampler->slice_from_range(block, 5 * block)).speed = 1.0;
    sampler->build();
    const auto tree = Forma::buffer_tree(sampler->get_buffer());
    const auto& voices = tree.trees.back();
    ASSERT_EQ(voices.name, "StreamSliceProcessor");
    ASSERT_EQ(voices.trees.size(), 1U);
    const auto& voice = voices.trees.front();
    EXPECT_EQ(pipeline_text(voice, "now"), "silent");
    EXPECT_EQ(voices.values.front().numbers(), (std::vector<std::vector<double>> { { 0.0 } }));

    sampler->play(0);
    tick(3);
    EXPECT_EQ(pipeline_text(voice, "now"), "sounds");
    EXPECT_EQ(pipeline_text(voice, "from"), std::to_string(block));
    EXPECT_EQ(pipeline_text(voice, "to"), std::to_string(5 * block));
    EXPECT_EQ(pipeline_text(voice, "at"), std::to_string(*sampler->position(0)));
    const double along = voices.values.front().numbers()->front().front();
    EXPECT_GT(along, 0.0);
    EXPECT_LT(along, 1.0);
    EXPECT_FALSE(tree.stale());

    sampler->slice(0).looping = true;
    EXPECT_EQ(pipeline_text(voice, "loops"), "yes");
    sampler->pipeline().end();
}

TEST_F(PipelineTreeTest, ASlotSkippedOverIsAVoiceWithNothingToSay)
{
    const auto sampler = std::make_shared<Kriya::SamplingPipeline>(make_stream(2), *manager, scheduler, 0, block);
    const auto tree = Forma::buffer_tree(sampler->get_buffer());
    sampler->load(2, sampler->slice_from_stream());
    ASSERT_TRUE(tree.stale());

    const auto again = tree.remake();
    const auto& voices = again.trees.back();
    ASSERT_EQ(voices.trees.size(), 3U);
    for (const auto& value : voices.trees.front().values)
        EXPECT_EQ(value.text(), "-") << value.name;
    EXPECT_EQ(pipeline_text(voices.trees.back(), "now"), "silent");
    EXPECT_EQ(voices.values.front().numbers()->front().size(), 3U);
}

class FormaPipelineInspectTest : public FormaRigTest { };

MAYAFLUX_TEST_WITH(TEST_F, FormaPipelineInspectTest, APipelineIsShownAndLetsGo, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    window = std::make_shared<ScriptedWindow>(1200U, 900U);
    auto surface = make_surface("pipeline_inspect");
    const size_t before = surface.layer().size();
    const auto said = [&surface](std::string_view text) {
        return std::ranges::count_if(surface.layer().elements(), [text](const Forma::Element& one) {
            return one.visible && one.text_slice && one.text_slice->run().text() == text;
        });
    };

    const auto pipeline = BufferPipeline::create(frames.scheduler, buffer_manager);
    *pipeline >> BufferOperation::capture_from(std::make_shared<AudioBuffer>(0, 512)) >> BufferOperation::dispatch_to([](DataVariant&, uint32_t) { });
    const auto view = Forma::present(Forma::pipeline_tree(pipeline), surface, Forma::inspect_options());
    frames.tick(2);
    EXPECT_EQ(said("CAPTURE"), 1);
    EXPECT_EQ(said("DISPATCH"), 1);
    EXPECT_EQ(said("now: does not run"), 1);

    pipeline->execute_frame_rate();
    frames.tick(6);
    EXPECT_EQ(said("now: runs"), 1);
    pipeline->end();

    view->close();
    frames.tick(2);
    EXPECT_EQ(surface.layer().size(), before);
}

}
