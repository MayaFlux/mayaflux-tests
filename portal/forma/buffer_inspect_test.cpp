#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Buffers/Managers/QuickProcess.hpp"
#include "MayaFlux/Buffers/Node/NodeBuffer.hpp"
#include "MayaFlux/Buffers/Recursive/BlockFeedbackProcessor.hpp"
#include "MayaFlux/Buffers/Recursive/FeedbackBuffer.hpp"
#include "MayaFlux/Buffers/Root/RootAudioBuffer.hpp"
#include "MayaFlux/Nodes/Generators/Sine.hpp"
#include "MayaFlux/Portal/Forma/Inspect/BufferInspect.hpp"
#include "MayaFlux/Portal/Forma/Internal/TextSlice.hpp"
#include "MayaFlux/Portal/Text/TextRun.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
using namespace Buffers;

namespace {

    constexpr auto k_audio = ProcessingToken::AUDIO_BACKEND;

    using Names = std::vector<std::string>;

    /** The boxes from the first to the last, as the wires lead. */
    Names path(const Forma::Diagram& diagram)
    {
        Names out;
        for (const auto& box : diagram.boxes)
            out.push_back(box.name);
        EXPECT_EQ(diagram.wires.size() + 1, diagram.boxes.size());
        for (size_t i = 0; i < diagram.wires.size(); ++i)
            EXPECT_EQ(diagram.wires[i], (Forma::Diagram::Wire { .from = i, .to = i + 1, .name = {} }));
        return out;
    }

    struct Sounding {
        std::shared_ptr<BufferManager> manager = std::make_shared<BufferManager>(1);
        std::shared_ptr<NodeBuffer> buffer = std::make_shared<NodeBuffer>(0, 512, std::make_shared<Nodes::Generator::Sine>(220.F));

        Sounding() { manager->add_buffer(buffer, k_audio, 0); }
    };

}

TEST(BufferTreeTest, TheDefaultProcessorAndTheChainAreInTheOrderTheyRun)
{
    Sounding on;
    EXPECT_EQ(path(Forma::buffer_diagram(on.buffer)), (Names { "NodeSourceProcessor", "NodeBuffer" }));

    std::string ran;
    const auto step = [&ran](char name) {
        return std::make_shared<QuickProcess<AudioProcessingFunction>>([&ran, name](const std::shared_ptr<AudioBuffer>&) { ran += name; });
    };
    const auto chain = on.buffer->get_processing_chain();
    const auto last = step('d');
    const auto post = step('c');
    const auto listed = step('b');
    const auto first = step('a');
    chain->add_final_processor(last, on.buffer);
    chain->add_postprocessor(post, on.buffer);
    on.manager->add_processor(listed, on.buffer);
    chain->add_preprocessor(first, on.buffer);
    on.manager->process_token(k_audio, 1);
    EXPECT_EQ(ran, "abcd");

    const auto diagram = Forma::buffer_diagram(on.buffer);
    EXPECT_EQ(path(diagram), (Names { "NodeSourceProcessor", "QuickProcess", "QuickProcess", "QuickProcess", "QuickProcess", "NodeBuffer" }));
    const std::vector<const void*> order { first.get(), listed.get(), post.get(), last.get() };
    for (size_t i = 0; i < order.size(); ++i)
        EXPECT_EQ(diagram.boxes[i + 1].of, order[i]);
    EXPECT_TRUE(Forma::buffer_diagram(nullptr).boxes.empty());
}

TEST(BufferTreeTest, AChannelRunsNoPreAndNoPostProcessor)
{
    const auto manager = std::make_shared<BufferManager>(1);
    const auto root = manager->get_root_audio_buffer(k_audio, 0);
    const auto chain = root->get_processing_chain();
    ASSERT_NE(chain, nullptr);
    const size_t before = Forma::buffer_diagram(root).boxes.size();
    bool ran = false;
    chain->add_preprocessor(std::make_shared<QuickProcess<AudioProcessingFunction>>([&ran](const std::shared_ptr<AudioBuffer>&) { ran = true; }), root);
    manager->process_token(k_audio, 1);
    EXPECT_FALSE(ran);
    EXPECT_EQ(Forma::buffer_diagram(root).boxes.size(), before);
}

TEST(BufferTreeTest, TheBlockIsWhatTheBufferHoldsAndTheBufferIsNotKept)
{
    Sounding on;
    const auto tree = Forma::buffer_tree(on.buffer);
    EXPECT_EQ(tree.name, "NodeBuffer");
    on.manager->process_token(k_audio, 1);
    const auto* block = tree.values.front().as<std::vector<double>>();
    ASSERT_NE(block, nullptr);
    EXPECT_NE(tree.values.front().facets.get<Forma::Live>(), nullptr);
    EXPECT_EQ(block->read(), std::optional(on.buffer->get_data()));
    EXPECT_GT(std::ranges::max(*block->read()), 0.0);

    const std::weak_ptr<NodeBuffer> gone = on.buffer;
    on.manager->remove_buffer(on.buffer, k_audio, 0);
    on.buffer.reset();
    EXPECT_TRUE(gone.expired());
    EXPECT_FALSE(block->read());
    EXPECT_TRUE(Forma::buffer_tree(nullptr).values.empty());
}

class FormaBufferInspectTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        window = std::make_shared<ScriptedWindow>(900U, 1400U);
        surface.emplace(make_surface("buffer_inspect"));
    }

    void TearDown() override
    {
        surface.reset();
        FormaRigTest::TearDown();
    }

    size_t said(std::string_view text) const
    {
        return static_cast<size_t>(std::ranges::count_if(surface->layer().elements(), [text](const Forma::Element& one) {
            return one.visible && one.text_slice && one.text_slice->run().text() == text;
        }));
    }

    std::optional<Forma::Surface> surface;
};

MAYAFLUX_TEST_WITH(TEST_F, FormaBufferInspectTest, EveryTypeIsReadInFullAndAProcessorAddedLaterAppears, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    Sounding on;
    on.manager->add_processor(std::make_shared<FeedbackProcessor>(0.5F, 64), on.buffer);
    const auto view = Forma::present(Forma::buffer_tree(on.buffer), *surface, Forma::inspect_options());
    on.manager->process_token(k_audio, 1);
    frames.tick(2);
    EXPECT_EQ(said("NodeSourceProcessor"), 1U);
    EXPECT_EQ(said("FeedbackProcessor"), 1U);
    EXPECT_EQ(said("NodeBuffer"), 2U) << "the header and its box";

    on.manager->add_processor(std::make_shared<BlockFeedbackProcessor>([](std::span<double>, std::span<const double>, std::span<double>) { return 0.0; }), on.buffer);
    frames.tick(35);
    EXPECT_EQ(said("BlockFeedbackProcessor"), 1U);
    EXPECT_EQ(said("NodeSourceProcessor"), 1U);
    view->close();
}

}
