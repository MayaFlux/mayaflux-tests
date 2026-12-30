#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Buffers/Geometry/CompositeGeometryBuffer.hpp"
#include "MayaFlux/Buffers/Geometry/ComputeMeshBuffer.hpp"
#include "MayaFlux/Buffers/Geometry/GeometryBuffer.hpp"
#include "MayaFlux/Buffers/Managers/QuickProcess.hpp"
#include "MayaFlux/Buffers/Node/NodeBuffer.hpp"
#include "MayaFlux/Buffers/Input/InputAudioBuffer.hpp"
#include "MayaFlux/Buffers/Recursive/BlockFeedbackProcessor.hpp"
#include "MayaFlux/Buffers/Recursive/FeedbackBuffer.hpp"
#include "MayaFlux/Buffers/Root/RootAudioBuffer.hpp"
#include "MayaFlux/Buffers/Staging/StagingUtils.hpp"
#include "MayaFlux/Kakshya/NDData/VertexFormats.hpp"
#include "MayaFlux/Nodes/Generators/Sine.hpp"
#include "MayaFlux/Nodes/Graphics/PointCollectionNode.hpp"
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
    EXPECT_TRUE(Forma::buffer_diagram(std::shared_ptr<VKBuffer> {}).boxes.empty());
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

TEST(BufferTreeTest, AChannelHasWhatItsManagerRunsOnItAndNotWhatItsOwnChainOnlyLists)
{
    const auto manager = std::make_shared<BufferManager>(2);
    const auto root = manager->get_root_audio_buffer(k_audio, 1);
    std::string ran;
    const auto step = [&ran](char name) {
        return std::make_shared<QuickProcess<AudioProcessingFunction>>([&ran, name](const std::shared_ptr<AudioBuffer>&) { ran += name; });
    };
    const auto on_channel = step('a');
    const auto on_all = step('b');
    const auto listed = step('x');
    manager->get_global_processing_chain()->add_processor(on_all, root);
    manager->add_processor(on_channel, k_audio, 1);
    root->get_processing_chain()->add_processor(listed, root);
    manager->process_token(k_audio, 1);
    EXPECT_EQ(ran, "ab");

    const auto diagram = Forma::buffer_diagram(root, manager);
    std::vector<const void*> order;
    for (const auto& box : diagram.boxes)
        order.push_back(box.of);
    const std::vector<const void*> expected { root->get_default_processor().get(), on_channel.get(), on_all.get(),
        root->get_processing_chain()->get_final_processor(root).get(), root.get() };
    EXPECT_EQ(order, expected);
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
    EXPECT_TRUE(Forma::buffer_tree(std::shared_ptr<AudioBuffer> {}).values.empty());
}

namespace {

    /** Every wire that ends at @p to: where it comes from and what it says. */
    std::vector<std::pair<const void*, std::string>> into(const Forma::Diagram& diagram, const void* to)
    {
        std::vector<std::pair<const void*, std::string>> out;
        for (const auto& wire : diagram.wires) {
            if (diagram.boxes[wire.to].of == to)
                out.emplace_back(diagram.boxes[wire.from].of, wire.name);
        }
        return out;
    }

    using Into = std::vector<std::pair<const void*, std::string>>;

}

TEST(BufferManagerTreeTest, BuffersLeadToTheirChannelsAndToThoseTheyAreSuppliedTo)
{
    const auto manager = std::make_shared<BufferManager>(2);
    const auto left = manager->get_root_audio_buffer(k_audio, 0);
    const auto right = manager->get_root_audio_buffer(k_audio, 1);
    EXPECT_TRUE(Forma::buffers_diagram(manager).boxes.empty()) << "a channel with nothing on it is not drawn";

    const auto node = std::make_shared<Nodes::Generator::Sine>(220.F);
    const auto sent = std::make_shared<NodeBuffer>(0, 512, node);
    const auto kept = std::make_shared<NodeBuffer>(1, 512, node);
    manager->add_buffer(sent, k_audio, 0);
    manager->add_buffer(kept, k_audio, 1);
    kept->force_internal_usage(true);
    ASSERT_TRUE(manager->supply_buffer_to(sent, k_audio, 1));

    const auto diagram = Forma::buffers_diagram(manager);
    EXPECT_EQ(into(diagram, left.get()), (Into { { sent.get(), "" } }));
    EXPECT_EQ(into(diagram, right.get()), (Into { { kept.get(), "not sent" }, { sent.get(), "" } }));
    EXPECT_EQ(into(diagram, sent.get()), (Into { { node.get(), "" } }));
    EXPECT_EQ(into(diagram, kept.get()), (Into { { node.get(), "" } }));
    EXPECT_EQ(diagram.boxes.size(), 5U) << "the node they share is one box";
    EXPECT_TRUE(Forma::buffers_diagram(nullptr).boxes.empty());
}

TEST(BufferManagerTreeTest, TheTreeFollowsWhatIsAddedSuppliedAndRemovedAndKeepsNothing)
{
    auto manager = std::make_shared<BufferManager>(2);
    auto tree = Forma::buffers_tree(manager);
    const auto remade = [&tree] {
        const bool stale = tree.stale();
        tree = tree.remake();
        return stale && !tree.stale();
    };
    EXPECT_FALSE(tree.stale());

    auto buffer = std::make_shared<NodeBuffer>(0, 512, std::make_shared<Nodes::Generator::Sine>(220.F));
    manager->add_buffer(buffer, k_audio, 0);
    EXPECT_TRUE(remade());
    const auto* left = tree.subtree(manager->get_root_audio_buffer(k_audio, 0).get());
    const auto* right = tree.subtree(manager->get_root_audio_buffer(k_audio, 1).get());
    ASSERT_NE(left, nullptr);
    ASSERT_NE(right, nullptr);
    EXPECT_EQ(left->trees.size(), 1U);
    EXPECT_TRUE(right->trees.empty());

    ASSERT_TRUE(manager->supply_buffer_to(buffer, k_audio, 1));
    EXPECT_TRUE(remade());
    right = tree.subtree(manager->get_root_audio_buffer(k_audio, 1).get());
    ASSERT_EQ(right->trees.size(), 1U);
    EXPECT_EQ(right->trees.front().key, buffer.get());

    manager->remove_supplied_buffer(buffer, k_audio, 1);
    manager->remove_buffer(buffer, k_audio, 0);
    EXPECT_TRUE(remade());
    EXPECT_EQ(tree.subtree(buffer.get()), nullptr);

    const std::weak_ptr<NodeBuffer> gone = buffer;
    buffer.reset();
    EXPECT_TRUE(gone.expired());
    const std::weak_ptr<BufferManager> closed = manager;
    manager.reset();
    EXPECT_TRUE(closed.expired());
    EXPECT_FALSE(tree.stale());
    EXPECT_TRUE(tree.remake().trees.empty());
}

TEST(BufferManagerTreeTest, EachInputCanBeOpened)
{
    const auto manager = std::make_shared<BufferManager>(1, 2);
    auto tree = Forma::buffers_tree(manager);
    for (uint32_t channel = 0; channel < 2; ++channel) {
        const auto* input = tree.subtree(manager->get_input_buffer(channel).get());
        ASSERT_NE(input, nullptr);
        EXPECT_EQ(input->actions.size(), 1U);
    }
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

namespace {

    constexpr auto k_graphics = ProcessingToken::GRAPHICS_BACKEND;
    using Kakshya::Vertex;
    using Kakshya::VertexLayout;

    template <typename T>
    AccessorTree* tree_of(AccessorTree& tree)
    {
        const auto found = std::ranges::find(tree.trees, Reflect::short_type_name<T>(), &AccessorTree::name);
        return found == tree.trees.end() ? nullptr : &*found;
    }

    /** Refresh until a copy begun by one read was taken by another. */
    void arrive(const AccessorTree& tree)
    {
        for (int i = 0; i < 12; ++i) {
            tree.refresh();
            await_dispatches();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        tree.refresh();
    }

    std::optional<glm::vec3> position(const AccessorTree& record)
    {
        const auto found = std::ranges::find(record.values, FacetMember<&Vertex::position>::id(), &Accessor::key);
        return found == record.values.end() ? std::nullopt : found->as<glm::vec3>()->read();
    }

}

MAYAFLUX_TEST_WITH(TEST_F, FormaBufferInspectTest, ABufferOfPointsLeadsFromItsNodeToItsWindowAndLeavesTheVerticesToTheNode, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    const auto points = std::make_shared<Nodes::GpuSync::PointCollectionNode>(3);
    const auto buffer = std::make_shared<GeometryBuffer>(points);
    buffer_manager->add_buffer(buffer, k_graphics);
    buffer->setup_rendering({ .target_window = window });

    const auto diagram = Forma::buffer_diagram(std::static_pointer_cast<VKBuffer>(buffer));
    ASSERT_GE(diagram.boxes.size(), 4U);
    EXPECT_EQ(diagram.boxes.front().of, points.get());
    EXPECT_EQ(diagram.boxes[1].of, buffer->get_default_processor().get());
    const auto at = [&diagram](const void* of) {
        return static_cast<size_t>(std::ranges::find(diagram.boxes, of, &Forma::Diagram::Box::of) - diagram.boxes.begin());
    };
    const size_t render = at(buffer->get_render_processor().get());
    ASSERT_LT(render, diagram.boxes.size());
    EXPECT_TRUE(std::ranges::contains(diagram.wires, Forma::Diagram::Wire { .from = render, .to = at(buffer.get()), .name = {} }));
    ASSERT_LT(at(window.get()), diagram.boxes.size()) << "nothing was drawn yet";
    EXPECT_TRUE(std::ranges::contains(diagram.wires, Forma::Diagram::Wire { .from = render, .to = at(window.get()), .name = {} }));

    auto tree = Forma::buffer_tree(std::static_pointer_cast<VKBuffer>(buffer));
    EXPECT_EQ(tree_of<Vertex>(tree), nullptr);
    EXPECT_NE(tree.subtree(points.get()), nullptr);
    EXPECT_FALSE(tree.stale());
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBufferInspectTest, VerticesNobodyElseHasAreReadFromTheDeviceAndFollowIt, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    constexpr size_t count = 1000;
    const auto buffer = std::make_shared<VKBuffer>(2 * count * sizeof(Vertex), VKBuffer::Usage::VERTEX);
    buffer_manager->add_buffer(buffer, k_graphics);
    auto tree = Forma::buffer_tree(buffer);
    EXPECT_EQ(tree_of<Vertex>(tree), nullptr) << "it has no layout yet";

    std::vector<Vertex> vertices(count);
    for (size_t i = 0; i < count; ++i)
        vertices[i].position = { static_cast<float>(i), 0.F, 0.F };
    upload_to_gpu(vertices, buffer);
    auto layout = VertexLayout::for_points();
    layout.vertex_count = count;
    buffer->set_vertex_layout(layout);
    ASSERT_TRUE(tree.stale());
    tree = tree.remake();

    auto* shown = tree_of<Vertex>(tree);
    ASSERT_NE(shown, nullptr);
    ASSERT_EQ(shown->trees.size(), 256U);
    EXPECT_EQ(tree.find(FacetMember<&VertexLayout::vertex_count>::id())->text(), "1000") << "and not what there is room for";
    arrive(*shown);
    EXPECT_EQ(position(shown->trees[9]), glm::vec3(9.F, 0.F, 0.F));

    EXPECT_TRUE(shown->values.front().parse("700"));
    arrive(*shown);
    EXPECT_EQ(position(shown->trees[9]), glm::vec3(709.F, 0.F, 0.F));

    vertices[709].position.y = 5.F;
    upload_to_gpu(vertices, buffer);
    arrive(*shown);
    EXPECT_EQ(position(shown->trees[9]), glm::vec3(709.F, 5.F, 0.F));
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBufferInspectTest, ARecordLongerThanAVertexIsCutToItAndAnotherLayoutHasNone, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    struct Longer {
        Vertex vertex;
        glm::vec2 more { 77.F };
    };
    std::vector<Longer> records(5);
    for (size_t i = 0; i < records.size(); ++i)
        records[i].vertex.position = { static_cast<float>(i), 1.F, 2.F };
    const auto buffer = std::make_shared<VKBuffer>(records.size() * sizeof(Longer), VKBuffer::Usage::VERTEX);
    buffer_manager->add_buffer(buffer, k_graphics);
    upload_to_gpu(records, buffer);
    auto layout = VertexLayout::for_meshes(sizeof(Longer));
    layout.vertex_count = static_cast<uint32_t>(records.size());
    buffer->set_vertex_layout(layout);

    auto tree = Forma::buffer_tree(buffer);
    auto* shown = tree_of<Vertex>(tree);
    ASSERT_NE(shown, nullptr);
    ASSERT_EQ(shown->trees.size(), 5U);
    arrive(*shown);
    EXPECT_EQ(position(shown->trees[4]), glm::vec3(4.F, 1.F, 2.F));

    layout.attributes[1].offset_in_vertex = 16;
    buffer->set_vertex_layout(layout);
    tree = Forma::buffer_tree(buffer);
    EXPECT_TRUE(tree_of<Vertex>(tree)->trees.empty());
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBufferInspectTest, HowABufferIsDrawnIsSaidAndFollowsItsConfigAndNoneOfItCanBeSet, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    using Portal::Graphics::RenderConfig;
    const auto buffer = std::make_shared<GeometryBuffer>(std::make_shared<Nodes::GpuSync::PointCollectionNode>(3));
    buffer_manager->add_buffer(buffer, k_graphics);
    auto tree = Forma::buffer_tree(std::static_pointer_cast<VKBuffer>(buffer));
    EXPECT_EQ(tree_of<RenderConfig>(tree), nullptr);

    buffer->setup_rendering({ .target_window = window });
    ASSERT_TRUE(tree.stale());
    tree = tree.remake();
    auto* config = tree_of<RenderConfig>(tree);
    ASSERT_NE(config, nullptr);
    const auto text = [config](const void* member) { return config->find(member)->text(); };
    EXPECT_EQ(text(FacetMember<&RenderConfig::vertex_shader>::id()), "point.vert.spv");
    EXPECT_EQ(text(FacetMember<&RenderConfig::fragment_shader>::id()), "point.frag.spv");
    EXPECT_EQ(text(FacetMember<&RenderConfig::draw_band>::id()), "not set");
    EXPECT_TRUE(std::ranges::none_of(config->values, &Accessor::writable));

    auto changed = buffer->get_render_config();
    changed.draw_priority = 7;
    changed.scissor = Kinesis::Scissor {};
    buffer->set_render_config(changed);
    tree.refresh();
    EXPECT_EQ(text(FacetMember<&RenderConfig::draw_priority>::id()), "7");
    EXPECT_EQ(text(FacetMember<&RenderConfig::scissor>::id()), "-1 -1 to 1 1");
    EXPECT_NE(tree.subtree(buffer->get_render_processor().get()), nullptr);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBufferInspectTest, ACompositeLeadsFromEveryNodeAndHasEachOfItsRenderProcessors, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    const auto buffer = std::make_shared<CompositeGeometryBuffer>();
    buffer_manager->add_buffer(buffer, k_graphics);
    auto tree = Forma::buffer_tree(std::static_pointer_cast<VKBuffer>(buffer));

    const auto points = std::make_shared<Nodes::GpuSync::PointCollectionNode>(3);
    const auto others = std::make_shared<Nodes::GpuSync::PointCollectionNode>(3);
    buffer->add_geometry("points", points, { .target_window = window });
    buffer->add_geometry("others", others, { .target_window = window });
    ASSERT_TRUE(tree.stale());
    tree = tree.remake();

    EXPECT_NE(tree.subtree(points.get()), nullptr);
    EXPECT_NE(tree.subtree(others.get()), nullptr);
    ASSERT_EQ(buffer->get_render_processors().size(), 2U);
    for (const auto& render : buffer->get_render_processors())
        EXPECT_NE(tree.subtree(render.get()), nullptr);

    const auto diagram = Forma::buffer_diagram(std::static_pointer_cast<VKBuffer>(buffer));
    const auto at = [&diagram](const void* of) {
        return static_cast<size_t>(std::ranges::find(diagram.boxes, of, &Forma::Diagram::Box::of) - diagram.boxes.begin());
    };
    const size_t first = at(buffer->get_default_processor().get());
    for (const auto& node : { points, others })
        EXPECT_TRUE(std::ranges::contains(diagram.wires, Forma::Diagram::Wire { .from = at(node.get()), .to = first, .name = {} }));

    buffer->remove_geometry("others");
    EXPECT_TRUE(tree.stale());
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBufferInspectTest, ASurfaceNotExtractedYetHasNoVerticesHoweverManyThereIsRoomFor, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    using Portal::Graphics::RenderConfig;
    const auto buffer = std::make_shared<ComputeMeshBuffer>(ComputeMeshBuffer::Config {
        .source = Kinesis::SpatialField { [](const glm::vec3& p) { return glm::length(p) - 0.5F; } } });
    buffer_manager->add_buffer(buffer, k_graphics);
    buffer->setup_rendering({ .target_window = window, .default_sampler = Portal::Graphics::SamplerConfig { .max_anisotropy = 4.F } });
    ASSERT_GT(buffer->get_vertex_layout()->vertex_count, 0U);

    auto tree = Forma::buffer_tree(std::static_pointer_cast<VKBuffer>(buffer));
    EXPECT_EQ(tree.find(FacetMember<&VertexLayout::vertex_count>::id())->text(), "0");
    ASSERT_NE(tree_of<Vertex>(tree), nullptr);
    EXPECT_TRUE(tree_of<Vertex>(tree)->trees.empty());

    auto* config = tree_of<RenderConfig>(tree);
    ASSERT_NE(config, nullptr);
    EXPECT_EQ(config->find(FacetMember<&RenderConfig::target_window>::id())->text(),
        std::format("{} x {}", window->get_create_info().width, window->get_create_info().height));
    EXPECT_NE(config->find(FacetMember<&RenderConfig::default_sampler>::id())->text().find("anisotropy 4"), std::string::npos);
    EXPECT_EQ(config->find(FacetMember<&RenderConfig::target_images>::id())->text(), "not set");
}

MAYAFLUX_TEST_WITH(TEST_F, FormaBufferInspectTest, BuffersDrawnTogetherMeetAtTheirWindowAndThoseOfFormaAreLeftOut, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    const auto points = std::make_shared<Nodes::GpuSync::PointCollectionNode>(3);
    const auto one = std::make_shared<GeometryBuffer>(points);
    const auto two = std::make_shared<GeometryBuffer>(points);
    for (const auto& buffer : { one, two }) {
        buffer_manager->add_buffer(buffer, k_graphics);
        buffer->setup_rendering({ .target_window = window });
    }
    const auto tree = Forma::buffers_tree(buffer_manager);
    const auto view = Forma::present(Forma::buffers_tree(buffer_manager), *surface, Forma::inspect_options());
    frames.tick(2);
    ASSERT_GT(buffer_manager->get_graphics_buffers(k_graphics).size(), 2U) << "the view is drawn with buffers of its own";
    EXPECT_FALSE(tree.stale());

    const auto diagram = Forma::buffers_diagram(buffer_manager);
    EXPECT_EQ(into(diagram, window.get()), (Into { { one.get(), "" }, { two.get(), "" } }));
    EXPECT_EQ(diagram.boxes.size(), 4U);
    view->close();
}

}
