#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Nodes/Conduit/Constant.hpp"
#include "MayaFlux/Nodes/Conduit/NodeChain.hpp"
#include "MayaFlux/Nodes/Conduit/NodeCombine.hpp"
#include "MayaFlux/Nodes/Generators/Sine.hpp"
#include "MayaFlux/Nodes/Graphics/MeshWriterNode.hpp"
#include "MayaFlux/Nodes/Graphics/PointCollectionNode.hpp"
#include "MayaFlux/Nodes/Graphics/ProceduralTextureNode.hpp"
#include "MayaFlux/Nodes/Graphics/TopologyGeneratorNode.hpp"
#include "MayaFlux/Portal/Forma/Inspect/NodeInspect.hpp"
#include "MayaFlux/Portal/Forma/Internal/TextSlice.hpp"
#include "MayaFlux/Portal/Text/TextRun.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
using Nodes::Generator::Sine;

namespace {

    std::vector<double> samples_of(const AccessorTree& tree)
    {
        const auto found = std::ranges::find(tree.values, "output", &Accessor::name);
        return found->as<std::vector<double>>()->read().value_or(std::vector<double> {});
    }

    std::string node_text(const AccessorTree& tree, std::string_view name)
    {
        return std::ranges::find(tree.values, name, &Accessor::name)->text();
    }

}

TEST(NodeTraceTest, ItHoldsWhatTheNodePutOutAndTheNodeRunsAsIfNobodyLooked)
{
    const auto watched = std::make_shared<Sine>(440.F);
    const auto alone = std::make_shared<Sine>(440.F);
    (void)watched->process_sample();
    (void)alone->process_sample();

    const auto trace = Forma::NodeTrace::of(watched);
    EXPECT_TRUE(trace->samples().empty()) << "nothing was put out since";
    std::vector<double> expected;
    for (int i = 0; i < 5000; ++i) {
        expected.push_back(alone->process_sample());
        ASSERT_EQ(watched->process_sample(), expected.back()) << i;
        if (i % 97 == 0) {
            (void)trace->samples();
        }
        if (i == 9) {
            EXPECT_EQ(trace->samples(), expected);
        }
    }
    const std::vector<double> last(expected.end() - Forma::NodeTrace::k_kept, expected.end());
    EXPECT_EQ(trace->samples(), last);
}

TEST(NodeTraceTest, OneIsSharedAndStopsWithTheLastWhoHoldsIt)
{
    const auto node = std::make_shared<Sine>(440.F);
    auto first = Forma::NodeTrace::of(node);
    auto second = Forma::NodeTrace::of(node);
    EXPECT_EQ(first, second);
    EXPECT_NE(first, Forma::NodeTrace::of(std::make_shared<Sine>(440.F)));
    EXPECT_EQ(Forma::NodeTrace::of(nullptr), nullptr);

    first.reset();
    (void)node->process_sample();
    EXPECT_EQ(second->samples().size(), 1U) << "one holder is left";
    const std::weak_ptr<Forma::NodeTrace> gone = second;
    second.reset();
    EXPECT_TRUE(gone.expired());
    (void)node->process_sample();
    const auto again = Forma::NodeTrace::of(node);
    EXPECT_TRUE(again->samples().empty());
    (void)node->process_sample();
    EXPECT_EQ(again->samples().size(), 1U);
}

TEST(NodeTraceTest, AChainAndItsLastNodeAreOneTrace)
{
    const auto first = std::make_shared<Sine>(220.F);
    const auto last = std::make_shared<Sine>(440.F);
    const auto chain = std::make_shared<Nodes::ChainNode>(std::vector<std::shared_ptr<Nodes::Node>> { first, last });
    auto of_chain = Forma::NodeTrace::of(chain);
    const auto of_last = Forma::NodeTrace::of(last);
    EXPECT_EQ(of_chain, of_last);
    of_chain.reset();
    (void)last->process_sample();
    EXPECT_EQ(of_last->samples().size(), 1U);
}

TEST(NodeTraceTest, ItOutlivesItsNodeAndIsReadWhileTheNodeRuns)
{
    auto node = std::make_shared<Sine>(440.F);
    const auto trace = Forma::NodeTrace::of(node);
    std::atomic<bool> done { false };
    std::thread runs([&] {
        for (int i = 0; i < 200000; ++i) {
            (void)node->process_sample();
        }
        done = true;
    });
    while (!done) {
        const auto seen = trace->samples();
        ASSERT_LE(seen.size(), Forma::NodeTrace::k_kept);
        ASSERT_TRUE(std::ranges::all_of(seen, [](double value) { return std::abs(value) <= 1.0; }));
    }
    runs.join();
    node.reset();
    EXPECT_EQ(trace->samples().size(), Forma::NodeTrace::k_kept);
}

TEST(NodeTreeTest, EachModulatorHasATreeNamedByItsRoleAndTheNodeIsNotKept)
{
    auto depth = std::make_shared<Sine>(2.F);
    auto pitch = std::make_shared<Sine>(depth, 5.F);
    auto node = std::make_shared<Sine>(pitch, 440.F);
    node->set_amplitude_modulator(depth);
    const auto tree = Forma::node_tree(node);

    EXPECT_EQ(tree.name, "Sine");
    ASSERT_EQ(tree.trees.size(), 2U);
    EXPECT_EQ(tree.trees[0].name, "freq: Sine");
    EXPECT_EQ(tree.trees[1].name, "amp: Sine");
    ASSERT_EQ(tree.trees[0].trees.size(), 1U);
    EXPECT_EQ(node_text(tree, "modulators"), "2");
    EXPECT_EQ(node_text(tree, "channels"), "none");
    EXPECT_TRUE(std::ranges::none_of(tree.values, &Accessor::writable));

    node->register_channel_usage(1);
    node->register_channel_usage(3);
    EXPECT_EQ(node_text(tree, "channels"), "1 3");
    EXPECT_EQ(node_text(tree.trees[0].trees[0], "channels"), "1 3") << "a modulator is on the channels of what it modulates";
    (void)node->process_sample();
    EXPECT_EQ(samples_of(tree), std::vector { node->get_last_output() });
    EXPECT_EQ(samples_of(tree.trees[1]).size(), 1U) << "used twice, it runs and is recorded once";

    const std::weak_ptr<Nodes::Node> gone = node;
    node.reset();
    EXPECT_TRUE(gone.expired());
    EXPECT_TRUE(samples_of(tree).empty());
    EXPECT_EQ(node_text(tree, "value"), "");
    EXPECT_FALSE(tree.stale());
    EXPECT_TRUE(Forma::node_tree(nullptr).values.empty());
}

TEST(NodeTreeTest, AModulatorAddedReplacedOrRemovedMakesOnlyThatTreeStale)
{
    const auto pitch = std::make_shared<Sine>(5.F);
    const auto node = std::make_shared<Sine>(pitch, 440.F);
    auto tree = Forma::node_tree(node);
    EXPECT_FALSE(tree.stale());

    pitch->set_frequency_modulator(std::make_shared<Sine>(1.F));
    EXPECT_FALSE(tree.stale());
    ASSERT_TRUE(tree.trees[0].stale());
    EXPECT_EQ(tree.trees[0].remake().trees.size(), 1U);

    node->set_frequency_modulator(std::make_shared<Nodes::Constant>(1.0));
    ASSERT_TRUE(tree.stale());
    tree = tree.remake();
    EXPECT_FALSE(tree.stale());
    EXPECT_EQ(tree.trees[0].name, "freq: Constant");

    node->clear_modulators();
    ASSERT_TRUE(tree.stale());
    tree = tree.remake();
    EXPECT_TRUE(tree.trees.empty());
    EXPECT_TRUE(std::ranges::none_of(tree.values, [](const Accessor& value) { return value.name == "modulators"; }));
}

TEST(NodeTreeTest, AGraphicsNodeShowsWhatItHoldsAndIsNeitherRunNorTakenForUploaded)
{
    using namespace Nodes::GpuSync;
    const auto names = [](const AccessorTree& tree) {
        std::set<std::string> out;
        for (const auto& value : tree.values)
            out.insert(value.name);
        return out;
    };

    auto points = std::make_shared<PointCollectionNode>();
    points->add_points({ {}, {}, {} });
    const auto tree = Forma::node_tree(points);
    EXPECT_FALSE(names(tree).contains("output"));
    EXPECT_FALSE(names(tree).contains("value"));
    EXPECT_FALSE(names(tree).contains("size"));
    EXPECT_EQ(node_text(tree, "vertices"), "0") << "looking does not compute the frame";
    points->compute_frame();
    EXPECT_EQ(node_text(tree, "vertices"), "3");
    EXPECT_EQ(node_text(tree, "topology"), "POINT_LIST");
    EXPECT_EQ(node_text(tree, "vertex bytes"), "72");
    EXPECT_NE(node_text(tree, "vertex holds").find("position"), std::string::npos);
    EXPECT_EQ(node_text(tree, "waits for upload"), "true");
    EXPECT_TRUE(points->needs_gpu_update()) << "what uploads it still has to";
    points->clear_gpu_update_flag();
    EXPECT_EQ(node_text(tree, "waits for upload"), "false");
    points.reset();
    EXPECT_EQ(node_text(tree, "vertices"), "");

    int drawn = 0;
    const auto texture = std::make_shared<ProceduralTextureNode>(8, 4, [&drawn](uint32_t, uint32_t, uint32_t, uint32_t) {
        ++drawn;
        return glm::vec4(1.F);
    });
    const auto picture = Forma::node_tree(texture);
    EXPECT_EQ(node_text(picture, "size"), "8 x 4");
    EXPECT_EQ(node_text(picture, "pixel bytes"), "512");
    EXPECT_FALSE(names(picture).contains("vertices"));
    EXPECT_EQ(drawn, 0);

    const auto mesh = std::make_shared<MeshWriterNode>();
    mesh->set_mesh(std::vector<Nodes::MeshVertex>(4), std::vector<uint32_t> { 0, 1, 2, 0, 2, 3 });
    mesh->compute_frame();
    const auto of_mesh = Forma::node_tree(mesh);
    EXPECT_EQ(node_text(of_mesh, "vertices"), "4");
    EXPECT_EQ(node_text(of_mesh, "indices"), "6");
    EXPECT_EQ(node_text(of_mesh, "faces"), "2");
    EXPECT_EQ(node_text(of_mesh, "topology"), "TRIANGLE_LIST");

    const auto lines = std::make_shared<TopologyGeneratorNode>();
    lines->set_points({ {}, { .position = { 1.F, 0.F, 0.F } }, { .position = { 1.F, 1.F, 0.F } } });
    const auto of_lines = Forma::node_tree(lines);
    EXPECT_EQ(node_text(of_lines, "points"), "3");
    EXPECT_EQ(node_text(of_lines, "connections"), std::to_string(lines->get_connection_count()));
}

TEST(NodeTreeTest, GeometryHasItsVerticesAndLetsGoOfTheNode)
{
    auto points = std::make_shared<Nodes::GpuSync::PointCollectionNode>();
    points->set_points(std::vector<Nodes::PointVertex>(6));
    points->compute_frame();
    const auto tree = Forma::node_tree(points);
    const auto& data = tree.trees.front();
    EXPECT_EQ(data.trees.size(), 6U);
    EXPECT_EQ(node_text(data.trees.front(), "size"), std::format("{:.3g}", Nodes::PointVertex {}.size));
    points.reset();
    EXPECT_EQ(node_text(data.trees.front(), "size"), "");
}

class FormaNodeInspectTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        window = std::make_shared<ScriptedWindow>(1200U, 900U);
        surface.emplace(make_surface("node_inspect"));
    }

    void TearDown() override
    {
        surface.reset();
        FormaRigTest::TearDown();
    }

    /** How many lines of text say exactly this and are shown. */
    size_t said(std::string_view text) const
    {
        return static_cast<size_t>(std::ranges::count_if(surface->layer().elements(), [text](const Forma::Element& one) {
            return one.visible && one.text_slice && one.text_slice->run().text() == text;
        }));
    }

    std::optional<Forma::Surface> surface;
};

MAYAFLUX_TEST_WITH(TEST_F, FormaNodeInspectTest, ANodeIsPlottedAndADiagramShowsOneUsedTwiceOnceAndFollowsAChange, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    const size_t before = surface->layer().size();
    const auto shared = std::make_shared<Sine>(2.F);
    const auto left = std::make_shared<Sine>(shared, 220.F);
    const auto right = std::make_shared<Sine>(shared, 330.F);
    const auto sum = std::make_shared<Nodes::BinaryOpNode>(left, right, [](double a, double b) { return a + b; });

    auto view = Forma::present(Forma::node_tree(sum), *surface, Forma::node_inspect_options());
    frames.tick(2);
    EXPECT_EQ(said("Sine"), 3U) << "left, right and the one they share";
    EXPECT_EQ(said("BinaryOpNode"), 2U) << "the header and its box";
    EXPECT_EQ(said("freq"), 2U);
    EXPECT_EQ(said("lhs"), 1U);
    EXPECT_EQ(said("rhs"), 1U);
    EXPECT_EQ(said("output: 0"), 3U);

    for (int i = 0; i < 100; ++i)
        (void)sum->process_sample();
    frames.tick(2);
    EXPECT_EQ(said("output: 100"), 3U) << "the node and its two modulators, whose own are folded";

    const auto& diagram = *std::ranges::find(view->tree().values, "modulators", &Accessor::name);
    const uint32_t row = *view->row(diagram);
    EXPECT_EQ(surface->layer().get(row)->text_slice->run().text(), "modulators: 2");

    left->clear_modulators();
    frames.tick(35);
    EXPECT_EQ(said("Sine"), 3U);
    EXPECT_EQ(said("freq"), 1U) << "only the right one is modulated now";

    std::weak_ptr<Forma::NodeTrace> trace = Forma::NodeTrace::of(sum);
    EXPECT_FALSE(trace.expired());
    view->close();
    frames.tick(2);
    EXPECT_EQ(surface->layer().size(), before);
    view.reset();
    frames.tick(2);
    EXPECT_TRUE(trace.expired()) << "nothing listens to the node once its view is gone";
}

MAYAFLUX_TEST_WITH(TEST_F, FormaNodeInspectTest, TheVerticesOfANodeAreATableThatFollowsThem, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    const auto points = std::make_shared<Nodes::GpuSync::PointCollectionNode>();
    points->set_points(std::vector<Nodes::PointVertex>(20));
    points->compute_frame();
    const auto view = Forma::present(Forma::node_tree(points), *surface, Forma::node_inspect_options());
    frames.tick(2);
    EXPECT_EQ(said("position"), 1U) << "the heading of its column";
    EXPECT_EQ(said("0 0 0"), 12U) << "as many as a table shows at once";
    EXPECT_EQ(said("output: 0"), 0U);

    points->update_point(0, { .position = { 0.25F, 0.5F, 0.75F } });
    points->compute_frame();
    frames.tick(2);
    EXPECT_EQ(said("0.25 0.5 0.75"), 1U);
    EXPECT_EQ(said("vertices: 20"), 1U);
    view->close();
}

MAYAFLUX_TEST_WITH(TEST_F, FormaNodeInspectTest, ANodeWithoutModulatorsHasNoDiagramUntilItIsGivenOne, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    const auto node = std::make_shared<Sine>(220.F);
    const auto view = Forma::present(Forma::node_tree(node), *surface, Forma::node_inspect_options());
    frames.tick(2);
    EXPECT_EQ(said("freq"), 0U);
    node->set_frequency_modulator(std::make_shared<Sine>(2.F));
    frames.tick(3);
    EXPECT_EQ(said("freq"), 1U);
    EXPECT_EQ(said("freq: Sine"), 1U);
    node->clear_modulators();
    frames.tick(3);
    EXPECT_EQ(said("freq"), 0U);
    EXPECT_EQ(said("freq: Sine"), 0U);
    view->close();
}

}
