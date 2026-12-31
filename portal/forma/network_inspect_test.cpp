#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Nodes/Generators/Sine.hpp"
#include "MayaFlux/Nodes/Network/DuctNetwork.hpp"
#include "MayaFlux/Nodes/Network/MeshNetwork.hpp"
#include "MayaFlux/Nodes/Network/ModalNetwork.hpp"
#include "MayaFlux/Nodes/Network/Operators/FieldOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/ModalDampingOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/PathOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/PhysicsOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/TopologyOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/WalkOperator.hpp"
#include "MayaFlux/Nodes/Network/ParticleNetwork.hpp"
#include "MayaFlux/Nodes/Network/PointCloudNetwork.hpp"
#include "MayaFlux/Nodes/Network/RelationNetwork.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"
#include "MayaFlux/Portal/Forma/Inspect/GraphInspect.hpp"
#include "MayaFlux/Portal/Forma/Inspect/NetworkInspect.hpp"
#include "MayaFlux/Portal/Forma/Inspect/NodeInspect.hpp"
#include "MayaFlux/Portal/Forma/Internal/TextSlice.hpp"
#include "MayaFlux/Portal/Text/TextRun.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;
using namespace Nodes::Network;
using Nodes::Generator::Sine;

namespace {

    /** Every wire as "from -name-> to", sorted. */
    std::vector<std::string> wires(const Forma::Diagram& diagram)
    {
        std::vector<std::string> out;
        for (const auto& wire : diagram.wires)
            out.push_back(std::format("{} -{}-> {}", diagram.boxes[wire.from].name, wire.name, diagram.boxes[wire.to].name));
        std::ranges::sort(out);
        return out;
    }

    const Accessor* value(const AccessorTree& tree, std::string_view name)
    {
        const auto found = std::ranges::find(tree.values, name, &Accessor::name);
        return found == tree.values.end() ? nullptr : &*found;
    }

    const AccessorTree* network_below(const AccessorTree& tree, std::string_view name)
    {
        const auto found = std::ranges::find(tree.trees, name, &AccessorTree::name);
        return found == tree.trees.end() ? nullptr : &*found;
    }

    using Wires = std::vector<std::string>;

}

TEST(FormaDiagramTest, OneThingIsOneBoxAndOneWire)
{
    const int thing {};
    Forma::Diagram diagram;
    const size_t whole = diagram.box({ .of = &thing, .name = "whole" });
    const size_t part = diagram.box({ .of = &thing, .at = 1, .name = "part" });
    EXPECT_NE(whole, part);
    EXPECT_EQ(diagram.box({ .of = &thing, .at = 1, .name = "again" }), part);
    diagram.join(part, whole, "in");
    diagram.join(part, whole, "in");
    diagram.join(part, whole, "out");
    EXPECT_EQ(wires(diagram), (Wires { "part -in-> whole", "part -out-> whole" }));

    auto other = diagram;
    EXPECT_TRUE(other.same_shape(diagram));
    other.boxes[part].name = "renamed";
    EXPECT_FALSE(other.same_shape(diagram));
}

TEST(NetworkTreeTest, WhatFeedsAModalNetworkIsJoinedToItThroughItsOperator)
{
    const auto slow = std::make_shared<Sine>(1.F);
    const auto bow = std::make_shared<Sine>(slow, 100.F);
    const auto network = std::make_shared<ModalNetwork>(3, 220.0);
    network->set({ .decay = slow });
    network->set_exciter_node(bow);
    network->add<ModalDampingOperator>()->set({ .quiet_seconds = slow });

    EXPECT_EQ(wires(Forma::network_diagram(network)),
        (Wires { "ModalDamping --> ModalNetwork", "Sine --> ModalNetwork", "Sine -decay-> ModalNetwork",
            "Sine -freq-> Sine", "Sine -quiet_seconds-> ModalDamping" }));
    EXPECT_EQ(Forma::network_diagram(network).boxes.size(), 4U) << "the slow one is used three times and is one box";
    EXPECT_TRUE(Forma::element_diagram(network).wires.empty());
    EXPECT_TRUE(Forma::network_diagram(nullptr).boxes.empty());
}

TEST(NetworkTreeTest, SlotsAreJoinedByTheirOperatorsUpToTheOutputs)
{
    const auto network = std::make_shared<RelationNetwork>();
    network->add_slots({ { .name = "low", .node = std::make_shared<Sine>(110.F) }, { .name = "high", .node = std::make_shared<Sine>(330.F) }, { .name = "both" } });
    network->add<AdvanceOperator>();
    network->add<DeriveOperator>(2, std::vector<size_t> { 0, 1 }, [](std::span<const double> in) { return in[0] * in[1]; });
    const auto combine = network->add<CombineOperator>(3);
    combine->weight(0, 0) = 0.0;
    combine->weight(1, 0) = 0.5;

    EXPECT_EQ(wires(Forma::element_diagram(network)),
        (Wires { "both --> out 0", "high: Sine -0.5-> out 0", "high: Sine -Derive-> both", "low: Sine -Derive-> both" }));
    EXPECT_EQ(wires(Forma::network_diagram(network)),
        (Wires { "Advance --> Derive", "Combine --> RelationNetwork", "Derive --> Combine" }));

    const auto tree = Forma::network_tree(network);
    network->process_batch(16);
    EXPECT_EQ(value(tree, "last block")->as<std::vector<double>>()->read()->size(), 16U);
    EXPECT_NE(value(tree, "last block")->facets.get<Forma::Live>(), nullptr);
    ASSERT_NE(network_below(tree, "RelationSlot"), nullptr);
    EXPECT_EQ(network_below(tree, "RelationSlot")->trees.front().name, "low");
    EXPECT_NE(value(network_below(tree, "RelationSlot")->trees.front(), "level"), nullptr);
    EXPECT_EQ(value(network_below(tree, "RelationSlot")->trees.front(), "block"), nullptr) << "it is written as it sounds";
    ASSERT_NE(network_below(tree, "nodes"), nullptr);
    EXPECT_EQ(network_below(tree, "nodes")->trees.front().name, "Sine");
    const auto& operators = network_below(tree, "operators")->trees;
    ASSERT_EQ(operators.size(), 3U);
    const auto* weights = network_below(operators[2], "Weights");
    ASSERT_NE(weights, nullptr);
    EXPECT_EQ(weights->trees[1].name, "high");
    combine->weight(1, 0) = 0.75;
    EXPECT_EQ(value(weights->trees[1], "0")->text(), "0.75");
}

TEST(NetworkTreeTest, AMeshHasItsPartsUnderTheirParentsAndNoPlotOfThem)
{
    const auto network = std::make_shared<MeshNetwork>();
    const auto root = network->add_slot("root", nullptr);
    network->add_slot("arm", nullptr, root);
    EXPECT_EQ(wires(Forma::element_diagram(network)), (Wires { "root --> arm" }));

    const auto tree = Forma::network_tree(network);
    EXPECT_EQ(value(tree, "across its elements"), nullptr);
    EXPECT_EQ(value(tree, "last block"), nullptr);
    EXPECT_EQ(value(network_below(tree, "MeshSlot")->trees.back(), "parent_index")->text(), "0");
}

TEST(NetworkTreeTest, ADuctNamesItsEndsAndShowsThePressureAlongIt)
{
    const auto network = std::make_shared<DuctNetwork>(0.5, 0.008);
    network->set_output_mode(OutputMode::AUDIO_SINK);
    EXPECT_EQ(wires(Forma::network_diagram(network)), (Wires { "Radiation --> DuctNetwork", "Reed --> DuctNetwork" }));

    network->process_batch(64);
    const auto tree = Forma::network_tree(network);
    EXPECT_EQ(value(tree, "across its elements")->as<std::vector<double>>()->read()->size(), network->pressure_field().size());
    ASSERT_NE(network_below(tree, "DuctControls"), nullptr);
    EXPECT_EQ(value(*network_below(tree, "DuctControls"), "length")->text(), "0.5");
    ASSERT_NE(network_below(*network_below(tree, "operators"), "0: Reed"), nullptr);
    EXPECT_NE(network_below(*network_below(*network_below(tree, "operators"), "0: Reed"), "ReedControls"), nullptr);
}

TEST(NetworkTreeTest, ControlsShowTheirValueAsItChangesAndTheNetworkIsNotKept)
{
    auto network = std::make_shared<ModalNetwork>(3, 220.0);
    network->set({ .decay = std::make_shared<Sine>(1.F) });
    const auto damping = network->add<ModalDampingOperator>();
    const auto tree = Forma::network_tree(network);

    const auto* controls = network_below(tree, "ModalControls");
    ASSERT_NE(controls, nullptr);
    EXPECT_TRUE(std::ranges::none_of(controls->values, &Accessor::writable));
    EXPECT_EQ(value(*controls, "scale")->text(), "1");
    EXPECT_EQ(value(*controls, "frequency")->text(), "220");
    EXPECT_EQ(value(*controls, "amplitude")->text(), "not set");
    EXPECT_TRUE(value(*controls, "decay")->text().ends_with("from Sine"));

    tree.refresh();
    network->set({ .scale = 0.25, .amplitude = 0.5 });
    damping->set({ .quiet_seconds = 2.5 });
    network->process_batch(8);
    tree.refresh();
    EXPECT_EQ(value(*controls, "scale")->text(), "0.25");
    EXPECT_EQ(value(*controls, "amplitude")->text(), "0.5") << "one that was empty when the tree was made";
    const auto* of_damping = network_below(network_below(tree, "operators")->trees.front(), "ModalDampingControls");
    ASSERT_NE(of_damping, nullptr);
    EXPECT_EQ(value(*of_damping, "quiet_seconds")->text(), "2.5");

    EXPECT_TRUE(value(tree, "enabled")->parse("false"));
    EXPECT_FALSE(network->is_enabled());

    const std::weak_ptr<ModalNetwork> gone = network;
    network.reset();
    EXPECT_TRUE(gone.expired());
    tree.refresh();
    EXPECT_EQ(value(tree, "Topology")->text(), "");
    EXPECT_FALSE(tree.stale());
    EXPECT_TRUE(Forma::network_tree(nullptr).values.empty());
}

TEST(NetworkTreeTest, AnythingJoinedLaterMakesItStale)
{
    const auto network = std::make_shared<ModalNetwork>(3, 220.0);
    auto tree = Forma::network_tree(network);
    const auto changed = [&tree] {
        const bool stale = tree.stale();
        tree = tree.remake();
        return stale && !tree.stale();
    };
    EXPECT_FALSE(tree.stale());
    network->set_mode_coupling(0, 1, 0.5);
    EXPECT_TRUE(changed());
    EXPECT_NE(value(tree, "joined"), nullptr);
    network->set({ .decay = std::make_shared<Sine>(1.F) });
    EXPECT_TRUE(changed());
    EXPECT_NE(value(tree, "fed by"), nullptr);
    network->add<ModalDampingOperator>();
    EXPECT_TRUE(changed());
    network->get_operator_chain()->clear();
    EXPECT_TRUE(changed());
    EXPECT_EQ(network_below(tree, "operators"), nullptr);
}

TEST(NetworkTreeTest, AReplacedMainOperatorIsLeftAloneAndItsVerticesAreGone)
{
    const auto network = std::make_shared<ParticleNetwork>(6, glm::vec3(-1.F), glm::vec3(1.F));
    network->create_operator<PhysicsOperator>();
    const auto field = std::make_shared<FieldOperator>();
    field->set_consumes_upstream(true);
    network->get_operator_chain()->add(field);
    EXPECT_EQ(wires(Forma::network_diagram(network)), (Wires { "Field --> ParticleNetwork", "Physics --> Field" }));

    const auto tree = Forma::network_tree(network);
    const auto& physics = network_below(tree, "operators")->trees.front();
    EXPECT_EQ(physics.name, "0: Physics");
    ASSERT_NE(network_below(physics, "PhysicsControls"), nullptr);
    EXPECT_NE(value(*network_below(physics, "PhysicsControls"), "drag")->text(), "not set");
    EXPECT_EQ(network_below(physics, Reflect::short_type_name<Kakshya::Vertex>())->trees.size(), 6U);

    network->create_operator<FieldOperator>();
    EXPECT_TRUE(tree.stale());
    EXPECT_EQ(value(*network_below(physics, "PhysicsControls"), "drag")->text(), "not set") << "it is not read once it is gone";
}

TEST(NetworkTreeTest, ThePathsOfAnOperatorAreNodesAndOneAddedMakesItStale)
{
    const auto network = std::make_shared<PointCloudNetwork>(4, glm::vec3(-1.F), glm::vec3(1.F));
    auto* path = network->create_operator<PathOperator>();
    const std::vector<Nodes::LineVertex> points(4);
    path->initialize(points);
    const auto tree = Forma::network_tree(network);
    const auto& first = network_below(tree, "operators")->trees.front();
    ASSERT_NE(network_below(first, "PathGeneratorNode"), nullptr);
    EXPECT_EQ(value(*network_below(first, "PathGeneratorNode"), "control points")->text(), "4");
    EXPECT_FALSE(tree.stale());
    path->add_path(points, Kinesis::InterpolationMode::CATMULL_ROM);
    EXPECT_TRUE(tree.stale());
}

TEST(NetworkTreeTest, AWalkHasItsStepsAsWeightsAndAsWires)
{
    const auto network = std::make_shared<RelationNetwork>();
    network->add_slots({ { .name = "here" }, { .name = "there" } });
    const auto steps = std::make_shared<Kinesis::Stochastic::Weights>(2, 2);
    *steps = { { 0.0, 1.0 }, { 0.25, 0.75 } };
    network->add<WalkOperator>(steps);

    EXPECT_EQ(wires(Forma::element_diagram(network)),
        (Wires { "here -Walk-> there", "there -Walk 0.25-> here", "there -Walk 0.75-> there" }));
    const auto tree = Forma::network_tree(network);
    const auto& walk = network_below(tree, "operators")->trees.front();
    ASSERT_NE(network_below(walk, "Weights"), nullptr);
    EXPECT_EQ(value(network_below(walk, "Weights")->trees.back(), "0")->text(), "0.25");
    ASSERT_NE(network_below(walk, "WalkControls"), nullptr);
    EXPECT_EQ(value(*network_below(walk, "WalkControls"), "current")->text(), "0");
}

TEST(NetworkTreeTest, ATopologyIsANodeWithItsPointsAndConnections)
{
    const auto network = std::make_shared<PointCloudNetwork>(5, glm::vec3(-1.F), glm::vec3(1.F));
    network->create_operator<TopologyOperator>();
    const auto tree = Forma::network_tree(network);
    const auto& topology = network_below(tree, "operators")->trees.front();
    ASSERT_NE(network_below(topology, "TopologyGeneratorNode"), nullptr);
    EXPECT_EQ(value(*network_below(topology, "TopologyGeneratorNode"), "points")->text(), "5");
}

TEST(NodeGraphTreeTest, EverythingIsJoinedUpToItsChannelsAndWhatIsSharedIsOneBox)
{
    const auto graph = std::make_shared<Nodes::NodeGraphManager>();
    const auto slow = std::make_shared<Sine>(1.F);
    const auto tone = std::make_shared<Sine>(slow, 220.F);
    const auto network = std::make_shared<ModalNetwork>(3, 220.0);
    network->set({ .decay = slow });
    network->set_output_mode(OutputMode::AUDIO_COMPUTE);
    graph->add_to_root(tone, Nodes::ProcessingToken::AUDIO_RATE, 0);
    graph->add_to_root(tone, Nodes::ProcessingToken::AUDIO_RATE, 1);
    graph->add_network(network, Nodes::ProcessingToken::AUDIO_RATE);

    const auto diagram = Forma::graph_diagram(graph);
    EXPECT_EQ(wires(diagram), (Wires { "ModalNetwork -not sent-> channel 0", "Sine --> channel 0", "Sine --> channel 1",
                                  "Sine -decay-> ModalNetwork", "Sine -freq-> Sine" }));
    EXPECT_EQ(diagram.boxes.size(), 5U);
    EXPECT_TRUE(Forma::graph_diagram(nullptr).boxes.empty());
}

TEST(NodeGraphTreeTest, NodesAndNetworksAreListedByTokenAndFollowed)
{
    auto graph = std::make_shared<Nodes::NodeGraphManager>();
    auto tree = Forma::graph_tree(graph);
    EXPECT_TRUE(tree.trees.empty());
    EXPECT_EQ(value(tree, "graph")->text(), "0 nodes, 0 networks");

    const auto first = std::make_shared<Sine>(220.F);
    graph->add_to_root(first, Nodes::ProcessingToken::AUDIO_RATE, 0);
    graph->add_to_root(first, Nodes::ProcessingToken::AUDIO_RATE, 1);
    graph->add_to_root(std::make_shared<Sine>(330.F), Nodes::ProcessingToken::AUDIO_RATE, 0);
    graph->add_network(std::make_shared<MeshNetwork>(), Nodes::ProcessingToken::VISUAL_RATE);
    ASSERT_TRUE(tree.stale());
    tree = tree.remake();
    EXPECT_FALSE(tree.stale());

    const auto* audio = network_below(tree, "AUDIO_RATE");
    ASSERT_NE(audio, nullptr);
    EXPECT_EQ(value(*audio, "nodes")->text(), "2");
    const auto& nodes = network_below(*audio, "nodes")->trees;
    ASSERT_EQ(nodes.size(), 2U);
    EXPECT_EQ(nodes[0].name, "Sine");
    EXPECT_EQ(nodes[1].name, "Sine (2)");
    EXPECT_EQ(value(nodes[0], "channels")->text(), "0, 1");
    ASSERT_EQ(nodes[0].actions.size(), 1U);
    EXPECT_TRUE(nodes[0].actions.front().ready());
    ASSERT_NE(network_below(tree, "VISUAL_RATE"), nullptr);
    EXPECT_NE(network_below(*network_below(tree, "VISUAL_RATE"), "networks"), nullptr);

    const std::weak_ptr<Nodes::NodeGraphManager> gone = graph;
    graph.reset();
    EXPECT_TRUE(gone.expired());
    EXPECT_FALSE(tree.stale());
    EXPECT_EQ(value(tree, "graph")->text(), "");
}

class FormaNetworkInspectTest : public FormaRigTest {
protected:
    void SetUp() override
    {
        FormaRigTest::SetUp();
        if (IsSkipped())
            return;
        window = std::make_shared<ScriptedWindow>(1200U, 1600U);
        surface.emplace(make_surface("network_inspect"));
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

MAYAFLUX_TEST_WITH(TEST_F, FormaNetworkInspectTest, ALoopOfWiresIsDrawnAndAWireAddedLaterAppears, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    const size_t before = surface->layer().size();
    const int thing {};
    const auto shown = std::make_shared<Forma::Diagram>();
    const size_t one = shown->box({ .of = &thing, .name = "one" });
    const size_t two = shown->box({ .of = &thing, .at = 1, .name = "two", .values = [] { return std::vector { 0.0, 1.0, 0.5 }; } });
    shown->join(one, two, "there");
    shown->join(two, one, "back");
    shown->join(two, two, "itself");

    AccessorTree tree { .name = "loop" };
    tree.add(accessor<Forma::Diagram>([shown] { return std::optional(*shown); }, {}, "diagram"));
    const auto view = Forma::present(std::move(tree), *surface, Forma::inspect_options());
    frames.tick(2);
    for (const auto* text : { "one", "two", "there", "back", "itself" })
        EXPECT_EQ(said(text), 1U) << text;

    shown->join(one, shown->box({ .of = &thing, .at = 2, .name = "three" }), "new");
    frames.tick(35);
    EXPECT_EQ(said("three"), 1U);
    EXPECT_EQ(said("new"), 1U);
    EXPECT_EQ(said("back"), 1U);
    view->close();
    frames.tick(2);
    EXPECT_EQ(surface->layer().size(), before);
}

MAYAFLUX_TEST_WITH(TEST_F, FormaNetworkInspectTest, NamesOfWiresIntoOneBoxDoNotCoverEachOther, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    const int thing {};
    Forma::Diagram shown;
    const std::vector<std::string> names { "a 0.5", "b 0.25", "c 0.1", "d 0.8", "e 0.3" };
    const size_t first = shown.box({ .of = &thing, .name = "first" });
    const size_t second = shown.box({ .of = &thing, .at = 1, .name = "second", .values = [] { return std::vector { 0.0, 1.0 }; } });
    for (size_t i = 0; i < names.size(); ++i)
        shown.join(shown.box({ .of = &thing, .at = 2 + i, .name = "from" }), i < 2 ? first : second, names[i]);

    AccessorTree tree { .name = "wires" };
    tree.add(accessor<Forma::Diagram>([shown] { return std::optional(shown); }, {}, "diagram"));
    const auto view = Forma::present(std::move(tree), *surface, Forma::inspect_options());
    frames.tick(2);

    std::vector<Kinesis::AABB2D> found;
    for (const auto& one : surface->layer().elements()) {
        if (one.visible && one.text_slice && one.bounds_hint && std::ranges::contains(names, one.text_slice->run().text()))
            found.push_back(*one.bounds_hint);
    }
    ASSERT_EQ(found.size(), names.size());
    for (size_t i = 0; i < found.size(); ++i) {
        for (size_t j = i + 1; j < found.size(); ++j) {
            const bool apart = found[i].max.x <= found[j].min.x || found[j].max.x <= found[i].min.x
                || found[i].max.y <= found[j].min.y || found[j].max.y <= found[i].min.y;
            EXPECT_TRUE(apart) << names[i] << " and " << names[j];
        }
    }
    view->close();
}

MAYAFLUX_TEST_WITH(TEST_F, FormaNetworkInspectTest, NothingOfANetworksControlsIsWrittenByAPressOrADrag, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    const auto network = std::make_shared<ModalNetwork>(3, 220.0);
    const auto view = Forma::present(Forma::network_tree(network), *surface, Forma::node_inspect_options());
    frames.tick(2);
    const auto* controls = network_below(view->tree(), "ModalControls");
    ASSERT_NE(controls, nullptr);
    for (const auto& one : controls->values) {
        EXPECT_FALSE(one.writable()) << one.name;
        EXPECT_FALSE(one.assign(std::any(0.5))) << one.name;
        view->enter(one, std::any(0.5));
    }
    frames.tick(2);
    network->process_batch(8);
    EXPECT_DOUBLE_EQ(network->get_output_scale(), 1.0);
    view->close();
}

MAYAFLUX_TEST_WITH(TEST_F, FormaNetworkInspectTest, ANetworkIsShownWithBothDiagramsAndLetsGo, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
{
    auto network = std::make_shared<ModalNetwork>(6, 220.0);
    network->set({ .decay = std::make_shared<Sine>(1.F) });
    network->set_mode_coupling(0, 1, 0.37);
    const auto view = Forma::present(Forma::network_tree(network), *surface, Forma::node_inspect_options());
    frames.tick(2);
    EXPECT_EQ(said("ModalNetwork"), 2U) << "the header and its box";
    EXPECT_EQ(said("fed by: 2 joined by 1"), 1U);
    EXPECT_EQ(said("joined: 2 joined by 1"), 1U);
    EXPECT_EQ(said("0.37"), 1U);

    EXPECT_EQ(said("scale: 1"), 1U);
    network->set({ .scale = 0.25 });
    network->process_batch(8);
    frames.tick(2);
    EXPECT_EQ(said("scale: 0.25"), 1U);

    const std::weak_ptr<ModalNetwork> gone = network;
    network.reset();
    frames.tick(35);
    EXPECT_TRUE(gone.expired()) << "a view does not keep it";
    view->close();
}

}
