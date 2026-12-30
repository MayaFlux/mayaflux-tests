#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Nodes/Generators/Sine.hpp"
#include "MayaFlux/Nodes/Network/MeshNetwork.hpp"
#include "MayaFlux/Nodes/Network/ModalNetwork.hpp"
#include "MayaFlux/Nodes/Network/Operators/ModalDampingOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/PathOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/TopologyOperator.hpp"
#include "MayaFlux/Nodes/Network/Operators/WalkOperator.hpp"
#include "MayaFlux/Nodes/Network/PointCloudNetwork.hpp"
#include "MayaFlux/Nodes/Network/RelationNetwork.hpp"
#include "MayaFlux/Nodes/Network/ResonatorNetwork.hpp"
#include "MayaFlux/Nodes/Network/WaveguideNetwork.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

using namespace Nodes::Network;
using Nodes::Generator::Sine;

namespace {

    /** The feed of this control, or an empty one. */
    template <auto Member>
    NetworkFeed fed(const std::vector<NetworkFeed>& feeds)
    {
        const auto found = std::ranges::find(feeds, FacetMember<Member>::id(), &NetworkFeed::member);
        return found == feeds.end() ? NetworkFeed {} : *found;
    }

    NetworkFeed exciter(const std::vector<NetworkFeed>& feeds)
    {
        const auto found = std::ranges::find(feeds, true, &NetworkFeed::exciter);
        return found == feeds.end() ? NetworkFeed {} : *found;
    }

    std::vector<std::pair<size_t, size_t>> ends(const std::vector<NetworkLink>& links)
    {
        std::vector<std::pair<size_t, size_t>> out;
        for (const auto& link : links)
            out.emplace_back(link.from, link.to);
        return out;
    }

    using Ends = std::vector<std::pair<size_t, size_t>>;

}

TEST(NetworkFeedsTest, AControlAMappingAndTheExciterAreToldByWhatTheyDrive)
{
    const auto slow = std::make_shared<Sine>(1.F);
    const auto bow = std::make_shared<Sine>(100.F);
    const auto other = std::make_shared<ModalNetwork>(4, 110.0);
    const auto network = std::make_shared<ModalNetwork>(4, 220.0);
    EXPECT_TRUE(network->get_feeds().empty());

    network->set({ .scale = 0.5, .decay = slow });
    network->map_parameter("detune", other);
    network->set_exciter_node(bow);
    const auto feeds = network->get_feeds();
    ASSERT_EQ(feeds.size(), 3U) << "a number feeds nothing";
    EXPECT_EQ(fed<&ModalControls::decay>(feeds).node, slow);
    EXPECT_EQ(fed<&ModalControls::detune>(feeds).network, other);
    EXPECT_EQ(exciter(feeds).node, bow);

    network->unmap_parameter("detune");
    EXPECT_EQ(network->get_feeds().size(), 2U);

    const auto tube = std::make_shared<WaveguideNetwork>(WaveguideNetwork::WaveguideType::STRING, 220.0);
    tube->set_exciter_node(bow);
    EXPECT_EQ(exciter(tube->get_feeds()).node, bow);
}

TEST(NetworkFeedsTest, AResonatorWithAnExciterOfItsOwnIsToldByItsPlace)
{
    const auto shared = std::make_shared<Sine>(50.F);
    const auto own = std::make_shared<Sine>(70.F);
    const auto network = std::make_shared<ResonatorNetwork>(3, ResonatorNetwork::FormantPreset::VOWEL_A);
    network->map_parameter("gain", shared);
    network->set_exciter(shared);
    network->set_resonator_exciter(2, own);

    const auto feeds = network->get_feeds();
    ASSERT_EQ(feeds.size(), 3U);
    EXPECT_EQ(fed<&ResonatorControls::gain>(feeds).node, shared);
    EXPECT_EQ(feeds[1].node, shared);
    EXPECT_FALSE(feeds[1].element);
    EXPECT_EQ(feeds[2].node, own);
    EXPECT_TRUE(feeds[2].exciter);
    EXPECT_EQ(feeds[2].member, nullptr);
    EXPECT_EQ(feeds[2].element, std::optional<size_t>(2));
}

TEST(NetworkFeedsTest, AnOperatorGivesItsControlsAndWhatIsMappedToIt)
{
    const auto slow = std::make_shared<Sine>(1.F);
    const auto modal = std::make_shared<ModalNetwork>(4, 220.0);
    const auto damping = modal->add<ModalDampingOperator>();
    damping->set({ .quiet_seconds = slow });
    EXPECT_EQ(fed<&ModalDampingControls::quiet_seconds>(damping->get_feeds()).node, slow);
    EXPECT_TRUE(modal->get_feeds().empty()) << "that feeds the operator";

    RelationNetwork relation;
    const auto step = relation.add<StepOperator>([](const std::shared_ptr<StepOperator>&, std::span<RelationSlot>, uint32_t) { });
    step->map("lift", slow);
    step->map("level", Source(modal, 1));
    step->map("fixed", 2.0);
    step->map("made", [] { return 1.0; });
    const auto feeds = step->get_feeds();
    ASSERT_EQ(feeds.size(), 2U);
    EXPECT_EQ(feeds[0].node, slow);
    EXPECT_EQ(feeds[0].member, nullptr) << "a name that is made up is no control";
    EXPECT_EQ(feeds[1].network, modal);
}

TEST(NetworkLinksTest, ParentsCouplingsAndDerivedSlotsJoinElements)
{
    MeshNetwork mesh;
    const auto root = mesh.add_slot("root", nullptr);
    const auto arm = mesh.add_slot("arm", nullptr, root);
    mesh.add_slot("hand", nullptr, arm);
    EXPECT_EQ(ends(mesh.get_links()), (Ends { { 0, 1 }, { 1, 2 } }));

    ModalNetwork modal(4, 220.0);
    EXPECT_TRUE(modal.get_links().empty());
    modal.set_mode_coupling(3, 1, 0.25);
    ASSERT_EQ(ends(modal.get_links()), (Ends { { 1, 3 } }));
    EXPECT_DOUBLE_EQ(modal.get_links().front().weight, 0.25);
    EXPECT_EQ(modal.get_links().front().by, nullptr);

    RelationNetwork relation;
    relation.add_slots({ {}, {}, {} });
    relation.add<AdvanceOperator>();
    const auto derive = relation.add<DeriveOperator>(2, std::vector<size_t> { 0, 1 }, [](std::span<const double> in) { return in[0] * in[1]; });
    const auto table = std::make_shared<Kinesis::Stochastic::Weights>(3, 3);
    (*table)(2, 0) = 0.5;
    const auto walk = relation.add<WalkOperator>(table);
    const auto links = relation.get_links();
    ASSERT_EQ(ends(links), (Ends { { 0, 2 }, { 1, 2 }, { 2, 0 } }));
    EXPECT_EQ(links.front().by, derive.get());
    EXPECT_EQ(links.back().by, walk.get());
    EXPECT_DOUBLE_EQ(links.back().weight, 0.5);
}

TEST(ReportedControlsTest, WhatWasNeverSetIsReportedWhereThereIsOneValue)
{
    const std::vector<Nodes::LineVertex> points(4);
    PathOperator path;
    path.initialize(points);
    path.initialize_paths({ points, points }, Kinesis::InterpolationMode::CATMULL_ROM);
    EXPECT_DOUBLE_EQ(path.get().thickness.value(), 2.0);
    EXPECT_TRUE(path.get().samples_per_segment.has_value());
    EXPECT_TRUE(path.get().tension.has_value());

    TopologyOperator topology;
    EXPECT_FALSE(topology.get().k_neighbors.has_value()) << "it has no topology yet";
    topology.initialize(points);
    EXPECT_DOUBLE_EQ(topology.get().k_neighbors.value(), 3.0);
    EXPECT_EQ(topology.get().line_color.value<glm::vec4>(), glm::vec4(1.F));

    PointCloudNetwork cloud(4, glm::vec3(-1.F), glm::vec3(1.F));
    EXPECT_FALSE(cloud.get().k_neighbors.has_value());
    cloud.create_operator<TopologyOperator>()->initialize(points);
    EXPECT_DOUBLE_EQ(cloud.get().k_neighbors.value(), 3.0);
}

TEST(ReportedControlsTest, WhatWasSetIsKeptUntilItIsApplied)
{
    PathOperator path;
    path.initialize(std::vector<Nodes::LineVertex>(4));
    path.set({ .thickness = 7.0 });
    EXPECT_DOUBLE_EQ(path.get().thickness.value(), 7.0);
    PointCloudNetwork cloud(4, glm::vec3(-1.F), glm::vec3(1.F));
    cloud.create_operator<TopologyOperator>()->initialize(std::vector<Nodes::LineVertex>(4));
    cloud.set({ .k_neighbors = 2.0 });
    EXPECT_DOUBLE_EQ(cloud.get().k_neighbors.value(), 2.0);
}

TEST(ReportedControlsTest, TheMembersOfTheStructAreReadWithoutItsType)
{
    const auto slow = std::make_shared<Sine>(1.F);
    auto network = std::make_shared<ModalNetwork>(4, 220.0);
    network->set({ .detune = slow });
    network->set_output_scale(0.5);
    auto tree = network->control_members([weak = std::weak_ptr<NodeNetwork>(network)] { return weak.lock(); });
    const auto text = [&tree]<auto Member>(FacetMember<Member>) { return tree.find(FacetMember<Member>::id())->text(); };

    EXPECT_EQ(tree.values.size(), 7U);
    EXPECT_TRUE(std::ranges::none_of(tree.values, &Accessor::writable));
    EXPECT_EQ(text(FacetMember<&ModalControls::scale> {}), "0.5");
    EXPECT_EQ(text(FacetMember<&ModalControls::frequency> {}), "220");
    EXPECT_EQ(text(FacetMember<&ModalControls::amplitude> {}), "");
    EXPECT_NE(tree.find(network->get_feeds().front().member), nullptr) << "a feed is told by the same key";

    network->set_output_scale(0.25);
    EXPECT_EQ(text(FacetMember<&ModalControls::scale> {}), "0.25");
    tree.refresh();
    network->set_output_scale(1.0);
    EXPECT_EQ(text(FacetMember<&ModalControls::scale> {}), "0.25") << "all are read at once";
    tree.release();
    EXPECT_EQ(text(FacetMember<&ModalControls::scale> {}), "1");
    network.reset();
    EXPECT_EQ(text(FacetMember<&ModalControls::scale> {}), "");

    const auto relation = std::make_shared<RelationNetwork>();
    EXPECT_TRUE(relation->control_members([relation] { return relation; }).values.empty());
}

}
