#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"
#include "../../transitive/facet_fixtures.hpp"

#include "MayaFlux/Buffers/Node/NodeBuffer.hpp"
#include "MayaFlux/Core/SessionManager.hpp"
#include "MayaFlux/Kriya/Chain.hpp"
#include "MayaFlux/Kriya/InputEvents.hpp"
#include "MayaFlux/Kriya/Tasks.hpp"
#include "MayaFlux/Nodes/Conduit/Constant.hpp"
#include "MayaFlux/Nodes/Network/NodeNetwork.hpp"
#include "MayaFlux/Portal/Forma/Inspect/SessionInspect.hpp"
#include "MayaFlux/Transitive/Facet/State.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

namespace {

    using NodeToken = Nodes::ProcessingToken;
    using BufferToken = Buffers::ProcessingToken;
    using Names = std::vector<std::string>;
    using SessionJoins = std::vector<std::tuple<std::string, std::string, std::string>>;

    struct InspectedPlain {
        int value { 1 };
    };

    class InspectedNetwork : public Nodes::Network::NodeNetwork {
    public:
        InspectedNetwork() { set_output_mode(Nodes::Network::OutputMode::AUDIO_SINK); }
        void process_batch(unsigned int) override { }
        [[nodiscard]] size_t get_node_count() const override { return 3; }
    };

    std::string session_text(const AccessorTree& tree, std::string_view name)
    {
        const auto found = std::ranges::find(tree.values, name, &Accessor::name);
        return found == tree.values.end() ? "(absent)" : found->text();
    }

    const AccessorTree* session_below(const AccessorTree& tree, std::string_view name)
    {
        const auto found = std::ranges::find(tree.trees, name, &AccessorTree::name);
        return found == tree.trees.end() ? nullptr : &*found;
    }

    Names session_names(const AccessorTree* tree)
    {
        Names out;
        for (const auto& one : tree ? tree->trees : std::vector<AccessorTree> {})
            out.push_back(one.name);
        return out;
    }

    SessionJoins session_joins(const Forma::Diagram& diagram)
    {
        SessionJoins out;
        for (const auto& wire : diagram.wires)
            out.emplace_back(diagram.boxes[wire.from].name, diagram.boxes[wire.to].name, wire.name);
        std::ranges::sort(out);
        return out;
    }

    class SessionTreeTest : public ::testing::Test {
    protected:
        void SetUp() override { MayaFlux::internal::cleanup_persistent_store(); }
        void TearDown() override
        {
            sessions->release_all();
            MayaFlux::internal::cleanup_persistent_store();
        }

        std::shared_ptr<Nodes::Node> add_node(uint32_t channel = 0)
        {
            auto node = std::make_shared<Nodes::Constant>(1.0);
            graph->add_to_root(node, NodeToken::AUDIO_RATE, channel);
            return node;
        }

        void add_buffer(const std::shared_ptr<Buffers::AudioBuffer>& buffer) { buffers->add_buffer(buffer, BufferToken::AUDIO_BACKEND, buffer->get_channel_id()); }

        [[nodiscard]] AccessorTree tree_of(const std::shared_ptr<Core::Session>& of) const { return Forma::session_tree(sessions, of); }

        FrameScheduler frames;
        std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
        std::shared_ptr<Nodes::NodeGraphManager> graph = std::make_shared<Nodes::NodeGraphManager>();
        std::shared_ptr<Buffers::BufferManager> buffers = std::make_shared<Buffers::BufferManager>(2);
        std::shared_ptr<Core::SessionManager> sessions = std::make_shared<Core::SessionManager>(frames.scheduler, events, graph, buffers);
        std::shared_ptr<Core::Session> session = sessions->create_session("first");
    };

}

TEST_F(SessionTreeTest, ASessionWithNothingSaysSoAndNothingMore)
{
    add_node();
    const auto tree = tree_of(session);
    EXPECT_EQ(tree.name, "Session") << "its name is not shown";
    EXPECT_EQ(session_text(tree, "takes what is registered"), "no, it is closed");
    EXPECT_EQ(session_text(tree, "code"), "none");
    EXPECT_EQ(tree.values.size(), 3U) << "no kind it has none of";
    EXPECT_TRUE(tree.trees.empty()) << "what is outside is not its own";

    EXPECT_TRUE(tree_of(nullptr).name.empty());
    EXPECT_TRUE(Forma::session_tree(nullptr, session).name.empty());
}

TEST_F(SessionTreeTest, ItHasWhatItRegisteredByKindAndListsWhatCanBeOpened)
{
    add_node();
    sessions->open(session);
    const auto node = add_node();
    graph->add_to_root(node, NodeToken::AUDIO_RATE, 1);
    add_node(1);
    graph->add_network(std::make_shared<InspectedNetwork>(), NodeToken::AUDIO_RATE);
    add_buffer(std::make_shared<Buffers::AudioBuffer>(0, 64));
    frames.scheduler->add_task(Kriya::each_cycle([] { }));
    Kriya::EventChain chain(frames.scheduler);
    chain.then([] { }, 5.0).start();
    frames.scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, 64);
    MayaFlux::store(std::make_shared<int>(5));
    MayaFlux::state<InspectedPlain>().value = 2;
    MayaFlux::state<FacetFromSettings>();
    sessions->close(session);

    const auto tree = tree_of(session);
    EXPECT_EQ(session_text(tree, "nodes"), "2") << "once, though it is on two channels";
    EXPECT_EQ(session_text(tree, "networks"), "1");
    EXPECT_EQ(session_text(tree, "audio buffers"), "1");
    EXPECT_EQ(session_text(tree, "tasks"), "2");
    EXPECT_EQ(session_text(tree, "stored"), "1");
    EXPECT_EQ(session_text(tree, "states"), "2");
    EXPECT_EQ(session_text(tree, "events"), "(absent)");

    EXPECT_EQ(session_names(session_below(tree, "nodes")), (Names { "Constant", "Constant (2)" }));
    EXPECT_EQ(session_names(session_below(tree, "networks")), (Names { "InspectedNetwork" }));
    EXPECT_EQ(session_names(session_below(tree, "tasks")), (Names { "EventChain" })) << "the other keeps nothing";
    EXPECT_EQ(session_names(session_below(tree, "states")), (Names { "FacetFromSettings" })) << "the other is not described";
    ASSERT_EQ(session_names(session_below(tree, "audio buffers")), (Names { "AudioBuffer" }));
    EXPECT_EQ(session_text(session_below(tree, "audio buffers")->trees.front(), "channel 0"), "whole");
    for (const auto* kind : { "nodes", "networks", "tasks", "audio buffers" }) {
        for (const auto& one : session_below(tree, kind)->trees)
            EXPECT_EQ(one.actions.size(), 1U) << kind;
    }
}

TEST_F(SessionTreeTest, TheDiagramGoesFromWhatFillsABufferToItsChannel)
{
    sessions->open(session);
    const auto filling = std::make_shared<Nodes::Constant>(0.5);
    add_buffer(std::make_shared<Buffers::NodeBuffer>(1, 64, filling));
    const auto network = std::make_shared<InspectedNetwork>();
    network->add_channel_usage(0);
    graph->add_network(network, NodeToken::AUDIO_RATE);
    sessions->close(session);
    add_buffer(std::make_shared<Buffers::AudioBuffer>(0, 64));

    EXPECT_EQ(session_joins(Forma::session_diagram(sessions->registered(session))),
        (SessionJoins { { "Constant", "NodeBuffer", "" }, { "InspectedNetwork", "channel 0", "" }, { "NodeBuffer", "channel 1", "" } }));
    EXPECT_EQ(session_joins(Forma::session_diagram(sessions->outside())), (SessionJoins { { "AudioBuffer", "channel 0", "" } }));
}

TEST_F(SessionTreeTest, ItSaysWhetherItIsOpenAndHowMuchOfItsCodeHasRun)
{
    session->add([] { });
    sessions->run(session);
    session->add([] { });
    const auto tree = tree_of(session);
    EXPECT_EQ(session_text(tree, "code"), "1 of 2 run");

    sessions->open(session);
    EXPECT_EQ(session_text(tree, "takes what is registered"), "yes");
    const auto inner = sessions->create_session();
    sessions->open(inner);
    EXPECT_EQ(session_text(tree, "takes what is registered"), "once the one opened after it is closed");
    sessions->close(inner);
    sessions->close(session);
    EXPECT_EQ(session_text(tree, "takes what is registered"), "no, it is closed");
}

TEST_F(SessionTreeTest, ItIsMadeAgainWhenSomethingListedComesOrGoes)
{
    sessions->open(session);
    add_node();
    const auto tree = tree_of(session);
    EXPECT_FALSE(tree.stale());

    add_node(1);
    ASSERT_TRUE(tree.stale()) << "while it is open";
    const auto again = tree.remake();
    EXPECT_FALSE(again.stale());
    EXPECT_EQ(session_names(session_below(again, "nodes")).size(), 2U);

    sessions->release(session);
    ASSERT_TRUE(again.stale());
    const auto empty = again.remake();
    EXPECT_EQ(empty.values.size(), 3U);
    EXPECT_TRUE(empty.trees.empty());
}

TEST_F(SessionTreeTest, ItsEventsAreListedByWhatTheyListenTo)
{
    const auto window = std::make_shared<ScriptedWindow>(640, 480);
    const auto bind = [&](IO::Keys key) { events->add_event(std::make_shared<Vruta::Event>(Kriya::key_pressed(window, key, [] { }))); };
    bind(IO::Keys::A);
    sessions->open(session);
    bind(IO::Keys::B);
    const auto tree = tree_of(session);
    const auto* listed = session_below(tree, "events");
    ASSERT_NE(listed, nullptr);
    ASSERT_EQ(listed->trees.size(), 1U);
    ASSERT_EQ(listed->trees.front().values.size(), 1U) << "only its own";
    EXPECT_EQ(listed->trees.front().values.front().text(), "B");
    bind(IO::Keys::C);
    EXPECT_TRUE(tree.stale());
}

TEST_F(SessionTreeTest, NeitherTheSessionNorItsManagerIsKept)
{
    add_node();
    const auto tree = tree_of(session);
    const std::weak_ptr<Core::Session> gone = session;
    sessions->remove(session);
    session.reset();
    EXPECT_TRUE(gone.expired());
    EXPECT_FALSE(tree.stale());
    EXPECT_EQ(session_text(tree, "code"), "");
    EXPECT_TRUE(tree.remake().name.empty());
}

}
