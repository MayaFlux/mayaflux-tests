#include "gtest/gtest.h"
#include "../support/frame_scheduler.hpp"
#include "../support/scripted_window.hpp"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Core/SessionManager.hpp"
#include "MayaFlux/Kriya/BroadcastEvents.hpp"
#include "MayaFlux/Kriya/InputEvents.hpp"
#include "MayaFlux/Kriya/Tasks.hpp"
#include "MayaFlux/Nexus/Gallery.hpp"
#include "MayaFlux/Nexus/Tapestry.hpp"
#include "MayaFlux/Nodes/Conduit/Constant.hpp"
#include "MayaFlux/Nodes/Network/NodeNetwork.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"
#include "MayaFlux/Transitive/Facet/State.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using NodeToken = Nodes::ProcessingToken;
    using BufferToken = Buffers::ProcessingToken;

    struct SessionStage {
        int value { 1 };
    };

    struct SessionOther {
        int value { 2 };
    };

    class SilentNetwork : public Nodes::Network::NodeNetwork {
    public:
        explicit SilentNetwork(Nodes::Network::OutputMode mode) { set_output_mode(mode); }
        void process_batch(unsigned int) override { }
        [[nodiscard]] size_t get_node_count() const override { return 1; }
    };

    class SessionTest : public ::testing::Test {
    protected:
        void SetUp() override { MayaFlux::internal::cleanup_persistent_store(); }
        void TearDown() override { MayaFlux::internal::cleanup_persistent_store(); }

        std::shared_ptr<Nodes::Node> add_node(uint32_t channel = 0, NodeToken token = NodeToken::AUDIO_RATE)
        {
            auto node = std::make_shared<Nodes::Constant>(1.0);
            graph->add_to_root(node, token, channel);
            return node;
        }

        std::shared_ptr<Buffers::AudioBuffer> add_buffer(uint32_t channel = 0)
        {
            auto buffer = std::make_shared<Buffers::AudioBuffer>(channel, 64);
            buffers->add_buffer(buffer, BufferToken::AUDIO_BACKEND, channel);
            return buffer;
        }

        std::shared_ptr<Vruta::Routine> add_task(int* runs, Vruta::ProcessingToken token = Vruta::ProcessingToken::FRAME_ACCURATE)
        {
            auto task = Kriya::each_cycle([runs] { ++*runs; }, token);
            frames.scheduler->add_task(task);
            return task;
        }

        std::shared_ptr<Vruta::Event> add_event(int* heard, const std::string& name = "")
        {
            auto event = std::make_shared<Vruta::Event>(Kriya::on_signal(signal, [heard](int) { ++*heard; }));
            events->add_event(event, name);
            return event;
        }

        /** @brief Registers one of everything, as a program would, and lets go of it. */
        void register_one_of_each(int* runs, int* heard)
        {
            add_node();
            add_buffer();
            add_task(runs);
            add_event(heard);
            graph->add_network(std::make_shared<SilentNetwork>(Nodes::Network::OutputMode::AUDIO_SINK), NodeToken::AUDIO_RATE);
            graph->add_network(std::make_shared<SilentNetwork>(Nodes::Network::OutputMode::GRAPHICS_BIND), NodeToken::VISUAL_RATE);
            gallery->create_tapestry()->create_fabric("inner")->wire(std::make_shared<Nexus::Emitter>()).finalise();
            (void)gallery->create_fabric("loose");
            MayaFlux::store(std::make_shared<int>(5));
            MayaFlux::state<SessionStage>().value = 9;
        }

        /** @brief How much every manager and the store hold. */
        [[nodiscard]] std::vector<size_t> registered() const
        {
            return { graph->get_registered_nodes().size(),
                graph->get_networks(NodeToken::AUDIO_RATE).size() + graph->get_networks(NodeToken::VISUAL_RATE).size(),
                buffers->get_buffers(BufferToken::AUDIO_BACKEND, 0).size(),
                frames.scheduler->get_added_tasks().size(), events->get_all_events().size(),
                gallery->all_tapestries().size(), gallery->loose_fabrics().size(),
                MayaFlux::internal::held_objects().size(), MayaFlux::internal::held_states().size() };
        }

        FrameScheduler frames;
        std::shared_ptr<Vruta::BroadcastSource<int>> signal = std::make_shared<Vruta::BroadcastSource<int>>();
        std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
        std::shared_ptr<Nodes::NodeGraphManager> graph = std::make_shared<Nodes::NodeGraphManager>();
        std::shared_ptr<Buffers::BufferManager> buffers = std::make_shared<Buffers::BufferManager>();
        std::shared_ptr<Nexus::Gallery> gallery = std::make_shared<Nexus::Gallery>(frames.scheduler, events, buffers);
        Core::SessionManager sessions { frames.scheduler, events, graph, buffers, gallery };
        std::shared_ptr<Core::Session> session = sessions.create_session("first");
    };

} // namespace

TEST_F(SessionTest, ReleaseRemovesOneOfEachKindAndLeavesWhatWasThere)
{
    int outside_runs = 0;
    int unheard = 0;
    register_one_of_each(&outside_runs, &unheard);
    MayaFlux::internal::cleanup_persistent_store();
    MayaFlux::store(std::make_shared<int>(1));
    MayaFlux::state<SessionOther>().value = 7;
    const auto before = registered();

    int runs = 0;
    int heard = 0;
    signal = std::make_shared<Vruta::BroadcastSource<int>>();
    sessions.open(session);
    register_one_of_each(&runs, &heard);
    sessions.close(session);

    for (const auto [now, then] : std::views::zip(registered(), before)) {
        EXPECT_GT(now, then);
    }
    frames.tick(3);
    signal->signal(1);
    EXPECT_EQ(runs, 3) << "closing leaves it running";
    EXPECT_EQ(heard, 1);

    sessions.release(session);
    EXPECT_EQ(registered(), before);
    EXPECT_EQ(session->size(), 0U);
    EXPECT_EQ(MayaFlux::state<SessionOther>().value, 7);

    frames.tick(3);
    signal->signal(1);
    EXPECT_EQ(runs, 3);
    EXPECT_EQ(heard, 1);
    EXPECT_EQ(outside_runs, 6);
}

TEST_F(SessionTest, WhatIsRegisteredBeforeBetweenAndAfterStays)
{
    const auto before = add_node();
    sessions.open(session);
    const auto first = add_node();
    sessions.close(session);
    const auto between = add_node();
    sessions.open(session);
    const auto second = add_node();
    sessions.close(session);
    const auto after = add_node();
    EXPECT_EQ(session->size(), 2U);

    sessions.release(session);

    EXPECT_FALSE(graph->is_node_registered(first));
    EXPECT_FALSE(graph->is_node_registered(second));
    for (const auto& node : { before, between, after }) {
        EXPECT_TRUE(graph->is_node_registered(node));
    }
}

TEST_F(SessionTest, AnOldNodePutOnANewChannelOnlyLeavesThatChannel)
{
    const auto node = add_node(0);
    sessions.open(session);
    graph->add_to_root(node, NodeToken::AUDIO_RATE, 3);
    sessions.close(session);

    sessions.release(session);

    EXPECT_EQ(node->get_channel_mask().load(), 1U);
    EXPECT_TRUE(graph->is_node_registered(node));
}

TEST_F(SessionTest, AWorkerTaskAddedJustBeforeClosingIsReleased)
{
    for (int round = 0; round < 100; ++round) {
        std::atomic<int> runs { 0 };
        sessions.open(session);
        const std::weak_ptr<Vruta::Routine> task = [&] {
            auto made = Kriya::each_cycle([&runs] { ++runs; }, Vruta::ProcessingToken::CONDITIONAL);
            frames.scheduler->add_task(made);
            return made;
        }();
        sessions.close(session);
        ASSERT_EQ(session->size(), 1U) << round;
        sessions.release(session);
        while (!task.expired()) {
            std::this_thread::yield();
        }
    }
    EXPECT_TRUE(frames.scheduler->get_added_tasks().empty());
}

TEST_F(SessionTest, AStateIsFreshTheNextTimeAndOneFromOutsideIsShared)
{
    MayaFlux::state<SessionOther>().value = 40;
    for (int round = 0; round < 3; ++round) {
        sessions.open(session);
        EXPECT_EQ(MayaFlux::state<SessionStage>().value, 1);
        MayaFlux::state<SessionStage>().value = 100;
        ++MayaFlux::state<SessionOther>().value;
        sessions.close(session);
        sessions.release(session);
    }
    EXPECT_EQ(MayaFlux::state<SessionOther>().value, 43);
}

TEST_F(SessionTest, TwoSessionsHoldTheirOwnAndOneReadsTheStateOfTheOther)
{
    const auto other = sessions.create_session("second");
    sessions.open(session);
    const auto mine = add_node();
    MayaFlux::state<SessionStage>().value = 5;
    sessions.close(session);
    sessions.open(other);
    const auto theirs = add_node();
    EXPECT_EQ(MayaFlux::state<SessionStage>().value, 5);
    sessions.close(other);

    sessions.release(other);
    EXPECT_TRUE(graph->is_node_registered(mine));
    EXPECT_FALSE(graph->is_node_registered(theirs));
    EXPECT_EQ(MayaFlux::state<SessionStage>().value, 5);

    sessions.release(session);
    EXPECT_FALSE(graph->is_node_registered(mine));
}

TEST_F(SessionTest, OpeningAnotherClosesTheOneThatIsOpen)
{
    const auto other = sessions.create_session("second");
    sessions.open(session);
    const auto mine = add_node();
    sessions.open(other);
    EXPECT_EQ(sessions.active_session(), other);
    const auto theirs = add_node();
    sessions.close(session);
    EXPECT_EQ(sessions.active_session(), other) << "closing one that is not open does nothing";
    sessions.close(other);

    EXPECT_EQ(sessions.all_sessions(), (std::vector { session, other }));
    ASSERT_EQ(session->contents().nodes.size(), 1U);
    ASSERT_EQ(other->contents().nodes.size(), 1U);
    EXPECT_EQ(session->contents().nodes.front().object.lock(), mine);
    EXPECT_EQ(other->contents().nodes.front().object.lock(), theirs);
}

TEST_F(SessionTest, WhatIsAddedToAnOldFabricLeavesItAndTheFabricStays)
{
    const auto fabric = gallery->create_tapestry()->create_fabric("old");
    const auto stays = std::make_shared<Nexus::Emitter>();
    fabric->wire(stays).finalise();
    int fired = 0;
    sessions.open(session);
    const auto goes = std::make_shared<Nexus::Emitter>([&fired](const Nexus::InfluenceContext&) { ++fired; });
    fabric->wire(goes).on(signal).finalise();
    sessions.close(session);
    signal->signal(1);
    EXPECT_EQ(fired, 1);

    sessions.release(session);
    signal->signal(1);

    EXPECT_EQ(fired, 1);
    EXPECT_EQ(fabric->all_ids(), std::vector<uint32_t> { stays->id() });
}

TEST_F(SessionTest, WhatIsRemovedByHandOrEndsMeanwhileIsNoTrouble)
{
    int heard = 0;
    sessions.open(session);
    const auto node = add_node();
    const auto buffer = add_buffer();
    add_event(&heard, "gone");
    sessions.close(session);

    graph->remove_from_root(node, NodeToken::AUDIO_RATE, 0);
    buffers->remove_buffer(buffer, BufferToken::AUDIO_BACKEND, 0);
    events->cancel_event("gone");
    add_event(&heard, "gone");

    sessions.release(session);
    EXPECT_NE(events->get_event("gone"), nullptr) << "the name was taken by one from outside";
}

TEST_F(SessionTest, ASessionHoldsNothingAlive)
{
    sessions.open(session);
    const std::weak_ptr<Nodes::Node> node = add_node();
    sessions.close(session);
    graph->remove_from_root(node.lock(), NodeToken::AUDIO_RATE, 0);
    graph->get_root_node(NodeToken::AUDIO_RATE, 0).process_sample();
    EXPECT_TRUE(node.expired());
}

TEST_F(SessionTest, DestroyingTheManagerLeavesEverythingRunning)
{
    int runs = 0;
    {
        Core::SessionManager brief { frames.scheduler, events, graph, buffers };
        const auto held = brief.create_session();
        brief.open(held);
        add_task(&runs);
        brief.close(held);
    }
    frames.tick(2);
    EXPECT_EQ(runs, 2);
}

TEST_F(SessionTest, ASessionMadeByItselfIsKeptOnceOpened)
{
    const auto loose = std::make_shared<Core::Session>("loose");
    sessions.open(loose);
    const auto node = add_node();
    sessions.close(loose);
    sessions.open(loose);
    sessions.close(loose);

    EXPECT_EQ(sessions.all_sessions(), (std::vector { session, loose }));
    EXPECT_EQ(loose->size(), 1U);
    sessions.release(loose);
    EXPECT_FALSE(graph->is_node_registered(node));

    sessions.open(nullptr);
    sessions.close(nullptr);
    sessions.release(nullptr);
    EXPECT_EQ(sessions.active_session(), nullptr);
}

TEST_F(SessionTest, AnEventOfTheSessionReleasesItFromInside)
{
    int heard = 0;
    sessions.open(session);
    auto event = std::make_shared<Vruta::Event>(Kriya::on_signal(signal, [this, &heard](int) {
        ++heard;
        sessions.release(session);
    }));
    events->add_event(event);
    event.reset();
    add_node();
    sessions.close(session);

    signal->signal(1);
    signal->signal(1);

    EXPECT_EQ(heard, 1);
    EXPECT_TRUE(graph->get_registered_nodes().empty());
    EXPECT_TRUE(events->get_all_events().empty());
}

TEST_F(SessionTest, ClosingAWindowReleasesTheSessionOnceWhoeverListens)
{
    for (const bool own : { true, false }) {
        const auto window = std::make_shared<ScriptedWindow>(100, 100);
        int closed = 0;
        const auto listen = [&] {
            events->add_event(std::make_shared<Vruta::Event>(Kriya::window_closed(window, [&, own] {
                ++closed;
                ASSERT_LT(closed, 3) << "releasing led back here";
                sessions.release(session);
                if (closed == 1) {
                    window->close();
                }
            })));
        };
        if (!own) {
            listen();
        }
        sessions.open(session);
        if (own) {
            listen();
        }
        const auto node = add_node();
        sessions.close(session);

        window->close();

        EXPECT_EQ(closed, own ? 1 : 2) << "its own listener goes with it, one from outside hears a second close";
        EXPECT_EQ(session->size(), 0U);
        EXPECT_FALSE(graph->is_node_registered(node));
        events->terminate_all_events();
    }
}

TEST_F(SessionTest, CallsOutOfTurnDoNothingAndReleaseClosesFirst)
{
    sessions.close(session);
    sessions.release(session);
    EXPECT_EQ(sessions.active_session(), nullptr);

    sessions.open(session);
    const auto node = add_node();
    sessions.open(session);
    EXPECT_EQ(sessions.active_session(), session);
    sessions.release(session);
    EXPECT_EQ(sessions.active_session(), nullptr);
    EXPECT_FALSE(graph->is_node_registered(node));
}

TEST(SessionManagersTest, ManagersThatAreMissingOrGoneAreLeftOut)
{
    MayaFlux::internal::cleanup_persistent_store();
    auto graph = std::make_shared<Nodes::NodeGraphManager>();
    Core::SessionManager sessions { nullptr, nullptr, graph, nullptr };
    const auto session = sessions.create_session();
    sessions.open(session);
    const std::weak_ptr<int> stored = MayaFlux::store(std::make_shared<int>(3));
    graph->add_to_root(std::make_shared<Nodes::Constant>(1.0), NodeToken::AUDIO_RATE, 0);
    sessions.close(session);
    graph.reset();

    sessions.release(session);
    EXPECT_TRUE(stored.expired());
}

} // namespace MayaFlux::Test
