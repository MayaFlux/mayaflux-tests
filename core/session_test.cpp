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

TEST_F(SessionTest, WhatIsRegisteredBelongsToTheOneOpenedLastAndTheOneBeforeGoesOn)
{
    const auto other = sessions.create_session("second");
    sessions.open(session);
    const auto first = add_node();
    sessions.open(other);
    EXPECT_EQ(sessions.active_session(), other);
    const auto theirs = add_node();
    sessions.close(other);
    EXPECT_EQ(sessions.active_session(), session);
    const auto second = add_node();
    sessions.close(session);
    EXPECT_EQ(sessions.active_session(), nullptr);

    EXPECT_EQ(sessions.all_sessions(), (std::vector { session, other }));
    EXPECT_EQ(session->size(), 2U);
    EXPECT_EQ(other->size(), 1U);
    sessions.release(session);
    EXPECT_FALSE(graph->is_node_registered(first));
    EXPECT_FALSE(graph->is_node_registered(second));
    EXPECT_TRUE(graph->is_node_registered(theirs));
}

TEST_F(SessionTest, ClosingTheOuterOneLeavesTheInnerOneOpen)
{
    const auto other = sessions.create_session("second");
    sessions.open(session);
    add_node();
    sessions.open(other);
    add_node();
    sessions.close(session);
    EXPECT_EQ(sessions.active_session(), other);
    add_node();
    sessions.close(other);

    EXPECT_EQ(sessions.active_session(), nullptr);
    EXPECT_EQ(session->size(), 1U);
    EXPECT_EQ(other->size(), 2U);
}

TEST_F(SessionTest, ANodeReleasedAndRegisteredAgainInsideAnOpenSessionIsFoundAgain)
{
    const auto other = sessions.create_session("second");
    const auto node = std::make_shared<Nodes::Constant>(1.0);
    other->add([this, node] { graph->add_to_root(node, NodeToken::AUDIO_RATE, 0); });

    sessions.open(session);
    for (int round = 0; round < 3; ++round) {
        sessions.run(other);
        EXPECT_EQ(other->size(), 1U) << round;
        sessions.release(other);
        EXPECT_FALSE(graph->is_node_registered(node)) << round;
    }
    sessions.close(session);
    EXPECT_EQ(session->size(), 0U);
}

TEST_F(SessionTest, CodeRunsInOrderOnceUntilTheNextRelease)
{
    std::string ran;
    session->add([&] { ran += 'a'; add_node(); });
    session->add({});
    session->add([&] { ran += 'b'; add_node(); });
    EXPECT_EQ(ran, "");

    sessions.run(session);
    sessions.run(session);
    EXPECT_EQ(ran, "ab");
    EXPECT_EQ(session->size(), 2U);
    EXPECT_EQ(sessions.active_session(), nullptr);

    session->add([&] { ran += 'c'; add_node(); });
    sessions.run(session);
    EXPECT_EQ(ran, "abc");
    EXPECT_EQ(session->size(), 3U);

    sessions.release(session);
    EXPECT_TRUE(graph->get_registered_nodes().empty());
    sessions.run(session);
    EXPECT_EQ(ran, "abcabc");
    EXPECT_EQ(session->size(), 3U);
}

TEST_F(SessionTest, WhatAMutableFunctionCapturedByValueStartsAsItWasAdded)
{
    std::vector<int> seen;
    session->add([&seen, count = 0]() mutable { seen.push_back(++count); });
    for (int round = 0; round < 3; ++round) {
        sessions.run(session);
        sessions.release(session);
    }
    EXPECT_EQ(seen, (std::vector { 1, 1, 1 }));
}

TEST_F(SessionTest, AFunctionThatThrowsTakesOnlyItsOwnWithIt)
{
    bool fail = true;
    const auto inner = sessions.create_session("inner");
    inner->add([this] { add_node(); });
    session->add([this] { add_node(); });
    session->add([&] {
        add_node();
        sessions.run(inner);
        sessions.open(sessions.create_session("left open"));
        add_node();
        sessions.close(sessions.active_session());
        add_node();
        if (fail) {
            throw std::runtime_error("half way");
        }
    });

    EXPECT_THROW(sessions.run(session), std::runtime_error);
    EXPECT_EQ(sessions.active_session(), nullptr);
    EXPECT_EQ(session->size(), 1U);
    EXPECT_EQ(inner->size(), 1U);
    EXPECT_EQ(graph->get_registered_nodes().size(), 3U);

    fail = false;
    sessions.run(session);
    EXPECT_EQ(session->size(), 3U) << "the first function did not run again";
}

TEST_F(SessionTest, WhatAFunctionLeavesOpenIsClosedAndTheOuterSessionGoesOn)
{
    const auto left = sessions.create_session("left open");
    session->add([&] {
        EXPECT_EQ(sessions.active_session(), session);
        sessions.open(left);
        add_node();
    });
    const auto outer = sessions.create_session("outer");
    sessions.open(outer);
    sessions.run(session);
    EXPECT_EQ(sessions.active_session(), outer);
    add_node();
    sessions.close(outer);

    EXPECT_EQ(left->size(), 1U);
    EXPECT_EQ(session->size(), 0U);
    EXPECT_EQ(outer->size(), 1U);
}

TEST_F(SessionTest, CodeThatRunsReleasesOrAddsToItsOwnSession)
{
    int first = 0;
    int second = 0;
    int late = 0;
    bool release = true;
    session->add([&] {
        ++first;
        add_node();
        sessions.run(session);
        if (release) {
            sessions.release(session);
        } else {
            session->add([&late] { ++late; });
        }
    });
    session->add([&second] { ++second; });

    sessions.run(session);
    EXPECT_EQ(first, 1);
    EXPECT_EQ(second, 0) << "a release ends the run";
    EXPECT_TRUE(graph->get_registered_nodes().empty());
    EXPECT_EQ(sessions.active_session(), nullptr);

    release = false;
    sessions.run(session);
    EXPECT_EQ(first, 2);
    EXPECT_EQ(second, 1);
    EXPECT_EQ(late, 1);
}

TEST_F(SessionTest, CodeThatEndsItsOwnSessionLeavesNothingOpen)
{
    const auto left = sessions.create_session("left open");
    const auto outer = sessions.create_session("outer");
    for (const bool release : { true, false }) {
        const auto ends = sessions.create_session("ends");
        ends->add([&, ends = ends.get()] {
            add_node();
            const auto self = sessions.active_session();
            ASSERT_EQ(self.get(), ends);
            if (release) {
                sessions.release(self);
            } else {
                sessions.close(self);
            }
            EXPECT_EQ(sessions.active_session(), outer);
            sessions.open(left);
        });
        sessions.open(outer);
        sessions.run(ends);
        EXPECT_EQ(sessions.active_session(), outer) << release;
        sessions.close(outer);
        EXPECT_EQ(sessions.active_session(), nullptr) << release;
        EXPECT_EQ(ends->size(), release ? 0U : 1U);
        EXPECT_EQ(left->size(), 0U);
        EXPECT_EQ(outer->size(), 0U);
    }
}

TEST_F(SessionTest, ReleasingTheOuterSessionFromInnerCodeKeepsTheInnerOne)
{
    const auto inner = sessions.create_session("inner");
    int after = 0;
    inner->add([&] {
        add_node();
        sessions.release(session);
        add_node();
    });
    inner->add([this] { add_node(); });
    session->add([&] {
        add_node();
        sessions.run(inner);
    });
    session->add([&after] { ++after; });

    sessions.run(session);

    EXPECT_EQ(sessions.active_session(), nullptr);
    EXPECT_EQ(session->size(), 0U);
    EXPECT_EQ(after, 0) << "the release ends the outer run";
    EXPECT_EQ(inner->size(), 3U);
    EXPECT_EQ(graph->get_registered_nodes().size(), 3U);
}

TEST_F(SessionTest, AnExceptionPassesThroughEverySessionThatRuns)
{
    const auto inner = sessions.create_session("inner");
    inner->add([this] { add_node(); });
    inner->add([this] {
        add_node();
        throw std::runtime_error("inner");
    });
    session->add([&] {
        add_node();
        sessions.run(inner);
    });
    const auto outside = add_node();

    for (int round = 0; round < 2; ++round) {
        EXPECT_THROW(sessions.run(session), std::runtime_error);
        EXPECT_EQ(sessions.active_session(), nullptr);
        EXPECT_EQ(session->size(), 0U) << round;
        EXPECT_EQ(inner->size(), 1U) << round;
        EXPECT_EQ(graph->get_registered_nodes().size(), 2U) << round;
    }
    EXPECT_TRUE(graph->is_node_registered(outside));
}

TEST_F(SessionTest, AFunctionThatThrowsLeavesWhatWasAddedByHand)
{
    session->add([this] {
        add_node();
        MayaFlux::state<SessionStage>().value = 9;
        throw std::runtime_error("half way");
    });
    sessions.open(session);
    const auto before = add_node();
    EXPECT_THROW(sessions.run(session), std::runtime_error);
    EXPECT_EQ(sessions.active_session(), session) << "it was opened by hand and is closed by hand";
    const auto after = add_node();
    sessions.close(session);

    EXPECT_EQ(session->size(), 2U);
    EXPECT_TRUE(graph->is_node_registered(before));
    EXPECT_TRUE(graph->is_node_registered(after));
    EXPECT_EQ(MayaFlux::state<SessionStage>().value, 1);
}

TEST_F(SessionTest, RunningAgainAfterAReleaseRestoresOneOfEachKind)
{
    const auto before = registered();
    int runs = 0;
    int heard = 0;
    session->add([&] { register_one_of_each(&runs, &heard); });

    sessions.run(session);
    const auto up = registered();
    const size_t listed = session->size();
    for (int round = 0; round < 3; ++round) {
        sessions.release(session);
        EXPECT_EQ(registered(), before) << round;
        sessions.run(session);
        EXPECT_EQ(registered(), up) << round;
        EXPECT_EQ(session->size(), listed) << round;
    }

    signal->signal(1);
    EXPECT_EQ(heard, 1) << "one listener, whatever ran before";
}

TEST_F(SessionTest, ReleasingAllFromInsideOneEndsEveryRunAndKeepsWhatIsOutside)
{
    sessions.release_all();
    const auto outside = add_node();
    const auto inner = sessions.create_session("inner");
    const auto by_hand = sessions.create_session("by hand");
    int after = 0;
    inner->add([&] {
        add_node();
        sessions.release_all();
    });
    inner->add([&after] { ++after; });
    session->add([&] {
        add_node();
        sessions.run(inner);
    });
    session->add([&after] { ++after; });
    sessions.open(by_hand);
    add_node();

    sessions.run(session);

    EXPECT_EQ(after, 0);
    EXPECT_EQ(sessions.active_session(), nullptr);
    EXPECT_EQ(graph->get_registered_nodes(), std::vector { outside });
    EXPECT_EQ(sessions.all_sessions(), (std::vector { session, inner, by_hand })) << "released, not removed";
    for (const auto& each : sessions.all_sessions()) {
        EXPECT_EQ(each->size(), 0U) << each->name();
    }
}

TEST_F(SessionTest, ARemovedSessionCanBeFilledAgain)
{
    int removed = 0;
    session->add([&] {
        ++removed;
        add_node();
    });
    sessions.run(session);
    sessions.open(session);
    add_node();

    sessions.remove(session);
    EXPECT_EQ(sessions.active_session(), nullptr);
    EXPECT_TRUE(sessions.all_sessions().empty());
    EXPECT_TRUE(graph->get_registered_nodes().empty());
    sessions.remove(session);

    session->add([this] { add_node(); });
    sessions.run(session);
    EXPECT_EQ(removed, 1);
    EXPECT_EQ(session->size(), 1U);
    EXPECT_EQ(sessions.all_sessions(), std::vector { session });
}

TEST_F(SessionTest, RemovingLetsGoOfTheCodeAlsoWhenItHoldsItsSession)
{
    auto captured = std::make_shared<int>(1);
    const std::weak_ptr<int> held = captured;
    auto looped = sessions.create_session("looped");
    const std::weak_ptr<Core::Session> gone = looped;
    looped->add([this, captured, looped] {
        add_node();
        sessions.remove(looped);
    });
    captured.reset();

    sessions.release(looped);
    EXPECT_FALSE(held.expired()) << "a release keeps the code";
    sessions.run(looped);
    looped.reset();

    EXPECT_TRUE(held.expired());
    EXPECT_TRUE(gone.expired());
    EXPECT_TRUE(graph->get_registered_nodes().empty());
    EXPECT_EQ(sessions.all_sessions(), std::vector { session });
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
    sessions.run(nullptr);
    sessions.remove(nullptr);
    EXPECT_EQ(sessions.registered(nullptr).size(), 0U);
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

TEST_F(SessionTest, WhatASessionHasNowIsNotWhatItLists)
{
    sessions.open(session);
    const auto stays = add_node();
    const auto goes = add_node();
    EXPECT_EQ(session->size(), 0U);
    EXPECT_EQ(sessions.registered(session).nodes.size(), 2U) << "it is open and not listed yet";

    graph->remove_from_root(goes, NodeToken::AUDIO_RATE, 0);
    EXPECT_EQ(sessions.registered(session).nodes.size(), 1U);
    const auto late = add_node();
    sessions.close(session);
    graph->remove_from_root(late, NodeToken::AUDIO_RATE, 0);

    EXPECT_EQ(session->size(), 2U);
    const auto now = sessions.registered(session);
    ASSERT_EQ(now.size(), 1U);
    EXPECT_EQ(now.nodes.front().object.lock(), stays);
    sessions.release(session);
    EXPECT_EQ(sessions.registered(session).size(), 0U);
}

TEST_F(SessionTest, EverythingIsOutsideOrOfASessionAtEachStage)
{
    int runs = 0;
    int heard = 0;
    const auto inner = sessions.create_session("inner");
    const auto adds_up = [&](const char* stage) {
        EXPECT_EQ(sessions.registered().size(),
            sessions.outside().size() + sessions.registered(session).size() + sessions.registered(inner).size())
            << stage;
    };

    register_one_of_each(&runs, &heard);
    const size_t before = sessions.registered().size();
    EXPECT_GT(before, 0U);
    EXPECT_EQ(sessions.outside().size(), before);

    sessions.open(session);
    register_one_of_each(&runs, &heard);
    adds_up("open");
    const size_t of_outer = sessions.registered(session).size();
    EXPECT_GT(of_outer, 0U);
    sessions.open(inner);
    register_one_of_each(&runs, &heard);
    adds_up("nested");
    EXPECT_GT(sessions.registered(inner).size(), 0U);
    EXPECT_EQ(sessions.registered(session).size(), of_outer) << "the outer one gets nothing meanwhile";
    sessions.close(inner);
    add_node();
    adds_up("outer again");
    EXPECT_EQ(sessions.registered(session).size(), of_outer + 1);
    sessions.close(session);
    adds_up("closed");
    sessions.release(session);
    adds_up("released");
    sessions.release(inner);
    EXPECT_EQ(sessions.outside().size(), sessions.registered().size());
    EXPECT_EQ(sessions.registered().events.size(), 1U);
}

TEST_F(SessionTest, AnObjectOfAnyKindIsFoundInEachSessionThatHasIt)
{
    const auto other = sessions.create_session("second");
    using Having = std::vector<std::shared_ptr<Core::Session>>;
    const auto outside = add_node();
    int count = 0;

    sessions.open(session);
    const auto node = add_node(0);
    const auto buffer = add_buffer();
    const auto task = add_task(&count);
    const auto event = add_event(&count);
    const auto fabric = gallery->create_fabric("loose");
    const auto stored = MayaFlux::store(std::make_shared<int>(5));
    EXPECT_EQ(sessions.sessions_with(node), Having { session }) << "while it is open";
    sessions.open(other);
    graph->add_to_root(node, NodeToken::AUDIO_RATE, 3);
    EXPECT_EQ(sessions.sessions_with(node), (Having { session, other }));
    sessions.close(other);
    sessions.close(session);

    for (const std::shared_ptr<const void>& object : std::initializer_list<std::shared_ptr<const void>> { buffer, task, event, fabric, stored }) {
        EXPECT_EQ(sessions.sessions_with(object), Having { session });
    }
    EXPECT_EQ(sessions.sessions_with(outside), Having {});
    EXPECT_EQ(sessions.sessions_with(std::make_shared<int>(5)), Having {});
    EXPECT_EQ(sessions.sessions_with(nullptr), Having {});

    graph->remove_from_root(node, NodeToken::AUDIO_RATE, 0);
    EXPECT_EQ(sessions.sessions_with(node), Having { other }) << "it is still on the other channel";
    const auto now = sessions.registered(other);
    ASSERT_EQ(now.nodes.size(), 1U);
    EXPECT_EQ(now.nodes.front().channel(), 3U);
    EXPECT_EQ(now.nodes.front().token<NodeToken>(), NodeToken::AUDIO_RATE);
}

TEST_F(SessionTest, LookingChangesNothingAndHoldsNothingAlive)
{
    sessions.open(session);
    std::weak_ptr<Buffers::AudioBuffer> gone;
    const auto node = add_node();
    const auto look = [&] {
        for (int i = 0; i < 3; ++i) {
            (void)sessions.registered();
            (void)sessions.registered(session);
            (void)sessions.outside();
            (void)sessions.sessions_with(node);
            (void)sessions.open_sessions();
        }
    };
    look();
    EXPECT_EQ(session->size(), 0U);
    gone = add_buffer();
    const auto seen = sessions.registered(session);
    ASSERT_EQ(seen.audio_buffers.size(), 1U);
    buffers->remove_buffer(gone.lock(), BufferToken::AUDIO_BACKEND, 0);
    EXPECT_TRUE(gone.expired());
    look();
    sessions.close(session);
    EXPECT_EQ(session->size(), 1U);
    look();
    sessions.release(session);
    EXPECT_FALSE(graph->is_node_registered(node));
}

TEST_F(SessionTest, OpeningsAndCodeAreCounted)
{
    using Openings = std::vector<std::shared_ptr<Core::Session>>;
    const auto outer = sessions.create_session("outer");
    Openings during;
    bool fail = true;
    session->add([&] { during = sessions.open_sessions(); });
    session->add([&] {
        if (fail) {
            throw std::runtime_error("half way");
        }
    });
    EXPECT_EQ(session->code_size(), 2U);
    EXPECT_EQ(session->code_ran(), 0U);

    sessions.open(session);
    sessions.open(outer);
    EXPECT_THROW(sessions.run(session), std::runtime_error);
    EXPECT_EQ(during, (Openings { session, outer, session }));
    EXPECT_EQ(session->code_ran(), 1U);
    fail = false;
    sessions.run(session);
    EXPECT_EQ(session->code_ran(), 2U);
    EXPECT_EQ(sessions.open_sessions(), (Openings { session, outer }));

    sessions.release(session);
    EXPECT_EQ(sessions.open_sessions(), Openings { outer });
    EXPECT_EQ(session->code_size(), 2U);
    EXPECT_EQ(session->code_ran(), 0U);
    sessions.remove(session);
    EXPECT_EQ(session->code_size(), 0U);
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

    EXPECT_EQ(sessions.registered(session).size(), 1U);
    EXPECT_TRUE(sessions.registered().nodes.empty());
    sessions.release(session);
    EXPECT_TRUE(stored.expired());
}

} // namespace MayaFlux::Test
