#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Nodes/Conduit/NodeChain.hpp"
#include "MayaFlux/Nodes/Conduit/NodeCombine.hpp"
#include "MayaFlux/Nodes/Generators/Polynomial.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"

#include "MayaFlux/MayaFlux.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Nodes::Node;
    using Nodes::NodeBinaryOpSemantics;
    using Nodes::NodeChainSemantics;
    using Nodes::NodeState;
    using Nodes::Generator::Polynomial;
    using NodePtr = std::shared_ptr<Node>;
    using Token = Nodes::ProcessingToken;

    constexpr auto k_audio = Token::AUDIO_RATE;
    constexpr auto k_frames = Token::VISUAL_RATE;
    constexpr int k_samples_a_frame = 20;

    /** A source that counts its runs and gives a value of its own. */
    struct Source {
        explicit Source(double value)
            : node(std::make_shared<Polynomial>([runs = runs, value](double) { ++*runs; return value; }))
        {
        }

        std::shared_ptr<std::atomic<int>> runs = std::make_shared<std::atomic<int>>(0);
        std::shared_ptr<Polynomial> node;
    };

    Nodes::RootNode& root(Token token, uint32_t channel = 0)
    {
        return MayaFlux::get_node_graph_manager()->get_root_node(token, channel);
    }

    double sample() { return root(k_audio).process_sample(); }
    void frame() { root(k_frames).process_frame(); }

    void settle()
    {
        frame();
        sample();
    }

    int64_t places(const NodePtr& node, Token token, uint32_t channel = 0)
    {
        return std::ranges::count(root(token, channel).nodes(), node);
    }

    bool active(const NodePtr& node)
    {
        return (node->m_state.load() & NodeState::ACTIVE) != 0;
    }

    enum class Op : uint8_t {
        SUM,
        PRODUCT,
        CHAIN
    };

    NodePtr combine(Op op, const NodePtr& lhs, const NodePtr& rhs)
    {
        switch (op) {
        case Op::SUM:
            return lhs + rhs;
        case Op::PRODUCT:
            return lhs * rhs;
        case Op::CHAIN:
        default:
            return lhs >> rhs;
        }
    }

    struct Placement {
        const char* name;
        std::optional<Token> lhs;
        std::optional<Token> rhs;
        Token result;
    };

    const std::vector<Placement> k_placements {
        { "BothAudio", k_audio, k_audio, k_audio },
        { "BothFrames", k_frames, k_frames, k_frames },
        { "AudioAndFrames", k_audio, k_frames, k_audio },
        { "FramesAndAudio", k_frames, k_audio, k_audio },
        { "AudioAndNone", k_audio, std::nullopt, k_audio },
        { "NoneAndAudio", std::nullopt, k_audio, k_audio },
        { "FramesAndNone", k_frames, std::nullopt, k_frames },
        { "NoneAndFrames", std::nullopt, k_frames, k_frames },
        { "Neither", std::nullopt, std::nullopt, k_audio },
    };

    struct Rule {
        const char* name;
        Op op;
        NodeBinaryOpSemantics binary;
        NodeChainSemantics chain;
        bool keeps_lhs;
        bool keeps_rhs;
    };

    const std::vector<Rule> k_rules {
        { "SumReplace", Op::SUM, NodeBinaryOpSemantics::REPLACE, NodeChainSemantics::REPLACE_TARGET, false, false },
        { "SumKeep", Op::SUM, NodeBinaryOpSemantics::KEEP, NodeChainSemantics::REPLACE_TARGET, true, true },
        { "ProductReplace", Op::PRODUCT, NodeBinaryOpSemantics::REPLACE, NodeChainSemantics::REPLACE_TARGET, false, false },
        { "ProductKeep", Op::PRODUCT, NodeBinaryOpSemantics::KEEP, NodeChainSemantics::REPLACE_TARGET, true, true },
        { "ChainReplaceTarget", Op::CHAIN, NodeBinaryOpSemantics::REPLACE, NodeChainSemantics::REPLACE_TARGET, true, false },
        { "ChainOnly", Op::CHAIN, NodeBinaryOpSemantics::REPLACE, NodeChainSemantics::ONLY_CHAIN, false, false },
        { "ChainPreserveBoth", Op::CHAIN, NodeBinaryOpSemantics::REPLACE, NodeChainSemantics::PRESERVE_BOTH, true, true },
    };

    class NodeOperatorTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            MayaFlux::End();
            MayaFlux::Init(48000, 512, 2, 0);
        }

        void TearDown() override { MayaFlux::End(); }

        static void use(const Rule& rule)
        {
            Nodes::NodeConfig config;
            config.binary_op_semantics = rule.binary;
            config.chain_semantics = rule.chain;
            MayaFlux::get_node_graph_manager()->set_node_config(config);
        }

        static void put(const NodePtr& node, std::optional<Token> token)
        {
            if (token == k_audio) {
                node | Audio[0];
            } else if (token == k_frames) {
                node | Graphics;
            }
        }

        Source a { 3.0 };
        Source b { 5.0 };
    };

    class NodeOperatorPlacementTest
        : public NodeOperatorTest,
          public ::testing::WithParamInterface<std::tuple<Rule, Placement, bool>> {
    protected:
        void SetUp() override
        {
            NodeOperatorTest::SetUp();
            use(rule());
            put(a.node, placement().lhs);
            put(b.node, placement().rhs);
            if (std::get<2>(GetParam())) {
                settle();
            }
            result = combine(rule().op, a.node, b.node);
        }

        static const Rule& rule() { return std::get<0>(GetParam()); }
        static const Placement& placement() { return std::get<1>(GetParam()); }

        static void expect_operand(const NodePtr& node, std::optional<Token> own, bool kept)
        {
            const bool stays = own && (kept || *own != placement().result);
            EXPECT_EQ(places(node, k_audio), stays && *own == k_audio ? 1 : 0);
            EXPECT_EQ(places(node, k_frames), stays && *own == k_frames ? 1 : 0);
            EXPECT_EQ(active(node), stays);
        }

        /** Runs an operand should have when it and the result are in one graph. */
        static int runs_expected(std::optional<Token> own, int samples, int frames)
        {
            return own.value_or(placement().result) == k_audio ? samples : frames;
        }

        NodePtr result;
    };

    TEST_P(NodeOperatorPlacementTest, TheResultIsWhereItsOperandsAreAndNowhereElse)
    {
        settle();
        settle();

        EXPECT_EQ(places(result, placement().result), 1);
        EXPECT_EQ(places(result, placement().result == k_audio ? k_frames : k_audio), 0);
        EXPECT_TRUE(active(result));
    }

    TEST_P(NodeOperatorPlacementTest, TheConfiguredSemanticsActOnOperandsOfTheSameTokenOnly)
    {
        for (int i = 0; i < 4; ++i) {
            settle();
        }

        expect_operand(a.node, placement().lhs, rule().keeps_lhs);
        expect_operand(b.node, placement().rhs, rule().keeps_rhs);
    }

    TEST_P(NodeOperatorPlacementTest, EveryOperandRunsOnceWithItsResult)
    {
        if (placement().lhs && placement().rhs && *placement().lhs != *placement().rhs) {
            GTEST_SKIP() << "the operands are in two graphs";
        }
        settle();
        settle();
        *a.runs = 0;
        *b.runs = 0;

        constexpr int frames = 5;
        for (int f = 0; f < frames; ++f) {
            frame();
            for (int s = 0; s < k_samples_a_frame; ++s) {
                sample();
            }
        }

        const int samples = frames * k_samples_a_frame;
        EXPECT_EQ(a.runs->load(), runs_expected(placement().lhs, samples, frames));
        if (rule().op != Op::CHAIN || !placement().rhs || *placement().rhs == placement().result) {
            EXPECT_EQ(b.runs->load(), runs_expected(placement().rhs, samples, frames));
        }
    }

    TEST_P(NodeOperatorPlacementTest, TheResultHasTheValueOfItsOperands)
    {
        settle();
        settle();

        if (rule().op != Op::CHAIN) {
            EXPECT_DOUBLE_EQ(result->get_last_output(), rule().op == Op::SUM ? 8.0 : 15.0);
        } else if (!rule().keeps_rhs && !(placement().rhs && *placement().rhs != placement().result)) {
            EXPECT_DOUBLE_EQ(result->get_last_output(), 5.0);
        }
    }

    TEST_P(NodeOperatorPlacementTest, PlacingTheResultWhereItIsAgainChangesNothing)
    {
        settle();
        put(result, placement().result);
        settle();
        settle();

        EXPECT_EQ(places(result, placement().result), 1);
        EXPECT_EQ(places(result, placement().result == k_audio ? k_frames : k_audio), 0);
        EXPECT_TRUE(active(result));
        EXPECT_EQ(result->m_registered_token.load(), placement().result);
    }

    INSTANTIATE_TEST_SUITE_P(Rules, NodeOperatorPlacementTest,
        ::testing::Combine(::testing::ValuesIn(k_rules), ::testing::ValuesIn(k_placements), ::testing::Bool()),
        [](const auto& info) {
            return std::string(std::get<0>(info.param).name) + std::get<1>(info.param).name
                + (std::get<2>(info.param) ? "Running" : "New");
        });

    TEST_F(NodeOperatorTest, APipedSumOfNodesOnFramesNeverReachesTheSpeakers)
    {
        a.node | Graphics;
        b.node | Graphics;
        auto sum = (a.node + b.node) | Graphics;

        for (int i = 0; i < 10; ++i) {
            frame();
            for (int s = 0; s < k_samples_a_frame; ++s) {
                ASSERT_EQ(sample(), 0.0);
            }
        }

        EXPECT_DOUBLE_EQ(sum->get_last_output(), 8.0);
        EXPECT_EQ(a.runs->load(), 10);
        EXPECT_EQ(b.runs->load(), 10);
    }

    TEST_F(NodeOperatorTest, ASumOfNodesOnAudioMayAlsoBePutOnFrames)
    {
        a.node | Audio[0];
        b.node | Audio[0];
        auto sum = (a.node + b.node) | Graphics;
        settle();

        EXPECT_EQ(places(sum, k_audio), 1);
        EXPECT_EQ(places(sum, k_frames), 1);
        EXPECT_NE(sample(), 0.0);
    }

    TEST_F(NodeOperatorTest, NestedOperationsStayOnFrames)
    {
        Source c { 2.0 };
        a.node | Graphics;
        b.node | Graphics;
        c.node | Graphics;
        auto result = a.node * b.node + c.node;

        for (int i = 0; i < 4; ++i) {
            settle();
        }

        EXPECT_EQ(places(result, k_frames), 1);
        EXPECT_EQ(places(result, k_audio), 0);
        EXPECT_EQ(root(k_frames).get_node_size(), 1U);
        EXPECT_DOUBLE_EQ(result->get_last_output(), 17.0);
        EXPECT_EQ(a.runs->load(), 4);
        EXPECT_EQ(c.runs->load(), 4);
    }

    TEST_F(NodeOperatorTest, AChainThatGrowsStaysOnFrames)
    {
        Source c { 2.0 };
        a.node | Graphics;
        b.node | Graphics;
        c.node | Graphics;
        auto chain = a.node >> b.node;
        settle();
        chain = chain >> c.node;
        settle();
        settle();

        EXPECT_EQ(places(chain, k_frames), 1);
        EXPECT_EQ(places(chain, k_audio), 0);
        EXPECT_EQ(places(b.node, k_frames), 0);
        EXPECT_EQ(places(c.node, k_frames), 0);
        EXPECT_DOUBLE_EQ(chain->get_last_output(), 2.0);
    }

    TEST_F(NodeOperatorTest, ANodePutBeforeAChainOnFramesStaysOnFrames)
    {
        Source c { 2.0 };
        b.node | Graphics;
        c.node | Graphics;
        auto chain = a.node >> (b.node >> c.node);
        settle();
        settle();

        EXPECT_EQ(places(chain, k_frames), 1);
        EXPECT_EQ(places(chain, k_audio), 0);
    }

    TEST_F(NodeOperatorTest, AnOperandTakenOffOneOfItsChannelsIsStillReplacedOnTheOther)
    {
        a.node | Audio[{ 0, 1 }];
        settle();
        root(k_audio, 1).process_sample();
        MayaFlux::get_node_graph_manager()->remove_from_root(a.node, k_audio, 1);
        root(k_audio, 1).process_sample();

        auto sum = a.node + b.node;
        settle();
        settle();

        EXPECT_EQ(places(a.node, k_audio), 0);
        EXPECT_EQ(places(sum, k_audio), 1);
    }

    TEST_F(NodeOperatorTest, AMissingOperandIsRefused)
    {
        const NodePtr none;

        EXPECT_THROW(a.node + none, std::invalid_argument);
        EXPECT_THROW(none * b.node, std::invalid_argument);
        EXPECT_THROW(a.node >> none, std::invalid_argument);
        EXPECT_THROW(none >> b.node, std::invalid_argument);
    }

}
}
