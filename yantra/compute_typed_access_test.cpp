#include "../support/test_metadata.hpp"

#include "MayaFlux/Yantra/ComputePipeline.hpp"
#include "MayaFlux/Yantra/Transformers/MathematicalTransformer.hpp"
#include "MayaFlux/Yantra/Transformers/TemporalTransformer.hpp"

#include <gtest/gtest.h>

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using namespace Yantra;

    using Gain = MathematicalTransformer<>;
    using Time = TemporalTransformer<>;
    using GainConfig = MathematicalTransformerConfig;
    using Pipeline = ComputationPipeline<>;
    using Operation = Pipeline::Operation;
    using Rule = ComputationGrammar::Rule;

    std::shared_ptr<Gain> gain(double factor)
    {
        GainConfig config;
        config.gain_factor = factor;
        return std::make_shared<Gain>(config);
    }

    double factor_of(const std::shared_ptr<Gain>& operation)
    {
        return operation->config<GainConfig>().gain_factor;
    }

    void add_gain_rule(ComputationGrammar& grammar, const std::string& name, int priority,
        const std::shared_ptr<Gain>& operation)
    {
        grammar.create_rule(name).with_priority(priority).uses(operation).build();
    }

}

TEST(PipelineTypedAccessTest, UnnamedAndRepeatedStagesAreAddressedByTypeAndInstance)
{
    auto pipeline = std::make_shared<Pipeline>();
    const auto first = gain(1.0);
    const auto second = gain(2.0);
    pipeline->add_operation(first).add_operation(second);

    EXPECT_EQ(pipeline->get_operation<Gain>(), first);
    EXPECT_EQ(pipeline->get_operation<Time>(), nullptr);
    EXPECT_FALSE(pipeline->configure_operation<Time>([](const auto&) { FAIL(); }));

    EXPECT_TRUE(pipeline->remove_operation(second));
    EXPECT_FALSE(pipeline->remove_operation(second));
    ASSERT_EQ(pipeline->operations().size(), 1U);
    EXPECT_EQ(pipeline->operations().front().first, first);
}

TEST(MatrixTypedAccessTest, ATypeAnswersOnlyWhileItNamesOneOperation)
{
    auto matrix = ComputeMatrix::create();
    const auto first = gain(1.0);
    matrix->add_operation("a", first);

    EXPECT_EQ(matrix->get_operation<Gain>(), first);
    EXPECT_EQ(matrix->operation_type("a"), std::type_index(typeid(Gain)));
    EXPECT_EQ(matrix->operation_type("missing"), std::nullopt);

    matrix->add_operation("b", gain(2.0));
    EXPECT_EQ(matrix->get_operation<Gain>(), nullptr);
    EXPECT_EQ(matrix->list_operations<Gain>().size(), 2U);
    EXPECT_TRUE(matrix->list_operations<Time>().empty());

    EXPECT_EQ(matrix->remove_operations<Gain>(), 2U);
    EXPECT_TRUE(matrix->list_operations().empty());
}

TEST(GrammarTypedAccessTest, ARuleHandsBackItsOperationOnlyAsTheTypeItWasGiven)
{
    ComputationGrammar grammar;
    const auto operation = gain(1.0);
    add_gain_rule(grammar, "typed", 10, operation);
    grammar.create_rule("callable")
        .targets_operation<Gain>()
        .executes([](const std::any& input, const ExecutionContext&) { return input; })
        .build();
    grammar.create_rule("overridden")
        .uses(gain(1.0))
        .executes([](const std::any& input, const ExecutionContext&) { return input; })
        .build();

    const Rule* typed = grammar.find_rule<Gain>();
    ASSERT_NE(typed, nullptr);
    EXPECT_EQ(typed->name, "typed");
    EXPECT_EQ(typed->operation<Gain>(), operation);
    EXPECT_EQ(typed->operation<Operation>(), nullptr);
    EXPECT_EQ(typed->operation<Time>(), nullptr);

    EXPECT_EQ(grammar.find_rule("callable")->operation<Gain>(), nullptr);
    EXPECT_EQ(grammar.find_rule("overridden")->operation<Gain>(), nullptr);
    EXPECT_EQ(grammar.find_rule("missing"), nullptr);
}

TEST(GrammarTypedAccessTest, ARuleBuiltFromTheRegistryHoldsTheOperationItRuns)
{
    const auto grammar = ComputationGrammar::assemble(MathematicalOperation::GAIN);

    ASSERT_EQ(grammar->get_rule_count(), 1U);
    EXPECT_NE(grammar->rules().front().operation<Gain>(), nullptr);
}

TEST(GrammarTypedAccessTest, APriorityMovesARuleAndForeignRulesAreRefused)
{
    ComputationGrammar grammar;
    add_gain_rule(grammar, "high", 20, gain(1.0));
    add_gain_rule(grammar, "low", 10, gain(2.0));

    EXPECT_TRUE(grammar.set_priority(*grammar.find_rule("low"), 30));
    EXPECT_EQ(grammar.get_all_rule_names(), (std::vector<std::string> { "low", "high" }));
    EXPECT_EQ(factor_of(grammar.rules().front().operation<Gain>()), 2.0);

    const Rule copy = grammar.rules().front();
    EXPECT_FALSE(grammar.set_priority(copy, 1));
    EXPECT_FALSE(grammar.remove_rule(copy));
    EXPECT_EQ(grammar.get_rule_count(), 2U);

    EXPECT_TRUE(grammar.remove_rule(grammar.rules().front()));
    EXPECT_EQ(grammar.get_all_rule_names(), (std::vector<std::string> { "high" }));
}

}
