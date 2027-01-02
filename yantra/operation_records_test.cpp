#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Yantra/ComputePipeline.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationRegistry.hpp"
#include "MayaFlux/Yantra/Transformers/Transformer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using namespace Yantra;
    using Numbers = std::vector<double>;

    struct Offset {
        double amount { 0.0 };
        Numbers beside {};
        std::optional<Numbers> first {};
    };

    struct AddingConfig : OperationConfig { };

    /** Adds the amount of an Offset, which it needs, to every number. */
    struct Adding : Transformer<Numbers, Numbers> {
        using input_type = Datum<Numbers>;
        using output_type = Datum<Numbers>;
        using supports = Supports<AddingConfig>;

        explicit Adding(AddingConfig config = {})
        {
            set_config(config);
            needs<Offset>();
        }

        bool validate_input(const input_type& input) const override { return !input.data.empty(); }
        [[nodiscard]] TransformationType get_transformation_type() const override { return TransformationType::CUSTOM; }

    protected:
        output_type transform_implementation(input_type& input) override
        {
            const auto* offset = record_for<Offset>(input);
            output_type out { input.data };
            std::ranges::for_each(out.data, [&](double& value) { value += offset ? offset->amount : -1000.0; });
            return out;
        }
    };

    /** Gives the sum as another type of data, and leaves it in an Offset. */
    struct Summing : Transformer<Numbers, Kakshya::Region> {
        using input_type = Datum<Numbers>;
        using output_type = Datum<Kakshya::Region>;
        using records = Supports<Offset>;

        int runs { 0 };

        bool validate_input(const input_type&) const override { return true; }
        [[nodiscard]] TransformationType get_transformation_type() const override { return TransformationType::CUSTOM; }

    protected:
        output_type transform_implementation(input_type& input) override
        {
            ++runs;
            output_type out { Kakshya::Region {} };
            out.facets.set(Offset { .amount = std::accumulate(input.data.begin(), input.data.end(), 0.0) });
            return out;
        }
    };

    struct Doubling : Transformer<Numbers, Numbers> {
        using input_type = Datum<Numbers>;
        using output_type = Datum<Numbers>;

        bool validate_input(const input_type&) const override { return true; }
        [[nodiscard]] TransformationType get_transformation_type() const override { return TransformationType::CUSTOM; }

    protected:
        output_type transform_implementation(input_type& input) override
        {
            output_type out { input.data };
            std::ranges::for_each(out.data, [](double& value) { value *= 2.0; });
            return out;
        }
    };

    Datum<Numbers> numbers_with(double amount)
    {
        Datum<Numbers> out { Numbers { 1.0, 2.0 } };
        out.facets.set(Offset { .amount = amount });
        return out;
    }

    TEST(OperationRecordsTest, WhatTheDataCarriesComesBeforeWhatIsHeld)
    {
        Adding adding;
        EXPECT_FALSE(adding.has_needed({}));
        adding.hold(Offset { .amount = 10.0 });
        EXPECT_TRUE(adding.has_needed({}));
        EXPECT_EQ(adding.apply_operation(Datum<Numbers>(Numbers { 1.0 })).data, (Numbers { 11.0 }));
        EXPECT_EQ(adding.apply_operation(numbers_with(5.0)).data, (Numbers { 6.0, 7.0 }));
        EXPECT_EQ(adding.apply_operation(Datum<Numbers>(Numbers { 1.0 })).data, (Numbers { 11.0 })) << "what was carried is not kept";
    }

    TEST(OperationRecordsTest, ADependencyOfAnotherOutputLeavesItsRecordHoweverTheOperationIsRun)
    {
        auto adding = std::make_shared<Adding>();
        auto summing = std::make_shared<Summing>();
        adding->add_dependency(summing);
        ASSERT_EQ(adding->get_dependencies().size(), 1U);
        EXPECT_TRUE(adding->has_needed({}));
        const Datum<Numbers> in { Numbers { 1.0, 2.0 } };
        const Numbers want { 4.0, 5.0 };

        EXPECT_EQ(adding->apply_operation(in).data, want);
        EXPECT_EQ(in.facets.get<Offset>(), nullptr) << "the caller's input stays as it was";

        auto matrix = ComputeMatrix::create();
        ASSERT_TRUE(matrix->add_operation("adding", adding));
        EXPECT_EQ(matrix->with(in).then<Adding>("adding").get(), want);

        ComputationPipeline<Numbers> pipeline;
        pipeline.add_operation(adding);
        EXPECT_EQ(pipeline.process(in).data, want);

        ComputationGrammar grammar;
        grammar.create_rule("adding").uses(adding).build();
        const auto rule = grammar.find_best_match(in, {});
        ASSERT_TRUE(rule);
        EXPECT_EQ(std::any_cast<Datum<Numbers>>(*grammar.execute_rule("adding", in, {})).data, want);
        EXPECT_EQ(summing->runs, 4);
    }

    TEST(OperationRecordsTest, TheDataOfADependencyGoesInTheMemberNamed)
    {
        Adding adding;
        adding.add_dependency(std::make_shared<Doubling>(), &Offset::beside);
        adding.add_dependency(std::make_shared<Doubling>(), &Offset::first);
        const auto out = adding.apply_operation(numbers_with(5.0));
        EXPECT_EQ(out.data, (Numbers { 6.0, 7.0 })) << "the other members stay";
        const auto* left = out.facets.get<Offset>();
        ASSERT_NE(left, nullptr);
        EXPECT_EQ(left->beside, (Numbers { 2.0, 4.0 }));
        EXPECT_EQ(left->first, (Numbers { 2.0, 4.0 }));
        EXPECT_THROW(adding.add_dependency(std::shared_ptr<Doubling> {}), std::invalid_argument);
    }

    TEST(OperationRecordsTest, AGrammarChoosesAnOperationOnlyWhereItsRecordIs)
    {
        ComputationGrammar grammar;
        grammar.create_rule("adding").with_priority(90).uses(std::make_shared<Adding>()).build();
        grammar.create_rule("doubling").with_priority(10).uses(std::make_shared<Doubling>()).build();
        const Datum<Numbers> bare { Numbers { 1.0, 2.0 } };
        EXPECT_EQ(grammar.find_best_match(bare, {})->name, "doubling");
        EXPECT_EQ(grammar.find_best_match(numbers_with(1.0), {})->name, "adding");

        ExecutionContext call;
        call.facets.set(Offset { .amount = 3.0 });
        ASSERT_EQ(grammar.find_best_match(bare, call)->name, "adding");
        EXPECT_EQ(std::any_cast<Datum<Numbers>>(*grammar.execute_rule("adding", bare, call)).data, (Numbers { 4.0, 5.0 }));

        OperationRegistry registry;
        registry.add<Adding>();
        const auto [binding, controls] = registry.entries().front().make();
        EXPECT_FALSE(binding.matcher(bare, {}));
        EXPECT_TRUE(binding.matcher(numbers_with(1.0), {}));
        EXPECT_TRUE(binding.matcher(bare, call));
    }

    TEST(OperationRecordsTest, APipelineAndAMatrixPassOnTheRecordsOfACall)
    {
        const Datum<Numbers> bare { Numbers { 1.0, 2.0 } };
        ExecutionContext call;
        call.facets.set(Offset { .amount = 3.0 });
        ComputationPipeline<Numbers> pipeline;
        pipeline.create_operation<Doubling>().create_operation<Adding>();
        EXPECT_EQ(pipeline.process(bare, call).data, (Numbers { 5.0, 7.0 }));

        auto matrix = ComputeMatrix::create();
        matrix->set_context_configurator([](ExecutionContext& context, const std::type_index&) { context.facets.set(Offset { .amount = 4.0 }); });
        EXPECT_EQ((matrix->execute<Adding, Numbers>(bare)->data), (Numbers { 5.0, 6.0 }));
    }

    TEST(OperationRecordsTest, AChainKeepsItsDataInARecordAndComesBackToIt)
    {
        const auto out = ComputeMatrix::create()
                             ->with(numbers_with(5.0))
                             .keep(&Offset::beside)
                             .then<Doubling>()
                             .keep(&Offset::first)
                             .take(&Offset::beside)
                             .then<Adding>()
                             .get_datum();
        EXPECT_EQ(out.data, (Numbers { 6.0, 7.0 }));
        const auto* kept = out.facets.get<Offset>();
        ASSERT_NE(kept, nullptr);
        EXPECT_EQ(kept->beside, (Numbers { 1.0, 2.0 }));
        EXPECT_EQ(kept->first, (Numbers { 2.0, 4.0 }));
    }

} // namespace
} // namespace MayaFlux::Test
