#include "MayaFlux/Yantra/Analyzers/EnergyAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/PhonemeAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/PitchAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/VadAnalyzer.hpp"
#include "MayaFlux/Yantra/Extractors/PhonemeExtractor.hpp"
#include "MayaFlux/Yantra/Analyzers/SpectralAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/WaveformAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/StatisticalAnalyzer.hpp"
#include "MayaFlux/Yantra/Analyzers/VisionAnalyzer.hpp"
#include "MayaFlux/Yantra/ComputeGrammar.hpp"
#include "MayaFlux/Yantra/ComputePipeline.hpp"
#include "MayaFlux/Yantra/Extractors/VisionExtractor.hpp"
#include "MayaFlux/Yantra/Sorters/RegionKeySorter.hpp"
#include "MayaFlux/Yantra/Transformers/MathematicalTransformer.hpp"
#include "MayaFlux/Yantra/Transformers/TemporalTransformer.hpp"
#include "transformer_helpers.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include "../support/test_metadata.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using namespace Yantra;

    enum class WorkflowStage { Sort };

    template <typename Config>
    concept HasSelection = !std::is_void_v<selection_t<Config>>;

    TEST(OperationSelectionTest, DerivesTheEnumFromTheSelectorField)
    {
        static_assert(std::same_as<selection_t<MathematicalTransformerConfig>, MathematicalOperation>);
        static_assert(std::same_as<selection_t<TemporalTransformerConfig>, TemporalOperation>);
        static_assert(std::same_as<selection_t<StatisticalAnalyzerConfig>, StatisticalMethod>);
        SUCCEED();
    }

    TEST(OperationSelectionTest, ConfigWithoutSelectorHasNoSelection)
    {
        static_assert(!HasSelection<RegionKeySorterConfig>);
        SUCCEED();
    }

    TEST(OperationSupportsTest, SingleConfigClassDefaultsToItsOnlyConfig)
    {
        static_assert(std::same_as<default_config_t<RegionKeySorter>, RegionKeySorterConfig>);
        static_assert(Supports<RegionKeySorterConfig>::has<RegionKeySorterConfig>);
        static_assert(!Supports<RegionKeySorterConfig>::has<MathematicalTransformerConfig>);
        SUCCEED();
    }

    TEST(DefaultRegistryTest, ResolvesLibraryEnumsWithoutRegistration)
    {
        const auto registry = make_default_registry();

        EXPECT_FALSE(registry.resolve(ComputationSignature(MathematicalOperation::GAIN), nullptr).empty());
        EXPECT_FALSE(registry.resolve(ComputationSignature(TemporalOperation::TIME_REVERSE), nullptr).empty());
        EXPECT_FALSE(registry.resolve(ComputationSignature(StatisticalMethod::MEAN), nullptr).empty());
        EXPECT_FALSE(registry.resolve(ComputationSignature(EnergyMethod::RMS), nullptr).empty());
    }

    TEST(DefaultRegistryTest, VisionOperationsAreGpuCandidatesByIntentAndMode)
    {
        using Kinesis::Vision::VisionIntent;
        static_assert(std::same_as<selection_t<VisionAnalyzerConfig>, VisionIntent>);
        static_assert(std::same_as<selection_t<VisionExtractorConfig>, VisionExtractMode>);
        static_assert(target_of_v<VisionAnalyzer> == targets::vulkan);
        static_assert(target_of_v<VisionExtractor> == targets::vulkan);

        const auto registry = make_default_registry();

        const auto analyzers = registry.resolve(
            ComputationSignature(VisionIntent::FindElements | VisionIntent::TrackObjects), nullptr);
        ASSERT_EQ(analyzers.size(), 1U);
        EXPECT_EQ(analyzers.front().target, targets::vulkan);

        const auto extractors = registry.resolve(ComputationSignature(VisionExtractMode::Crop), nullptr);
        ASSERT_EQ(extractors.size(), 1U);
        EXPECT_EQ(extractors.front().target, targets::vulkan);
    }

    TEST(DefaultRegistryTest, SpectralAnalyzersAreGpuCandidatesByMethod)
    {
        static_assert(std::same_as<selection_t<SpectralAnalyzerConfig>, SpectralMethod>);
        static_assert(target_of_v<StandardSpectralAnalyzer> == targets::vulkan);
        static_assert(target_of_v<ContainerSpectralAnalyzer> == targets::vulkan);

        const auto registry = make_default_registry();

        for (const auto method : { SpectralMethod::TOTAL_POWER, SpectralMethod::CENTROID, SpectralMethod::FLUX }) {
            const auto found = registry.resolve(ComputationSignature(method), nullptr);
            ASSERT_FALSE(found.empty());
            for (const auto& candidate : found) {
                EXPECT_EQ(candidate.target, targets::vulkan);
            }
        }
    }

    TEST(DefaultRegistryTest, WaveformAnalyzersAreGpuCandidatesByMethod)
    {
        static_assert(std::same_as<selection_t<WaveformAnalyzerConfig>, WaveformMethod>);
        static_assert(target_of_v<StandardWaveformAnalyzer> == targets::vulkan);
        static_assert(target_of_v<ContainerWaveformAnalyzer> == targets::vulkan);

        const auto registry = make_default_registry();

        for (const auto method : { WaveformMethod::LEVEL, WaveformMethod::CROSSING_RATE, WaveformMethod::PERIODICITY, WaveformMethod::PERIOD,
                 WaveformMethod::FREQUENCY, WaveformMethod::PEAK, WaveformMethod::DC_OFFSET, WaveformMethod::CREST_FACTOR,
                 WaveformMethod::HARMONICITY, WaveformMethod::LEVEL_CHANGE, WaveformMethod::PERIOD_CHANGE }) {
            const auto found = registry.resolve(ComputationSignature(method), nullptr);
            ASSERT_FALSE(found.empty());
            for (const auto& candidate : found) {
                EXPECT_EQ(candidate.target, targets::vulkan);
            }
        }
    }

    TEST(DefaultRegistryTest, DoesNotListWorkflowOnlyOperations)
    {
        const auto registry = make_default_registry();
        EXPECT_TRUE(registry.resolve(ComputationSignature(WorkflowStage::Sort), nullptr).empty());
    }

    TEST(DefaultRegistryTest, WorkflowOperationJoinsThroughASelectionOfItsOwnEnum)
    {
        auto registry = make_default_registry();
        registry.catalog<RegionKeySorter>(WorkflowStage::Sort);
        EXPECT_FALSE(registry.resolve(ComputationSignature(WorkflowStage::Sort), nullptr).empty());
    }

    TEST(RegistryLessGrammarTest, BuilderFindsLibraryOperations)
    {
        const auto grammar = ComputationGrammar::Builder()
                                 .rule(MathematicalOperation::GAIN, MathematicalTransformerConfig { .gain_factor = 2.0 })
                                 .rule(TemporalOperation::TIME_REVERSE)
                                 .build();

        const auto result = grammar->process(to_datum({ { 1.0, 2.0, 3.0 } }));
        EXPECT_EQ(channel_samples(result, 0), (std::vector<double> { 6.0, 4.0, 2.0 }));
    }

    TEST(RegistryLessGrammarTest, AssembleKeepsDistinctConfigsForRepeatedStages)
    {
        const auto grammar = ComputationGrammar::assemble(
            MathematicalOperation::GAIN | MathematicalOperation::GAIN,
            { MathematicalTransformerConfig { .gain_factor = 2.0 },
                MathematicalTransformerConfig { .gain_factor = 3.0 } });

        const auto result = grammar->process(to_datum({ { 1.0, 2.0 } }));
        EXPECT_EQ(channel_samples(result, 0), (std::vector<double> { 6.0, 12.0 }));
    }

    TEST(RegistryLessGrammarTest, UnknownSelectionNamesTheMissingImplementation)
    {
        EXPECT_THROW(ComputationGrammar::Builder().rule(WorkflowStage::Sort).build(), std::invalid_argument);
        EXPECT_THROW(ComputationGrammar::assemble(ComputationSignature(WorkflowStage::Sort), {}), std::invalid_argument);
    }

    TEST(RegistryLessGrammarTest, UsesSuppliesAnImplementationForAnUnregisteredSelection)
    {
        const auto grammar = ComputationGrammar::Builder()
                                 .rule(WorkflowStage::Sort)
                                 .uses(std::make_shared<RegionKeySorter>())
                                 .build();
        EXPECT_NE(grammar, nullptr);
    }

    TEST(DefaultRegistryTest, EntriesAreNamedByTheirClassWhateverTheirTemplateArguments)
    {
        const auto registry = make_default_registry();
        for (const auto& entry : registry.entries()) {
            EXPECT_TRUE(entry.name.ends_with("Analyzer") || entry.name.ends_with("Extractor")
                || entry.name.ends_with("Sorter") || entry.name.ends_with("Selector") || entry.name.ends_with("Transformer")
                || entry.name.starts_with("StandardSorter") || entry.name.starts_with("StandardVectorSorter"))
                << entry.name;
            EXPECT_EQ(entry.name.find_first_of(":<> ,"), std::string::npos) << entry.name;
        }
    }

    const OperationRegistry::Entry* entry_of(const OperationRegistry& registry, std::type_index type)
    {
        const auto found = std::ranges::find(registry.entries(), type, &OperationRegistry::Entry::type);
        return found == registry.entries().end() ? nullptr : &*found;
    }

    TEST(OperationListingTest, AConfigWithoutASelectorIsListedAndMadeButNeverResolved)
    {
        OperationRegistry registry;
        registry.add<RegionKeySorter>().add<RegionKeySorter>();

        ASSERT_EQ(registry.entries().size(), 1U);
        const auto [binding, controls] = registry.entries().front().make();
        EXPECT_NE(binding.operation.has_value(), false);
        EXPECT_FALSE(controls.trees.empty());
        EXPECT_TRUE(registry.resolve(ComputationSignature(WorkflowStage::Sort), nullptr).empty());
        EXPECT_TRUE(registry.resolve(ComputationSignature(MathematicalOperation::GAIN), nullptr).empty());

        registry.catalog<RegionKeySorter>(WorkflowStage::Sort);
        EXPECT_EQ(registry.entries().size(), 1U);
        EXPECT_FALSE(registry.resolve(ComputationSignature(WorkflowStage::Sort), nullptr).empty());
    }

    TEST(ModelOperationsTest, TheyAreNotInTheDefaultRegistryUntilAdded)
    {
        auto registry = make_default_registry();
        const auto before = registry.entries().size();
        const std::type_index pitch { typeid(StandardPitchAnalyzer) };
        const std::type_index voice { typeid(StandardVadAnalyzer) };
        EXPECT_EQ(entry_of(registry, pitch), nullptr);
        EXPECT_EQ(entry_of(registry, voice), nullptr);
        for (const auto& entry : registry.entries()) {
            EXPECT_TRUE(entry.assets.empty()) << entry.name;
        }

        add_model_operations(registry);

        ASSERT_GT(registry.entries().size(), before);
        for (size_t i = before; i < registry.entries().size(); ++i) {
            EXPECT_EQ(registry.entries()[i].assets.empty(), registry.entries()[i].name == "InferenceOperation") << registry.entries()[i].name;
        }
        ASSERT_NE(entry_of(registry, pitch), nullptr);
        EXPECT_EQ(entry_of(registry, pitch)->kind, OperationType::ANALYZER);
        EXPECT_EQ(entry_of(registry, pitch)->assets, (std::vector<std::string> { PitchAnalyzerConfig {}.weights_path }));
        const auto* extractor = entry_of(registry, typeid(RegionPhonemeExtractor));
        ASSERT_NE(extractor, nullptr);
        EXPECT_EQ(extractor->assets,
            (std::vector<std::string> { VadAnalyzerConfig {}.weights_path, PhonemeAnalyzerConfig {}.weights_path }));
    }

    TEST(ModelOperationsTest, AddingThemTwiceListsEachOnce)
    {
        OperationRegistry registry;
        add_model_operations(registry);
        const auto once = registry.entries().size();
        add_model_operations(registry);
        EXPECT_EQ(registry.entries().size(), once);
    }

    TEST(ModelOperationsTest, MissingAssetsAreThoseNotOnDiskWhenAsked)
    {
        const auto path = std::filesystem::temp_directory_path() / "mayaflux_missing_asset_test";
        std::filesystem::remove(path);
        OperationRegistry::Entry entry;
        entry.assets = { path.string() };

        EXPECT_EQ(entry.missing_assets(), entry.assets);
        std::ofstream(path) << "x";
        EXPECT_TRUE(entry.missing_assets().empty());
        std::filesystem::remove(path);
        EXPECT_EQ(entry.missing_assets(), entry.assets);
    }

    TEST(ModelOperationsTest, AnEntryWhoseWeightsAreThereCanBeMade)
    {
        OperationRegistry registry;
        add_model_operations(registry);
        const auto* entry = entry_of(registry, typeid(StandardVadAnalyzer));
        ASSERT_NE(entry, nullptr);
        if (!entry->missing_assets().empty()) {
            EXPECT_THROW(static_cast<void>(entry->make()), std::runtime_error);
            return;
        }
        const auto [binding, controls] = entry->make();
        EXPECT_TRUE(binding.operation.has_value());
        EXPECT_FALSE(controls.trees.empty());
    }

    TEST(OperationBindingTest, ThePickedInstanceItselfJoinsAMatrixAndAPipeline)
    {
        using Data = std::vector<Kakshya::DataVariant>;
        using Held = std::shared_ptr<ComputeOperation<Data, Data>>;

        const auto bindings = make_default_registry().resolve(ComputationSignature(MathematicalOperation::GAIN));
        ASSERT_EQ(bindings.size(), 1U);
        const auto* held = std::any_cast<Held>(&bindings.front().operation);
        ASSERT_NE(held, nullptr);
        const auto concrete = std::any_cast<std::shared_ptr<MathematicalTransformer<>>>(bindings.front().instance);
        EXPECT_EQ(held->get(), concrete.get());

        ComputeMatrix matrix;
        ASSERT_TRUE(matrix.add_operation("gain", *held));
        ComputationPipeline<> pipeline;
        pipeline.add_operation(*held, "gain");

        auto changed = concrete->config<MathematicalTransformerConfig>();
        changed.gain_factor = 4.0;
        concrete->set_config(changed);

        const auto input = to_datum({ { 1.0, -2.0 } });
        const auto from_matrix = matrix.execute_named<ComputeOperation<Data, Data>, Data>("gain", input);
        ASSERT_TRUE(from_matrix.has_value());
        EXPECT_EQ(channel_samples(*from_matrix, 0), (std::vector<double> { 4.0, -8.0 }));
        EXPECT_EQ(channel_samples(pipeline.process(input), 0), (std::vector<double> { 4.0, -8.0 }));
    }

} // namespace
} // namespace MayaFlux::Test
