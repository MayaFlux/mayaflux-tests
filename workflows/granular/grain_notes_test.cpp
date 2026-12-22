#include "../../support/module_ids.hpp"
#include "../../support/test_metadata.hpp"

#include "MayaFlux/Yantra/Sorters/RegionSelector.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationRegistry.hpp"
#include "MayaFlux/Yantra/Workflows/Common/View/ConfigView.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/ContourTransformer.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/GrainNotes.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/GrainOperations.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/GrainSorter.hpp"
#include "MayaFlux/Yantra/Workflows/Granular/ScatterTransformer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    /** The first value of a tree or below it that reads a member, whatever its name or depth. */
    const Accessor* value_of(const AccessorTree& tree, const void* key)
    {
        for (const auto& value : tree.values) {
            if (value.key == key) {
                return &value;
            }
        }
        for (const auto& below : tree.trees) {
            if (const auto* found = value_of(below, key)) {
                return found;
            }
        }
        return nullptr;
    }

    size_t noted_values(const AccessorTree& tree)
    {
        size_t out = 0;
        for (const auto& value : tree.values) {
            out += value.facets.get<Yantra::Common::ConfigNote>() != nullptr ? 1U : 0U;
        }
        for (const auto& below : tree.trees) {
            out += noted_values(below);
        }
        return out;
    }

    std::string note_of(const AccessorTree& tree, const void* key)
    {
        const auto* value = value_of(tree, key);
        const auto* note = value ? value->facets.get<Yantra::Common::ConfigNote>() : nullptr;
        return note ? note->text : std::string {};
    }

    /** The settings tree of a registered class as the library makes it, empty when there is no such class. */
    AccessorTree made_by_library(std::string_view name)
    {
        static const auto registry = [] {
            auto filled = Yantra::make_default_registry();
            Yantra::Granular::add_operations(filled);
            return filled;
        }();
        const auto found = std::ranges::find(registry.entries(), name, &Yantra::OperationRegistry::Entry::name);
        return found == registry.entries().end() ? AccessorTree {} : found->make().second;
    }

    TEST(GrainNotesTest, ASettingOfTheScatterIsExplainedWhereverItLiesInTheTree)
    {
        MAYAFLUX_SKIP_WHERE_MEMBER_IDS_DIFFER();
        auto config = std::make_shared<Yantra::Granular::ScatterTransformerConfig>();
        config->steps.emplace_back();
        auto tree = members(config);
        EXPECT_EQ(noted_values(tree), 0U);

        Yantra::Granular::explain(tree);

        EXPECT_FALSE(note_of(tree, FacetMember<&Yantra::Granular::ScatterTransformerConfig::outputs>::id()).empty());
        EXPECT_FALSE(note_of(tree, FacetMember<&Yantra::Granular::ScatterStep::low>::id()).empty()) << "a value of a step, a tree below";
        EXPECT_FALSE(note_of(tree, FacetMember<&Yantra::RegionMeasure::weight>::id()).empty() && tree.trees.empty());
    }

    TEST(GrainNotesTest, TheSettingsOfTheContourAndTheSorterAndTheSelectorTheyShareAreExplainedToo)
    {
        MAYAFLUX_SKIP_WHERE_MEMBER_IDS_DIFFER();
        auto contour = std::make_shared<Yantra::Granular::ContourTransformerConfig>();
        contour->steps.emplace_back();
        auto contour_tree = members(contour);
        Yantra::Granular::explain(contour_tree);
        EXPECT_FALSE(note_of(contour_tree, FacetMember<&Yantra::Granular::ContourStep::amount>::id()).empty());
        EXPECT_FALSE(note_of(contour_tree, FacetMember<&Yantra::Granular::ContourTransformerConfig::channel>::id()).empty());

        auto sorter = std::make_shared<Yantra::Granular::GrainSorterConfig>();
        auto sorter_tree = members(sorter);
        Yantra::Granular::explain(sorter_tree);
        EXPECT_FALSE(note_of(sorter_tree, FacetMember<&Yantra::Granular::GrainSorterConfig::repeats>::id()).empty());
        EXPECT_FALSE(note_of(sorter_tree, FacetMember<&Yantra::Granular::GrainSorterConfig::seed>::id()).empty());

        auto selector = std::make_shared<Yantra::RegionSelectorConfig>();
        auto selector_tree = members(selector);
        Yantra::Granular::explain(selector_tree);
        EXPECT_FALSE(note_of(selector_tree, FacetMember<&Yantra::RegionSelectorConfig::clusters>::id()).empty());
    }

    TEST(GrainNotesTest, TheColumnsOfTheRecordsTheyLeaveAreExplained)
    {
        MAYAFLUX_SKIP_WHERE_MEMBER_IDS_DIFFER();
        auto scatter = std::make_shared<Yantra::Granular::GrainScatter>();
        auto scatter_tree = members(scatter);
        Yantra::Granular::explain(scatter_tree);
        for (const void* key : { FacetMember<&Yantra::Granular::GrainScatter::grain>::id(), FacetMember<&Yantra::Granular::GrainScatter::start>::id(),
                 FacetMember<&Yantra::Granular::GrainScatter::weight>::id(), FacetMember<&Yantra::Granular::GrainScatter::levels>::id(),
                 FacetMember<&Yantra::Granular::GrainScatter::shape>::id() }) {
            EXPECT_FALSE(note_of(scatter_tree, key).empty());
        }

        auto selection = std::make_shared<Yantra::RegionSelection>();
        auto selection_tree = members(selection);
        Yantra::Granular::explain(selection_tree);
        EXPECT_FALSE(note_of(selection_tree, FacetMember<&Yantra::RegionSelection::score>::id()).empty());
        EXPECT_FALSE(note_of(selection_tree, FacetMember<&Yantra::RegionSelection::cluster>::id()).empty());
    }

    TEST(GrainNotesTest, AValueOfAnythingElseIsLeftAloneAndExplainingTwiceChangesNothing)
    {
        AccessorTree foreign { .name = "other" };
        foreign.add(accessor<double>([]() -> std::optional<double> { return 1.0; }, [](const double&) { }, "level"));
        Yantra::Granular::explain(foreign);
        EXPECT_EQ(noted_values(foreign), 0U);

        Yantra::Granular::explain(foreign);
        Yantra::Granular::explain(foreign);
        EXPECT_EQ(noted_values(foreign), 0U);

        MAYAFLUX_SKIP_WHERE_MEMBER_IDS_DIFFER();

        auto config = std::make_shared<Yantra::Granular::ScatterTransformerConfig>();
        auto tree = members(config);
        Yantra::Granular::explain(tree);
        const size_t once = noted_values(tree);
        const std::string note = note_of(tree, FacetMember<&Yantra::Granular::ScatterTransformerConfig::outputs>::id());
        Yantra::Granular::explain(tree);
        EXPECT_EQ(noted_values(tree), once);
        EXPECT_EQ(note_of(tree, FacetMember<&Yantra::Granular::ScatterTransformerConfig::outputs>::id()), note);
        EXPECT_GT(once, 0U);
    }

    TEST(GrainNotesTest, TheSettingsOfAnOperationTheLibraryRegisteredAreExplainedWhereverItLiesInTheTree)
    {
        for (const char* name : { "ScatterTransformer", "ContourTransformer", "GrainSorter", "RegionSelector" }) {
            auto tree = made_by_library(name);
            ASSERT_FALSE(tree.values.empty() && tree.trees.empty()) << name;
            EXPECT_EQ(noted_values(tree), 0U) << name;

            Yantra::Granular::explain(tree);

            EXPECT_GT(noted_values(tree), 0U) << name;
            size_t below = 0;
            for (const auto& config : tree.trees) {
                below += noted_values(config);
            }
            EXPECT_GT(below, 0U) << name << ": the settings lie in the trees below";
        }
    }

    TEST(GrainNotesTest, ExplainingATreeTheLibraryMadeTwiceChangesNothing)
    {
        auto tree = made_by_library("ScatterTransformer");
        Yantra::Granular::explain(tree);
        const size_t once = noted_values(tree);
        Yantra::Granular::explain(tree);
        EXPECT_EQ(noted_values(tree), once);
        EXPECT_GT(once, 0U);
    }

    TEST(GrainNotesTest, AnEmptyTreeIsExplainedWithoutHarm)
    {
        AccessorTree none;
        EXPECT_NO_THROW(Yantra::Granular::explain(none));
        EXPECT_EQ(noted_values(none), 0U);
    }

}
}
