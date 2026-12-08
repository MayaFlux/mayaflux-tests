#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Core/GlobalInputConfig.hpp"
#include "MayaFlux/Nodes/Conduit/Constant.hpp"
#include "MayaFlux/Nodes/Network/Operators/PhysicsOperator.hpp"
#include "MayaFlux/Transitive/Facet/AccessorSources.hpp"
#include "MayaFlux/Yantra/Analyzers/EnergyAnalyzer.hpp"
#include "MayaFlux/Yantra/Extractors/IntervalExtractor.hpp"
#include "MayaFlux/Yantra/Analyzers/PitchAnalyzer.hpp"

#include "control_store_fixtures.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

enum class Mark : uint8_t {
    NONE = 0,
    FIRST = 1,
    SECOND = 2,
    BOTH = 3,
    THIRD = 4,
};
MF_BITMASK_OPERATORS(Mark)

enum class Step : uint8_t {
    LOW,
    MIDDLE,
    HIGH,
};

namespace {

    template <typename T>
    Accessor over(const std::shared_ptr<T>& value)
    {
        return accessor<T>(
            [value]() -> std::optional<T> { return *value; },
            [value](const T& next) { *value = next; }, "value");
    }

    using Nodes::Network::PhysicsControls;
    using Nodes::Network::PhysicsOperator;
    using PitchConfig = Yantra::PitchAnalyzerConfig;

    struct AccessorHost {
        using Controls = StoreMixedTuning;
        ControlValueStore<ControlValue> store;
        Controls& live = store.declare<Controls>();
        int writes {};

        void set(const Controls& incoming)
        {
            ++writes;
            store.merge(incoming);
        }

        [[nodiscard]] Controls get() const { return store.snapshot<Controls>(); }
    };

    struct CountingHost {
        using Controls = StoreBloomTuning;
        ControlValueStore<ControlValue> store;
        Controls& live = store.declare<Controls>();
        mutable int reads {};

        void set(const Controls& incoming) { store.merge(incoming); }

        [[nodiscard]] Controls get() const
        {
            ++reads;
            return store.snapshot<Controls>();
        }
    };

    struct Counted {
        int steps {};
        void step() { ++steps; }
        [[nodiscard]] int count() const { return steps; }
    };

    Accessor* named(AccessorTree& tree, std::string_view name)
    {
        for (auto& value : tree.values) {
            if (value.name == name)
                return &value;
        }
        return nullptr;
    }

}

TEST(AccessorMemberTest, NameAndKeyComeFromThePointer)
{
    auto config = std::make_shared<PitchConfig>();
    const Accessor low = member<&PitchConfig::min_frequency>(config);

    EXPECT_EQ(low.name, "min_frequency");
    EXPECT_EQ(low.key, FacetMember<&PitchConfig::min_frequency>::id());
    EXPECT_EQ(low.as<float>(), nullptr);
    ASSERT_NE(low.as<double>(), nullptr);
    low.as<double>()->write(80.0);
    EXPECT_EQ(config->min_frequency, 80.0);
}

TEST(AccessorMemberTest, AGoneObjectIsNeitherReadNorWritten)
{
    auto config = std::make_shared<PitchConfig>();
    const Accessor refine = member<&PitchConfig::refine>(config);
    const std::weak_ptr<PitchConfig> watched = config;
    config.reset();

    EXPECT_TRUE(watched.expired());
    EXPECT_FALSE(refine.as<bool>()->read().has_value());
    EXPECT_TRUE(refine.text().empty());
    refine.as<bool>()->write(true);
}

TEST(AccessorMemberTest, BadTextChangesNothing)
{
    auto config = std::make_shared<PitchConfig>();
    const Accessor low = member<&PitchConfig::min_frequency>(config);
    const double before = config->min_frequency;

    EXPECT_FALSE(low.parse("12 hz"));
    EXPECT_FALSE(low.parse(""));
    EXPECT_FALSE(low.parse("1 2"));
    EXPECT_EQ(config->min_frequency, before);
    EXPECT_TRUE(low.parse("55.5"));
    EXPECT_EQ(low.text(), "55.5");
}

TEST(AccessorMemberTest, ReadOnlyLosesTheWriteAndKeepsTheRead)
{
    auto config = std::make_shared<PitchConfig>();
    Accessor low = member<&PitchConfig::min_frequency>(config);
    low.read_only().read_only();

    EXPECT_FALSE(low.writable());
    EXPECT_FALSE(low.parse("10"));
    ASSERT_NE(low.as<double>(), nullptr);
    EXPECT_FALSE(low.as<double>()->write);
    EXPECT_TRUE(low.as<double>()->read().has_value());
}

TEST(AccessorMembersTest, NoMemberIsLeftOutAndNestedStructsBecomeTrees)
{
    auto config = std::make_shared<Core::GlobalInputConfig>();
    AccessorTree tree = members(config);
    ASSERT_FALSE(tree.trees.empty());

    Accessor* enabled = tree.find(FacetMember<&Core::HIDBackendInfo::enabled>::id());
    ASSERT_NE(enabled, nullptr);
    enabled->as<bool>()->write(true);
    EXPECT_TRUE(config->hid.enabled);

    const std::weak_ptr<Core::GlobalInputConfig> watched = config;
    config.reset();
    EXPECT_TRUE(watched.expired());
    EXPECT_FALSE(enabled->as<bool>()->read().has_value());
}

TEST(AccessorTreeTest, EqualKeysAreToldApartByTheTreeTheySitIn)
{
    auto config = std::make_shared<Core::GlobalInputConfig>();
    AccessorTree both { .trees = { members(config), members(std::make_shared<Core::GlobalInputConfig>()) } };
    static constexpr char left = 0;
    static constexpr char right = 0;
    both.trees[0].key = &left;
    both.trees[1].key = &right;
    const void* const enabled = FacetMember<&Core::HIDBackendInfo::enabled>::id();

    ASSERT_NE(both.subtree(&right), nullptr);
    EXPECT_NE(both.subtree(&left)->find(enabled), both.subtree(&right)->find(enabled));
    EXPECT_EQ(both.subtree(nullptr), nullptr);

    AccessorTree* hid = both.trees[0].subtree(FacetMember<&Core::GlobalInputConfig::hid>::id());
    ASSERT_NE(hid, nullptr);
    EXPECT_NE(hid->find(enabled), nullptr);
}

TEST(AccessorMembersTest, AnEnumByteIsAnAccessorOfItsEnum)
{
    auto config = std::make_shared<Yantra::EnergyAnalyzerConfig>();
    AccessorTree tree = members(config);
    Accessor* method = tree.find(FacetMember<&Yantra::EnergyAnalyzerConfig::method>::id());

    ASSERT_NE(method, nullptr);
    ASSERT_NE(method->as<Yantra::EnergyMethod>(), nullptr);
    method->as<Yantra::EnergyMethod>()->write(Yantra::EnergyMethod::PEAK);
    EXPECT_EQ(method->text(), "PEAK");
    EXPECT_TRUE(method->parse("RMS"));
    EXPECT_EQ(static_cast<Yantra::EnergyMethod>(config->method), Yantra::EnergyMethod::RMS);
}

TEST(AccessorFacetTest, AnAbsentEntryReadsNothingUntilWritten)
{
    const Facet<double> weight { 0.5 };
    auto bag = std::make_shared<Facets>();
    const Accessor entry = facet(bag, weight, "weight");

    EXPECT_FALSE(entry.as<double>()->read().has_value());
    entry.as<double>()->write(2.0);
    ASSERT_NE(bag->get(weight), nullptr);
    EXPECT_EQ(*bag->get(weight), 2.0);
    EXPECT_EQ(entry.key, weight.id());
}

TEST(AccessorControlTest, AWriteTouchesOnlyItsMember)
{
    auto host = std::make_shared<AccessorHost>();
    host->set({ .label = ControlSnapshot<std::string>("kept") });
    const Accessor gain = control<&StoreMixedTuning::gain, double>(host);

    EXPECT_EQ(gain.name, "gain");
    EXPECT_FALSE(gain.as<double>()->read().has_value());
    gain.as<double>()->write(0.25);

    EXPECT_EQ(host->get().gain.value(), 0.25);
    EXPECT_EQ(*host->get().label.value(), "kept");
}

TEST(AccessorControlTest, ASnapshotCarriesItsTypeAndASlotOfAnotherWidthReadsNothing)
{
    auto host = std::make_shared<AccessorHost>();
    const Accessor label = control<&StoreMixedTuning::label>(host);
    const Accessor wide = control<&StoreMixedTuning::gain, glm::vec3>(host);

    ASSERT_NE(label.as<std::string>(), nullptr);
    label.as<std::string>()->write("named");
    host->set({ .gain = ControlValue(2.0) });

    EXPECT_EQ(label.text(), "named");
    EXPECT_FALSE(wide.as<glm::vec3>()->read().has_value());
}

TEST(AccessorControlTest, AValueNeverOverwritesABoundSourceAndTheSlotItselfCanBeAssigned)
{
    auto physics = std::make_shared<PhysicsOperator>();
    auto source = std::make_shared<Nodes::Constant>(0.5);
    const Accessor slot = control<&PhysicsControls::drag, Nodes::Network::Control>(physics);
    const Accessor value = control<&PhysicsControls::drag, double>(physics);

    slot.as<Nodes::Network::Control>()->write(Nodes::Network::Control(source));
    ASSERT_TRUE(physics->get().drag.sourced());
    value.as<double>()->write(0.9);

    EXPECT_TRUE(physics->get().drag.sourced());
}

TEST(AccessorControlsTest, SlotsAreTypedByWhatTheyHold)
{
    auto physics = std::make_shared<PhysicsOperator>();
    AccessorTree tree = controls(physics);

    Accessor* bonds = named(tree, "bonds_enabled");
    Accessor* mode = named(tree, "bounds_mode");
    Accessor* drag = named(tree, "drag");
    Accessor* gravity = named(tree, "gravity");
    ASSERT_TRUE(bonds && mode && drag && gravity);

    EXPECT_NE(bonds->as<bool>(), nullptr);
    EXPECT_NE(drag->as<double>(), nullptr);
    EXPECT_NE(gravity->as<glm::vec3>(), nullptr);
    ASSERT_NE(mode->facets.get<ControlType>(), nullptr);
    EXPECT_TRUE(mode->facets.get<ControlType>()->enumeration);
    EXPECT_FALSE(mode->text().empty());
    EXPECT_FALSE(mode->parse("NOT_A_MODE"));
}

TEST(AccessorControlsTest, AnEmptySlotIsReadOnly)
{
    auto host = std::make_shared<AccessorHost>();
    AccessorTree tree = controls(host);

    Accessor* gain = named(tree, "gain");
    ASSERT_NE(gain, nullptr);
    EXPECT_FALSE(gain->parse("1"));
    EXPECT_TRUE(gain->text().empty());
    EXPECT_EQ(host->writes, 0);
    EXPECT_NE(named(tree, "label"), nullptr);
}

TEST(AccessorStoreTest, SlotsGoByTheStoresNamesAndOutliveNothing)
{
    auto store = std::make_shared<ControlValueStore<ControlValue>>();
    auto& live = store->declare<StoreBloomTuning>();
    live.rate = ControlValue(1.0);
    AccessorTree tree = stored(store, "bloom");

    Accessor* rate = named(tree, "rate");
    ASSERT_NE(rate, nullptr);
    EXPECT_TRUE(rate->parse("4"));
    EXPECT_EQ(store->number("rate"), 4.0);

    store.reset();
    EXPECT_TRUE(rate->text().empty());
    EXPECT_TRUE(rate->parse("5"));
}

TEST(AccessorStoreTest, AnEnumSlotIsWrittenByNameOrNumberAndStaysAnEnum)
{
    auto store = std::make_shared<ControlValueStore<ControlValue>>();
    auto& live = store->declare<StoreBloomTuning>();
    live.rate = ControlValue(PhysicsOperator::BoundsMode::BOUNCE);
    AccessorTree tree = stored(store, "bloom");

    Accessor* mode = named(tree, "rate");
    ASSERT_NE(mode, nullptr);
    EXPECT_EQ(mode->text(), "BOUNCE");
    EXPECT_TRUE(mode->parse("WRAP"));
    EXPECT_EQ(live.rate.value<PhysicsOperator::BoundsMode>(), PhysicsOperator::BoundsMode::WRAP);
    EXPECT_TRUE(mode->parse("3"));
    EXPECT_EQ(mode->text(), "CLAMP");
    EXPECT_TRUE(live.rate.type()->enumeration);
}

TEST(AccessorConfigTest, AnEditKeepsTheOtherMembers)
{
    auto energy = std::make_shared<Yantra::EnergyAnalyzer<>>();
    auto changed = energy->config<Yantra::EnergyAnalyzerConfig>();
    changed.hop_size = 77;
    energy->set_config(changed);

    AccessorTree tree = config(energy);
    ASSERT_EQ(tree.trees.size(), 1U);
    Accessor* window = tree.find(FacetMember<&Yantra::AnalyzerConfig::window_size>::id());
    ASSERT_NE(window, nullptr);
    window->as<uint32_t>()->write(4096);

    EXPECT_EQ(energy->config<Yantra::EnergyAnalyzerConfig>().window_size, 4096U);
    EXPECT_EQ(energy->config<Yantra::EnergyAnalyzerConfig>().hop_size, 77U);
}

TEST(AccessorContainerTest, ASequenceOfStructsOpensAndReportsItsShape)
{
    auto config = std::make_shared<Core::GlobalInputConfig>();
    config->hid.filters.resize(1);
    AccessorTree tree = members(config);

    AccessorTree* filters = tree.subtree(FacetMember<&Core::HIDBackendInfo::filters>::id());
    ASSERT_NE(filters, nullptr);
    ASSERT_EQ(filters->trees.size(), 1U);
    EXPECT_EQ(filters->trees[0].name, "[0]");
    EXPECT_FALSE(filters->stale());

    Accessor* vendor = filters->find(FacetMember<&Core::HIDDeviceFilter::vendor_id>::id());
    ASSERT_NE(vendor, nullptr);
    EXPECT_TRUE(vendor->parse("1234"));
    EXPECT_EQ(config->hid.filters[0].vendor_id, 1234);

    config->hid.filters.resize(64);
    EXPECT_TRUE(filters->stale());
    EXPECT_TRUE(vendor->parse("7"));
    EXPECT_EQ(config->hid.filters[0].vendor_id, 7);

    const AccessorTree again = filters->remake();
    EXPECT_EQ(again.trees.size(), 64U);

    config->hid.filters.clear();
    EXPECT_TRUE(vendor->text().empty());
    EXPECT_TRUE(vendor->parse("9"));
    EXPECT_TRUE(config->hid.filters.empty());
}

TEST(AccessorContainerTest, AWritableListOfStructsTakesAFreshElementAndLetsAnyGo)
{
    auto extractor = std::make_shared<Yantra::IntervalExtractor<>>();
    AccessorTree tree = config(extractor);
    const auto columns_of = [&extractor] { return extractor->config<Yantra::IntervalExtractorConfig>().columns; };
    const auto named = [](const AccessorTree& in, std::string_view name) -> const AccessorAction* {
        const auto found = std::ranges::find(in.actions, name, &AccessorAction::name);
        return found == in.actions.end() ? nullptr : &*found;
    };

    AccessorTree* columns = tree.subtree(FacetMember<&Yantra::IntervalExtractorConfig::columns>::id());
    ASSERT_NE(columns, nullptr);
    const AccessorAction* add = named(*columns, "add");
    ASSERT_NE(add, nullptr) << "an empty list can still grow";
    EXPECT_TRUE(add->run());
    EXPECT_TRUE(add->run());
    ASSERT_EQ(columns_of().size(), 2U);
    EXPECT_EQ(columns_of()[1].min_run, Yantra::IntervalScanSettings {}.min_run) << "a fresh element is made by default";

    ASSERT_TRUE(columns->stale());
    AccessorTree again = columns->remake();
    ASSERT_EQ(again.trees.size(), 2U);
    Accessor* second = again.trees[1].find(FacetMember<&Yantra::IntervalScanSettings::min_run>::id());
    ASSERT_NE(second, nullptr);
    EXPECT_TRUE(second->parse("7"));

    const AccessorAction* first_goes = named(again.trees[0], "remove");
    ASSERT_NE(first_goes, nullptr);
    EXPECT_TRUE(first_goes->run());
    ASSERT_EQ(columns_of().size(), 1U);
    EXPECT_EQ(columns_of()[0].min_run, 7U) << "the one after the removed one moves up";
    EXPECT_TRUE(first_goes->run()) << "a remove reaches by place, so it now takes what moved there";
    EXPECT_TRUE(columns_of().empty());
    EXPECT_TRUE(first_goes->run()) << "past the end it changes nothing";
    EXPECT_TRUE(columns_of().empty());

    extractor.reset();
    EXPECT_TRUE(add->run()) << "with the operation gone there is nothing to add to";
}

TEST(AccessorContainerTest, AListThatCannotBeWrittenOffersNoAddOrRemove)
{
    Yantra::IntervalExtractorConfig held;
    held.columns.resize(1);
    AccessorTree tree = members(Access<Yantra::IntervalExtractorConfig> {
                                    .read = [held] { return std::optional<Yantra::IntervalExtractorConfig>(held); } },
        "held");

    AccessorTree* columns = tree.subtree(FacetMember<&Yantra::IntervalExtractorConfig::columns>::id());
    ASSERT_NE(columns, nullptr);
    ASSERT_EQ(columns->trees.size(), 1U);
    EXPECT_TRUE(columns->actions.empty());
    EXPECT_TRUE(columns->trees[0].actions.empty());
}

TEST(AccessorContainerTest, TheTreeKeepsNothingAlive)
{
    auto config = std::make_shared<Core::GlobalInputConfig>();
    config->hid.filters.resize(2);
    AccessorTree tree = members(config);
    const std::weak_ptr<Core::GlobalInputConfig> watched = config;
    config.reset();

    EXPECT_TRUE(watched.expired());
    AccessorTree* filters = tree.subtree(FacetMember<&Core::HIDBackendInfo::filters>::id());
    ASSERT_NE(filters, nullptr);
    EXPECT_TRUE(filters->stale());
    EXPECT_TRUE(filters->remake().trees.empty());
}

TEST(AccessorSnapshotTest, ARefreshedHostIsReadOnceForAllItsMembers)
{
    auto host = std::make_shared<CountingHost>();
    host->set({ .rate = ControlValue(1.0), .angle = ControlValue(2.0) });
    AccessorTree tree = controls(host);
    host->reads = 0;

    tree.refresh();
    for (int i = 0; i < 3; ++i) {
        for (const auto& value : tree.values)
            static_cast<void>(value.text());
    }
    EXPECT_EQ(host->reads, 1);

    host->set({ .rate = ControlValue(5.0) });
    EXPECT_EQ(named(tree, "rate")->text(), "1");
    tree.refresh();
    EXPECT_EQ(named(tree, "rate")->text(), "5");

    tree.release();
    host->set({ .rate = ControlValue(8.0) });
    EXPECT_EQ(named(tree, "rate")->text(), "8");
}

TEST(AccessorControlSourceTest, AnyFunctionIsASourceAndAValueDropsIt)
{
    auto level = std::make_shared<double>(0.25);
    auto physics = std::make_shared<PhysicsOperator>();
    physics->set({ .drag = Nodes::Network::Control::reading<double>([level] { return *level; }) });

    Nodes::Network::Control slot = physics->get().drag;
    ASSERT_TRUE(slot.sourced());
    *level = 0.75;
    slot.refresh();
    EXPECT_EQ(slot.pending<double>(), 0.75);
    EXPECT_FALSE(slot.pending<glm::vec3>().has_value());

    physics->set({ .drag = 0.1 });
    EXPECT_FALSE(physics->get().drag.sourced());
}

TEST(AccessorEntryTest, TextAndNumbersBecomeTheAccessorsOwnType)
{
    auto config = std::make_shared<PitchConfig>();
    const Accessor low = member<&PitchConfig::min_frequency>(config);

    const std::any typed = low.decode("90");
    ASSERT_NE(std::any_cast<double>(&typed), nullptr);
    EXPECT_NE(config->min_frequency, 90.0);
    EXPECT_TRUE(low.assign(typed));
    EXPECT_EQ(config->min_frequency, 90.0);
    EXPECT_EQ(low.number(), 90.0);

    EXPECT_FALSE(low.decode("1.5 hz").has_value());
    EXPECT_FALSE(low.assign(std::any(1)));
    EXPECT_FALSE(low.assign({}));
    EXPECT_EQ(config->min_frequency, 90.0);

    config.reset();
    EXPECT_FALSE(low.number().has_value());
}

TEST(AccessorEntryTest, AnEnumIsANumberAmongItsEnumeratorsAndAReadOnlyOneTakesNothing)
{
    auto config = std::make_shared<Yantra::EnergyAnalyzerConfig>();
    Accessor method = member<&Yantra::EnergyAnalyzerConfig::method>(config);

    const ControlType* type = method.facets.get<ControlType>();
    ASSERT_NE(type, nullptr);
    ASSERT_EQ(type->names.size(), type->values.size());
    ASSERT_GT(type->values.size(), 1U);

    EXPECT_TRUE(method.assign(method.from_number(type->values[1])));
    EXPECT_EQ(method.number(), type->values[1]);
    EXPECT_EQ(method.text(), type->names[1]);

    method.read_only();
    EXPECT_FALSE(method.parsable());
    EXPECT_FALSE(method.from_number(type->values[0]).has_value());
    EXPECT_FALSE(method.assign(std::any(Yantra::EnergyMethod::PEAK)));
}

TEST(AccessorNestedConfigTest, AConfigsNestedStructsAndContainersOpenAndWriteThroughSetConfig)
{
    auto extractor = std::make_shared<Yantra::IntervalExtractor<>>();
    AccessorTree tree = config(extractor);

    AccessorTree* scan = tree.subtree(FacetMember<&Yantra::IntervalExtractorConfig::scan>::id());
    ASSERT_NE(scan, nullptr);
    Accessor* enter = scan->find(FacetMember<&Yantra::IntervalScanSettings::enter_threshold>::id());
    ASSERT_NE(enter, nullptr);
    EXPECT_TRUE(enter->parse("0.75"));
    EXPECT_EQ(extractor->config<Yantra::IntervalExtractorConfig>().scan.enter_threshold, 0.75);
    EXPECT_EQ(enter->number(), 0.75);

    AccessorTree* columns = tree.subtree(FacetMember<&Yantra::IntervalExtractorConfig::columns>::id());
    ASSERT_NE(columns, nullptr);
    EXPECT_TRUE(columns->trees.empty());

    auto changed = extractor->config<Yantra::IntervalExtractorConfig>();
    changed.columns.resize(2);
    extractor->set_config(changed);
    ASSERT_TRUE(columns->stale());
    AccessorTree again = columns->remake();
    ASSERT_EQ(again.trees.size(), 2U);

    Accessor* second = again.trees[1].find(FacetMember<&Yantra::IntervalScanSettings::min_run>::id());
    ASSERT_NE(second, nullptr);
    EXPECT_TRUE(second->parse("7"));
    EXPECT_EQ(extractor->config<Yantra::IntervalExtractorConfig>().columns[1].min_run, 7U);
    EXPECT_NE(extractor->config<Yantra::IntervalExtractorConfig>().columns[0].min_run, 7U);

    changed.columns.clear();
    extractor->set_config(changed);
    EXPECT_TRUE(second->text().empty());
    EXPECT_TRUE(second->parse("9"));
    EXPECT_TRUE(extractor->config<Yantra::IntervalExtractorConfig>().columns.empty());

    extractor.reset();
    EXPECT_TRUE(enter->text().empty());
}

TEST(AccessorNestedConfigTest, AValueBehindAReadAndAWriteIsWrittenBackWholeAndOnlyWhenChanged)
{
    auto held = std::make_shared<Yantra::IntervalExtractorConfig>();
    held->columns.resize(1);
    int writes = 0;
    AccessorTree tree = members<Yantra::IntervalExtractorConfig>(
        { .read = [held] { return std::optional(*held); },
            .write = [held, &writes](const Yantra::IntervalExtractorConfig& next) {
                *held = next;
                ++writes;
            } },
        "settings");

    Accessor* flush = tree.find(FacetMember<&Yantra::IntervalExtractorConfig::flush>::id());
    ASSERT_NE(flush, nullptr);
    const bool before = held->flush;
    static_cast<void>(flush->text());
    EXPECT_EQ(writes, 0);
    EXPECT_TRUE(flush->assign(std::any(!before)));
    EXPECT_EQ(held->flush, !before);
    EXPECT_EQ(writes, 1);

    AccessorTree read_only = members<Yantra::IntervalExtractorConfig>(
        { .read = [held] { return std::optional(*held); } }, "settings");
    EXPECT_FALSE(read_only.find(FacetMember<&Yantra::IntervalExtractorConfig::flush>::id())->writable());
    EXPECT_FALSE(read_only.trees.front().values.front().writable());
}

TEST(AccessorActionTest, AMethodRunsWhileItsObjectLivesAndNotAfter)
{
    auto counter = std::make_shared<Counted>();
    AccessorTree tree { .name = "counter" };
    tree.add(action<&Counted::step>(counter, "step"));
    tree.add(action<&Counted::count>(counter, "count"));

    AccessorAction* step = tree.find_action(FacetMember<&Counted::step>::id());
    ASSERT_NE(step, nullptr);
    EXPECT_EQ(step->name, "step");
    EXPECT_NE(step->key, tree.find_action(FacetMember<&Counted::count>::id())->key);
    EXPECT_TRUE(step->run());
    EXPECT_TRUE(step->run());
    EXPECT_EQ(counter->steps, 2);

    bool allowed = false;
    step->enabled = [&allowed] { return allowed; };
    EXPECT_FALSE(step->run());
    EXPECT_EQ(counter->steps, 2);

    AccessorAction last = action<&Counted::step>(counter, "step");
    const std::weak_ptr<Counted> watched = counter;
    counter.reset();
    EXPECT_TRUE(watched.expired());
    EXPECT_FALSE(last.ready());
    EXPECT_FALSE(last.run());
    EXPECT_FALSE(AccessorAction {}.ready());
}

TEST(AccessorChoiceTest, FlagsOfferOnlySingleBitsAndCombineWhatIsChosen)
{
    auto value = std::make_shared<Mark>(Mark::NONE);
    const Accessor marks = over(value);

    const ControlType* type = marks.facets.get<ControlType>();
    ASSERT_NE(type, nullptr);
    EXPECT_TRUE(type->combines);
    ASSERT_EQ(type->names.size(), 3U);
    EXPECT_EQ(type->names[2], "THIRD");

    EXPECT_EQ(marks.text(), "");
    EXPECT_TRUE(marks.chosen()->empty());

    EXPECT_TRUE(marks.assign(marks.from_chosen(std::vector<size_t> { 2, 0 })));
    EXPECT_EQ(*value, Mark::FIRST | Mark::THIRD);
    EXPECT_EQ(marks.text(), "FIRST THIRD");
    EXPECT_EQ(*marks.chosen(), (std::vector<size_t> { 0, 2 }));

    EXPECT_FALSE(marks.from_chosen(std::vector<size_t> { 3 }).has_value());
    EXPECT_TRUE(marks.assign(marks.from_chosen(std::vector<size_t> {})));
    EXPECT_EQ(*value, Mark::NONE);
}

TEST(AccessorChoiceTest, FlagsParseAnyOrderAndACombinedNameAndRefuseAnUnknownOne)
{
    auto value = std::make_shared<Mark>(Mark::NONE);
    const Accessor marks = over(value);

    EXPECT_TRUE(marks.parse("  THIRD \t FIRST "));
    EXPECT_EQ(*value, Mark::FIRST | Mark::THIRD);

    EXPECT_FALSE(marks.parse("SECOND FOURTH"));
    EXPECT_EQ(*value, Mark::FIRST | Mark::THIRD);

    EXPECT_TRUE(marks.parse("BOTH"));
    EXPECT_EQ(marks.text(), "FIRST SECOND");

    EXPECT_TRUE(marks.parse(""));
    EXPECT_EQ(*value, Mark::NONE);
}

TEST(AccessorChoiceTest, ASequenceOfEnumeratorsKeepsItsOrderAndRepeats)
{
    auto value = std::make_shared<std::vector<Step>>();
    const Accessor steps = over(value);

    ASSERT_NE(steps.facets.get<ControlType>(), nullptr);
    EXPECT_TRUE(steps.facets.get<ControlType>()->combines);
    EXPECT_FALSE(steps.facets.get<ControlType>()->enumeration);

    EXPECT_TRUE(steps.parse("HIGH LOW HIGH"));
    EXPECT_EQ(*value, (std::vector<Step> { Step::HIGH, Step::LOW, Step::HIGH }));
    EXPECT_EQ(steps.text(), "HIGH LOW HIGH");
    EXPECT_EQ(*steps.chosen(), (std::vector<size_t> { 2, 0, 2 }));

    EXPECT_FALSE(steps.parse("LOW HIGHEST"));
    EXPECT_EQ(value->size(), 3U);

    const auto made = safe_any_cast<std::vector<Step>>(steps.from_chosen(std::vector<size_t> { 1, 0 }));
    ASSERT_TRUE(made.value.has_value());
    EXPECT_EQ(*made.value, (std::vector<Step> { Step::MIDDLE, Step::LOW }));
}

TEST(AccessorChoiceTest, AReadOnlyOrAPlainValueOffersNothingToChoose)
{
    auto value = std::make_shared<std::vector<Step>>(1, Step::LOW);
    Accessor steps = over(value);
    steps.read_only();
    EXPECT_TRUE(steps.chosen().has_value());
    EXPECT_FALSE(steps.from_chosen(std::vector<size_t> { 1 }).has_value());

    const Accessor step = over(std::make_shared<Step>(Step::LOW));
    EXPECT_FALSE(step.facets.get<ControlType>()->combines);
    EXPECT_FALSE(step.chosen().has_value());
}

TEST(AccessorNumbersTest, OnlySequencesOfNumbersAreListed)
{
    const auto of = [](auto value) {
        using T = decltype(value);
        return accessor<T>([value]() -> std::optional<T> { return value; }, {}, "v");
    };

    EXPECT_FALSE(of(1.0).listed());
    EXPECT_FALSE(of(std::string("123")).listed());
    EXPECT_FALSE(of(std::vector<std::string> { "1" }).listed());
    EXPECT_FALSE(of(1.0).numbers().has_value());

    EXPECT_EQ(of(std::vector<float> { 1.F, 2.F }).numbers(), (std::vector<std::vector<double>> { { 1.0, 2.0 } }));
    EXPECT_EQ(of(std::vector<std::pair<size_t, size_t>> { { 1, 4 }, { 6, 9 } }).numbers(),
        (std::vector<std::vector<double>> { { 1.0, 6.0 }, { 4.0, 9.0 } }));
    EXPECT_EQ(of(std::vector<std::vector<int>> { { 1 }, {}, { 2, 3 } }).numbers(),
        (std::vector<std::vector<double>> { { 1.0 }, {}, { 2.0, 3.0 } }));
}

TEST(AccessorNumbersTest, AVectorOfAnEnumIsOneLineOfItsEnumerators)
{
    auto value = std::make_shared<std::vector<Step>>(std::vector<Step> { Step::HIGH, Step::LOW, Step::HIGH });
    const Accessor steps = over(value);

    ASSERT_TRUE(steps.listed());
    EXPECT_EQ(steps.numbers(), (std::vector<std::vector<double>> { { 2.0, 0.0, 2.0 } }));

    value->clear();
    EXPECT_EQ(steps.numbers(), (std::vector<std::vector<double>> { {} }));

    EXPECT_TRUE(steps.parse("MIDDLE"));
    EXPECT_EQ(steps.numbers(), (std::vector<std::vector<double>> { { 1.0 } }));
    EXPECT_EQ(*steps.chosen(), (std::vector<size_t> { 1 }));
}

TEST(AccessorNumbersTest, NothingToReadGivesNoNumbers)
{
    const auto gone = accessor<std::vector<double>>(
        []() -> std::optional<std::vector<double>> { return std::nullopt; }, {}, "v");
    EXPECT_TRUE(gone.listed());
    EXPECT_FALSE(gone.numbers().has_value());
}

}
