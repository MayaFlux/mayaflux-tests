#include "gtest/gtest.h"
#include "MayaFlux/Kriya/Course.hpp"
#include "../support/state_call_support.hpp"
#include "../support/test_metadata.hpp"

#include "../support/frame_scheduler.hpp"
#include "../support/scoped_working_dir.hpp"
#include "../support/scripted_window.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/IO/Image/EXRWriter.hpp"
#include "MayaFlux/IO/Image/ImageReader.hpp"
#include "MayaFlux/Nexus/Principals/Locus.hpp"
#include "MayaFlux/Nexus/Principals/Presence.hpp"
#include "MayaFlux/Nexus/State/Decoder.hpp"
#include "MayaFlux/Nexus/State/Encoder.hpp"
#include "MayaFlux/Nexus/State/Schema.hpp"
#include "MayaFlux/Transitive/IO/JSONSerializer.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::writable_temp>() }))

namespace MayaFlux::Test {

struct StateExtraControls {
    Nexus::Quantity hunger;
};

}

namespace MayaFlux::Reflect::Generated {

template <>
struct Description<::MayaFlux::Test::StateExtraControls> {
    static constexpr std::string_view name = "MayaFlux::Test::StateExtraControls";

    static constexpr auto members()
    {
        return std::tuple { Member<&::MayaFlux::Test::StateExtraControls::hunger> { "hunger" } };
    }
};

}

namespace MayaFlux::Test {
namespace {

    class StateFence : public Nexus::Expanse {
    public:
        StateFence()
            : Nexus::Expanse(Kinesis::AABB3D::from_center(glm::vec3(0.0F), glm::vec3(1.0F)))
        {
        }
    };

    class StateWolf : public Nexus::Agent {
    public:
        StateWolf()
            : Nexus::Agent(1.0F)
        {
        }
    };

    using Kinesis::AABB3D;
    using Nexus::Agent;
    using Nexus::Emitter;
    using Nexus::Expanse;
    using Nexus::Fabric;
    using Nexus::InfluenceContext;
    using Nexus::Locus;
    using Nexus::PerceptionContext;
    using Nexus::Presence;
    using Nexus::Sensor;
    using Nexus::StateDecoder;
    using Nexus::StateEncoder;
    using Nexus::Tapestry;
    using Nexus::State::FactoryKind;
    using Nexus::State::TriggerKind;

    Vruta::SoundRoutine counting_routine(int* counter)
    {
        ++*counter;
        co_return;
    }

    AABB3D box(float half)
    {
        return AABB3D::from_center(glm::vec3(0.0F), glm::vec3(half));
    }

    bool has_warning(const std::vector<std::string>& warnings, const std::string& needle)
    {
        return std::ranges::any_of(warnings, [&needle](const std::string& w) { return w.find(needle) != std::string::npos; });
    }

    class NexusStateTest : public ::testing::Test {
    protected:
        void SetUp() override { IO::EXRWriter::register_with_registry(); }

        std::shared_ptr<Emitter> add_emitter(Fabric& fabric, const std::optional<glm::vec3>& at = std::nullopt)
        {
            auto emitter = std::make_shared<Emitter>();
            if (at) {
                emitter->set({ .position = *at });
            }
            fabric.wire(emitter).finalise();
            return emitter;
        }

        void prime_influence(Fabric& fabric, const std::string& name, Emitter::InfluenceFn fn)
        {
            auto emitter = std::make_shared<Emitter>(name, std::move(fn));
            fabric.wire(emitter).finalise();
            fabric.remove(emitter->id());
        }

        void prime_perception(Fabric& fabric, const std::string& name, Sensor::PerceptionFn fn)
        {
            auto sensor = std::make_shared<Sensor>(1.0F, name, std::move(fn));
            fabric.wire(sensor).finalise();
            fabric.remove(sensor->id());
        }

        std::optional<Nexus::State::FabricSchema> read_schema(const std::string& base)
        {
            IO::JSONSerializer ser;
            return ser.read<Nexus::State::FabricSchema>(base + ".json");
        }

        void edit_schema(const std::string& base, const std::function<void(nlohmann::json&)>& edit)
        {
            nlohmann::json json;
            {
                std::ifstream in(base + ".json");
                in >> json;
            }
            edit(json);
            std::ofstream(base + ".json") << json.dump();
        }

        void step_samples(uint64_t count)
        {
            for (uint64_t i = 0; i < count; ++i) {
                frames.scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, 1);
            }
        }

        void restore(Fabric& fabric, const std::string& base)
        {
            static_cast<void>(decoder.reconstruct(fabric, base));
        }

        void restore(Tapestry& tapestry, const std::string& base)
        {
            static_cast<void>(decoder.reconstruct(tapestry, base));
        }

        static uint32_t first_id(const Fabric& fabric)
        {
            const auto ids = fabric.all_ids();
            return ids.empty() ? 0U : ids.front();
        }

        ScopedWorkingDir cwd;
        std::string snap_base = (std::filesystem::current_path() / "snap").string();
        std::string again_base = (std::filesystem::current_path() / "again").string();
        std::string act_dir = (std::filesystem::current_path() / "act").string();
        std::string act2_dir = (std::filesystem::current_path() / "act2").string();
        FrameScheduler frames;
        std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
        std::shared_ptr<Buffers::BufferManager> buffers = std::make_shared<Buffers::BufferManager>();
        Fabric source { frames.scheduler, events, buffers, 1.0F };
        Fabric target { frames.scheduler, events, buffers, 1.0F };
        StateEncoder encoder;
        StateDecoder decoder;
        int target_pulse {};
        int target_watch {};
    };

    TEST_F(NexusStateTest, EncodeWritesTheImageAndTheSchema)
    {
        add_emitter(source, glm::vec3(1.0F, 2.0F, 3.0F));

        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        EXPECT_TRUE(std::filesystem::exists(snap_base + ".exr"));
        EXPECT_TRUE(std::filesystem::exists(snap_base + ".json"));
        EXPECT_TRUE(encoder.last_error().empty());
    }

    TEST_F(NexusStateTest, SchemaListsEntitiesInIdOrderWithTheirKinds)
    {
        Fabric local(frames.scheduler, events, buffers, 2.0F);
        local.set_name("stage");
        add_emitter(local);
        add_emitter(local);
        local.wire(std::make_shared<Sensor>(1.0F)).finalise();
        local.wire(std::make_shared<Agent>(1.0F)).finalise();

        ASSERT_TRUE(encoder.encode(local, snap_base)) << encoder.last_error();
        const auto schema = read_schema(snap_base);

        ASSERT_TRUE(schema.has_value());
        EXPECT_EQ(schema->fabric_name, "stage");
        ASSERT_TRUE(schema->cell_size.has_value());
        EXPECT_FLOAT_EQ(*schema->cell_size, 2.0F);
        ASSERT_EQ(schema->entities.size(), 4U);
        EXPECT_EQ(schema->entities[0].kind, "emitter");
        EXPECT_EQ(schema->entities[1].kind, "emitter");
        EXPECT_EQ(schema->entities[2].kind, "sensor");
        EXPECT_EQ(schema->entities[3].kind, "agent");
        for (uint32_t i = 0; i < 4; ++i) {
            EXPECT_EQ(schema->entities[i].id, i + 1);
        }
    }

    TEST_F(NexusStateTest, UnsetOptionalsAreAbsentFromTheSchema)
    {
        add_emitter(source);

        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        const auto schema = read_schema(snap_base);

        ASSERT_TRUE(schema.has_value());
        const auto& controls = schema->entities[0].controls;
        EXPECT_FALSE(controls.contains("position"));
        EXPECT_FALSE(controls.contains("EmitterControls.color"));
        EXPECT_FALSE(controls.contains("EmitterControls.size"));
        EXPECT_TRUE(controls.contains("EmitterControls.intensity"));
        EXPECT_TRUE(controls.contains("EmitterControls.radius"));
    }

    TEST_F(NexusStateTest, EveryControlAnEntityHoldsIsWrittenByNameAndPicturedInTheImage)
    {
        auto agent = std::make_shared<Agent>(3.0F);
        agent->set({ .position = glm::vec3(1.0F, 2.0F, 3.0F), .orientation = glm::quat(1.0F, 0.0F, 0.0F, 0.0F) });
        source.wire(agent).finalise();
        add_emitter(source, glm::vec3(5.0F, 6.0F, 7.0F));

        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        const auto schema = read_schema(snap_base);

        ASSERT_TRUE(schema.has_value());
        EXPECT_EQ(schema->entities[0].controls.at("position"), "1 2 3");
        EXPECT_EQ(schema->entities[0].controls.at("AgentControls.query_radius"), "3");
        EXPECT_EQ(schema->entities[1].controls.at("position"), "5 6 7");

        const auto image = IO::ImageReader::load(snap_base + ".exr", 0);
        ASSERT_TRUE(image.has_value());
        EXPECT_EQ(image->width, 2U);
        EXPECT_EQ(image->height, (schema->components.size() + 3U) / 4U);
        EXPECT_TRUE(std::ranges::any_of(schema->components, [](const auto& component) {
            return component.name == "orientation" && component.component == 3U;
        }));
    }

    TEST_F(NexusStateTest, AnOrientationAndEveryOtherControlRoundTripExactly)
    {
        auto agent = std::make_shared<Agent>(3.0F);
        const glm::quat turn = glm::normalize(glm::quat(0.9F, 0.1F, 0.2F, 0.3F));
        agent->set({ .position = glm::vec3(0.123456F, -4.5F, 7.0F), .orientation = turn });
        agent->set(Nexus::AgentControls { .color = glm::vec3(0.25F, 0.5F, 0.75F) });
        source.wire(agent).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        static_cast<void>(decoder.reconstruct(target, snap_base));

        const auto restored = target.get_agent(first_id(target));
        ASSERT_NE(restored, nullptr);
        EXPECT_EQ(restored->position(), glm::vec3(0.123456F, -4.5F, 7.0F));
        ASSERT_TRUE(restored->orientation().has_value());
        EXPECT_EQ(*restored->orientation(), turn);
        EXPECT_EQ(restored->color(), glm::vec3(0.25F, 0.5F, 0.75F));
        EXPECT_FLOAT_EQ(restored->query_radius(), 3.0F);
    }

    TEST_F(NexusStateTest, AFabricWithNoEntitiesEncodesTheSchemaOnly)
    {
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto schema = read_schema(snap_base);
        ASSERT_TRUE(schema.has_value());
        EXPECT_TRUE(schema->entities.empty());
        EXPECT_TRUE(std::filesystem::exists(snap_base + ".json"));
        EXPECT_FALSE(std::filesystem::exists(snap_base + ".exr"));
    }

    TEST_F(NexusStateTest, AFabricWithOnlyAnExpanseKeepsItAcrossARoundTrip)
    {
        source.add_expanse(std::make_shared<Expanse>(box(2.0F)));
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_TRUE(decoder.last_error().empty());
        EXPECT_EQ(result.constructed, 1);
        ASSERT_EQ(target.all_expanse_ids().size(), 1U);
        const auto restored = target.get_expanse(target.all_expanse_ids().front());
        ASSERT_TRUE(restored->bounds().has_value());
        EXPECT_EQ(restored->bounds()->max, glm::vec3(2.0F));
    }

    TEST_F(NexusStateTest, DecodingAFabricWithNoEntitiesSucceeds)
    {
        source.add_expanse(std::make_shared<Expanse>(box(2.0F)));
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        EXPECT_TRUE(decoder.decode(target, snap_base));
        EXPECT_EQ(decoder.patched_count(), 0U);
        EXPECT_EQ(target.all_expanse_ids().size(), 1U);
    }

    TEST_F(NexusStateTest, WiringRecordsDescribeEachStrategy)
    {
        int routine_runs {};
        add_emitter(source);

        auto every = std::make_shared<Emitter>();
        source.wire(every).every(0.25).for_duration(2.0).times(4).finalise();

        auto steps = std::make_shared<Emitter>();
        source.wire(steps).move_to(glm::vec3(1.0F, 0.0F, 0.0F), 0.5).move_to(glm::vec3(2.0F, 0.0F, 0.0F), 1.5).finalise();

        auto bound = std::make_shared<Emitter>();
        source.wire(bound).bind("on", [] { }, "off", [] { }).finalise();

        auto pending = std::make_shared<Emitter>();
        [[maybe_unused]] auto unfinalised = source.wire(pending);

        auto factory = std::make_shared<Emitter>();
        source.wire(factory).use("make", [&routine_runs]() { return counting_routine(&routine_runs); }).finalise();

        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        const auto schema = read_schema(snap_base);

        ASSERT_TRUE(schema.has_value());
        ASSERT_EQ(schema->entities.size(), 6U);

        const auto& commit_record = schema->entities[0].wiring;
        EXPECT_FALSE(commit_record.interval || commit_record.bound);
        EXPECT_TRUE(commit_record.triggers.empty() && commit_record.steps.empty() && commit_record.lost.empty());

        const auto& every_record = schema->entities[1].wiring;
        ASSERT_TRUE(every_record.interval.has_value());
        EXPECT_DOUBLE_EQ(*every_record.interval, 0.25);
        ASSERT_TRUE(every_record.duration.has_value());
        EXPECT_DOUBLE_EQ(*every_record.duration, 2.0);
        ASSERT_TRUE(every_record.times.has_value());
        EXPECT_EQ(*every_record.times, 4U);

        const auto& steps_record = schema->entities[2].wiring;
        ASSERT_EQ(steps_record.steps.size(), 2U);
        EXPECT_DOUBLE_EQ(steps_record.steps[1].delay_seconds, 1.5);

        const auto& bind_record = schema->entities[3].wiring;
        EXPECT_TRUE(bind_record.bound);
        EXPECT_EQ(bind_record.bind_attach.name, "on");
        EXPECT_EQ(bind_record.bind_detach.name, "off");

        EXPECT_FALSE(schema->entities[4].wiring.lost.empty());

        const auto& factory_record = schema->entities[5].wiring;
        EXPECT_EQ(factory_record.factory_kind, FactoryKind::Sound);
        EXPECT_EQ(factory_record.factory.name, "make");
    }

    TEST_F(NexusStateTest, KeyWiringRecordsItsKeyModifiersAndWindowName)
    {
        auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->windows["main"] = window;
        StateEncoder named(bindings);

        source.wire(std::make_shared<Emitter>()).on(window, IO::Keys::Space).finalise();
        source.wire(std::make_shared<Emitter>()).on(window, IO::Keys::S | IO::Modifiers::Ctrl).finalise();

        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        const auto schema = read_schema(snap_base);

        ASSERT_TRUE(schema.has_value());
        ASSERT_EQ(schema->entities.size(), 2U);

        ASSERT_EQ(schema->entities[0].wiring.triggers.size(), 1U);
        const auto& plain = schema->entities[0].wiring.triggers[0];
        EXPECT_EQ(plain.kind, TriggerKind::Key);
        EXPECT_EQ(plain.source, "main");
        EXPECT_EQ(plain.key, IO::Keys::Space);
        EXPECT_FALSE(plain.modifiers.has_value());

        ASSERT_EQ(schema->entities[1].wiring.triggers.size(), 1U);
        const auto& chord = schema->entities[1].wiring.triggers[0];
        EXPECT_EQ(chord.key, IO::Keys::S);
        EXPECT_EQ(chord.modifiers, IO::Modifiers::Ctrl);
    }

    TEST_F(NexusStateTest, AWorkerFactoryAndAWindowEventTypeRoundTripAndRun)
    {
        auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->windows["main"] = window;
        bindings->functions.expose<&state_call_worker>();
        const Reflect::FunctionCall worker { "state_call_worker", { { "amount", "5" } } };
        state_call_worked() = 0;
        const auto worked = [](int amount) {
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (state_call_worked().load() < amount && std::chrono::steady_clock::now() < limit) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return state_call_worked().load();
        };
        source.wire(std::make_shared<Emitter>()).use(worker, state_call_worker(5)).finalise();
        source.wire(std::make_shared<Emitter>()).on(window, Core::WindowEventType::WINDOW_CLOSED).finalise();
        ASSERT_EQ(worked(5), 5);

        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        const auto schema = read_schema(snap_base);
        ASSERT_TRUE(schema.has_value());
        ASSERT_EQ(schema->entities.size(), 2U);
        EXPECT_EQ(schema->entities[0].wiring.factory_kind, FactoryKind::Free);
        ASSERT_EQ(schema->entities[1].wiring.triggers.size(), 1U);
        EXPECT_EQ(schema->entities[1].wiring.triggers[0].kind, TriggerKind::WindowEvent);
        EXPECT_EQ(schema->entities[1].wiring.triggers[0].event_type, Core::WindowEventType::WINDOW_CLOSED);

        StateDecoder loader(bindings);
        const auto result = loader.reconstruct(target, snap_base);

        EXPECT_TRUE(result.warnings.empty()) << (result.warnings.empty() ? std::string {} : result.warnings.front());
        EXPECT_EQ(worked(10), 10);
    }

    TEST_F(NexusStateTest, ANetworkTriggerWithAMessageFunctionIsLostAndNeverRestoredWithoutIt)
    {
        auto network = std::make_shared<Vruta::NetworkSource>(Core::EndpointInfo {});
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->sources["osc"] = network;
        source.wire(std::make_shared<Emitter>()).on(network).finalise();
        source.wire(std::make_shared<Emitter>())
            .on(network, [](const Core::NetworkMessage&) { return false; })
            .finalise();

        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        const auto schema = read_schema(snap_base);

        ASSERT_TRUE(schema.has_value());
        ASSERT_EQ(schema->entities.size(), 2U);
        EXPECT_EQ(schema->entities[0].wiring.triggers.size(), 1U);
        EXPECT_TRUE(schema->entities[0].wiring.lost.empty());
        EXPECT_TRUE(schema->entities[1].wiring.triggers.empty());
        EXPECT_EQ(schema->entities[1].wiring.lost.size(), 1U);
    }

    TEST_F(NexusStateTest, AConditionRoundTripsWithItsClockAndItsFunction)
    {
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->functions.expose<&state_call_influence>();
        bindings->functions.expose<&state_call_reached>();
        const Reflect::FunctionCall influence { "state_call_influence", { { "amount", "100" } } };
        const Reflect::FunctionCall reached { "state_call_reached", { { "amount", "5" } } };
        state_call_total() = 0;
        const auto emitter = std::make_shared<Emitter>("state_call_influence", state_call_influence(100));
        emitter->set_fn_call(influence);
        source.wire(emitter).when(reached, state_call_reached(5), Vruta::ProcessingToken::SAMPLE_ACCURATE).finalise();
        source.wire(std::make_shared<Emitter>()).when([] { return false; }).finalise();

        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        const auto schema = read_schema(snap_base);
        ASSERT_TRUE(schema.has_value());
        ASSERT_EQ(schema->entities.size(), 2U);
        ASSERT_EQ(schema->entities[0].wiring.triggers.size(), 1U);
        EXPECT_EQ(schema->entities[0].wiring.triggers[0].kind, TriggerKind::Condition);
        EXPECT_EQ(schema->entities[0].wiring.triggers[0].token, Vruta::ProcessingToken::SAMPLE_ACCURATE);
        EXPECT_TRUE(schema->entities[1].wiring.triggers.empty());
        EXPECT_EQ(schema->entities[1].wiring.lost.size(), 1U);
        source.remove(emitter->id());

        StateDecoder loader(bindings);
        std::ignore = loader.reconstruct(target, snap_base);
        const auto* wiring = target.wiring_for(first_id(target));
        ASSERT_NE(wiring, nullptr);
        ASSERT_EQ(wiring->triggers().size(), 1U);
        bool restored = false;
        std::visit([&](const auto& trigger) {
            if constexpr (requires { trigger.condition; }) {
                restored = true;
                EXPECT_EQ(trigger.token, Vruta::ProcessingToken::SAMPLE_ACCURATE);
                EXPECT_EQ(trigger.call, reached);
                EXPECT_FALSE(trigger.condition());
                state_call_total() = 5;
                EXPECT_TRUE(trigger.condition());
            }
        },
            wiring->triggers()[0]);
        EXPECT_TRUE(restored);
    }

    TEST_F(NexusStateTest, AScriptRoundTripsWithItsClockAndRunsAgain)
    {
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->functions.expose<&state_call_influence>();
        bindings->functions.expose<&state_call_script>();
        const auto emitter = std::make_shared<Emitter>("state_call_influence", state_call_influence(10));
        emitter->set_fn_call({ "state_call_influence", { { "amount", "10" } } });
        source.wire(emitter)
            .use(Reflect::FunctionCall { "state_call_script", { { "amount", "1" } } }, state_call_script(1), Vruta::ProcessingToken::SAMPLE_ACCURATE)
            .finalise();
        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        source.remove(emitter->id());
        step_samples(10);
        const auto schema = read_schema(snap_base);
        ASSERT_TRUE(schema.has_value());
        EXPECT_EQ(schema->entities[0].wiring.factory_kind, FactoryKind::Script);
        EXPECT_EQ(schema->entities[0].wiring.script_token, Vruta::ProcessingToken::SAMPLE_ACCURATE);
        EXPECT_FALSE(schema->entities[0].wiring.worker.has_value());

        state_call_total() = 0;
        StateDecoder loader(bindings);
        const auto result = loader.reconstruct(target, snap_base);
        EXPECT_TRUE(result.warnings.empty()) << (result.warnings.empty() ? std::string {} : result.warnings.front());
        step_samples(20);
        EXPECT_EQ(state_call_total(), 22);
    }

    TEST_F(NexusStateTest, AWorkerIsSavedByItsBoundNameAndFallsBackToTheDefaultOne)
    {
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->workers["crowd"] = Vruta::WorkerId { 3 };
        source.wire(std::make_shared<Emitter>()).every(1000.0).on_worker({ 3 }).finalise();
        source.wire(std::make_shared<Emitter>()).every(1000.0).on_worker({}).finalise();
        source.wire(std::make_shared<Emitter>()).every(1000.0).on_worker({ 5 }).finalise();
        source.wire(std::make_shared<Emitter>()).every(1000.0).finalise();
        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        const auto schema = read_schema(snap_base);
        ASSERT_TRUE(schema.has_value());
        ASSERT_EQ(schema->entities.size(), 4U);
        EXPECT_EQ(schema->entities[0].wiring.worker, "crowd");
        EXPECT_EQ(schema->entities[1].wiring.worker, "");
        EXPECT_TRUE(schema->entities[1].wiring.lost.empty());
        EXPECT_EQ(schema->entities[2].wiring.worker, "");
        EXPECT_EQ(schema->entities[2].wiring.lost.size(), 1U);
        EXPECT_FALSE(schema->entities[3].wiring.worker.has_value());

        StateDecoder loader(std::make_shared<Nexus::State::Bindings>());
        EXPECT_TRUE(has_warning(loader.reconstruct(target, snap_base).warnings, "worker 'crowd' is not bound"));
        ASSERT_TRUE(named.encode(target, again_base)) << named.last_error();
        EXPECT_EQ(read_schema(again_base)->entities[0].wiring.worker, "");
    }

    TEST_F(NexusStateTest, TriggersSavedBeforeConditionsExistedStillLoadAndFire)
    {
        auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        auto network = std::make_shared<Vruta::NetworkSource>(Core::EndpointInfo {});
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->windows["main"] = window;
        bindings->sources["osc"] = network;
        bindings->functions.expose<&state_call_influence>();
        const auto emitter = std::make_shared<Emitter>("state_call_influence", state_call_influence(1));
        emitter->set_fn_call({ "state_call_influence", { { "amount", "1" } } });
        source.wire(emitter).on(window, IO::Keys::A).on(network).times(3).finalise();
        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        source.remove(emitter->id());
        edit_schema(snap_base, [](nlohmann::json& json) {
            json["version"] = 7;
            for (auto& trigger : json["entities"][0]["wiring"]["triggers"]) {
                trigger.erase("token");
            }
        });

        StateDecoder loader(bindings);
        const auto result = loader.reconstruct(target, snap_base);

        EXPECT_TRUE(result.warnings.empty()) << (result.warnings.empty() ? std::string {} : result.warnings.front());
        state_call_total() = 0;
        window->key_down(IO::Keys::A);
        network->signal({ .data = { 1 } });
        window->key_down(IO::Keys::A);
        window->key_down(IO::Keys::A);
        EXPECT_EQ(state_call_total(), 3);
    }

    TEST_F(NexusStateTest, AConditionWhoseFunctionIsNotBoundIsReportedAndLeavesTheOtherTriggers)
    {
        auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        auto saving = std::make_shared<Nexus::State::Bindings>();
        saving->windows["main"] = window;
        saving->functions.expose<&state_call_reached>();
        const Reflect::FunctionCall reached { "state_call_reached", { { "amount", "5" } } };
        source.wire(std::make_shared<Emitter>()).when(reached, state_call_reached(5)).on(window, IO::Keys::A).finalise();
        StateEncoder named(saving);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();

        auto loading = std::make_shared<Nexus::State::Bindings>();
        loading->windows["main"] = window;
        StateDecoder loader(loading);
        const auto result = loader.reconstruct(target, snap_base);

        EXPECT_TRUE(has_warning(result.warnings, "state_call_reached"));
        const auto* wiring = target.wiring_for(first_id(target));
        ASSERT_NE(wiring, nullptr);
        EXPECT_EQ(wiring->triggers().size(), 1U);
    }

    TEST_F(NexusStateTest, ATriggerOnAnUnboundWindowIsListedAsLost)
    {
        auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        source.wire(std::make_shared<Emitter>()).on(window, IO::Keys::Space).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_TRUE(has_warning(result.warnings, "no bound name"));
        EXPECT_TRUE(has_warning(result.warnings, "commit_driven instead"));
    }

    TEST_F(NexusStateTest, FunctionsWithArgumentsTriggersAndEndingsRoundTripThroughBindings)
    {
        auto window = std::make_shared<ScriptedWindow>(400U, 300U);
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->windows["main"] = window;
        bindings->functions.expose<&state_call_influence>();
        bindings->functions.expose<&state_call_note>();
        bindings->functions.expose<&state_call_scrolled>();

        const Reflect::FunctionCall influence { "state_call_influence", { { "amount", "5" } } };
        const Reflect::FunctionCall release { "state_call_note", { { "amount", "7" } } };
        const Reflect::FunctionCall scroll { "state_call_scrolled", { { "amount", "3" } } };

        auto emitter = std::make_shared<Emitter>("state_call_influence", state_call_influence(5));
        emitter->set_fn_call(influence);
        source.wire(emitter)
            .on(window, IO::Keys::Space, false, release, state_call_note(7))
            .on_scroll(window, scroll, state_call_scrolled(3))
            .on_complete(release, state_call_note(7))
            .times(4)
            .finalise();

        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        StateDecoder loader(bindings);
        const auto result = loader.reconstruct(target, snap_base);

        EXPECT_TRUE(result.warnings.empty()) << (result.warnings.empty() ? std::string {} : result.warnings.front());
        const auto restored = target.get_emitter(first_id(target));
        ASSERT_NE(restored, nullptr);
        EXPECT_EQ(restored->fn_call(), influence);
        state_call_total() = 0;
        restored->invoke(InfluenceContext {});
        EXPECT_EQ(state_call_total(), 5);

        const auto* wiring = target.wiring_for(first_id(target));
        ASSERT_NE(wiring, nullptr);
        EXPECT_EQ(wiring->triggers().size(), 2U);
        EXPECT_EQ(wiring->complete_call(), release);
        EXPECT_EQ(wiring->times_count(), 4U);

        ASSERT_TRUE(named.encode(target, again_base)) << named.last_error();
        const auto schema = read_schema(again_base);
        ASSERT_TRUE(schema.has_value());
        const auto& again = schema->entities[0].wiring;
        ASSERT_EQ(again.triggers.size(), 2U);
        EXPECT_EQ(again.triggers[0].callback.name, "state_call_note");
        EXPECT_EQ(again.triggers[1].kind, TriggerKind::Scroll);
        EXPECT_EQ(again.triggers[1].callback.arguments.at("amount"), "3");
        EXPECT_TRUE(again.lost.empty());
    }

    TEST_F(NexusStateTest, ADeclaredFileIsReferredToInsteadOfBeingSnapshotted)
    {
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->buffers["wolf"] = nullptr;
        bindings->assets["wolf"] = { .file = "res/wolf.glb", .row = 3 };
        add_emitter(source);

        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        const auto schema = read_schema(snap_base);

        ASSERT_TRUE(schema.has_value());
        ASSERT_EQ(schema->assets.size(), 1U);
        EXPECT_EQ(schema->assets[0].name, "wolf");
        EXPECT_EQ(schema->assets[0].file, "res/wolf.glb");
        EXPECT_EQ(schema->assets[0].form, Nexus::State::AssetForm::Part);
        EXPECT_EQ(schema->assets[0].index, 3U);
        EXPECT_FALSE(schema->assets[0].snapshot);
        EXPECT_FALSE(std::filesystem::exists(std::filesystem::current_path() / "assets"));
    }

    TEST_F(NexusStateTest, AnAssetThatCannotBeLoadedIsReportedAndABoundNameIsNotLoaded)
    {
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->buffers["wolf"] = nullptr;
        bindings->assets["wolf"] = { .file = "absent.glb" };
        add_emitter(source);
        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();

        StateDecoder bound(bindings);
        const auto kept = bound.reconstruct(target, snap_base);
        const auto missing = decoder.reconstruct(target, snap_base);

        EXPECT_FALSE(has_warning(kept.warnings, "asset 'wolf'"));
        EXPECT_TRUE(has_warning(missing.warnings, "asset 'wolf' could not be loaded"));
        EXPECT_TRUE(missing.buffers.empty());
    }

    TEST_F(NexusStateTest, ABoundCourseGetsItsPlaybackBack)
    {
        const Kriya::CourseSetting setting { .in = 0.0, .out = 10.0, .edge = Kriya::CourseEdge::Loop };
        auto played = Kriya::Course::create(60.0, setting, true);
        auto fresh = Kriya::Course::create(60.0, setting, false);
        ASSERT_TRUE(played && fresh);
        played->speed(2.0);
        played->range(1.0, 8.0);
        played->seek(3.0);
        played->add_marker("chorus", 4.0);
        static_cast<void>(played->advance(false));

        auto saving = std::make_shared<Nexus::State::Bindings>();
        saving->courses["walk"] = played;
        StateEncoder named(saving);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();

        auto loading = std::make_shared<Nexus::State::Bindings>();
        loading->courses["walk"] = fresh;
        StateDecoder loader(loading);
        const auto result = loader.reconstruct(target, snap_base);
        static_cast<void>(fresh->advance(false));

        EXPECT_TRUE(result.warnings.empty()) << (result.warnings.empty() ? std::string {} : result.warnings.front());
        EXPECT_TRUE(fresh->paused());
        EXPECT_NEAR(fresh->time(), 3.0, 1e-9);
        EXPECT_NEAR(fresh->setting().speed, 2.0, 1e-9);
        EXPECT_NEAR(fresh->setting().in, 1.0, 1e-9);
        EXPECT_NEAR(fresh->setting().out, 8.0, 1e-9);
        ASSERT_EQ(fresh->markers().size(), 1U);
        EXPECT_EQ(fresh->markers().front().name, "chorus");

        const auto made = decoder.reconstruct(target, snap_base);
        ASSERT_TRUE(made.courses.contains("walk"));
        const auto walk = made.courses.at("walk");
        static_cast<void>(walk->advance(false));
        EXPECT_NEAR(walk->time(), 3.0, 1e-9);
        EXPECT_NEAR(walk->setting().speed, 2.0, 1e-9);
        EXPECT_EQ(walk->markers().size(), 1U);
    }

    TEST_F(NexusStateTest, ACourseResumesItsDirectionCountsFadeAndWhatItFollows)
    {
        const Kriya::CourseSetting setting { .in = 0.0, .out = 1.0, .edge = Kriya::CourseEdge::PingPong };
        auto lead = Kriya::Course::create(8.0, setting);
        auto tail = Kriya::Course::create(8.0, { .in = 0.0, .out = 4.0, .edge = Kriya::CourseEdge::Hold });
        ASSERT_TRUE(tail->follow(lead, 0.5));
        ASSERT_TRUE(lead->fade_weight(0.0, 4.0));
        for (int i = 0; i < 12; ++i) {
            static_cast<void>(lead->advance(lead->advanced()));
            static_cast<void>(tail->advance(tail->advanced()));
        }

        auto saving = std::make_shared<Nexus::State::Bindings>();
        saving->courses["lead"] = lead;
        saving->courses["tail"] = tail;
        StateEncoder named(saving);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        const auto loaded = decoder.reconstruct(target, snap_base);
        ASSERT_TRUE(loaded.courses.contains("lead") && loaded.courses.contains("tail"));
        const auto again = loaded.courses.at("lead");
        const auto follower = loaded.courses.at("tail");

        for (int i = 0; i < 2; ++i) {
            static_cast<void>(lead->advance());
            static_cast<void>(tail->advance());
            static_cast<void>(again->advance(i > 0));
            static_cast<void>(follower->advance(i > 0));
        }
        static_cast<void>(again->advance());
        static_cast<void>(follower->advance());

        EXPECT_NEAR(again->time(), lead->time(), 1e-9);
        EXPECT_EQ(again->crossings(), lead->crossings());
        EXPECT_EQ(again->playback().reversed, lead->playback().reversed);
        EXPECT_LT(again->weight(), 1.0);
        EXPECT_GT(again->playback().fade_seconds, 0.0);
        ASSERT_TRUE(follower->following().has_value());
        EXPECT_EQ(follower->following()->first, again);
        EXPECT_NEAR(follower->time(), again->time() + 0.5, 1e-9);
    }

    TEST_F(NexusStateTest, RegisteredClassesControlStructsSetupsAndSharedViewsComeBack)
    {
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->functions.expose<&state_call_typed>();
        bindings->register_controls<StateExtraControls>();
        bindings->register_class<StateWolf>("wolf", [] { return std::make_shared<StateWolf>(); });

        auto wolf = std::make_shared<StateWolf>();
        static_cast<void>(wolf->extend<StateExtraControls>());
        wolf->set(StateExtraControls { .hunger = 0.75F });
        const Reflect::FunctionCall typed { "state_call_typed", { { "amount", "9" } } };
        wolf->configure(typed, state_call_typed(9));
        source.wire(wolf).finalise();

        const auto navigation = [] {
            return std::make_shared<Locus>(Kinesis::NavigationConfig {}, 1.0F,
                [](const PerceptionContext&) { }, [](const InfluenceContext&) { });
        };
        auto first = navigation();
        auto second = navigation();
        source.wire(first).finalise();
        source.wire(second).finalise();
        second->set_view(first->view());

        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        StateDecoder loader(bindings);
        const auto result = loader.reconstruct(target, snap_base);

        const auto ids = target.all_ids();
        ASSERT_EQ(ids.size(), 3U);
        const auto restored = std::dynamic_pointer_cast<StateWolf>(target.get_agent(ids[0]));
        ASSERT_NE(restored, nullptr);
        EXPECT_NEAR(restored->get<StateExtraControls>().hunger.value<float>(), 0.75F, 1e-5F);
        ASSERT_EQ(restored->configurations().size(), 1U);
        EXPECT_EQ(restored->configurations().front(), typed);
        state_call_total() = 0;
        restored->invoke_influence(InfluenceContext {});
        EXPECT_EQ(state_call_total(), 9);

        const auto a = std::dynamic_pointer_cast<Locus>(target.get_agent(ids[1]));
        const auto b = std::dynamic_pointer_cast<Locus>(target.get_agent(ids[2]));
        ASSERT_TRUE(a && b);
        ASSERT_NE(a->view(), nullptr);
        EXPECT_EQ(a->view(), b->view());
    }

    TEST_F(NexusStateTest, ARegisteredExpanseClassIsNotMatchedToAPlainOne)
    {
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->register_class<StateFence>("fence", [] { return std::make_shared<StateFence>(); });
        source.add_expanse(std::make_shared<StateFence>());
        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();
        target.add_expanse(std::make_shared<Expanse>(box(1.0F)));
        StateDecoder loader(bindings);

        const auto first = loader.reconstruct(target, snap_base);
        const auto second = loader.reconstruct(target, snap_base);

        EXPECT_EQ(first.constructed, 1);
        EXPECT_EQ(second.patched, 1);
        EXPECT_EQ(second.constructed, 0);
        EXPECT_EQ(target.all_expanse_ids().size(), 2U);
    }

    TEST_F(NexusStateTest, LocusAndPresenceRecordTheirSubkinds)
    {
        Kinesis::NavigationConfig config;
        config.initial_eye = { 1.0F, 2.0F, 3.0F };
        config.initial_target = { 1.0F, 2.0F, 0.0F };
        source.wire(std::make_shared<Locus>(config, 1.0F, [](const PerceptionContext&) { }, [](const InfluenceContext&) { })).finalise();

        auto presence = std::make_shared<Presence>(4.0F, "see", [](const PerceptionContext&) { }, "act", [](const InfluenceContext&) { }, "spread", [](uint32_t, float) { });
        presence->set_falloff_curve(Presence::FalloffCurve::Cosine);
        presence->set(Nexus::PresenceControls { .falloff_radius = 2.0F });
        source.wire(presence).finalise();

        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        const auto schema = read_schema(snap_base);

        ASSERT_TRUE(schema.has_value());
        EXPECT_EQ(schema->entities[0].subkind, "locus");
        ASSERT_TRUE(schema->entities[0].locus_nav.has_value());
        EXPECT_EQ(schema->entities[0].locus_nav->eye, glm::vec3(1.0F, 2.0F, 3.0F));
        EXPECT_EQ(schema->entities[1].subkind, "presence");
        EXPECT_EQ(schema->entities[1].radiate.name, "spread");
        EXPECT_EQ(schema->entities[1].controls.at("PresenceControls.falloff_curve"),
            std::to_string(static_cast<int>(Presence::FalloffCurve::Cosine)));
        EXPECT_EQ(schema->entities[1].controls.at("PresenceControls.falloff_radius"), "2");
    }

    TEST_F(NexusStateTest, ACustomFalloffIsNotEncodedAndRestoresAsLinear)
    {
        auto presence = std::make_shared<Presence>(4.0F, [](const PerceptionContext&) { }, [](const InfluenceContext&) { }, [](uint32_t, float) { });
        presence->set_falloff([](float) { return 0.5F; });
        source.wire(presence).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto schema = read_schema(snap_base);
        ASSERT_TRUE(schema.has_value());
        EXPECT_FALSE(schema->entities[0].controls.contains("PresenceControls.falloff_curve"));

        const auto result = decoder.reconstruct(target, snap_base);
        const auto restored = std::dynamic_pointer_cast<Presence>(target.get_agent(first_id(target)));
        ASSERT_NE(restored, nullptr);
        ASSERT_TRUE(restored->falloff_curve().has_value());
        EXPECT_EQ(*restored->falloff_curve(), Presence::FalloffCurve::Linear);
    }

    TEST_F(NexusStateTest, ExpanseRecordsKeepBoundsAndNamesAndSkipAnonymousPredicates)
    {
        source.add_expanse(std::make_shared<Expanse>(box(1.0F)));
        source.add_expanse(std::make_shared<Expanse>("left", [](const glm::vec3& p) { return p.x < 0.0F; }, nullptr, nullptr));
        source.add_expanse(std::make_shared<Expanse>([](const glm::vec3&) { return true; }));
        add_emitter(source);

        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        const auto schema = read_schema(snap_base);

        ASSERT_TRUE(schema.has_value());
        ASSERT_EQ(schema->expanses.size(), 2U);
        EXPECT_TRUE(schema->expanses[0].contains.name.empty());
        ASSERT_TRUE(schema->expanses[0].bounds_min.has_value());
        EXPECT_EQ(*schema->expanses[0].bounds_min, glm::vec3(-1.0F));
        EXPECT_EQ(schema->expanses[1].contains.name, "left");
        EXPECT_FALSE(schema->expanses[1].bounds_min.has_value());
    }

    TEST_F(NexusStateTest, ReconstructRebuildsPositionsAndParameters)
    {
        auto full = add_emitter(source, glm::vec3(1.0F, 2.0F, 3.0F));
        full->set(Nexus::EmitterControls { .intensity = 0.5F });
        full->set(Nexus::EmitterControls { .radius = 2.0F });
        full->set(Nexus::EmitterControls { .color = glm::vec3(0.1F, 0.2F, 0.3F) });
        full->set(Nexus::EmitterControls { .size = 4.0F });
        auto plain = add_emitter(source, glm::vec3(-4.0F, 5.0F, 6.0F));
        plain->set(Nexus::EmitterControls { .intensity = 2.0F });
        plain->set(Nexus::EmitterControls { .radius = 1.0F });
        auto sensor = std::make_shared<Sensor>(3.0F);
        sensor->set({ .position = glm::vec3(7.0F, 8.0F, 9.0F) });
        source.wire(sensor).finalise();
        auto agent = std::make_shared<Agent>(5.0F);
        agent->set({ .position = glm::vec3(9.0F, -9.0F, 0.5F) });
        const glm::quat spin = glm::angleAxis(glm::radians(90.0F), glm::vec3(0.0F, 1.0F, 0.0F));
        agent->set({ .orientation = spin });
        agent->set(Nexus::AgentControls { .intensity = 0.25F });
        agent->set(Nexus::AgentControls { .radius = 7.0F });
        agent->set(Nexus::AgentControls { .color = glm::vec3(1.0F, 0.0F, 0.5F) });
        agent->set(Nexus::AgentControls { .size = 2.0F });
        source.wire(agent).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_EQ(result.constructed, 4);
        EXPECT_EQ(result.patched, 0);

        const auto e1 = target.get_emitter(1);
        ASSERT_NE(e1, nullptr);
        EXPECT_NEAR(e1->position()->x, 1.0F, 1e-4F);
        EXPECT_NEAR(e1->position()->y, 2.0F, 1e-4F);
        EXPECT_NEAR(e1->position()->z, 3.0F, 1e-4F);
        EXPECT_NEAR(e1->intensity(), 0.5F, 1e-4F);
        EXPECT_NEAR(e1->radius(), 2.0F, 1e-4F);
        ASSERT_TRUE(e1->color().has_value());
        EXPECT_NEAR(e1->color()->g, 0.2F, 1e-4F);
        ASSERT_TRUE(e1->size().has_value());
        EXPECT_NEAR(*e1->size(), 4.0F, 1e-4F);

        const auto e2 = target.get_emitter(2);
        ASSERT_NE(e2, nullptr);
        EXPECT_NEAR(e2->position()->x, -4.0F, 1e-4F);
        EXPECT_NEAR(e2->intensity(), 2.0F, 1e-4F);
        EXPECT_FALSE(e2->color().has_value());
        EXPECT_FALSE(e2->size().has_value());

        const auto s = target.get_sensor(3);
        ASSERT_NE(s, nullptr);
        EXPECT_NEAR(s->query_radius(), 3.0F, 1e-4F);
        EXPECT_NEAR(s->position()->y, 8.0F, 1e-4F);

        const auto a = target.get_agent(4);
        ASSERT_NE(a, nullptr);
        EXPECT_NEAR(a->query_radius(), 5.0F, 1e-4F);
        EXPECT_NEAR(a->radius(), 7.0F, 1e-4F);
        EXPECT_NEAR(a->intensity(), 0.25F, 1e-4F);
        ASSERT_TRUE(a->orientation().has_value());
        EXPECT_NEAR(std::abs(glm::dot(*a->orientation(), spin)), 1.0F, 1e-5F);
        ASSERT_TRUE(a->color().has_value());
        EXPECT_NEAR(a->color()->b, 0.5F, 1e-4F);
    }

    TEST_F(NexusStateTest, ReconstructKeepsKindsAndIds)
    {
        add_emitter(source);
        source.wire(std::make_shared<Sensor>(1.0F)).finalise();
        source.wire(std::make_shared<Agent>(1.0F)).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        restore(target, snap_base);

        EXPECT_EQ(target.all_ids(), (std::vector<uint32_t> { 1, 2, 3 }));
        EXPECT_EQ(target.kind(1), Fabric::Kind::Emitter);
        EXPECT_EQ(target.kind(2), Fabric::Kind::Sensor);
        EXPECT_EQ(target.kind(3), Fabric::Kind::Agent);
    }

    TEST_F(NexusStateTest, ReconstructWarnsWhenARuntimeIdDiffersFromTheSavedOne)
    {
        add_emitter(source);
        const auto dropped = add_emitter(source);
        add_emitter(source);
        source.remove(dropped->id());
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_EQ(result.constructed, 2);
        EXPECT_EQ(target.all_ids(), (std::vector<uint32_t> { 1, 2 }));
        EXPECT_TRUE(has_warning(result.warnings, "runtime_id=2"));
    }

    TEST_F(NexusStateTest, ReconstructResolvesNamedFunctionsFromTheRegistry)
    {
        source.wire(std::make_shared<Emitter>("pulse", [](const InfluenceContext&) { })).finalise();
        source.wire(std::make_shared<Sensor>(1.0F, "watch", [](const PerceptionContext&) { })).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        prime_influence(target, "pulse", [this](const InfluenceContext&) { ++target_pulse; });
        prime_perception(target, "watch", [this](const PerceptionContext&) { ++target_watch; });

        restore(target, snap_base);
        target.commit();

        EXPECT_EQ(target_pulse, 1);
        EXPECT_EQ(target_watch, 1);
        const auto restored = target.get_emitter(first_id(target));
        ASSERT_NE(restored, nullptr);
        EXPECT_EQ(restored->fn_name(), "pulse");
    }

    TEST_F(NexusStateTest, ReconstructLeavesUnknownFunctionsEmptyAndWarns)
    {
        source.wire(std::make_shared<Emitter>("pulse", [](const InfluenceContext&) { })).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto result = decoder.reconstruct(target, snap_base);

        const auto emitter = target.get_emitter(first_id(target));
        ASSERT_NE(emitter, nullptr);
        EXPECT_EQ(emitter->fn_name(), "pulse");
        EXPECT_FALSE(emitter->fn());
        EXPECT_TRUE(has_warning(result.warnings, "unknown 'pulse'"));
    }

    TEST_F(NexusStateTest, AnEveryWiringWithTimesRestoresAndStopsAfterThatManyFirings)
    {
        source.wire(std::make_shared<Emitter>("pulse", [](const InfluenceContext&) { })).every(0.001).times(3).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        prime_influence(target, "pulse", [this](const InfluenceContext&) { ++target_pulse; });

        restore(target, snap_base);
        step_samples(48UL * 20UL);

        EXPECT_EQ(target_pulse, 3);
    }

    TEST_F(NexusStateTest, EveryTokensAndDurationSurviveARoundTrip)
    {
        auto emitter = std::make_shared<Emitter>();
        source.wire(emitter)
            .every(0.05, Vruta::ProcessingToken::FRAME_ACCURATE)
            .for_duration(1.0, Vruta::ProcessingToken::FRAME_ACCURATE)
            .finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        restore(target, snap_base);
        ASSERT_TRUE(encoder.encode(target, again_base));
        const auto schema = read_schema(again_base);

        ASSERT_TRUE(schema.has_value());
        const auto& wiring = schema->entities[0].wiring;
        EXPECT_DOUBLE_EQ(*wiring.interval, 0.05);
        EXPECT_DOUBLE_EQ(*wiring.duration, 1.0);
        ASSERT_TRUE(wiring.interval_token.has_value());
        EXPECT_EQ(*wiring.interval_token, Vruta::ProcessingToken::FRAME_ACCURATE);
        ASSERT_TRUE(wiring.duration_token.has_value());
        EXPECT_EQ(*wiring.duration_token, Vruta::ProcessingToken::FRAME_ACCURATE);
    }

    TEST_F(NexusStateTest, AChoreographyRestoresItsStepsAndRepeatCount)
    {
        auto emitter = std::make_shared<Emitter>();
        source.wire(emitter).move_to(glm::vec3(1.0F, 0.0F, 0.0F), 0.5).move_to(glm::vec3(2.0F, 0.0F, 0.0F), 1.5).times(2).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        restore(target, snap_base);

        const auto* wiring = target.wiring_for(first_id(target));
        ASSERT_NE(wiring, nullptr);
        ASSERT_EQ(wiring->move_steps().size(), 2U);
        EXPECT_EQ(wiring->move_steps()[1].position, glm::vec3(2.0F, 0.0F, 0.0F));
        EXPECT_DOUBLE_EQ(wiring->move_steps()[1].delay_seconds, 1.5);
        EXPECT_EQ(wiring->times_count(), 2U);
    }

    TEST_F(NexusStateTest, ABindWiringFallsBackToCommitDrivenWithAWarning)
    {
        source.wire(std::make_shared<Emitter>("pulse", [](const InfluenceContext&) { })).bind("on", [] { }, "off", [] { }).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        prime_influence(target, "pulse", [this](const InfluenceContext&) { ++target_pulse; });

        const auto result = decoder.reconstruct(target, snap_base);
        target.commit();

        EXPECT_TRUE(has_warning(result.warnings, "commit_driven instead"));
        EXPECT_EQ(target_pulse, 1);
        const auto* wiring = target.wiring_for(first_id(target));
        ASSERT_NE(wiring, nullptr);
        EXPECT_FALSE(wiring->has_bind());
    }

    TEST_F(NexusStateTest, AFactoryWiringFallsBackToCommitDrivenWithAWarning)
    {
        int runs {};
        source.wire(std::make_shared<Emitter>()).use("make", [&runs]() { return counting_routine(&runs); }).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_TRUE(has_warning(result.warnings, "factory: unknown 'make'"));
    }

    TEST_F(NexusStateTest, ReconstructPatchesEntitiesThatAlreadyExistById)
    {
        auto saved = add_emitter(source, glm::vec3(1.0F, 2.0F, 3.0F));
        saved->set(Nexus::EmitterControls { .intensity = 0.75F });
        auto sensor = std::make_shared<Sensor>(4.0F);
        sensor->set({ .position = glm::vec3(5.0F) });
        source.wire(sensor).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        auto live_emitter = add_emitter(target, glm::vec3(50.0F));
        auto live_sensor = std::make_shared<Sensor>(1.0F);
        live_sensor->set({ .position = glm::vec3(60.0F) });
        target.wire(live_sensor).finalise();

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_EQ(result.patched, 2);
        EXPECT_EQ(result.constructed, 0);
        EXPECT_NEAR(live_emitter->position()->x, 1.0F, 1e-4F);
        EXPECT_NEAR(live_emitter->intensity(), 0.75F, 1e-4F);
        EXPECT_NEAR(live_sensor->query_radius(), 4.0F, 1e-4F);
        EXPECT_NEAR(live_sensor->position()->z, 5.0F, 1e-4F);
    }

    TEST_F(NexusStateTest, PatchingClearsAPositionTheSchemaDoesNotHave)
    {
        add_emitter(source);
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        auto live = add_emitter(target, glm::vec3(5.0F));

        restore(target, snap_base);

        EXPECT_FALSE(live->position().has_value());
    }

    TEST_F(NexusStateTest, AnIdHeldByAnotherKindIsSkipped)
    {
        add_emitter(source);
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        target.wire(std::make_shared<Sensor>(1.0F)).finalise();

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_EQ(result.skipped, 1);
        EXPECT_EQ(result.patched, 0);
        EXPECT_EQ(result.constructed, 0);
    }

    TEST_F(NexusStateTest, ALocusRoundTripsItsNavigation)
    {
        Kinesis::NavigationConfig config;
        config.initial_eye = { 1.0F, 2.0F, 3.0F };
        config.initial_target = { 4.0F, 2.0F, 0.0F };
        config.fov_radians = 1.0F;
        config.move_speed = 7.0F;
        auto locus = std::make_shared<Locus>(config, 2.0F, [](const PerceptionContext&) { }, [](const InfluenceContext&) { });
        locus->set(Nexus::LocusControls { .aspect = 2.0F });
        source.wire(locus).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        restore(target, snap_base);

        const auto restored = std::dynamic_pointer_cast<Locus>(target.get_agent(first_id(target)));
        ASSERT_NE(restored, nullptr);
        EXPECT_NEAR(restored->nav().eye.x, 1.0F, 1e-4F);
        EXPECT_NEAR(restored->nav().eye.z, 3.0F, 1e-4F);
        EXPECT_NEAR(restored->nav().fov_radians, 1.0F, 1e-5F);
        EXPECT_NEAR(restored->nav().move_speed, 7.0F, 1e-5F);
        EXPECT_NEAR(restored->nav().yaw, locus->nav().yaw, 1e-4F);
        EXPECT_NEAR(restored->nav().pitch, locus->nav().pitch, 1e-4F);
        EXPECT_NEAR(restored->aspect(), 2.0F, 1e-5F);
    }

    TEST_F(NexusStateTest, APresenceRoundTripsItsFalloffAndNames)
    {
        auto presence = std::make_shared<Presence>(4.0F, "see", [](const PerceptionContext&) { }, "act", [](const InfluenceContext&) { }, "spread", [](uint32_t, float) { });
        presence->set_falloff_curve(Presence::FalloffCurve::Exponential);
        presence->set(Nexus::PresenceControls { .falloff_radius = 2.0F });
        source.wire(presence).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto result = decoder.reconstruct(target, snap_base);

        const auto restored = std::dynamic_pointer_cast<Presence>(target.get_agent(first_id(target)));
        ASSERT_NE(restored, nullptr);
        ASSERT_TRUE(restored->falloff_curve().has_value());
        EXPECT_EQ(*restored->falloff_curve(), Presence::FalloffCurve::Exponential);
        EXPECT_FLOAT_EQ(restored->falloff_radius(), 2.0F);
        EXPECT_EQ(restored->radiate_fn_name(), "spread");
        EXPECT_TRUE(has_warning(result.warnings, "radiate_fn: unknown 'spread'"));
    }

    TEST_F(NexusStateTest, APresenceRestoresItsRegisteredFunctions)
    {
        auto presence = std::make_shared<Presence>(4.0F, "see", [](const PerceptionContext&) { }, "act", [](const InfluenceContext&) { }, "spread", [](uint32_t, float) { });
        source.wire(presence).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        int perceived = 0;
        int influenced = 0;
        int radiated = 0;
        target.register_perception("see", [&perceived](const PerceptionContext&) { ++perceived; });
        target.register_influence("act", [&influenced](const InfluenceContext&) { ++influenced; });
        target.register_radiate("spread", [&radiated](uint32_t, float) { ++radiated; });

        const auto result = decoder.reconstruct(target, snap_base);

        const auto restored = std::dynamic_pointer_cast<Presence>(target.get_agent(first_id(target)));
        ASSERT_NE(restored, nullptr);
        EXPECT_FALSE(has_warning(result.warnings, "unknown"));
        ASSERT_TRUE(static_cast<bool>(restored->radiate_fn()));
        restored->radiate_fn()(1U, 0.5F);
        EXPECT_EQ(radiated, 1);
        restored->invoke_perception(PerceptionContext {});
        restored->invoke_influence(InfluenceContext {});
        EXPECT_EQ(perceived, 1);
        EXPECT_EQ(influenced, 1);
    }

    TEST_F(NexusStateTest, WiringAPresenceRegistersItsRadiateFunction)
    {
        source.wire(std::make_shared<Presence>(4.0F, "see", [](const PerceptionContext&) { }, "act", [](const InfluenceContext&) { }, "spread", [](uint32_t, float) { })).finalise();

        EXPECT_NE(source.resolve_radiate_fn("spread"), nullptr);
        EXPECT_EQ(source.resolve_radiate_fn("other"), nullptr);
    }

    TEST_F(NexusStateTest, AddingAnExpanseRegistersItsNamedFunctions)
    {
        int entered = 0;
        int exited = 0;
        source.add_expanse(std::make_shared<Expanse>(
            "left", "arrive", "depart",
            [](const glm::vec3& p) { return p.x < 0.0F; },
            [&entered](uint32_t) { ++entered; },
            [&exited](uint32_t) { ++exited; }));

        const auto contains = source.resolve_expanse_fn("left");
        const auto arrive = source.resolve_crossing_fn("arrive");
        const auto depart = source.resolve_crossing_fn("depart");
        ASSERT_NE(contains, nullptr);
        ASSERT_NE(arrive, nullptr);
        ASSERT_NE(depart, nullptr);
        EXPECT_TRUE((*contains)(glm::vec3(-1.0F, 0.0F, 0.0F)));
        EXPECT_FALSE((*contains)(glm::vec3(1.0F, 0.0F, 0.0F)));
        (*arrive)(1U);
        (*depart)(1U);
        EXPECT_EQ(entered, 1);
        EXPECT_EQ(exited, 1);
    }

    TEST_F(NexusStateTest, AddingAnExpanseWithoutNamesOrCallablesRegistersNothing)
    {
        auto named_only = std::make_shared<Expanse>(box(1.0F));
        named_only->set_fn_name("ghost");
        named_only->set_on_enter_fn_name("phantom");
        source.add_expanse(std::make_shared<Expanse>(box(1.0F)));
        source.add_expanse(named_only);

        EXPECT_EQ(source.resolve_expanse_fn("ghost"), nullptr);
        EXPECT_EQ(source.resolve_crossing_fn("phantom"), nullptr);
    }

    TEST_F(NexusStateTest, RegisteringANameAgainReplacesTheFunction)
    {
        int first = 0;
        int second = 0;
        target.register_crossing("arrive", [&first](uint32_t) { ++first; });
        target.register_crossing("arrive", [&second](uint32_t) { ++second; });

        (*target.resolve_crossing_fn("arrive"))(1U);

        EXPECT_EQ(first, 0);
        EXPECT_EQ(second, 1);
    }

    TEST_F(NexusStateTest, RegisteringAnEmptyNameIsIgnored)
    {
        target.register_contains("", [](const glm::vec3&) { return true; });

        EXPECT_EQ(target.resolve_expanse_fn(""), nullptr);
    }

    TEST_F(NexusStateTest, ANamedPredicateExpanseRestoresWhenTheTargetRegistersIt)
    {
        source.add_expanse(std::make_shared<Expanse>("left", [](const glm::vec3& p) { return p.x < 0.0F; }, nullptr, nullptr));
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        target.register_contains("left", [](const glm::vec3& p) { return p.x < 0.0F; });

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_FALSE(has_warning(result.warnings, "unknown"));
        ASSERT_EQ(target.all_expanse_ids().size(), 1U);
        const auto restored = target.get_expanse(target.all_expanse_ids().front());
        EXPECT_EQ(restored->fn_name(), "left");
        EXPECT_TRUE(restored->contains(glm::vec3(-1.0F, 0.0F, 0.0F)));
        EXPECT_FALSE(restored->contains(glm::vec3(1.0F, 0.0F, 0.0F)));
    }

    TEST_F(NexusStateTest, AnExpanseCrossingRestoresWhenTheTargetRegistersIt)
    {
        auto expanse = std::make_shared<Expanse>(box(1.0F));
        expanse->set_on_enter_fn_name("arrive");
        expanse->set_on_exit_fn_name("depart");
        source.add_expanse(expanse);
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        int arrived = 0;
        int departed = 0;
        target.register_crossing("arrive", [&arrived](uint32_t) { ++arrived; });
        target.register_crossing("depart", [&departed](uint32_t) { ++departed; });

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_FALSE(has_warning(result.warnings, "unknown"));
        ASSERT_EQ(target.all_expanse_ids().size(), 1U);
        const auto restored = target.get_expanse(target.all_expanse_ids().front());
        ASSERT_TRUE(static_cast<bool>(restored->on_enter_fn()));
        ASSERT_TRUE(static_cast<bool>(restored->on_exit_fn()));
        restored->on_enter_fn()(1U);
        restored->on_exit_fn()(1U);
        EXPECT_EQ(arrived, 1);
        EXPECT_EQ(departed, 1);
    }

    TEST_F(NexusStateTest, ABoxExpanseRestoresAsAWorkingRegion)
    {
        source.add_expanse(std::make_shared<Expanse>(box(1.0F)));
        add_emitter(source);
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_EQ(result.constructed, 2);
        ASSERT_EQ(target.all_expanse_ids().size(), 1U);
        const auto restored = target.get_expanse(target.all_expanse_ids().front());
        EXPECT_TRUE(restored->fn_name().empty());
        EXPECT_TRUE(restored->contains(glm::vec3(0.5F)));
        EXPECT_FALSE(restored->contains(glm::vec3(5.0F)));
    }

    TEST_F(NexusStateTest, ANamedPredicateExpanseIsSkippedWhenNothingRegistersIt)
    {
        source.add_expanse(std::make_shared<Expanse>("left", [](const glm::vec3& p) { return p.x < 0.0F; }, nullptr, nullptr));
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_EQ(result.skipped, 1);
        EXPECT_TRUE(target.all_expanse_ids().empty());
        EXPECT_TRUE(has_warning(result.warnings, "no predicate"));
    }

    TEST_F(NexusStateTest, AnEquivalentExpanseAlreadyOnTheFabricIsPatchedNotDuplicated)
    {
        source.add_expanse(std::make_shared<Expanse>(box(1.0F)));
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        target.add_expanse(std::make_shared<Expanse>(box(1.0F)));

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_EQ(result.patched, 1);
        EXPECT_EQ(result.constructed, 0);
        EXPECT_EQ(target.all_expanse_ids().size(), 1U);
    }

    TEST_F(NexusStateTest, AnExpanseCrossingNameThatCannotBeResolvedIsKeptButEmpty)
    {
        auto expanse = std::make_shared<Expanse>(box(1.0F));
        expanse->set_on_enter_fn_name("arrive");
        source.add_expanse(expanse);
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_TRUE(has_warning(result.warnings, "on_enter: unknown 'arrive'"));
        ASSERT_EQ(target.all_expanse_ids().size(), 1U);
        EXPECT_EQ(target.get_expanse(target.all_expanse_ids().front())->on_enter_fn_name(), "arrive");
    }

    TEST_F(NexusStateTest, DecodePatchesExistingEntitiesAndCountsTheMissing)
    {
        auto first = add_emitter(source, glm::vec3(1.0F));
        first->set(Nexus::EmitterControls { .intensity = 0.5F });
        add_emitter(source, glm::vec3(2.0F));
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        auto live = add_emitter(target, glm::vec3(50.0F));

        EXPECT_TRUE(decoder.decode(target, snap_base));

        EXPECT_EQ(decoder.patched_count(), 1U);
        EXPECT_EQ(decoder.missing_count(), 1U);
        EXPECT_NEAR(live->position()->x, 1.0F, 1e-4F);
        EXPECT_EQ(target.all_ids().size(), 1U);
    }

    TEST_F(NexusStateTest, DecodeFailsWithAnErrorWhenTheFilesAreMissing)
    {
        EXPECT_FALSE(decoder.decode(target, snap_base + "_missing"));
        EXPECT_NE(decoder.last_error().find("Failed to load schema"), std::string::npos);
    }

    TEST_F(NexusStateTest, DecodeReadsTheValuesFromTheSchemaAndNeedsNoImage)
    {
        const auto emitter = add_emitter(source, glm::vec3(1.0F, 2.0F, 3.0F));
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        std::filesystem::remove(snap_base + ".exr");
        emitter->set({ .position = glm::vec3(9.0F) });

        EXPECT_TRUE(decoder.decode(source, snap_base));

        EXPECT_EQ(emitter->position(), glm::vec3(1.0F, 2.0F, 3.0F));
    }

    TEST_F(NexusStateTest, AControlTheEntityDoesNotHoldIsReportedAndSkipped)
    {
        add_emitter(source, glm::vec3(1.0F));
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        edit_schema(snap_base, [](nlohmann::json& json) { json["entities"][0]["controls"]["no_such_control"] = "4"; });

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_TRUE(has_warning(result.warnings, "control 'no_such_control' is not held"));
    }

    TEST_F(NexusStateTest, AnUnsupportedSchemaVersionIsRejected)
    {
        add_emitter(source);
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        edit_schema(snap_base, [](nlohmann::json& json) { json["version"] = 9999; });

        EXPECT_FALSE(decoder.decode(target, snap_base));
        EXPECT_NE(decoder.last_error().find("Unsupported schema version"), std::string::npos);

        const auto result = decoder.reconstruct(target, snap_base);
        EXPECT_EQ(result.constructed, 0);
        EXPECT_FALSE(decoder.last_error().empty());
    }

    TEST_F(NexusStateTest, AStateOlderThanTheMinimumIsRefusedAndChangesNothing)
    {
        const auto emitter = add_emitter(source, glm::vec3(1.0F));
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        edit_schema(snap_base, [](nlohmann::json& json) { json["version"] = Nexus::State::k_schema_min_version - 1; });
        emitter->set({ .position = glm::vec3(9.0F) });

        EXPECT_FALSE(decoder.decode(source, snap_base));
        EXPECT_NE(decoder.last_error().find("Unsupported schema version"), std::string::npos);
        EXPECT_EQ(emitter->position(), glm::vec3(9.0F));

        const auto result = decoder.reconstruct(target, snap_base);
        EXPECT_EQ(result.constructed, 0);
        EXPECT_TRUE(target.all_ids().empty());
    }

    TEST_F(NexusStateTest, AnUnknownKindIsSkippedWithAWarning)
    {
        add_emitter(source);
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        edit_schema(snap_base, [](nlohmann::json& json) { json["entities"][0]["kind"] = "banana"; });

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_EQ(result.skipped, 1);
        EXPECT_EQ(result.constructed, 0);
        EXPECT_TRUE(has_warning(result.warnings, "Unknown kind 'banana'"));
    }

    TEST_F(NexusStateTest, AnAttachmentToAnEntityWiredLaterComesBackUnderNewIds)
    {
        const auto lamp = add_emitter(source);
        const auto holder = std::make_shared<Agent>(1.0F);
        holder->set({ .position = glm::vec3(5.0F, 0.0F, 0.0F) });
        source.wire(holder).finalise();
        lamp->attach(holder, { .offset = { 0.0F, 2.0F, 0.0F } });
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        ASSERT_EQ(read_schema(snap_base)->entities[0].attach->holder, holder->id());

        prime_influence(target, "unused", [](const InfluenceContext&) { });
        prime_influence(target, "unused", [](const InfluenceContext&) { });
        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_FALSE(has_warning(result.warnings, "attached"));
        std::shared_ptr<Emitter> again;
        std::shared_ptr<Agent> leader;
        for (const uint32_t id : target.all_ids()) {
            again = again ? again : target.get_emitter(id);
            leader = leader ? leader : target.get_agent(id);
        }
        ASSERT_NE(again, nullptr);
        ASSERT_NE(leader, nullptr);
        EXPECT_NE(leader->id(), holder->id());
        EXPECT_EQ(*again->position(), glm::vec3(5.0F, 2.0F, 0.0F));

        leader->set({ .position = glm::vec3(0.0F, 0.0F, 9.0F) });
        target.commit();
        target.commit();
        EXPECT_EQ(*again->position(), glm::vec3(0.0F, 2.0F, 9.0F));
    }

    TEST_F(NexusStateTest, PatchingTurnsAroundWhoIsAttachedToWhom)
    {
        const auto first = add_emitter(source, glm::vec3(1.0F, 0.0F, 0.0F));
        const auto second = add_emitter(source, glm::vec3(0.0F));
        first->attach(second);
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        first->detach();
        second->attach(first);

        ASSERT_TRUE(decoder.decode(source, snap_base)) << decoder.last_error();

        EXPECT_TRUE(first->attached());
        EXPECT_FALSE(second->attached());
        second->set({ .position = glm::vec3(0.0F, 3.0F, 0.0F) });
        source.commit();
        source.commit();
        EXPECT_EQ(*first->position(), glm::vec3(1.0F, 3.0F, 0.0F));
    }

    TEST_F(NexusStateTest, AHolderOutsideTheFabricIsNotSaved)
    {
        const auto lamp = add_emitter(source);
        const auto stranger = add_emitter(target, glm::vec3(1.0F));
        lamp->attach(stranger);

        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        EXPECT_FALSE(read_schema(snap_base)->entities[0].attach.has_value());
    }

    TEST_F(NexusStateTest, HowLongAnExpanseLingersIsSaved)
    {
        const auto zone = std::make_shared<Expanse>(box(1.0F));
        zone->set({ .linger = 2.5F });
        source.add_expanse(zone);
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        restore(target, snap_base);

        ASSERT_EQ(target.all_expanse_ids().size(), 1U);
        const auto again = target.get_expanse(target.all_expanse_ids().front());
        EXPECT_FLOAT_EQ(Nexus::quantity_value<float>(again->get().linger).value_or(0.0F), 2.5F);
    }

    TEST_F(NexusStateTest, ASchemaSevenStateStillLoads)
    {
        add_emitter(source, glm::vec3(1.0F, 2.0F, 3.0F));
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        edit_schema(snap_base, [](nlohmann::json& json) { json["version"] = 7; });

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_EQ(result.constructed, 1);
        EXPECT_TRUE(decoder.last_error().empty());
    }

    class NexusTapestryStateTest : public NexusStateTest {
    protected:
        std::shared_ptr<Tapestry> make_tapestry()
        {
            return std::make_shared<Tapestry>(frames.scheduler, events, buffers);
        }

        void SetUp() override
        {
            NexusStateTest::SetUp();
            std::filesystem::create_directories(act_dir);
        }
    };

    TEST_F(NexusTapestryStateTest, ATapestryRoundTripsFabricsExpansesAndUserState)
    {
        auto original = make_tapestry();
        auto alpha = original->create_fabric("alpha", 2.0F);
        auto beta = original->create_fabric("beta", 3.0F);
        add_emitter(*alpha, glm::vec3(1.0F));
        add_emitter(*beta, glm::vec3(2.0F));
        add_emitter(*beta, glm::vec3(3.0F));
        const auto zone = original->create_expanse("zone", box(4.0F));
        alpha->add_expanse(zone);
        beta->add_expanse(zone);

        ASSERT_TRUE(encoder.encode(*original, act_dir, nlohmann::json { { "scene", 7 } }));

        EXPECT_TRUE(std::filesystem::exists(act_dir + "/tapestry.json"));
        EXPECT_TRUE(std::filesystem::exists(act_dir + "/alpha.json"));
        EXPECT_TRUE(std::filesystem::exists(act_dir + "/beta.exr"));

        auto restored = make_tapestry();
        const auto result = decoder.reconstruct(*restored, act_dir);

        EXPECT_TRUE(decoder.last_error().empty());
        const auto restored_alpha = restored->get_fabric("alpha");
        const auto restored_beta = restored->get_fabric("beta");
        ASSERT_NE(restored_alpha, nullptr);
        ASSERT_NE(restored_beta, nullptr);
        EXPECT_EQ(restored_alpha->all_ids().size(), 1U);
        EXPECT_EQ(restored_beta->all_ids().size(), 2U);

        const auto restored_zone = restored->get_expanse("zone");
        ASSERT_NE(restored_zone, nullptr);
        ASSERT_TRUE(restored_zone->bounds().has_value());
        EXPECT_EQ(restored_zone->bounds()->max, glm::vec3(4.0F));
        EXPECT_EQ(restored_alpha->get_expanse(restored_zone->id()), restored_zone);
        EXPECT_EQ(restored_beta->get_expanse(restored_zone->id()), restored_zone);
        ASSERT_TRUE(result.user_state.contains("scene"));
        EXPECT_EQ(result.user_state.at("scene").get<int>(), 7);
    }

    TEST_F(NexusTapestryStateTest, ASuccessfulEncodeLeavesNoStagingDirectory)
    {
        auto original = make_tapestry();
        add_emitter(*original->create_fabric("alpha"), glm::vec3(1.0F));

        ASSERT_TRUE(encoder.encode(*original, act_dir));

        EXPECT_FALSE(std::filesystem::exists(act_dir + "/.staging"));
    }

    TEST_F(NexusTapestryStateTest, AFailedEncodeLeavesNoFilesBehind)
    {
        auto original = make_tapestry();
        add_emitter(*original->create_fabric("alpha"), glm::vec3(1.0F));
        add_emitter(*original->create_fabric(std::string(300, 'x')), glm::vec3(2.0F));

        EXPECT_FALSE(encoder.encode(*original, act_dir));

        EXPECT_FALSE(std::filesystem::exists(act_dir + "/tapestry.json"));
        EXPECT_FALSE(std::filesystem::exists(act_dir + "/alpha.json"));
        EXPECT_FALSE(std::filesystem::exists(act_dir + "/alpha.exr"));
        EXPECT_FALSE(std::filesystem::exists(act_dir + "/.staging"));
        EXPECT_FALSE(encoder.last_error().empty());
    }

    TEST_F(NexusTapestryStateTest, AFailedEncodeKeepsThePreviousSnapshotReadable)
    {
        auto first = make_tapestry();
        add_emitter(*first->create_fabric("alpha"), glm::vec3(1.0F));
        ASSERT_TRUE(encoder.encode(*first, act_dir, nlohmann::json { { "scene", 1 } }));

        auto second = make_tapestry();
        add_emitter(*second->create_fabric("alpha"), glm::vec3(5.0F));
        add_emitter(*second->create_fabric(std::string(300, 'x')), glm::vec3(2.0F));
        ASSERT_FALSE(encoder.encode(*second, act_dir, nlohmann::json { { "scene", 2 } }));

        auto restored = make_tapestry();
        const auto result = decoder.reconstruct(*restored, act_dir);
        EXPECT_EQ(result.skipped, 0);
        const auto alpha = restored->get_fabric("alpha");
        ASSERT_NE(alpha, nullptr);
        ASSERT_EQ(alpha->all_ids().size(), 1U);
        const auto emitter = alpha->get_emitter(alpha->all_ids().front());
        ASSERT_NE(emitter, nullptr);
        ASSERT_TRUE(emitter->position().has_value());
        EXPECT_NEAR(emitter->position()->x, 1.0F, 1e-4F);
    }

    TEST_F(NexusTapestryStateTest, EncodingOverAPreviousSnapshotReplacesIt)
    {
        auto first = make_tapestry();
        add_emitter(*first->create_fabric("alpha"), glm::vec3(1.0F));
        ASSERT_TRUE(encoder.encode(*first, act_dir));

        auto second = make_tapestry();
        add_emitter(*second->create_fabric("alpha"), glm::vec3(5.0F));
        ASSERT_TRUE(encoder.encode(*second, act_dir));

        auto restored = make_tapestry();
        const auto result = decoder.reconstruct(*restored, act_dir);
        EXPECT_EQ(result.skipped, 0);
        const auto alpha = restored->get_fabric("alpha");
        ASSERT_NE(alpha, nullptr);
        const auto emitter = alpha->get_emitter(alpha->all_ids().front());
        ASSERT_NE(emitter, nullptr);
        ASSERT_TRUE(emitter->position().has_value());
        EXPECT_NEAR(emitter->position()->x, 5.0F, 1e-4F);
    }

    TEST_F(NexusTapestryStateTest, FabricCellSizesSurviveARoundTrip)
    {
        auto original = make_tapestry();
        auto alpha = original->create_fabric("alpha", 2.0F);
        auto beta = original->create_fabric("beta", 3.0F);
        add_emitter(*alpha);
        add_emitter(*beta);
        ASSERT_TRUE(encoder.encode(*original, act_dir));

        auto restored = make_tapestry();
        restore(*restored, act_dir);
        std::filesystem::create_directories(act2_dir);
        ASSERT_TRUE(encoder.encode(*restored, act2_dir));

        EXPECT_FLOAT_EQ(*read_schema(act2_dir + "/alpha")->cell_size, 2.0F);
        EXPECT_FLOAT_EQ(*read_schema(act2_dir + "/beta")->cell_size, 3.0F);
    }

    TEST_F(NexusTapestryStateTest, TapestryOwnedExpansesAreNotRepeatedInTheFabricFiles)
    {
        auto original = make_tapestry();
        auto alpha = original->create_fabric("alpha");
        add_emitter(*alpha);
        const auto zone = original->create_expanse("zone", box(1.0F));
        alpha->add_expanse(zone);
        alpha->add_expanse(std::make_shared<Expanse>(box(2.0F)));

        ASSERT_TRUE(encoder.encode(*original, act_dir));
        const auto schema = read_schema(act_dir + "/alpha");

        ASSERT_TRUE(schema.has_value());
        ASSERT_EQ(schema->expanses.size(), 1U);
        EXPECT_EQ(*schema->expanses[0].bounds_max, glm::vec3(2.0F));
    }

    TEST_F(NexusTapestryStateTest, AnEmptyFabricInATapestryStillEncodesEverything)
    {
        auto original = make_tapestry();
        add_emitter(*original->create_fabric("alpha"));
        const auto empty = original->create_fabric("beta");
        ASSERT_NE(empty, nullptr);

        ASSERT_TRUE(encoder.encode(*original, act_dir));

        EXPECT_TRUE(std::filesystem::exists(act_dir + "/tapestry.json"));
        EXPECT_TRUE(std::filesystem::exists(act_dir + "/beta.json"));
        EXPECT_FALSE(std::filesystem::exists(act_dir + "/beta.exr"));

        auto restored = make_tapestry();
        restore(*restored, act_dir);
        ASSERT_NE(restored->get_fabric("beta"), nullptr);
        EXPECT_TRUE(restored->get_fabric("beta")->all_ids().empty());
        EXPECT_EQ(restored->get_fabric("alpha")->all_ids().size(), 1U);
    }

    TEST_F(NexusTapestryStateTest, AnUnnamedFabricIsStoredUnderItsPlaceWhateverFabricsExistElsewhere)
    {
        const auto elsewhere = make_tapestry();
        static_cast<void>(elsewhere->create_fabric());
        auto original = make_tapestry();
        static_cast<void>(original->create_fabric("alpha"));
        add_emitter(*original->create_fabric());

        ASSERT_TRUE(encoder.encode(*original, act_dir));

        EXPECT_TRUE(std::filesystem::exists(act_dir + "/alpha.json"));
        EXPECT_TRUE(std::filesystem::exists(act_dir + "/2.json"));
        EXPECT_FALSE(std::filesystem::exists(act_dir + "/1.json"));
    }

    TEST_F(NexusTapestryStateTest, AnUnnamedFabricNeverOverwritesOneNamedAfterItsPlace)
    {
        auto original = make_tapestry();
        const auto zone = original->create_expanse("zone", box(4.0F));
        const auto first = original->create_fabric("2");
        const auto second = original->create_fabric();
        const auto third = original->create_fabric();
        add_emitter(*first);
        for (int i = 0; i < 2; ++i) {
            add_emitter(*second);
        }
        for (int i = 0; i < 3; ++i) {
            add_emitter(*third);
        }
        third->add_expanse(zone);

        ASSERT_TRUE(encoder.encode(*original, act_dir));
        auto restored = make_tapestry();
        restore(*restored, act_dir);

        std::vector<size_t> entities;
        for (const auto& fabric : restored->all_fabrics()) {
            entities.push_back(fabric->all_ids().size());
        }
        EXPECT_EQ(entities, (std::vector<size_t> { 1, 2, 3 }));
        EXPECT_TRUE(restored->all_fabrics()[0]->all_expanse_ids().empty());
        EXPECT_EQ(restored->all_fabrics()[2]->all_expanse_ids().size(), 1U);
    }

    TEST_F(NexusTapestryStateTest, ReconstructPatchesAFabricAndExpanseTheTapestryAlreadyHolds)
    {
        auto original = make_tapestry();
        auto alpha = original->create_fabric("alpha");
        add_emitter(*alpha, glm::vec3(1.0F));
        const auto zone = original->create_expanse("zone", box(4.0F));
        alpha->add_expanse(zone);
        ASSERT_TRUE(encoder.encode(*original, act_dir));

        auto restored = make_tapestry();
        auto live = restored->create_fabric("alpha");
        auto live_emitter = add_emitter(*live, glm::vec3(50.0F));
        const auto live_zone = restored->create_expanse("zone", box(1.0F));

        const auto result = decoder.reconstruct(*restored, act_dir);

        EXPECT_EQ(restored->get_fabric("alpha"), live);
        EXPECT_NEAR(live_emitter->position()->x, 1.0F, 1e-4F);
        EXPECT_EQ(restored->get_expanse("zone"), live_zone);
        EXPECT_EQ(live_zone->bounds()->max, glm::vec3(4.0F));
        EXPECT_GE(result.patched, 2);
    }

    TEST_F(NexusTapestryStateTest, ReconstructFailsWhenTheTapestryFileIsMissing)
    {
        auto restored = make_tapestry();

        const auto result = decoder.reconstruct(*restored, act_dir);

        EXPECT_EQ(result.constructed, 0);
        EXPECT_NE(decoder.last_error().find("Failed to load tapestry schema"), std::string::npos);
        EXPECT_TRUE(restored->all_fabrics().empty());
    }

    TEST_F(NexusStateTest, ConeAndAttenuationReachTheInfluenceAndAreSaved)
    {
        auto seen = std::make_shared<InfluenceContext>();
        auto lamp = std::make_shared<Emitter>("cone_probe", [seen](const InfluenceContext& ctx) { *seen = ctx; });
        lamp->set(Nexus::EmitterControls { .cone = glm::vec2(0.25F, 0.5F), .attenuation = glm::vec3(1.0F, 2.0F, 3.0F) });
        source.wire(lamp).finalise();
        source.fire(lamp->id());

        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        restore(target, snap_base);

        EXPECT_EQ(seen->cone, glm::vec2(0.25F, 0.5F));
        EXPECT_EQ(seen->attenuation, glm::vec3(1.0F, 2.0F, 3.0F));
        const auto restored = target.get_emitter(first_id(target));
        ASSERT_NE(restored, nullptr);
        EXPECT_EQ(restored->cone(), glm::vec2(0.25F, 0.5F));
        EXPECT_EQ(restored->attenuation(), glm::vec3(1.0F, 2.0F, 3.0F));
    }

    TEST_F(NexusStateTest, ACourseEventTriggerIsSavedAndFiresTheRestoredEntity)
    {
        auto course = Kriya::Course::create(8.0, { .in = 0.0, .out = 1.0, .edge = Kriya::CourseEdge::Loop });
        auto lamp = std::make_shared<Emitter>();
        source.wire(lamp).on(course->subscribe(Kriya::CourseEventKind::Marked)).finalise();
        auto saving = std::make_shared<Nexus::State::Bindings>();
        saving->courses["walk"] = course;
        StateEncoder named(saving);
        ASSERT_TRUE(named.encode(source, snap_base)) << named.last_error();

        const auto schema = read_schema(snap_base);
        ASSERT_TRUE(schema.has_value());
        const auto& wiring = schema->entities.at(0).wiring;
        ASSERT_EQ(wiring.triggers.size(), 1U);
        EXPECT_EQ(wiring.triggers[0].kind, Nexus::State::TriggerKind::Course);
        EXPECT_EQ(wiring.triggers[0].source, "walk");
        EXPECT_EQ(wiring.triggers[0].course_event, Kriya::CourseEventKind::Marked);
        EXPECT_TRUE(wiring.lost.empty());

        StateDecoder loader(saving);
        const auto result = loader.reconstruct(target, snap_base);
        EXPECT_TRUE(result.warnings.empty()) << (result.warnings.empty() ? std::string {} : result.warnings.front());
        ASSERT_TRUE(named.encode(target, again_base)) << named.last_error();
        EXPECT_EQ(read_schema(again_base)->entities.at(0).wiring.triggers.size(), 1U);
    }

    TEST_F(NexusStateTest, PatchingWiresAnEntityAgainWhenItsWiringDiffers)
    {
        auto lamp = std::make_shared<Emitter>();
        source.wire(lamp).every(0.5).finalise();
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();
        auto live = std::make_shared<Emitter>();
        target.wire(live).finalise();
        ASSERT_EQ(live->id(), lamp->id());

        const auto result = decoder.reconstruct(target, snap_base);

        EXPECT_EQ(result.patched, 1);
        ASSERT_TRUE(encoder.encode(target, again_base)) << encoder.last_error();
        const auto saved = read_schema(snap_base);
        const auto again = read_schema(again_base);
        ASSERT_TRUE(saved && again);
        EXPECT_TRUE(again->entities.at(0).wiring == saved->entities.at(0).wiring);
    }

    TEST_F(NexusTapestryStateTest, PatchingATapestryExpanseRestoresItsControls)
    {
        auto bindings = std::make_shared<Nexus::State::Bindings>();
        bindings->register_controls<StateExtraControls>();
        const auto make = [&] {
            return std::make_shared<Tapestry>(frames.scheduler, events, buffers);
        };
        const auto saved = make();
        static_cast<void>(saved->create_fabric("stage"));
        const auto room = saved->create_expanse<Expanse>("room", box(2.0F));
        room->extend<StateExtraControls>().hunger.assign(Nexus::Quantity(0.5F));
        const auto live = make();
        const auto kept = live->create_expanse<Expanse>("room", box(1.0F));
        const auto directory = (std::filesystem::current_path() / "rooms").string();

        StateEncoder named(bindings);
        ASSERT_TRUE(named.encode(*saved, directory)) << named.last_error();
        StateDecoder loader(bindings);
        static_cast<void>(loader.reconstruct(*live, directory));

        const auto hunger = kept->extend<StateExtraControls>().hunger;
        ASSERT_TRUE(hunger.has_value());
        EXPECT_FLOAT_EQ(hunger.value<float>(), 0.5F);
    }

    TEST_F(NexusStateTest, ALocusFollowingAnotherFollowsItAgainWithItsOffset)
    {
        const auto make = [] {
            return std::make_shared<Locus>(Kinesis::NavigationConfig {}, 1.0F,
                [](const PerceptionContext&) { }, [](const InfluenceContext&) { });
        };
        const auto leader = make();
        const auto follower = make();
        source.wire(std::shared_ptr<Agent>(leader)).finalise();
        source.wire(std::shared_ptr<Agent>(follower)).finalise();
        const glm::mat4 offset = glm::translate(glm::mat4(1.0F), glm::vec3(0.0F, 0.0F, 3.0F));
        ASSERT_TRUE(follower->follow(leader->view(), offset));
        ASSERT_TRUE(encoder.encode(source, snap_base)) << encoder.last_error();

        restore(target, snap_base);

        const auto ids = target.all_ids();
        ASSERT_EQ(ids.size(), 2U);
        std::vector<std::shared_ptr<Locus>> restored;
        for (const uint32_t id : ids) {
            restored.push_back(std::dynamic_pointer_cast<Locus>(target.get_agent(id)));
            ASSERT_NE(restored.back(), nullptr);
        }
        const auto again = restored[0]->is_following() ? restored[0] : restored[1];
        const auto lead = again == restored[0] ? restored[1] : restored[0];
        ASSERT_TRUE(again->following().has_value());
        EXPECT_EQ(again->following()->first, lead->view());
        EXPECT_EQ(again->following()->second, offset);
    }
}

TEST(NexusRenderSinkRecordTest, DrawConfigurationSurvivesARoundTrip)
{
    Nexus::State::RenderSinkRecord record;
    record.depth_test = Portal::Graphics::CompareOp::LESS_OR_EQUAL;
    record.depth_write = false;
    record.view_pinned = true;
    record.draw_band = Portal::Graphics::DrawBand::TRANSLUCENT;
    record.draw_priority = 4;
    record.unit_extents = true;

    IO::JSONSerializer serializer;
    const auto read = serializer.decode<Nexus::State::RenderSinkRecord>(serializer.encode(record));

    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(*read, record);
}

TEST(NexusRenderSinkRecordTest, AShaderIsSavedAsItsNameAndWithItsFunctionOnlyWhereThatIsNotMain)
{
    Nexus::State::RenderSinkRecord record;
    record.vertex_shader = "triangle.vert.spv";
    record.fragment_shader = { "ribbons.spv", "shade_wet" };

    IO::JSONSerializer serializer;
    const auto text = serializer.encode(record);
    const auto saved = nlohmann::json::parse(text);
    EXPECT_EQ(saved.at("vertex_shader"), "triangle.vert.spv");
    EXPECT_EQ(saved.at("geometry_shader"), "");
    EXPECT_EQ(saved.at("fragment_shader").at("entry_point"), "shade_wet");

    const auto read = serializer.decode<Nexus::State::RenderSinkRecord>(text);
    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(*read, record);
}

TEST(NexusRenderSinkRecordTest, ARecordSavedWithoutTheDrawMembersReadsWithTheirDefaults)
{
    IO::JSONSerializer serializer;
    const auto read = serializer.decode<Nexus::State::RenderSinkRecord>(R"({ "draw_priority": 2 })");

    ASSERT_TRUE(read.has_value());
    EXPECT_FALSE(read->depth_test.has_value());
    EXPECT_TRUE(read->depth_write);
    EXPECT_FALSE(read->view_pinned);
    EXPECT_FALSE(read->draw_band.has_value());
    EXPECT_FALSE(read->unit_extents.has_value());
    EXPECT_EQ(read->draw_priority, 2);
}

}
