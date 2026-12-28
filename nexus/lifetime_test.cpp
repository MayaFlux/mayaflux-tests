#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../support/frame_scheduler.hpp"
#include "../support/scripted_window.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Kriya/InputEvents.hpp"
#include "MayaFlux/Nexus/Tapestry.hpp"
#include "MayaFlux/Vruta/BroadcastSource.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kinesis::AABB3D;
    using Nexus::Agent;
    using Nexus::CrossingContext;
    using Nexus::Emitter;
    using Nexus::Expanse;
    using Nexus::Fabric;
    using Nexus::InfluenceContext;
    using Nexus::PerceptionContext;
    using Nexus::Tapestry;

    constexpr uint32_t k_lifetime_channel = 1;
    constexpr auto k_frames = Vruta::ProcessingToken::FRAME_ACCURATE;
    constexpr double k_chain_step_seconds = 0.05;
    constexpr uint64_t k_chain_step_frames = 3;

    class NexusLifetimeTest : public ::testing::Test {
    protected:
        std::shared_ptr<Fabric> make_fabric()
        {
            return std::make_shared<Fabric>(frames.scheduler, events, buffers, 1.0F);
        }

        std::shared_ptr<Emitter> make_emitter(std::function<void()> then = {})
        {
            return std::make_shared<Emitter>([this, then = std::move(then)](const InfluenceContext&) {
                ++fired;
                if (then) {
                    then();
                }
            });
        }

        void step_frames(uint64_t count)
        {
            for (uint64_t i = 0; i < count; ++i) {
                frames.tick(1);
            }
        }

        /** @brief A removal that matches nothing, which lets finished events be dropped. */
        void collect() { fabric->remove(0); }

        [[nodiscard]] size_t audio_buffers() const
        {
            return buffers->get_buffers(Buffers::ProcessingToken::AUDIO_BACKEND, k_lifetime_channel).size();
        }

        FrameScheduler frames;
        std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
        std::shared_ptr<Buffers::BufferManager> buffers = std::make_shared<Buffers::BufferManager>();
        std::shared_ptr<ScriptedWindow> window = std::make_shared<ScriptedWindow>(400U, 300U);
        std::shared_ptr<Fabric> fabric = make_fabric();
        int fired {};
    };

    // =========================================================================
    // Events that end their own wiring
    // =========================================================================

    TEST_F(NexusLifetimeTest, AKeyTriggerCanRemoveItsOwnEntity)
    {
        const auto remover = std::make_shared<Emitter>([this](const InfluenceContext&) {
            ++fired;
            fabric->remove(1);
        });
        fabric->wire(remover).on(window, IO::Keys::A).finalise();

        window->key_down(IO::Keys::A);
        window->key_down(IO::Keys::A);

        EXPECT_EQ(fired, 1);
        EXPECT_TRUE(fabric->all_ids().empty());
        EXPECT_EQ(remover->id(), 0U);
        collect();
        EXPECT_TRUE(events->get_event_names().empty());
    }

    TEST_F(NexusLifetimeTest, TheLastCountedFiringCanRemoveItsEntity)
    {
        const auto emitter = make_emitter();
        fabric->wire(emitter)
            .on(window, IO::Keys::A)
            .times(2)
            .on_complete([this] { fabric->remove(1); })
            .finalise();

        for (int i = 0; i < 4; ++i) {
            window->key_down(IO::Keys::A);
        }

        EXPECT_EQ(fired, 2);
        EXPECT_TRUE(fabric->all_ids().empty());
    }

    TEST_F(NexusLifetimeTest, ATriggerCanCancelItsOwnWiring)
    {
        const auto emitter = make_emitter([this] { fabric->cancel_wiring(1); });
        fabric->wire(emitter).on(window, IO::Keys::A).finalise();

        window->key_down(IO::Keys::A);
        window->key_down(IO::Keys::A);

        EXPECT_EQ(fired, 1);
        EXPECT_EQ(fabric->all_ids(), (std::vector<uint32_t> { 1 }));
        EXPECT_EQ(emitter->id(), 1U);
    }

    TEST_F(NexusLifetimeTest, ATriggerCanRemoveItsEntityAndWireItAgain)
    {
        std::shared_ptr<Emitter> emitter;
        emitter = make_emitter([this, &emitter] {
            if (fired == 1) {
                fabric->remove(emitter->id());
                fabric->wire(emitter).on(window, IO::Keys::B).finalise();
            }
        });
        fabric->wire(emitter).on(window, IO::Keys::A).finalise();

        window->key_down(IO::Keys::A);
        window->key_down(IO::Keys::A);
        EXPECT_EQ(fired, 1);

        window->key_down(IO::Keys::B);
        EXPECT_EQ(fired, 2);
        EXPECT_EQ(fabric->all_ids().size(), 1U);
    }

    TEST_F(NexusLifetimeTest, AReleaseCallbackCanRemoveItsEntity)
    {
        int released {};
        fabric->wire(make_emitter())
            .on(window, IO::Keys::A, false, [this, &released] {
                ++released;
                fabric->remove(1);
            })
            .finalise();

        window->key_down(IO::Keys::A);
        window->key_up(IO::Keys::A);
        window->key_down(IO::Keys::A);
        window->key_up(IO::Keys::A);

        EXPECT_EQ(fired, 1);
        EXPECT_EQ(released, 1);
    }

    TEST_F(NexusLifetimeTest, AScrollCallbackCanRemoveItsEntity)
    {
        int scrolled {};
        fabric->wire(make_emitter())
            .on_scroll(window, [this, &scrolled](double, double) {
                ++scrolled;
                fabric->remove(1);
            })
            .finalise();

        window->scroll(0.0, 1.0);
        window->scroll(0.0, 1.0);

        EXPECT_EQ(scrolled, 1);
        EXPECT_TRUE(fabric->all_ids().empty());
    }

    TEST_F(NexusLifetimeTest, ABroadcastFiringCanRemoveItsEntity)
    {
        const auto source = std::make_shared<Vruta::BroadcastSource<int>>();
        fabric->wire(make_emitter([this] { fabric->remove(1); })).on(source).finalise();

        source->signal(1);
        source->signal(2);

        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusLifetimeTest, ABroadcastReceiverCanRemoveItsEntityBeforeTheFiring)
    {
        const auto source = std::make_shared<Vruta::BroadcastSource<int>>();
        int received {};
        fabric->wire(make_emitter())
            .on(source, [this, &received](const int&) {
                ++received;
                fabric->remove(1);
            })
            .finalise();

        source->signal(1);
        source->signal(2);

        EXPECT_EQ(received, 1);
        EXPECT_EQ(fired, 0);
    }

    TEST_F(NexusLifetimeTest, AnEventFactoryCanRemoveItsEntityFromInsideItsEvent)
    {
        int pressed {};
        fabric->wire(make_emitter())
            .use(Nexus::Wiring::EventFactory([this, &pressed](Vruta::TaskScheduler&) {
                return Kriya::key_pressed(window, IO::Keys::A, [this, &pressed] {
                    ++pressed;
                    fabric->remove(1);
                });
            }))
            .finalise();

        window->key_down(IO::Keys::A);
        window->key_down(IO::Keys::A);

        EXPECT_EQ(pressed, 1);
        collect();
        EXPECT_TRUE(events->get_event_names().empty());
    }

    TEST_F(NexusLifetimeTest, ATriggerCanDropTheLastReferenceToItsFabric)
    {
        const auto emitter = make_emitter([this] { fabric.reset(); });
        fabric->wire(emitter).on(window, IO::Keys::A).finalise();
        const std::weak_ptr<Fabric> watched = fabric;

        window->key_down(IO::Keys::A);
        window->key_down(IO::Keys::A);

        EXPECT_EQ(fired, 1);
        EXPECT_TRUE(watched.expired());
        EXPECT_EQ(emitter->id(), 0U);
    }

    TEST_F(NexusLifetimeTest, AConditionOrItsFiringCanDropTheLastReferenceToItsFabric)
    {
        for (const bool while_checking : { true, false }) {
            FrameScheduler clock;
            auto local = std::make_shared<Fabric>(clock.scheduler, events, std::make_shared<Buffers::BufferManager>(), 1.0F);
            const std::weak_ptr<Fabric> watched = local;
            int asked {};
            int ran {};
            const auto emitter = std::make_shared<Emitter>([&](const InfluenceContext&) {
                ++ran;
                local.reset();
            });
            local->wire(emitter)
                .when([&] {
                    ++asked;
                    if (while_checking) {
                        local.reset();
                    }
                    return true;
                })
                .on(window, IO::Keys::A)
                .finalise();

            clock.tick(1);
            clock.tick(1);
            window->key_down(IO::Keys::A);

            EXPECT_EQ(asked, 1);
            EXPECT_EQ(ran, 1) << "the Fabric lives until the check that dropped it returns";
            EXPECT_TRUE(watched.expired());
            EXPECT_EQ(emitter->id(), 0U);
        }
    }

    TEST_F(NexusLifetimeTest, AWorkerFiringCanDropTheLastReferenceToItsFabric)
    {
        for (int round = 0; round < 50; ++round) {
            auto scheduler = std::make_shared<Vruta::TaskScheduler>(48000U);
            auto local = std::make_shared<Fabric>(scheduler, events, std::make_shared<Buffers::BufferManager>(), 1.0F);
            const auto held = std::make_shared<std::shared_ptr<Fabric>>(local);
            const std::weak_ptr<Fabric> watched = local;
            const auto ran = std::make_shared<std::atomic<int>>(0);
            const auto emitter = std::make_shared<Emitter>([held, ran](const InfluenceContext&) {
                ++*ran;
                held->reset();
            });
            local->wire(emitter).when([] { return true; }, Vruta::ProcessingToken::CONDITIONAL).finalise();
            local.reset();

            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!watched.expired() && std::chrono::steady_clock::now() < limit) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            EXPECT_TRUE(watched.expired());
            scheduler->terminate_all_tasks();
            EXPECT_EQ(ran->load(), 1);
            EXPECT_EQ(emitter->id(), 0U);
        }
    }

    TEST_F(NexusLifetimeTest, ATriggerRemovingAnotherEntityStopsItForTheSameEvent)
    {
        int victim {};
        fabric->wire(make_emitter([this] { fabric->remove(2); })).on(window, IO::Keys::A).finalise();
        fabric->wire(std::make_shared<Emitter>([&victim](const InfluenceContext&) { ++victim; }))
            .on(window, IO::Keys::A)
            .finalise();

        window->key_down(IO::Keys::A);

        EXPECT_EQ(fired, 1);
        EXPECT_EQ(victim, 0);
    }

    // =========================================================================
    // Removal during commit and fire
    // =========================================================================

    TEST_F(NexusLifetimeTest, ACommitDrivenEntityCanRemoveItselfAndTheRestStillFire)
    {
        int others {};
        fabric->wire(make_emitter([this] { fabric->remove(1); })).finalise();
        fabric->wire(std::make_shared<Emitter>([&others](const InfluenceContext&) { ++others; })).finalise();

        fabric->commit();
        fabric->commit();

        EXPECT_EQ(fired, 1);
        EXPECT_EQ(others, 2);
    }

    TEST_F(NexusLifetimeTest, AnEntityRemovedByAnEarlierOneDoesNotFireInThatCommit)
    {
        int later {};
        fabric->wire(make_emitter([this] { fabric->remove(2); })).finalise();
        fabric->wire(std::make_shared<Emitter>([&later](const InfluenceContext&) { ++later; })).finalise();

        fabric->commit();

        EXPECT_EQ(later, 0);
    }

    TEST_F(NexusLifetimeTest, ACommitDrivenEntityCanRemoveEveryEntity)
    {
        const auto clear = [this] {
            for (const uint32_t id : fabric->all_ids()) {
                fabric->remove(id);
            }
        };
        for (int i = 0; i < 4; ++i) {
            fabric->wire(make_emitter(clear)).finalise();
        }

        fabric->commit();

        EXPECT_EQ(fired, 1);
        EXPECT_TRUE(fabric->all_ids().empty());
    }

    TEST_F(NexusLifetimeTest, AnEntityWiredDuringACommitFiresFromTheNextOne)
    {
        int added {};
        fabric->wire(make_emitter([this, &added] {
            if (fired == 1) {
                fabric->wire(std::make_shared<Emitter>([&added](const InfluenceContext&) { ++added; })).finalise();
            }
        })).finalise();

        fabric->commit();
        EXPECT_EQ(added, 0);

        fabric->commit();
        EXPECT_EQ(added, 1);
    }

    TEST_F(NexusLifetimeTest, ACommitFromInsideACommitIsIgnored)
    {
        fabric->wire(make_emitter([this] { fabric->commit(); })).finalise();

        fabric->commit();

        EXPECT_EQ(fired, 1);
    }

    TEST_F(NexusLifetimeTest, AnAgentRemovedByItsPerceptionDoesNotInfluence)
    {
        int influenced {};
        const auto agent = std::make_shared<Agent>(
            1.0F,
            [this](const PerceptionContext&) { fabric->remove(1); },
            [&influenced](const InfluenceContext&) { ++influenced; });
        fabric->wire(agent).finalise();

        fabric->commit();

        EXPECT_EQ(influenced, 0);
    }

    TEST_F(NexusLifetimeTest, SinksAreHeldUntilTheRemovingCallbackReturns)
    {
        const size_t before = audio_buffers();
        size_t during {};
        uint32_t id_during {};
        std::shared_ptr<Emitter> emitter;
        emitter = make_emitter([this, &emitter, &during, &id_during] {
            fabric->remove(emitter->id());
            during = emitter->audio_sinks().size();
            id_during = emitter->id();
        });
        emitter->sink_audio(*buffers, k_lifetime_channel);
        fabric->wire(emitter).finalise();

        fabric->fire(emitter->id());

        EXPECT_EQ(during, 1U);
        EXPECT_EQ(id_during, 1U);
        EXPECT_TRUE(emitter->audio_sinks().empty());
        EXPECT_EQ(audio_buffers(), before);
        EXPECT_EQ(emitter->id(), 0U);
    }

    TEST_F(NexusLifetimeTest, AnEntityNobodyElseHoldsSurvivesItsOwnRemoval)
    {
        std::weak_ptr<Emitter> watched;
        bool alive_after_removal {};
        {
            auto emitter = std::make_shared<Emitter>([this, &watched, &alive_after_removal](const InfluenceContext&) {
                fabric->remove(1);
                alive_after_removal = !watched.expired();
            });
            watched = emitter;
            fabric->wire(std::move(emitter)).finalise();
        }

        fabric->commit();

        EXPECT_TRUE(alive_after_removal);
        EXPECT_TRUE(watched.expired());
    }

    TEST_F(NexusLifetimeTest, APlacementFunctionCanRemoveItsEntity)
    {
        fabric->wire(make_emitter())
            .place_from([this] {
                fabric->remove(1);
                return Nexus::PlacementControls {};
            })
            .finalise();

        fabric->commit();

        EXPECT_EQ(fired, 0);
        EXPECT_TRUE(fabric->all_ids().empty());
    }

    TEST_F(NexusLifetimeTest, ASettingMadePerEntityCanRemoveEntities)
    {
        for (int i = 0; i < 3; ++i) {
            fabric->wire(make_emitter()).finalise();
        }

        fabric->set_each<Nexus::EmitterControls>([this](uint32_t id) -> std::optional<Nexus::EmitterControls> {
            fabric->remove(id);
            return Nexus::EmitterControls { .radius = 2.0F };
        });

        EXPECT_TRUE(fabric->all_ids().empty());
    }

    // =========================================================================
    // Detach and completion
    // =========================================================================

    TEST_F(NexusLifetimeTest, ADetachCallbackCanRemoveItsOwnEntityAgain)
    {
        int detached {};
        fabric->wire(make_emitter())
            .on_detach([this, &detached] {
                ++detached;
                fabric->remove(1);
                fabric->cancel_wiring(1);
            })
            .finalise();

        fabric->remove(1);

        EXPECT_EQ(detached, 1);
        EXPECT_TRUE(fabric->all_ids().empty());
    }

    TEST_F(NexusLifetimeTest, ADetachCallbackRunByCancelCanRemoveItsEntity)
    {
        int detached {};
        fabric->wire(make_emitter())
            .on_detach([this, &detached] {
                ++detached;
                fabric->remove(1);
            })
            .finalise();

        fabric->cancel_wiring(1);

        EXPECT_EQ(detached, 1);
        EXPECT_TRUE(fabric->all_ids().empty());
    }

    TEST_F(NexusLifetimeTest, DetachCallbacksCanRemoveEachOtherDuringShutdown)
    {
        int detached {};
        for (uint32_t other : { 2U, 3U, 1U }) {
            fabric->wire(make_emitter())
                .on_detach([this, &detached, other] {
                    ++detached;
                    fabric->remove(other);
                })
                .finalise();
        }

        fabric->shutdown();

        EXPECT_EQ(detached, 3);
        EXPECT_TRUE(fabric->all_ids().empty());
    }

    TEST_F(NexusLifetimeTest, ABindThatRemovesItsEntityStillDetachesOnce)
    {
        int detached {};
        fabric->wire(make_emitter())
            .bind([this] { fabric->remove(1); }, [&detached] { ++detached; })
            .for_duration(1.0)
            .finalise();

        EXPECT_EQ(detached, 1);
        EXPECT_TRUE(fabric->all_ids().empty());
    }

    // =========================================================================
    // Routines left over in the same scheduler pass
    // =========================================================================

    TEST_F(NexusLifetimeTest, AnEntityRemovedEarlierInThePassDoesNotRun)
    {
        int later {};
        fabric->wire(make_emitter([this] { fabric->remove(2); })).every(k_frames).finalise();
        fabric->wire(std::make_shared<Emitter>([&later](const InfluenceContext&) { ++later; })).every(k_frames).finalise();

        step_frames(3);

        EXPECT_EQ(later, 0);
    }

    TEST_F(NexusLifetimeTest, AFabricDestroyedEarlierInThePassDoesNotRun)
    {
        int doomed_fired {};
        auto doomed = make_fabric();
        fabric->wire(make_emitter([&doomed] { doomed.reset(); })).every(k_frames).finalise();
        doomed->wire(std::make_shared<Emitter>([&doomed_fired](const InfluenceContext&) { ++doomed_fired; }))
            .every(k_frames)
            .finalise();

        step_frames(3);

        EXPECT_EQ(doomed_fired, 0);
        EXPECT_EQ(fired, 3);
    }

    TEST_F(NexusLifetimeTest, AChainOfADestroyedFabricDoesNotRunItsStep)
    {
        int doomed_fired {};
        auto doomed = make_fabric();
        fabric->wire(make_emitter([&doomed] { doomed.reset(); }))
            .move_to(glm::vec3(0.0F), k_chain_step_seconds)
            .every(k_frames)
            .finalise();
        doomed->wire(std::make_shared<Emitter>([&doomed_fired](const InfluenceContext&) { ++doomed_fired; }))
            .move_to(glm::vec3(0.0F), k_chain_step_seconds)
            .every(k_frames)
            .finalise();
        ASSERT_EQ(fired, 0);

        step_frames(k_chain_step_frames + 2);

        EXPECT_EQ(fired, 1);
        EXPECT_EQ(doomed, nullptr);
        EXPECT_EQ(doomed_fired, 0);
    }

    TEST_F(NexusLifetimeTest, ACountedMetroCanRemoveItsEntityWhenItCompletes)
    {
        fabric->wire(make_emitter())
            .every(k_frames)
            .times(2)
            .on_complete([this] { fabric->remove(1); })
            .finalise();

        step_frames(5);

        EXPECT_EQ(fired, 2);
        EXPECT_TRUE(fabric->all_ids().empty());
    }

    // =========================================================================
    // Expanses
    // =========================================================================

    class NexusLifetimeExpanseTest : public NexusLifetimeTest {
    protected:
        std::shared_ptr<Expanse> watch_origin()
        {
            auto expanse = std::make_shared<Expanse>(
                AABB3D::from_center(glm::vec3(0.0F), glm::vec3(1.0F)),
                [this](uint32_t id) {
                    ++entered;
                    if (on_entry) {
                        on_entry(id);
                    }
                },
                [this](uint32_t id) {
                    ++exited;
                    if (on_exit) {
                        on_exit(id);
                    }
                });
            fabric->add_expanse(expanse);
            return expanse;
        }

        std::shared_ptr<Emitter> add_inside()
        {
            auto emitter = make_emitter();
            emitter->set({ .position = glm::vec3(0.0F) });
            fabric->wire(emitter).finalise();
            return emitter;
        }

        std::function<void(uint32_t)> on_entry;
        std::function<void(uint32_t)> on_exit;
        int entered {};
        int exited {};
    };

    TEST_F(NexusLifetimeExpanseTest, RemovingAnOccupantFiresItsExitAtOnceAndOnlyOnce)
    {
        watch_origin();
        add_inside();
        fabric->commit();

        fabric->remove(1);
        EXPECT_EQ(exited, 1);

        fabric->commit();
        EXPECT_EQ(exited, 1);
    }

    TEST_F(NexusLifetimeExpanseTest, AnEntryCanRemoveTheEntityEntering)
    {
        watch_origin();
        on_entry = [this](uint32_t id) { fabric->remove(id); };
        add_inside();
        add_inside();

        fabric->commit();
        fabric->commit();

        EXPECT_EQ(entered, 2);
        EXPECT_EQ(exited, 2);
        EXPECT_TRUE(fabric->all_ids().empty());
    }

    TEST_F(NexusLifetimeExpanseTest, AnExitCanRemoveTheEntityLeaving)
    {
        watch_origin();
        on_exit = [this](uint32_t id) { fabric->remove(id); };
        add_inside();
        add_inside();
        fabric->commit();

        fabric->remove(1);

        EXPECT_EQ(exited, 1);
        EXPECT_EQ(fabric->all_ids(), (std::vector<uint32_t> { 2 }));
    }

    TEST_F(NexusLifetimeExpanseTest, ACrossingCanRemoveItsExpanse)
    {
        const auto expanse = watch_origin();
        on_entry = [this, id = expanse->id()](uint32_t) { fabric->remove_expanse(id); };
        add_inside();
        add_inside();

        fabric->commit();

        EXPECT_EQ(entered, 2);
        EXPECT_EQ(exited, 2);
        EXPECT_EQ(expanse->occupants(fabric->id()), nullptr);
    }

    TEST_F(NexusLifetimeExpanseTest, ACrossingCanShutTheFabricDown)
    {
        const auto expanse = watch_origin();
        on_entry = [this](uint32_t) { fabric->shutdown(); };
        add_inside();
        add_inside();

        fabric->commit();

        EXPECT_EQ(entered, 2);
        EXPECT_EQ(exited, 2);
        EXPECT_EQ(fired, 0);
        EXPECT_EQ(expanse->occupants(fabric->id()), nullptr);
    }

    TEST_F(NexusLifetimeExpanseTest, ShutdownFiresEveryExitWhileEntitiesAreStillRegistered)
    {
        watch_origin();
        int found {};
        on_exit = [this, &found](uint32_t id) { found += fabric->get_emitter(id) ? 1 : 0; };
        add_inside();
        add_inside();
        fabric->commit();

        fabric->shutdown();

        EXPECT_EQ(exited, 2);
        EXPECT_EQ(found, 2);
    }

    // =========================================================================
    // Shutdown
    // =========================================================================

    TEST_F(NexusLifetimeTest, AShutDownFabricTakesNothingMore)
    {
        fabric->shutdown();
        const auto emitter = make_emitter();

        fabric->wire(emitter).on(window, IO::Keys::A).finalise();
        fabric->add_expanse(std::make_shared<Expanse>(AABB3D {}));
        fabric->commit_every();
        step_frames(2);
        window->key_down(IO::Keys::A);
        fabric->commit();

        EXPECT_EQ(fired, 0);
        EXPECT_EQ(emitter->id(), 0U);
        EXPECT_TRUE(fabric->all_ids().empty());
        EXPECT_TRUE(fabric->all_expanse_ids().empty());
        EXPECT_NO_THROW(fabric->shutdown());
    }

    TEST_F(NexusLifetimeTest, AReleasedEntityCanBeWiredElsewhere)
    {
        const auto emitter = make_emitter();
        fabric->wire(emitter).finalise();
        fabric->shutdown();
        const auto other = make_fabric();

        other->wire(emitter).finalise();
        other->commit();

        EXPECT_EQ(emitter->id(), 1U);
        EXPECT_EQ(fired, 1);
    }

    class NexusLifetimeTapestryTest : public NexusLifetimeTest {
    protected:
        std::shared_ptr<Tapestry> tapestry = std::make_shared<Tapestry>(frames.scheduler, events, buffers);
    };

    TEST_F(NexusLifetimeTapestryTest, DestroyingATapestryReleasesAHeldFabric)
    {
        const auto held = tapestry->create_fabric();
        const auto emitter = make_emitter();
        emitter->sink_audio(*buffers, k_lifetime_channel);
        const size_t with_sink = audio_buffers();
        held->wire(emitter).on(window, IO::Keys::A).finalise();

        tapestry.reset();
        window->key_down(IO::Keys::A);

        EXPECT_EQ(fired, 0);
        EXPECT_TRUE(held->all_ids().empty());
        EXPECT_EQ(emitter->id(), 0U);
        EXPECT_LT(audio_buffers(), with_sink);
    }

    TEST_F(NexusLifetimeTapestryTest, AShutDownTapestryCreatesNothing)
    {
        tapestry->shutdown();

        EXPECT_EQ(tapestry->create_fabric(), nullptr);
        EXPECT_EQ(tapestry->create_fabric("late"), nullptr);
        EXPECT_EQ(tapestry->create_expanse("late", AABB3D {}), nullptr);
        EXPECT_TRUE(tapestry->all_fabrics().empty());
        EXPECT_NO_THROW(tapestry->shutdown());
    }

    TEST_F(NexusLifetimeTapestryTest, ACommitCanRemoveItsOwnFabricAndTheRestStillCommit)
    {
        auto first = tapestry->create_fabric();
        const auto second = tapestry->create_fabric();
        first->wire(make_emitter([this, &first] { tapestry->remove_fabric(first); })).finalise();
        second->wire(make_emitter()).finalise();

        tapestry->commit_all();

        EXPECT_EQ(fired, 2);
        EXPECT_EQ(tapestry->all_fabrics().size(), 1U);
    }

    TEST_F(NexusLifetimeTapestryTest, ACommitCanCreateAFabric)
    {
        const auto first = tapestry->create_fabric();
        first->wire(make_emitter([this] { static_cast<void>(tapestry->create_fabric()); })).finalise();

        tapestry->commit_all();

        EXPECT_EQ(tapestry->all_fabrics().size(), 2U);
    }

    TEST_F(NexusLifetimeTapestryTest, AScheduledCommitCanDropTheTapestry)
    {
        const auto first = tapestry->create_fabric();
        int others {};
        first->wire(make_emitter([this] { tapestry.reset(); })).finalise();
        tapestry->create_fabric()->wire(std::make_shared<Emitter>([&others](const InfluenceContext&) { ++others; })).finalise();
        tapestry->commit_every();

        step_frames(3);

        EXPECT_EQ(tapestry, nullptr);
        EXPECT_EQ(fired, 1);
        EXPECT_EQ(others, 0);
        EXPECT_TRUE(first->all_ids().empty());
    }

}
}
