#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include <stdexcept>

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/BufferProcessor.hpp"
#include "MayaFlux/Buffers/Root/RootParallelAudioBuffer.hpp"
#include "MayaFlux/Core/GlobalGraphicsInfo.hpp"
#include "MayaFlux/Core/GlobalInputConfig.hpp"
#include "MayaFlux/Core/GlobalNetworkConfig.hpp"
#include "MayaFlux/Core/ProcessingArchitecture.hpp"
#include "MayaFlux/Core/SubsystemManager.hpp"
#include "MayaFlux/Core/Subsystems/NetworkSubsystem.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Core::HookPosition;
    using Core::SubsystemManager;
    using Core::SubsystemTokens;
    using Core::SubsystemType;

    SubsystemTokens audio_tokens()
    {
        return {
            .Buffer = Buffers::ProcessingToken::AUDIO_BACKEND,
            .Node = Nodes::ProcessingToken::AUDIO_RATE,
            .Task = Vruta::ProcessingToken::SAMPLE_ACCURATE
        };
    }

    SubsystemTokens visual_tokens()
    {
        return {
            .Buffer = Buffers::ProcessingToken::GRAPHICS_BACKEND,
            .Node = Nodes::ProcessingToken::VISUAL_RATE,
            .Task = Vruta::ProcessingToken::FRAME_ACCURATE
        };
    }

    struct SubsystemCounters {
        int initialize { 0 };
        int register_callbacks { 0 };
        int start { 0 };
        int stop { 0 };
        int pause { 0 };
        int resume { 0 };
        int wait_until_running { 0 };
        int shutdown { 0 };
        Core::SubsystemProcessingHandle* handle { nullptr };
    };

    class FakeSubsystem : public Core::ISubsystem {
    public:
        FakeSubsystem(SubsystemType type, SubsystemTokens tokens,
            std::shared_ptr<SubsystemCounters> counters, bool becomes_ready = true)
            : m_type(type)
            , m_tokens(tokens)
            , m_counters(std::move(counters))
            , m_becomes_ready(becomes_ready)
        {
        }

        void register_callbacks() override { ++m_counters->register_callbacks; }

        void initialize(Core::SubsystemProcessingHandle& handle) override
        {
            ++m_counters->initialize;
            m_counters->handle = &handle;
            m_ready = m_becomes_ready;
        }

        void start() override
        {
            ++m_counters->start;
            m_running = true;
        }

        void stop() override
        {
            ++m_counters->stop;
            m_running = false;
        }

        void pause() override
        {
            ++m_counters->pause;
            m_running = false;
        }

        void resume() override
        {
            ++m_counters->resume;
            m_running = true;
        }

        void wait_until_running() override { ++m_counters->wait_until_running; }

        void shutdown() override
        {
            ++m_counters->shutdown;
            m_ready = false;
            m_running = false;
        }

        [[nodiscard]] SubsystemTokens get_tokens() const override { return m_tokens; }
        [[nodiscard]] bool is_ready() const override { return m_ready; }
        [[nodiscard]] bool is_running() const override { return m_running; }
        [[nodiscard]] SubsystemType get_type() const override { return m_type; }
        Core::SubsystemProcessingHandle* get_processing_context_handle() override { return m_counters->handle; }

    private:
        SubsystemType m_type;
        SubsystemTokens m_tokens;
        std::shared_ptr<SubsystemCounters> m_counters;
        bool m_becomes_ready;
        bool m_ready { false };
        bool m_running { false };
    };

    /**
     * @brief Owns a SubsystemManager together with the managers it distributes.
     */
    class ManagerRig {
    public:
        ManagerRig()
            : nodes(std::make_shared<Nodes::NodeGraphManager>())
            , buffers(std::make_shared<Buffers::BufferManager>())
            , scheduler(std::make_shared<Vruta::TaskScheduler>(48000))
            , manager(nodes, buffers, scheduler)
        {
        }

        ManagerRig(const ManagerRig&) = delete;
        ManagerRig& operator=(const ManagerRig&) = delete;
        ManagerRig(ManagerRig&&) = delete;
        ManagerRig& operator=(ManagerRig&&) = delete;

        ~ManagerRig() { manager.shutdown(); }

        std::shared_ptr<SubsystemCounters> add(SubsystemType type, SubsystemTokens tokens, bool becomes_ready = true)
        {
            auto counters = std::make_shared<SubsystemCounters>();
            manager.add_subsystem(type,
                std::make_shared<FakeSubsystem>(type, tokens, counters, becomes_ready));
            return counters;
        }

        std::shared_ptr<Nodes::NodeGraphManager> nodes;
        std::shared_ptr<Buffers::BufferManager> buffers;
        std::shared_ptr<Vruta::TaskScheduler> scheduler;
        SubsystemManager manager;
    };

    // ------------------------------------------------------------------
    // Registration
    // ------------------------------------------------------------------

    TEST(SubsystemManagerTest, NewManagerHoldsNoSubsystems)
    {
        ManagerRig rig;

        EXPECT_FALSE(rig.manager.has_subsystem(SubsystemType::AUDIO));
        EXPECT_FALSE(rig.manager.has_subsystem(SubsystemType::GRAPHICS));
        EXPECT_EQ(rig.manager.get_subsystem(SubsystemType::AUDIO), nullptr);
        EXPECT_EQ(rig.manager.get_audio_subsystem(), nullptr);
        EXPECT_EQ(rig.manager.get_graphics_subsystem(), nullptr);
        EXPECT_EQ(rig.manager.get_input_subsystem(), nullptr);
        EXPECT_EQ(rig.manager.get_network_subsystem(), nullptr);
        EXPECT_TRUE(rig.manager.query_subsystem_status().empty());
    }

    TEST(SubsystemManagerTest, AddSubsystemInitializesAndRegistersCallbacksOnce)
    {
        ManagerRig rig;

        auto counters = rig.add(SubsystemType::CUSTOM, audio_tokens());

        EXPECT_EQ(counters->initialize, 1);
        EXPECT_EQ(counters->register_callbacks, 1);
        EXPECT_EQ(counters->start, 0);
        EXPECT_TRUE(rig.manager.has_subsystem(SubsystemType::CUSTOM));
        EXPECT_NE(rig.manager.get_subsystem(SubsystemType::CUSTOM), nullptr);
    }

    TEST(SubsystemManagerTest, AddSubsystemHandsItAHandleCarryingItsOwnTokens)
    {
        ManagerRig rig;

        auto audio = rig.add(SubsystemType::AUDIO, audio_tokens());
        auto visual = rig.add(SubsystemType::GRAPHICS, visual_tokens());

        ASSERT_NE(audio->handle, nullptr);
        ASSERT_NE(visual->handle, nullptr);
        EXPECT_NE(audio->handle, visual->handle);
        EXPECT_EQ(audio->handle->get_tokens().Buffer, Buffers::ProcessingToken::AUDIO_BACKEND);
        EXPECT_EQ(audio->handle->get_tokens().Node, Nodes::ProcessingToken::AUDIO_RATE);
        EXPECT_EQ(audio->handle->get_tokens().Task, Vruta::ProcessingToken::SAMPLE_ACCURATE);
        EXPECT_EQ(visual->handle->get_tokens().Buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);
        EXPECT_EQ(rig.manager.get_validated_handle(SubsystemType::AUDIO), audio->handle);
        EXPECT_EQ(rig.manager.get_validated_handle(SubsystemType::GRAPHICS), visual->handle);
    }

    TEST(SubsystemManagerTest, AddingTheSameTypeAgainReplacesTheRegisteredSubsystem)
    {
        ManagerRig rig;

        rig.add(SubsystemType::CUSTOM, audio_tokens());
        auto first = rig.manager.get_subsystem(SubsystemType::CUSTOM);
        auto second_counters = rig.add(SubsystemType::CUSTOM, visual_tokens());

        auto current = rig.manager.get_subsystem(SubsystemType::CUSTOM);
        EXPECT_NE(current, first);
        EXPECT_EQ(current->get_tokens().Buffer, Buffers::ProcessingToken::GRAPHICS_BACKEND);
        EXPECT_EQ(rig.manager.get_validated_handle(SubsystemType::CUSTOM), second_counters->handle);
        EXPECT_EQ(rig.manager.query_subsystem_status().size(), 1U);
    }

    TEST(SubsystemManagerTest, GetValidatedHandleIsNullForAnUnregisteredType)
    {
        ManagerRig rig;

        EXPECT_EQ(rig.manager.get_validated_handle(SubsystemType::GRAPHICS), nullptr);
    }

    TEST(SubsystemManagerTest, CreatingGraphicsWithoutAWindowManagerIsRefused)
    {
        ManagerRig rig;
        Core::GlobalGraphicsConfig config;

        EXPECT_THROW(rig.manager.create_graphics_subsystem(config), std::runtime_error);
        EXPECT_FALSE(rig.manager.has_subsystem(SubsystemType::GRAPHICS));
    }

    TEST(SubsystemManagerTest, CreatingInputWithoutAnInputManagerIsRefused)
    {
        ManagerRig rig;
        Core::GlobalInputConfig config;

        EXPECT_THROW(rig.manager.create_input_subsystem(config), std::runtime_error);
        EXPECT_FALSE(rig.manager.has_subsystem(SubsystemType::INPUT));
    }

    TEST(SubsystemManagerTest, CreateNetworkSubsystemRegistersItUnderTheNetworkType)
    {
        ManagerRig rig;

        Core::GlobalNetworkConfig config;

        rig.manager.create_network_subsystem(config);

        EXPECT_TRUE(rig.manager.has_subsystem(SubsystemType::NETWORK));
        auto network = rig.manager.get_network_subsystem();
        ASSERT_NE(network, nullptr);
        EXPECT_TRUE(network->is_ready());
        EXPECT_FALSE(network->is_running());
        EXPECT_EQ(rig.manager.get_audio_subsystem(), nullptr);
    }

    // ------------------------------------------------------------------
    // Lifecycle
    // ------------------------------------------------------------------

    TEST(SubsystemManagerTest, StartAllStartsReadySubsystemsAndWaitsForThem)
    {
        ManagerRig rig;
        auto audio = rig.add(SubsystemType::AUDIO, audio_tokens());
        auto visual = rig.add(SubsystemType::GRAPHICS, visual_tokens());

        rig.manager.start_all_subsystems();

        EXPECT_EQ(audio->start, 1);
        EXPECT_EQ(visual->start, 1);
        EXPECT_EQ(audio->wait_until_running, 1);
        EXPECT_EQ(visual->wait_until_running, 1);
    }

    TEST(SubsystemManagerTest, StartAllSkipsSubsystemsThatNeverBecameReady)
    {
        ManagerRig rig;
        auto ready = rig.add(SubsystemType::AUDIO, audio_tokens());
        auto unready = rig.add(SubsystemType::GRAPHICS, visual_tokens(), false);

        rig.manager.start_all_subsystems();

        EXPECT_EQ(ready->start, 1);
        EXPECT_EQ(unready->start, 0);
        EXPECT_EQ(unready->wait_until_running, 0);
    }

    TEST(SubsystemManagerTest, StartAllWithNothingRegisteredIsHarmless)
    {
        ManagerRig rig;

        EXPECT_NO_THROW(rig.manager.start_all_subsystems());
        EXPECT_NO_THROW(rig.manager.pause_all_subsystems());
        EXPECT_NO_THROW(rig.manager.resume_all_subsystems());
        EXPECT_NO_THROW(rig.manager.stop());
        EXPECT_NO_THROW(rig.manager.shutdown());
        EXPECT_TRUE(rig.manager.query_subsystem_status().empty());
    }

    TEST(SubsystemManagerTest, PauseAllPausesOnlyRunningSubsystems)
    {
        ManagerRig rig;
        auto running = rig.add(SubsystemType::AUDIO, audio_tokens());
        auto idle = rig.add(SubsystemType::GRAPHICS, visual_tokens());
        rig.manager.get_subsystem(SubsystemType::AUDIO)->start();

        rig.manager.pause_all_subsystems();

        EXPECT_EQ(running->pause, 1);
        EXPECT_EQ(idle->pause, 0);
    }

    TEST(SubsystemManagerTest, ResumeAllResumesEveryReadySubsystem)
    {
        ManagerRig rig;
        auto ready = rig.add(SubsystemType::AUDIO, audio_tokens());
        auto unready = rig.add(SubsystemType::GRAPHICS, visual_tokens(), false);

        rig.manager.resume_all_subsystems();

        EXPECT_EQ(ready->resume, 1);
        EXPECT_EQ(unready->resume, 0);
    }

    TEST(SubsystemManagerTest, StopStopsOnlyRunningSubsystems)
    {
        ManagerRig rig;
        auto running = rig.add(SubsystemType::AUDIO, audio_tokens());
        auto idle = rig.add(SubsystemType::GRAPHICS, visual_tokens());
        rig.manager.start_all_subsystems();
        rig.manager.get_subsystem(SubsystemType::GRAPHICS)->stop();

        rig.manager.stop();

        EXPECT_EQ(running->stop, 1);
        EXPECT_EQ(idle->stop, 1);
        EXPECT_FALSE(rig.manager.get_subsystem(SubsystemType::AUDIO)->is_running());
    }

    TEST(SubsystemManagerTest, StopOfAnIdleManagerCallsNothing)
    {
        ManagerRig rig;
        auto idle = rig.add(SubsystemType::AUDIO, audio_tokens());

        rig.manager.stop();

        EXPECT_EQ(idle->stop, 0);
    }

    TEST(SubsystemManagerTest, StatusReportsReadyAndRunningPerType)
    {
        ManagerRig rig;
        rig.add(SubsystemType::AUDIO, audio_tokens());
        rig.add(SubsystemType::GRAPHICS, visual_tokens(), false);
        rig.manager.get_subsystem(SubsystemType::AUDIO)->start();

        auto status = rig.manager.query_subsystem_status();

        ASSERT_EQ(status.size(), 2U);
        EXPECT_EQ(status.at(SubsystemType::AUDIO), std::make_pair(true, true));
        EXPECT_EQ(status.at(SubsystemType::GRAPHICS), std::make_pair(false, false));
    }

    TEST(SubsystemManagerTest, RemoveSubsystemShutsItDownAndForgetsIt)
    {
        ManagerRig rig;
        auto counters = rig.add(SubsystemType::AUDIO, audio_tokens());
        rig.add(SubsystemType::GRAPHICS, visual_tokens());

        rig.manager.remove_subsystem(SubsystemType::AUDIO);

        EXPECT_EQ(counters->shutdown, 1);
        EXPECT_FALSE(rig.manager.has_subsystem(SubsystemType::AUDIO));
        EXPECT_EQ(rig.manager.get_validated_handle(SubsystemType::AUDIO), nullptr);
        EXPECT_TRUE(rig.manager.has_subsystem(SubsystemType::GRAPHICS));
    }

    TEST(SubsystemManagerTest, RemovingAnAbsentSubsystemChangesNothing)
    {
        ManagerRig rig;
        auto counters = rig.add(SubsystemType::AUDIO, audio_tokens());

        EXPECT_NO_THROW(rig.manager.remove_subsystem(SubsystemType::GRAPHICS));

        EXPECT_TRUE(rig.manager.has_subsystem(SubsystemType::AUDIO));
        EXPECT_EQ(counters->shutdown, 0);
    }

    TEST(SubsystemManagerTest, RemoveSubsystemDropsItsCrossAccessPermissions)
    {
        ManagerRig rig;
        rig.add(SubsystemType::AUDIO, audio_tokens());
        rig.add(SubsystemType::GRAPHICS, visual_tokens());
        rig.manager.allow_cross_access(SubsystemType::GRAPHICS, SubsystemType::AUDIO);
        ASSERT_TRUE(rig.manager.read_cross_subsystem_buffer(SubsystemType::GRAPHICS, SubsystemType::AUDIO, 0).has_value());

        rig.manager.remove_subsystem(SubsystemType::GRAPHICS);
        rig.add(SubsystemType::GRAPHICS, visual_tokens());

        EXPECT_FALSE(rig.manager.read_cross_subsystem_buffer(SubsystemType::GRAPHICS, SubsystemType::AUDIO, 0).has_value());
    }

    TEST(SubsystemManagerTest, ShutdownShutsDownReadySubsystemsAndEmptiesTheManager)
    {
        ManagerRig rig;
        auto ready = rig.add(SubsystemType::AUDIO, audio_tokens());
        auto unready = rig.add(SubsystemType::GRAPHICS, visual_tokens(), false);
        rig.manager.start_all_subsystems();

        rig.manager.shutdown();

        EXPECT_EQ(ready->shutdown, 1);
        EXPECT_EQ(unready->shutdown, 0);
        EXPECT_FALSE(rig.manager.has_subsystem(SubsystemType::AUDIO));
        EXPECT_FALSE(rig.manager.has_subsystem(SubsystemType::GRAPHICS));
        EXPECT_TRUE(rig.manager.query_subsystem_status().empty());
    }

    TEST(SubsystemManagerTest, ShutdownTwiceShutsEachSubsystemDownOnce)
    {
        ManagerRig rig;
        auto counters = rig.add(SubsystemType::AUDIO, audio_tokens());

        rig.manager.shutdown();
        EXPECT_NO_THROW(rig.manager.shutdown());

        EXPECT_EQ(counters->shutdown, 1);
    }

    // ------------------------------------------------------------------
    // Process hooks
    // ------------------------------------------------------------------

    TEST(SubsystemManagerTest, PostProcessIsTheDefaultHookPosition)
    {
        ManagerRig rig;
        auto counters = rig.add(SubsystemType::AUDIO, audio_tokens());

        rig.manager.register_process_hook(SubsystemType::AUDIO, "tap", [](unsigned int) { });

        EXPECT_TRUE(counters->handle->post_process_hooks.contains("tap"));
        EXPECT_FALSE(counters->handle->pre_process_hooks.contains("tap"));
        EXPECT_TRUE(rig.manager.has_process_hook(SubsystemType::AUDIO, "tap"));
    }

    TEST(SubsystemManagerTest, PreProcessHooksLandInThePreCollection)
    {
        ManagerRig rig;
        auto counters = rig.add(SubsystemType::AUDIO, audio_tokens());

        rig.manager.register_process_hook(SubsystemType::AUDIO, "gate", [](unsigned int) { }, HookPosition::PRE_PROCESS);

        EXPECT_TRUE(counters->handle->pre_process_hooks.contains("gate"));
        EXPECT_FALSE(counters->handle->post_process_hooks.contains("gate"));
        EXPECT_TRUE(rig.manager.has_process_hook(SubsystemType::AUDIO, "gate"));
    }

    TEST(SubsystemManagerTest, RegisteredHooksReceiveTheFrameCountTheHandleInvokesThemWith)
    {
        ManagerRig rig;
        auto counters = rig.add(SubsystemType::AUDIO, audio_tokens());
        std::vector<unsigned int> seen;

        rig.manager.register_process_hook(SubsystemType::AUDIO, "log",
            [&seen](unsigned int frames) { seen.push_back(frames); });
        counters->handle->post_process_hooks.at("log")(256);

        EXPECT_EQ(seen, std::vector<unsigned int> { 256 });
    }

    TEST(SubsystemManagerTest, RegisteringTheSameNameReplacesTheHook)
    {
        ManagerRig rig;
        auto counters = rig.add(SubsystemType::AUDIO, audio_tokens());
        int first = 0;
        int second = 0;

        rig.manager.register_process_hook(SubsystemType::AUDIO, "tap", [&first](unsigned int) { ++first; });
        rig.manager.register_process_hook(SubsystemType::AUDIO, "tap", [&second](unsigned int) { ++second; });
        counters->handle->post_process_hooks.at("tap")(1);

        EXPECT_EQ(counters->handle->post_process_hooks.size(), 1U);
        EXPECT_EQ(first, 0);
        EXPECT_EQ(second, 1);
    }

    TEST(SubsystemManagerTest, UnregisterRemovesFromEitherPosition)
    {
        ManagerRig rig;
        rig.add(SubsystemType::AUDIO, audio_tokens());
        rig.manager.register_process_hook(SubsystemType::AUDIO, "pre", [](unsigned int) { }, HookPosition::PRE_PROCESS);
        rig.manager.register_process_hook(SubsystemType::AUDIO, "post", [](unsigned int) { });

        rig.manager.unregister_process_hook(SubsystemType::AUDIO, "pre");
        rig.manager.unregister_process_hook(SubsystemType::AUDIO, "post");

        EXPECT_FALSE(rig.manager.has_process_hook(SubsystemType::AUDIO, "pre"));
        EXPECT_FALSE(rig.manager.has_process_hook(SubsystemType::AUDIO, "post"));
    }

    TEST(SubsystemManagerTest, UnregisteringAnUnknownHookChangesNothing)
    {
        ManagerRig rig;
        rig.add(SubsystemType::AUDIO, audio_tokens());
        rig.manager.register_process_hook(SubsystemType::AUDIO, "keep", [](unsigned int) { });

        EXPECT_NO_THROW(rig.manager.unregister_process_hook(SubsystemType::AUDIO, "missing"));

        EXPECT_TRUE(rig.manager.has_process_hook(SubsystemType::AUDIO, "keep"));
    }

    TEST(SubsystemManagerTest, EmptyHookIsRejected)
    {
        ManagerRig rig;
        rig.add(SubsystemType::AUDIO, audio_tokens());

        rig.manager.register_process_hook(SubsystemType::AUDIO, "empty", Core::ProcessHook {});

        EXPECT_FALSE(rig.manager.has_process_hook(SubsystemType::AUDIO, "empty"));
    }

    TEST(SubsystemManagerTest, HooksForAnUnregisteredSubsystemAreIgnored)
    {
        ManagerRig rig;

        EXPECT_NO_THROW(rig.manager.register_process_hook(SubsystemType::GRAPHICS, "tap", [](unsigned int) { }));
        EXPECT_NO_THROW(rig.manager.unregister_process_hook(SubsystemType::GRAPHICS, "tap"));
        EXPECT_FALSE(rig.manager.has_process_hook(SubsystemType::GRAPHICS, "tap"));
    }

    TEST(SubsystemManagerTest, HooksAreScopedToTheirSubsystem)
    {
        ManagerRig rig;
        rig.add(SubsystemType::AUDIO, audio_tokens());
        rig.add(SubsystemType::GRAPHICS, visual_tokens());

        rig.manager.register_process_hook(SubsystemType::AUDIO, "tap", [](unsigned int) { });

        EXPECT_TRUE(rig.manager.has_process_hook(SubsystemType::AUDIO, "tap"));
        EXPECT_FALSE(rig.manager.has_process_hook(SubsystemType::GRAPHICS, "tap"));
    }

    // ------------------------------------------------------------------
    // Cross subsystem access
    // ------------------------------------------------------------------

    TEST(SubsystemManagerTest, CrossReadIsDeniedUntilPermissionIsGranted)
    {
        ManagerRig rig;
        rig.add(SubsystemType::AUDIO, audio_tokens());
        rig.add(SubsystemType::GRAPHICS, visual_tokens());

        EXPECT_FALSE(rig.manager.read_cross_subsystem_buffer(SubsystemType::GRAPHICS, SubsystemType::AUDIO, 0).has_value());

        rig.manager.allow_cross_access(SubsystemType::GRAPHICS, SubsystemType::AUDIO);

        EXPECT_TRUE(rig.manager.read_cross_subsystem_buffer(SubsystemType::GRAPHICS, SubsystemType::AUDIO, 0).has_value());
    }

    TEST(SubsystemManagerTest, CrossReadReturnsTheTargetsBufferForTheRequestedChannel)
    {
        ManagerRig rig;
        rig.add(SubsystemType::AUDIO, audio_tokens());
        rig.add(SubsystemType::GRAPHICS, visual_tokens());
        rig.manager.allow_cross_access(SubsystemType::GRAPHICS, SubsystemType::AUDIO);

        auto data = rig.manager.read_cross_subsystem_buffer(SubsystemType::GRAPHICS, SubsystemType::AUDIO, 0);

        ASSERT_TRUE(data.has_value());
        EXPECT_EQ(data->size(), rig.buffers->get_buffer_size(Buffers::ProcessingToken::AUDIO_BACKEND));
        EXPECT_EQ(data->data(), rig.buffers->get_buffer_data(Buffers::ProcessingToken::AUDIO_BACKEND, 0).data());
    }

    TEST(SubsystemManagerTest, CrossAccessIsDirectional)
    {
        ManagerRig rig;
        rig.add(SubsystemType::AUDIO, audio_tokens());
        rig.add(SubsystemType::GRAPHICS, visual_tokens());
        rig.manager.allow_cross_access(SubsystemType::GRAPHICS, SubsystemType::AUDIO);

        EXPECT_FALSE(rig.manager.read_cross_subsystem_buffer(SubsystemType::AUDIO, SubsystemType::GRAPHICS, 0).has_value());
    }

    TEST(SubsystemManagerTest, CrossReadFromAnUnregisteredRequesterIsDenied)
    {
        ManagerRig rig;
        rig.add(SubsystemType::AUDIO, audio_tokens());
        rig.manager.allow_cross_access(SubsystemType::GRAPHICS, SubsystemType::AUDIO);

        EXPECT_FALSE(rig.manager.read_cross_subsystem_buffer(SubsystemType::GRAPHICS, SubsystemType::AUDIO, 0).has_value());
    }

    TEST(SubsystemManagerTest, CrossReadOfAnUnregisteredTargetIsDeniedAndRegistersNothing)
    {
        ManagerRig rig;
        rig.add(SubsystemType::GRAPHICS, visual_tokens());
        rig.manager.allow_cross_access(SubsystemType::GRAPHICS, SubsystemType::AUDIO);

        EXPECT_FALSE(rig.manager.read_cross_subsystem_buffer(SubsystemType::GRAPHICS, SubsystemType::AUDIO, 0).has_value());

        EXPECT_FALSE(rig.manager.has_subsystem(SubsystemType::AUDIO));
        EXPECT_EQ(rig.manager.query_subsystem_status().size(), 1U);
    }

    // ------------------------------------------------------------------
    // Combined tokens
    // ------------------------------------------------------------------

    TEST(SubsystemManagerTest, CombinedTokenOperationRunsOnceWithAHandleForThePrimaryTokens)
    {
        ManagerRig rig;
        int runs = 0;
        SubsystemTokens seen {};

        rig.manager.execute_with_combined_tokens(audio_tokens(), visual_tokens(),
            [&](Core::SubsystemProcessingHandle& handle) {
                ++runs;
                seen = handle.get_tokens();
            });

        EXPECT_EQ(runs, 1);
        EXPECT_EQ(seen.Buffer, Buffers::ProcessingToken::AUDIO_BACKEND);
        EXPECT_EQ(seen.Node, Nodes::ProcessingToken::AUDIO_RATE);
        EXPECT_EQ(seen.Task, Vruta::ProcessingToken::SAMPLE_ACCURATE);
    }

    TEST(BufferProcessingHandleTest, ForTokenScopesAHandleToAnotherTokenOnTheSameManager)
    {
        auto manager = std::make_shared<Buffers::BufferManager>(2, 0, 48000, 512);
        Core::BufferProcessingHandle backend(manager, Buffers::ProcessingToken::AUDIO_BACKEND);
        const auto parallel = backend.for_token(Buffers::ProcessingToken::AUDIO_PARALLEL);

        EXPECT_EQ(backend.channel_count(), 2U);
        EXPECT_EQ(parallel.channel_count(), 2U);
        EXPECT_EQ(parallel.channel_count(), manager->get_num_channels(Buffers::ProcessingToken::AUDIO_PARALLEL));

        auto child = std::make_shared<Buffers::AudioBuffer>(0, 512);
        child->resize(512);
        std::ranges::fill(child->get_data(), 0.5);
        manager->add_buffer(child, Buffers::ProcessingToken::AUDIO_PARALLEL, 0);

        EXPECT_EQ(parallel.channel_count(), 2U);
        EXPECT_EQ(backend.channel_count(), 2U);
    }

    TEST(BufferProcessingHandleTest, AParallelHandleProcessesAndReadsOnlyItsOwnToken)
    {
        auto manager = std::make_shared<Buffers::BufferManager>(2, 0, 48000, 512);
        Core::BufferProcessingHandle backend(manager, Buffers::ProcessingToken::AUDIO_BACKEND);
        auto parallel = backend.for_token(Buffers::ProcessingToken::AUDIO_PARALLEL);

        auto child = std::make_shared<Buffers::AudioBuffer>(0, 512);
        child->resize(512);
        std::ranges::fill(child->get_data(), 0.5);
        manager->add_buffer(child, Buffers::ProcessingToken::AUDIO_PARALLEL, 0);

        parallel.process(512);

        EXPECT_DOUBLE_EQ(parallel.read_channel_data(0).front(), 0.5);
        EXPECT_DOUBLE_EQ(backend.read_channel_data(0).front(), 0.0);
    }

    /**
     * @brief Fills its buffer, on each run, with values that encode the absolute sample positions of that run's block.
     */
    class PositionProcessor final : public Buffers::BufferProcessor {
    public:
        explicit PositionProcessor(double sign)
            : m_sign(sign)
        {
        }

        static double encode(uint64_t position, double sign) { return sign * static_cast<double>(position + 1) * 1e-6; }

        void processing_function(const std::shared_ptr<Buffers::Buffer>& buffer) override
        {
            if (auto audio = std::dynamic_pointer_cast<Buffers::AudioBuffer>(buffer)) {
                auto& data = audio->get_data();
                for (size_t i = 0; i < data.size(); ++i) {
                    data[i] = encode(m_runs * data.size() + i, m_sign);
                }
                ++m_runs;
            }
        }

    private:
        double m_sign;
        uint64_t m_runs { 0 };
    };

    struct ParallelRig {
        explicit ParallelRig(uint32_t lead = 0)
            : manager(std::make_shared<Buffers::BufferManager>(2, 0, 48000, 512, 60))
            , backend(manager, Buffers::ProcessingToken::AUDIO_BACKEND)
            , parallel(backend.for_token(Buffers::ProcessingToken::AUDIO_PARALLEL))
        {
            manager->set_parallel_lead_blocks(lead);
        }

        void add_positions()
        {
            for (uint32_t channel = 0; channel < 2; ++channel) {
                auto child = std::make_shared<Buffers::AudioBuffer>(channel, 512);
                child->resize(512);
                manager->add_buffer(child, Buffers::ProcessingToken::AUDIO_PARALLEL, channel);
                manager->add_processor(std::make_shared<PositionProcessor>(channel == 0 ? 1.0 : -1.0),
                    child, Buffers::ProcessingToken::AUDIO_PARALLEL);
            }
        }

        uint32_t produce()
        {
            const uint32_t most = parallel.parallel_lead_blocks();
            uint32_t made = 0;
            for (; made < most && parallel.parallel_wants_block(); ++made) {
                parallel.process(512);
            }
            return made;
        }

        [[nodiscard]] std::shared_ptr<Buffers::RootParallelAudioBuffer> root(uint32_t channel) const
        {
            return std::dynamic_pointer_cast<Buffers::RootParallelAudioBuffer>(
                manager->get_root_audio_buffer(Buffers::ProcessingToken::AUDIO_PARALLEL, channel));
        }

        std::shared_ptr<Buffers::BufferManager> manager;
        Core::BufferProcessingHandle backend;
        Core::BufferProcessingHandle parallel;
    };

    TEST(BufferProcessingHandleTest, ReadChannelBlockReadsEachParallelBlockOnceAndSilenceWhereNoneLanded)
    {
        ParallelRig rig;

        auto child = std::make_shared<Buffers::AudioBuffer>(0, 512);
        child->resize(512);
        std::ranges::fill(child->get_data(), 0.5);
        rig.manager->add_buffer(child, Buffers::ProcessingToken::AUDIO_PARALLEL, 0);

        EXPECT_DOUBLE_EQ(rig.parallel.read_channel_block(0).front(), 0.0);

        rig.parallel.process(512);
        EXPECT_DOUBLE_EQ(rig.parallel.read_channel_block(0).front(), 0.5);

        std::ranges::fill(child->get_data(), 0.9);
        EXPECT_DOUBLE_EQ(rig.parallel.read_channel_block(0).front(), 0.0);

        rig.parallel.process(512);
        EXPECT_DOUBLE_EQ(rig.parallel.read_channel_block(0).front(), 0.9);
    }

    TEST(BufferProcessingHandleTest, TheParallelQueriesAreFalseOnAnyOtherToken)
    {
        ParallelRig rig;

        EXPECT_FALSE(rig.backend.parallel_wants_block());
        EXPECT_FALSE(rig.backend.parallel_has_landed(0, 2));
        EXPECT_FALSE(rig.parallel.parallel_has_landed(0, 0));
        EXPECT_EQ(rig.backend.read_channel_block_at(0, 4096, 512).data(), rig.backend.read_channel_data(0).data());
    }

    TEST(BufferProcessingHandleTest, ProductionWithNoReaderStopsExactlyAtTheLeadAndDropsNothing)
    {
        ParallelRig rig(5);

        uint32_t made = 0;
        while (made < 1000 && rig.parallel.parallel_wants_block()) {
            rig.parallel.process(512);
            ++made;
        }

        EXPECT_EQ(made, 5U);
        for (uint32_t channel = 0; channel < 2; ++channel) {
            EXPECT_EQ(rig.root(channel)->landed_end(), 5U * 512);
            EXPECT_EQ(rig.root(channel)->dropped_blocks(), 0U);
        }
        EXPECT_EQ(rig.produce(), 0U);
    }

    TEST(BufferProcessingHandleTest, TheLeadHasLandedOnlyWhenEveryChannelHasAllOfIt)
    {
        ParallelRig rig(3);

        rig.parallel.process(512);
        rig.parallel.process(512);
        EXPECT_FALSE(rig.parallel.parallel_has_landed(0, 2));

        rig.parallel.process_channel(0, 512);
        EXPECT_FALSE(rig.parallel.parallel_has_landed(0, 2));
        EXPECT_TRUE(rig.parallel.parallel_has_landed(0, 1));

        rig.parallel.process_channel(1, 512);
        EXPECT_TRUE(rig.parallel.parallel_has_landed(0, 2));
        EXPECT_FALSE(rig.parallel.parallel_has_landed(512, 2));
    }

    TEST(BufferProcessingHandleTest, AChannelAddedLaterHoldsTheGateUntilItHasTheLeadToo)
    {
        ParallelRig rig(2);
        ASSERT_EQ(rig.produce(), 2U);
        ASSERT_TRUE(rig.parallel.parallel_has_landed(0, 2));

        rig.manager->ensure_channels(Buffers::ProcessingToken::AUDIO_PARALLEL, 3);

        EXPECT_FALSE(rig.parallel.parallel_has_landed(0, 3));
        EXPECT_TRUE(rig.parallel.parallel_wants_block());
    }

    TEST(BufferProcessingHandleTest, ReadingOneChannelIsEnoughToAskForTheNextBlock)
    {
        ParallelRig rig(4);
        ASSERT_EQ(rig.produce(), 4U);
        ASSERT_FALSE(rig.parallel.parallel_wants_block());

        (void)rig.parallel.read_channel_block_at(0, 0, 512);

        EXPECT_TRUE(rig.parallel.parallel_wants_block());
        EXPECT_EQ(rig.produce(), 1U);
        EXPECT_FALSE(rig.parallel.parallel_wants_block());
        EXPECT_EQ(rig.root(1)->dropped_blocks(), 0U);
    }

    TEST(BufferProcessingHandleTest, AlwaysProducingToTheLeadHearsEverySampleAtItsPositionOnEveryChannel)
    {
        ParallelRig rig;
        rig.add_positions();
        constexpr uint32_t frames = 441;

        uint64_t position = 0;
        bool open = false;
        for (int callback = 0; callback < 300; ++callback) {
            (void)rig.produce();
            if (!open) {
                open = rig.parallel.parallel_has_landed(position, 2);
                ASSERT_TRUE(open) << "callback " << callback;
            }
            for (uint32_t channel = 0; channel < 2; ++channel) {
                const double sign = channel == 0 ? 1.0 : -1.0;
                const auto heard = rig.parallel.read_channel_block_at(channel, position, frames);
                ASSERT_EQ(heard.size(), frames);
                for (uint32_t i = 0; i < frames; ++i) {
                    ASSERT_EQ(heard[i], PositionProcessor::encode(position + i, sign))
                        << "channel " << channel << " position " << (position + i);
                }
            }
            position += frames;
        }

        for (uint32_t channel = 0; channel < 2; ++channel) {
            EXPECT_EQ(rig.root(channel)->late_reads(), 0U);
            EXPECT_EQ(rig.root(channel)->dropped_blocks(), 0U);
            EXPECT_EQ(rig.root(channel)->skipped_blocks(), 0U);
        }
    }

    TEST(BufferProcessingHandleTest, AStarvedProducerIsSilentThenOnTimeWithinOneCallbackAndNeverRepeats)
    {
        ParallelRig rig(4);
        rig.add_positions();
        constexpr uint32_t frames = 441;
        constexpr int starve_from = 50;
        constexpr int starve_to = 62;

        uint64_t position = 0;
        double last = 0.0;
        bool silence_seen = false;
        for (int callback = 0; callback < 200; ++callback) {
            if (callback < starve_from || callback >= starve_to) {
                (void)rig.produce();
            }
            if (callback == 0) {
                ASSERT_TRUE(rig.parallel.parallel_has_landed(0, 2));
            }

            const auto heard = rig.parallel.read_channel_block_at(0, position, frames);
            bool silent = false;
            for (uint32_t i = 0; i < frames; ++i) {
                if (heard[i] == 0.0) {
                    silent = true;
                    continue;
                }
                ASSERT_GT(heard[i], last) << "callback " << callback << " repeats or reorders at frame " << i;
                last = heard[i];
                if (callback < starve_from) {
                    ASSERT_EQ(heard[i], PositionProcessor::encode(position + i, 1.0)) << "callback " << callback;
                }
            }
            (void)rig.parallel.read_channel_block_at(1, position, frames);

            if (callback < starve_from || callback > starve_to) {
                ASSERT_FALSE(silent) << "callback " << callback;
            }
            silence_seen = silence_seen || silent;
            position += frames;
        }

        EXPECT_TRUE(silence_seen);
        EXPECT_GT(rig.root(0)->skipped_blocks(), 0U);
        EXPECT_GT(rig.root(0)->late_reads(), 0U);
    }

    TEST(BufferProcessingHandleTest, ReadChannelBlockOnTheBackendIsTheRootsOwnData)
    {
        auto manager = std::make_shared<Buffers::BufferManager>(2, 0, 48000, 512);
        Core::BufferProcessingHandle backend(manager, Buffers::ProcessingToken::AUDIO_BACKEND);

        EXPECT_EQ(backend.read_channel_block(0).data(), backend.read_channel_data(0).data());
        EXPECT_EQ(backend.read_channel_block(0).size(), backend.read_channel_data(0).size());
    }

    TEST(SubsystemManagerTest, CombinedTokenOperationRegistersNoSubsystem)
    {
        ManagerRig rig;

        rig.manager.execute_with_combined_tokens(audio_tokens(), visual_tokens(),
            [](Core::SubsystemProcessingHandle&) { });

        EXPECT_TRUE(rig.manager.query_subsystem_status().empty());
    }

} // namespace
} // namespace MayaFlux::Test
