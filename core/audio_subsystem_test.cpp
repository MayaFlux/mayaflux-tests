#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include <chrono>
#include <condition_variable>
#include <stdexcept>

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Buffers/Input/InputAudioBuffer.hpp"
#include "MayaFlux/Buffers/Node/NodeBuffer.hpp"
#include "MayaFlux/Buffers/Root/RootParallelAudioBuffer.hpp"
#include "MayaFlux/Core/ProcessingArchitecture.hpp"
#include "MayaFlux/Core/SubsystemManager.hpp"
#include "MayaFlux/Core/Subsystems/AudioSubsystem.hpp"
#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Kinesis/Scalar.hpp"
#include "MayaFlux/Kriya/BroadcastEvents.hpp"
#include "MayaFlux/Kriya/BufferPipeline.hpp"
#include "MayaFlux/Nodes/Generators/Polynomial.hpp"
#include "MayaFlux/Nodes/NodeGraphManager.hpp"
#include "MayaFlux/Registry/BackendRegistry.hpp"
#include "MayaFlux/Registry/Service/AudioBackendService.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::audio_output>() }))

#define REQUIRE_AUDIO(rig)                                                                      \
    do {                                                                                        \
        if (!(rig).bring_up())                                                                  \
            GTEST_SKIP() << "Audio stream could not be created or started in this environment"; \
    } while (false)

namespace MayaFlux::Test {
namespace {

    using namespace std::chrono_literals;
    using Registry::Service::AudioBackendService;

    constexpr uint32_t k_sample_rate = 48000;
    constexpr uint32_t k_buffer_size = 512;

    std::shared_ptr<Nodes::Node> constant_node(double value)
    {
        return std::make_shared<Nodes::Generator::Polynomial>([value](double) { return value; });
    }

    /**
     * @brief The node stage of the recommended chain for one constant source: scaling and soft knee.
     */
    double node_stage_sample(double value)
    {
        Nodes::NodeGraphManager manager;
        manager.add_to_root(constant_node(value), Nodes::ProcessingToken::AUDIO_RATE, 0);
        return manager.process_sample(Nodes::ProcessingToken::AUDIO_RATE, 0);
    }

    Core::GlobalStreamInfo resolved_stream(uint32_t channels, uint32_t input_channels)
    {
        Core::GlobalStreamInfo info;
        info.sample_rate = k_sample_rate;
        info.buffer_size = k_buffer_size;
        info.output.channels = channels;
        info.input.enabled = false;
        info.input.channels = input_channels;
        try {
            Core::SubsystemManager::resolve_configs(info);
        } catch (const std::exception&) {
        }
        return info;
    }

    /**
     * @brief Owns an AudioSubsystem together with the managers behind its processing handle.
     *
     * bring_up() initializes and starts the real stream without registering the
     * stream callback, so the tests alone drive process_output, process_input and
     * process_audio.
     */
    class SubsystemRig {
    public:
        explicit SubsystemRig(uint32_t requested_channels = 2, uint32_t requested_input_channels = 2)
            : stream_info(resolved_stream(requested_channels, requested_input_channels))
            , nodes(std::make_shared<Nodes::NodeGraphManager>())
            , buffers(std::make_shared<Buffers::BufferManager>(
                  stream_info.output.channels, requested_input_channels, stream_info.sample_rate, k_buffer_size))
            , tasks(std::make_shared<Vruta::TaskScheduler>(stream_info.sample_rate))
            , channels(stream_info.output.channels)
            , input_channels(requested_input_channels)
        {
        }

        SubsystemRig(const SubsystemRig&) = delete;
        SubsystemRig& operator=(const SubsystemRig&) = delete;
        SubsystemRig(SubsystemRig&&) = delete;
        SubsystemRig& operator=(SubsystemRig&&) = delete;

        ~SubsystemRig()
        {
            if (subsystem && subsystem->is_ready())
                subsystem->shutdown();
        }

        [[nodiscard]] bool construct()
        {
            try {
                subsystem = std::make_unique<Core::AudioSubsystem>(stream_info);
                handle = std::make_unique<Core::SubsystemProcessingHandle>(
                    buffers, nodes, tasks, nullptr, nullptr, subsystem->get_tokens());
            } catch (const std::exception&) {
                return false;
            }
            return true;
        }

        [[nodiscard]] bool initialize_only()
        {
            if (!construct())
                return false;

            try {
                subsystem->initialize(*handle);
            } catch (const std::exception&) {
                return false;
            }
            return true;
        }

        [[nodiscard]] bool bring_up()
        {
            if (!initialize_only())
                return false;

            try {
                subsystem->start();
            } catch (const std::exception&) {
                return false;
            }
            return true;
        }

        void add_node(uint32_t channel, double value)
        {
            nodes->add_to_root(constant_node(value), Nodes::ProcessingToken::AUDIO_RATE, channel);
        }

        void add_buffer_node(uint32_t channel, double value)
        {
            buffers->create_audio_buffer<Buffers::NodeBuffer>(
                Buffers::ProcessingToken::AUDIO_BACKEND, channel, constant_node(value));
        }

        std::vector<double> render(uint32_t frames, int* status = nullptr)
        {
            std::vector<double> output(static_cast<size_t>(frames) * channels, 0.0);
            const int result = subsystem->process_output(output.data(), frames);
            if (status)
                *status = result;
            return output;
        }

        [[nodiscard]] AudioBackendService* service() const
        {
            return Registry::BackendRegistry::instance().get_service<AudioBackendService>();
        }

        Core::GlobalStreamInfo stream_info;
        std::shared_ptr<Nodes::NodeGraphManager> nodes;
        std::shared_ptr<Buffers::BufferManager> buffers;
        std::shared_ptr<Vruta::TaskScheduler> tasks;
        std::unique_ptr<Core::SubsystemProcessingHandle> handle;
        std::unique_ptr<Core::AudioSubsystem> subsystem;
        uint32_t channels;
        uint32_t input_channels;
    };

    class ObserverProbe {
    public:
        void record(const double* data, uint32_t size)
        {
            {
                std::lock_guard lock(m_mutex);
                ++m_calls;
                m_thread = std::this_thread::get_id();
                m_last.assign(data, data + size);
            }
            m_changed.notify_all();
        }

        bool wait_for_calls(int calls, std::chrono::milliseconds timeout = 2s)
        {
            std::unique_lock lock(m_mutex);
            return m_changed.wait_for(lock, timeout, [&] { return m_calls >= calls; });
        }

        [[nodiscard]] int calls() const
        {
            std::lock_guard lock(m_mutex);
            return m_calls;
        }

        [[nodiscard]] std::thread::id thread() const
        {
            std::lock_guard lock(m_mutex);
            return m_thread;
        }

        [[nodiscard]] std::vector<double> last() const
        {
            std::lock_guard lock(m_mutex);
            return m_last;
        }

    private:
        mutable std::mutex m_mutex;
        std::condition_variable m_changed;
        std::vector<double> m_last;
        std::thread::id m_thread;
        int m_calls { 0 };
    };

    uint32_t observe(AudioBackendService& service, const std::shared_ptr<ObserverProbe>& probe)
    {
        return service.register_output_observer(
            [probe](const double* data, uint32_t size) { probe->record(data, size); });
    }

    /**
     * @brief Lands the parallel lead on every channel, as the graphics subsystem does before audio hears the unit.
     */
    void land_parallel(SubsystemRig& rig, uint32_t lead = 2)
    {
        rig.buffers->set_parallel_lead_blocks(lead);
        for (uint32_t block = 0; block < lead; ++block) {
            rig.buffers->process_token(Buffers::ProcessingToken::AUDIO_PARALLEL, k_buffer_size);
        }
    }

    TEST(AudioSubsystemTest, ProcessOutputReadsTheParallelUnitAsTheChannelRoot)
    {
        SubsystemRig rig(2);
        REQUIRE_AUDIO(rig);

        constexpr double levels[] = { 0.25, 0.5 };
        for (uint32_t channel = 0; channel < 2; ++channel) {
            auto child = std::make_shared<Buffers::AudioBuffer>(channel, k_buffer_size);
            child->resize(k_buffer_size);
            std::ranges::fill(child->get_data(), levels[channel]);
            rig.buffers->add_buffer(child, Buffers::ProcessingToken::AUDIO_PARALLEL, channel);
        }
        land_parallel(rig);

        const auto output = rig.render(k_buffer_size);

        EXPECT_DOUBLE_EQ(output[0], levels[0]);
        EXPECT_DOUBLE_EQ(output[1], levels[1]);
    }

    void add_level_child(SubsystemRig& rig, Buffers::ProcessingToken token, uint32_t channel, double level)
    {
        auto child = std::make_shared<Buffers::AudioBuffer>(channel, k_buffer_size);
        child->resize(k_buffer_size);
        std::ranges::fill(child->get_data(), level);
        rig.buffers->add_buffer(child, token, channel);
    }

    TEST(AudioSubsystemTest, ParallelRootIsSummedWithTheBackendRootOnItsChannelOnly)
    {
        SubsystemRig rig(2);
        REQUIRE_AUDIO(rig);

        add_level_child(rig, Buffers::ProcessingToken::AUDIO_BACKEND, 0, 0.3);
        add_level_child(rig, Buffers::ProcessingToken::AUDIO_BACKEND, 1, 0.6);
        add_level_child(rig, Buffers::ProcessingToken::AUDIO_PARALLEL, 0, 0.25);
        land_parallel(rig);

        const auto output = rig.render(k_buffer_size);

        for (uint32_t frame = 0; frame < k_buffer_size; ++frame) {
            ASSERT_DOUBLE_EQ(output[static_cast<size_t>(frame) * 2], 0.55) << "frame " << frame;
            ASSERT_DOUBLE_EQ(output[static_cast<size_t>(frame) * 2 + 1], 0.6) << "frame " << frame;
        }
    }

    TEST(AudioSubsystemTest, TheSumOfBackendAndParallelIsLimitedAtTheDevice)
    {
        SubsystemRig rig(2);
        REQUIRE_AUDIO(rig);

        add_level_child(rig, Buffers::ProcessingToken::AUDIO_BACKEND, 0, 0.9);
        add_level_child(rig, Buffers::ProcessingToken::AUDIO_PARALLEL, 0, 0.9);
        land_parallel(rig);

        const auto output = rig.render(k_buffer_size);

        for (uint32_t frame = 0; frame < k_buffer_size; ++frame) {
            ASSERT_LE(output[static_cast<size_t>(frame) * 2], 1.0) << "frame " << frame;
            ASSERT_GT(output[static_cast<size_t>(frame) * 2], 0.95) << "frame " << frame;
        }
    }

    TEST(AudioSubsystemTest, ParallelChannelsBeyondTheStreamAreIgnored)
    {
        SubsystemRig rig(2);
        REQUIRE_AUDIO(rig);

        for (uint32_t channel = 0; channel < 3; ++channel) {
            add_level_child(rig, Buffers::ProcessingToken::AUDIO_PARALLEL, channel, 0.1 * (channel + 1));
        }
        land_parallel(rig);

        const auto output = rig.render(k_buffer_size);

        ASSERT_EQ(output.size(), static_cast<size_t>(k_buffer_size) * 2);
        EXPECT_DOUBLE_EQ(output[0], 0.1);
        EXPECT_DOUBLE_EQ(output[1], 0.2);
        EXPECT_DOUBLE_EQ(output[output.size() - 2], 0.1);
        EXPECT_DOUBLE_EQ(output[output.size() - 1], 0.2);
    }

    TEST(AudioSubsystemTest, TheLandedBlocksAreHeardOnceEachAndThenSilenceNotARepeat)
    {
        SubsystemRig rig(2);
        REQUIRE_AUDIO(rig);

        add_level_child(rig, Buffers::ProcessingToken::AUDIO_PARALLEL, 0, 0.25);
        land_parallel(rig, 2);

        for (int callback = 0; callback < 4; ++callback) {
            const double expected = callback < 2 ? 0.25 : 0.0;
            const auto output = rig.render(k_buffer_size);
            ASSERT_DOUBLE_EQ(output[0], expected) << "callback " << callback;
            ASSERT_DOUBLE_EQ(output[output.size() - 2], expected) << "callback " << callback;
        }
    }

    TEST(AudioSubsystemTest, TheParallelUnitIsSilentUntilEveryChannelHasLandedTheLeadAndThenStartsAligned)
    {
        SubsystemRig rig(2);
        REQUIRE_AUDIO(rig);

        rig.buffers->set_parallel_lead_blocks(3);
        std::array<std::shared_ptr<Buffers::AudioBuffer>, 2> children;
        for (uint32_t channel = 0; channel < 2; ++channel) {
            children[channel] = std::make_shared<Buffers::AudioBuffer>(channel, k_buffer_size);
            children[channel]->resize(k_buffer_size);
            rig.buffers->add_buffer(children[channel], Buffers::ProcessingToken::AUDIO_PARALLEL, channel);
        }

        const auto land = [&](uint32_t channel, double first) {
            for (int block = 0; block < 3; ++block) {
                std::ranges::fill(children[channel]->get_data(), first + 0.1 * block);
                rig.buffers->process_channel(Buffers::ProcessingToken::AUDIO_PARALLEL, channel, k_buffer_size);
            }
        };

        land(0, 0.1);
        std::ranges::fill(children[1]->get_data(), 0.4);
        rig.buffers->process_channel(Buffers::ProcessingToken::AUDIO_PARALLEL, 1, k_buffer_size);
        rig.buffers->process_channel(Buffers::ProcessingToken::AUDIO_PARALLEL, 1, k_buffer_size);

        const auto closed = rig.render(k_buffer_size);
        EXPECT_DOUBLE_EQ(closed[0], 0.0);
        EXPECT_DOUBLE_EQ(closed[1], 0.0);

        std::ranges::fill(children[1]->get_data(), 0.6);
        rig.buffers->process_channel(Buffers::ProcessingToken::AUDIO_PARALLEL, 1, k_buffer_size);

        for (int block = 0; block < 3; ++block) {
            const auto output = rig.render(k_buffer_size);
            EXPECT_DOUBLE_EQ(output[0], 0.1 + 0.1 * block) << "block " << block;
            EXPECT_DOUBLE_EQ(output[1], block == 2 ? 0.6 : 0.4) << "block " << block;
        }
    }

    TEST(AudioSubsystemTest, CallbacksOfAnotherSizeThanTheBlockHearEverySampleOnceAcrossBlockEdges)
    {
        SubsystemRig rig(2);
        REQUIRE_AUDIO(rig);

        auto child = std::make_shared<Buffers::AudioBuffer>(0, k_buffer_size);
        child->resize(k_buffer_size);
        rig.buffers->add_buffer(child, Buffers::ProcessingToken::AUDIO_PARALLEL, 0);
        rig.buffers->set_parallel_lead_blocks(2);
        std::ranges::fill(child->get_data(), 0.1);
        rig.buffers->process_token(Buffers::ProcessingToken::AUDIO_PARALLEL, k_buffer_size);
        std::ranges::fill(child->get_data(), 0.2);
        rig.buffers->process_token(Buffers::ProcessingToken::AUDIO_PARALLEL, k_buffer_size);

        uint64_t position = 0;
        for (const uint32_t frames : { 300U, 300U, 500U }) {
            const auto output = rig.render(frames);
            for (uint32_t frame = 0; frame < frames; ++frame) {
                const uint64_t at = position + frame;
                const double expected = at < k_buffer_size ? 0.1 : (at < 2 * k_buffer_size ? 0.2 : 0.0);
                ASSERT_DOUBLE_EQ(output[static_cast<size_t>(frame) * 2], expected) << "position " << at;
            }
            position += frames;
        }
    }

    TEST(AudioSubsystemTest, ProcessOutputReadsThePublishedBlockNotTheWorkingMix)
    {
        SubsystemRig rig(2);
        REQUIRE_AUDIO(rig);

        add_level_child(rig, Buffers::ProcessingToken::AUDIO_PARALLEL, 0, 0.25);
        land_parallel(rig);

        auto& working = rig.buffers->get_buffer_data(Buffers::ProcessingToken::AUDIO_PARALLEL, 0);
        std::ranges::fill(working, 0.9);

        EXPECT_DOUBLE_EQ(rig.render(k_buffer_size)[0], 0.25);
    }

    TEST(AudioSubsystemTest, ABlockMadeAfterItsTimeIsSkippedTheNextIsHeardAtOnceAndTheGateStaysOpen)
    {
        SubsystemRig rig(2);
        REQUIRE_AUDIO(rig);

        auto child = std::make_shared<Buffers::AudioBuffer>(0, k_buffer_size);
        child->resize(k_buffer_size);
        std::ranges::fill(child->get_data(), 0.25);
        rig.buffers->add_buffer(child, Buffers::ProcessingToken::AUDIO_PARALLEL, 0);
        land_parallel(rig, 2);
        ASSERT_DOUBLE_EQ(rig.render(k_buffer_size)[0], 0.25);

        std::ranges::fill(child->get_data(), 0.5);
        EXPECT_DOUBLE_EQ(rig.render(k_buffer_size)[0], 0.25);
        EXPECT_DOUBLE_EQ(rig.render(k_buffer_size)[0], 0.0);

        rig.buffers->process_token(Buffers::ProcessingToken::AUDIO_PARALLEL, k_buffer_size);
        const auto root = std::dynamic_pointer_cast<Buffers::RootParallelAudioBuffer>(
            rig.buffers->get_root_audio_buffer(Buffers::ProcessingToken::AUDIO_PARALLEL, 0));
        ASSERT_NE(root, nullptr);
        EXPECT_EQ(root->skipped_blocks(), 1U);

        const auto output = rig.render(k_buffer_size);
        EXPECT_DOUBLE_EQ(output[0], 0.5);
        EXPECT_DOUBLE_EQ(output[output.size() - 2], 0.5);
    }

    TEST(AudioSubsystemTest, ProcessOutputNeverCreatesAParallelUnit)
    {
        SubsystemRig rig(2);
        REQUIRE_AUDIO(rig);

        const auto before = rig.buffers->get_num_channels(Buffers::ProcessingToken::AUDIO_PARALLEL);
        (void)rig.render(k_buffer_size);
        (void)rig.render(k_buffer_size);

        EXPECT_EQ(rig.buffers->get_num_channels(Buffers::ProcessingToken::AUDIO_PARALLEL), before);
    }

    TEST(AudioSubsystemTest, ProcessOutputWithoutAParallelUnitIsUnchanged)
    {
        SubsystemRig rig(2);
        REQUIRE_AUDIO(rig);

        const auto output = rig.render(k_buffer_size);

        EXPECT_DOUBLE_EQ(output[0], 0.0);
        EXPECT_DOUBLE_EQ(output[1], 0.0);
    }

    TEST(AudioSubsystemTest, SharesTheStreamConfigurationInsteadOfCopyingIt)
    {
        SubsystemRig rig(2);
        ASSERT_TRUE(rig.construct());

        EXPECT_EQ(&rig.subsystem->get_stream_info(), &rig.stream_info);

        rig.stream_info.buffer_size = k_buffer_size / 2;
        EXPECT_EQ(rig.subsystem->get_stream_info().buffer_size, k_buffer_size / 2);
    }

    TEST(AudioSubsystemTest, ResolvingAConfigIsStableAndKeepsTheBufferSize)
    {
        Core::GlobalStreamInfo info = resolved_stream(2, 0);
        const auto first = info;
        try {
            Core::AudioSubsystem::resolve_stream_info(info);
        } catch (const std::exception&) {
            GTEST_SKIP() << "Audio backend is unavailable in this environment";
        }

        EXPECT_EQ(info.output.channels, first.output.channels);
        EXPECT_EQ(info.sample_rate, first.sample_rate);
        EXPECT_EQ(info.buffer_size, k_buffer_size);
        EXPECT_FALSE(info.input.enabled);
    }

    TEST(AudioSubsystemTest, ConstructionExposesConfigurationBackendAndTokens)
    {
        SubsystemRig rig(2);
        ASSERT_TRUE(rig.construct());
        const auto& subsystem = *rig.subsystem;

        EXPECT_FALSE(subsystem.is_ready());
        EXPECT_FALSE(subsystem.is_running());
        EXPECT_EQ(subsystem.get_type(), Core::SubsystemType::AUDIO);
        EXPECT_EQ(subsystem.get_stream_info().sample_rate, k_sample_rate);
        EXPECT_EQ(subsystem.get_stream_info().buffer_size, k_buffer_size);
        EXPECT_EQ(subsystem.get_stream_info().output.channels, 2U);
        EXPECT_NE(rig.subsystem->get_audio_backend(), nullptr);
        EXPECT_NE(subsystem.get_device_manager(), nullptr);
        EXPECT_EQ(subsystem.get_stream_manager(), nullptr);

        const auto tokens = subsystem.get_tokens();
        EXPECT_EQ(tokens.Buffer, Buffers::ProcessingToken::AUDIO_BACKEND);
        EXPECT_EQ(tokens.Node, Nodes::ProcessingToken::AUDIO_RATE);
        EXPECT_EQ(tokens.Task, Vruta::ProcessingToken::SAMPLE_ACCURATE);
    }

    TEST(AudioSubsystemTest, StartAndRegisterCallbacksThrowBeforeInitialize)
    {
        SubsystemRig rig;
        ASSERT_TRUE(rig.construct());

        EXPECT_THROW(rig.subsystem->start(), std::runtime_error);
        EXPECT_THROW(rig.subsystem->register_callbacks(), std::runtime_error);
        EXPECT_FALSE(rig.subsystem->is_running());
    }

    TEST(AudioSubsystemTest, StopPauseAndResumeAreNoOpsBeforeInitialize)
    {
        SubsystemRig rig;
        ASSERT_TRUE(rig.construct());

        EXPECT_NO_THROW(rig.subsystem->stop());
        EXPECT_NO_THROW(rig.subsystem->pause());
        EXPECT_NO_THROW(rig.subsystem->resume());
        EXPECT_FALSE(rig.subsystem->is_running());
        EXPECT_FALSE(rig.subsystem->is_ready());
    }

    TEST(AudioSubsystemTest, InitializeAndStartMakeSubsystemReadyAndRunning)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);

        EXPECT_TRUE(rig.subsystem->is_ready());
        EXPECT_TRUE(rig.subsystem->is_running());
        EXPECT_NE(rig.subsystem->get_stream_manager(), nullptr);
        EXPECT_EQ(rig.subsystem->get_processing_context_handle(), rig.handle.get());
        EXPECT_NO_THROW(rig.subsystem->wait_until_running());
    }

    TEST(AudioSubsystemTest, RegisterCallbacksSucceedsOnceInitialized)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);

        EXPECT_NO_THROW(rig.subsystem->register_callbacks());
        EXPECT_TRUE(rig.subsystem->is_running());
    }

    TEST(AudioSubsystemTest, PauseAndResumeKeepSubsystemRunning)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);

        EXPECT_NO_THROW(rig.subsystem->resume());
        EXPECT_NO_THROW(rig.subsystem->pause());
        EXPECT_TRUE(rig.subsystem->is_running());
        EXPECT_NO_THROW(rig.subsystem->resume());
        EXPECT_NO_THROW(rig.subsystem->resume());
        EXPECT_TRUE(rig.subsystem->is_running());
    }

    TEST(AudioSubsystemTest, StopIsIdempotentAndLeavesSubsystemReady)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);

        rig.subsystem->stop();
        EXPECT_FALSE(rig.subsystem->is_running());
        EXPECT_TRUE(rig.subsystem->is_ready());

        EXPECT_NO_THROW(rig.subsystem->stop());
        EXPECT_FALSE(rig.subsystem->is_running());
    }

    TEST(AudioSubsystemTest, ShutdownWithoutStopClearsReadinessAndReleasesBackendResources)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);

        rig.subsystem->shutdown();

        EXPECT_FALSE(rig.subsystem->is_ready());
        EXPECT_FALSE(rig.subsystem->is_running());
        EXPECT_EQ(rig.subsystem->get_stream_manager(), nullptr);
        EXPECT_EQ(rig.subsystem->get_device_manager(), nullptr);
        EXPECT_EQ(rig.subsystem->get_audio_backend(), nullptr);
    }

    TEST(AudioSubsystemTest, ShutdownAfterInitializeWithoutStartReleasesEverythingAndRemovesService)
    {
        SubsystemRig rig;
        if (!rig.initialize_only())
            GTEST_SKIP() << "Audio stream could not be created in this environment";

        EXPECT_TRUE(rig.subsystem->is_ready());
        EXPECT_FALSE(rig.subsystem->is_running());
        EXPECT_NE(rig.service(), nullptr);

        rig.subsystem->shutdown();

        EXPECT_FALSE(rig.subsystem->is_ready());
        EXPECT_EQ(rig.service(), nullptr);
        EXPECT_EQ(rig.subsystem->get_audio_backend(), nullptr);
    }

    TEST(AudioSubsystemTest, SubsystemsCanBeCreatedStartedAndShutDownRepeatedlyInOneProcess)
    {
        for (int round = 0; round < 3; ++round) {
            SubsystemRig rig;
            REQUIRE_AUDIO(rig);
            EXPECT_TRUE(rig.subsystem->is_running());
            rig.subsystem->shutdown();
            EXPECT_FALSE(rig.subsystem->is_ready());
        }
    }

    TEST(AudioSubsystemTest, StoppedSubsystemSilencesOutputAndInputAndReportsSuccess)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        rig.add_node(0, 0.5);
        rig.add_node(1, 0.5);
        rig.subsystem->stop();

        std::vector<double> output(64U * rig.channels, 7.0);
        EXPECT_EQ(rig.subsystem->process_output(output.data(), 64), 0);
        EXPECT_TRUE(std::ranges::all_of(output, [](double s) { return s == 0.0; }));

        std::vector<double> input(64U * rig.input_channels, 7.0);
        EXPECT_EQ(rig.subsystem->process_input(input.data(), 64), 0);
        EXPECT_TRUE(std::ranges::all_of(input, [](double s) { return s == 0.0; }));
    }

    TEST(AudioSubsystemTest, ProcessOutputRejectsNullBuffer)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);

        EXPECT_EQ(rig.subsystem->process_output(nullptr, 64), 1);
    }

    TEST(AudioSubsystemTest, UnderrunReturnsFailureButStillMixesNodes)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        rig.add_node(0, 0.25);
        rig.add_node(1, 0.25);

        int status = -1;
        const auto output = rig.render(k_buffer_size * 2, &status);

        EXPECT_EQ(status, 1);
        EXPECT_TRUE(std::ranges::all_of(output, [](double s) { return s == 0.25; }));
    }

    TEST(AudioSubsystemTest, ProcessInputDeliversDeinterleavedChannelsToInputBuffers)
    {
        SubsystemRig rig(2, 2);
        REQUIRE_AUDIO(rig);

        std::vector<double> input(static_cast<size_t>(k_buffer_size) * 2);
        for (size_t frame = 0; frame < k_buffer_size; ++frame) {
            input[frame * 2] = 0.001 * static_cast<double>(frame + 1);
            input[frame * 2 + 1] = -0.001 * static_cast<double>(frame + 1);
        }

        EXPECT_EQ(rig.subsystem->process_input(input.data(), k_buffer_size), 0);

        const auto left = rig.buffers->get_input_buffer(0);
        const auto right = rig.buffers->get_input_buffer(1);
        ASSERT_NE(left, nullptr);
        ASSERT_NE(right, nullptr);
        for (size_t frame = 0; frame < k_buffer_size; ++frame) {
            EXPECT_DOUBLE_EQ(left->get_data()[frame], input[frame * 2]);
            EXPECT_DOUBLE_EQ(right->get_data()[frame], input[frame * 2 + 1]);
        }
    }

    TEST(AudioSubsystemTest, ProcessAudioRunsHooksAroundInputAndOutputInKeyOrder)
    {
        SubsystemRig rig(2, 2);
        REQUIRE_AUDIO(rig);
        rig.add_node(0, 0.5);
        rig.add_node(1, 0.5);

        std::vector<std::string> log;
        double output_seen_by_post_hook = 0.0;
        std::vector<double> output(64U * rig.channels, 0.0);

        rig.handle->pre_process_hooks["b_second"] = [&](unsigned int frames) {
            log.push_back("pre_b:" + std::to_string(frames));
        };
        rig.handle->pre_process_hooks["a_first"] = [&](unsigned int frames) {
            log.push_back("pre_a:" + std::to_string(frames));
        };
        rig.handle->post_process_hooks["post"] = [&](unsigned int frames) {
            log.push_back("post:" + std::to_string(frames));
            output_seen_by_post_hook = output[0];
        };

        std::vector<double> input(static_cast<size_t>(k_buffer_size) * 2, 0.0);
        EXPECT_EQ(rig.subsystem->process_audio(input.data(), output.data(), 64), 0);

        EXPECT_EQ(log, (std::vector<std::string> { "pre_a:64", "pre_b:64", "post:64" }));
        EXPECT_DOUBLE_EQ(output_seen_by_post_hook, 0.5);
    }

    struct MixCase {
        const char* name;
        uint32_t channels;
        uint32_t frames;
        double value;
    };

    class AudioSubsystemMixTest : public ::testing::TestWithParam<MixCase> { };

    TEST_P(AudioSubsystemMixTest, NodesFeedEveryChannelInterleavedAndClamped)
    {
        const auto& param = GetParam();
        SubsystemRig rig(param.channels, 0);
        if (rig.channels != param.channels)
            GTEST_SKIP() << "Device provides " << rig.channels << " output channels, the case needs " << param.channels;
        REQUIRE_AUDIO(rig);
        for (uint32_t channel = 0; channel < param.channels; ++channel)
            rig.add_node(channel, param.value + 0.01 * channel);

        int status = -1;
        const auto output = rig.render(param.frames, &status);

        EXPECT_EQ(status, 0);
        ASSERT_EQ(output.size(), static_cast<size_t>(param.frames) * param.channels);
        for (uint32_t frame = 0; frame < param.frames; ++frame) {
            for (uint32_t channel = 0; channel < param.channels; ++channel) {
                const double node_stage = node_stage_sample(param.value + 0.01 * channel);
                const double expected = std::clamp(Kinesis::soft_limit(node_stage), -1.0, 1.0);
                EXPECT_NEAR(output[static_cast<size_t>(frame) * param.channels + channel], expected, 1e-12)
                    << "frame " << frame << " channel " << channel;
            }
        }
    }

    INSTANTIATE_TEST_SUITE_P(
        AudioSubsystem,
        AudioSubsystemMixTest,
        ::testing::Values(
            MixCase { "MonoShortBlock", 1, 64, 0.25 },
            MixCase { "StereoMidBlock", 2, 128, 0.5 },
            MixCase { "StereoFullBuffer", 2, k_buffer_size, 0.75 },
            MixCase { "FourChannelsNegative", 4, 256, -0.125 },
            MixCase { "StereoClampedHigh", 2, 64, 2.0 },
            MixCase { "StereoClampedLow", 2, 64, -3.0 }),
        [](const ::testing::TestParamInfo<MixCase>& info) { return std::string(info.param.name); });

    struct SourceCase {
        const char* name;
        bool root_node;
        bool buffer_node;
    };

    class AudioSubsystemSourceTest : public ::testing::TestWithParam<SourceCase> { };

    TEST_P(AudioSubsystemSourceTest, OutputSumsBufferDataAndRootNodes)
    {
        const auto& param = GetParam();
        constexpr uint32_t frames = 128;
        SubsystemRig rig(2, 0);
        REQUIRE_AUDIO(rig);
        for (uint32_t channel = 0; channel < rig.channels; ++channel) {
            if (param.root_node)
                rig.add_node(channel, 0.25);
            if (param.buffer_node)
                rig.add_buffer_node(channel, 0.5);
        }

        int status = -1;
        const auto output = rig.render(frames, &status);
        EXPECT_EQ(status, 0);

        bool any_buffer_signal = false;
        for (uint32_t channel = 0; channel < rig.channels; ++channel) {
            const auto buffer_data = rig.handle->buffers.read_channel_data(channel);
            ASSERT_GE(buffer_data.size(), frames);
            for (uint32_t frame = 0; frame < frames; ++frame) {
                const double buffer_sample = buffer_data[frame];
                any_buffer_signal = any_buffer_signal || buffer_sample != 0.0;
                const double expected = std::clamp((param.root_node ? 0.25 : 0.0) + buffer_sample, -1.0, 1.0);
                EXPECT_NEAR(output[static_cast<size_t>(frame) * rig.channels + channel], expected, 1e-12)
                    << "frame " << frame << " channel " << channel;
            }
        }

        EXPECT_EQ(any_buffer_signal, param.buffer_node);
    }

    INSTANTIATE_TEST_SUITE_P(
        AudioSubsystem,
        AudioSubsystemSourceTest,
        ::testing::Values(
            SourceCase { "RootNodeOnly", true, false },
            SourceCase { "BufferOnly", false, true },
            SourceCase { "RootNodeAndBuffer", true, true },
            SourceCase { "Silent", false, false }),
        [](const ::testing::TestParamInfo<SourceCase>& info) { return std::string(info.param.name); });

    TEST(AudioSubsystemServiceTest, ServiceIsRegisteredWhileInitializedAndRemovedOnShutdown)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);

        EXPECT_NE(rig.service(), nullptr);
        EXPECT_TRUE(rig.service()->get_output_snapshot);
        EXPECT_TRUE(rig.service()->register_output_observer);
        EXPECT_TRUE(rig.service()->unregister_output_observer);

        rig.subsystem->shutdown();
        EXPECT_EQ(rig.service(), nullptr);
    }

    TEST(AudioSubsystemServiceTest, SnapshotIsEmptyUntilACycleThenMatchesTheRenderedOutput)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        rig.add_node(0, 0.25);
        rig.add_node(1, -0.5);

        EXPECT_TRUE(rig.service()->get_output_snapshot().empty());

        const auto output = rig.render(64);

        const auto snapshot = rig.service()->get_output_snapshot();
        ASSERT_EQ(snapshot.size(), output.size());
        EXPECT_TRUE(std::equal(snapshot.begin(), snapshot.end(), output.begin()));
    }

    class AudioSubsystemObserverTest : public ::testing::TestWithParam<int> { };

    TEST_P(AudioSubsystemObserverTest, EveryObserverReceivesTheCycleOnTheNotifyThread)
    {
        const int observer_count = GetParam();
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        rig.add_node(0, 0.25);
        rig.add_node(1, 0.25);

        std::vector<std::shared_ptr<ObserverProbe>> probes;
        std::vector<uint32_t> ids;
        for (int i = 0; i < observer_count; ++i) {
            probes.push_back(std::make_shared<ObserverProbe>());
            ids.push_back(observe(*rig.service(), probes.back()));
        }

        std::ranges::sort(ids);
        EXPECT_EQ(std::ranges::adjacent_find(ids), ids.end());

        const auto output = rig.render(64);

        for (const auto& probe : probes) {
            ASSERT_TRUE(probe->wait_for_calls(1));
            EXPECT_EQ(probe->calls(), 1);
            EXPECT_NE(probe->thread(), std::this_thread::get_id());
            EXPECT_EQ(probe->last(), output);
        }
    }

    INSTANTIATE_TEST_SUITE_P(
        AudioSubsystem,
        AudioSubsystemObserverTest,
        ::testing::Values(1, 2, 4),
        [](const ::testing::TestParamInfo<int>& info) { return "Observers" + std::to_string(info.param); });

    TEST(AudioSubsystemServiceTest, UnregisteredObserverStopsReceivingCycles)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        rig.add_node(0, 0.25);
        rig.add_node(1, 0.25);

        auto kept = std::make_shared<ObserverProbe>();
        auto removed = std::make_shared<ObserverProbe>();
        observe(*rig.service(), kept);
        const auto removed_id = observe(*rig.service(), removed);

        (void)rig.render(64);
        ASSERT_TRUE(kept->wait_for_calls(1));
        ASSERT_TRUE(removed->wait_for_calls(1));

        rig.service()->unregister_output_observer(removed_id);
        (void)rig.render(64);
        ASSERT_TRUE(kept->wait_for_calls(2));
        std::this_thread::sleep_for(100ms);

        EXPECT_EQ(removed->calls(), 1);
        EXPECT_EQ(kept->calls(), 2);
    }

    TEST(AudioSubsystemServiceTest, StopEndsNotificationsAndNoFurtherCallbacksArrive)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        rig.add_node(0, 0.25);
        rig.add_node(1, 0.25);
        auto probe = std::make_shared<ObserverProbe>();
        observe(*rig.service(), probe);

        (void)rig.render(64);
        ASSERT_TRUE(probe->wait_for_calls(1));

        rig.subsystem->stop();
        const int calls_at_stop = probe->calls();
        std::vector<double> output(64U * rig.channels, 0.0);
        (void)rig.subsystem->process_output(output.data(), 64);
        std::this_thread::sleep_for(100ms);

        EXPECT_EQ(probe->calls(), calls_at_stop);
    }

    TEST(AudioSubsystemServiceTest, AnObserverMayUnregisterItselfFromItsOwnCallback)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        auto* service = rig.service();
        auto probe = std::make_shared<ObserverProbe>();
        auto own_id = std::make_shared<std::atomic<uint32_t>>(0);

        own_id->store(service->register_output_observer([service, own_id, probe](const double* data, uint32_t size) {
            service->unregister_output_observer(own_id->load());
            probe->record(data, size);
        }));

        (void)rig.render(64);
        ASSERT_TRUE(probe->wait_for_calls(1));
        (void)rig.render(64);
        std::this_thread::sleep_for(100ms);

        EXPECT_EQ(probe->calls(), 1);
    }

    TEST(AudioSubsystemServiceTest, AnObserverMayRegisterAnotherThatHearsTheNextCycle)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        auto* service = rig.service();
        auto first = std::make_shared<ObserverProbe>();
        auto second = std::make_shared<ObserverProbe>();
        auto added = std::make_shared<std::atomic<bool>>(false);

        service->register_output_observer([service, first, second, added](const double* data, uint32_t size) {
            if (!added->exchange(true))
                observe(*service, second);
            first->record(data, size);
        });

        (void)rig.render(64);
        ASSERT_TRUE(first->wait_for_calls(1));
        EXPECT_EQ(second->calls(), 0);

        (void)rig.render(64);
        ASSERT_TRUE(second->wait_for_calls(1));
        EXPECT_EQ(second->calls(), 1);
    }

    TEST(AudioSubsystemServiceTest, UnregisteringReleasesWhatTheObserverCaptured)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        auto probe = std::make_shared<ObserverProbe>();
        auto token = std::make_shared<int>(0);
        const std::weak_ptr<int> held = token;

        const auto id = rig.service()->register_output_observer(
            [probe, token](const double* data, uint32_t size) { probe->record(data, size); });
        token.reset();

        (void)rig.render(64);
        ASSERT_TRUE(probe->wait_for_calls(1));
        std::this_thread::sleep_for(100ms);
        EXPECT_FALSE(held.expired());

        rig.service()->unregister_output_observer(id);
        EXPECT_TRUE(held.expired());
    }

    TEST(AudioSubsystemServiceTest, ShutdownReleasesObserversStillRegistered)
    {
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        auto token = std::make_shared<int>(0);
        const std::weak_ptr<int> held = token;

        rig.service()->register_output_observer([token](const double*, uint32_t) { });
        token.reset();
        EXPECT_FALSE(held.expired());

        rig.subsystem->shutdown();

        EXPECT_TRUE(held.expired());
    }

    TEST(AudioSubsystemServiceTest, RegistrationChurnOnOtherThreadsCostsASteadyObserverNothing)
    {
        constexpr int k_cycles = 50;
        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        auto* service = rig.service();
        auto steady = std::make_shared<ObserverProbe>();
        observe(*service, steady);
        service->unregister_output_observer(0xFFFFFFFFU);

        std::atomic<bool> churning { true };
        std::vector<std::thread> churn;
        for (int i = 0; i < 2; ++i) {
            churn.emplace_back([service, &churning] {
                while (churning.load()) {
                    const auto id = service->register_output_observer([](const double*, uint32_t) { });
                    service->unregister_output_observer(id);
                }
            });
        }

        int heard = 0;
        for (int cycle = 0; cycle < k_cycles; ++cycle) {
            (void)rig.render(64);
            if (!steady->wait_for_calls(cycle + 1))
                break;
            ++heard;
        }
        churning.store(false);
        for (auto& thread : churn)
            thread.join();

        EXPECT_EQ(heard, k_cycles);
        EXPECT_EQ(steady->calls(), k_cycles);
    }

    TEST(AudioSubsystemServiceTest, ATickSourceHeldPastItsSubsystemLeavesTheNextOnesObserversAlone)
    {
        std::shared_ptr<Vruta::BroadcastSource<bool>> stale;
        uint32_t first_id = 0;
        {
            SubsystemRig rig;
            REQUIRE_AUDIO(rig);
            first_id = rig.service()->register_output_observer([](const double*, uint32_t) { });
            stale = Kriya::audio_output_tick();
            ASSERT_NE(stale, nullptr);
        }

        SubsystemRig rig;
        REQUIRE_AUDIO(rig);
        auto probe = std::make_shared<ObserverProbe>();
        const auto id = observe(*rig.service(), probe);
        const auto other = std::make_shared<ObserverProbe>();
        const auto other_id = observe(*rig.service(), other);
        EXPECT_GT(id, first_id + 1);
        EXPECT_GT(other_id, id);

        stale.reset();
        (void)rig.render(64);

        EXPECT_TRUE(probe->wait_for_calls(1));
        EXPECT_TRUE(other->wait_for_calls(1));
    }

    double record_value(uint64_t block, uint32_t frame)
    {
        return 1e-4 * static_cast<double>(block * k_buffer_size + frame + 1);
    }

    void run_input_block(SubsystemRig& rig, uint64_t block, std::vector<double>& output)
    {
        std::vector<double> input(static_cast<size_t>(k_buffer_size) * rig.input_channels, 0.0);
        for (uint32_t frame = 0; frame < k_buffer_size; ++frame) {
            input[static_cast<size_t>(frame) * rig.input_channels] = record_value(block, frame);
        }
        output.assign(static_cast<size_t>(k_buffer_size) * rig.channels, 0.0);
        EXPECT_EQ(rig.subsystem->process_audio(input.data(), output.data(), k_buffer_size), 0);
    }

    TEST(AudioSubsystemRecordTest, RecordCapturesTheBlocksProcessAudioReceivesIntoAStream)
    {
        SubsystemRig rig(2, 2);
        REQUIRE_AUDIO(rig);
        const auto stream = std::make_shared<Kakshya::DynamicSoundStream>(k_sample_rate, 1);
        const auto [pipeline, listener] = Kriya::record(rig.tasks, rig.buffers, stream, 0, 3);
        ASSERT_NE(pipeline, nullptr);

        std::vector<double> output;
        for (uint64_t block = 0; block < 4; ++block) {
            run_input_block(rig, block, output);
        }

        EXPECT_FALSE(pipeline->is_running());
        ASSERT_EQ(stream->get_write_head(0), 3ULL * k_buffer_size);
        const auto frames = stream->get_channel_frames(0, 0, 3ULL * k_buffer_size);
        for (uint64_t i = 0; i < frames.size(); ++i) {
            ASSERT_DOUBLE_EQ(frames[i], record_value(i / k_buffer_size, static_cast<uint32_t>(i % k_buffer_size))) << i;
        }
    }

    TEST(AudioSubsystemRecordTest, ASilentRecordingLeavesTheOutputSilent)
    {
        SubsystemRig rig(2, 2);
        REQUIRE_AUDIO(rig);
        const auto stream = std::make_shared<Kakshya::DynamicSoundStream>(k_sample_rate, 1);
        const auto [pipeline, listener] = Kriya::record(rig.tasks, rig.buffers, stream, 0, 2);

        std::vector<double> output;
        run_input_block(rig, 0, output);

        EXPECT_TRUE(std::ranges::all_of(output, [](double s) { return s == 0.0; }));
    }

    TEST(AudioSubsystemRecordTest, AMonitorChannelPutsTheInputOnThatOutputWhileRecording)
    {
        SubsystemRig rig(2, 2);
        REQUIRE_AUDIO(rig);
        const auto stream = std::make_shared<Kakshya::DynamicSoundStream>(k_sample_rate, 1);
        const auto [pipeline, listener] = Kriya::record(rig.tasks, rig.buffers, stream, 0, 3, 1);

        std::vector<double> output;
        run_input_block(rig, 0, output);

        double heard = 0.0;
        double other = 0.0;
        for (size_t frame = 0; frame < k_buffer_size; ++frame) {
            other = std::max(other, std::abs(output[frame * rig.channels]));
            heard = std::max(heard, std::abs(output[frame * rig.channels + 1]));
        }
        EXPECT_GT(heard, 0.0);
        EXPECT_EQ(other, 0.0);
    }

    TEST(AudioSubsystemRecordTest, RecordIntoRecordsAgainThroughTheSameListener)
    {
        SubsystemRig rig(2, 2);
        REQUIRE_AUDIO(rig);
        const auto stream = std::make_shared<Kakshya::DynamicSoundStream>(k_sample_rate, 1);
        const auto [pipeline, listener] = Kriya::record(rig.tasks, rig.buffers, stream, 0, 2);

        std::vector<double> output;
        run_input_block(rig, 0, output);
        run_input_block(rig, 1, output);
        run_input_block(rig, 2, output);
        ASSERT_FALSE(pipeline->is_running());

        const auto again = Kriya::record_into(rig.tasks, rig.buffers, stream, listener, 0, 2);
        ASSERT_NE(again, nullptr);
        run_input_block(rig, 5, output);
        run_input_block(rig, 6, output);
        run_input_block(rig, 7, output);

        EXPECT_FALSE(again->is_running());
        ASSERT_EQ(stream->get_write_head(0), 4ULL * k_buffer_size);
        const auto frames = stream->get_channel_frames(0, 2ULL * k_buffer_size, 2ULL * k_buffer_size);
        for (uint64_t i = 0; i < frames.size(); ++i) {
            ASSERT_DOUBLE_EQ(frames[i], record_value(5 + i / k_buffer_size, static_cast<uint32_t>(i % k_buffer_size))) << i;
        }
    }

}
}

#undef REQUIRE_AUDIO
