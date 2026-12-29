#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Nexus/Gallery.hpp"
#include "MayaFlux/Nexus/Tapestry.hpp"

#include "MayaFlux/MayaFlux.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::audio_output, ::MayaFlux::Test::Meta::Capability::display, ::MayaFlux::Test::Meta::Capability::vulkan, ::MayaFlux::Test::Meta::Capability::vulkan_present>() }))

namespace MayaFlux::Test {
namespace {

    constexpr unsigned int STAGECRAFT_SAMPLE_RATE = 48000;
    constexpr unsigned int STAGECRAFT_BUFFER_SIZE = 512;
    constexpr unsigned int STAGECRAFT_NUM_CHANNELS = 2;

    class ApiStagecraftTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            MayaFlux::End();
            MayaFlux::Init(STAGECRAFT_SAMPLE_RATE, STAGECRAFT_BUFFER_SIZE, STAGECRAFT_NUM_CHANNELS, 0);
        }

        void TearDown() override { MayaFlux::End(); }

        [[nodiscard]] static size_t sinks_on(uint32_t channel)
        {
            return MayaFlux::get_buffer_manager()->get_buffers(Buffers::ProcessingToken::AUDIO_BACKEND, channel).size();
        }
    };

}

TEST_F(ApiStagecraftTest, CreateFabricReturnsAFabricWithItsName)
{
    const auto fabric = MayaFlux::create_fabric("main");

    ASSERT_NE(fabric, nullptr);
    EXPECT_EQ(fabric->name(), "main");
    EXPECT_TRUE(fabric->all_ids().empty());
}

TEST_F(ApiStagecraftTest, CreateFabricTakesACellSize)
{
    const auto fabric = MayaFlux::create_fabric("grid", 4.0F);
    auto emitter = std::make_shared<Nexus::Emitter>();
    emitter->set({ .position = glm::vec3 { 1.0F, 0.0F, 0.0F } });
    fabric->wire(emitter).finalise();
    fabric->commit();

    EXPECT_EQ(fabric->within_radius({ 0.0F, 0.0F, 0.0F }, 2.0F).size(), 1U);
}

TEST_F(ApiStagecraftTest, AFabricFromCreateFabricRunsOnTheEnginesManagers)
{
    const auto fabric = MayaFlux::create_fabric("main");
    int fired {};
    auto emitter = std::make_shared<Nexus::Emitter>([&fired](const Nexus::InfluenceContext&) { ++fired; });
    fabric->wire(emitter).finalise();

    fabric->commit();

    EXPECT_EQ(fired, 1);
}

TEST_F(ApiStagecraftTest, CreateTapestryReturnsATapestryWhoseFabricsWork)
{
    const auto tapestry = MayaFlux::create_tapestry();
    ASSERT_NE(tapestry, nullptr);

    const auto fabric = tapestry->create_fabric("alpha");
    int fired {};
    fabric->wire(std::make_shared<Nexus::Emitter>([&fired](const Nexus::InfluenceContext&) { ++fired; })).finalise();
    fabric->commit();

    EXPECT_EQ(tapestry->get_fabric("alpha"), fabric);
    EXPECT_EQ(fired, 1);
}

TEST_F(ApiStagecraftTest, TheGalleryListsWhatTheCreatorsMadeButNotWhatWasBuiltDirectly)
{
    const auto tapestry = MayaFlux::create_tapestry();
    const auto fabric = MayaFlux::create_fabric("main");
    const auto direct = std::make_shared<Nexus::Tapestry>(
        MayaFlux::get_scheduler(), MayaFlux::get_event_manager(), MayaFlux::get_buffer_manager());

    const auto gallery = MayaFlux::get_gallery();
    ASSERT_NE(gallery, nullptr);
    ASSERT_EQ(gallery->all_tapestries().size(), 1U);
    EXPECT_EQ(gallery->all_tapestries().front(), tapestry);
    ASSERT_EQ(gallery->loose_fabrics().size(), 1U);
    EXPECT_EQ(gallery->loose_fabrics().front(), fabric);
}

TEST_F(ApiStagecraftTest, EndReleasesAFabricTheCallerStillHoldsBeforeItsBuffersGo)
{
    const auto fabric = MayaFlux::create_fabric("main");
    const auto agent = std::make_shared<Nexus::Agent>(1.0F);
    MayaFlux::sink_audio(agent, 0);
    int detached {};
    fabric->wire(agent).on_detach([&detached] { ++detached; }).finalise();

    MayaFlux::End();

    EXPECT_EQ(detached, 1);
    EXPECT_TRUE(fabric->all_ids().empty());
    EXPECT_TRUE(agent->audio_sinks().empty());
}

TEST_F(ApiStagecraftTest, WithoutAConfiguredEngineTheCreatorsMakeNothing)
{
    MayaFlux::End();

    EXPECT_EQ(MayaFlux::get_gallery(), nullptr);
    EXPECT_EQ(MayaFlux::create_tapestry(), nullptr);
    EXPECT_EQ(MayaFlux::create_fabric("main"), nullptr);
    EXPECT_FALSE(MayaFlux::is_initialized());
}

TEST_F(ApiStagecraftTest, WhatTheCreatorsMadeRunsUnheldUntilEndReleasesItOnce)
{
    std::weak_ptr<Nexus::Tapestry> tapestry;
    std::weak_ptr<Nexus::Fabric> woven;
    std::weak_ptr<Nexus::Fabric> loose;
    int fired {};
    int detached {};
    const auto wire = [&](Nexus::Fabric& fabric) {
        fabric.wire(std::make_shared<Nexus::Emitter>([&fired](const Nexus::InfluenceContext&) { ++fired; }))
            .on_detach([&detached] { ++detached; })
            .finalise();
    };
    {
        const auto made = MayaFlux::create_tapestry();
        const auto inside = made->create_fabric("woven");
        const auto outside = MayaFlux::create_fabric("loose");
        wire(*inside);
        wire(*outside);
        tapestry = made;
        woven = inside;
        loose = outside;
    }

    ASSERT_FALSE(tapestry.expired());
    ASSERT_FALSE(loose.expired());
    tapestry.lock()->commit_all();
    loose.lock()->commit();
    EXPECT_EQ(fired, 2);
    EXPECT_EQ(detached, 0);

    MayaFlux::End();

    EXPECT_EQ(detached, 2);
    EXPECT_TRUE(tapestry.expired());
    EXPECT_TRUE(woven.expired());
    EXPECT_TRUE(loose.expired());
}

TEST_F(ApiStagecraftTest, RemovingOneThroughTheGalleryLeavesTheOtherRunning)
{
    const std::weak_ptr<Nexus::Fabric> first = MayaFlux::create_fabric("main");
    const std::weak_ptr<Nexus::Fabric> second = MayaFlux::create_fabric("main");

    MayaFlux::get_gallery()->remove_fabric(first.lock());

    EXPECT_TRUE(first.expired());
    EXPECT_FALSE(second.expired());
}

TEST_F(ApiStagecraftTest, ARestartedEngineDoesNotListWhatTheLastOneMade)
{
    const auto before = MayaFlux::create_tapestry();
    MayaFlux::End();
    MayaFlux::Init(STAGECRAFT_SAMPLE_RATE, STAGECRAFT_BUFFER_SIZE, STAGECRAFT_NUM_CHANNELS, 0);

    EXPECT_TRUE(MayaFlux::get_gallery()->all_tapestries().empty());
    EXPECT_EQ(before->create_fabric(), nullptr);
    EXPECT_NE(MayaFlux::create_tapestry(), nullptr);
}

TEST_F(ApiStagecraftTest, SinkAudioUsesTheEnginesBufferManager)
{
    const auto agent = std::make_shared<Nexus::Agent>(1.0F);
    const size_t before = sinks_on(0);

    MayaFlux::sink_audio(agent, 0);

    EXPECT_EQ(sinks_on(0), before + 1);
    EXPECT_EQ(agent->audio_sinks().size(), 1U);
}

TEST_F(ApiStagecraftTest, SinkAudioForwardsAProducerAndName)
{
    const auto emitter = std::make_shared<Nexus::Emitter>();

    MayaFlux::sink_audio(emitter, 0, [](const Nexus::InfluenceContext&) {
        return Kakshya::DataVariant { std::vector<double> { 0.0 } };
    },
        "tone");

    ASSERT_EQ(emitter->audio_sinks().size(), 1U);
    EXPECT_EQ(emitter->audio_sinks().front().fn_name, "tone");
}

TEST_F(ApiStagecraftTest, RemoveAudioSinkUnregistersIt)
{
    const auto agent = std::make_shared<Nexus::Agent>(1.0F);
    const size_t before = sinks_on(0);
    MayaFlux::sink_audio(agent, 0);

    MayaFlux::remove_audio_sink(agent, 0);

    EXPECT_EQ(sinks_on(0), before);
    EXPECT_TRUE(agent->audio_sinks().empty());
}

TEST_F(ApiStagecraftTest, AFabricFromCreateFabricReleasesTheSinksOfARemovedEntity)
{
    const auto fabric = MayaFlux::create_fabric("main");
    const auto agent = std::make_shared<Nexus::Agent>(1.0F);
    const size_t before = sinks_on(0);
    MayaFlux::sink_audio(agent, 0);
    fabric->wire(agent).finalise();

    fabric->remove(fabric->all_ids().front());

    EXPECT_EQ(sinks_on(0), before);
}

TEST_F(ApiStagecraftTest, AFabricFromACreatedTapestryReleasesTheSinksOfARemovedEntity)
{
    const auto tapestry = MayaFlux::create_tapestry();
    const auto fabric = tapestry->create_fabric();
    const auto agent = std::make_shared<Nexus::Agent>(1.0F);
    const size_t before = sinks_on(0);
    MayaFlux::sink_audio(agent, 0);
    fabric->wire(agent).finalise();

    tapestry->remove_fabric(fabric);

    EXPECT_EQ(sinks_on(0), before);
}

TEST_F(ApiStagecraftTest, CreateOrchestratorReturnsUnwiredPrincipalsWithoutATapestry)
{
    const auto orchestrator = MayaFlux::create_orchestrator();

    ASSERT_NE(orchestrator, nullptr);
    const auto lamp = orchestrator->emitter_from(Kakshya::MeshAssemblyLight {}, glm::mat4(1.0F));

    ASSERT_NE(lamp, nullptr);
    EXPECT_EQ(lamp->id(), 0U);
    EXPECT_EQ(orchestrator->fabric(), nullptr);
}

TEST_F(ApiStagecraftTest, ACreatedOrchestratorWiresIntoItsTapestry)
{
    const auto tapestry = MayaFlux::create_tapestry();
    const auto orchestrator = MayaFlux::create_orchestrator(tapestry);

    const auto lamp = orchestrator->emitter_from(Kakshya::MeshAssemblyLight {}, glm::mat4(1.0F));

    ASSERT_NE(orchestrator->fabric(), nullptr);
    EXPECT_EQ(orchestrator->fabric()->get_emitter(lamp->id()), lamp);
}

TEST_F(ApiStagecraftTest, ChoosingAModelWithoutAnOrchestratorAsksNothing)
{
    const auto [assembly, realization, rows] = MayaFlux::orchestrate_chosen_model(nullptr);

    EXPECT_EQ(assembly, nullptr);
    EXPECT_EQ(realization, nullptr);
    EXPECT_TRUE(rows.empty());
}

}
