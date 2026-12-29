#include "../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "../support/frame_scheduler.hpp"

#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Nexus/Gallery.hpp"
#include "MayaFlux/Nexus/Tapestry.hpp"
#include "MayaFlux/Vruta/EventManager.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kinesis::AABB3D;
    using Nexus::Emitter;
    using Nexus::Expanse;
    using Nexus::Fabric;
    using Nexus::Gallery;
    using Nexus::InfluenceContext;
    using Nexus::Tapestry;

    constexpr uint32_t k_gallery_channel = 1;

    class NexusGalleryTest : public ::testing::Test {
    protected:
        std::shared_ptr<Gallery> make_gallery()
        {
            return std::make_shared<Gallery>(frames.scheduler, events, buffers);
        }

        std::shared_ptr<Emitter> wire_emitter(Fabric& fabric, std::function<void()> then = {})
        {
            auto emitter = std::make_shared<Emitter>([this, then = std::move(then)](const InfluenceContext&) {
                ++fired;
                if (then) {
                    then();
                }
            });
            fabric.wire(emitter).finalise();
            return emitter;
        }

        /** @brief Puts one occupant inside an Expanse whose exit runs @p leaving. */
        static void occupy(Fabric& fabric, std::function<void()> leaving)
        {
            fabric.add_expanse(std::make_shared<Expanse>(
                AABB3D::from_center(glm::vec3(0.0F), glm::vec3(1.0F)),
                [](uint32_t) { },
                [leaving = std::move(leaving)](uint32_t) { leaving(); }));
            auto emitter = std::make_shared<Emitter>();
            emitter->set({ .position = glm::vec3(0.0F) });
            fabric.wire(emitter).finalise();
            fabric.commit();
        }

        void step_frames(uint64_t count)
        {
            for (uint64_t i = 0; i < count; ++i) {
                frames.tick(1);
            }
        }

        [[nodiscard]] size_t audio_buffers() const
        {
            return buffers->get_buffers(Buffers::ProcessingToken::AUDIO_BACKEND, k_gallery_channel).size();
        }

        FrameScheduler frames;
        std::shared_ptr<Vruta::EventManager> events = std::make_shared<Vruta::EventManager>();
        std::shared_ptr<Buffers::BufferManager> buffers = std::make_shared<Buffers::BufferManager>();
        std::shared_ptr<Gallery> gallery = make_gallery();
        int fired {};
    };

    // =========================================================================
    // Keeping what was made
    // =========================================================================

    TEST_F(NexusGalleryTest, ATapestryNobodyHoldsCommitsUntilItIsRemoved)
    {
        auto tapestry = gallery->create_tapestry();
        const std::weak_ptr<Tapestry> watched = tapestry;
        wire_emitter(*tapestry->create_fabric());
        tapestry->commit_every();

        tapestry.reset();
        step_frames(3);
        EXPECT_EQ(fired, 3);

        ASSERT_EQ(gallery->all_tapestries().size(), 1U);
        gallery->remove_tapestry(gallery->all_tapestries().front());
        step_frames(3);

        EXPECT_EQ(fired, 3);
        EXPECT_TRUE(watched.expired());
        EXPECT_TRUE(gallery->all_tapestries().empty());
    }

    TEST_F(NexusGalleryTest, AFabricNobodyHoldsCommitsUntilItIsRemoved)
    {
        auto fabric = gallery->create_fabric("loose");
        const std::weak_ptr<Fabric> watched = fabric;
        wire_emitter(*fabric);
        fabric->commit_every();

        fabric.reset();
        step_frames(3);
        EXPECT_EQ(fired, 3);

        ASSERT_EQ(gallery->loose_fabrics().size(), 1U);
        gallery->remove_fabric(gallery->loose_fabrics().front());
        step_frames(3);

        EXPECT_EQ(fired, 3);
        EXPECT_TRUE(watched.expired());
    }

    TEST_F(NexusGalleryTest, ShutdownReleasesWhatNobodyElseHoldsAndRunsItsExitsOnce)
    {
        auto tapestry = gallery->create_tapestry();
        auto loose = gallery->create_fabric("loose");
        const std::weak_ptr<Tapestry> watched_tapestry = tapestry;
        const std::weak_ptr<Fabric> watched_fabric = loose;
        int exits {};
        occupy(*tapestry->create_fabric(), [&exits] { ++exits; });
        occupy(*loose, [&exits] { ++exits; });
        tapestry.reset();
        loose.reset();
        ASSERT_EQ(exits, 0);

        gallery->shutdown();
        gallery->shutdown();

        EXPECT_EQ(exits, 2);
        EXPECT_TRUE(watched_tapestry.expired());
        EXPECT_TRUE(watched_fabric.expired());
    }

    TEST_F(NexusGalleryTest, RemovingSomeDoesNotDisturbTheOrderOfTheRest)
    {
        std::vector<std::shared_ptr<Tapestry>> made;
        for (int i = 0; i < 6; ++i) {
            made.push_back(gallery->create_tapestry());
        }
        for (const size_t gone : { 0U, 3U, 5U }) {
            gallery->remove_tapestry(made[gone]);
        }
        const auto last = gallery->create_tapestry();

        EXPECT_EQ(gallery->all_tapestries(), (std::vector<std::shared_ptr<Tapestry>> { made[1], made[2], made[4], last }));
    }

    TEST_F(NexusGalleryTest, TheListCanBeWalkedWhileEverythingOnItIsRemoved)
    {
        const std::vector<std::shared_ptr<Tapestry>> held { gallery->create_tapestry(), gallery->create_tapestry(), gallery->create_tapestry() };

        for (const auto& tapestry : gallery->all_tapestries()) {
            gallery->remove_tapestry(tapestry);
        }

        EXPECT_TRUE(gallery->all_tapestries().empty());
        for (const auto& tapestry : held) {
            EXPECT_EQ(tapestry->create_fabric(), nullptr);
        }
    }

    // =========================================================================
    // Removing what is not there
    // =========================================================================

    TEST_F(NexusGalleryTest, RemovingNullOrTheSameOneTwiceLeavesTheRest)
    {
        const auto tapestry = gallery->create_tapestry();
        const auto fabric = gallery->create_fabric("main");
        const auto removed = gallery->create_tapestry();
        gallery->remove_tapestry(removed);

        EXPECT_NO_THROW(gallery->remove_tapestry(nullptr));
        EXPECT_NO_THROW(gallery->remove_fabric(nullptr));
        EXPECT_NO_THROW(gallery->remove_tapestry(removed));

        EXPECT_EQ(gallery->all_tapestries(), (std::vector<std::shared_ptr<Tapestry>> { tapestry }));
        EXPECT_EQ(gallery->loose_fabrics(), (std::vector<std::shared_ptr<Fabric>> { fabric }));
        EXPECT_NE(tapestry->create_fabric(), nullptr);
    }

    TEST_F(NexusGalleryTest, WhatAnotherGalleryMadeIsLeftRunning)
    {
        const auto other = make_gallery();
        const auto tapestry = other->create_tapestry();
        const auto fabric = other->create_fabric("theirs");
        wire_emitter(*fabric);

        gallery->remove_tapestry(tapestry);
        gallery->remove_fabric(fabric);
        gallery->shutdown();
        fabric->commit();

        EXPECT_NE(tapestry->create_fabric(), nullptr);
        EXPECT_EQ(fired, 1);
        EXPECT_EQ(other->all_tapestries().size(), 1U);
        EXPECT_EQ(other->loose_fabrics().size(), 1U);
    }

    TEST_F(NexusGalleryTest, AFabricOfATapestryIsNeitherLooseNorRemovedAsOne)
    {
        const auto tapestry = gallery->create_tapestry();
        const auto fabric = tapestry->create_fabric("woven");
        wire_emitter(*fabric);

        gallery->remove_fabric(fabric);
        fabric->commit();

        EXPECT_TRUE(gallery->loose_fabrics().empty());
        EXPECT_EQ(fired, 1);
        EXPECT_EQ(tapestry->all_fabrics().size(), 1U);
    }

    TEST_F(NexusGalleryTest, RemovingOneOfTwoFabricsWithTheSameNameLeavesTheOther)
    {
        const auto first = gallery->create_fabric("main");
        const auto second = gallery->create_fabric("main");
        ASSERT_NE(first, second);
        wire_emitter(*first);
        wire_emitter(*second);

        gallery->remove_fabric(first);
        first->commit();
        second->commit();

        EXPECT_EQ(fired, 1);
        EXPECT_EQ(gallery->loose_fabrics(), (std::vector<std::shared_ptr<Fabric>> { second }));
    }

    // =========================================================================
    // Fabrics that share an Expanse
    // =========================================================================

    class NexusSharedExpanseTest : public NexusGalleryTest {
    protected:
        void SetUp() override
        {
            const auto one = gallery->create_tapestry();
            const auto two = gallery->create_tapestry();
            held = { one, two };
            fabrics = { gallery->create_fabric("loose"), gallery->create_fabric("loose"),
                one->create_fabric(), two->create_fabric(), two->create_fabric("named") };
            for (const auto& fabric : fabrics) {
                fabric->add_expanse(shared);
            }
        }

        /** @brief An entity of @p fabric, inside the shared Expanse or far from it. */
        static void place(const std::shared_ptr<Fabric>& fabric, bool inside)
        {
            auto emitter = std::make_shared<Emitter>();
            emitter->set({ .position = glm::vec3(inside ? 0.0F : 9.0F) });
            fabric->wire(emitter).finalise();
        }

        void commit_twice()
        {
            for (int round = 0; round < 2; ++round) {
                for (const auto& fabric : fabrics) {
                    fabric->commit();
                }
            }
        }

        int entered {};
        int exited {};
        std::shared_ptr<Expanse> shared = std::make_shared<Expanse>(
            AABB3D::from_center(glm::vec3(0.0F), glm::vec3(1.0F)),
            [this](uint32_t) { ++entered; }, [this](uint32_t) { ++exited; });
        std::vector<std::shared_ptr<Tapestry>> held;
        std::vector<std::shared_ptr<Fabric>> fabrics;
    };

    TEST_F(NexusSharedExpanseTest, AnOccupantOfOneFabricDoesNotLeaveWhenAnotherCommits)
    {
        place(fabrics.front(), true);
        for (size_t i = 1; i < fabrics.size(); ++i) {
            place(fabrics[i], false);
        }

        commit_twice();

        EXPECT_EQ(entered, 1);
        EXPECT_EQ(exited, 0);
        ASSERT_NE(shared->occupants(fabrics.front()->id()), nullptr);
        for (size_t i = 1; i < fabrics.size(); ++i) {
            EXPECT_EQ(shared->occupants(fabrics[i]->id()), nullptr) << i;
        }
    }

    TEST_F(NexusSharedExpanseTest, TheSameEntityIdEntersOncePerFabricAndLeavesOnlyWithItsOwn)
    {
        for (const auto& fabric : fabrics) {
            place(fabric, true);
        }
        commit_twice();
        EXPECT_EQ(entered, static_cast<int>(fabrics.size()));
        EXPECT_EQ(exited, 0);

        fabrics.front()->shutdown();
        held.back()->shutdown();

        EXPECT_EQ(exited, 3);
        EXPECT_EQ(shared->occupied_fabrics().size(), fabrics.size() - 3);
    }

    TEST_F(NexusSharedExpanseTest, RemovedFromATapestryItLeavesThatTapestrysFabricsAndNoOther)
    {
        held.back()->adopt_expanse("zone", shared);
        for (const auto& fabric : fabrics) {
            place(fabric, true);
        }
        commit_twice();

        held.back()->remove_expanse("zone");

        EXPECT_EQ(exited, 2);
        EXPECT_EQ(held.back()->get_expanse("zone"), nullptr);
        EXPECT_EQ(fabrics[3]->get_expanse(shared->id()), nullptr);
        EXPECT_EQ(fabrics[4]->get_expanse(shared->id()), nullptr);
        EXPECT_EQ(fabrics[2]->get_expanse(shared->id()), shared);
        commit_twice();
        EXPECT_EQ(entered, static_cast<int>(fabrics.size()));
        EXPECT_EQ(exited, 2);
    }

    TEST_F(NexusSharedExpanseTest, UnderTwoNamesItStaysUntilTheLastIsRemoved)
    {
        held.back()->adopt_expanse("zone", shared);
        held.back()->adopt_expanse("other", shared);
        place(fabrics[3], true);
        commit_twice();

        held.back()->remove_expanse("nothing");
        held.back()->remove_expanse("zone");
        EXPECT_EQ(exited, 0);
        EXPECT_EQ(fabrics[3]->get_expanse(shared->id()), shared);

        held.back()->remove_expanse("other");
        EXPECT_EQ(exited, 1);
    }

    TEST_F(NexusSharedExpanseTest, ItCanBeRemovedFromItsOwnCrossing)
    {
        held.back()->adopt_expanse("zone", shared);
        shared->add_entry<int>([](const Nexus::CrossingContext&) { return 1; })
            ->add_target([this](const int&) { held.back()->remove_expanse("zone"); });
        place(fabrics[3], true);
        place(fabrics[4], true);

        commit_twice();

        EXPECT_EQ(entered, 1);
        EXPECT_EQ(exited, 1);
        EXPECT_TRUE(shared->occupied_fabrics().empty());
    }

    TEST_F(NexusSharedExpanseTest, ControlsSetWithinReachOnlyTheFabricTheyWereSetOn)
    {
        place(fabrics[0], true);
        place(fabrics[1], false);
        fabrics[1]->commit();
        fabrics[0]->commit();

        fabrics[0]->set_within(*shared, Nexus::EmitterControls { .intensity = 3.0F });
        fabrics[1]->set_within(*shared, Nexus::EmitterControls { .intensity = 5.0F });

        EXPECT_FLOAT_EQ(fabrics[0]->get_emitter(1)->intensity(), 3.0F);
        EXPECT_FLOAT_EQ(fabrics[1]->get_emitter(1)->intensity(), 1.0F);
    }

    // =========================================================================
    // Removal that runs callbacks
    // =========================================================================

    TEST_F(NexusGalleryTest, RemovingATapestryReleasesAFabricAndSinkTheCallerStillHolds)
    {
        const auto tapestry = gallery->create_tapestry();
        const auto fabric = tapestry->create_fabric();
        const auto emitter = std::make_shared<Emitter>();
        const size_t before = audio_buffers();
        emitter->sink_audio(*buffers, k_gallery_channel);
        fabric->wire(emitter).finalise();
        ASSERT_GT(audio_buffers(), before);

        gallery->remove_tapestry(tapestry);

        EXPECT_TRUE(fabric->all_ids().empty());
        EXPECT_EQ(emitter->id(), 0U);
        EXPECT_EQ(audio_buffers(), before);
    }

    TEST_F(NexusGalleryTest, AnExitCanResetThePointerItsFabricIsBeingRemovedThrough)
    {
        auto fabric = gallery->create_fabric("main");
        const std::weak_ptr<Fabric> watched = fabric;
        int exits {};
        occupy(*fabric, [&] {
            ++exits;
            fabric.reset();
        });

        gallery->remove_fabric(fabric);

        EXPECT_EQ(exits, 1);
        EXPECT_EQ(fabric, nullptr);
        EXPECT_TRUE(watched.expired());
    }

    TEST_F(NexusGalleryTest, AnExitThatRemovesItsOwnTapestryAgainRunsOnce)
    {
        const auto tapestry = gallery->create_tapestry();
        int exits {};
        occupy(*tapestry->create_fabric(), [&] {
            ++exits;
            gallery->remove_tapestry(tapestry);
        });

        gallery->remove_tapestry(tapestry);
        gallery->remove_tapestry(tapestry);

        EXPECT_EQ(exits, 1);
    }

    TEST_F(NexusGalleryTest, AScheduledCommitCanRemoveItsOwnTapestryAndAnotherStillCommits)
    {
        const auto first = gallery->create_tapestry();
        const auto second = gallery->create_tapestry();
        int others {};
        wire_emitter(*first->create_fabric(), [&] { gallery->remove_tapestry(first); });
        second->create_fabric()->wire(std::make_shared<Emitter>([&others](const InfluenceContext&) { ++others; })).finalise();
        first->commit_every();
        second->commit_every();

        step_frames(3);

        EXPECT_EQ(fired, 1);
        EXPECT_EQ(others, 3);
        EXPECT_EQ(gallery->all_tapestries(), (std::vector<std::shared_ptr<Tapestry>> { second }));
    }

    // =========================================================================
    // Shutdown
    // =========================================================================

    TEST_F(NexusGalleryTest, ShutdownStopsWhatTheCallerStillHoldsAndTakesNothingMore)
    {
        const auto tapestry = gallery->create_tapestry();
        const auto woven = tapestry->create_fabric();
        const auto loose = gallery->create_fabric("loose");
        wire_emitter(*woven);
        wire_emitter(*loose);
        tapestry->commit_every();
        loose->commit_every();
        step_frames(1);
        ASSERT_EQ(fired, 2);

        gallery->shutdown();
        step_frames(3);

        EXPECT_EQ(fired, 2);
        EXPECT_TRUE(woven->all_ids().empty());
        EXPECT_TRUE(loose->all_ids().empty());
        EXPECT_EQ(gallery->create_tapestry(), nullptr);
        EXPECT_EQ(gallery->create_fabric("late"), nullptr);
        EXPECT_TRUE(gallery->all_tapestries().empty());
        EXPECT_TRUE(gallery->loose_fabrics().empty());
        EXPECT_NO_THROW(gallery->remove_tapestry(tapestry));
        EXPECT_NO_THROW(gallery->remove_fabric(loose));
        EXPECT_NO_THROW(gallery->shutdown());
    }

    TEST_F(NexusGalleryTest, AnExitDuringShutdownCannotAddAnythingThatOutlivesIt)
    {
        const auto tapestry = gallery->create_tapestry();
        std::shared_ptr<Tapestry> late_tapestry;
        std::shared_ptr<Fabric> late_fabric;
        int exits {};
        occupy(*tapestry->create_fabric(), [&] {
            ++exits;
            late_tapestry = gallery->create_tapestry();
            late_fabric = gallery->create_fabric("late");
            gallery->shutdown();
        });

        gallery->shutdown();

        EXPECT_EQ(exits, 1);
        EXPECT_EQ(late_tapestry, nullptr);
        EXPECT_EQ(late_fabric, nullptr);
    }

    TEST_F(NexusGalleryTest, AnExitDuringShutdownCanDropTheNextTapestryInLine)
    {
        const auto first = gallery->create_tapestry();
        auto second = gallery->create_tapestry();
        int first_exits {};
        int second_exits {};
        occupy(*first->create_fabric(), [&] {
            ++first_exits;
            second.reset();
        });
        occupy(*second->create_fabric(), [&second_exits] { ++second_exits; });

        gallery->shutdown();

        EXPECT_EQ(first_exits, 1);
        EXPECT_EQ(second_exits, 1);
    }

    TEST_F(NexusGalleryTest, DestroyingTheGalleryReleasesWhatTheCallerStillHolds)
    {
        const auto tapestry = gallery->create_tapestry();
        const auto loose = gallery->create_fabric("loose");
        int exits {};
        occupy(*tapestry->create_fabric(), [&exits] { ++exits; });
        occupy(*loose, [&exits] { ++exits; });

        gallery.reset();

        EXPECT_EQ(exits, 2);
        EXPECT_TRUE(loose->all_ids().empty());
        EXPECT_EQ(tapestry->create_fabric(), nullptr);
    }

}
}
