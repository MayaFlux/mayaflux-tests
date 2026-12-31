#include "../../support/test_metadata.hpp"
#include "gtest/gtest.h"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Kakshya/Source/DynamicSoundStream.hpp"
#include "MayaFlux/Kriya/TapSet.hpp"
#include "MayaFlux/Portal/Forma/Inspect/TapSetInspect.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {

namespace Forma = Portal::Forma;

namespace {

    using Names = std::vector<std::string>;
    using Joins = std::vector<std::pair<std::string, std::string>>;

    std::string tap_set_text(const AccessorTree& tree, std::string_view name)
    {
        const auto found = std::ranges::find(tree.values, name, &Accessor::name);
        return found == tree.values.end() ? "(absent)" : found->text();
    }

    Names tap_set_marks(const AccessorTree& tree)
    {
        Names out;
        const auto diagram = tree.values.front().as<Forma::Diagram>()->read();
        for (const auto& box : diagram ? diagram->boxes : std::vector<Forma::Diagram::Box> {}) {
            if (box.marked && box.marked())
                out.push_back(box.name);
        }
        return out;
    }

    class TapSetTreeTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            const std::vector<double> samples(64UL * block, 0.5);
            stream->write_frames(std::vector<std::span<const double>> { samples }, 0);
        }

        void TearDown() override
        {
            taps.stop();
            for (size_t i = 0; i < taps.tap_count(); ++i)
                taps.sampler(i)->pipeline().end();
            taps = {};
            scheduler->terminate_all_tasks();
        }

        [[nodiscard]] Kriya::TapSetBuilder builder() { return { stream, *manager, scheduler, block }; }

        void tick(int count = 1)
        {
            for (int i = 0; i < count; ++i) {
                scheduler->process_buffer_cycle_tasks();
                scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, block);
            }
        }

        [[nodiscard]] double seconds(double blocks) const { return blocks * block / 48000.0; }

        uint32_t block = Buffers::s_preferred_buffer_size;
        std::shared_ptr<Vruta::TaskScheduler> scheduler = std::make_shared<Vruta::TaskScheduler>(48000);
        std::shared_ptr<Buffers::BufferManager> manager = std::make_shared<Buffers::BufferManager>(2);
        std::shared_ptr<Kakshya::DynamicSoundStream> stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
        Kriya::TapSet taps;
    };

}

TEST_F(TapSetTreeTest, TapsOnOneChannelMeetAndATapOnTwoGoesToBoth)
{
    taps = builder().tap().tap().on_channels({ 0, 1 }).start();
    Joins joins;
    const auto diagram = Forma::taps_diagram(taps.state());
    for (const auto& wire : diagram.wires)
        joins.emplace_back(diagram.boxes[wire.from].name, diagram.boxes[wire.to].name);
    std::ranges::sort(joins);
    EXPECT_EQ(joins,
        (Joins {
            { "DynamicSoundStream", "tap 0" },
            { "DynamicSoundStream", "tap 1" },
            { "tap 0", "channel 0" },
            { "tap 1", "channel 0" },
            { "tap 1", "channel 1" },
        }));
}

TEST_F(TapSetTreeTest, ATapWaitsUntilItsOwnEntryInWhateverOrderTheyWereDeclared)
{
    taps = builder().tap().enters_after(seconds(20)).tap().tap().enters_after(seconds(6)).start();
    const auto tree = Forma::taps_tree(taps.watch());
    const auto now = [&tree](size_t tap) { return tap_set_text(tree.trees[tap], "now"); };
    tick(2);
    EXPECT_EQ(now(0), "waits to enter");
    EXPECT_EQ(now(1), "sounds");
    EXPECT_EQ(now(2), "waits to enter");
    EXPECT_EQ(tap_set_text(tree.trees[0], "at"), "-");
    EXPECT_EQ(tap_set_marks(tree), Names { "tap 1" });

    tick(8);
    EXPECT_EQ(now(0), "waits to enter");
    EXPECT_EQ(now(2), "sounds");
    tick(16);
    EXPECT_EQ(now(0), "sounds");
    EXPECT_EQ(tap_set_marks(tree).size(), 3U);
}

TEST_F(TapSetTreeTest, TheSpeedIsTheRatioItWasGivenAndFollowsAChange)
{
    taps = builder().tap().speed(0.75).level(0.4).tap().speed(2.0).backward().tap().lag(0.01).start();
    const auto tree = Forma::taps_tree(taps.watch());
    EXPECT_EQ(tap_set_text(tree.trees[0], "speed"), "0.75");
    EXPECT_EQ(tap_set_text(tree.trees[0], "level"), "0.4");
    EXPECT_EQ(tap_set_text(tree.trees[1], "speed"), "-2");
    EXPECT_EQ(tap_set_text(tree.trees[2], "speed"), "by its lag");

    taps.speed(0, -1.5);
    taps.level(0, 0.1);
    EXPECT_EQ(tap_set_text(tree.trees[0], "speed"), "-1.5");
    EXPECT_EQ(tap_set_text(tree.trees[0], "level"), "0.1");
}

TEST_F(TapSetTreeTest, StoppedBeforeItEnteredATapIsSilentAndDoesNotWait)
{
    taps = builder().tap().enters_after(1.0).start();
    const auto copy = taps;
    const auto tree = Forma::taps_tree(copy.watch());
    tick(1);
    EXPECT_EQ(tap_set_text(tree.trees[0], "now"), "waits to enter");
    taps.stop();
    EXPECT_EQ(tap_set_text(tree.trees[0], "now"), "is silent");
    EXPECT_EQ(tap_set_text(Forma::taps_tree(taps.watch()).trees[0], "now"), "is silent");
}

TEST_F(TapSetTreeTest, WatchingDoesNotKeepTheTapsAndAnEmptySetHasNothing)
{
    EXPECT_FALSE(Kriya::TapSet {}.watch()());
    EXPECT_TRUE(Kriya::TapSet {}.state().empty());

    auto set = builder().tap().enters_after(100.0).start();
    const std::weak_ptr<Kriya::SamplingPipeline> sampler = set.sampler(0);
    const auto tree = Forma::taps_tree(set.watch());
    set.stop();
    set = {};
    scheduler->terminate_all_tasks();
    EXPECT_TRUE(sampler.expired());
    EXPECT_EQ(tap_set_text(tree.trees[0], "now"), "");
}

}
