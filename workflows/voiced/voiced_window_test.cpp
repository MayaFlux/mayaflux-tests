#include "../../support/forma_rig.hpp"
#include "../../support/test_metadata.hpp"
#include "MayaFlux/Portal/Forma/Forma.hpp"
#include "MayaFlux/Portal/Graphics/ComputePress.hpp"
#include "MayaFlux/Yantra/Workflows/Voiced/VoicedWorkflow.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::system_font, ::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {
    using Yantra::Voiced::VoicedWorkflow;
    using Lane = Yantra::Common::AudioLane;
    using Part = Yantra::Common::AudioPart;

    class VoicedWindowTest : public FormaRigTest {
    protected:
        void SetUp() override
        {
            FormaRigTest::SetUp();
            if (IsSkipped()) return;
            Portal::Graphics::get_render_flow().shutdown();
            ASSERT_TRUE(Portal::Graphics::get_render_flow().initialize());
            Portal::Graphics::get_compute_press().shutdown();
            ASSERT_TRUE(Portal::Graphics::get_compute_press().initialize());
            Yantra::Voiced::VoicedOptions options;
            options.pitch_weights = "data/tensors/none/missing.pt";
            voiced = std::make_unique<VoicedWorkflow>(frames.scheduler, buffer_manager, make_surface("voiced"), options);
        }
        void TearDown() override
        {
            take.reset();
            voiced.reset();
            FormaRigTest::TearDown();
            if (!IsSkipped()) {
                Portal::Graphics::get_compute_press().shutdown();
                Portal::Graphics::get_render_flow().shutdown();
            }
        }
        glm::vec2 at(Lane lane, uint64_t frame, float up) const
        {
            const auto time = voiced->view(take)->area(Part::Time).value();
            const auto box = voiced->view(take)->area(lane).value();
            return { time.min.x + time.width() * static_cast<float>(frame) / 48000.0F, box.min.y + box.height() * up };
        }
        std::unique_ptr<VoicedWorkflow> voiced;
        std::shared_ptr<Yantra::Common::AudioSource> take;
    };

    TEST_F(VoicedWindowTest, TheEdgeKeysReachTheViewThroughAWindowAfterAToolbarButtonWasPressed)
    {
        std::vector<double> samples(48000);
        for (size_t i = 0; i < samples.size(); ++i) samples[i] = 0.5 * std::sin(0.01 * static_cast<double>(i));
        auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
        stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(samples) }, 0);
        take = voiced->add(stream, "take");
        for (int i = 0; i < 2000 && voiced->sources().empty(); ++i) {
            frames.tick(1);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_EQ(voiced->sources().size(), 1U) << "the source did not arrive";
        frames.tick(3);
        voiced->set_editing(take, true);
        frames.tick(3);

        window->move_to_ndc(at(Lane::Spectrogram, 12000, 0.3F));
        window->press(IO::MouseButtons::Right);
        window->move_to_ndc(at(Lane::Spectrogram, 30000, 0.6F));
        window->release(IO::MouseButtons::Right);
        frames.tick(3);
        ASSERT_TRUE(voiced->selection());
        ASSERT_TRUE(voiced->band());
        const auto band = *voiced->band();
        if (const auto box = voiced->toolbar_area("Mark")) {
            window->move_to_ndc(box->center());
            window->press(IO::MouseButtons::Left);
            window->release(IO::MouseButtons::Left);
            frames.tick(3);
        }
        window->move_to_ndc(at(Lane::Spectrogram, 40000, 0.8F));
        frames.tick(1);
        window->key_down(IO::Keys::LShift, IO::Modifiers::Shift);
        window->key_down(IO::Keys::RightBracket, IO::Modifiers::Shift);
        window->key_up(IO::Keys::RightBracket, IO::Modifiers::Shift);
        window->key_up(IO::Keys::LShift, IO::Modifiers::None);
        frames.tick(3);
        EXPECT_EQ(voiced->band()->first, band.first);
        window->key_down(static_cast<IO::Keys>('}'), IO::Modifiers::Shift);
        window->key_up(static_cast<IO::Keys>('}'), IO::Modifiers::Shift);
        frames.tick(3);
        EXPECT_GT(voiced->band()->second, band.second) << "a brace is the upper edge of the band, where Shift ] arrives as one";
        window->key_down(IO::Keys::RightBracket);
        window->key_up(IO::Keys::RightBracket);
        frames.tick(3);
        EXPECT_NEAR(static_cast<double>(voiced->selection()->second), 40000.0, 400.0) << "the later edge, after a button was pressed";
    }

    TEST_F(VoicedWindowTest, ClosingTheWindowHoldsWhatWasInFlightAndLaterCallsWorkInLine)
    {
        const auto tone = [] {
            std::vector<double> samples(48000);
            for (size_t i = 0; i < samples.size(); ++i) samples[i] = 0.5 * std::sin(0.01 * static_cast<double>(i));
            auto stream = std::make_shared<Kakshya::DynamicSoundStream>(48000, 1);
            stream->write_frames(std::vector<std::span<const double>> { std::span<const double>(samples) }, 0);
            return stream;
        };
        const auto first = voiced->add(tone(), "first");
        window->close();
        EXPECT_EQ(voiced->sources(), (std::vector { first })) << "what was being measured is held once the close returns";
        EXPECT_FALSE(first->windows.empty()) << "and it was measured";

        const auto second = voiced->add(tone(), "second");
        EXPECT_EQ(voiced->sources(), (std::vector { first, second })) << "after the close, add holds in line";

        voiced->activate(second);
        voiced->draw_level(0, 0.5, 48000, 0.5);
        const auto made = voiced->apply();
        ASSERT_TRUE(made);
        EXPECT_EQ(made->name, "second edit") << "apply fills its source in line";
        EXPECT_EQ(voiced->sources().size(), 3U);
        EXPECT_EQ(voiced->active(), made);
    }
}
}
