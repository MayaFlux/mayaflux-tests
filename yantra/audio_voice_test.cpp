#include "../support/test_metadata.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Kriya/SamplingPipeline.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"
#include "MayaFlux/Yantra/Workflows/Common/AudioPlayer.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Yantra::Common::AudioSource;
    using Yantra::Common::TimeCurve;
    using Yantra::Common::TimeShape;

    constexpr uint32_t k_rate = 48000;
    constexpr uint64_t k_length = 8192;

    double ramp(uint64_t frame) { return static_cast<double>(frame) / static_cast<double>(k_length); }

    TEST(TimeCurveTest, EachShapePassesThroughItsHandles)
    {
        const auto at = [](TimeShape shape, double t) { return TimeCurve::of(shape, 2.0).unit()(t); };

        EXPECT_NEAR(at(TimeShape::Freeze, 0.0), 0.5, 1.0e-6);
        EXPECT_NEAR(at(TimeShape::Freeze, 5.0), 0.5, 1.0e-6);
        EXPECT_NEAR(at(TimeShape::Linear, 1.0), 0.5, 1.0e-6);
        EXPECT_NEAR(at(TimeShape::Linear, 9.0), 1.0, 1.0e-6);
        EXPECT_NEAR(at(TimeShape::Exponential, 0.0), 0.0, 1.0e-6);
        EXPECT_NEAR(at(TimeShape::Exponential, 2.0), 1.0, 1.0e-6);
        EXPECT_LT(at(TimeShape::Exponential, 1.0), 0.25);
        EXPECT_NEAR(at(TimeShape::Quadratic, 1.0), 0.25, 1.0e-6);
        EXPECT_NEAR(at(TimeShape::Quadratic, 9.0), 1.0, 1.0e-6);
        EXPECT_NEAR(at(TimeShape::PingPong, 0.5), 1.0, 1.0e-6);
        EXPECT_NEAR(at(TimeShape::PingPong, 1.0), 0.0, 1.0e-6);
        EXPECT_NEAR(at(TimeShape::Drawn, 1.0), 0.5, 2.0e-3);
    }

    TEST(TimeCurveTest, PointsAreJoinedStraightOrSmoothlyAndStayInTheUnitRange)
    {
        auto curve = TimeCurve::of(TimeShape::Points, 1.0);
        curve.points = { { 0.0F, 0.0F }, { 0.5F, 1.0F }, { 1.0F, 0.0F } };
        EXPECT_NEAR(curve.unit()(0.25), 0.5, 5.0e-3);
        EXPECT_NEAR(curve.unit()(0.5), 1.0, 5.0e-3);

        curve.smooth = true;
        EXPECT_NEAR(curve.unit()(0.5), 1.0, 5.0e-3);
        EXPECT_GT(curve.unit()(0.25), 0.5);
        for (int i = 0; i <= 100; ++i) {
            const double value = curve.unit()(i / 100.0);
            EXPECT_GE(value, 0.0);
            EXPECT_LE(value, 1.0);
        }
    }

    TEST(TimeCurveTest, TakingPointsOrDrawingKeepsTheOutlineOfTheShapeBefore)
    {
        auto curve = TimeCurve::of(TimeShape::Quadratic, 2.0);
        curve.become(TimeShape::Drawn);
        ASSERT_EQ(curve.drawn.size(), TimeCurve::k_samples);
        EXPECT_NEAR(curve.unit()(1.0), 0.25, 5.0e-3);

        curve.become(TimeShape::Points);
        ASSERT_EQ(curve.points.size(), 5U);
        EXPECT_NEAR(curve.unit()(1.0), 0.25, 5.0e-3);

        curve.become(TimeShape::Freeze);
        EXPECT_EQ(curve.points.size(), 1U);
    }

    TEST(TimeCurveTest, ARangeWrittenWhileTheMapIsHeldMovesIt)
    {
        auto range = std::make_shared<glm::dvec2>(100.0, 200.0);
        const auto map = TimeCurve::of(TimeShape::Linear, 1.0).over(range);
        EXPECT_NEAR(map(0.5), 150.0, 1.0e-6);

        *range = { 1000.0, 3000.0 };
        EXPECT_NEAR(map(0.5), 2000.0, 1.0e-6);
    }

    class AudioVoiceTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            scheduler = std::make_shared<Vruta::TaskScheduler>(k_rate);
            manager = std::make_shared<Buffers::BufferManager>();
            block = Buffers::s_preferred_buffer_size;

            std::vector<double> samples(k_length);
            for (uint64_t i = 0; i < k_length; ++i) {
                samples[i] = ramp(i);
            }
            source = std::make_shared<AudioSource>();
            source->name = "take";
            source->stream = std::make_shared<Kakshya::DynamicSoundStream>(k_rate, 1);
            source->stream->write_frames(std::vector<std::span<const double>> { samples }, 0);
            source->length = k_length;
            source->rate = k_rate;
            source->outputs = 2;
            source->open_output = [this](uint32_t output) {
                auto made = std::make_shared<Kriya::SamplingPipeline>(
                    source->stream, *manager, scheduler, output, static_cast<uint32_t>(block));
                made->capture().on_data_ready([this, output](Kakshya::DataVariant& data, uint32_t) {
                    if (const auto* values = std::get_if<std::vector<double>>(&data)) {
                        heard[output] = *values;
                    }
                });
                made->build();
                return made;
            };
        }

        void TearDown() override
        {
            for (const auto& sampler : source->samplers) {
                if (sampler) {
                    sampler->pipeline().end();
                }
            }
            source.reset();
        }

        void tick(uint32_t count = 1)
        {
            for (uint32_t i = 0; i < count; ++i) {
                scheduler->process_buffer_cycle_tasks();
                scheduler->process_token(Vruta::ProcessingToken::SAMPLE_ACCURATE, block);
            }
        }

        [[nodiscard]] double loudest(uint32_t output) const
        {
            double most = 0.0;
            for (const double value : heard[output]) {
                most = std::max(most, std::abs(value));
            }
            return most;
        }

        uint64_t block {};
        std::shared_ptr<Vruta::TaskScheduler> scheduler;
        std::shared_ptr<Buffers::BufferManager> manager;
        std::shared_ptr<AudioSource> source;
        std::array<std::vector<double>, 2> heard;
    };

    TEST_F(AudioVoiceTest, AVoiceIsMadeSilentOnTheFirstOutputWithTheSourcesSettings)
    {
        EXPECT_FALSE(source->add_voice({ 10, 11 }));
        source->volume = 0.5;
        source->speed = 2.0;

        const auto index = source->add_voice({ 100, 2000 });
        ASSERT_TRUE(index);
        const auto& voice = source->voices[*index];
        EXPECT_DOUBLE_EQ(voice.setting.level, 0.5);
        EXPECT_DOUBLE_EQ(*voice.velocity, 2.0 * k_rate);
        EXPECT_TRUE(voice.setting.loop);
        EXPECT_TRUE(source->voice_routed(0, 0));
        EXPECT_FALSE(source->voice_routed(0, 1));
        EXPECT_FALSE(source->voice_sounding(0));

        source->open_output = nullptr;
        source->samplers.clear();
        source->voices.clear();
        EXPECT_FALSE(source->add_voice({ 0, 100 }));
    }

    TEST_F(AudioVoiceTest, APlayedVoiceSoundsItsStretchFromTheStartAndAgainOnRestart)
    {
        source->add_voice({ 1000, 5000 });
        source->play_voice(0);
        tick();
        ASSERT_EQ(heard[0].size(), block);
        EXPECT_NEAR(heard[0].front(), ramp(1000), 1.0e-6);
        EXPECT_NEAR(heard[0].back(), ramp(1000 + block - 1), 1.0e-6);

        tick();
        EXPECT_NEAR(heard[0].front(), ramp(1000 + block), 1.0e-6);
        source->play_voice(0);
        tick();
        EXPECT_NEAR(heard[0].front(), ramp(1000), 1.0e-6);

        source->stop_voice(0);
        EXPECT_FALSE(source->voice_sounding(0));
    }

    TEST_F(AudioVoiceTest, AVoiceWithoutLoopEndsAndOneWithItGoesOn)
    {
        source->add_voice({ 0, 2 * block });
        source->add_voice({ 0, 2 * block });
        source->loop_voice(0, false);
        source->play_voice(0);
        source->play_voice(1);
        tick(5);
        EXPECT_FALSE(source->voice_sounding(0));
        EXPECT_TRUE(source->voice_sounding(1));
    }

    TEST_F(AudioVoiceTest, ReversingTurnsASoundingVoiceRoundWhereItIs)
    {
        source->add_voice({ 0, k_length });
        source->play_voice(0);
        tick(4);
        const auto before = source->voice_position(0).value();

        source->reverse_voice(0, true);
        tick(2);
        EXPECT_LT(source->voice_position(0).value(), before);
        EXPECT_GT(heard[0].front(), heard[0].back());
    }

    TEST_F(AudioVoiceTest, MovingAStretchIsHeardFromTheNextBlock)
    {
        source->add_voice({ 0, 4 * block });
        source->play_voice(0);
        tick();
        source->place_voice(0, { 4000, 4000 + 4 * block });
        tick();
        EXPECT_GE(heard[0].front(), ramp(4000) - 1.0e-6);
        EXPECT_DOUBLE_EQ(source->voices[0].range->x, 4000.0);
    }

    TEST_F(AudioVoiceTest, ASoundingVoiceIsHeardOnAnOutputAddedToIt)
    {
        source->add_voice({ 1000, 7000 });
        source->play_voice(0);
        tick(2);

        source->route_voice(0, 1, true);
        EXPECT_TRUE(source->voice_routed(0, 1));
        tick(2);
        EXPECT_GT(loudest(1), 0.0);
        EXPECT_EQ(heard[0], heard[1]);

        source->route_voice(0, 0, false);
        tick(2);
        EXPECT_DOUBLE_EQ(loudest(0), 0.0);
        EXPECT_GT(loudest(1), 0.0);
    }

    TEST_F(AudioVoiceTest, RemovingAVoiceFreesItsSlotAndLeavesTheOthersTheirIds)
    {
        source->add_voice({ 0, 1000 });
        source->add_voice({ 0, 1000 });
        const auto second = source->voices[1].id;
        source->mapped = source->voices[0].id;

        source->remove_voice(0);
        EXPECT_FALSE(source->mapped);
        ASSERT_EQ(source->voices.size(), 1U);
        EXPECT_EQ(source->voices[0].id, second);

        source->add_voice({ 0, 1000 });
        EXPECT_EQ(source->voices[1].seats[0].slot, 0U);
        EXPECT_NE(source->voices[1].id, second);
        EXPECT_EQ(source->voice_of(second), 0U);
    }

    TEST_F(AudioVoiceTest, ACurveIsReadInPlaceOfTheVelocityAndSaysHowFarItHasGot)
    {
        source->add_voice({ 0, k_length });
        source->play_voice(0);
        tick();
        EXPECT_FALSE(source->voice_elapsed(0));

        auto curve = TimeCurve::of(TimeShape::Freeze, 1.0);
        source->set_voice_curve(0, curve);
        tick(2);
        EXPECT_TRUE(source->voice_sounding(0));
        EXPECT_NEAR(heard[0].front(), ramp(k_length / 2), 1.0e-3);
        EXPECT_NEAR(heard[0].back(), heard[0].front(), 1.0e-9);
        EXPECT_NEAR(source->voice_elapsed(0).value(), static_cast<double>(2 * block) / k_rate, 1.0e-9);

        source->reverse_voice(0, true);
        tick();
        EXPECT_NEAR(heard[0].front(), ramp(k_length / 2), 1.0e-3);

        source->set_voice_curve(0, std::nullopt);
        tick();
        EXPECT_GT(heard[0].front(), heard[0].back());
    }

    TEST_F(AudioVoiceTest, ACyclingCurveStartsAgainEveryLength)
    {
        source->add_voice({ 0, k_length });
        const double seconds = static_cast<double>(2 * block) / k_rate;
        source->set_voice_curve(0, TimeCurve::of(TimeShape::Linear, 0.05));
        auto curve = source->voices[0].curve.value();
        curve.seconds = seconds;
        curve.cycle = true;
        source->set_voice_curve(0, curve);
        source->play_voice(0);

        tick();
        const auto first = heard[0];
        tick(2);
        EXPECT_NEAR(heard[0].front(), first.front(), 1.0e-6);
        EXPECT_NEAR(heard[0].back(), first.back(), 1.0e-6);
    }

    TEST_F(AudioVoiceTest, TheMapSubjectReadsAndWritesOneVoiceUntilItIsGone)
    {
        source->add_voice({ 100, 4900 });
        const auto subject = source->voice_map(source->voices[0].id);
        EXPECT_FALSE(subject.read());
        EXPECT_EQ(subject.range(), (std::pair<uint64_t, uint64_t> { 100, 4900 }));
        EXPECT_DOUBLE_EQ(subject.per_second, k_rate);

        subject.write(TimeCurve::of(TimeShape::PingPong, 0.5));
        ASSERT_TRUE(source->voices[0].curve);
        EXPECT_EQ(subject.read(), source->voices[0].curve);
        const auto [low, high] = subject.side(4000, 4100);
        EXPECT_LE(low, high);

        source->remove_voice(0);
        EXPECT_FALSE(subject.range());
        EXPECT_FALSE(subject.read());
        EXPECT_FALSE(subject.elapsed());
        subject.write(std::nullopt);
    }

} // namespace
} // namespace MayaFlux::Test
