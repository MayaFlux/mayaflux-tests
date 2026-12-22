#include "../../support/test_metadata.hpp"

#include "MayaFlux/Buffers/AudioBuffer.hpp"
#include "MayaFlux/Buffers/BufferManager.hpp"
#include "MayaFlux/Kriya/SamplingPipeline.hpp"
#include "MayaFlux/Vruta/Scheduler.hpp"
#include "MayaFlux/Yantra/Workflows/Common/Audio/AudioPlayer.hpp"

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

    TEST(TimeCurveTest, AMapFromAFunctionIsReadAsItIsClampedAndHasNoHandles)
    {
        const auto curve = TimeCurve::of(Kinesis::TimeMap { .fn = [](const double& t) { return t * t - 0.5; } }, 3.0, false);
        EXPECT_EQ(curve.shape, TimeShape::Function);
        EXPECT_TRUE(curve.points.empty());
        EXPECT_FALSE(curve.cycle);
        EXPECT_DOUBLE_EQ(curve.seconds, 3.0);

        const auto unit = curve.unit();
        EXPECT_DOUBLE_EQ(unit(0.0), 0.0);
        EXPECT_NEAR(unit(0.9), 0.31, 1.0e-12);
        EXPECT_NEAR(unit(1.0), 0.5, 1.0e-12);
        EXPECT_DOUBLE_EQ(unit(2.0), 1.0);
    }

    TEST(TimeCurveTest, ALambdaIsAFunctionWithNoNameAndATimeMapKeepsItsOwn)
    {
        int reads = 0;
        const auto counted = TimeCurve::of([&reads](double t) { ++reads; return t / 2.0; }, 1.0);
        EXPECT_EQ(counted.shape, TimeShape::Function);
        EXPECT_TRUE(counted.call.first.empty());
        EXPECT_NEAR(counted.unit()(1.0), 0.5, 1.0e-12);
        EXPECT_EQ(reads, 1);

        const Kinesis::TimeMap held { .fn = [](const double& t) { return 1.0 - t; } };
        const auto direct = TimeCurve::of(held, 1.0, false);
        EXPECT_NEAR(direct.unit()(0.25), 0.75, 1.0e-12);
        EXPECT_FALSE(direct.cycle);
    }

    TEST(TimeCurveTest, AFunctionTakesAnotherShapeWithItsOutlineAndLetsTheMapGo)
    {
        auto curve = TimeCurve::of(Kinesis::TimeMap { .fn = [](const double& t) { return t / 4.0; } }, 2.0, true,
            Reflect::FunctionCall { "quarter", {} });
        EXPECT_EQ(curve.call.first, "quarter");
        const auto copy = curve;
        EXPECT_EQ(copy, curve);

        curve.become(TimeShape::Drawn);
        EXPECT_FALSE(curve.map);
        EXPECT_TRUE(curve.call.first.empty());
        EXPECT_NEAR(curve.unit()(1.0), 0.25, 5.0e-3);

        curve.become(TimeShape::Function);
        EXPECT_EQ(curve.shape, TimeShape::Drawn);

        curve.become(TimeShape::Linear);
        EXPECT_EQ(curve.points.size(), 2U);
    }

    class AudioTapTest : public ::testing::Test {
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

    TEST_F(AudioTapTest, ATapIsMadeSilentOnTheFirstOutputWithTheSourcesSettings)
    {
        EXPECT_FALSE(source->add_tap({ 10, 11 }));
        source->volume = 0.5;
        source->speed = 2.0;

        const auto index = source->add_tap({ 100, 2000 });
        ASSERT_TRUE(index);
        const auto& tap = source->taps[*index];
        EXPECT_DOUBLE_EQ(tap.setting.level, 0.5);
        EXPECT_DOUBLE_EQ(*tap.velocity, 2.0 * k_rate);
        EXPECT_TRUE(tap.setting.loop);
        EXPECT_TRUE(source->tap_routed(0, 0));
        EXPECT_FALSE(source->tap_routed(0, 1));
        EXPECT_FALSE(source->tap_sounding(0));

        source->open_output = nullptr;
        source->samplers.clear();
        source->taps.clear();
        EXPECT_FALSE(source->add_tap({ 0, 100 }));
    }

    TEST_F(AudioTapTest, APlayedTapSoundsItsStretchFromTheStartAndAgainOnRestart)
    {
        source->add_tap({ 1000, 5000 });
        source->play_tap(0);
        tick();
        ASSERT_EQ(heard[0].size(), block);
        EXPECT_NEAR(heard[0].front(), ramp(1000), 1.0e-6);
        EXPECT_NEAR(heard[0].back(), ramp(1000 + block - 1), 1.0e-6);

        tick();
        EXPECT_NEAR(heard[0].front(), ramp(1000 + block), 1.0e-6);
        source->play_tap(0);
        tick();
        EXPECT_NEAR(heard[0].front(), ramp(1000), 1.0e-6);

        source->stop_tap(0);
        EXPECT_FALSE(source->tap_sounding(0));
    }

    TEST_F(AudioTapTest, ATapWithoutLoopEndsAndOneWithItGoesOn)
    {
        source->add_tap({ 0, 2 * block });
        source->add_tap({ 0, 2 * block });
        source->loop_tap(0, false);
        source->play_tap(0);
        source->play_tap(1);
        tick(5);
        EXPECT_FALSE(source->tap_sounding(0));
        EXPECT_TRUE(source->tap_sounding(1));
    }

    TEST_F(AudioTapTest, ReversingTurnsASoundingTapRoundWhereItIs)
    {
        source->add_tap({ 0, k_length });
        source->play_tap(0);
        tick(4);
        const auto before = source->tap_position(0).value();

        source->reverse_tap(0, true);
        tick(2);
        EXPECT_LT(source->tap_position(0).value(), before);
        EXPECT_GT(heard[0].front(), heard[0].back());
    }

    TEST_F(AudioTapTest, MovingAStretchIsHeardFromTheNextBlock)
    {
        source->add_tap({ 0, 4 * block });
        source->play_tap(0);
        tick();
        source->place_tap(0, { 4000, 4000 + 4 * block });
        tick();
        EXPECT_GE(heard[0].front(), ramp(4000) - 1.0e-6);
        EXPECT_DOUBLE_EQ(source->taps[0].range->x, 4000.0);
    }

    TEST_F(AudioTapTest, ASoundingTapIsHeardOnAnOutputAddedToIt)
    {
        source->add_tap({ 1000, 7000 });
        source->play_tap(0);
        tick(2);

        source->route_tap(0, 1, true);
        EXPECT_TRUE(source->tap_routed(0, 1));
        tick(2);
        EXPECT_GT(loudest(1), 0.0);
        EXPECT_EQ(heard[0], heard[1]);

        source->route_tap(0, 0, false);
        tick(2);
        EXPECT_DOUBLE_EQ(loudest(0), 0.0);
        EXPECT_GT(loudest(1), 0.0);
    }

    TEST_F(AudioTapTest, RemovingATapFreesItsSlotAndLeavesTheOthersTheirIds)
    {
        source->add_tap({ 0, 1000 });
        source->add_tap({ 0, 1000 });
        const auto second = source->taps[1].id;
        source->mapped = source->taps[0].id;

        source->remove_tap(0);
        EXPECT_FALSE(source->mapped);
        ASSERT_EQ(source->taps.size(), 1U);
        EXPECT_EQ(source->taps[0].id, second);

        source->add_tap({ 0, 1000 });
        EXPECT_EQ(source->taps[1].seats[0].slot, 0U);
        EXPECT_NE(source->taps[1].id, second);
        EXPECT_EQ(source->tap_of(second), 0U);
    }

    TEST_F(AudioTapTest, ACurveIsReadInPlaceOfTheVelocityAndSaysHowFarItHasGot)
    {
        source->add_tap({ 0, k_length });
        source->play_tap(0);
        tick();
        EXPECT_FALSE(source->tap_elapsed(0));

        auto curve = TimeCurve::of(TimeShape::Freeze, 1.0);
        source->set_tap_curve(0, curve);
        tick(2);
        EXPECT_TRUE(source->tap_sounding(0));
        EXPECT_NEAR(heard[0].front(), ramp(k_length / 2), 1.0e-3);
        EXPECT_NEAR(heard[0].back(), heard[0].front(), 1.0e-9);
        EXPECT_NEAR(source->tap_elapsed(0).value(), static_cast<double>(2 * block) / k_rate, 1.0e-9);

        source->reverse_tap(0, true);
        tick();
        EXPECT_NEAR(heard[0].front(), ramp(k_length / 2), 1.0e-3);

        source->set_tap_curve(0, std::nullopt);
        tick();
        EXPECT_GT(heard[0].front(), heard[0].back());
    }

    TEST_F(AudioTapTest, ACyclingCurveStartsAgainEveryLength)
    {
        source->add_tap({ 0, k_length });
        const double seconds = static_cast<double>(2 * block) / k_rate;
        source->set_tap_curve(0, TimeCurve::of(TimeShape::Linear, 0.05));
        auto curve = source->taps[0].curve.value();
        curve.seconds = seconds;
        curve.cycle = true;
        source->set_tap_curve(0, curve);
        source->play_tap(0);

        tick();
        const auto first = heard[0];
        tick(2);
        EXPECT_NEAR(heard[0].front(), first.front(), 1.0e-6);
        EXPECT_NEAR(heard[0].back(), first.back(), 1.0e-6);
    }

    TEST_F(AudioTapTest, TheMapSubjectReadsAndWritesOneTapUntilItIsGone)
    {
        source->add_tap({ 100, 4900 });
        const auto subject = source->tap_map(source->taps[0].id);
        EXPECT_FALSE(subject.read());
        EXPECT_EQ(subject.range(), (std::pair<uint64_t, uint64_t> { 100, 4900 }));
        EXPECT_DOUBLE_EQ(subject.per_second, k_rate);

        subject.write(TimeCurve::of(TimeShape::PingPong, 0.5));
        ASSERT_TRUE(source->taps[0].curve);
        EXPECT_EQ(subject.read(), source->taps[0].curve);
        const auto [low, high] = subject.side(4000, 4100);
        EXPECT_LE(low, high);

        source->remove_tap(0);
        EXPECT_FALSE(subject.range());
        EXPECT_FALSE(subject.read());
        EXPECT_FALSE(subject.elapsed());
        subject.write(std::nullopt);
    }

    TEST_F(AudioTapTest, ALevelSetWhileATapSoundsIsHeardFromTheNextBlockAndRendered)
    {
        source->add_tap({ 1000, 7000 });
        source->play_tap(0);
        tick();

        source->level_tap(0, 0.25);
        const auto at = source->tap_position(0).value();
        tick();
        EXPECT_DOUBLE_EQ(source->taps[0].setting.level, 0.25);
        EXPECT_NEAR(heard[0].front(), 0.25 * ramp(at), 1.0e-6);

        const auto rendered = source->render_tap(0);
        ASSERT_TRUE(rendered);
        EXPECT_NEAR(rendered->front()[1], 0.25 * ramp(1001), 1.0e-6);

        source->level_tap(5, 2.0);
        EXPECT_DOUBLE_EQ(source->taps[0].setting.level, 0.25);
    }

    TEST_F(AudioTapTest, ATapReadsTheChannelGivenOnEveryOutputAndEachItsOwnWithNone)
    {
        std::vector<double> left(k_length);
        for (uint64_t i = 0; i < k_length; ++i) {
            left[i] = ramp(i);
        }
        const std::vector<double> right(k_length, -0.25);
        source->stream = std::make_shared<Kakshya::DynamicSoundStream>(k_rate, 2);
        source->stream->write_frames(std::vector<std::span<const double>> { left, right }, 0);

        source->add_tap({ 1000, k_length });
        source->route_tap(0, 1, true);
        source->play_tap(0);
        tick();
        EXPECT_GT(heard[0].back(), 0.0);
        EXPECT_DOUBLE_EQ(heard[1].front(), -0.25);
        EXPECT_DOUBLE_EQ(heard[1].back(), -0.25);

        source->channel_tap(0, 1);
        tick();
        EXPECT_DOUBLE_EQ(heard[0].front(), -0.25);
        EXPECT_DOUBLE_EQ(heard[0].back(), -0.25);
        EXPECT_EQ(heard[0], heard[1]);

        source->channel_tap(0, 0);
        tick();
        EXPECT_GT(heard[1].back(), 0.0);
        EXPECT_EQ(heard[0], heard[1]);

        source->channel_tap(0, 2);
        EXPECT_EQ(source->taps[0].setting.source_channel, 0U);

        source->channel_tap(0, std::nullopt);
        tick();
        EXPECT_FALSE(source->taps[0].setting.source_channel);
        EXPECT_GT(heard[0].back(), 0.0);
        EXPECT_DOUBLE_EQ(heard[1].back(), -0.25);
    }

    TEST_F(AudioTapTest, AMapFromAFunctionIsReadInPlaceOfTheVelocityAndShownAsOne)
    {
        source->add_tap({ 0, k_length });
        source->set_tap_curve(0, TimeCurve::of([](double) { return 0.25; }, 1.0));
        source->play_tap(0);
        tick();
        EXPECT_NEAR(heard[0].front(), ramp(k_length / 4), 1.0e-3);
        EXPECT_NEAR(heard[0].back(), heard[0].front(), 1.0e-9);

        const auto shown = source->tap_map(source->taps[0].id).read();
        ASSERT_TRUE(shown);
        EXPECT_EQ(shown->shape, TimeShape::Function);
    }

} // namespace
} // namespace MayaFlux::Test
