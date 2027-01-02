#include "gtest/gtest.h"
#include "../support/test_metadata.hpp"

#include "../support/audio_container.hpp"

#include "MayaFlux/Kakshya/DataProcessor.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationHelper.hpp"

#include <Eigen/Dense>

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using Kakshya::DataVariant;
    using Kakshya::SignalSourceContainer;
    using Yantra::NumericChannels;
    using Yantra::OperationHelper;

    constexpr size_t k_frames = 64;

    std::vector<std::vector<double>> ramps(size_t channels)
    {
        std::vector<std::vector<double>> data(channels, std::vector<double>(k_frames));
        for (size_t ch = 0; ch < channels; ++ch) {
            for (size_t i = 0; i < k_frames; ++i) {
                data[ch][i] = static_cast<double>(ch + 1) * static_cast<double>(i + 1);
            }
        }
        return data;
    }

    void disturb_the_heap()
    {
        std::vector<std::vector<double>> noise;
        for (size_t size : { 2, 8, 16, 64, 128, 256, 1024 }) {
            for (int repeat = 0; repeat < 8; ++repeat) {
                noise.emplace_back(size, -999.0);
            }
        }
    }

    class NumericChannelsContainerTest : public ::testing::TestWithParam<size_t> {
    protected:
        void SetUp() override
        {
            expected = ramps(GetParam());
            container = make_audio_container(expected);
        }

        std::vector<std::vector<double>> expected;
        std::shared_ptr<Kakshya::SoundFileContainer> container;
    };

    INSTANTIATE_TEST_SUITE_P(ChannelCounts, NumericChannelsContainerTest,
        ::testing::Values(1U, 2U, 3U),
        [](const ::testing::TestParamInfo<size_t>& info) {
            return std::to_string(info.param) + "Channels";
        });

    TEST_P(NumericChannelsContainerTest, OneChannelIsReturnedPerContainerChannel)
    {
        const std::shared_ptr<SignalSourceContainer> source = container;
        const NumericChannels channels = OperationHelper::extract_numeric_data(source, false);

        ASSERT_EQ(channels.size(), GetParam());
        for (size_t ch = 0; ch < channels.size(); ++ch) {
            EXPECT_EQ(channels[ch].size(), k_frames);
        }
    }

    TEST_P(NumericChannelsContainerTest, DoubleChannelsAreViewedInTheContainersOwnStorage)
    {
        const std::shared_ptr<SignalSourceContainer> source = container;
        const NumericChannels channels = OperationHelper::extract_numeric_data(source, false);
        const auto& variants = source->get_data();

        ASSERT_EQ(channels.size(), variants.size());
        for (size_t ch = 0; ch < channels.size(); ++ch) {
            EXPECT_EQ(channels[ch].data(), std::get<std::vector<double>>(variants[ch]).data());
        }
    }

    TEST_P(NumericChannelsContainerTest, TheValuesStillMatchAfterTheHeapIsReused)
    {
        const std::shared_ptr<SignalSourceContainer> source = container;
        const NumericChannels channels = OperationHelper::extract_numeric_data(source, false);

        disturb_the_heap();

        ASSERT_EQ(channels.size(), expected.size());
        for (size_t ch = 0; ch < channels.size(); ++ch) {
            EXPECT_EQ(std::vector<double>(channels[ch].begin(), channels[ch].end()), expected[ch]);
        }
    }

    TEST_P(NumericChannelsContainerTest, StructuredExtractionKeepsItsValuesToo)
    {
        Yantra::Datum<std::shared_ptr<SignalSourceContainer>> datum(container);
        auto [channels, info] = OperationHelper::extract_structured_double(datum);

        disturb_the_heap();

        ASSERT_EQ(channels.size(), expected.size());
        for (size_t ch = 0; ch < channels.size(); ++ch) {
            EXPECT_EQ(std::vector<double>(channels[ch].begin(), channels[ch].end()), expected[ch]);
        }
    }

    /** Doubles every sample into the processed data. */
    class DoublingProcessor : public Kakshya::DataProcessor {
    public:
        void on_attach(const std::shared_ptr<SignalSourceContainer>&) override { }
        void on_detach(const std::shared_ptr<SignalSourceContainer>&) override { }
        void process(const std::shared_ptr<SignalSourceContainer>& container) override
        {
            ++runs;
            auto& out = container->get_processed_data();
            out = container->get_data();
            for (auto& variant : out) {
                for (double& sample : std::get<std::vector<double>>(variant)) {
                    sample *= 2.0;
                }
            }
        }
        [[nodiscard]] bool is_processing() const override { return false; }

        int runs { 0 };
    };

    std::vector<float> floats_in(std::span<const float> channel) { return { channel.begin(), channel.end() }; }

    TEST(FloatChannelsTest, FloatsAreViewedAndNothingOfTheSourceChangesWhateverItHolds)
    {
        using Complex = std::complex<float>;
        Yantra::Datum<std::vector<DataVariant>> datum(std::vector<DataVariant> {
            std::vector<float> { 0.1F, -2.0F }, std::vector<double> { 0.1, 1.0e300 }, std::vector<uint32_t> { 7U, 4294967295U },
            std::vector<Complex> { { 3.0F, -4.0F } }, std::vector<glm::vec3> { { 1.0F, 2.0F, 3.0F } }, std::vector<uint8_t> {} });
        const auto before = datum.data;

        const auto [channels, info] = OperationHelper::extract_structured_float(datum);
        ASSERT_EQ(channels.size(), 6U);
        EXPECT_EQ(channels[0].data(), std::get<std::vector<float>>(datum.data[0]).data());
        EXPECT_EQ(floats_in(channels[1]), (std::vector { 0.1F, std::numeric_limits<float>::infinity() }));
        EXPECT_EQ(floats_in(channels[2]), (std::vector { 7.0F, 4294967296.0F }));
        EXPECT_EQ(floats_in(channels[3]), std::vector { 5.0F });
        EXPECT_EQ(floats_in(channels[4]), (std::vector { 1.0F, 2.0F, 3.0F }));
        EXPECT_TRUE(channels[5].empty());
        EXPECT_EQ(datum.data, before) << "elements and their types";
        EXPECT_EQ(info.original_type, std::type_index(typeid(std::vector<DataVariant>)));
    }

    TEST(FloatChannelsTest, ComplexNumbersFoldByTheStrategyInBothExtractions)
    {
        struct Restored {
            Kakshya::ComplexConversionStrategy strategy = OperationHelper::get_complex_conversion_strategy();
            ~Restored() { OperationHelper::set_complex_conversion_strategy(strategy); }
        } const restored;
        using enum Kakshya::ComplexConversionStrategy;
        std::vector<DataVariant> data { std::vector<std::complex<double>> { { 3.0, -4.0 } }, std::vector<std::complex<float>> { { 3.0F, -4.0F } } };
        for (const auto& [strategy, want] : { std::pair { MAGNITUDE, 5.0 }, std::pair { REAL_PART, 3.0 }, std::pair { IMAG_PART, -4.0 }, std::pair { SQUARED_MAGNITUDE, 25.0 } }) {
            OperationHelper::set_complex_conversion_strategy(strategy);
            const auto floats = std::get<0>(OperationHelper::extract_structured_float(data));
            EXPECT_EQ(floats[0].front(), static_cast<float>(want));
            EXPECT_EQ(floats[1].front(), static_cast<float>(want));
            const auto native = std::get<0>(OperationHelper::extract_structured_native(data));
            EXPECT_EQ(std::get<std::span<const double>>(native[0]).front(), want);
            EXPECT_EQ(std::get<std::span<const float>>(native[1]).front(), static_cast<float>(want));
        }
    }

    TEST_P(NumericChannelsContainerTest, AContainerIsProcessedFirstOnlyWhereTheDatumAsksForIt)
    {
        const auto processor = std::make_shared<DoublingProcessor>();
        container->set_default_processor(processor);
        Yantra::Datum<std::shared_ptr<SignalSourceContainer>> datum(container);
        const auto first_of = [&](auto&& extracted) { return std::get<0>(extracted); };

        datum.set_container_processing(false);
        EXPECT_EQ(first_of(OperationHelper::extract_structured_float(datum))[0][1], 2.0F);
        EXPECT_EQ(processor->runs, 0);
        datum.set_container_processing(true);
        EXPECT_EQ(first_of(OperationHelper::extract_structured_float(datum))[0][1], 4.0F);
        const auto native = first_of(OperationHelper::extract_structured_native(datum));
        EXPECT_EQ(std::get<std::span<const double>>(native[0])[1], 4.0);
        EXPECT_EQ(first_of(OperationHelper::extract_structured_double(datum))[0][1], 4.0);
        EXPECT_EQ(processor->runs, 1) << "once is enough for all three";
    }

    TEST_P(NumericChannelsContainerTest, WhatWasReadOfARegionOutlivesTheCallInEveryExtraction)
    {
        Yantra::Datum<Kakshya::Region> datum(Kakshya::Region({ 8, 0 }, { 23, GetParam() - 1 }), container);
        const auto doubles = std::get<0>(OperationHelper::extract_structured_double(datum));
        const auto floats = std::get<0>(OperationHelper::extract_structured_float(datum));
        const auto native = std::get<0>(OperationHelper::extract_structured_native(datum));
        disturb_the_heap();
        ASSERT_FALSE(doubles.empty());
        ASSERT_EQ(floats.size(), doubles.size());
        ASSERT_EQ(native.size(), doubles.size());
        for (size_t ch = 0; ch < doubles.size(); ++ch) {
            const std::vector<double> want(doubles[ch].begin(), doubles[ch].end());
            const auto typed = std::get<std::span<const double>>(native[ch]);
            EXPECT_EQ(std::vector<double>(typed.begin(), typed.end()), want);
            EXPECT_EQ(std::vector<double>(floats[ch].begin(), floats[ch].end()), want);
        }
        Yantra::Datum<Kakshya::RegionGroup> none(Kakshya::RegionGroup {}, container);
        EXPECT_THROW(std::ignore = OperationHelper::extract_structured_float(none), std::runtime_error);
        EXPECT_THROW(std::ignore = OperationHelper::extract_structured_native(none), std::runtime_error);
        Yantra::Datum<Kakshya::Region> lost(Kakshya::Region({ 0, 0 }, { 1, 0 }), std::shared_ptr<SignalSourceContainer> {});
        EXPECT_THROW(std::ignore = OperationHelper::extract_structured_float(lost), std::runtime_error);
    }

    TEST(FloatChannelsTest, AMatrixGivesItsColumnsAsDoublesWould)
    {
        Eigen::MatrixXd matrix(3, 2);
        matrix << 1.5, 2.5, 3.5, 4.5, 5.5, 6.5;
        const auto doubles = std::get<0>(OperationHelper::extract_structured_double(matrix));
        const auto floats = std::get<0>(OperationHelper::extract_structured_float(matrix));
        ASSERT_EQ(floats.size(), doubles.size());
        for (size_t ch = 0; ch < floats.size(); ++ch) {
            EXPECT_EQ(std::vector<double>(floats[ch].begin(), floats[ch].end()), std::vector<double>(doubles[ch].begin(), doubles[ch].end()));
        }
    }

    class NumericChannelsEigenTest : public ::testing::Test { };

    TEST_F(NumericChannelsEigenTest, TwoLiveExtractionsDoNotShareStorage)
    {
        Eigen::MatrixXd first(4, 2);
        first << 1, 5, 2, 6, 3, 7, 4, 8;
        Eigen::MatrixXd second(4, 2);
        second << -1, -5, -2, -6, -3, -7, -4, -8;

        const NumericChannels a = OperationHelper::extract_numeric_data(first);
        const NumericChannels b = OperationHelper::extract_numeric_data(second);

        ASSERT_EQ(a.size(), 2U);
        ASSERT_EQ(b.size(), 2U);
        EXPECT_EQ(std::vector<double>(a[0].begin(), a[0].end()), (std::vector<double> { 1, 2, 3, 4 }));
        EXPECT_EQ(std::vector<double>(a[1].begin(), a[1].end()), (std::vector<double> { 5, 6, 7, 8 }));
        EXPECT_EQ(std::vector<double>(b[0].begin(), b[0].end()), (std::vector<double> { -1, -2, -3, -4 }));
        EXPECT_EQ(std::vector<double>(b[1].begin(), b[1].end()), (std::vector<double> { -5, -6, -7, -8 }));
    }

    TEST_F(NumericChannelsEigenTest, TheValuesSurviveACopyOfTheResult)
    {
        Eigen::MatrixXd matrix(3, 1);
        matrix << 1, 2, 3;

        NumericChannels copy;
        {
            const NumericChannels original = OperationHelper::extract_numeric_data(matrix);
            copy = original;
        }
        disturb_the_heap();

        ASSERT_EQ(copy.size(), 1U);
        EXPECT_EQ(std::vector<double>(copy[0].begin(), copy[0].end()), (std::vector<double> { 1, 2, 3 }));
    }

} // namespace
} // namespace MayaFlux::Test
