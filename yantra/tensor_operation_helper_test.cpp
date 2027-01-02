#include "MayaFlux/Yantra/ComputeOperation.hpp"
#include "MayaFlux/Yantra/OperationSpec/OperationHelper.hpp"

#include <gtest/gtest.h>
#include "../support/test_metadata.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    using namespace Yantra;
    using Kakshya::DataDimension;
    using Kakshya::TensorContainer;
    using Kakshya::TensorData;
    using Kakshya::TensorDType;
    using Kakshya::TensorSpec;
    using Role = DataDimension::Role;
    using TensorPtr = std::shared_ptr<TensorContainer>;
    using Channels = std::vector<std::vector<double>>;

    template <typename T>
    TensorPtr tensor_of(const std::vector<T>& values, std::vector<uint64_t> shape,
        std::vector<DataDimension> axes = {})
    {
        auto data = TensorData::from_values<T>(values, std::move(shape), "t");
        auto container = std::make_shared<TensorContainer>(std::move(*data));
        if (!axes.empty()) {
            container->insert().set_axes(std::move(axes));
        }
        return container;
    }

    std::vector<float> iota_floats(size_t count)
    {
        std::vector<float> values(count);
        for (size_t i = 0; i < count; ++i) {
            values[i] = static_cast<float>(i);
        }
        return values;
    }

    Channels copied(const NumericChannels& channels)
    {
        Channels result;
        for (const auto& channel : channels) {
            result.emplace_back(channel.begin(), channel.end());
        }
        return result;
    }

    std::vector<Role> roles_of(const TensorContainer& container)
    {
        std::vector<Role> roles;
        for (const auto& dimension : container.get_data().spec().dimensions()) {
            roles.push_back(dimension.role);
        }
        return roles;
    }

    struct ComplexStrategyGuard {
        explicit ComplexStrategyGuard(Kakshya::ComplexConversionStrategy strategy)
        {
            OperationHelper::set_complex_conversion_strategy(strategy);
        }
        ~ComplexStrategyGuard()
        {
            OperationHelper::set_complex_conversion_strategy(Kakshya::ComplexConversionStrategy::MAGNITUDE);
        }
        ComplexStrategyGuard(const ComplexStrategyGuard&) = delete;
        ComplexStrategyGuard& operator=(const ComplexStrategyGuard&) = delete;
        ComplexStrategyGuard(ComplexStrategyGuard&&) = delete;
        ComplexStrategyGuard& operator=(ComplexStrategyGuard&&) = delete;
    };

    class DoublingOperation final : public ComputeOperation<TensorPtr> {
    public:
        [[nodiscard]] OperationType get_operation_type() const override { return OperationType::TRANSFORMER; }

    protected:
        output_type operation_function(const input_type& input) override
        {
            auto owned = input;
            auto [channels, info] = OperationHelper::extract_structured_double(owned);
            Channels doubled;
            for (const auto& channel : channels) {
                doubled.emplace_back(channel.begin(), channel.end());
                for (auto& value : doubled.back()) {
                    value *= 2.0;
                }
            }
            return convert_result(doubled, info);
        }
    };

}

// ---- extraction ----------------------------------------------------------------------

TEST(TensorOperationExtractionTest, ANullContainerIsRefused)
{
    EXPECT_THROW(OperationHelper::extract_numeric_data(TensorPtr {}), std::invalid_argument);
    EXPECT_THROW(OperationHelper::extract_tensor_data(TensorPtr {}), std::invalid_argument);
}

TEST(TensorOperationExtractionTest, ARankOneTensorIsOneChannel)
{
    const auto channels = OperationHelper::extract_numeric_data(tensor_of<float>({ 1.5F, -2.0F, 3.0F }, { 3 }));

    EXPECT_EQ(copied(channels), (Channels { { 1.5, -2.0, 3.0 } }));
}

TEST(TensorOperationExtractionTest, TheChannelAxisSplitsTheTensorAndEachChannelKeepsCOrder)
{
    const auto container = tensor_of(iota_floats(6), { 3, 2 }, { DataDimension::time(3), DataDimension::channel(2) });

    const auto channels = OperationHelper::extract_numeric_data(container);

    EXPECT_EQ(copied(channels), (Channels { { 0, 2, 4 }, { 1, 3, 5 } }));
}

TEST(TensorOperationExtractionTest, AChannelAxisInTheMiddleKeepsTheOuterAxisFirst)
{
    const auto container = tensor_of(iota_floats(12), { 2, 3, 2 },
        { DataDimension::time(2), DataDimension::channel(3), DataDimension::spatial(2, 'x') });

    const auto channels = OperationHelper::extract_numeric_data(container);

    EXPECT_EQ(copied(channels), (Channels { { 0, 1, 6, 7 }, { 2, 3, 8, 9 }, { 4, 5, 10, 11 } }));
}

TEST(TensorOperationExtractionTest, AChannelAxisFirstGivesContiguousChannels)
{
    const auto container = tensor_of(iota_floats(6), { 2, 3 }, { DataDimension::channel(2), DataDimension::time(3) });

    EXPECT_EQ(copied(OperationHelper::extract_numeric_data(container)), (Channels { { 0, 1, 2 }, { 3, 4, 5 } }));
}

TEST(TensorOperationExtractionTest, ATensorWithNoChannelAxisIsOneChannelOfEveryElement)
{
    const auto channels = OperationHelper::extract_numeric_data(tensor_of(iota_floats(6), { 2, 3 }));

    EXPECT_EQ(copied(channels), (Channels { { 0, 1, 2, 3, 4, 5 } }));
}

TEST(TensorOperationExtractionTest, TwoChannelAxesAreAmbiguousAndRefused)
{
    const auto container = tensor_of(iota_floats(4), { 2, 2 }, { DataDimension::channel(2), DataDimension::channel(2) });

    EXPECT_THROW(OperationHelper::extract_numeric_data(container), std::invalid_argument);
}

TEST(TensorOperationExtractionTest, AStridedLayoutIsReadThroughItsStrides)
{
    auto spec = TensorSpec::contiguous(TensorDType::of<float>(), { 2, 3 });
    spec.strides = { 1, 2 };
    const auto source = iota_floats(6);
    auto data = TensorData::from_bytes(spec, std::as_bytes(std::span<const float>(source)));
    ASSERT_TRUE(data.has_value());
    const auto container = std::make_shared<TensorContainer>(std::move(*data));

    EXPECT_EQ(copied(OperationHelper::extract_numeric_data(container)), (Channels { { 0, 2, 4, 1, 3, 5 } }));
}

TEST(TensorOperationExtractionTest, IntegerElementsConvertExactlyIncludingNegatives)
{
    EXPECT_EQ(copied(OperationHelper::extract_numeric_data(tensor_of<int16_t>({ -3, 0, 32767 }, { 3 }))),
        (Channels { { -3, 0, 32767 } }));
    EXPECT_EQ(copied(OperationHelper::extract_numeric_data(tensor_of<uint8_t>({ 0, 128, 255 }, { 3 }))),
        (Channels { { 0, 128, 255 } }));
}

TEST(TensorOperationExtractionTest, ADoubleTensorIsStillCopiedSoTheSourceIsNeverWrittenThrough)
{
    const auto container = tensor_of<double>({ 1.0, 2.0, 3.0 }, { 3 });

    auto channels = OperationHelper::extract_numeric_data(container);
    ASSERT_EQ(channels.size(), 1U);
    channels[0][0] = 99.0;

    const auto view = container->view();
    ASSERT_TRUE(view.has_value());
    EXPECT_EQ(view->as<double>()[0], 1.0);
}

TEST(TensorOperationExtractionTest, TwoExtractionsOfOneTensorDoNotShareStorage)
{
    const auto container = tensor_of(iota_floats(4), { 4 });

    auto first = OperationHelper::extract_numeric_data(container);
    auto second = OperationHelper::extract_numeric_data(container);
    first[0][0] = 7.0;

    EXPECT_EQ(second[0][0], 0.0);
}

TEST(TensorOperationExtractionTest, ComplexElementsFollowTheComplexStrategy)
{
    const auto container = tensor_of<std::complex<float>>({ { 3.F, 4.F }, { 0.F, 1.F } }, { 2 });

    EXPECT_EQ(copied(OperationHelper::extract_numeric_data(container)), (Channels { { 5, 1 } }));
    {
        const ComplexStrategyGuard guard(Kakshya::ComplexConversionStrategy::REAL_PART);
        EXPECT_EQ(copied(OperationHelper::extract_numeric_data(container)), (Channels { { 3, 0 } }));
    }
    {
        const ComplexStrategyGuard guard(Kakshya::ComplexConversionStrategy::IMAG_PART);
        EXPECT_EQ(copied(OperationHelper::extract_numeric_data(container)), (Channels { { 4, 1 } }));
    }
    {
        const ComplexStrategyGuard guard(Kakshya::ComplexConversionStrategy::SQUARED_MAGNITUDE);
        EXPECT_EQ(copied(OperationHelper::extract_numeric_data(container)), (Channels { { 25, 1 } }));
    }
}

TEST(TensorOperationExtractionTest, ADatumCarryingATensorExtractsLikeTheContainer)
{
    TensorContainerIO input { tensor_of(iota_floats(6), { 3, 2 }, { DataDimension::time(3), DataDimension::channel(2) }) };

    auto [channels, info] = OperationHelper::extract_structured_double(input);

    EXPECT_EQ(copied(channels), (Channels { { 0, 2, 4 }, { 1, 3, 5 } }));
    EXPECT_EQ(info.dimensions.size(), 2U);
}

// ---- reconstruction ------------------------------------------------------------------

TEST(TensorOperationFloatTest, EveryLayoutGivesTheChannelsDoublesGiveAndViewsThoseThatLieTogether)
{
    struct Case {
        TensorPtr tensor;
        bool viewed;
    };
    const std::vector<Case> cases {
        { tensor_of(iota_floats(12), { 2, 3, 2 }, { DataDimension::time(2), DataDimension::channel(3), DataDimension::spatial(2, 'x') }), false },
        { tensor_of(iota_floats(12), { 3, 4 }, { DataDimension::channel(3), DataDimension::time(4) }), true },
        { tensor_of(iota_floats(12), { 1, 3, 4 }, { DataDimension::instance(1), DataDimension::channel(3), DataDimension::time(4) }), true },
        { tensor_of(iota_floats(12), { 12, 1 }, { DataDimension::time(12), DataDimension::channel(1) }), true },
        { tensor_of(iota_floats(12), { 3, 4 }), true },
        { tensor_of<int16_t>({ -3, 2, 300, -400 }, { 2, 2 }), false },
        { tensor_of<double>({ 0.25, -1.5, 8.0 }, { 3 }), false },
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        Yantra::Datum<TensorPtr> datum(cases[i].tensor);
        const auto doubles = std::get<0>(OperationHelper::extract_structured_double(datum));
        const auto [floats, info] = OperationHelper::extract_structured_float(datum);
        Channels widened;
        for (const auto& channel : floats) {
            widened.emplace_back(channel.begin(), channel.end());
        }
        EXPECT_EQ(widened, copied(doubles));
        const auto view = cases[i].tensor->view()->template as<float>();
        EXPECT_EQ(!view.empty() && floats[0].data() == view.data(), cases[i].viewed);
        EXPECT_EQ(info.dimensions.size(), datum.dimensions.size());
    }
}

TEST(TensorOperationFloatTest, WhatDoublesRefuseIsRefusedAndNoElementsAreNoChannels)
{
    const auto two = tensor_of(iota_floats(4), { 2, 2 }, { DataDimension::channel(2), DataDimension::channel(2) });
    EXPECT_THROW(OperationHelper::extract_tensor_floats(two->get_data()), std::invalid_argument);
    TensorPtr none;
    EXPECT_THROW(std::ignore = OperationHelper::extract_structured_float(none), std::invalid_argument);
    EXPECT_TRUE(OperationHelper::extract_tensor_floats(TensorContainer(Kakshya::TensorSpec::contiguous(Kakshya::TensorDType::of<float>(), { 0 })).get_data()).empty());

    const auto complex = tensor_of<std::complex<float>>({ { 3.0F, 4.0F }, { 0.0F, -2.0F } }, { 2 });
    const ComplexStrategyGuard guard(Kakshya::ComplexConversionStrategy::IMAG_PART);
    const auto parts = OperationHelper::extract_tensor_floats(complex->get_data());
    EXPECT_EQ(std::vector<float>(parts[0].begin(), parts[0].end()), (std::vector { 4.0F, -2.0F }));
}

TEST(TensorOperationReconstructionTest, ChannelsOfDifferentLengthAreRefused)
{
    EXPECT_THROW(OperationHelper::tensor_from_channels({ { 1, 2, 3 }, { 1, 2 } }, DataStructureInfo {}),
        std::runtime_error);
}

TEST(TensorOperationReconstructionTest, NothingToHoldIsRefusedWhetherNoChannelsOrEmptyOnes)
{
    EXPECT_THROW(OperationHelper::tensor_from_channels({}, DataStructureInfo {}), std::runtime_error);
    EXPECT_THROW(OperationHelper::tensor_from_channels({ {}, {} }, DataStructureInfo {}), std::runtime_error);
}

TEST(TensorOperationReconstructionTest, AResultIsADenseFloat64Tensor)
{
    const auto result = OperationHelper::tensor_from_channels({ { 1, 2, 3 } }, DataStructureInfo {});

    ASSERT_TRUE(result);
    EXPECT_TRUE(result->get_data().spec().dtype.is<double>());
    EXPECT_TRUE(result->get_data().spec().is_contiguous());
}

TEST(TensorOperationReconstructionTest, OneChannelWithNoStructureIsRankOne)
{
    const auto result = OperationHelper::tensor_from_channels({ { 1, 2, 3 } }, DataStructureInfo {});

    ASSERT_TRUE(result);
    EXPECT_EQ(result->get_data().spec().shape, (std::vector<uint64_t> { 3 }));
    EXPECT_EQ(roles_of(*result), (std::vector<Role> { Role::TIME }));
}

TEST(TensorOperationReconstructionTest, SeveralChannelsWithNoStructureAreChannelsByLength)
{
    const auto result = OperationHelper::tensor_from_channels({ { 1, 2, 3 }, { 4, 5, 6 } }, DataStructureInfo {});

    ASSERT_TRUE(result);
    EXPECT_EQ(result->get_data().spec().shape, (std::vector<uint64_t> { 2, 3 }));
    EXPECT_EQ(roles_of(*result), (std::vector<Role> { Role::CHANNEL, Role::TIME }));
    EXPECT_EQ(result->get_data().to_vector<double>(), (std::vector<double> { 1, 2, 3, 4, 5, 6 }));
}

TEST(TensorOperationReconstructionTest, ExtractionAndReconstructionInvertEachOtherWithTheChannelAxisInTheMiddle)
{
    auto source = tensor_of(iota_floats(12), { 2, 3, 2 },
        { DataDimension::time(2), DataDimension::channel(3), DataDimension::spatial(2, 'x') });
    auto [channels, info] = OperationHelper::extract_structured_double(source);

    const auto rebuilt = OperationHelper::tensor_from_channels(copied(channels), info);

    ASSERT_TRUE(rebuilt);
    EXPECT_EQ(rebuilt->get_data().spec().shape, source->get_data().spec().shape);
    EXPECT_EQ(roles_of(*rebuilt), roles_of(*source));
    EXPECT_EQ(rebuilt->get_data().to_vector<double>(), (std::vector<double> { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 }));
}

TEST(TensorOperationReconstructionTest, AResultOfAnotherLengthStillHoldsEveryChannelIntact)
{
    auto source = tensor_of(iota_floats(8), { 4, 2 }, { DataDimension::time(4), DataDimension::channel(2) });
    auto [channels, info] = OperationHelper::extract_structured_double(source);
    ASSERT_EQ(channels.size(), 2U);

    const auto rebuilt = OperationHelper::tensor_from_channels(Channels { { 10, 20 }, { 30, 40 } }, info);

    ASSERT_TRUE(rebuilt);
    EXPECT_EQ(copied(OperationHelper::extract_numeric_data(rebuilt)), (Channels { { 10, 20 }, { 30, 40 } }));
}

// ---- inside a ComputeOperation -------------------------------------------------------

TEST(TensorOperationPipelineTest, ATensorGoesInAndATensorComesOutWithItsShapeAndAxes)
{
    const auto source = tensor_of(iota_floats(6), { 3, 2 }, { DataDimension::time(3), DataDimension::channel(2) });
    DoublingOperation operation;

    const auto result = operation.apply_operation(TensorContainerIO { source });

    ASSERT_TRUE(result.data);
    EXPECT_EQ(result.data->get_data().spec().shape, (std::vector<uint64_t> { 3, 2 }));
    EXPECT_EQ(roles_of(*result.data), (std::vector<Role> { Role::TIME, Role::CHANNEL }));
    EXPECT_EQ(result.data->get_data().to_vector<double>(), (std::vector<double> { 0, 2, 4, 6, 8, 10 }));
}

TEST(TensorOperationPipelineTest, TheSourceTensorIsLeftUntouched)
{
    const auto source = tensor_of(iota_floats(4), { 4 });
    DoublingOperation operation;

    (void)operation.apply_operation(TensorContainerIO { source });

    EXPECT_EQ(source->get_data().to_vector<float>(), (std::vector<float> { 0, 1, 2, 3 }));
}

}
