#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Executors/Audio/WordPairMap.hpp"
#include "MayaFlux/Yantra/Executors/SharedSeries.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Portal::Graphics::WordPairOp;
    using Yantra::GpuBufferBinding;
    using Yantra::SharedSeries;
    using Yantra::WordPairExecutionContext;

    constexpr auto k_shared_series_word = GpuBufferBinding::ElementType::VEC2_U32;
    constexpr uint32_t k_result = 2;

    std::unique_ptr<WordPairExecutionContext> make_owner()
    {
        const auto spec = Yantra::word_pair_map_spec(WordPairOp::Mul);
        return std::make_unique<WordPairExecutionContext>(
            Yantra::config_from_spec(spec), Yantra::bindings_from_spec(spec), false, "SharedSeries");
    }

    template <typename Fixture>
    class SharedSeriesGpuTest : public Fixture { };

    using SharedSeriesHardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(SharedSeriesGpuTest, SharedSeriesHardwareOptions);

    TYPED_TEST(SharedSeriesGpuTest, NothingIsReportedWhereNoBufferExists)
    {
        auto owner = make_owner();
        SharedSeries follow(0, k_result);

        EXPECT_FALSE(follow.changed(*owner, 4).has_value());
    }

    TYPED_TEST(SharedSeriesGpuTest, ABufferIsReportedOnceAndAgainOnlyWhenReplaced)
    {
        auto owner = make_owner();
        SharedSeries follow(0, k_result);
        owner->ensure_shared_buffer(0, k_result, 16, k_shared_series_word);

        const auto first = follow.changed(*owner, 4);
        ASSERT_TRUE(first.has_value());
        EXPECT_EQ(first->address, owner->shared_buffer_address(0, k_result));
        EXPECT_NE(first->address, 0U);
        EXPECT_FALSE(follow.changed(*owner, 4).has_value());

        owner->ensure_shared_buffer(0, k_result, 8, k_shared_series_word);
        EXPECT_FALSE(follow.changed(*owner, 4).has_value());

        owner->ensure_shared_buffer(0, k_result, 4096, k_shared_series_word);
        const auto grown = follow.changed(*owner, 4);
        ASSERT_TRUE(grown.has_value());
        EXPECT_EQ(grown->address, owner->shared_buffer_address(0, k_result));
        EXPECT_FALSE(follow.changed(*owner, 4).has_value());
    }

    TYPED_TEST(SharedSeriesGpuTest, ResetReportsTheSameBufferAgain)
    {
        auto owner = make_owner();
        SharedSeries follow(0, k_result);
        owner->ensure_shared_buffer(0, k_result, 16, k_shared_series_word);

        ASSERT_TRUE(follow.changed(*owner, 4).has_value());
        follow.reset();
        EXPECT_TRUE(follow.changed(*owner, 4).has_value());
    }

    TYPED_TEST(SharedSeriesGpuTest, AReplacedBufferLivesAsLongAsTheSourceHoldingItAndNoLonger)
    {
        auto owner = make_owner();
        SharedSeries follow(0, k_result);
        owner->ensure_shared_buffer(0, k_result, 16, k_shared_series_word);

        auto old_source = follow.changed(*owner, 4);
        ASSERT_TRUE(old_source.has_value());
        const std::weak_ptr<const void> watch = old_source->hold;

        owner->ensure_shared_buffer(0, k_result, 4096, k_shared_series_word);
        EXPECT_FALSE(watch.expired());

        old_source.reset();
        EXPECT_TRUE(watch.expired());
    }

    TYPED_TEST(SharedSeriesGpuTest, ASlotIsFollowedThroughReplacementAndPastItsOwner)
    {
        SharedSeries nothing { Yantra::SharedSlot {} };
        EXPECT_FALSE(nothing.changed(4).has_value());

        auto owner = make_owner();
        owner->ensure_shared_buffer(0, k_result, 16, k_shared_series_word);
        SharedSeries follow { owner->shared_slot(0, k_result) };

        ASSERT_TRUE(follow.changed(4, 2).has_value());
        EXPECT_FALSE(follow.changed(4, 2).has_value());

        owner->ensure_shared_buffer(0, k_result, 4096, k_shared_series_word);
        const auto grown = follow.changed(4, 2);
        ASSERT_TRUE(grown.has_value());
        EXPECT_EQ(grown->address, owner->shared_buffer_address(0, k_result));

        const uint64_t address = grown->address;
        owner.reset();
        follow.reset();
        const auto after = follow.changed(4, 2);
        ASSERT_TRUE(after.has_value());
        EXPECT_EQ(after->address, address);
    }

    TYPED_TEST(SharedSeriesGpuTest, ASharedTensorIsReadFromTheBufferItHoldsEvenPastItsOwner)
    {
        EXPECT_EQ(Yantra::shared_tensor(Yantra::SharedSlot {}), nullptr);

        auto owner = make_owner();
        owner->ensure_shared_buffer(0, k_result, 6, k_shared_series_word);
        const std::vector<double> sent { 1.0, -2.0, 3.0, -4.0, 5.0, -6.0 };
        owner->upload_shared_raw(0, k_result, reinterpret_cast<const uint8_t*>(sent.data()), sent.size() * sizeof(double));

        EXPECT_EQ(Yantra::shared_tensor(*owner, 0, k_result, { 7 }), nullptr);
        const auto held = Yantra::shared_tensor(*owner, 0, k_result, { 2, 3 }, "held");
        ASSERT_NE(held, nullptr);
        EXPECT_TRUE(held->is_held());
        EXPECT_EQ(held->device_address(), owner->shared_buffer_address(0, k_result));
        EXPECT_EQ(held->get_total_elements(), 6U);

        owner->ensure_shared_buffer(0, k_result, 4096, k_shared_series_word);
        owner.reset();

        EXPECT_EQ(held->get_data().template to_vector<double>(), sent);
    }

    TYPED_TEST(SharedSeriesGpuTest, ATensorThatIsPartOfABufferStartsWhereItIsAndReadsOnlyThat)
    {
        auto owner = make_owner();
        owner->ensure_shared_buffer(0, k_result, 6, k_shared_series_word);
        const std::vector<double> sent { 1.0, -2.0, 3.0, -4.0, 5.0, -6.0 };
        owner->upload_shared_raw(0, k_result, reinterpret_cast<const uint8_t*>(sent.data()), sent.size() * sizeof(double));

        const auto tail = Yantra::shared_tensor(*owner, 0, k_result, { 2, 2 }, "tail", 2);
        ASSERT_NE(tail, nullptr);
        EXPECT_EQ(tail->device_address(), owner->shared_buffer_address(0, k_result) + 2 * sizeof(double));
        EXPECT_EQ(tail->get_data().template to_vector<double>(), (std::vector<double> { 3.0, -4.0, 5.0, -6.0 }));

        const auto rest = Yantra::shared_tensor(*owner, 0, k_result, {}, "rest", 4);
        ASSERT_NE(rest, nullptr);
        EXPECT_EQ(rest->get_total_elements(), 2U);
        EXPECT_EQ(rest->get_data().template to_vector<double>(), (std::vector<double> { 5.0, -6.0 }));

        EXPECT_EQ(Yantra::shared_tensor(*owner, 0, k_result, { 5 }, "past", 2), nullptr);
        EXPECT_EQ(Yantra::shared_tensor(*owner, 0, k_result, {}, "beyond", 7), nullptr);
    }

    TYPED_TEST(SharedSeriesGpuTest, ASourceOutlivesItsOwner)
    {
        auto owner = make_owner();
        SharedSeries follow(0, k_result);
        owner->ensure_shared_buffer(0, k_result, 16, k_shared_series_word);

        const auto source = follow.changed(*owner, 4);
        ASSERT_TRUE(source.has_value());
        const uint64_t address = source->address;
        const std::weak_ptr<const void> watch = source->hold;

        owner.reset();

        EXPECT_FALSE(watch.expired());
        EXPECT_EQ(source->address, address);
    }

    TYPED_TEST(SharedSeriesGpuTest, TheDeclaredElementTypeIsTheFormatAndAnUnreadableOneGivesNothing)
    {
        auto owner = make_owner();
        owner->ensure_shared_buffer(0, k_result, 16, k_shared_series_word);
        owner->ensure_shared_buffer(0, 3, 16, GpuBufferBinding::ElementType::FLOAT32);
        owner->ensure_shared_buffer(0, 4, 16, GpuBufferBinding::ElementType::UINT32);

        EXPECT_EQ(Yantra::shared_series(*owner, 0, k_result, 16).format, Kakshya::GpuDataFormat::VEC2_U32);
        EXPECT_EQ(Yantra::shared_series(*owner, 0, 3, 16).format, Kakshya::GpuDataFormat::FLOAT32);
        EXPECT_FALSE(Yantra::shared_series(*owner, 0, 4, 16));
        EXPECT_FALSE(Yantra::shared_series(*owner, 0, 9, 16));
    }

    TYPED_TEST(SharedSeriesGpuTest, AShapeLargerThanTheBufferOrWithNothingInItIsRefused)
    {
        auto owner = make_owner();
        owner->ensure_shared_buffer(0, k_result, 16, k_shared_series_word);
        const size_t held = owner->shared_buffer_info(0, k_result)->element_count;

        EXPECT_TRUE(Yantra::shared_series(*owner, 0, k_result, held / 4, 4));
        EXPECT_FALSE(Yantra::shared_series(*owner, 0, k_result, held / 4 + 1, 4));
        EXPECT_FALSE(Yantra::shared_series(*owner, 0, k_result, held + 1));
        EXPECT_FALSE(Yantra::shared_series(*owner, 0, k_result, 0));
        EXPECT_FALSE(Yantra::shared_series(*owner, 0, k_result, 4, 0));
        EXPECT_FALSE(Yantra::shared_series(*owner, 0, k_result, std::numeric_limits<size_t>::max(), 4));
    }

    TYPED_TEST(SharedSeriesGpuTest, ANewShapeOfTheSameBufferIsReportedOnce)
    {
        auto owner = make_owner();
        SharedSeries follow(0, k_result);
        owner->ensure_shared_buffer(0, k_result, 16, k_shared_series_word);

        ASSERT_TRUE(follow.changed(*owner, 4).has_value());
        const auto longer = follow.changed(*owner, 8);
        ASSERT_TRUE(longer.has_value());
        EXPECT_EQ(longer->records, 8U);
        const auto table = follow.changed(*owner, 4, 2);
        ASSERT_TRUE(table.has_value());
        EXPECT_EQ(table->width, 2U);
        EXPECT_FALSE(follow.changed(*owner, 4, 2).has_value());
        EXPECT_FALSE(follow.changed(*owner, 1000000).has_value());
        EXPECT_FALSE(follow.changed(*owner, 4, 2).has_value());
    }

} // namespace
} // namespace MayaFlux::Test
