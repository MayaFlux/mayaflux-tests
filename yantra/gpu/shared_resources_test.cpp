#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Executors/Audio/LaggedPair.hpp"
#include "MayaFlux/Yantra/Executors/Audio/SegmentedReductionContext.hpp"
#include "MayaFlux/Yantra/Executors/Audio/WordPairMap.hpp"
#include "MayaFlux/Yantra/Executors/TensorKernels/Stages.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Portal::Graphics::WordPairOp;
    using Yantra::GpuBufferBinding;
    using Yantra::GpuDispatchRecorder;
    using Portal::Graphics::KernelOp;
    using Portal::Graphics::PairMap;
    using Portal::Graphics::ReductionMap;
    using Yantra::SegmentedReductionContext;
    using Yantra::SegmentGeometry;
    using Yantra::WordPairOperand;
    using Yantra::lagged_pair_spec;
    using Yantra::lagged_pair_stage;
    using Yantra::word_pair_map_spec;
    using Yantra::word_pair_map_stage;
    using Yantra::WordPairExecutionContext;

    constexpr auto k_word = GpuBufferBinding::ElementType::VEC2_U32;
    constexpr uint32_t k_product_result = 2;
    constexpr uint32_t k_root_operand = 0;
    constexpr uint32_t k_root_result = 1;

    struct SharedResourcesPass {
        std::unique_ptr<WordPairExecutionContext> context;
        Yantra::GpuComputeConfig config;
        WordPairOp op;
    };

    SharedResourcesPass make_pass(WordPairOp op, const std::shared_ptr<GpuDispatchRecorder>& recording = nullptr)
    {
        const auto spec = word_pair_map_spec(op);
        auto config = Yantra::config_from_spec(spec);
        auto context = std::make_unique<WordPairExecutionContext>(config, Yantra::bindings_from_spec(spec), false, "SharedResources");
        if (recording) {
            context->set_recording(recording);
        }
        return { std::move(context), std::move(config), op };
    }

    std::vector<double> positive_values(size_t count, uint64_t seed)
    {
        std::mt19937_64 engine(seed);
        std::vector<double> out(count);
        for (auto& value : out) {
            const uint64_t draw = engine();
            value = std::bit_cast<double>((static_cast<uint64_t>(1023 - 40 + (draw >> 52) % 81) << 52) | (draw & ((1ULL << 52) - 1ULL)));
        }
        return out;
    }

    bool shared_resources_same(double got, double want)
    {
        return (std::isnan(got) && std::isnan(want)) || std::bit_cast<uint64_t>(got) == std::bit_cast<uint64_t>(want);
    }

    void expect_roots_of_products(const std::vector<double>& got, const std::vector<double>& a, const std::vector<double>& b)
    {
        ASSERT_EQ(got.size(), a.size());
        size_t wrong = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!shared_resources_same(got[i], std::sqrt(a[i] * b[i]))) {
                ++wrong;
            }
        }
        EXPECT_EQ(wrong, 0U) << wrong << " of " << a.size() << " roots differ from the host";
    }

    template <typename Fixture>
    class SharedResourcesGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(SharedResourcesGpuTest, HardwareOptions);

    TYPED_TEST(SharedResourcesGpuTest, AReductionOnTheGraphicsQueueGivesTheBitsOfTheDedicatedQueue)
    {
        const auto values = positive_values(3000, 7);
        const SegmentGeometry geometry { .length = 256, .stride = 128, .offset = 0, .count = 22 };
        SegmentedReductionContext dedicated(KernelOp::Sum, ReductionMap::Square, 256, true);
        SegmentedReductionContext graphics(KernelOp::Sum, ReductionMap::Square, 256, false);

        const auto want = dedicated.reduce(values, geometry);
        const auto got = graphics.reduce(values, geometry);

        ASSERT_EQ(got.size(), want.size());
        size_t different = 0;
        for (size_t i = 0; i < want.size(); ++i) {
            different += shared_resources_same(got[i], want[i]) ? 0 : 1;
        }
        EXPECT_EQ(different, 0U);
    }

    TYPED_TEST(SharedResourcesGpuTest, AnOwnedBufferDeclaresItsContractAndCountsEachReplacement)
    {
        auto owner = make_pass(WordPairOp::Mul);

        EXPECT_FALSE(owner.context->shared_buffer_info(0, k_product_result).has_value());

        owner.context->ensure_shared_buffer(0, k_product_result, 16, k_word);
        const auto first = owner.context->shared_buffer_info(0, k_product_result);
        ASSERT_TRUE(first.has_value());
        EXPECT_EQ(first->element_type, k_word);
        EXPECT_EQ(first->element_count, 16U);
        EXPECT_EQ(first->byte_size, 128U);
        EXPECT_EQ(first->generation, 1U);
        EXPECT_NE(owner.context->shared_buffer_address(0, k_product_result), 0U);

        owner.context->ensure_shared_buffer(0, k_product_result, 8, k_word);
        EXPECT_EQ(owner.context->shared_buffer_info(0, k_product_result)->generation, 1U);

        owner.context->ensure_shared_buffer(0, k_product_result, 64, k_word);
        const auto grown = owner.context->shared_buffer_info(0, k_product_result);
        ASSERT_TRUE(grown.has_value());
        EXPECT_GE(grown->element_count, 64U);
        EXPECT_EQ(grown->generation, 2U);
    }

    TYPED_TEST(SharedResourcesGpuTest, ASharedResultIsWrittenAndReadBackThroughTheSharedBuffer)
    {
        auto pass = make_pass(WordPairOp::Mul);
        const auto a = positive_values(3000, 1);
        const auto b = positive_values(3000, 2);
        pass.context->ensure_shared_buffer(0, k_product_result, a.size(), k_word);

        pass.context->record_stages({ word_pair_map_stage(*pass.context, pass.config, WordPairOp::Mul, a, b) });
        const auto got = pass.context->download_words(k_product_result, a.size());

        ASSERT_EQ(got.size(), a.size());
        for (size_t i = 0; i < a.size(); ++i) {
            ASSERT_TRUE(shared_resources_same(got[i], a[i] * b[i])) << "element " << i;
        }
    }

    TYPED_TEST(SharedResourcesGpuTest, AnImportedResultFeedsASecondContextWithoutAHostRoundTrip)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto producer = make_pass(WordPairOp::Mul, recording);
        auto consumer = make_pass(WordPairOp::Sqrt, recording);
        auto a = positive_values(5000, 3);
        auto b = positive_values(5000, 4);
        a[0] = 0.0;
        a[1] = std::numeric_limits<double>::infinity();
        a[2] = 1.0e300;
        b[2] = 1.0e300;

        producer.context->ensure_shared_buffer(0, k_product_result, a.size(), k_word);
        consumer.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, k_word);

        producer.context->record_stages({ word_pair_map_stage(*producer.context, producer.config, WordPairOp::Mul, a, b) });
        consumer.context->record_stages({ word_pair_map_stage(*consumer.context, consumer.config, WordPairOp::Sqrt, a.size()) });
        const auto roots = consumer.context->download_words(k_root_result, a.size());

        expect_roots_of_products(roots, a, b);
    }

    TYPED_TEST(SharedResourcesGpuTest, AnImportAliasesTheOwnersBufferAndItsContract)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto producer = make_pass(WordPairOp::Mul, recording);
        auto consumer = make_pass(WordPairOp::Sqrt, recording);
        producer.context->ensure_shared_buffer(0, k_product_result, 32, k_word);
        consumer.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, k_word);

        const auto owned = producer.context->shared_buffer_info(0, k_product_result);
        const auto seen = consumer.context->shared_buffer_info(0, k_root_operand);
        ASSERT_TRUE(owned.has_value());
        ASSERT_TRUE(seen.has_value());
        EXPECT_EQ(seen->generation, owned->generation);
        EXPECT_EQ(seen->byte_size, owned->byte_size);
        EXPECT_EQ(consumer.context->shared_buffer_address(0, k_root_operand), producer.context->shared_buffer_address(0, k_product_result));
    }

    TYPED_TEST(SharedResourcesGpuTest, ASlotFeedsAConsumerAfterItsOwnerIsDestroyed)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto consumer = make_pass(WordPairOp::Sqrt, recording);
        const auto a = positive_values(4000, 11);
        const auto b = positive_values(4000, 12);

        Yantra::SharedSlot slot;
        uint64_t address = 0;
        {
            auto producer = make_pass(WordPairOp::Mul, recording);
            producer.context->ensure_shared_buffer(0, k_product_result, a.size(), k_word);
            producer.context->record_stages({ word_pair_map_stage(*producer.context, producer.config, WordPairOp::Mul, a, b) });
            slot = producer.context->shared_slot(0, k_product_result);
            address = slot.address();
        }

        ASSERT_TRUE(slot);
        EXPECT_EQ(slot.address(), address);
        consumer.context->import_shared(0, k_root_operand, slot, k_word);
        consumer.context->record_stages({ word_pair_map_stage(*consumer.context, consumer.config, WordPairOp::Sqrt, a.size()) });
        expect_roots_of_products(consumer.context->download_words(k_root_result, a.size()), a, b);

        EXPECT_THROW(consumer.context->ensure_shared_buffer(0, k_root_operand, a.size() * 4, k_word), std::invalid_argument);
    }

    TYPED_TEST(SharedResourcesGpuTest, ASlotAndAnImportFromItFollowTheOwnersReplacement)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto producer = make_pass(WordPairOp::Mul, recording);
        auto consumer = make_pass(WordPairOp::Sqrt, recording);
        producer.context->ensure_shared_buffer(0, k_product_result, 16, k_word);
        const auto slot = producer.context->shared_slot(0, k_product_result);
        consumer.context->import_shared(0, k_root_operand, slot, k_word);
        const auto first = slot.hold();

        producer.context->ensure_shared_buffer(0, k_product_result, 4096, k_word);

        EXPECT_EQ(slot.info()->generation, 2U);
        EXPECT_GE(slot.info()->element_count, 4096U);
        EXPECT_EQ(slot.address(), producer.context->shared_buffer_address(0, k_product_result));
        EXPECT_EQ(consumer.context->shared_buffer_address(0, k_root_operand), slot.address());
        EXPECT_NE(slot.hold(), first);
    }

    TYPED_TEST(SharedResourcesGpuTest, AnEmptySlotAnswersNothingAndCannotBeImported)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto producer = make_pass(WordPairOp::Mul, recording);
        auto consumer = make_pass(WordPairOp::Sqrt, recording);

        for (const auto& slot : { Yantra::SharedSlot {}, producer.context->shared_slot(0, k_product_result) }) {
            EXPECT_FALSE(slot);
            EXPECT_FALSE(slot.info().has_value());
            EXPECT_EQ(slot.address(), 0U);
            EXPECT_EQ(slot.hold(), nullptr);
            EXPECT_THROW(consumer.context->import_shared(0, k_root_operand, slot, k_word), std::invalid_argument);
        }
        EXPECT_FALSE(consumer.context->shared_buffer_info(0, k_root_operand).has_value());
    }

    TYPED_TEST(SharedResourcesGpuTest, ASlotIsRefusedAcrossRecordingsAndWidths)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto producer = make_pass(WordPairOp::Mul, recording);
        producer.context->ensure_shared_buffer(0, k_product_result, 32, k_word);
        const auto slot = producer.context->shared_slot(0, k_product_result);

        auto alone = make_pass(WordPairOp::Sqrt);
        EXPECT_THROW(alone.context->import_shared(0, k_root_operand, slot, k_word), std::invalid_argument);
        auto elsewhere = make_pass(WordPairOp::Sqrt, std::make_shared<GpuDispatchRecorder>(true));
        EXPECT_THROW(elsewhere.context->import_shared(0, k_root_operand, slot, k_word), std::invalid_argument);
        auto narrow = make_pass(WordPairOp::Sqrt, recording);
        EXPECT_THROW(narrow.context->import_shared(0, k_root_operand, slot, GpuBufferBinding::ElementType::FLOAT32), std::invalid_argument);
    }

    std::unique_ptr<Yantra::ShaderExecutionContext<>> hand_over_context(bool compute_isolated, const std::shared_ptr<GpuDispatchRecorder>& recording)
    {
        auto context = std::make_unique<Yantra::ShaderExecutionContext<>>(
            Yantra::GpuComputeConfig { .shader_path = Yantra::TensorKernels::map_shader, .workgroup_size = { Yantra::TensorKernels::element_workgroup, 1, 1 }, .push_constant_size = sizeof(Yantra::TensorKernels::MapPC) },
            std::vector<GpuBufferBinding> {}, "HandOver", compute_isolated);
        if (recording) {
            context->set_recording(recording);
        }
        EXPECT_TRUE(context->ensure_gpu_ready());
        return context;
    }

    TYPED_TEST(SharedResourcesGpuTest, ABufferHandedFromAGraphicsRecordingIsReadByAComputeOneRoundAfterRound)
    {
        using Yantra::TensorKernels::map_stage;
        constexpr auto type = GpuBufferBinding::ElementType::FLOAT32;
        constexpr uint32_t input = 0;
        constexpr uint32_t output = 1;
        constexpr uint32_t count = 200000;

        const auto drawing = std::make_shared<GpuDispatchRecorder>(false);
        const auto computing = std::make_shared<GpuDispatchRecorder>(true);
        computing->set_host_consumed();
        auto producer = hand_over_context(false, drawing);
        auto consumer = hand_over_context(true, computing);
        for (const auto binding : { input, output }) {
            producer->ensure_shared_buffer(0, binding, count, type);
            consumer->ensure_shared_buffer(0, binding, count, type);
        }

        for (uint32_t round = 0; round < 4; ++round) {
            std::vector<float> values(count);
            std::iota(values.begin(), values.end(), static_cast<float>(round) * 1000.0F);
            producer->upload_shared_raw(0, input, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
            producer->record_stages({ map_stage(producer->shared_buffer_address(0, input), producer->shared_buffer_address(0, output),
                1, count, count, count, Yantra::TensorKernels::Activation::None, 2.0F, 0.0F) });
            producer->hand_over_shared(0, output, *computing);

            EXPECT_FALSE(drawing->is_open()) << "the hand over submits what the producer recorded";

            consumer->record_stages({ map_stage(producer->shared_buffer_address(0, output), consumer->shared_buffer_address(0, output),
                1, count, count, count, Yantra::TensorKernels::Activation::None, 1.0F, 1.0F) });
            std::vector<float> got(count);
            consumer->download_shared(0, output, got.data(), got.size() * sizeof(float));

            size_t wrong = 0;
            for (size_t i = 0; i < count; ++i) {
                wrong += got[i] == 2.0F * values[i] + 1.0F ? 0 : 1;
            }
            EXPECT_EQ(wrong, 0U) << "round " << round;
        }
    }

    TYPED_TEST(SharedResourcesGpuTest, AHandOverNeedsARecordingAndABufferThatExists)
    {
        const auto computing = std::make_shared<GpuDispatchRecorder>(true);
        auto alone = hand_over_context(true, nullptr);
        alone->ensure_shared_buffer(0, 0, 16, GpuBufferBinding::ElementType::FLOAT32);
        EXPECT_THROW(alone->hand_over_shared(0, 0, *computing), std::logic_error);

        auto recorded = hand_over_context(true, std::make_shared<GpuDispatchRecorder>(true));
        EXPECT_THROW(recorded->hand_over_shared(0, 0, *computing), std::out_of_range);
        EXPECT_FALSE(computing->is_open());
    }

    TYPED_TEST(SharedResourcesGpuTest, ABufferMadeBeforeTheRecordingIsAttachedCanStillBeImported)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto producer = make_pass(WordPairOp::Mul);
        producer.context->ensure_shared_buffer(0, k_product_result, 32, k_word);
        const auto slot = producer.context->shared_slot(0, k_product_result);
        producer.context->set_recording(recording);

        auto consumer = make_pass(WordPairOp::Sqrt, recording);
        EXPECT_NO_THROW(consumer.context->import_shared(0, k_root_operand, slot, k_word));
    }

    TYPED_TEST(SharedResourcesGpuTest, AnImportFollowsTheOwnerWhenItReplacesTheBuffer)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto producer = make_pass(WordPairOp::Mul, recording);
        auto consumer = make_pass(WordPairOp::Sqrt, recording);

        const auto a_small = positive_values(64, 5);
        const auto b_small = positive_values(64, 6);
        producer.context->ensure_shared_buffer(0, k_product_result, a_small.size(), k_word);
        consumer.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, k_word);
        producer.context->record_stages({ word_pair_map_stage(*producer.context, producer.config, WordPairOp::Mul, a_small, b_small) });
        consumer.context->record_stages({ word_pair_map_stage(*consumer.context, consumer.config, WordPairOp::Sqrt, a_small.size()) });
        expect_roots_of_products(consumer.context->download_words(k_root_result, a_small.size()), a_small, b_small);
        const auto before = consumer.context->shared_buffer_info(0, k_root_operand);

        const auto a_large = positive_values(6000, 7);
        const auto b_large = positive_values(6000, 8);
        producer.context->ensure_shared_buffer(0, k_product_result, a_large.size(), k_word);
        producer.context->record_stages({ word_pair_map_stage(*producer.context, producer.config, WordPairOp::Mul, a_large, b_large) });
        consumer.context->record_stages({ word_pair_map_stage(*consumer.context, consumer.config, WordPairOp::Sqrt, a_large.size()) });
        expect_roots_of_products(consumer.context->download_words(k_root_result, a_large.size()), a_large, b_large);

        const auto after = consumer.context->shared_buffer_info(0, k_root_operand);
        ASSERT_TRUE(before.has_value());
        ASSERT_TRUE(after.has_value());
        EXPECT_GT(after->generation, before->generation);
        EXPECT_GE(after->element_count, a_large.size());
    }

    TYPED_TEST(SharedResourcesGpuTest, AnImportedBufferOutlivesItsOwner)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto producer = make_pass(WordPairOp::Mul, recording);
        auto consumer = make_pass(WordPairOp::Sqrt, recording);
        const auto a = positive_values(2000, 9);
        const auto b = positive_values(2000, 10);
        producer.context->ensure_shared_buffer(0, k_product_result, a.size(), k_word);
        consumer.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, k_word);
        producer.context->record_stages({ word_pair_map_stage(*producer.context, producer.config, WordPairOp::Mul, a, b) });
        consumer.context->record_stages({ word_pair_map_stage(*consumer.context, consumer.config, WordPairOp::Sqrt, a.size()) });
        static_cast<void>(consumer.context->download_words(k_root_result, a.size()));

        producer.context.reset();

        EXPECT_TRUE(static_cast<bool>(consumer.context->shared_buffer_handle(0, k_root_operand)));
        EXPECT_THROW(consumer.context->ensure_shared_buffer(0, k_root_operand, 1U << 20, k_word), std::invalid_argument);
        consumer.context->record_stages({ word_pair_map_stage(*consumer.context, consumer.config, WordPairOp::Sqrt, a.size()) });
        expect_roots_of_products(consumer.context->download_words(k_root_result, a.size()), a, b);
    }

    TYPED_TEST(SharedResourcesGpuTest, AnImportIsRefusedWithTheReason)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto producer = make_pass(WordPairOp::Mul, recording);
        auto consumer = make_pass(WordPairOp::Sqrt, recording);

        EXPECT_THROW(consumer.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, k_word), std::invalid_argument);

        producer.context->ensure_shared_buffer(0, k_product_result, 16, k_word);
        EXPECT_THROW(consumer.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, GpuBufferBinding::ElementType::FLOAT32), std::invalid_argument);

        auto elsewhere = make_pass(WordPairOp::Sqrt, std::make_shared<GpuDispatchRecorder>(true));
        EXPECT_THROW(elsewhere.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, k_word), std::invalid_argument);

        auto unrecorded = make_pass(WordPairOp::Sqrt);
        EXPECT_THROW(unrecorded.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, k_word), std::invalid_argument);

        auto occupied = make_pass(WordPairOp::Sqrt, recording);
        occupied.context->ensure_shared_buffer(0, k_root_operand, 4, k_word);
        EXPECT_THROW(occupied.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, k_word), std::invalid_argument);

        EXPECT_NO_THROW(consumer.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, k_word));
        EXPECT_NO_THROW(consumer.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, k_word));
    }

    TYPED_TEST(SharedResourcesGpuTest, OnlyTheOwnerGrowsAnImportedBuffer)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto producer = make_pass(WordPairOp::Mul, recording);
        auto consumer = make_pass(WordPairOp::Sqrt, recording);
        producer.context->ensure_shared_buffer(0, k_product_result, 16, k_word);
        consumer.context->import_shared(0, k_root_operand, *producer.context, 0, k_product_result, k_word);

        EXPECT_NO_THROW(consumer.context->ensure_shared_buffer(0, k_root_operand, 16, k_word));
        EXPECT_THROW(consumer.context->ensure_shared_buffer(0, k_root_operand, 4096, k_word), std::invalid_argument);
        EXPECT_EQ(producer.context->shared_buffer_info(0, k_product_result)->generation, 1U);
    }

    TYPED_TEST(SharedResourcesGpuTest, UploadFillAndDownloadOfAnOwnedBufferStillRoundTrip)
    {
        auto owner = make_pass(WordPairOp::Mul);
        owner.context->ensure_shared_buffer(0, k_product_result, 8, k_word);

        owner.context->fill_shared(0, k_product_result, 0xFFFFFFFFU);
        std::vector<uint32_t> words(16, 0);
        owner.context->download_shared(0, k_product_result, words.data(), words.size() * sizeof(uint32_t));
        for (const uint32_t word : words) {
            EXPECT_EQ(word, 0xFFFFFFFFU);
        }

        std::vector<uint32_t> sent(16);
        std::iota(sent.begin(), sent.end(), 100U);
        owner.context->upload_shared_raw(0, k_product_result, reinterpret_cast<const uint8_t*>(sent.data()), sent.size() * sizeof(uint32_t));
        std::vector<uint32_t> back(16, 0);
        owner.context->download_shared(0, k_product_result, back.data(), back.size() * sizeof(uint32_t));
        EXPECT_EQ(back, sent);
    }

    TYPED_TEST(SharedResourcesGpuTest, ManyPassesReadOneSharedUploadAndAgreeWithPassesThatEachUploadIt)
    {
        std::mt19937_64 engine(11);
        std::uniform_real_distribution<double> distribution(-1.0, 1.0);
        std::vector<double> values(5000);
        for (auto& value : values) {
            value = distribution(engine);
        }
        const SegmentGeometry geometry { .length = 512, .stride = 256, .offset = 0, .count = 18 };
        constexpr uint32_t first_lag = 20;
        constexpr uint32_t lag_count = 60;

        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        SegmentedReductionContext energy(KernelOp::Sum, ReductionMap::Square);
        SegmentedReductionContext peak(KernelOp::Max, ReductionMap::Abs);
        const auto lagged = lagged_pair_spec(PairMap::Product, true);
        const auto lagged_config = Yantra::config_from_spec(lagged);
        WordPairExecutionContext correlation(lagged_config, Yantra::bindings_from_spec(lagged), false, "LaggedPair");
        for (Yantra::GpuDispatchCore* context : std::initializer_list<Yantra::GpuDispatchCore*> { &energy, &peak, &correlation }) {
            context->set_recording(recording);
        }
        const auto words = Yantra::OperationHelper::encode_word_pairs(values, 0, false, false);
        energy.ensure_shared_buffer(0, 0, values.size(), k_word);
        energy.upload_shared_raw(0, 0, words.data(), words.size());
        peak.import_shared(0, 0, energy, 0, 0, k_word);
        correlation.import_shared(0, 0, energy, 0, 0, k_word);

        energy.stage(geometry);
        peak.stage(geometry);
        const Yantra::Datum<std::vector<Kakshya::DataVariant>> none {};
        static_cast<void>(energy.dispatch_async(none));
        static_cast<void>(peak.dispatch_async(none));
        correlation.record_stages({ lagged_pair_stage(correlation, lagged_config, geometry, first_lag, lag_count) });
        const auto got_energy = energy.decode_primary(energy.collect_result());
        const auto got_peak = peak.decode_primary(peak.collect_result());
        const auto got_rows = correlation.download_words(1, static_cast<size_t>(geometry.count) * lag_count);

        SegmentedReductionContext energy_alone(KernelOp::Sum, ReductionMap::Square);
        SegmentedReductionContext peak_alone(KernelOp::Max, ReductionMap::Abs);
        WordPairExecutionContext correlation_alone(lagged_config, Yantra::bindings_from_spec(lagged), false, "LaggedPair");
        const auto want_energy = energy_alone.reduce(values, geometry);
        const auto want_peak = peak_alone.reduce(values, geometry);
        correlation_alone.record_stages({ lagged_pair_stage(correlation_alone, lagged_config, values, geometry, first_lag, lag_count) });
        const auto want_rows = correlation_alone.download_words(1, static_cast<size_t>(geometry.count) * lag_count);

        ASSERT_EQ(got_energy.size(), want_energy.size());
        ASSERT_EQ(got_peak.size(), want_peak.size());
        ASSERT_EQ(got_rows.size(), want_rows.size());
        for (size_t i = 0; i < want_energy.size(); ++i) {
            EXPECT_TRUE(shared_resources_same(got_energy[i], want_energy[i])) << "energy " << i;
            EXPECT_TRUE(shared_resources_same(got_peak[i], want_peak[i])) << "peak " << i;
        }
        for (size_t i = 0; i < want_rows.size(); ++i) {
            ASSERT_TRUE(shared_resources_same(got_rows[i], want_rows[i])) << "row element " << i;
        }
    }

    TYPED_TEST(SharedResourcesGpuTest, OneOperandCanComeFromTheDeviceAndTheOtherFromTheHost)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        auto producer = make_pass(WordPairOp::Mul, recording);
        auto consumer = make_pass(WordPairOp::Div, recording);
        const auto a = positive_values(4000, 12);
        const auto b = positive_values(4000, 13);
        const auto divisors = positive_values(4000, 14);
        producer.context->ensure_shared_buffer(0, k_product_result, a.size(), k_word);
        consumer.context->import_shared(0, 0, *producer.context, 0, k_product_result, k_word);

        producer.context->record_stages({ word_pair_map_stage(*producer.context, producer.config, WordPairOp::Mul, a, b) });
        consumer.context->record_stages({ word_pair_map_stage(*consumer.context, consumer.config, WordPairOp::Div, a.size(),
            WordPairOperand::on_device(), divisors) });
        const auto got = consumer.context->download_words(2, a.size());

        ASSERT_EQ(got.size(), a.size());
        size_t wrong = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!shared_resources_same(got[i], (a[i] * b[i]) / divisors[i])) {
                ++wrong;
            }
        }
        EXPECT_EQ(wrong, 0U);
    }

    TYPED_TEST(SharedResourcesGpuTest, AHostOperandShorterThanTheCountIsRefused)
    {
        auto pass = make_pass(WordPairOp::Div);
        const auto a = positive_values(10, 15);
        const auto b = positive_values(4, 16);

        EXPECT_THROW(static_cast<void>(word_pair_map_stage(*pass.context, pass.config, WordPairOp::Div, 10, a, b)), std::invalid_argument);
        EXPECT_NO_THROW(static_cast<void>(word_pair_map_stage(*pass.context, pass.config, WordPairOp::Div, 4, a, b)));
    }

} // namespace
} // namespace MayaFlux::Test
