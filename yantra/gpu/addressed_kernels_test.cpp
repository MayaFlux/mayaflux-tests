#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Executors/Audio/ComplexMultiplyAccumulate.hpp"
#include "MayaFlux/Yantra/Executors/Audio/FftContext.hpp"
#include "MayaFlux/Yantra/Executors/Audio/LaggedPair.hpp"
#include "MayaFlux/Yantra/Executors/Audio/SegmentedArgMax.hpp"
#include "MayaFlux/Yantra/Executors/Audio/SegmentedReductionContext.hpp"
#include "MayaFlux/Yantra/Executors/Audio/OverlapAdd.hpp"
#include "MayaFlux/Yantra/Executors/Audio/WordPairMap.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Portal::Graphics::SpectrumOutput;
    using Portal::Graphics::WordPairOp;
    using Yantra::FftContext;
    using Yantra::SegmentGeometry;
    using Yantra::WordPairExecutionContext;
    using Yantra::WordPairOperand;

    constexpr auto k_addressed_word = Yantra::GpuBufferBinding::ElementType::VEC2_U32;

    std::vector<double> addressed_random(size_t count, uint64_t seed)
    {
        std::mt19937_64 engine(seed);
        std::uniform_real_distribution<double> distribution(-4.0, 4.0);
        std::vector<double> out(count);
        for (auto& value : out) {
            value = distribution(engine);
        }
        return out;
    }

    /** One context with no bindings, its buffers numbered as shared slots. */
    struct AddressedRig {
        std::unique_ptr<WordPairExecutionContext> context;

        explicit AddressedRig(const Yantra::GpuComputeConfig& config)
            : context(std::make_unique<WordPairExecutionContext>(
                  config, std::vector<Yantra::GpuBufferBinding> {}, false, "Addressed"))
        {
        }

        void size(uint32_t slot, size_t doubles)
        {
            context->ensure_shared_buffer(0, slot, doubles, k_addressed_word);
        }

        void put(uint32_t slot, const std::vector<double>& values)
        {
            size(slot, values.size());
            const auto words = Yantra::OperationHelper::encode_word_pairs(values, 0, false, false);
            context->upload_shared_raw(0, slot, words.data(), words.size());
        }

        [[nodiscard]] uint64_t at(uint32_t slot, size_t element = 0) const
        {
            return context->shared_buffer_address(0, slot) + element * sizeof(uint64_t);
        }
    };

    void expect_identical(const std::vector<double>& got, const std::vector<double>& want)
    {
        ASSERT_EQ(got.size(), want.size());
        size_t different = 0;
        for (size_t i = 0; i < want.size(); ++i) {
            different += std::bit_cast<uint64_t>(got[i]) != std::bit_cast<uint64_t>(want[i]) ? 1 : 0;
        }
        EXPECT_EQ(different, 0U) << different << " of " << want.size();
    }

    std::vector<double> bound_map(WordPairOp op, const std::vector<double>& a, const WordPairOperand& b)
    {
        const auto spec = Yantra::word_pair_map_spec(op);
        const auto config = Yantra::config_from_spec(spec);
        WordPairExecutionContext context(config, Yantra::bindings_from_spec(spec), false, "Bound");
        context.record_stages({ Yantra::word_pair_map_stage(context, config, op, a.size(), WordPairOperand(a), b) });
        return context.download_words(Yantra::word_pair_unary(op) ? 1 : 2, a.size());
    }

    template <typename Fixture>
    class AddressedKernelGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(AddressedKernelGpuTest, HardwareOptions);

    TYPED_TEST(AddressedKernelGpuTest, AMapFromAnElementInsideItsBuffersMatchesTheBoundMap)
    {
        const auto a = addressed_random(3000, 301);
        const auto b = addressed_random(3000, 302);
        for (const auto op : { WordPairOp::Add, WordPairOp::Mul, WordPairOp::Div, WordPairOp::Sqrt,
                 WordPairOp::PairPower, WordPairOp::AtLeast }) {
            SCOPED_TRACE(static_cast<int>(op));
            const auto config = Yantra::config_from_spec(Yantra::word_pair_map_spec(op, 256, true));
            AddressedRig rig(config);
            rig.put(0, a);
            rig.put(1, b);
            rig.size(2, a.size());
            constexpr size_t skip = 7;
            const size_t count = 2000;

            rig.context->record_stages({ Yantra::word_pair_map_stage(config, op, count,
                rig.at(0, skip), rig.at(1, 3), rig.at(2)) });

            const std::vector<double> first(a.begin() + skip, a.begin() + skip + count);
            const std::vector<double> second(b.begin() + 3, b.begin() + 3 + count);
            expect_identical(rig.context->download_words(2, count), bound_map(op, first, WordPairOperand(second)));
        }
    }

    TYPED_TEST(AddressedKernelGpuTest, ARepeatingOperandAndAFloatResultWorkByAddressToo)
    {
        const auto a = addressed_random(1501, 303);
        const auto mask = addressed_random(64, 304);
        const auto multiply = Yantra::config_from_spec(Yantra::word_pair_map_spec(WordPairOp::Mul, 256, true));
        const auto narrow = Yantra::config_from_spec(Yantra::word_pair_map_spec(WordPairOp::ToFloat32, 256, true));
        AddressedRig rig(multiply);
        rig.put(0, a);
        rig.put(1, mask);
        rig.size(2, a.size());
        rig.context->ensure_shared_buffer(0, 3, a.size(), Yantra::GpuBufferBinding::ElementType::FLOAT32);

        rig.context->record_stages({
            Yantra::word_pair_map_stage(multiply, WordPairOp::Mul, a.size(), rig.at(0), rig.at(1), rig.at(2), 2, mask.size()),
            Yantra::word_pair_map_stage(narrow, WordPairOp::ToFloat32, a.size(), rig.at(2), 0, rig.context->shared_buffer_address(0, 3)),
        });

        const auto want = bound_map(WordPairOp::Mul, a, WordPairOperand(mask).repeating(mask.size(), 2));
        expect_identical(rig.context->download_words(2, a.size()), want);
        std::vector<float> floats(a.size());
        rig.context->download_shared(0, 3, floats.data(), floats.size() * sizeof(float));
        for (size_t i = 0; i < a.size(); ++i) {
            ASSERT_EQ(floats[i], static_cast<float>(want[i])) << "element " << i;
        }
    }

    TYPED_TEST(AddressedKernelGpuTest, ATransformAndItsInverseOnOneContextMatchTheBoundContexts)
    {
        constexpr uint32_t points = 256;
        const auto signal = addressed_random(2 * 1200, 305);
        const SegmentGeometry analysis { .length = points, .stride = 100, .offset = 9, .count = 6 };
        const SegmentGeometry synthesis { .length = points, .stride = points, .offset = 0, .count = analysis.count };
        const auto taper = addressed_random(points, 306);
        const size_t values = static_cast<size_t>(analysis.count) * points * 2;

        FftContext forward(points);
        FftContext inverse(points, SpectrumOutput::Complex, true);
        const auto spectra = forward.transform_complex(signal, analysis, taper);
        const auto restored = inverse.transform_complex(spectra, synthesis);

        const auto config = Yantra::config_from_spec(FftContext::fft_spec(points, SpectrumOutput::Complex, 0, true));
        AddressedRig rig(config);
        rig.put(0, signal);
        rig.put(1, FftContext::twiddles(points, false));
        rig.put(2, FftContext::twiddles(points, true));
        rig.put(3, taper);
        rig.put(4, std::vector<double>(points, 1.0));
        rig.size(5, values);
        rig.size(6, values);

        rig.context->record_stages({
            Yantra::fft_stage(config, analysis, 1.0, rig.at(0), rig.at(1), rig.at(3), rig.at(5)),
            Yantra::fft_stage(config, synthesis, 1.0 / points, rig.at(5), rig.at(2), rig.at(4), rig.at(6)),
        });

        expect_identical(rig.context->download_words(5, values), spectra);
        expect_identical(rig.context->download_words(6, values), restored);
    }

    TYPED_TEST(AddressedKernelGpuTest, AnOverlapAddMatchesTheBoundOverlapAdd)
    {
        const SegmentGeometry frames { .length = 64, .stride = 80, .offset = 4, .count = 11 };
        constexpr uint32_t hop = 23;
        constexpr uint32_t samples = 300;
        const auto interleaved = addressed_random(2 * (4 + 10 * 80 + 64), 307);
        const auto taper = addressed_random(64, 308);

        const auto bound_spec = Yantra::overlap_add_spec();
        const auto bound_config = Yantra::config_from_spec(bound_spec);
        WordPairExecutionContext bound(bound_config, Yantra::bindings_from_spec(bound_spec), false, "Bound");
        bound.ensure_shared_buffer(0, 0, interleaved.size(), k_addressed_word);
        const auto words = Yantra::OperationHelper::encode_word_pairs(interleaved, 0, false, false);
        bound.upload_shared_raw(0, 0, words.data(), words.size());
        bound.record_stages({ Yantra::overlap_add_stage(bound, bound_config, frames, hop, samples, taper) });

        const auto config = Yantra::config_from_spec(Yantra::overlap_add_spec(256, true));
        AddressedRig rig(config);
        rig.put(0, interleaved);
        rig.put(1, taper);
        rig.size(2, samples);
        rig.context->record_stages({ Yantra::overlap_add_stage(config, frames, hop, samples, rig.at(0), rig.at(1), rig.at(2)) });

        expect_identical(rig.context->download_words(2, samples), bound.download_words(2, samples));
    }

    TYPED_TEST(AddressedKernelGpuTest, WhatCannotBeRunByAddressIsRefused)
    {
        const auto config = Yantra::config_from_spec(Yantra::word_pair_map_spec(WordPairOp::Mul, 256, true));

        EXPECT_THROW(static_cast<void>(Yantra::word_pair_map_stage(config, WordPairOp::Mul, 8, 1, 2, 3, 0)),
            std::invalid_argument);
        EXPECT_THROW(static_cast<void>(Yantra::word_pair_map_stage(config, WordPairOp::PairPower, 7, 1, 0, 3)),
            std::invalid_argument);
        EXPECT_THROW(static_cast<void>(Yantra::overlap_add_stage(config, { .length = 8, .stride = 8, .offset = 0, .count = 1 },
                         0, 8, 1, 2, 3)),
            std::invalid_argument);
    }

    TYPED_TEST(AddressedKernelGpuTest, AReductionByAddressMatchesTheReductionContext)
    {
        using Portal::Graphics::KernelOp;
        using Portal::Graphics::ReductionMap;
        const auto values = addressed_random(5000, 309);
        const SegmentGeometry geometry { .length = 700, .stride = 333, .offset = 17, .count = 12 };

        for (const auto& [combine, map] : std::vector<std::pair<KernelOp, ReductionMap>> {
                 { KernelOp::Sum, ReductionMap::Square }, { KernelOp::Max, ReductionMap::Abs }, { KernelOp::Min, ReductionMap::Identity } }) {
            Yantra::SegmentedReductionContext bound(combine, map);
            const auto want = bound.reduce(values, geometry);

            const auto config = Yantra::config_from_spec(Yantra::SegmentedReductionContext::reduction_spec(combine, map, 256, true));
            AddressedRig rig(config);
            rig.put(0, values);
            rig.size(1, geometry.count);
            rig.context->record_stages({ Yantra::segmented_reduction_stage(config, geometry, rig.at(0), rig.at(1)) });

            expect_identical(rig.context->download_words(1, geometry.count), want);
        }
    }

    TYPED_TEST(AddressedKernelGpuTest, LaggedSumsAndTheirArgMaxByAddressMatchTheBoundForms)
    {
        using Portal::Graphics::PairMap;
        const auto values = addressed_random(3000, 310);
        const SegmentGeometry geometry { .length = 256, .stride = 200, .offset = 5, .count = 8 };
        constexpr uint32_t first_lag = 3;
        constexpr uint32_t lags = 40;
        const size_t sums = static_cast<size_t>(geometry.count) * lags;
        const SegmentGeometry rows { .length = lags, .stride = lags, .offset = 0, .count = geometry.count };

        const auto bound_spec = Yantra::lagged_pair_spec(PairMap::Product, true);
        const auto bound_config = Yantra::config_from_spec(bound_spec);
        WordPairExecutionContext bound(bound_config, Yantra::bindings_from_spec(bound_spec), false, "Bound");
        bound.record_stages({ Yantra::lagged_pair_stage(bound, bound_config, values, geometry, first_lag, lags) });
        const auto want = bound.download_words(1, sums);

        const auto select_spec = Yantra::segmented_argmax_spec();
        const auto select_config = Yantra::config_from_spec(select_spec);
        WordPairExecutionContext select(select_config, Yantra::bindings_from_spec(select_spec), false, "Bound");
        select.record_stages({ Yantra::segmented_argmax_stage(select, select_config, want, rows) });
        const auto want_picks = Yantra::read_argmax(select, rows.count);

        const auto lagged = Yantra::config_from_spec(Yantra::lagged_pair_spec(PairMap::Product, true, 256, true));
        const auto argmax = Yantra::config_from_spec(Yantra::segmented_argmax_spec(256, true));
        AddressedRig rig(lagged);
        rig.put(0, values);
        rig.size(1, sums);
        rig.size(2, static_cast<size_t>(rows.count) * 2);
        rig.context->record_stages({
            Yantra::lagged_pair_stage(lagged, geometry, first_lag, lags, rig.at(0), rig.at(1)),
            Yantra::segmented_argmax_stage(argmax, rows, rig.at(1), rig.at(2)),
        });

        expect_identical(rig.context->download_words(1, sums), want);
        const auto words = rig.context->download_words(2, static_cast<size_t>(rows.count) * 2);
        ASSERT_EQ(want_picks.size(), rows.count);
        for (size_t row = 0; row < rows.count; ++row) {
            EXPECT_EQ(words[2 * row], want_picks[row].value) << "row " << row;
            EXPECT_EQ(static_cast<uint32_t>(std::bit_cast<uint64_t>(words[2 * row + 1])), want_picks[row].index) << "row " << row;
        }
    }

    TYPED_TEST(AddressedKernelGpuTest, ARectifiedDifferenceOverTwoSpectraIsTheRiseFromOneToTheNext)
    {
        constexpr uint32_t bins = 33;
        constexpr uint32_t spectra = 9;
        const auto values = addressed_random(static_cast<size_t>(bins) * spectra, 311);
        const SegmentGeometry geometry { .length = 2 * bins, .stride = bins, .offset = 0, .count = spectra - 1 };

        const auto config = Yantra::config_from_spec(Yantra::lagged_pair_spec(Portal::Graphics::PairMap::RectifiedDifference, false, 64, true));
        AddressedRig rig(config);
        rig.put(0, values);
        rig.size(1, geometry.count);
        rig.context->record_stages({ Yantra::lagged_pair_stage(config, geometry, bins, 1, rig.at(0), rig.at(1)) });
        const auto got = rig.context->download_words(1, geometry.count);

        ASSERT_EQ(got.size(), geometry.count);
        for (uint32_t s = 0; s < geometry.count; ++s) {
            double want = 0.0;
            for (uint32_t b = 0; b < bins; ++b) {
                want += std::max(0.0, values[(s + 1) * bins + b] - values[s * bins + b]);
            }
            EXPECT_NEAR(got[s], want, 1.0e-10) << "pair " << s;
        }
    }

    std::vector<double> host_complex_sum(const std::vector<double>& a, const std::vector<double>& b,
        const Yantra::ComplexSumGeometry& g)
    {
        const auto at = [](const Yantra::ComplexOperand& operand, uint32_t r, uint32_t p, uint32_t k) {
            return static_cast<size_t>(static_cast<int64_t>(operand.offset) + static_cast<int64_t>(r) * operand.row_step
                + static_cast<int64_t>(p) * operand.term_step + k);
        };
        std::vector<double> out(static_cast<size_t>(g.rows) * g.width * 2, 0.0);
        for (uint32_t r = 0; r < g.rows; ++r) {
            for (uint32_t k = 0; k < g.width; ++k) {
                std::complex<double> sum { 0.0, 0.0 };
                for (uint32_t p = 0; p < g.terms; ++p) {
                    const size_t i = at(g.a, r, p, k);
                    const size_t j = at(g.b, r, p, k);
                    std::complex<double> second { b.at(2 * j), b.at(2 * j + 1) };
                    if (g.conjugate) {
                        second = std::conj(second);
                    }
                    sum += std::complex<double> { a.at(2 * i), a.at(2 * i + 1) } * second;
                }
                out[2 * (static_cast<size_t>(r) * g.width + k)] = sum.real();
                out[2 * (static_cast<size_t>(r) * g.width + k) + 1] = sum.imag();
            }
        }
        return out;
    }

    TYPED_TEST(AddressedKernelGpuTest, AComplexSumMatchesTheHostForAProductACorrelationAndAPartitionedConvolution)
    {
        constexpr uint32_t width = 40;
        const auto a = addressed_random(2 * width * 12, 312);
        const auto b = addressed_random(2 * width * 12, 313);
        constexpr int32_t row = static_cast<int32_t>(width);
        const std::array<Yantra::ComplexSumGeometry, 3> cases { {
            { .width = width, .rows = 12, .terms = 1, .a = { 0, row, 0 }, .b = { 0, row, 0 } },
            { .width = width, .rows = 7, .terms = 1, .a = { 3, row, 0 }, .b = { 0, 0, 0 }, .conjugate = true },
            { .width = width, .rows = 8, .terms = 5, .a = { 4 * width, row, -row }, .b = { 0, 0, row } },
        } };

        for (size_t c = 0; c < cases.size(); ++c) {
            SCOPED_TRACE(c);
            const auto& geometry = cases[c];
            const size_t values = static_cast<size_t>(geometry.rows) * geometry.width * 2;
            const auto want = host_complex_sum(a, b, geometry);

            const auto spec = Yantra::complex_multiply_accumulate_spec();
            const auto bound_config = Yantra::config_from_spec(spec);
            WordPairExecutionContext bound(bound_config, Yantra::bindings_from_spec(spec), false, "Bound");
            for (uint32_t slot = 0; slot < 2; ++slot) {
                const auto& operand = slot == 0 ? a : b;
                bound.ensure_shared_buffer(0, slot, operand.size(), k_addressed_word);
                const auto words = Yantra::OperationHelper::encode_word_pairs(operand, 0, false, false);
                bound.upload_shared_raw(0, slot, words.data(), words.size());
            }
            bound.record_stages({ Yantra::complex_multiply_accumulate_stage(bound, bound_config, geometry) });
            const auto from_bound = bound.download_words(2, values);

            const auto config = Yantra::config_from_spec(Yantra::complex_multiply_accumulate_spec(256, true));
            AddressedRig rig(config);
            rig.put(0, a);
            rig.put(1, b);
            rig.size(2, values);
            rig.context->record_stages({ Yantra::complex_multiply_accumulate_stage(config, geometry, rig.at(0), rig.at(1), rig.at(2)) });

            expect_identical(rig.context->download_words(2, values), from_bound);
            ASSERT_EQ(from_bound.size(), want.size());
            for (size_t i = 0; i < want.size(); ++i) {
                ASSERT_NEAR(from_bound[i], want[i], 1.0e-10) << "value " << i;
            }
        }
    }

    TYPED_TEST(AddressedKernelGpuTest, AComplexSumThatReadsBeforeAnOperandOrHasNoShapeIsRefused)
    {
        const auto config = Yantra::config_from_spec(Yantra::complex_multiply_accumulate_spec(256, true));
        const auto stage = [&config](const Yantra::ComplexSumGeometry& geometry) {
            static_cast<void>(Yantra::complex_multiply_accumulate_stage(config, geometry, 1, 2, 3));
        };

        EXPECT_THROW(stage({ .width = 0, .rows = 1 }), std::invalid_argument);
        EXPECT_THROW(stage({ .width = 4, .rows = 0 }), std::invalid_argument);
        EXPECT_THROW(stage({ .width = 4, .rows = 2, .terms = 3, .a = { 4, 4, -4 } }), std::invalid_argument);
        EXPECT_THROW(stage({ .width = 4, .rows = 3, .terms = 1, .b = { 4, -4, 0 } }), std::invalid_argument);
        EXPECT_NO_THROW(stage({ .width = 4, .rows = 2, .terms = 3, .a = { 8, 4, -4 } }));
    }

} // namespace
} // namespace MayaFlux::Test
