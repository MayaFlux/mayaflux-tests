#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Kinesis/Discrete/Spectral.hpp"
#include "MayaFlux/Kinesis/Discrete/Taper.hpp"
#include "MayaFlux/Yantra/Executors/Audio/FftContext.hpp"
#include "MayaFlux/Yantra/Executors/Audio/OverlapAdd.hpp"
#include "MayaFlux/Yantra/Executors/Audio/WordPairMap.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Portal::Graphics::SpectrumOutput;
    using Portal::Graphics::WordPairOp;
    using Yantra::FftContext;
    using Yantra::GpuDispatchRecorder;
    using Yantra::overlap_add_spec;
    using Yantra::overlap_add_stage;
    using Yantra::SegmentGeometry;
    using Yantra::WordPairExecutionContext;
    using Yantra::WordPairOperand;

    constexpr auto k_overlap_word = Yantra::GpuBufferBinding::ElementType::VEC2_U32;

    std::vector<double> overlap_random(size_t count, uint64_t seed)
    {
        std::mt19937_64 engine(seed);
        std::uniform_real_distribution<double> distribution(-1.0, 1.0);
        std::vector<double> out(count);
        for (auto& value : out) {
            value = distribution(engine);
        }
        return out;
    }

    struct OverlapPass {
        Yantra::GpuComputeConfig config;
        std::unique_ptr<WordPairExecutionContext> context;
    };

    OverlapPass overlap_pass()
    {
        const auto spec = overlap_add_spec();
        auto config = Yantra::config_from_spec(spec);
        auto context = std::make_unique<WordPairExecutionContext>(config, Yantra::bindings_from_spec(spec), false, "OverlapAdd");
        return { std::move(config), std::move(context) };
    }

    void overlap_upload(OverlapPass& pass, const std::vector<double>& interleaved)
    {
        pass.context->ensure_shared_buffer(0, 0, std::max<size_t>(interleaved.size(), 1), k_overlap_word);
        const auto words = Yantra::OperationHelper::encode_word_pairs(interleaved, 0, false, false);
        if (!words.empty()) {
            pass.context->upload_shared_raw(0, 0, words.data(), words.size());
        }
    }

    std::vector<double> overlap_run(OverlapPass& pass, const SegmentGeometry& frames, uint32_t hop, uint32_t samples,
        std::span<const double> taper)
    {
        pass.context->record_stages({ overlap_add_stage(*pass.context, pass.config, frames, hop, samples, taper) });
        return pass.context->download_words(2, samples);
    }

    std::vector<double> overlap_host(const std::vector<double>& interleaved, const SegmentGeometry& frames,
        uint32_t hop, uint32_t samples, std::span<const double> taper)
    {
        std::vector<double> sum(samples, 0.0);
        std::vector<double> norm(samples, 0.0);
        for (size_t f = 0; f < frames.count; ++f) {
            for (size_t n = 0; n < frames.length && f * hop + n < samples; ++n) {
                const double w = taper.empty() ? 1.0 : taper[n];
                sum[f * hop + n] += interleaved[(frames.offset + f * frames.stride + n) * 2] * w;
                norm[f * hop + n] += w * w;
            }
        }
        for (size_t i = 0; i < samples; ++i) {
            if (norm[i] > 1.0e-10) {
                sum[i] /= norm[i];
            }
        }
        return sum;
    }

    void expect_close(const std::vector<double>& got, const std::vector<double>& want, double tolerance)
    {
        ASSERT_EQ(got.size(), want.size());
        size_t wrong = 0;
        size_t first = want.size();
        for (size_t i = 0; i < want.size(); ++i) {
            if (!(std::abs(got[i] - want[i]) <= tolerance * (1.0 + std::abs(want[i])))) {
                first = std::min(first, i);
                ++wrong;
            }
        }
        EXPECT_EQ(wrong, 0U) << wrong << " of " << want.size() << " differ, the first at " << first
                             << (first < want.size() ? " got " + std::to_string(got[first]) + " want " + std::to_string(want[first]) : "");
    }

    template <typename Fixture>
    class OverlapAddGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(OverlapAddGpuTest, HardwareOptions);

    TYPED_TEST(OverlapAddGpuTest, MatchesTheHostForEveryRelationOfHopLengthStrideAndOutputLength)
    {
        struct Case {
            SegmentGeometry frames;
            uint32_t hop {};
            uint32_t samples {};
        };
        const std::array<Case, 7> cases { {
            { { .length = 64, .stride = 64, .offset = 0, .count = 20 }, 16, 368 },
            { { .length = 64, .stride = 80, .offset = 5, .count = 12 }, 37, 600 },
            { { .length = 32, .stride = 32, .offset = 0, .count = 6 }, 50, 300 },
            { { .length = 128, .stride = 128, .offset = 0, .count = 40 }, 1, 200 },
            { { .length = 100, .stride = 100, .offset = 0, .count = 8 }, 25, 130 },
            { { .length = 16, .stride = 16, .offset = 0, .count = 3 }, 8, 1000 },
            { { .length = 256, .stride = 256, .offset = 0, .count = 1 }, 256, 7 },
        } };

        uint64_t seed = 100;
        for (const auto& c : cases) {
            SCOPED_TRACE(seed);
            const size_t elements = c.frames.offset + static_cast<size_t>(c.frames.count - 1) * c.frames.stride + c.frames.length;
            const auto interleaved = overlap_random(elements * 2, seed);
            const auto taper = Kinesis::Discrete::hann(c.frames.length);
            auto pass = overlap_pass();
            overlap_upload(pass, interleaved);

            expect_close(overlap_run(pass, c.frames, c.hop, c.samples, taper),
                overlap_host(interleaved, c.frames, c.hop, c.samples, taper), 1.0e-12);
            ++seed;
        }
    }

    TYPED_TEST(OverlapAddGpuTest, ASumOfSquaredTapersAtOrBelowTheFloorIsNotDividedBy)
    {
        const SegmentGeometry frames { .length = 8, .stride = 8, .offset = 0, .count = 2 };
        const auto interleaved = overlap_random(32, 7);
        auto pass = overlap_pass();
        overlap_upload(pass, interleaved);

        const std::vector<double> faint(8, 1.0e-6);
        const auto kept = overlap_run(pass, frames, 8, 16, faint);
        const std::vector<double> audible(8, 1.0e-4);
        const auto divided = overlap_run(pass, frames, 8, 16, audible);

        ASSERT_EQ(kept.size(), 16U);
        ASSERT_EQ(divided.size(), 16U);
        for (size_t i = 0; i < 16; ++i) {
            EXPECT_EQ(kept[i], interleaved[2 * i] * 1.0e-6) << "sample " << i;
            EXPECT_NEAR(divided[i], interleaved[2 * i] * 1.0e4, 1.0e-6) << "sample " << i;
        }
    }

    TYPED_TEST(OverlapAddGpuTest, AShorterCallAfterALongerOneAndNoFramesAtAllLeaveNothingBehind)
    {
        const SegmentGeometry four { .length = 32, .stride = 32, .offset = 0, .count = 4 };
        const auto interleaved = overlap_random(static_cast<size_t>(four.count) * 32 * 2, 8);
        auto pass = overlap_pass();
        overlap_upload(pass, interleaved);
        static_cast<void>(overlap_run(pass, four, 32, 128, {}));

        const SegmentGeometry none { .length = 32, .stride = 32, .offset = 0, .count = 0 };
        const auto silent = overlap_run(pass, none, 32, 40, {});

        ASSERT_EQ(silent.size(), 40U);
        for (size_t i = 0; i < silent.size(); ++i) {
            EXPECT_EQ(silent[i], 0.0) << "sample " << i;
        }
    }

    TYPED_TEST(OverlapAddGpuTest, AGeometryThatCannotBeRunIsRefused)
    {
        auto pass = overlap_pass();
        const std::vector<double> short_taper(7, 1.0);
        const auto stage = [&](uint32_t length, uint32_t hop, uint32_t samples, std::span<const double> taper) {
            static_cast<void>(overlap_add_stage(*pass.context, pass.config,
                { .length = length, .stride = length, .offset = 0, .count = 1 }, hop, samples, taper));
        };

        EXPECT_THROW(stage(0, 4, 8, {}), std::invalid_argument);
        EXPECT_THROW(stage(8, 0, 8, {}), std::invalid_argument);
        EXPECT_THROW(stage(8, 4, 0, {}), std::invalid_argument);
        EXPECT_THROW(stage(8, 4, 8, short_taper), std::invalid_argument);
    }

    /**
     * Forward transform, element-wise product with mask, inverse and overlap add on one recording, with one read back.
     */
    std::vector<double> edit_on_device(const std::vector<double>& signal, uint32_t points, uint32_t hop,
        const WordPairOperand& mask)
    {
        const auto count = static_cast<uint32_t>((signal.size() - points) / hop + 1);
        const size_t values = static_cast<size_t>(count) * points * 2;
        const SegmentGeometry analysis { .length = points, .stride = hop, .offset = 0, .count = count };
        const SegmentGeometry synthesis { .length = points, .stride = points, .offset = 0, .count = count };
        const auto taper = Kinesis::Discrete::hann(points);
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);

        FftContext forward(points);
        FftContext inverse(points, SpectrumOutput::Complex, true);
        const auto spec = Yantra::word_pair_map_spec(WordPairOp::Mul);
        const auto product_config = Yantra::config_from_spec(spec);
        WordPairExecutionContext product(product_config, Yantra::bindings_from_spec(spec), false, "Mask");
        auto overlap = overlap_pass();

        forward.set_recording(recording);
        product.set_recording(recording);
        inverse.set_recording(recording);
        overlap.context->set_recording(recording);

        forward.ensure_shared_buffer(0, FftContext::result_binding, values, k_overlap_word);
        product.import_shared(0, 0, forward.shared_slot(0, FftContext::result_binding), k_overlap_word);
        product.ensure_shared_buffer(0, 2, values, k_overlap_word);
        inverse.import_shared(0, 0, product.shared_slot(0, 2), k_overlap_word);
        inverse.ensure_shared_buffer(0, FftContext::result_binding, values, k_overlap_word);
        overlap.context->import_shared(0, 0, inverse.shared_slot(0, FftContext::result_binding), k_overlap_word);

        forward.record_real(signal, analysis, taper);
        product.record_stages({ Yantra::word_pair_map_stage(product, product_config, WordPairOp::Mul, values,
            WordPairOperand::on_device(), mask) });
        inverse.stage(synthesis);
        static_cast<void>(inverse.dispatch_async(Yantra::Datum<std::vector<Kakshya::DataVariant>> {}));
        return overlap_run(overlap, synthesis, hop, static_cast<uint32_t>(signal.size()), taper);
    }

    template <typename Fixture>
    class SpectralEditChainGpuTest : public Fixture { };

    TYPED_TEST_SUITE(SpectralEditChainGpuTest, HardwareOptions);

    TYPED_TEST(SpectralEditChainGpuTest, ABandMaskGivesTheKinesisFilter)
    {
        constexpr uint32_t points = 256;
        constexpr double rate = 48000.0;
        const auto signal = overlap_random(3001, 51);
        std::vector<double> mask(points);
        for (uint32_t k = 0; k < points; ++k) {
            const double f = std::min(k, points - k) * (rate / points);
            mask[k] = f < 900.0 || f > 7000.0 ? 0.0 : 1.0;
        }

        for (const uint32_t hop : { 64U, 128U }) {
            SCOPED_TRACE(hop);
            expect_close(edit_on_device(signal, points, hop, WordPairOperand(mask).repeating(points, 2)),
                Kinesis::Discrete::spectral_filter(signal, 900.0, 7000.0, rate, points, hop), 1.0e-10);
        }
    }

    TYPED_TEST(SpectralEditChainGpuTest, ARampMaskGivesTheKinesisHarmonicEnhancement)
    {
        constexpr uint32_t points = 512;
        const auto signal = overlap_random(4096, 52);
        std::vector<double> mask(points, 1.0);
        for (uint32_t k = 1; k < points; ++k) {
            mask[k] = 1.0 + (3.0 - 1.0) * (static_cast<double>(std::min(k, points - k)) / static_cast<double>(points / 2));
        }

        expect_close(edit_on_device(signal, points, 128, WordPairOperand(mask).repeating(points, 2)),
            Kinesis::Discrete::harmonic_enhance(signal, 3.0, points, 128), 1.0e-10);
    }

    TYPED_TEST(SpectralEditChainGpuTest, NegatingTheImaginaryPartsGivesTheKinesisInversion)
    {
        constexpr uint32_t points = 128;
        const auto signal = overlap_random(1500, 53);
        const std::vector<double> mask { 1.0, -1.0 };

        expect_close(edit_on_device(signal, points, 32, WordPairOperand(mask).repeating(2)),
            Kinesis::Discrete::spectral_invert(signal, points, 32), 1.0e-10);
    }

} // namespace
} // namespace MayaFlux::Test
