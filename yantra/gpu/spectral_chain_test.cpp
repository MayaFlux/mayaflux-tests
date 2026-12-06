#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Analyzers/SpectralAnalyzer.hpp"
#include "MayaFlux/Yantra/Executors/SharedSeries.hpp"
#include "MayaFlux/Yantra/Executors/Audio/SpectralChain.hpp"
#include "MayaFlux/Yantra/Executors/Audio/WordPairMap.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    using namespace GpuDispatch;
    using Portal::Graphics::WordPairOp;
    using Yantra::GpuBufferBinding;
    using Yantra::GpuDispatchRecorder;
    using Yantra::StandardSpectralAnalyzer;
    using Yantra::word_pair_map_spec;
    using Yantra::word_pair_map_stage;
    using Yantra::WordPairExecutionContext;

    constexpr auto k_spectral_chain_word = GpuBufferBinding::ElementType::VEC2_U32;

    Yantra::SpectralAnalyzerConfig make_config()
    {
        Yantra::SpectralAnalyzerConfig config;
        config.window_size = 512;
        config.hop_size = 256;
        return config;
    }

    std::vector<double> test_signal(size_t count, uint64_t seed)
    {
        std::mt19937_64 engine(seed);
        std::uniform_real_distribution<double> noise(-0.2, 0.2);
        std::vector<double> out(count);
        for (size_t i = 0; i < count; ++i) {
            out[i] = std::sin(0.3 * static_cast<double>(i)) + 0.4 * std::sin(1.1 * static_cast<double>(i)) + noise(engine);
        }
        return out;
    }

    template <typename Fixture>
    class SpectralChainGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(SpectralChainGpuTest, HardwareOptions);

    void expect_descriptors_reach_a_float_buffer(bool isolated)
    {
        const auto signal = test_signal(6000, 1);
        const std::vector<Kakshya::DataVariant> input { signal };

        StandardSpectralAnalyzer reference(make_config());
        const auto want = reference.analyze_spectrum(input).channels[0];

        const auto recording = std::make_shared<GpuDispatchRecorder>(isolated);
        StandardSpectralAnalyzer analyzer(make_config());
        analyzer.share_recording(recording);
        const auto spec = word_pair_map_spec(WordPairOp::ToFloat32);
        auto config = Yantra::config_from_spec(spec);
        WordPairExecutionContext converter(config, Yantra::bindings_from_spec(spec), false, "ToFloat32", isolated);
        converter.set_recording(recording);

        const auto buffer = analyzer.descriptor_buffer();
        ASSERT_TRUE(buffer.slot);
        converter.import_shared(0, 0, buffer.slot, k_spectral_chain_word);

        const size_t windows = analyzer.record(signal);
        ASSERT_EQ(windows, want.band_energies.size());
        const size_t rows = buffer.values_per_window;
        ASSERT_EQ(rows, 2 + want.band_energies[0].size());
        const size_t count = windows * rows;

        const auto recorded = analyzer.descriptor_buffer();
        const auto series = Yantra::spectral_series(recorded);
        const auto bands = Yantra::spectral_bands(recorded);
        EXPECT_EQ(series.records, windows);
        EXPECT_EQ(series.width, rows);
        EXPECT_EQ(series.format, Kakshya::GpuDataFormat::VEC2_U32);
        EXPECT_EQ(bands.records, windows);
        EXPECT_EQ(bands.width, rows - 2);
        EXPECT_EQ(bands.offset, 2U);
        EXPECT_EQ(bands.record_stride, rows);
        EXPECT_EQ(bands.address, series.address);
        EXPECT_FALSE(Yantra::spectral_series(buffer));
        converter.ensure_shared_buffer(0, 1, count, GpuBufferBinding::ElementType::FLOAT32);
        converter.record_stages({ word_pair_map_stage(converter, config, WordPairOp::ToFloat32, count) });
        const auto got = Yantra::read_float_results(converter, count);

        ASSERT_EQ(got.size(), count);
        for (size_t w = 0; w < windows; ++w) {
            for (size_t b = 0; b < want.band_energies[w].size(); ++b) {
                const auto expected = static_cast<float>(want.band_energies[w][b]);
                EXPECT_EQ(std::bit_cast<uint32_t>(got[w * rows + 2 + b]), std::bit_cast<uint32_t>(expected))
                    << "window " << w << " band " << b;
            }
        }
    }

    TYPED_TEST(SpectralChainGpuTest, TheDescriptorsStayOnTheDeviceAndReachAFloatBufferInOneSubmission)
    {
        expect_descriptors_reach_a_float_buffer(true);
    }

    TYPED_TEST(SpectralChainGpuTest, ARecordingOnTheGraphicsQueueGivesTheSameDescriptorsInOneSubmission)
    {
        expect_descriptors_reach_a_float_buffer(false);
    }

    TYPED_TEST(SpectralChainGpuTest, AnAnalyzerRefusesAConsumerWhoseQueueDisagreesWithItsRecording)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(false);
        const auto spec = word_pair_map_spec(WordPairOp::ToFloat32);
        WordPairExecutionContext isolated(Yantra::config_from_spec(spec), Yantra::bindings_from_spec(spec), false, "ToFloat32", true);

        EXPECT_THROW(isolated.set_recording(recording), std::invalid_argument);
    }

    TYPED_TEST(SpectralChainGpuTest, ARecordOfAShortChannelHasNoWindowsAndTheRecordingCanOnlyBeSharedFirst)
    {
        const auto recording = std::make_shared<GpuDispatchRecorder>(true);
        StandardSpectralAnalyzer analyzer(make_config());
        analyzer.share_recording(recording);

        EXPECT_EQ(analyzer.record(test_signal(100, 2)), 0U);
        EXPECT_EQ(analyzer.descriptor_buffer().windows, 0U);
        EXPECT_THROW(analyzer.share_recording(recording), std::logic_error);
    }

    TYPED_TEST(SpectralChainGpuTest, SharingARecordingDoesNotChangeASynchronousAnalysis)
    {
        const auto signal = test_signal(4000, 3);
        const std::vector<Kakshya::DataVariant> input { signal };
        StandardSpectralAnalyzer alone(make_config());
        StandardSpectralAnalyzer shared(make_config());
        shared.share_recording(std::make_shared<GpuDispatchRecorder>(true));

        const auto want = alone.analyze_spectrum(input).channels[0];
        const auto got = shared.analyze_spectrum(input).channels[0];

        ASSERT_EQ(got.values.size(), want.values.size());
        for (size_t w = 0; w < want.values.size(); ++w) {
            EXPECT_EQ(got.values[w], want.values[w]) << "window " << w;
            EXPECT_EQ(got.band_energies[w], want.band_energies[w]) << "window " << w;
        }
    }

    TYPED_TEST(SpectralChainGpuTest, RowsThatRepeatOneGainGiveWhatApplyGainsGives)
    {
        constexpr uint32_t points = 256;
        const auto signal = test_signal(20000, 4);
        std::vector<double> gains(points);
        for (uint32_t k = 0; k < points; ++k) {
            gains[k] = 0.25 + static_cast<double>(std::min(k, points - k)) / points;
        }
        Yantra::SpectralChain chain(points);

        const auto want = chain.apply_gains(signal, 64, gains);
        const auto got = chain.apply_gain_rows(signal, 64, [&](size_t, size_t count) {
            std::vector<double> rows;
            for (size_t w = 0; w < count; ++w) {
                rows.insert(rows.end(), gains.begin(), gains.end());
            }
            return rows;
        });

        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < want.size(); ++i) {
            EXPECT_EQ(got[i], want[i]) << i;
        }
    }

    TYPED_TEST(SpectralChainGpuTest, EachWindowTakesItsOwnRowInOrderAcrossBatches)
    {
        constexpr uint32_t points = 64;
        constexpr uint32_t hop = 16;
        const std::vector<double> signal(200000, 1.0);
        Yantra::SpectralChain chain(points);
        size_t next = 0;

        const auto out = chain.apply_gain_rows(signal, hop, [&](size_t first, size_t count) {
            EXPECT_LE(first, next);
            next = std::max(next, first + count);
            return std::vector<double>(count * points, 1.0);
        });

        EXPECT_EQ(next, (signal.size() - points) / hop + 1);
        ASSERT_EQ(out.size(), signal.size());
        for (size_t i = points; i + points < out.size(); ++i) {
            ASSERT_NEAR(out[i], 1.0, 1e-9) << i;
        }
    }

    TYPED_TEST(SpectralChainGpuTest, RowsOfTheWrongSizeAreRefused)
    {
        Yantra::SpectralChain chain(128);
        const auto signal = test_signal(3000, 5);

        EXPECT_THROW(static_cast<void>(chain.apply_gain_rows(signal, 32, [](size_t, size_t count) {
            return std::vector<double>(count * 128 - 1, 1.0);
        })),
            std::invalid_argument);
        EXPECT_THROW(static_cast<void>(chain.apply_gain_rows(signal, 0, [](size_t, size_t) { return std::vector<double> {}; })),
            std::invalid_argument);
        EXPECT_TRUE(chain.apply_gain_rows({}, 32, [](size_t, size_t) { return std::vector<double> {}; }).empty());
    }

} // namespace
} // namespace MayaFlux::Test
