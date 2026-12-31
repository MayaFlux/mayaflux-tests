#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <filesystem>
#include <random>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/IO/Tensor/SafetensorsFormat.hpp"
#include "MayaFlux/Yantra/Analyzers/VadAnalyzer.hpp"
#include "MayaFlux/Yantra/Inference/Models/SileroVadModel.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))

namespace MayaFlux::Test {
namespace {

    namespace fs = std::filesystem;

    using namespace GpuDispatch;
    using IO::SafetensorsReader;
    using Kakshya::TensorData;
    using Kakshya::TensorSet;
    using Yantra::VadAnalyzerConfig;
    using Yantra::SileroVadModel;
    using Yantra::StandardVadAnalyzer;

    const fs::path k_silero_vad_weights = "data/tensors/silero/silero_vad_16k.safetensors";

    std::optional<TensorSet> silero_vad_load_weights()
    {
        if (!fs::exists(k_silero_vad_weights)) {
            return std::nullopt;
        }
        SafetensorsReader reader;
        if (!reader.open(k_silero_vad_weights.string())) {
            return std::nullopt;
        }
        return reader.read_tensors();
    }

    std::vector<double> doubles_of(const TensorSet& set, const char* name)
    {
        const auto values = set.find(name)->to_vector<float>().value_or(std::vector<float> {});
        return { values.begin(), values.end() };
    }

    std::vector<double> conv1d(const std::vector<double>& x, size_t c_in, size_t t_in, const std::vector<double>& w,
        const std::vector<double>& bias, size_t c_out, size_t k, size_t stride, size_t pad, bool relu)
    {
        const size_t t_out = (t_in + 2 * pad - k) / stride + 1;
        std::vector<double> out(c_out * t_out, 0.0);
        for (size_t co = 0; co < c_out; ++co) {
            for (size_t to = 0; to < t_out; ++to) {
                double acc = bias.empty() ? 0.0 : bias[co];
                for (size_t ci = 0; ci < c_in; ++ci) {
                    for (size_t tap = 0; tap < k; ++tap) {
                        const long ti = static_cast<long>(to * stride + tap) - static_cast<long>(pad);
                        if (ti < 0 || ti >= static_cast<long>(t_in)) {
                            continue;
                        }
                        acc += w[(co * c_in + ci) * k + tap] * x[ci * t_in + static_cast<size_t>(ti)];
                    }
                }
                out[co * t_out + to] = relu ? std::max(acc, 0.0) : acc;
            }
        }
        return out;
    }

    double sigmoid(double v)
    {
        return 1.0 / (1.0 + std::exp(-v));
    }

    class HostSilero {
    public:
        explicit HostSilero(const TensorSet& set)
            : m_stft(doubles_of(set, "stft_conv.weight"))
            , m_c1w(doubles_of(set, "conv1.weight"))
            , m_c1b(doubles_of(set, "conv1.bias"))
            , m_c2w(doubles_of(set, "conv2.weight"))
            , m_c2b(doubles_of(set, "conv2.bias"))
            , m_c3w(doubles_of(set, "conv3.weight"))
            , m_c3b(doubles_of(set, "conv3.bias"))
            , m_c4w(doubles_of(set, "conv4.weight"))
            , m_c4b(doubles_of(set, "conv4.bias"))
            , m_wih(doubles_of(set, "lstm_cell.weight_ih"))
            , m_whh(doubles_of(set, "lstm_cell.weight_hh"))
            , m_bih(doubles_of(set, "lstm_cell.bias_ih"))
            , m_bhh(doubles_of(set, "lstm_cell.bias_hh"))
            , m_fw(doubles_of(set, "final_conv.weight"))
            , m_fb(doubles_of(set, "final_conv.bias")[0])
            , m_tail(64, 0.0)
            , m_h(128, 0.0)
            , m_c(128, 0.0)
        {
        }

        double step(std::span<const double> chunk)
        {
            std::vector<double> sequence(m_tail);
            sequence.insert(sequence.end(), chunk.begin(), chunk.end());
            std::vector<double> padded(sequence);
            for (size_t j = 0; j < 64; ++j) {
                padded.push_back(sequence[574 - j]);
            }

            const auto transform = conv1d(padded, 1, 640, m_stft, {}, 258, 256, 128, 0, false);
            std::vector<double> magnitude(129 * 4);
            for (size_t c = 0; c < 129; ++c) {
                for (size_t t = 0; t < 4; ++t) {
                    const double re = transform[c * 4 + t];
                    const double im = transform[(129 + c) * 4 + t];
                    magnitude[c * 4 + t] = std::sqrt(re * re + im * im);
                }
            }
            const auto e1 = conv1d(magnitude, 129, 4, m_c1w, m_c1b, 128, 3, 1, 1, true);
            const auto e2 = conv1d(e1, 128, 4, m_c2w, m_c2b, 64, 3, 2, 1, true);
            const auto e3 = conv1d(e2, 64, 2, m_c3w, m_c3b, 64, 3, 2, 1, true);
            const auto x = conv1d(e3, 64, 1, m_c4w, m_c4b, 128, 3, 1, 1, true);

            std::vector<double> gates(512);
            for (size_t r = 0; r < 512; ++r) {
                double acc = m_bih[r] + m_bhh[r];
                for (size_t j = 0; j < 128; ++j) {
                    acc += m_wih[r * 128 + j] * x[j] + m_whh[r * 128 + j] * m_h[j];
                }
                gates[r] = acc;
            }
            for (size_t u = 0; u < 128; ++u) {
                const double i = sigmoid(gates[u]);
                const double f = sigmoid(gates[128 + u]);
                const double g = std::tanh(gates[256 + u]);
                const double o = sigmoid(gates[384 + u]);
                m_c[u] = f * m_c[u] + i * g;
                m_h[u] = o * std::tanh(m_c[u]);
            }

            double logit = m_fb;
            for (size_t u = 0; u < 128; ++u) {
                logit += m_fw[u] * std::max(m_h[u], 0.0);
            }
            m_tail.assign(sequence.end() - 64, sequence.end());
            return sigmoid(logit);
        }

    private:
        std::vector<double> m_stft, m_c1w, m_c1b, m_c2w, m_c2b, m_c3w, m_c3b, m_c4w, m_c4b;
        std::vector<double> m_wih, m_whh, m_bih, m_bhh, m_fw;
        double m_fb;
        std::vector<double> m_tail, m_h, m_c;
    };

    std::vector<float> test_audio(size_t chunks)
    {
        std::mt19937_64 engine(11);
        std::uniform_real_distribution<double> noise(-1.0, 1.0);
        std::vector<float> out(chunks * 512);
        for (size_t i = 0; i < out.size(); ++i) {
            const size_t chunk = i / 512;
            double value = 0.0;
            if (chunk % 4 == 0) {
                value = 0.2 * noise(engine);
            } else if (chunk % 4 == 1) {
                for (int h = 1; h <= 8; ++h) {
                    value += std::sin(2.0 * std::numbers::pi * h * static_cast<double>(i) / 100.0) / h;
                }
                value *= 0.4;
            } else if (chunk % 4 == 2) {
                value = 0.0;
            } else {
                value = 0.6 * noise(engine);
            }
            out[i] = static_cast<float>(value);
        }
        return out;
    }

    template <typename Fixture>
    class SileroVadGpuTest : public Fixture { };

    using HardwareOptions = ::testing::Types<GpuDispatchFixture<true>, GpuDispatchFixture<false>>;
    TYPED_TEST_SUITE(SileroVadGpuTest, HardwareOptions);

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, ProbabilitiesMatchAnIndependentHostForwardPass, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        const auto audio = test_audio(48);
        SileroVadModel model(*weights);

        const auto got = model.process(audio);

        HostSilero host(*weights);
        ASSERT_EQ(got.size(), 48U);
        for (size_t n = 0; n < got.size(); ++n) {
            std::vector<double> chunk(audio.begin() + static_cast<long>(n * 512), audio.begin() + static_cast<long>((n + 1) * 512));
            EXPECT_NEAR(got[n], host.step(chunk), 1.0e-3) << "chunk " << n;
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, ASplitStreamGivesTheSameProbabilitiesAsOneCall, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        const auto audio = test_audio(20);
        SileroVadModel whole(*weights);
        SileroVadModel split(*weights);

        const auto want = whole.process(audio);
        auto got = split.process(std::span<const float>(audio).first(700));
        const auto rest = split.process(std::span<const float>(audio).subspan(700));
        got.insert(got.end(), rest.begin(), rest.end());

        ASSERT_EQ(got.size(), want.size());
        for (size_t n = 0; n < want.size(); ++n) {
            EXPECT_NEAR(got[n], want[n], 1.0e-5) << "chunk " << n;
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, ACompletedChunkLeavesThePartialOneWaitingUntilFlushed, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        auto audio = test_audio(2);
        SileroVadModel partial(*weights);
        SileroVadModel padded(*weights);

        const auto first = partial.process(std::span<const float>(audio).first(1000));
        EXPECT_EQ(first.size(), 1U);
        EXPECT_EQ(partial.pending(), 488U);
        const auto flushed = partial.flush();
        EXPECT_EQ(partial.pending(), 0U);
        EXPECT_TRUE(partial.flush().empty());

        std::fill(audio.begin() + 1000, audio.end(), 0.0F);
        const auto want = padded.process(audio);
        ASSERT_EQ(flushed.size(), 1U);
        ASSERT_EQ(want.size(), 2U);
        EXPECT_NEAR(first[0], want[0], 1.0e-5);
        EXPECT_NEAR(flushed[0], want[1], 1.0e-5);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, ResetRestoresTheInitialState, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        const auto audio = test_audio(12);
        SileroVadModel model(*weights);

        const auto first = model.process(audio);
        model.reset();
        const auto second = model.process(audio);

        ASSERT_EQ(first.size(), second.size());
        for (size_t n = 0; n < first.size(); ++n) {
            EXPECT_EQ(first[n], second[n]);
        }
    }

    template <typename Source>
    auto silero_vad_collected(Source& source)
    {
        while (!source.ready()) {
            std::this_thread::yield();
        }
        return source.collect();
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, ASubmittedStreamGivesTheSameProbabilitiesAsProcess, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        const auto audio = test_audio(20);
        SileroVadModel whole(*weights);
        SileroVadModel submitted(*weights);
        const auto want = whole.process(audio);

        std::vector<float> got;
        size_t at = 0;
        for (const size_t size : { size_t { 100 }, size_t { 700 }, size_t { 3 }, audio.size() - 803 }) {
            ASSERT_TRUE(submitted.submit(std::span<const float>(audio).subspan(at, size)));
            at += size;
            const auto part = silero_vad_collected(submitted);
            ASSERT_TRUE(part.has_value());
            got.insert(got.end(), part->begin(), part->end());
        }

        ASSERT_EQ(got.size(), want.size());
        for (size_t n = 0; n < want.size(); ++n) {
            EXPECT_NEAR(got[n], want[n], 1.0e-5) << "chunk " << n;
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, OneSubmissionIsOutstandingAtATime, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        const auto audio = test_audio(2);
        SileroVadModel model(*weights);
        EXPECT_TRUE(model.ready());
        EXPECT_FALSE(model.collect().has_value());

        ASSERT_TRUE(model.submit(audio));
        EXPECT_FALSE(model.submit(audio));
        EXPECT_THROW(std::ignore = model.process(audio), std::logic_error);
        EXPECT_THROW(std::ignore = model.record(audio), std::logic_error);
        EXPECT_THROW(std::ignore = model.flush(), std::logic_error);

        const auto first = silero_vad_collected(model);
        ASSERT_TRUE(first.has_value());
        EXPECT_EQ(first->size(), 2U);
        EXPECT_FALSE(model.collect().has_value());
        EXPECT_TRUE(model.submit(audio));
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, ASubmissionShortOfAChunkKeepsItsSamples, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        SileroVadModel model(*weights);

        ASSERT_TRUE(model.submit(std::vector<float>(100, 0.0F)));
        const auto none = silero_vad_collected(model);
        ASSERT_TRUE(none.has_value());
        EXPECT_TRUE(none->empty());
        EXPECT_EQ(model.pending(), 100U);

        ASSERT_TRUE(model.submit(std::vector<float>(100, 0.0F), true));
        const auto tail = silero_vad_collected(model);
        ASSERT_TRUE(tail.has_value());
        EXPECT_EQ(tail->size(), 1U);
        EXPECT_EQ(model.pending(), 0U);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, ResetDiscardsAnOutstandingSubmission, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        const auto audio = test_audio(6);
        SileroVadModel model(*weights);
        const auto want = model.process(audio);
        model.reset();

        ASSERT_TRUE(model.submit(audio));
        model.reset();
        EXPECT_FALSE(model.collect().has_value());
        EXPECT_EQ(model.process(audio), want);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, TheAnalyzerSubmitsWithPositionsAndEmbeddings, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        const auto audio = test_audio(4);
        VadAnalyzerConfig config;
        config.keep_embeddings = true;
        StandardVadAnalyzer blocking(*weights, config);
        StandardVadAnalyzer submitted(*weights, config);
        const std::vector<double> clip(audio.begin(), audio.begin() + 1024);
        const std::vector<double> more(audio.begin() + 1024, audio.end());
        const auto want_first = blocking.analyze_speech(std::vector<Kakshya::DataVariant> { clip });
        const auto want_second = blocking.analyze_speech(std::vector<Kakshya::DataVariant> { more });

        ASSERT_TRUE(submitted.submit(std::vector<Kakshya::DataVariant> { clip }));
        const auto first = silero_vad_collected(submitted);
        ASSERT_TRUE(submitted.submit(std::vector<Kakshya::DataVariant> { more }));
        const auto second = silero_vad_collected(submitted);

        ASSERT_TRUE(first.has_value());
        ASSERT_TRUE(second.has_value());
        EXPECT_EQ(first->chunk_positions, want_first.chunk_positions);
        EXPECT_EQ(second->chunk_positions, want_second.chunk_positions);
        EXPECT_EQ(first->probabilities, want_first.probabilities);
        EXPECT_EQ(second->embeddings, want_second.embeddings);
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, TheAnalyzerRefusesToSubmitTwoChannels, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        StandardVadAnalyzer analyzer(*weights);
        const std::vector<double> channel(1024, 0.0);

        EXPECT_FALSE(analyzer.submit(std::vector<Kakshya::DataVariant> { channel, channel }));
        EXPECT_FALSE(analyzer.collect().has_value());
        EXPECT_TRUE(analyzer.submit(std::vector<Kakshya::DataVariant> { channel }));
    }

    std::vector<float> silero_vad_read_floats(const fs::path& path)
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            return {};
        }
        std::vector<float> out(static_cast<size_t>(file.tellg()) / sizeof(float));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
        return out;
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, ProbabilitiesMatchTheOriginalNetworkOnTheReferenceSignal, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::repo_assets, ::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        const auto audio = silero_vad_read_floats("tests/models/silero/silero_reference_audio.f32");
        const auto want = silero_vad_read_floats("tests/models/silero/silero_reference_probabilities.f32");
        if (!weights || audio.empty() || want.empty()) {
            GTEST_SKIP() << "the Silero weights or the reference fixture are not present";
        }
        ASSERT_EQ(audio.size(), want.size() * 512);
        SileroVadModel model(*weights);

        const auto got = model.process(audio);

        ASSERT_EQ(got.size(), want.size());
        for (size_t n = 0; n < want.size(); ++n) {
            EXPECT_NEAR(got[n], want[n], 2.0e-3) << "chunk " << n;
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, SilenceIsNotSpeech, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        SileroVadModel model(*weights);

        const auto probabilities = model.process(std::vector<float>(512 * 16, 0.0F));

        ASSERT_EQ(probabilities.size(), 16U);
        for (const float p : probabilities) {
            EXPECT_GE(p, 0.0F);
            EXPECT_LT(p, 0.5F);
        }
    }

    MAYAFLUX_TEST_WITH(TYPED_TEST, SileroVadGpuTest, TheAnalyzerContinuesAStreamAndFlushesTheTail, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights, ::MayaFlux::Test::Meta::Capability::vulkan>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        const auto audio = test_audio(4);
        VadAnalyzerConfig config;
        config.flush_tail = true;
        StandardVadAnalyzer analyzer(*weights, config);
        std::vector<double> clip(audio.begin(), audio.begin() + 1000);
        std::vector<double> more(audio.begin() + 1000, audio.end());

        const auto first = analyzer.analyze_speech(std::vector<Kakshya::DataVariant> { clip });
        const auto second = analyzer.analyze_speech(std::vector<Kakshya::DataVariant> { more });

        ASSERT_EQ(first.probabilities.size(), 2U);
        EXPECT_EQ(first.chunk_positions[0], (std::pair<size_t, size_t> { 0, 512 }));
        EXPECT_EQ(first.chunk_positions[1], (std::pair<size_t, size_t> { 512, 1024 }));
        ASSERT_FALSE(second.probabilities.empty());
        EXPECT_EQ(second.chunk_positions[0].first, 1024U);

        analyzer.reset();
        const auto again = analyzer.analyze_speech(std::vector<Kakshya::DataVariant> { clip });
        ASSERT_EQ(again.probabilities.size(), 2U);
        EXPECT_EQ(again.chunk_positions[0].first, 0U);
        EXPECT_EQ(again.probabilities, first.probabilities);
    }

    TEST(SileroVadRateTest, TheDefaultRateIsTheOneTheNetworkRunsAt)
    {
        const VadAnalyzerConfig config;

        EXPECT_EQ(config.sample_rate, 16000.0);
        EXPECT_EQ(StandardVadAnalyzer::diagnose(config), "");
    }

    TEST(SileroVadRateTest, AnotherRateIsRefusedWithItsReason)
    {
        VadAnalyzerConfig config;
        config.sample_rate = 48000.0;

        EXPECT_EQ(StandardVadAnalyzer::diagnose(config),
            "sample_rate 48000 is not the 16000 Hz the network runs at; convert the input first, for example with Kinesis::Discrete::Resampler");
    }

    TEST(SileroVadRateTest, ARateThatIsNotANumberOrIsZeroIsRefused)
    {
        VadAnalyzerConfig config;
        config.sample_rate = std::numeric_limits<double>::quiet_NaN();
        EXPECT_FALSE(StandardVadAnalyzer::diagnose(config).empty());

        config.sample_rate = 0.0;
        EXPECT_FALSE(StandardVadAnalyzer::diagnose(config).empty());
    }

    MAYAFLUX_TEST_WITH(TEST, SileroVadRateTest, TheAnalyzerRefusesAnotherRateAtConstructionAndWhenTheConfigChanges, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights>() }))
    {
        const auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        VadAnalyzerConfig wrong;
        wrong.sample_rate = 44100.0;

        EXPECT_THROW(StandardVadAnalyzer(*weights, wrong), std::invalid_argument);

        StandardVadAnalyzer analyzer(*weights);
        analyzer.set_config(wrong);
        EXPECT_ANY_THROW(std::ignore = analyzer.analyze_speech(std::vector<Kakshya::DataVariant> { std::vector<double>(2048, 0.0) }));
    }

    MAYAFLUX_TEST_WITH(TEST, SileroVadWeightsTest, DiagnoseNamesTheFirstProblem, (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::silero_weights>() }))
    {
        const TensorSet empty;
        EXPECT_EQ(SileroVadModel::diagnose(empty), "missing tensor 'stft_conv.weight'");

        auto weights = silero_vad_load_weights();
        if (!weights) {
            GTEST_SKIP() << "data/tensors/silero/silero_vad_16k.safetensors is not present";
        }
        EXPECT_EQ(SileroVadModel::diagnose(*weights), "");

        auto wrong = TensorData::from_values<float>(std::vector<float>(64, 0.0F), { 64 }, "conv1.bias");
        ASSERT_TRUE(wrong.has_value());
        TensorSet altered;
        for (const auto& tensor : weights->tensors) {
            if (tensor.spec().name == "conv1.bias") {
                altered.tensors.push_back(std::move(*wrong));
            } else {
                altered.tensors.push_back(tensor);
            }
        }
        EXPECT_EQ(SileroVadModel::diagnose(altered), "tensor 'conv1.bias' has shape [64] but [128] is required");
    }

    TEST(SileroVadWeightsTest, TheAnalyzerRejectsWeightsThatDoNotFit)
    {
        EXPECT_THROW(StandardVadAnalyzer { TensorSet {} }, std::invalid_argument);
    }

}
}
