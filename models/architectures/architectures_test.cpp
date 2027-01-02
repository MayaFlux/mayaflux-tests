#include "gtest/gtest.h"
#include "../../support/test_metadata.hpp"

#include <filesystem>
#include <fstream>

#include "../../support/gpu_dispatch_test_support.hpp"

#include "MayaFlux/Yantra/Executors/InferenceExecutionContext.hpp"

MAYAFLUX_TEST_FILE((::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::integration, ::MayaFlux::Test::Meta::requirements<::MayaFlux::Test::Meta::Capability::vulkan>() }))

namespace MayaFlux::Test {
namespace {

    const std::filesystem::path k_architectures = "tests/models/architectures";

    /** Those that run as PyTorch does. */
    const std::vector<std::string> k_running {
        "audio_spectrogram", "bert", "cached_attention_step", "clap_audio", "clip", "control_policy", "convnext", "dac_codec", "depth_anything",
        "diffusion_sampler_loop", "diffusion_unet", "dinov2", "dit", "efficientnet", "gemma2", "gpt2", "graph_network", "hifigan_vocoder", "llama",
        "mamba", "mobilenet_v2", "musicgen_decoder", "nerf_field", "patchtsmixer", "patchtst", "perceiver", "phi3", "qwen3", "resnet", "rt_detr",
        "rvq_codebook", "sam_vision", "segformer", "siglip_vision", "swin", "t5_encoder", "t5_seq2seq", "videomae", "vit", "vitpose", "vits_tts_flow",
        "wav2vec2", "wavlm", "whisper_encoder", "yolos_detr"
    };

    /** Those that are refused, and what the reason names. */
    const std::vector<std::pair<std::string, std::string>> k_refused {
        { "branch_on_value", "higher_order.cond" },
        { "mixtral_moe", "histc.default" },
        { "vae_sampling", "randn_like.default" }
    };

    std::string architecture_file(const std::string& name) { return (k_architectures / (name + ".pt2")).string(); }

    /** What one run takes and gives: a shape for each tensor and its values. */
    struct ArchitectureRun {
        using Tensor = std::pair<std::vector<uint64_t>, std::vector<float>>;
        std::vector<Tensor> in;
        std::vector<Tensor> out;
    };

    std::vector<ArchitectureRun> architecture_runs(const std::string& name)
    {
        std::ifstream shapes(k_architectures / (name + ".txt"));
        std::ifstream values(k_architectures / (name + ".ref"), std::ios::binary);
        std::vector<ArchitectureRun> runs;
        for (std::string line; std::getline(shapes, line);) {
            std::istringstream words(line);
            std::string kind;
            words >> kind;
            if (kind == "run") {
                runs.emplace_back();
                continue;
            }
            const std::vector<uint64_t> shape { std::istream_iterator<uint64_t>(words), {} };
            std::vector<float> held(std::accumulate(shape.begin(), shape.end(), uint64_t { 1 }, std::multiplies {}));
            values.read(reinterpret_cast<char*>(held.data()), static_cast<std::streamsize>(held.size() * sizeof(float)));
            EXPECT_TRUE(values.good()) << name << " has fewer values than its shapes say";
            (kind == "in" ? runs.back().in : runs.back().out).emplace_back(shape, std::move(held));
        }
        return runs;
    }

    class ArchitectureGpuTest : public GpuDispatch::GpuDispatchFixture<true>, public ::testing::WithParamInterface<std::string> { };

    TEST_P(ArchitectureGpuTest, GivesTheNumbersPyTorchGivesAtEveryLengthItsFileLeavesFree)
    {
        constexpr float tolerance = 3.0e-5F;
        constexpr float faint = 1.0e-3F;
        const auto model = Yantra::read_exported_model(architecture_file(GetParam()));
        ASSERT_TRUE(model) << model.error();
        Yantra::InferenceExecutionContext context(*model);
        const auto inputs = context.graph().inputs();
        const auto outputs = context.graph().outputs();
        const auto runs = architecture_runs(GetParam());
        ASSERT_FALSE(runs.empty());
        for (const auto& run : runs) {
            ASSERT_EQ(inputs.size(), run.in.size());
            ASSERT_EQ(outputs.size(), run.out.size());
            for (size_t i = 0; i < inputs.size(); ++i) {
                context.set(inputs[i], run.in[i].first, run.in[i].second);
            }
            context.record();
            for (size_t i = 0; i < outputs.size(); ++i) {
                SCOPED_TRACE(std::format("output {}, first input {} long", i, run.in.front().second.size()));
                const auto got = context.read(outputs[i]);
                const auto& want = run.out[i].second;
                ASSERT_EQ(got.size(), want.size());
                const float most = std::abs(*std::ranges::max_element(want, {}, [](float value) { return std::abs(value); }));
                ASSERT_GT(most, faint) << "a reference of next to nothing proves nothing";
                for (size_t k = 0; k < got.size(); ++k) {
                    ASSERT_NEAR(got[k], want[k], tolerance * most) << "element " << k;
                }
            }
        }
    }

    INSTANTIATE_TEST_SUITE_P(Known, ArchitectureGpuTest, ::testing::ValuesIn(k_running), [](const auto& info) { return info.param; });

    MAYAFLUX_TEST_WITH(TEST, ArchitectureTest, WhatCannotRunIsRefusedByTheNameOfTheOperator,
        (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        for (const auto& [name, reason] : k_refused) {
            const auto model = Yantra::read_exported_model(architecture_file(name));
            ASSERT_FALSE(model) << name << " runs now; move it to those that do";
            EXPECT_NE(model.error().find(reason), std::string::npos) << model.error();
        }
    }

    MAYAFLUX_TEST_WITH(TEST, ArchitectureTest, EveryExportIsOneOfThose,
        (::MayaFlux::Test::Meta::Annotation { ::MayaFlux::Test::Meta::Kind::contract, ::MayaFlux::Test::Meta::requirements<>() }))
    {
        size_t files = 0;
        for (const auto& entry : std::filesystem::directory_iterator(k_architectures)) {
            if (entry.path().extension() == ".pt2") {
                ++files;
                const auto name = entry.path().stem().string();
                EXPECT_TRUE(std::ranges::contains(k_running, name) || std::ranges::contains(k_refused, name, &std::pair<std::string, std::string>::first)) << name;
            }
        }
        EXPECT_EQ(files, k_running.size() + k_refused.size());
    }

} // namespace
} // namespace MayaFlux::Test
