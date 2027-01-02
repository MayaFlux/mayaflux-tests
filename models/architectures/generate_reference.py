"""Regenerates the exports of known architectures and their references.

Each is an architecture of transformers, or one written out here, made small with random
weights, exported by PyTorch and run by PyTorch. NAME.pt2 is the export as torch.export
gives it, compressed and with its weights to the digits of half precision, which keeps it
small. NAME.txt gives the shapes of what each run takes and gives, and NAME.ref those
values one after another as raw little endian float32. Those in FREE leave one axis free
and have a second run at another length.

Usage, from the project root, with torch 2.16 and transformers 5.12. No name for all:
    python3 tests/models/architectures/generate_reference.py [NAME...]
"""

import logging
import math
import os
import re
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import torch
import transformers as T
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).parent
READER = HERE.parents[2] / "src/MayaFlux/Yantra/Inference/ExportedModel.cpp"
torch.set_num_threads(2)


def lower(program):
    """Writes out every operator that the reader does not know by name."""
    known = set(re.findall(r'\{ "([\w]+\.[\w]+)", &T::', READER.read_text()))
    table = torch.export.default_decompositions()
    for operator in list(table.keys()):
        if str(operator).removeprefix("aten.") in known:
            del table[operator]
    return program.run_decompositions(table)


Z = {}


def zoo(f):
    Z[f.__name__] = f
    return f


class W(nn.Module):
    def __init__(s, m, names, pick=None, **fixed):
        super().__init__()
        s.m = m
        s.names = names
        s.pick = pick
        s.fixed = fixed

    def forward(s, *a):
        o = s.m(**dict(zip(s.names, a)), **s.fixed)
        if s.pick:
            return tuple(o[p] for p in s.pick) if len(s.pick) > 1 else o[s.pick[0]]
        return o[0]


ids = lambda n=12, v=90, b=1: torch.randint(3, v, (b, n))
img = lambda s=64, c=3: torch.randn(1, c, s, s)
tiny = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64)


# language
@zoo
def bert():
    return W(T.BertModel(T.BertConfig(vocab_size=99, **tiny)), ["input_ids"]), (ids(),)


@zoo
def gpt2():
    return W(T.GPT2LMHeadModel(T.GPT2Config(vocab_size=99, n_embd=32, n_layer=2, n_head=4)), ["input_ids"], use_cache=False), (ids(),)


def causal(c, cfg):
    return W(c(cfg), ["input_ids"], use_cache=False), (ids(),)


lm = dict(vocab_size=99, num_key_value_heads=2, max_position_embeddings=128, **tiny)


@zoo
def llama():
    return causal(T.LlamaForCausalLM, T.LlamaConfig(**lm))


@zoo
def qwen3():
    return causal(T.Qwen3ForCausalLM, T.Qwen3Config(head_dim=8, **lm))


@zoo
def gemma2():
    return causal(T.Gemma2ForCausalLM, T.Gemma2Config(head_dim=8, sliding_window=8, **lm))


@zoo
def phi3():
    return causal(T.Phi3ForCausalLM, T.Phi3Config(pad_token_id=0, **lm))


@zoo
def mixtral_moe():
    return causal(T.MixtralForCausalLM, T.MixtralConfig(num_local_experts=2, num_experts_per_tok=1, **lm))


@zoo
def mamba():
    return causal(T.MambaForCausalLM, T.MambaConfig(vocab_size=99, hidden_size=32, num_hidden_layers=2, state_size=8))


@zoo
def t5_encoder():
    return W(T.T5EncoderModel(T.T5Config(vocab_size=99, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4)), ["input_ids"]), (ids(),)


@zoo
def t5_seq2seq():
    return W(
        T.T5ForConditionalGeneration(T.T5Config(vocab_size=99, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4)),
        ["input_ids", "decoder_input_ids"],
        use_cache=False,
    ), (ids(), ids(7))


# vision
v = dict(image_size=64, **tiny)


@zoo
def vit():
    return W(T.ViTModel(T.ViTConfig(patch_size=16, **v)), ["pixel_values"]), (img(),)


@zoo
def dinov2():
    return W(T.Dinov2Model(T.Dinov2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, image_size=56, patch_size=14)), ["pixel_values"]), (
        img(56),
    )


@zoo
def swin():
    return W(T.SwinModel(T.SwinConfig(image_size=64, patch_size=4, embed_dim=16, depths=[2, 2], num_heads=[2, 4], window_size=4)), ["pixel_values"]), (img(),)


@zoo
def convnext():
    return W(T.ConvNextModel(T.ConvNextConfig(depths=[1, 1, 1, 1], hidden_sizes=[8, 16, 24, 32])), ["pixel_values"]), (img(),)


@zoo
def resnet():
    return W(T.ResNetModel(T.ResNetConfig(embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1], layer_type="basic")), ["pixel_values"]), (img(),)


@zoo
def mobilenet_v2():
    return W(T.MobileNetV2Model(T.MobileNetV2Config(depth_multiplier=0.35, image_size=64)), ["pixel_values"]), (img(),)


@zoo
def efficientnet():
    return W(T.EfficientNetModel(T.EfficientNetConfig(image_size=64, width_coefficient=0.35, depth_coefficient=0.35, hidden_dim=448)), ["pixel_values"]), (
        img(),
    )


@zoo
def segformer():
    return W(
        T.SegformerForSemanticSegmentation(
            T.SegformerConfig(depths=[1, 1, 1, 1], hidden_sizes=[16, 16, 32, 32], num_attention_heads=[1, 2, 4, 4], decoder_hidden_size=32, num_labels=5)
        ),
        ["pixel_values"],
    ), (img(),)


@zoo
def depth_anything():
    b = T.Dinov2Config(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        image_size=56,
        patch_size=14,
        out_features=["stage1", "stage2", "stage3", "stage4"],
        reshape_hidden_states=False,
    )
    return W(
        T.DepthAnythingForDepthEstimation(
            T.DepthAnythingConfig(
                backbone_config=b, patch_size=14, reassemble_hidden_size=32, neck_hidden_sizes=[8, 8, 16, 16], fusion_hidden_size=16, head_hidden_size=8
            )
        ),
        ["pixel_values"],
        ["predicted_depth"],
    ), (img(56),)


@zoo
def vitpose():
    b = T.VitPoseBackboneConfig(image_size=[64, 48], patch_size=[16, 16], out_features=["stage2"], **tiny)
    return W(T.VitPoseForPoseEstimation(T.VitPoseConfig(backbone_config=b, num_labels=5)), ["pixel_values"], ["heatmaps"]), (torch.randn(1, 3, 64, 48),)


@zoo
def yolos_detr():
    return W(
        T.YolosForObjectDetection(T.YolosConfig(image_size=[64, 64], patch_size=16, num_detection_tokens=8, **tiny)), ["pixel_values"], ["logits", "pred_boxes"]
    ), (img(),)


@zoo
def rt_detr():
    b = T.RTDetrResNetConfig(
        embedding_size=8, hidden_sizes=[8, 16, 24, 32], depths=[1, 1, 1, 1], layer_type="basic", out_features=["stage2", "stage3", "stage4"]
    )
    return W(
        T.RTDetrForObjectDetection(
            T.RTDetrConfig(
                backbone_config=b,
                encoder_in_channels=[16, 24, 32],
                encoder_hidden_dim=32,
                encoder_ffn_dim=32,
                encoder_attention_heads=4,
                d_model=32,
                num_queries=10,
                decoder_in_channels=[32, 32, 32],
                decoder_ffn_dim=32,
                decoder_layers=1,
                decoder_attention_heads=4,
                num_denoising=0,
                num_labels=5,
            )
        ),
        ["pixel_values"],
        ["logits", "pred_boxes"],
    ), (img(128),)


@zoo
def videomae():
    return W(T.VideoMAEModel(T.VideoMAEConfig(image_size=32, patch_size=16, num_frames=4, tubelet_size=2, **tiny)), ["pixel_values"]), (
        torch.randn(1, 4, 3, 32, 32),
    )


@zoo
def sam_vision():
    return W(
        T.SamVisionModel(
            T.SamVisionConfig(
                hidden_size=32,
                output_channels=16,
                num_hidden_layers=2,
                num_attention_heads=4,
                image_size=64,
                patch_size=16,
                mlp_dim=64,
                window_size=2,
                global_attn_indexes=[1],
            )
        ),
        ["pixel_values"],
    ), (img(),)


# sound
@zoo
def wav2vec2():
    return W(
        T.Wav2Vec2Model(
            T.Wav2Vec2Config(
                vocab_size=32,
                conv_dim=(16, 16, 16),
                conv_kernel=(10, 3, 3),
                conv_stride=(5, 2, 2),
                num_conv_pos_embeddings=16,
                num_conv_pos_embedding_groups=2,
                **tiny,
            )
        ),
        ["input_values"],
    ), (torch.randn(1, 1600),)


@zoo
def wavlm():
    return W(
        T.WavLMModel(
            T.WavLMConfig(
                vocab_size=32,
                conv_dim=(16, 16, 16),
                conv_kernel=(10, 3, 3),
                conv_stride=(5, 2, 2),
                num_conv_pos_embeddings=16,
                num_conv_pos_embedding_groups=2,
                **tiny,
            )
        ),
        ["input_values"],
    ), (torch.randn(1, 1600),)


@zoo
def whisper_encoder():
    m = T.WhisperModel(
        T.WhisperConfig(
            vocab_size=99,
            d_model=32,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=64,
            decoder_ffn_dim=64,
            max_source_positions=50,
            num_mel_bins=16,
            pad_token_id=0,
        )
    )
    return W(m.encoder, ["input_features"]), (torch.randn(1, 16, 100),)


@zoo
def audio_spectrogram():
    return W(T.ASTModel(T.ASTConfig(max_length=64, num_mel_bins=32, **tiny)), ["input_values"]), (torch.randn(1, 64, 32),)


@zoo
def clap_audio():
    return W(
        T.ClapAudioModel(
            T.ClapAudioConfig(
                spec_size=64,
                num_mel_bins=16,
                patch_size=4,
                patch_stride=[4, 4],
                patch_embeds_hidden_size=16,
                depths=[1, 1],
                num_attention_heads=[2, 4],
                window_size=4,
                hidden_size=32,
                enable_fusion=False,
            )
        ),
        ["input_features"],
        ["pooler_output"],
    ), (torch.randn(1, 1, 64, 16),)


@zoo
def dac_codec():
    m = T.DacModel(T.DacConfig(encoder_hidden_size=8, downsampling_ratios=[2, 4], decoder_hidden_size=32, n_codebooks=2, codebook_size=16, codebook_dim=4))
    return W(m, ["input_values"], ["audio_values"]), (torch.randn(1, 1, 320),)


@zoo
def hifigan_vocoder():
    return T.SpeechT5HifiGan(T.SpeechT5HifiGanConfig(model_in_dim=16, upsample_initial_channel=16, upsample_rates=[4, 2], upsample_kernel_sizes=[8, 4])), (
        torch.randn(20, 16),
    )


@zoo
def vits_tts_flow():
    class Coupling(nn.Module):
        def __init__(s):
            super().__init__()
            s.a = nn.Conv1d(4, 16, 1)
            s.b = nn.Conv1d(16, 16, 3, padding=1)
            s.c = nn.Conv1d(16, 8, 1)

        def forward(s, x):
            l, r = x.chunk(2, 1)
            m, g = s.c(torch.tanh(s.b(s.a(l)))).chunk(2, 1)
            return torch.cat([l, (r - m) * torch.exp(-g)], 1).flip(1)

    return nn.Sequential(Coupling(), Coupling()), (torch.randn(1, 8, 40),)


@zoo
def musicgen_decoder():
    return W(
        T.MusicgenForCausalLM(
            T.MusicgenDecoderConfig(
                vocab_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, ffn_dim=64, num_codebooks=2, pad_token_id=0, bos_token_id=0
            )
        ),
        ["input_ids"],
        use_cache=False,
    ), (torch.randint(0, 30, (2, 9)),)


# time series
@zoo
def patchtst():
    return W(
        T.PatchTSTForPrediction(
            T.PatchTSTConfig(
                num_input_channels=2,
                context_length=32,
                patch_length=8,
                patch_stride=8,
                prediction_length=8,
                d_model=16,
                num_attention_heads=2,
                num_hidden_layers=1,
                ffn_dim=32,
            )
        ),
        ["past_values"],
        ["prediction_outputs"],
    ), (torch.randn(1, 32, 2),)


@zoo
def patchtsmixer():
    return W(
        T.PatchTSMixerForPrediction(
            T.PatchTSMixerConfig(num_input_channels=2, context_length=32, patch_length=8, patch_stride=8, prediction_length=8, d_model=16, num_layers=1)
        ),
        ["past_values"],
        ["prediction_outputs"],
    ), (torch.randn(1, 32, 2),)


# several modes
@zoo
def clip():
    m = T.CLIPModel(
        T.CLIPConfig(
            text_config=dict(vocab_size=99, max_position_embeddings=32, eos_token_id=2, **tiny), vision_config=dict(patch_size=16, **v), projection_dim=16
        )
    )
    return W(m, ["input_ids", "pixel_values"], ["logits_per_image"]), (ids(), img())


@zoo
def siglip_vision():
    return W(T.SiglipVisionModel(T.SiglipVisionConfig(patch_size=16, **v)), ["pixel_values"]), (img(),)


@zoo
def perceiver():
    return W(
        T.PerceiverModel(
            T.PerceiverConfig(
                num_latents=8, d_latents=32, d_model=32, num_blocks=1, num_self_attends_per_block=1, num_self_attention_heads=4, num_cross_attention_heads=4
            )
        ),
        ["inputs"],
    ), (torch.randn(1, 20, 32),)


# generation, written plainly
def sinus(t, d):
    f = torch.exp(-math.log(10000) * torch.arange(d // 2) / (d // 2))
    a = t[:, None].float() * f[None]
    return torch.cat([torch.cos(a), torch.sin(a)], -1)


@zoo
def diffusion_unet():
    class Res(nn.Module):
        def __init__(s, i, o):
            super().__init__()
            s.n = nn.GroupNorm(4, i)
            s.a = nn.Conv2d(i, o, 3, padding=1)
            s.t = nn.Linear(32, 2 * o)
            s.m = nn.GroupNorm(4, o)
            s.b = nn.Conv2d(o, o, 3, padding=1)
            s.k = nn.Conv2d(i, o, 1)

        def forward(s, x, t):
            h = s.a(F.silu(s.n(x)))
            g, b = s.t(F.silu(t))[:, :, None, None].chunk(2, 1)
            return s.k(x) + s.b(F.silu(s.m(h) * (1 + g) + b))

    class U(nn.Module):
        def __init__(s):
            super().__init__()
            s.t = nn.Linear(16, 32)
            s.i = nn.Conv2d(4, 16, 3, padding=1)
            s.d = Res(16, 32)
            s.p = nn.Conv2d(32, 32, 3, 2, 1)
            s.m = Res(32, 32)
            s.q = nn.MultiheadAttention(32, 4, batch_first=True)
            s.x = nn.MultiheadAttention(32, 4, kdim=16, vdim=16, batch_first=True)
            s.u = Res(64, 16)
            s.o = nn.Conv2d(16, 4, 3, padding=1)

        def forward(s, x, t, c):
            t = s.t(sinus(t, 16))
            a = s.d(s.i(x), t)
            h = s.m(s.p(a), t)
            b, ch, w, z = h.shape
            y = h.flatten(2).transpose(1, 2)
            y = y + s.q(y, y, y)[0]
            y = y + s.x(y, c, c)[0]
            h = y.transpose(1, 2).reshape(b, ch, w, z)
            return s.o(s.u(torch.cat([F.interpolate(h, scale_factor=2.0), a], 1), t))

    return U(), (torch.randn(1, 4, 16, 16), torch.tensor([7.0]), torch.randn(1, 5, 16))


@zoo
def diffusion_sampler_loop():
    class Loop(nn.Module):
        def __init__(s):
            super().__init__()
            s.f = nn.Sequential(nn.Linear(9, 32), nn.SiLU(), nn.Linear(32, 8))

        def forward(s, x):
            for i in range(6):
                t = 1 - i / 6
                x = x - s.f(torch.cat([x, torch.full_like(x[:, :1], t)], 1)) / 6
            return x

    return Loop(), (torch.randn(3, 8),)


@zoo
def dit():
    class D(nn.Module):
        def __init__(s):
            super().__init__()
            s.p = nn.Conv2d(4, 32, 2, 2)
            s.a = nn.MultiheadAttention(32, 4, batch_first=True)
            s.n = nn.LayerNorm(32, elementwise_affine=False)
            s.m = nn.Linear(16, 128)
            s.f = nn.Sequential(nn.Linear(32, 64), nn.GELU(approximate="tanh"), nn.Linear(64, 32))
            s.o = nn.Linear(32, 16)

        def forward(s, x, t):
            h = s.p(x).flatten(2).transpose(1, 2)
            a, b, c, d = s.m(sinus(t, 16))[:, None].chunk(4, -1)
            y = s.n(h) * (1 + a) + b
            h = h + s.a(y, y, y)[0]
            h = h + d * s.f(s.n(h) * (1 + c))
            h = s.o(h)
            return torch.einsum("nhwpqc->nchpwq", h.reshape(1, 4, 4, 2, 2, 4)).reshape(1, 4, 8, 8)

    return D(), (torch.randn(1, 4, 8, 8), torch.tensor([3.0]))


@zoo
def vae_sampling():
    class V(nn.Module):
        def __init__(s):
            super().__init__()
            s.e = nn.Linear(16, 8)
            s.d = nn.Linear(4, 16)

        def forward(s, x):
            m, l = s.e(x).chunk(2, -1)
            return s.d(m + torch.randn_like(m) * torch.exp(0.5 * l))

    return V(), (torch.randn(2, 16),)


@zoo
def rvq_codebook():
    class Q(nn.Module):
        def __init__(s):
            super().__init__()
            s.c = nn.ParameterList([nn.Parameter(torch.randn(16, 8)) for _ in range(3)])

        def forward(s, x):
            r = x
            o = 0
            k = []
            for c in s.c:
                i = torch.cdist(r, c).argmin(-1)
                q = F.embedding(i, c)
                r = r - q
                o = o + q
                k.append(i)
            return o, torch.stack(k)

    return Q(), (torch.randn(1, 10, 8),)


# other shapes of model
@zoo
def graph_network():
    class G(nn.Module):
        def __init__(s):
            super().__init__()
            s.m = nn.Linear(16, 16)
            s.u = nn.Linear(24, 8)

        def forward(s, x, e):
            a, b = e[0].long(), e[1].long()
            m = torch.relu(s.m(torch.cat([x[a], x[b]], -1)))
            return s.u(torch.cat([x, torch.zeros(x.shape[0], 16).index_add(0, b, m)], -1))

    return G(), (torch.randn(6, 8), torch.randint(0, 6, (2, 14)))


@zoo
def nerf_field():
    class N(nn.Module):
        def __init__(s):
            super().__init__()
            s.f = nn.Sequential(nn.Linear(39, 64), nn.ReLU(), nn.Linear(64, 4))

        def forward(s, x):
            p = [x] + [g(2.0**i * x) for i in range(6) for g in (torch.sin, torch.cos)]
            o = s.f(torch.cat(p, -1))
            d = 1 - torch.exp(-F.relu(o[..., 3]))
            w = d * torch.cumprod(torch.cat([torch.ones_like(d[:, :1]), 1 - d + 1e-10], 1), 1)[:, :-1]
            return (w[..., None] * torch.sigmoid(o[..., :3])).sum(1)

    return N(), (torch.randn(4, 8, 3),)


@zoo
def cached_attention_step():
    class K(nn.Module):
        def __init__(s):
            super().__init__()
            s.e = nn.Embedding(50, 32)
            s.q = nn.Linear(32, 96)
            s.o = nn.Linear(32, 50)

        def forward(s, t, k, v):
            x = s.e(t.long())
            q, a, b = [y.reshape(1, -1, 4, 8).transpose(1, 2) for y in s.q(x).chunk(3, -1)]
            k = torch.cat([k, a], 2)
            v = torch.cat([v, b], 2)
            return s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, -1, 32)), k, v

    return K(), (torch.randint(0, 50, (1, 1)), torch.randn(1, 4, 5, 8), torch.randn(1, 4, 5, 8))


@zoo
def branch_on_value():
    class B(nn.Module):
        def __init__(s):
            super().__init__()
            s.a = nn.Linear(8, 8)
            s.b = nn.Linear(8, 8)

        def forward(s, x):
            return torch.cond(x.mean() > 0, lambda y: s.a(y), lambda y: s.b(y), (x,))

    return B(), (torch.randn(2, 8),)


@zoo
def control_policy():
    return nn.Sequential(nn.Linear(12, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4)), (torch.randn(5, 12),)


def loud(m, a):
    """Scales every layer so that what it gives has a deviation of 1."""

    def scale(layer, _, out):
        by = 1 / out.std().clamp(min=1e-20)
        if by.isfinite():
            layer.weight.mul_(by)
            return out * by if layer.bias is None else (out - shape(layer)) * by + shape(layer)

    def shape(layer):
        return layer.bias if isinstance(layer, nn.Linear) else layer.bias.view(-1, *[1] * (layer.weight.dim() - 2))

    with torch.no_grad():
        for q in m.parameters():
            if q.dim() > 1:
                q.copy_(torch.randn_like(q) / math.sqrt(q[0].numel()))
        hooks = [x.register_forward_hook(scale) for x in m.modules() if isinstance(x, (nn.Conv2d, nn.Linear))]
        m(*a)
        [h.remove() for h in hooks]


# These answer with next to nothing as transformers makes them, and agreeing on that proves nothing. The scores rt_detr picks its queries by are all the same.
FAINT = "efficientnet sam_vision mobilenet_v2 depth_anything hifigan_vocoder yolos_detr segformer rt_detr".split()
LOWERED = ["mamba"]
# The inputs with a free axis, and which it is.
FREE = dict(
    bert=([0], 1),
    musicgen_decoder=([0], 1),
    wav2vec2=([0], 1),
    vits_tts_flow=([0], 2),
    hifigan_vocoder=([0], 0),
    control_policy=([0], 0),
    graph_network=([1], 1),
    nerf_field=([0], 0),
    cached_attention_step=([1, 2], 2),
    diffusion_sampler_loop=([0], 0),
    gpt2=([0], 1),
    llama=([0], 1),
    qwen3=([0], 1),
    gemma2=([0], 1),
    phi3=([0], 1),
    t5_encoder=([0], 1),
    wavlm=([0], 1),
    perceiver=([0], 1),
    rvq_codebook=([0], 1),
    t5_seq2seq=([0, 1], 1),
)


def pack(program, path):
    with tempfile.NamedTemporaryFile(suffix=".pt2") as plain:
        torch.export.save(program, plain.name)
        with zipfile.ZipFile(plain.name) as whole, zipfile.ZipFile(path, "w") as small:
            root = whole.namelist()[0].split("/")[0]
            for entry in whole.infolist():
                if "/sample_inputs/" not in entry.filename:
                    name = path.stem + entry.filename.removeprefix(root)
                    small.writestr(zipfile.ZipInfo(name), whole.read(entry), zipfile.ZIP_DEFLATED, 9)


def write(name):
    torch.manual_seed(5)
    model, example = Z[name]()
    model = model.eval()
    if name in FAINT:
        loud(model, example)
    with torch.no_grad():
        for tensor in [*model.parameters(), *model.buffers()]:
            if tensor.is_floating_point():
                tensor.copy_(tensor.half().float())
        which, axis = FREE.get(name, ([], 0))
        shapes = tuple({axis: torch.export.Dim.AUTO} if i in which else None for i in range(len(example)))
        program = torch.export.export(model, example, dynamic_shapes=((shapes,) if isinstance(model, W) else shapes) if which else None)
        if name in LOWERED:
            program = lower(program)
        runs = [example]
        if which:
            runs.append(tuple(torch.cat([x, x.narrow(axis, 0, max(1, x.shape[axis] // 2))], axis) if i in which else x for i, x in enumerate(example)))
        pack(program, HERE / f"{name}.pt2")
        with open(HERE / f"{name}.txt", "w") as said, open(HERE / f"{name}.ref", "wb") as values:
            for given in runs:
                results = program.module()(*given)
                results = results if isinstance(results, (tuple, list)) else (results,)
                said.write("run\n")
                for kind, tensors in (("in", given), ("out", results)):
                    for tensor in tensors:
                        said.write(" ".join([kind, *map(str, tensor.shape)]) + "\n")
                        values.write(tensor.detach().float().contiguous().numpy().astype("<f4").tobytes())


for name in sys.argv[1:] or sorted(Z):
    write(name)
    print(name, flush=True)
