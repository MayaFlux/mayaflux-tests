"""Regenerates the DINOv2 reference fixture.

Runs a plain reading of the network, in torch, with the weights of
dinov2_vits14.safetensors and its heads, on a fixed synthetic image, and writes
the image and what each stage of the C++ model must give, as raw little endian
float32. The reading follows facebookresearch/dinov2 at commit 7764ea0f91: the
position grid is resampled with bicubic interpolation and a scale factor of
(extent + 0.1) / 37, the segmentation heads apply batch normalisation and a 1 by
1 convolution to the last block's normalised patch tokens, and the ImageNet head
reads the class token joined with the mean of the patch tokens. The Hugging Face
safetensors were found equal to the original dinov2_vits14_pretrain.pth, tensor
for tensor, on 2026-12-10.

Usage, from the project root:
    python3 tests/models/dinov2/generate_reference.py data/tensors/dinov2_vits14 tests/models/dinov2

The first argument is the directory fetch_assets.py fills. Needs numpy and torch.
The image is synthetic: gradients, a disc, stripes and noise. It is not a
photograph, so the labels the heads give it are not meaningful; the comparison
is numerical.

Writes dinov2_reference_image.f32 (planar, normalised, 3 * 112 * 168),
dinov2_reference_tokens.f32 (97 tokens of 384, token after token),
dinov2_reference_square_tokens.f32 (65 tokens, the left 112 by 112 pixels of the image),
dinov2_reference_imagenet.f32 (1000 scores), dinov2_reference_ade20k.f32 and
dinov2_reference_voc2012.f32 (a row for each class, one value for each of the 96
patches), and the same two from the multi-scale heads, which read the last four
blocks each put through the final layer norm and stacked: dinov2_reference_ade20k_ms.f32
and dinov2_reference_voc2012_ms.f32. dinov2_reference_depth.f32 is the NYU linear depth
head's map, 32 rows of 48 cells: the last block's tokens before the final layer norm, each
patch joined with the class token, resized 4 times bilinearly without aligned corners,
through the 1 by 1 convolution, and the depth its 256 bins from 0.001 to 10 expect, each
weighing relu plus 0.1, as BNHead does at the commit above. dinov2_reference_grid37_tokens.f32 holds tokens 0, 1, 37, 38,
700 and 1369 of a 518 by 518 image, the learned 37 by 37 grid, whose pixels are
((7x + 13y + 31c) mod 256) / 255 before normalising; there the position table is
used as it is, as the original code does.
"""

import json
import struct
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings('ignore')

HEIGHT = 112
WIDTH = 168
PATCH = 14
GRID = 37
WIDTH_CH = 384
HEADS = 6
HEAD_DIM = 64
BLOCKS = 12


def read_safetensors(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        header.pop('__metadata__', None)
        out = {}
        for key, entry in header.items():
            start, stop = entry['data_offsets']
            f.seek(base + start)
            out[key] = torch.from_numpy(np.frombuffer(f.read(stop - start), dtype=np.float32).copy()).reshape(entry['shape'])
        return out


def synthetic_image():
    rng = np.random.default_rng(20261210)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    red = x / WIDTH
    green = y / HEIGHT
    blue = 0.5 + 0.5 * np.sin(2.0 * np.pi * (x + y) / 40.0)
    disc = ((x - 60.0) ** 2 + (y - 50.0) ** 2) < 28.0 ** 2
    red = np.where(disc, 0.9, red)
    green = np.where(disc, 0.2, green)
    stripes = ((x // 12).astype(int) % 2 == 0) & (x > 100)
    blue = np.where(stripes, 0.1, blue)
    image = np.stack([red, green, blue]) + rng.normal(0.0, 0.02, (3, HEIGHT, WIDTH))
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def positions(table, h0, w0):
    if h0 == GRID and w0 == GRID:
        return table
    cls = table[:, :1]
    grid = table[:, 1:].reshape(1, GRID, GRID, WIDTH_CH)
    patch = grid.permute(0, 3, 1, 2)
    resized = F.interpolate(patch, scale_factor=((h0 + 0.1) / GRID, (w0 + 0.1) / GRID), mode='bicubic')
    assert resized.shape[-2:] == (h0, w0)
    return torch.cat([cls, resized.permute(0, 2, 3, 1).reshape(1, h0 * w0, WIDTH_CH)], 1)


def forward(x, w, stacked=False, before_norm=False):
    h0, w0 = x.shape[2] // PATCH, x.shape[3] // PATCH
    t = F.conv2d(x, w['embeddings.patch_embeddings.projection.weight'], w['embeddings.patch_embeddings.projection.bias'], stride=PATCH)
    t = t.flatten(2).transpose(1, 2)
    t = torch.cat([w['embeddings.cls_token'], t], 1)
    t = t + positions(w['embeddings.position_embeddings'], h0, w0)
    last = []
    for i in range(BLOCKS):
        p = f'encoder.layer.{i}.'
        y = F.layer_norm(t, (WIDTH_CH,), w[p + 'norm1.weight'], w[p + 'norm1.bias'], 1e-6)
        def project(name):
            return F.linear(y, w[p + f'attention.attention.{name}.weight'], w[p + f'attention.attention.{name}.bias']).reshape(1, -1, HEADS, HEAD_DIM).transpose(1, 2)
        q, k, v = project('query'), project('key'), project('value')
        a = torch.softmax(q @ k.transpose(-1, -2) * HEAD_DIM ** -0.5, -1) @ v
        a = F.linear(a.transpose(1, 2).reshape(1, -1, WIDTH_CH), w[p + 'attention.output.dense.weight'], w[p + 'attention.output.dense.bias'])
        t = t + a * w[p + 'layer_scale1.lambda1']
        y = F.layer_norm(t, (WIDTH_CH,), w[p + 'norm2.weight'], w[p + 'norm2.bias'], 1e-6)
        y = F.linear(F.gelu(F.linear(y, w[p + 'mlp.fc1.weight'], w[p + 'mlp.fc1.bias'])), w[p + 'mlp.fc2.weight'], w[p + 'mlp.fc2.bias'])
        t = t + y * w[p + 'layer_scale2.lambda1']
        if i >= BLOCKS - 4:
            last.append(F.layer_norm(t, (WIDTH_CH,), w['layernorm.weight'], w['layernorm.bias'], 1e-6))
    if stacked:
        return torch.cat(last, -1)
    if before_norm:
        return t
    return F.layer_norm(t, (WIDTH_CH,), w['layernorm.weight'], w['layernorm.bias'], 1e-6)


def segmentation_scores(tokens, head):
    sd = head.get('state_dict', head)
    g = 'decode_head.'
    channels = tokens.shape[-1]
    patches = tokens[:, 1:].transpose(1, 2).reshape(1, channels, HEIGHT // PATCH, WIDTH // PATCH)
    bn = F.batch_norm(patches, sd[g + 'bn.running_mean'], sd[g + 'bn.running_var'], sd[g + 'bn.weight'], sd[g + 'bn.bias'], False, 0.0, 1e-5)
    return F.conv2d(bn, sd[g + 'conv_seg.weight'], sd[g + 'conv_seg.bias'])[0].flatten(1)


def depth_map(tokens, head):
    sd = head['state_dict']
    patches = tokens[:, 1:].transpose(1, 2).reshape(1, WIDTH_CH, HEIGHT // PATCH, WIDTH // PATCH)
    cls = tokens[:, 0, :, None, None].expand_as(patches)
    joined = torch.cat((patches, cls), 1)
    fine = F.interpolate(joined, size=[4 * s for s in patches.shape[2:]], mode='bilinear', align_corners=False)
    logit = torch.relu(F.conv2d(fine, sd['decode_head.conv_depth.weight'], sd['decode_head.conv_depth.bias'])) + 0.1
    logit = logit / logit.sum(dim=1, keepdim=True)
    bins = torch.linspace(0.001, 10.0, logit.shape[1])
    return torch.einsum('ikmn,k->imn', [logit, bins])[0]


GRID_TOKENS = (0, 1, 37, 38, 700, 1369)


def grid_image():
    side = GRID * PATCH
    y, x = np.mgrid[0:side, 0:side]
    planes = []
    for c in range(3):
        planes.append(((x * 7 + y * 13 + c * 31) % 256).astype(np.float32) / np.float32(255.0))
    return np.stack(planes).astype(np.float32)


def main(asset, out):
    asset, out = Path(asset), Path(out)
    w = read_safetensors(asset / 'dinov2_vits14.safetensors')
    image = synthetic_image()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    normalised = ((image - mean) / std).astype(np.float32)
    with torch.no_grad():
        tokens = forward(torch.from_numpy(normalised)[None], w)
        stacked = forward(torch.from_numpy(normalised)[None], w, stacked=True)
        square = forward(torch.from_numpy(np.ascontiguousarray(normalised[:, :HEIGHT, :HEIGHT]))[None], w)
        imagenet = torch.load(asset / 'dinov2_vits14_linear_head.pth', map_location='cpu', weights_only=True)
        pooled = torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], -1)
        scores = pooled @ imagenet['weight'].T + imagenet['bias']
        ade = segmentation_scores(tokens, torch.load(asset / 'dinov2_vits14_ade20k_linear_head.pth', map_location='cpu', weights_only=True))
        voc = segmentation_scores(tokens, torch.load(asset / 'dinov2_vits14_voc2012_linear_head.pth', map_location='cpu', weights_only=True))
        ade_ms = segmentation_scores(stacked, torch.load(asset / 'dinov2_vits14_ade20k_ms_head.pth', map_location='cpu', weights_only=True))
        voc_ms = segmentation_scores(stacked, torch.load(asset / 'dinov2_vits14_voc2012_ms_head.pth', map_location='cpu', weights_only=True))
        safe = [(np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType]
        with torch.serialization.safe_globals(safe):
            nyu = torch.load(asset / 'dinov2_vits14_nyu_linear_head.pth', map_location='cpu', weights_only=True)
        depth = depth_map(forward(torch.from_numpy(normalised)[None], w, before_norm=True), nyu)
        grid = grid_image()
        grid_normalised = ((grid - mean) / std).astype(np.float32)
        grid_tokens = forward(torch.from_numpy(grid_normalised)[None], w)[0, list(GRID_TOKENS)]
    grid_tokens.numpy().astype(np.float32).tofile(out / 'dinov2_reference_grid37_tokens.f32')
    normalised.tofile(out / 'dinov2_reference_image.f32')
    tokens[0].numpy().astype(np.float32).tofile(out / 'dinov2_reference_tokens.f32')
    square[0].numpy().astype(np.float32).tofile(out / 'dinov2_reference_square_tokens.f32')
    scores[0].numpy().astype(np.float32).tofile(out / 'dinov2_reference_imagenet.f32')
    ade.numpy().astype(np.float32).tofile(out / 'dinov2_reference_ade20k.f32')
    voc.numpy().astype(np.float32).tofile(out / 'dinov2_reference_voc2012.f32')
    ade_ms.numpy().astype(np.float32).tofile(out / 'dinov2_reference_ade20k_ms.f32')
    voc_ms.numpy().astype(np.float32).tofile(out / 'dinov2_reference_voc2012_ms.f32')
    depth.numpy().astype(np.float32).tofile(out / 'dinov2_reference_depth.f32')
    print('tokens', tuple(tokens.shape), 'imagenet', tuple(scores.shape), 'ade20k', tuple(ade.shape), 'voc2012', tuple(voc.shape))
    print('token magnitude max', float(tokens.abs().max()), 'imagenet top', int(scores.argmax()))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
