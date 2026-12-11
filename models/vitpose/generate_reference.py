"""Regenerates the ViTPose reference fixtures.

Runs a plain reading of the network, in torch, with the weights of
vitpose_plus_small.safetensors over a fixed synthetic frame, and writes what the
C++ model must give, as raw little endian float32. The reading follows
modeling_vitpose_backbone.py, modeling_vitpose.py and image_processing_vitpose.py
of Hugging Face transformers; neither that package nor scipy is needed. The
expert read is 0, the one trained on COCO.

When the whole body head is there, in vitpose_plus_small_wholebody beside the
weights' folder, the 133 joint reading is written too: the same backbone with
expert 5, the one trained on COCO-WholeBody, and the keypoint_head of that file.

Usage, from the project root:
    python3 -I tests/models/vitpose/generate_reference.py data/tensors/vitpose_plus_small tests/models/vitpose

The frame is 640 by 480: a field of muted coloured blocks with two flat figures
drawn on it, one inside box 0 and one in box 1 that the right edge of the frame
cuts. Every shape is an integer test, and the C++ test draws the same frame from
the same numbers. Boxes are x, y, width, height normalised to the frame.

Before anything is written the script proves that a transposed convolution of
kernel 4, stride 2 and padding 1 equals the 3 by 3 convolution and pixel shuffle
the C++ model folds it into.

Writes, box after box:
  vitpose_reference_input.f32    every 97th value of the three input planes
  vitpose_reference_heatmaps.f32 every 97th value of the 17 heatmaps of 64 by 48
  vitpose_reference_joints.f32   for each of the 17 joints u, v, score, stable:
      u and v in heatmap cells after DARK, stable 1 when the peak is above
      0.001, beats everything outside its 3 by 3 by more than 0.001 and the
      refinement moved it less than 2 cells
  vitpose_reference_wholebody_joints.f32  the same for each of the 133 joints
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

FRAME_W, FRAME_H = 640, 480
IN_W, IN_H = 192, 256
MAP_W, MAP_H = 48, 64
JOINTS = 17
BLOCKS = 12
HEADS = 12
HEAD_DIM = 32
EPSILON = 1e-12
STRIDE_SAMPLE = 97
BOXES = [(0.20, 0.10, 0.35, 0.80), (0.55, 0.20, 0.50, 0.70)]
MEAN = np.array([0.485, 0.456, 0.406])
DEVIATION = np.array([0.229, 0.224, 0.225])

SKIN = (224, 172, 136)
SHIRT = (40, 70, 170)
TROUSERS = (40, 40, 48)
DARK = (20, 20, 20)

CAPSULES = [
    ((240, 140), (240, 250), 34, SHIRT),
    ((206, 145), (170, 215), 12, SHIRT),
    ((274, 145), (310, 215), 12, SHIRT),
    ((170, 215), (160, 285), 10, SKIN),
    ((310, 215), (320, 285), 10, SKIN),
    ((222, 262), (205, 410), 16, TROUSERS),
    ((258, 262), (275, 410), 16, TROUSERS),
    ((240, 100), (240, 100), 26, SKIN),
    ((231, 95), (231, 95), 3, DARK),
    ((249, 95), (249, 95), 3, DARK),
    ((240, 105), (240, 108), 2, DARK),
    ((600, 178), (600, 275), 30, SHIRT),
    ((574, 185), (530, 130), 11, SKIN),
    ((626, 185), (670, 130), 11, SKIN),
    ((586, 288), (570, 420), 15, TROUSERS),
    ((614, 288), (640, 420), 15, TROUSERS),
    ((600, 140), (600, 140), 24, SKIN),
    ((592, 136), (592, 136), 3, DARK),
    ((608, 136), (608, 136), 3, DARK),
]


def synthetic_frame():
    y, x = np.mgrid[0:FRAME_H, 0:FRAME_W].astype(np.int64)
    ix = (x + 1024) // 16
    iy = (y + 1024) // 16
    planes = []
    for c in range(3):
        h = ((ix * 73856093) ^ (iy * 19349663) ^ (c * 83492791)) & 0xffffffff
        h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
        planes.append(90 + (h >> 24) * 60 // 255)
    frame = np.stack(planes)
    for (ax, ay), (bx, by), radius, colour in CAPSULES:
        dx, dy = bx - ax, by - ay
        length = dx * dx + dy * dy
        t = (x - ax) * dx + (y - ay) * dy
        from_a = (x - ax) ** 2 + (y - ay) ** 2
        from_b = (x - bx) ** 2 + (y - by) ** 2
        r2 = radius * radius
        inside = np.where(t <= 0, from_a <= r2,
                          np.where(t >= length, from_b <= r2, from_a * length - t * t <= r2 * length))
        for c in range(3):
            frame[c][inside] = colour[c]
    return frame.astype(np.float64) / 255.0


def crop_geometry(box):
    x, y, w, h = box[0] * FRAME_W, box[1] * FRAME_H, box[2] * FRAME_W, box[3] * FRAME_H
    centre = (x + w * 0.5, y + h * 0.5)
    aspect = IN_W / IN_H
    if w > aspect * h:
        h = w / aspect
    elif w < aspect * h:
        w = h * aspect
    return centre, (w * 1.25, h * 1.25)


def crop(frame, box):
    centre, size = crop_geometry(box)
    px, py = np.meshgrid(np.arange(IN_W), np.arange(IN_H))
    sx = centre[0] - size[0] * 0.5 + px * (size[0] / (IN_W - 1))
    sy = centre[1] - size[1] * 0.5 + py * (size[1] / (IN_H - 1))
    inside = (sx >= 0) & (sx <= FRAME_W - 1) & (sy >= 0) & (sy <= FRAME_H - 1)
    x0 = np.clip(np.floor(sx).astype(np.int64), 0, FRAME_W - 1)
    y0 = np.clip(np.floor(sy).astype(np.int64), 0, FRAME_H - 1)
    x1 = np.minimum(x0 + 1, FRAME_W - 1)
    y1 = np.minimum(y0 + 1, FRAME_H - 1)
    tx = sx - np.floor(sx)
    ty = sy - np.floor(sy)
    out = np.zeros((3, IN_H, IN_W))
    for c in range(3):
        top = frame[c][y0, x0] * (1 - tx) + frame[c][y0, x1] * tx
        bottom = frame[c][y1, x0] * (1 - tx) + frame[c][y1, x1] * tx
        value = np.where(inside, top * (1 - ty) + bottom * ty, 0.0)
        out[c] = (value - MEAN[c]) / DEVIATION[c]
    return out.astype(np.float32)


def read_safetensors(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        header.pop('__metadata__', None)
        out = {}
        for key, entry in header.items():
            if entry['dtype'] != 'F32':
                continue
            start, stop = entry['data_offsets']
            f.seek(base + start)
            out[key] = torch.from_numpy(np.frombuffer(f.read(stop - start), dtype=np.float32).copy()).reshape(entry['shape'])
        return out


def backbone(w, image, expert=0):
    x = F.conv2d(image, w['backbone.embeddings.patch_embeddings.projection.weight'],
                 w['backbone.embeddings.patch_embeddings.projection.bias'], stride=16, padding=2)
    x = x.flatten(2).transpose(1, 2)
    positions = w['backbone.embeddings.position_embeddings']
    x = x + positions[:, 1:] + positions[:, :1]
    batch, tokens, width = x.shape

    def dense(name, value):
        return F.linear(value, w[name + '.weight'], w[name + '.bias'])

    def norm(name, value):
        return F.layer_norm(value, (width,), w[name + '.weight'], w[name + '.bias'], EPSILON)

    for block in range(BLOCKS):
        p = f'backbone.encoder.layer.{block}.'
        h = norm(p + 'layernorm_before', x)

        def heads(name):
            return dense(p + 'attention.attention.' + name, h).view(batch, tokens, HEADS, HEAD_DIM).transpose(1, 2)

        q, k, v = heads('query'), heads('key'), heads('value')
        attention = torch.softmax(q @ k.transpose(-1, -2) / HEAD_DIM ** 0.5, dim=-1)
        mixed = (attention @ v).transpose(1, 2).reshape(batch, tokens, width)
        x = x + dense(p + 'attention.output.dense', mixed)
        h = F.gelu(dense(p + 'mlp.fc1', norm(p + 'layernorm_after', x)))
        x = x + torch.cat([dense(p + 'mlp.fc2', h), dense(p + f'mlp.experts.{expert}', h)], dim=-1)
    x = norm('backbone.layernorm', x)
    return x.permute(0, 2, 1).reshape(batch, width, IN_H // 16, IN_W // 16)


def head(w, features):
    x = features
    for index in (1, 2):
        x = F.conv_transpose2d(x, w[f'head.deconv{index}.weight'], stride=2, padding=1)
        n = f'head.batchnorm{index}.'
        x = F.batch_norm(x, w[n + 'running_mean'], w[n + 'running_var'], w[n + 'weight'], w[n + 'bias'], False, 0.0, 1e-5)
        x = F.relu(x)
    return F.conv2d(x, w['head.conv.weight'], w['head.conv.bias'])


def wholebody_head(w, features):
    x = features
    for deconv, norm in ((0, 1), (3, 4)):
        x = F.conv_transpose2d(x, w[f'keypoint_head.deconv_layers.{deconv}.weight'], stride=2, padding=1)
        n = f'keypoint_head.deconv_layers.{norm}.'
        x = F.batch_norm(x, w[n + 'running_mean'], w[n + 'running_var'], w[n + 'weight'], w[n + 'bias'], False, 0.0, 1e-5)
        x = F.relu(x)
    return F.conv2d(x, w['keypoint_head.final_layer.weight'], w['keypoint_head.final_layer.bias'])


def write_wholebody(w, frame, path, out):
    held = torch.load(path, weights_only=True, map_location='cpu')
    head_weights = {k: (v.float() if v.is_floating_point() else v) for k, v in held.get('state_dict', held).items()}
    joints = []
    for index, box in enumerate(BOXES):
        with torch.no_grad():
            maps = wholebody_head(head_weights, backbone(w, torch.from_numpy(crop(frame, box))[None], 5))[0].numpy()
        assert maps.shape == (133, MAP_H, MAP_W), maps.shape
        decoded = [decode(maps[j]) for j in range(maps.shape[0])]
        joints.extend(decoded)
        print(f'box {index}: {int(sum(d[3] for d in decoded))} of {len(decoded)} whole body joints stable')
    data = np.array(joints, dtype=np.float32).ravel()
    data.astype('<f4').tofile(out / 'vitpose_reference_wholebody_joints.f32')
    print(f'vitpose_reference_wholebody_joints.f32: {data.size} values')


def fold_transposed(weight):
    channels_in, channels_out = weight.shape[:2]
    taps = ([3, 1, None], [None, 2, 0])
    folded = torch.zeros(channels_out * 4, channels_in, 3, 3, dtype=weight.dtype)
    for i in range(2):
        for j in range(2):
            for ty, ky in enumerate(taps[i]):
                for tx, kx in enumerate(taps[j]):
                    if ky is not None and kx is not None:
                        folded[i * 2 + j::4, :, ty, tx] = weight[:, :, ky, kx].t()
    return folded


def prove_fold():
    generator = torch.Generator().manual_seed(20261210)
    weight = torch.randn(7, 5, 4, 4, generator=generator, dtype=torch.float64)
    x = torch.randn(2, 7, 6, 4, generator=generator, dtype=torch.float64)
    want = F.conv_transpose2d(x, weight, stride=2, padding=1)
    got = F.pixel_shuffle(F.conv2d(x, fold_transposed(weight), padding=1), 2)
    assert got.shape == want.shape, (got.shape, want.shape)
    assert (got - want).abs().max().item() < 1e-5, (got - want).abs().max().item()


def gaussian3(heatmap):
    radius, sigma = 5, 0.8
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(heatmap.astype(np.float64), radius, mode='symmetric')
    rows = np.stack([np.convolve(row, kernel, mode='valid') for row in padded])
    return np.stack([np.convolve(column, kernel, mode='valid') for column in rows.T]).T


def decode(heatmap):
    flat = int(np.argmax(heatmap))
    px, py = flat % MAP_W, flat // MAP_W
    score = float(heatmap[py, px])
    if score <= 0.0:
        return -1.0, -1.0, score, 0.0
    log = np.log(np.clip(gaussian3(heatmap), 0.001, 50.0))
    pad = np.pad(log, 1, mode='edge')

    def at(dx, dy):
        return pad[py + 1 + dy, px + 1 + dx]

    dx = 0.5 * (at(1, 0) - at(-1, 0))
    dy = 0.5 * (at(0, 1) - at(0, -1))
    dxx = at(1, 0) - 2 * at(0, 0) + at(-1, 0)
    dyy = at(0, 1) - 2 * at(0, 0) + at(0, -1)
    dxy = 0.5 * (at(1, 1) - at(1, 0) - at(0, 1) + 2 * at(0, 0) - at(-1, 0) - at(0, -1) + at(-1, -1))
    hessian = np.array([[dxx, dxy], [dxy, dyy]]) + np.finfo(np.float32).eps * np.eye(2)
    step = np.linalg.inv(hessian) @ np.array([dx, dy])
    outside = heatmap.copy()
    outside[max(py - 1, 0):py + 2, max(px - 1, 0):px + 2] = -np.inf
    stable = score > 0.001 and score - float(outside.max()) > 0.001 and float(np.abs(step).max()) < 2.0
    return px - step[0], py - step[1], score, 1.0 if stable else 0.0


def main(source, out):
    prove_fold()
    w = read_safetensors(source / 'vitpose_plus_small.safetensors')
    frame = synthetic_frame()
    inputs, heatmaps, joints = [], [], []
    for index, box in enumerate(BOXES):
        planes = crop(frame, box)
        with torch.no_grad():
            maps = head(w, backbone(w, torch.from_numpy(planes)[None]))[0].numpy()
        assert maps.shape == (JOINTS, MAP_H, MAP_W), maps.shape
        inputs.append(planes.ravel()[::STRIDE_SAMPLE])
        heatmaps.append(maps.ravel()[::STRIDE_SAMPLE])
        decoded = [decode(maps[j]) for j in range(JOINTS)]
        joints.extend(decoded)
        print(f'box {index}: {int(sum(d[3] for d in decoded))} of {JOINTS} joints stable, peaks '
              + ' '.join(f'{d[2]:.3f}' for d in decoded))
    for name, data in (('input', np.concatenate(inputs)), ('heatmaps', np.concatenate(heatmaps)),
                       ('joints', np.array(joints, dtype=np.float32).ravel())):
        data.astype('<f4').tofile(out / f'vitpose_reference_{name}.f32')
        print(f'vitpose_reference_{name}.f32: {data.size} values')

    wholebody = source.parent / 'vitpose_plus_small_wholebody' / 'vitpose_plus_small_wholebody.pth'
    if wholebody.is_file():
        write_wholebody(w, frame, wholebody, out)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
