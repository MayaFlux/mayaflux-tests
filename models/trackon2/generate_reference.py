"""Regenerates the Track-On2 reference fixtures.

Runs a plain reading of the network, in torch, with the weights of
trackon2_dinov2_checkpoint.pt over the DINOv2 small backbone, on a fixed
synthetic clip, and writes what the C++ model must give, as raw little endian
float32. The reading follows gorkaydemir/track_on at commit 7672a5e543 (branch
track-on2): the streaming track_frame path, with its first in first out memory
of 72 frames. Two behaviours come from its dependencies and not from its own
files: mmcv 2.2.0's MultiScaleDeformableAttention adds the query to what it
returns, and Hugging Face transformers resamples the DINOv2 positions to a size,
without the 0.1 offset of the original DINOv2 code. Neither package is needed.

Usage, from the project root:
    python3 tests/models/trackon2/generate_reference.py data/tensors/trackon2_dinov2 data/tensors/dinov2_vits14 tests/models/trackon2

The clip is a field of coloured blocks that moves by (7, 4) pixels a frame, with
a gray square hiding the first point in frame 3. The C++ test draws the same
clip from the same formula. Six points are followed from frame 0 and a seventh
joins at frame 2.

trackon2_reference_support.f32 holds the first six points tracked again beside a
4 by 4 grid of support points, for each frame and point as above.

Writes trackon2_reference_tracks.f32, for each of the 5 frames and each of the 7
points: x, y (normalised) and the probability of being visible, zeros before a
point joins; and trackon2_reference_features.f32, every 997th value of the five
feature planes of frame 0, plane after plane, channel after channel.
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

HEIGHT, WIDTH = 384, 512
VIT_H, VIT_W = 378, 504
FRAMES = 5
STRIDE_SAMPLE = 997
MEMORY = 72
POINTS = [(131.0, 99.0), (258.0, 190.0), (377.0, 131.0), (163.0, 290.0), (340.0, 270.0), (420.0, 215.0)]
LATE = (230.0, 120.0)
LATE_FRAME = 2
HIDDEN_FRAME = 3
SHIFT = (7, 4)


def clip_frame(t):
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.int64)
    ix = (x - SHIFT[0] * t + 1024) // 16
    iy = (y - SHIFT[1] * t + 1024) // 16
    planes = []
    for c in range(3):
        h = ((ix * 73856093) ^ (iy * 19349663) ^ (c * 83492791)) & 0xffffffff
        h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
        planes.append((h >> 24).astype(np.float32) / np.float32(255.0))
    image = np.stack(planes)
    if t == HIDDEN_FRAME:
        cx, cy = POINTS[0][0] + SHIFT[0] * t, POINTS[0][1] + SHIFT[1] * t
        image[:, (np.abs(y - cy) < 40) & (np.abs(x - cx) < 40)] = 0.5
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    return torch.from_numpy(((image - mean) / std).astype(np.float32))[None]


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


class Reading:
    def __init__(self, tracker, trunk):
        self.w = tracker
        self.d = trunk
        past = tracker['t_embedding'][:, :-1].permute(0, 2, 1)
        past = F.interpolate(past, size=MEMORY, mode='linear', align_corners=True).permute(0, 2, 1)
        self.time = torch.cat([past, tracker['t_embedding'][:, -1:]], 1)

    def linear(self, name, x):
        return F.linear(x, self.w[name + '.weight'], self.w[name + '.bias'])

    def layer_norm(self, name, x, eps):
        return F.layer_norm(x, (x.shape[-1],), self.w[name + '.weight'], self.w[name + '.bias'], eps)

    def batch_norm(self, name, x):
        w = self.w
        return F.batch_norm(x, w[name + '.running_mean'], w[name + '.running_var'], w[name + '.weight'], w[name + '.bias'], False, 0.0, 1e-5)

    def conv(self, name, x, **kw):
        return F.conv2d(x, self.w[name + '.weight'], self.w.get(name + '.bias'), **kw)

    def embeddings(self, x):
        d = self.d
        t = F.conv2d(x, d['embeddings.patch_embeddings.projection.weight'], d['embeddings.patch_embeddings.projection.bias'], stride=14)
        h, w = t.shape[-2:]
        t = torch.cat([d['embeddings.cls_token'], t.flatten(2).transpose(1, 2)], 1)
        table = d['embeddings.position_embeddings']
        grid = table[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(h, w), mode='bicubic', align_corners=False)
        return t + torch.cat([table[:, :1], grid.flatten(2).transpose(1, 2)], 1)

    def block(self, t, i):
        d, p = self.d, f'encoder.layer.{i}.'
        y = F.layer_norm(t, (384,), d[p + 'norm1.weight'], d[p + 'norm1.bias'], 1e-6)

        def project(name):
            return F.linear(y, d[p + f'attention.attention.{name}.weight'], d[p + f'attention.attention.{name}.bias']).reshape(1, -1, 6, 64).transpose(1, 2)

        q, k, v = project('query'), project('key'), project('value')
        a = F.scaled_dot_product_attention(q, k, v)
        a = F.linear(a.transpose(1, 2).reshape(1, -1, 384), d[p + 'attention.output.dense.weight'], d[p + 'attention.output.dense.bias'])
        t = t + a * d[p + 'layer_scale1.lambda1']
        y = F.layer_norm(t, (384,), d[p + 'norm2.weight'], d[p + 'norm2.bias'], 1e-6)
        y = F.linear(F.gelu(F.linear(y, d[p + 'mlp.fc1.weight'], d[p + 'mlp.fc1.bias'])), d[p + 'mlp.fc2.weight'], d[p + 'mlp.fc2.bias'])
        return t + y * d[p + 'layer_scale2.lambda1']

    def deform(self, name, query, value, reference, shapes, heads):
        n, dim = query.shape[1], query.shape[2]
        levels = len(shapes)
        v = self.linear(name + '.value_proj', value).reshape(value.shape[1], heads, dim // heads)
        offsets = self.linear(name + '.sampling_offsets', query).reshape(n, heads, levels, 4, 2)
        weights = self.linear(name + '.attention_weights', query).reshape(n, heads, levels * 4).softmax(-1).reshape(n, heads, levels, 4)
        out = torch.zeros(n, heads, dim // heads)
        start = 0
        for level, (h, w) in enumerate(shapes):
            plane = v[start:start + h * w].permute(1, 2, 0).reshape(heads, dim // heads, h, w)
            start += h * w
            location = reference[0, :, None, None, :] + offsets[:, :, level] / torch.tensor([w, h], dtype=torch.float32)
            grid = 2 * location.permute(1, 0, 2, 3) - 1
            sampled = F.grid_sample(plane, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
            out += (sampled.permute(2, 0, 1, 3) * weights[:, :, level][:, :, None, :]).sum(-1)
        return self.linear(name + '.output_proj', out.reshape(1, n, dim)) + query

    def mha(self, name, q, k, v, mask=None):
        w, n, d = self.w, q.shape[0], q.shape[2]
        weight, bias = w[name + '.mha.in_proj_weight'], w[name + '.mha.in_proj_bias']

        def project(x, i):
            return F.linear(x, weight[i * d:(i + 1) * d], bias[i * d:(i + 1) * d]).reshape(n, -1, 4, d // 4).transpose(1, 2)

        scores = project(q, 0) @ project(k, 1).transpose(-1, -2) / (d // 4) ** 0.5
        if mask is not None:
            scores = scores.masked_fill(mask[:, None, None, :], float('-inf'))
        a = scores.softmax(-1) @ project(v, 2)
        a = self.linear(name + '.mha.out_proj', a.transpose(1, 2).reshape(n, -1, d))
        q = self.layer_norm(name + '.norm1', q + a, 1e-5)
        f = self.linear(name + '.linear2', F.relu(self.linear(name + '.linear1', q)))
        return self.layer_norm(name + '.norm2', q + f, 1e-5)

    def deform_block(self, name, q, value, reference, shapes):
        q = self.layer_norm(name + '.norm1', q + self.deform(name + '.mha', q, value, reference, shapes, 4), 1e-5)
        f = self.linear(name + '.linear2', F.relu(self.linear(name + '.linear1', q)))
        return self.layer_norm(name + '.norm2', q + f, 1e-5)

    def features(self, image):
        v = 'backbone.vit_encoder.'
        small = F.interpolate(image, size=(VIT_H, VIT_W), mode='bilinear', align_corners=False)
        x = image
        for i, stride in ((0, 2), (3, 1), (6, 1)):
            x = F.relu(self.batch_norm(v + f'spm.stem.{i + 1}', self.conv(v + f'spm.stem.{i}', x, stride=stride, padding=1)))
        c1 = F.max_pool2d(x, 3, 2, 1)
        c2 = F.relu(self.batch_norm(v + 'spm.conv2.1', self.conv(v + 'spm.conv2.0', c1, stride=2, padding=1)))
        c3 = F.relu(self.batch_norm(v + 'spm.conv3.1', self.conv(v + 'spm.conv3.0', c2, stride=2, padding=1)))
        c4 = F.relu(self.batch_norm(v + 'spm.conv4.1', self.conv(v + 'spm.conv4.0', c3, stride=2, padding=1)))
        c1 = self.conv(v + 'spm.fc1', c1)
        level = self.w[v + 'level_embed']
        spatial = [self.conv(v + f'spm.fc{i + 2}', c).flatten(2).transpose(1, 2) + level[i] for i, c in enumerate((c2, c3, c4))]
        c = torch.cat(spatial, 1)

        sizes = [(48, 64), (24, 32), (12, 16)]
        grid = (27, 36)

        def centres(shapes):
            out = []
            for h, w in shapes:
                y, x = torch.meshgrid(torch.linspace(0.5, h - 0.5, h) / h, torch.linspace(0.5, w - 0.5, w) / w, indexing='ij')
                out.append(torch.stack([x.reshape(-1), y.reshape(-1)], -1))
            return torch.cat(out)[None]

        tokens = self.embeddings(small)
        cls, x = tokens[:, :1], tokens[:, 1:]
        for i in range(4):
            p = v + f'interactions.{i}.injector.'
            attended = self.deform(p + 'attn', self.layer_norm(p + 'query_norm', x, 1e-6), self.layer_norm(p + 'feat_norm', c, 1e-6), centres([grid]), sizes, 6)
            x = x + self.w[p + 'gamma'] * attended
            t = torch.cat([cls, x], 1)
            for b in range(3 * i, 3 * i + 3):
                t = self.block(t, b)
            cls, x = t[:, :1], t[:, 1:]
            names = [v + f'interactions.{i}.extractor.']
            if i == 3:
                names += [v + f'interactions.3.extra_extractors.{j}.' for j in range(2)]
            for p in names:
                c = c + self.deform(p + 'attn', self.layer_norm(p + 'query_norm', c, 1e-6), self.layer_norm(p + 'feat_norm', x, 1e-6), centres(sizes), [grid], 6)
                y = self.linear(p + 'ffn.fc1', self.layer_norm(p + 'ffn_norm', c, 1e-6))
                parts, start = [], 0
                for h, w in sizes:
                    part = y[:, start:start + h * w].transpose(1, 2).reshape(1, 96, h, w)
                    parts.append(self.conv(p + 'ffn.dwconv.dwconv', part, padding=1, groups=96).flatten(2).transpose(1, 2))
                    start += h * w
                c = c + self.linear(p + 'ffn.fc2', F.gelu(torch.cat(parts, 1)))

        planes, start = [], 0
        for h, w in sizes:
            planes.append(c[:, start:start + h * w].transpose(1, 2).reshape(1, 384, h, w))
            start += h * w
        planes.insert(0, F.conv_transpose2d(planes[0], self.w[v + 'up.weight'], self.w[v + 'up.bias'], stride=2) + c1)
        position = self.w['backbone.pos_embedding']
        out = []
        for i, plane in enumerate(planes):
            plane = self.batch_norm(v + f'norm{i + 1}', plane)
            y = self.linear(f'backbone.projections.{i}.0', plane.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(1, 256, *plane.shape[-2:])
            pos = position if i == 0 else F.interpolate(position, scale_factor=0.5 ** i, mode='bilinear', align_corners=False)
            out.append(y + pos)

        f4, f8, f16, f32 = out

        def lateral(name, x):
            return F.relu(F.group_norm(self.conv(name + '.0', x), 32, self.w[name + '.1.weight'], self.w[name + '.1.bias']))

        top = lateral('fpn.lateral32', f32)
        top = lateral('fpn.lateral16', f16) + F.interpolate(top, size=f16.shape[-2:], mode='nearest')
        top = lateral('fpn.lateral8', f8) + F.interpolate(top, size=f8.shape[-2:], mode='nearest')
        top = f4 + F.interpolate(top, size=f4.shape[-2:], mode='nearest')
        top = F.relu(F.group_norm(self.conv('fpn.output.0', top, padding=1), 32, self.w['fpn.output.1.weight'], self.w['fpn.output.1.bias']))
        out.append(self.conv('fpn.output.3', top, padding=1))
        return out

    def correlation(self, q, planes):
        n = q.shape[1]
        maps = []
        for plane in planes[:4]:
            h = F.normalize(plane.flatten(2).transpose(1, 2), p=2, dim=-1)
            c = (F.normalize(q, p=2, dim=-1) @ h.transpose(1, 2)).reshape(n, 1, *plane.shape[-2:])
            maps.append(F.interpolate(c, size=planes[0].shape[-2:], mode='bilinear', align_corners=False))
        return self.conv('ms_corr_proj', torch.cat(maps, 1)).reshape(1, n, -1)

    def track(self, planes, q_init, mask, memory):
        n = q_init.shape[0]
        fused = planes[4].flatten(2).transpose(1, 2)
        q = q_init[None].clone()
        qkv = torch.cat([memory, q_init[:, None]], 1)
        full = torch.cat([mask, torch.zeros(n, 1, dtype=torch.bool)], 1)
        for i in range(3):
            q = self.mha(f'feature_attention.{i}', q, fused, fused)
            q = self.mha(f'query_attention.{i}', q, q, q)
            qkv = torch.cat([qkv[:, :-1], q[0][:, None]], 1)
            qkv = self.memory_block(i, qkv, full)
            q = qkv[:, -1][None]
        q = self.linear('projection1', q)
        coarse = self.correlation(q, planes)
        _, top = torch.topk(coarse, 16, dim=-1)

        def coords(index):
            return torch.stack([(index % 128) * 4.0 + 2.0, (index // 128) * 4.0 + 2.0], -1)

        scales = torch.cat([p.flatten(2).transpose(1, 2) for p in planes[:4]], 1)
        shapes = [p.shape[-2:] for p in planes[:4]]
        size = torch.tensor([WIDTH, HEIGHT], dtype=torch.float32)
        reference = (coords(top) / size).clamp(0, 1).reshape(1, n * 16, 2)
        local = q[:, :, None].expand(-1, -1, 16, -1).reshape(1, n * 16, 256)
        for i in range(3):
            local = self.deform_block(f'reranking_head.local_decoder.{i}', local, scales, reference, shapes)
        local = local.reshape(1, n, 16, 256)
        local = self.linear('reranking_head.fusion_layer', torch.cat([local, q[:, :, None].expand(-1, -1, 16, -1)], -1))
        local = local.reshape(n, 16, 256)
        chosen = q.reshape(n, 1, 256)
        fused_q = self.mha('reranking_head.fusion', chosen, local, local)
        q = self.linear('reranking_head.final_projection_layer', torch.cat([fused_q, chosen], -1)).reshape(1, n, 256)
        q = self.linear('projection2', q)
        _, best = torch.topk(self.correlation(q, planes), 1, dim=-1)
        patch = coords(best[..., 0])
        reference = (patch / size).clamp(0, 1)
        shifting = q
        for i in range(3):
            shifting = self.deform_block(f'prediction_head.offset_transformer.{i}', shifting, scales, reference, shapes)
        offset = torch.tanh(self.linear('prediction_head.offset_layer.1', self.layer_norm('prediction_head.offset_layer.0', shifting, 1e-5))) * 4
        visible = self.linear('prediction_head.vis_layer.2', F.relu(self.linear('prediction_head.vis_layer.0', q)))
        return (patch + offset)[0] / size, visible[0, :, 0].sigmoid(), q[0]

    def memory_block(self, i, qkv, mask):
        name = f'memory_attention.{i}'
        w, n, d = self.w, qkv.shape[0], 256
        weight, bias = w[name + '.mha.in_proj_weight'], w[name + '.mha.in_proj_bias']

        def project(x, j):
            return F.linear(x, weight[j * d:(j + 1) * d], bias[j * d:(j + 1) * d]).reshape(n, -1, 4, 64).transpose(1, 2)

        keyed = qkv + self.time
        scores = project(keyed, 0) @ project(keyed, 1).transpose(-1, -2) / 8.0
        scores = scores.masked_fill(mask[:, None, None, :], float('-inf'))
        a = scores.softmax(-1) @ project(qkv, 2)
        a = self.linear(name + '.mha.out_proj', a.transpose(1, 2).reshape(n, -1, d))
        x = self.layer_norm(name + '.norm1', qkv + a, 1e-5)
        f = self.linear(name + '.linear2', F.relu(self.linear(name + '.linear1', x)))
        return self.layer_norm(name + '.norm2', x + f, 1e-5)


SUPPORT_SIDE = 4


def support_grid(side):
    margin_x, margin_y = 1.0 / 64.0, WIDTH / (64.0 * HEIGHT)
    x = torch.linspace(margin_x, 1.0 - margin_x, side)
    y = torch.linspace(margin_y, 1.0 - margin_y, side)
    gy, gx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack([gx, gy], -1).reshape(-1, 2) * torch.tensor([WIDTH, HEIGHT], dtype=torch.float32)


def supported(reading, out):
    """The six early points tracked beside a support grid, only the six written."""
    size = torch.tensor([WIDTH, HEIGHT], dtype=torch.float32)
    points = torch.cat([torch.tensor(POINTS), support_grid(SUPPORT_SIDE)])
    count = len(points)
    memory = torch.zeros(count, MEMORY, 256)
    mask = torch.ones(count, MEMORY, dtype=torch.bool)
    q_init = None
    tracks = np.zeros((FRAMES, len(POINTS), 3), dtype=np.float32)
    for t in range(FRAMES):
        planes = reading.features(clip_frame(t))
        if q_init is None:
            where = points / size * 2 - 1
            q_init = F.grid_sample(planes[4], where[None, :, None], mode='bilinear', padding_mode='border', align_corners=False)[0, :, :, 0].T.clone()
        position, probability, q = reading.track(planes, q_init, mask, memory)
        memory = torch.cat([memory[:, 1:], q[:, None]], 1)
        mask = torch.cat([mask[:, 1:], torch.zeros(count, 1, dtype=torch.bool)], 1)
        tracks[t, :, :2] = position[:len(POINTS)].numpy()
        tracks[t, :, 2] = probability[:len(POINTS)].numpy()
    tracks.tofile(out / 'trackon2_reference_support.f32')


def main(tracker_dir, trunk_dir, out_dir):
    tracker = torch.load(Path(tracker_dir) / 'trackon2_dinov2_checkpoint.pt', map_location='cpu', weights_only=True)
    reading = Reading(tracker, read_safetensors(Path(trunk_dir) / 'dinov2_vits14.safetensors'))
    out = Path(out_dir)

    everyone = POINTS + [LATE]
    size = torch.tensor([WIDTH, HEIGHT], dtype=torch.float32)
    q_init = torch.zeros(len(everyone), 256)
    memory = torch.zeros(len(everyone), MEMORY, 256)
    mask = torch.ones(len(everyone), MEMORY, dtype=torch.bool)
    tracks = np.zeros((FRAMES, len(everyone), 3), dtype=np.float32)
    count = 0
    with torch.no_grad():
        for t in range(FRAMES):
            planes = reading.features(clip_frame(t))
            joining = POINTS if t == 0 else ([LATE] if t == LATE_FRAME else [])
            if joining:
                where = torch.tensor(joining) / size * 2 - 1
                sampled = F.grid_sample(planes[4], where[None, :, None], mode='bilinear', padding_mode='border', align_corners=False)
                q_init[count:count + len(joining)] = sampled[0, :, :, 0].T
                count += len(joining)
            if t == 0:
                np.concatenate([p.flatten().numpy()[::STRIDE_SAMPLE] for p in planes]).astype(np.float32).tofile(out / 'trackon2_reference_features.f32')
            position, probability, q = reading.track(planes, q_init[:count], mask[:count], memory[:count])
            memory[:count] = torch.cat([memory[:count, 1:], q[:, None]], 1)
            mask[:count] = torch.cat([mask[:count, 1:], torch.zeros(count, 1, dtype=torch.bool)], 1)
            tracks[t, :count, :2] = position.numpy()
            tracks[t, :count, 2] = probability.numpy()
            print('frame', t, 'pixels', np.round(position.numpy() * [WIDTH, HEIGHT], 2).tolist())
            print('        visible', np.round(probability.numpy(), 3).tolist())
    tracks.tofile(out / 'trackon2_reference_tracks.f32')
    with torch.no_grad():
        supported(reading, out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
