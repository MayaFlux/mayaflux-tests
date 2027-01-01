"""Exports SwiftF0 as a PyTorch program that read_exported_model takes.

A plain reading of the network in torch, with the weights.pt of
github.com/lars76/swift-f0-training. It takes audio [1, samples] of any length
at 16 kHz and gives the pitch scores [1, frames, 95] and the confidence
[1, frames], one frame for each whole 256 samples. Nothing is carried from one
call to the next: the ends of the audio are padded with silence.

Usage, from the project root:
    python3 tests/models/swiftf0/export_model.py data/tensors/swiftf0/weights.pt swiftf0.pt2
"""

import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RATE, HOP, ROWS, BINS, LOW, HIGH = 16000, 256, 128, 95, 46.875, 2093.75
PER_OCTAVE = (BINS - 1) / math.log2(HIGH / LOW)


def bands(window):
    linear = window // 2 + 1
    c = LOW * 2.0 ** (np.arange(ROWS) / PER_OCTAVE)
    hz = (RATE / 2) * np.arange(linear) / (linear - 1)
    low = np.concatenate([[c[0] ** 2 / c[1]], c[:-1]])
    high = np.concatenate([c[1:], [c[-1] ** 2 / c[-2]]])
    f = np.maximum(np.minimum((hz - low[:, None]) / (c - low + 1e-9)[:, None], (high[:, None] - hz) / (high - c + 1e-9)[:, None]), 0)
    s = f.sum(1)
    near = np.minimum(np.rint(c / ((RATE / 2) / (linear - 1))).astype(int), linear - 1)
    for i in range(ROWS):
        if s[i] < 1e-6:
            f[i] = 0
            f[i, near[i]] = 1
        else:
            f[i] /= s[i]
    return torch.tensor(f, dtype=torch.float32)


class TimeMirrored(nn.Module):
    """A convolution along frequency and time whose weights for the frame before and after are the same."""

    def __init__(self, c_in, c_out, width, planes, dilation=1):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(c_out, c_in, width, planes))
        self.planes = planes
        self.padding = (dilation * (width // 2), planes - 1)
        self.dilation = (dilation, 1)

    def forward(self, x):
        w = self.weight if self.planes == 1 else torch.cat([self.weight[..., 1:], self.weight], -1)
        return F.conv2d(x, w, padding=self.padding, dilation=self.dilation)


class Block(nn.Module):
    def __init__(self, width, planes, dilation):
        super().__init__()
        self.c1 = TimeMirrored(12, 12, width, planes, dilation)
        self.n1 = nn.BatchNorm2d(12)
        self.c2 = TimeMirrored(12, 12, width, planes, dilation)
        self.n2 = nn.BatchNorm2d(12)

    def forward(self, x):
        return F.relu(x + self.n2(self.c2(F.relu(self.n1(self.c1(x))))))


class SwiftF0(nn.Module):
    def __init__(self):
        super().__init__()
        self.windows = (1024, 2048, 512)
        for w in self.windows:
            self.register_buffer(f'bands{w}', bands(w))
            self.register_buffer(f'hann{w}', torch.hann_window(w))
        h = lambda k: round(PER_OCTAVE * math.log2(k))
        self.stem = nn.Sequential(TimeMirrored(3, 12, 3, 2), nn.BatchNorm2d(12), nn.ReLU())
        self.blocks = nn.ModuleList([Block(7, 2, 1), Block(7, 1, h(2)), Block(5, 1, h(3)), Block(3, 1, h(5)), Block(3, 1, h(7)), Block(7, 2, 2)])
        self.proj = nn.Sequential(TimeMirrored(12, 4, 3, 2), nn.BatchNorm2d(4), nn.ReLU())
        self.pitch = nn.Conv2d(4, 1, 1)
        self.correctness_proj = nn.Conv2d(4, 4, (5, 1), padding=(2, 0))
        self.head_weight = nn.Parameter(torch.zeros(16, 5, 2))
        self.head_bias = nn.Parameter(torch.zeros(16))
        self.head_norm = nn.BatchNorm1d(16)
        self.last = nn.Conv1d(16, 1, 1)

    def forward(self, audio):
        rows = []
        for w in self.windows:
            z = torch.stft(audio, w, HOP, window=getattr(self, f'hann{w}'), center=True, pad_mode='constant', return_complex=True)[..., :-1]
            rows.append(torch.log(getattr(self, f'bands{w}') @ z.abs() + 1e-8))
        x = torch.stack(rows, 1)
        y = self.stem(x)
        for block in self.blocks:
            y = block(y)
        y = self.proj(y)[:, :, :BINS]
        scores = self.pitch(y)[:, 0].transpose(1, 2)
        seen = torch.cat([self.correctness_proj(y).amax(2), x.mean((1, 2))[:, None]], 1)
        w = torch.cat([self.head_weight[..., 1:], self.head_weight], -1)
        seen = F.relu(self.head_norm(F.conv1d(seen, w, self.head_bias, padding=1)))
        return scores, torch.sigmoid(self.last(seen))[:, 0]


def main(weights, out):
    model = SwiftF0()
    names = {
        'correctness_head.0.weight': 'head_weight',
        'correctness_head.0.bias': 'head_bias',
        'correctness_head.3.weight': 'last.weight',
        'correctness_head.3.bias': 'last.bias',
    }
    stored = torch.load(weights, map_location='cpu', weights_only=True)
    state = {names.get(name, name.replace('correctness_head.1.', 'head_norm.')): values for name, values in stored.items()}
    missing, extra = model.load_state_dict(state, strict=False)
    assert not extra and all(name.startswith(('bands', 'hann')) for name in missing), (missing, extra)
    program = torch.export.export(model.eval(), (torch.zeros(1, RATE),), dynamic_shapes=({1: torch.export.Dim.AUTO},))
    torch.export.save(program, out)


if __name__ == '__main__':
    main(*sys.argv[1:3])
