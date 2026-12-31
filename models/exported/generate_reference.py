"""Regenerates the exported models and their references.

Each model is small, made here with random weights, exported by PyTorch and run
by PyTorch on the inputs written beside it. NAME.pt2 is the export, NAME.in and
NAME.out an input and its output as raw little endian float32, and NAME.longer.*
the same at another length than the export's example.

Usage, from the project root, with torch 2.16:
    python3 tests/models/exported/generate_reference.py
"""

from pathlib import Path

import torch
from torch import nn
from torch.export import Dim
from torch.nn import functional as F

HERE = Path(__file__).parent
torch.manual_seed(11)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 16, 32, stride=16)
        self.lstm = nn.LSTM(16, 16, batch_first=True)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        x, _ = self.lstm(torch.relu(self.conv(x)).transpose(1, 2))
        return torch.sigmoid(self.head(x))


class HoldsLength(Detector):
    """Cuts by a number PyTorch wrote down from the example, which would cut a longer input short."""

    def forward(self, x):
        x = super().forward(x)
        return x[:, : x.shape[1] - 2]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.TransformerEncoderLayer(16, 2, 32, batch_first=True, norm_first=True, activation='gelu')
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def forward(self, x):
        return self.layers(x)


class Vit(nn.Module):
    def __init__(self):
        super().__init__()
        self.patches = nn.Conv2d(3, 16, 7, 7)
        self.first = nn.Parameter(torch.randn(1, 1, 16))
        self.position = nn.Parameter(torch.randn(1, 7, 16))
        self.norm = nn.LayerNorm(16)
        self.scale = nn.Parameter(torch.rand(16))
        self.dense = nn.Linear(16, 16)

    def forward(self, x):
        x = self.patches(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.first.expand(x.shape[0], -1, -1), x], 1) + self.position
        return (x + self.scale * self.dense(self.norm(x)))[:, 0]


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(3, 8, 3, 2, 1, bias=False)
        self.norm = nn.BatchNorm2d(8)
        self.b = nn.Conv2d(3, 8, 1, 2)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Linear(8, 5)

    def forward(self, x):
        y = F.relu(self.norm(self.a(x)), inplace=True)
        y = self.pool(F.relu(y + self.b(x)))
        return self.head(torch.flatten(F.adaptive_avg_pool2d(y, 1), 1))


class Sequence(nn.Module):
    """Groups, normalisations, joins and cuts over a length that varies."""

    def __init__(self):
        super().__init__()
        self.wide = nn.utils.parametrizations.weight_norm(nn.Conv1d(4, 12, 5, padding=2))
        self.deep = nn.Conv1d(12, 12, 3, padding=1, groups=4)
        self.norm = nn.GroupNorm(3, 12)
        self.shift = nn.Parameter(torch.randn(12, 1))
        self.mix = nn.Parameter(torch.randn(6, 12))

    def forward(self, x):
        x = self.wide(x) - self.shift
        a, b, c = self.norm(self.deep(x)).chunk(3, 1)
        x = torch.cat([c * 0.5, a, b + 1.0], 1)
        x = F.linear(x.transpose(1, 2), self.mix)
        return torch.cat([x[:, 1:], x[:, :1]], 1).mean(1, keepdim=True) - 2.0 * x[:, 3:].mean(1, keepdim=True)


class Shared(nn.Module):
    """One tensor under two names, and one stored transposed."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(6, 6, bias=False)
        self.b = nn.Linear(6, 6, bias=False)
        self.b.weight = self.a.weight
        self.c = nn.Parameter(torch.randn(6, 4).t())

    def forward(self, x):
        return F.linear(self.b(self.a(x)), self.c)


class Planes(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(2, 6, (3, 5), padding=1)

    def forward(self, x):
        x = self.a(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear') + F.interpolate(x, scale_factor=2, mode='nearest')
        return torch.softmax(x.unflatten(1, (2, 3)).permute(0, 2, 4, 1, 3), 1)


class WritesOverView(nn.Module):
    def forward(self, x):
        y = x * 2.0
        view = y.view(2, 6)
        y.relu_()
        return view + 1.0


class Unknown(nn.Module):
    def forward(self, x):
        return torch.tanh(x) + F.hardswish(x + 1.0)


class Masked(nn.Module):
    def forward(self, x):
        return F.scaled_dot_product_attention(x, x, x, is_causal=True)


class LastState(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(4, 4, batch_first=True)

    def forward(self, x):
        return self.lstm(x)[1][0]


class Tokens(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(10, 4)

    def forward(self, x):
        return self.table(x)


def write(name, model, example, free=None, longer=None, runs=True, training=False):
    model.train(training)
    shapes = ({free: Dim.AUTO},) if free is not None else None
    program = torch.export.export(model, (example,), dynamic_shapes=shapes)
    torch.export.save(program, str(HERE / f'{name}.pt2'))
    for suffix, values in (('', example), ('.longer', longer)):
        if values is None or not runs:
            continue
        with torch.no_grad():
            result = model(values)
        values.numpy().astype('<f4').tofile(HERE / f'{name}{suffix}.in')
        result.contiguous().numpy().astype('<f4').tofile(HERE / f'{name}{suffix}.out')


write('detector', Detector(), torch.randn(1, 1, 400), 2, torch.randn(1, 1, 977))
write('holds_length', HoldsLength(), torch.randn(1, 1, 400), 2, torch.randn(1, 1, 977))
write('encoder', Encoder(), torch.randn(1, 9, 16), 1, torch.randn(1, 21, 16))
write('vit', Vit(), torch.randn(1, 3, 14, 21))
write('residual', Residual(), torch.randn(3, 3, 16, 24))
write('sequence', Sequence(), torch.randn(1, 4, 31), 2, torch.randn(1, 4, 50))
write('shared', Shared(), torch.randn(2, 5, 6))
write('planes', Planes(), torch.randn(1, 2, 6, 7))
write('writes_over_view', WritesOverView(), torch.randn(3, 4), runs=False)
write('unknown', Unknown(), torch.randn(3, 4), runs=False)
write('masked', Masked(), torch.randn(1, 2, 5, 4), runs=False)
write('last_state', LastState(), torch.randn(1, 5, 4), runs=False)
write('tokens', Tokens(), torch.randint(0, 10, (1, 5)), runs=False)
write('training', nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5)), torch.randn(3, 4), runs=False, training=True)
