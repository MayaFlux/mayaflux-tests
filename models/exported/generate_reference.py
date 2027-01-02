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
        return torch.lgamma(x) + torch.digamma(x + 1.0)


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


class Gpt(nn.Module):
    """A causal block with a table of positions, cut to the length of what it is given."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.qkv = nn.Linear(16, 48)
        self.out = nn.Linear(16, 16)
        self.position = nn.Parameter(torch.randn(1, 80, 16))
        self.wide = nn.Linear(16, 32)
        self.narrow = nn.Linear(32, 16)

    def forward(self, x):
        b, t, c = x.shape
        x = x + self.position[:, :t]
        q, k, v = (part.view(b, t, 2, c // 2).transpose(1, 2) for part in self.qkv(self.norm(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).contiguous().view(b, t, c))
        return x + self.narrow(F.gelu(self.wide(x), approximate='tanh'))


class Mobile(nn.Module):
    """Depthwise convolution, squeeze and excite, and activations that write over their input."""

    def __init__(self):
        super().__init__()
        self.expand = nn.Conv2d(3, 12, 1)
        self.depth = nn.Conv2d(12, 12, 3, 1, 1, groups=12)
        self.squeeze = nn.Conv2d(12, 4, 1)
        self.excite = nn.Conv2d(4, 12, 1)
        self.out = nn.Conv2d(12, 3, 1)

    def forward(self, x):
        y = F.hardswish(self.expand(x), inplace=True)
        y = F.silu(self.depth(F.relu6(y, inplace=True)), inplace=True)
        w = self.excite(F.relu(self.squeeze(y.mean((2, 3), keepdim=True))))
        y = self.out(y * F.hardsigmoid(w))
        y += x
        return y


class Wave(nn.Module):
    """Gated causal convolutions, each looking further back."""

    def __init__(self):
        super().__init__()
        norm = nn.utils.parametrizations.weight_norm
        self.first = nn.Conv1d(1, 8, 1)
        self.gates = nn.ModuleList([norm(nn.Conv1d(8, 16, 2, dilation=2**i)) for i in range(3)])
        self.back = nn.ModuleList([nn.Conv1d(8, 8, 1) for _ in range(3)])

    def forward(self, x):
        x = self.first(x)
        total = 0
        for gate, back in zip(self.gates, self.back):
            a, b = gate(F.pad(x, (gate.dilation[0], 0))).chunk(2, 1)
            y = torch.tanh(a) * torch.sigmoid(b)
            total = total + y
            x = x + back(y)
        return total


class Functions(nn.Module):
    """Every function by itself, one after another in the result."""

    def __init__(self):
        super().__init__()
        self.each = nn.PReLU(4)
        self.one = nn.PReLU()

    def forward(self, x):
        above = x.abs() + 0.1
        return torch.cat([
            torch.tanh(x), F.silu(x), F.hardswish(x), F.hardsigmoid(x), F.relu6(x), F.hardtanh(x, -0.5, 2.0),
            F.elu(x, 1.3), F.leaky_relu(x, 0.2), F.leaky_relu(x), F.softplus(x), F.softplus(x, 2.5),
            F.gelu(x, approximate='tanh'), F.glu(x, 1), self.each(x), self.one(x),
            above.sqrt(), above.rsqrt(), x.square(), above.reciprocal(), 2.0 / above, 1.0 - x, -x,
            x ** 3, above ** 0.5, above ** -1.7, above ** 2.2,
            x.clamp(-1.0, 0.5), x.clamp(min=0.25), x.clamp(max=0.25),
        ], 1)


class Broadcast(nn.Module):
    """Tensors of different shapes, computed and stored, whose axes lie in different orders."""

    def __init__(self):
        super().__init__()
        self.grid = nn.Parameter(torch.randn(6, 5))
        self.lanes = nn.Parameter(torch.randn(3, 1, 5))
        self.gain = nn.Parameter(torch.tensor(1.7))
        self.dense = nn.Linear(5, 5)

    def forward(self, x):
        rows = x.mean(-1, keepdim=True)
        columns = x.mean(1).mean(0)
        y = (x - rows) / (rows * rows + 1.0) * self.grid + self.gain
        y = y * self.dense(x) - columns
        z = rows + columns
        y = torch.maximum(y, z) * z.transpose(1, 2).transpose(1, 2) - torch.minimum(columns, y)
        y -= columns * 0.5
        y *= rows
        return (y.unsqueeze(1) * self.lanes) / (1.5 + self.grid.abs()) + torch.sub(y, columns, alpha=0.3).unsqueeze(1)


class Pads(nn.Module):
    def forward(self, x):
        planes = F.pad(F.pad(x, (1, 2, 3, 0), value=0.5).unsqueeze(1), (2, 2, 1, 3), mode='reflect').squeeze(1)
        return torch.cat([
            F.pad(x, (4, 1)), F.pad(x, (4, 1), mode='reflect'), F.pad(x, (4, 1), mode='replicate'),
            F.pad(x, (4, 1), mode='circular'), F.pad(x.transpose(1, 2), (0, 0, 2, 3)).transpose(1, 2), planes[:, :, 2:],
        ], 1)


class Masks(nn.Module):
    """Masks of true and false and of numbers, over heads and without them, at the length of the input."""

    def __init__(self):
        super().__init__()
        self.register_buffer('past', torch.ones(40, 40, dtype=torch.bool).tril().view(1, 1, 40, 40))
        near = torch.zeros(40, 40)
        near[torch.arange(40)[:, None] - torch.arange(40)[None] > 3] = float('-inf')
        self.register_buffer('near', near)
        self.slope = nn.Parameter(torch.randn(2, 1, 1))

    def forward(self, x):
        t = x.shape[1]
        heads = x.view(1, t, 2, 4).transpose(1, 2)
        y = F.scaled_dot_product_attention(heads, heads, heads, attn_mask=self.past[:, :, :t, :t])
        y = y + F.scaled_dot_product_attention(heads, heads, heads, attn_mask=self.near[:t, :t] + self.slope)
        z = F.scaled_dot_product_attention(x, x, x, attn_mask=self.past[0, 0, :t, :t])
        return y.transpose(1, 2).reshape(1, t, 8) + z


class ByHand(nn.Module):
    """Attention written out: a product, a stored triangle, a softmax and another product."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(16, 48)
        self.out = nn.Linear(16, 16)
        self.register_buffer('past', torch.tril(torch.ones(64, 64)).view(1, 1, 64, 64))

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = (part.view(b, t, 2, c // 2).transpose(1, 2) for part in self.qkv(x).split(16, dim=2))
        scores = (q @ k.transpose(-2, -1)) * k.size(-1) ** -0.5
        scores = scores.masked_fill(self.past[:, :, :t, :t] == 0, float('-inf'))
        y = F.softmax(scores, -1) @ v
        return x + self.out(y.transpose(1, 2).contiguous().view(b, t, c))


class MadeMasks(nn.Module):
    """Masks made while the model runs, as large as its input is long."""

    def __init__(self):
        super().__init__()
        self.turn = nn.Parameter(torch.randn(16, 4))

    def forward(self, x):
        t = x.shape[1]
        ahead = torch.triu(torch.ones(t, t, dtype=torch.bool), 1)
        endless = torch.full((t, t), float('-inf')).triu(2)
        at = torch.arange(t)
        scores = torch.bmm(x * 0.25, x.transpose(1, 2)).masked_fill(ahead, -1e9) + endless
        scores = torch.where(ahead, scores, scores * 0.5)
        y = torch.softmax(scores, -1, dtype=x.dtype) @ x @ self.turn
        loud = x.sum(-1) > 0
        y = y * loud.unsqueeze(-1).to(x.dtype) + y * (~loud).to(x.dtype)[..., None] * 0.3
        near = (at[:, None] - at[None]).abs() <= 2
        y = y + (near & ~ahead).type_as(x) @ y
        y = y + F.scaled_dot_product_attention(y * 0.1, y, y, attn_mask=near | (at[:, None] == at[None]))
        return y + x.amax(-1, keepdim=True) - x.amin((1, 2), keepdim=True) + (at < 3).to(x.dtype)[:, None] * x.mean()


class Products(nn.Module):
    """Products of tensors whose rows and columns lie either way, with batches that repeat."""

    def __init__(self):
        super().__init__()
        self.left = nn.Parameter(torch.randn(7, 6))
        self.line = nn.Parameter(torch.randn(5))
        self.stack = nn.Parameter(torch.randn(2, 5, 4))

    def forward(self, x):
        y = x.transpose(-2, -1)
        a = x @ y
        b = y @ x
        c = (a @ x).sum((0, 1)) + (x @ b).sum((0, 1))
        d = (self.left @ x).mean(-2) + torch.matmul(x, self.line).amax(-1, keepdim=True) * c
        e = (x.unsqueeze(1) @ self.stack).sum(-1).mean((1, 2))
        f = torch.matmul(torch.matmul(c, y), x[:, 0:1].expand(-1, 6, -1)).squeeze(1) if x.dim() == 3 else c
        return d + e[:, None] + f.mean(1) + torch.where(d > 0, 1.0, d) + torch.where(d.ne(0.0), d, 2.0)


class Language(nn.Module):
    """Tokens and their positions through two blocks, to scores whose weights are those of the tokens."""

    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(40, 16)
        self.positions = nn.Embedding(64, 16)
        self.blocks = nn.ModuleList([ByHand(), Gpt()])
        self.norm = nn.LayerNorm(16)
        self.score = nn.Linear(16, 40, bias=False)
        self.score.weight = self.tokens.weight

    def forward(self, x):
        y = self.tokens(x) + self.positions(torch.arange(x.shape[1], device=x.device))
        for block in self.blocks:
            y = block(y)
        return self.score(self.norm(y))


class Views(nn.Module):
    """Weights seen transposed, cut, repeated and reshaped, one of them after another."""

    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(torch.randn(6, 4, 5))

    def forward(self, x):
        a = self.table.permute(2, 0, 1)[1:4, 2:]
        b = a.transpose(0, 1)[:, 1].reshape(2, 8)
        c = self.table[:1, :, 2:3].expand(3, -1, 7)[1:].flatten(1)
        d = self.table[3].t().unsqueeze(1).expand(-1, 2, -1)[..., 1:]
        return x @ b + (x @ c)[:, 20:28] + F.linear(x, b.t()) * d[2, 1, 1] + d.transpose(0, 1)[1, :2].sum()


class Recurrent(nn.Module):
    """Layers of LSTM and GRU both ways over several sequences, narrower and wider than what they read, and their last states."""

    def __init__(self):
        super().__init__()
        self.a = nn.LSTM(5, 7, 2, batch_first=True, bidirectional=True)
        self.b = nn.GRU(14, 6, 2, bidirectional=True)
        self.c = nn.LSTM(12, 9, bias=False, batch_first=True)
        self.d = nn.GRU(9, 11, bias=False)

    def forward(self, x):
        x, (h, c) = self.a(x)
        y, g = self.b(x.transpose(0, 1))
        z, (hz, cz) = self.c(y.transpose(0, 1))
        w, gw = self.d(z.transpose(0, 1))
        lasts = torch.cat([h[-1], h[0], c[1], c[3], g[2], g[1], hz[0], cz[-1], gw[0]], 1)
        return torch.cat([w.transpose(0, 1).flatten(1), lasts], 1)


class Stream(nn.Module):
    """State that is given and given back, as models made for streams have it."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(4, 6, 2, batch_first=True)
        self.gru = nn.GRU(6, 5, batch_first=True)
        self.start = nn.Parameter(torch.randn(1, 1, 5))

    def forward(self, x, h, c):
        x, (h, c) = self.lstm(x, (h, c))
        return self.gru(x, self.start)[0], h, c


class Projected(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(4, 6, proj_size=3, batch_first=True)

    def forward(self, x):
        return self.lstm(x)[0]


class Separate(nn.Module):
    """Down and back up again over a signal brought to one scale, as Demucs does it."""

    def __init__(self):
        super().__init__()
        self.down = nn.Conv1d(2, 8, 8, 4, 2)
        self.norm = nn.GroupNorm(2, 8)
        self.wide = nn.Conv1d(8, 16, 1)
        self.lstm = nn.LSTM(8, 8, 1, bidirectional=True, batch_first=True)
        self.join = nn.Linear(16, 8)
        self.up = nn.ConvTranspose1d(8, 2, 8, 4, 2)

    def forward(self, x):
        mean = x.mean((1, 2), keepdim=True)
        size = x.std((1, 2), keepdim=True)
        y = (x - mean) / (size + 1e-5)
        skip = F.glu(self.wide(F.gelu(self.norm(self.down(y)))), 1)
        y = self.join(self.lstm(skip.transpose(1, 2))[0]).transpose(1, 2)
        return self.up(y + skip) * size + mean


class UpPlanes(nn.Module):
    """Transposed convolutions over planes: groups, dilation, sizes that differ by axis, and longer ends."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(3, 8, 3, 2, 1)
        self.b = nn.Conv2d(8, 12, 3, 2, 1)
        self.up = nn.ConvTranspose2d(12, 8, 3, 2, 1, output_padding=1, groups=4)
        self.odd = nn.ConvTranspose2d(16, 4, (3, 4), (2, 3), (1, 0), dilation=(1, 2), bias=False)

    def forward(self, x):
        a = F.elu(self.a(x))
        return self.odd(torch.cat([a, F.softplus(self.up(self.b(a)))], 1))


class Spreads(nn.Module):
    def forward(self, x):
        return torch.cat([x.std(-1), x.var(-1, correction=2), x.std(2, unbiased=False),
            torch.std(x, (0, 2), correction=0)[None], x.std().expand(1, 4), x.var((1, 2))[:, None].expand(1, 4)], 1)


class Listen(nn.Module):
    """From sound to the logarithms of what each frame may be, as speech models begin and end."""

    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(50))
        self.register_buffer('bands', torch.rand(26, 8))
        self.gru = nn.GRU(8, 12, batch_first=True, bidirectional=True)
        self.out = nn.Linear(24, 6)

    def forward(self, x):
        power = torch.stft(x, 50, 20, window=self.window, return_complex=True).abs() ** 2
        x = torch.log((power.transpose(1, 2) @ self.bands).clamp(min=1e-5))
        return torch.log_softmax(self.out(self.gru(x)[0]), -1)


class Spectra(nn.Module):
    """Every way of reading complex numbers, from transforms of even, odd and short windows.

    The first frame is its own mirror image, so the sign of its phase is only rounding, and it is left out.
    """

    def forward(self, x):
        z = torch.stft(x, 32, 8, window=torch.hann_window(32, dtype=x.dtype), return_complex=True)
        odd = torch.stft(x[0], 25, 10, 16, torch.hamming_window(16, periodic=False, dtype=x.dtype), center=False, normalized=True, return_complex=True)
        pair = torch.view_as_real(z)
        turned = z * torch.view_as_complex(pair * 0.5).conj() * z.abs()
        parts = [z.abs(), z.real, z.imag, pair.square().sum(-1), pair[..., 1], (z * z.conj()).real, turned.imag, turned.abs()]
        far = (z.angle() * (z.abs() > 0.3))[..., 1:]
        return torch.cat([p.flatten(1) for p in parts] + [far.flatten(1), odd.abs().flatten().expand(2, -1),
            torch.log_softmax(1000.0 * z.real, 1).flatten(1) * 1e-3], 1)


class MasksSpectrum(nn.Module):
    """Sound to a spectrum, a mask over it, and back to sound, as separation by a mask does."""

    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(64))
        self.mask = nn.Conv1d(33, 33, 3, padding=1)

    def forward(self, x):
        z = torch.stft(x, 64, 16, window=self.window, return_complex=True)
        return torch.istft(z * torch.sigmoid(self.mask(z.abs())), 64, 16, window=self.window)


class Ends(nn.Module):
    """Cuts counted from the end of a length that varies."""

    def forward(self, x):
        return torch.cat([x[:, :, :-1].mean(-1), x[:, :, 1:-2].amax(-1), x[:, :, -1], x[:, :, -4], x[:, :, -3:].flatten(1), x[:, :, -5:-2].flatten(1), x[..., 2:].sum(-1)], 1)


class Sizes(nn.Module):
    """interpolate by sizes and by factors that are not whole, on what is computed and on what is stored."""

    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(torch.randn(1, 2, 7, 7))

    def forward(self, x):
        parts = [F.interpolate(x, size=(9, 17), mode='bilinear'), F.interpolate(x, scale_factor=(2.05, 1.7), mode='bilinear'),
            F.interpolate(x, size=(4, 5), mode='bicubic'), F.interpolate(x, scale_factor=2.09, mode='nearest'), F.interpolate(x, size=(11, 13), mode='nearest'),
            F.interpolate(x, size=(12, 20), mode='bilinear', align_corners=True), F.interpolate(x, scale_factor=2, mode='bicubic', align_corners=True),
            F.interpolate(self.table, scale_factor=((9 + 0.1) / 7, (5 + 0.1) / 7), mode='bicubic'), F.interpolate(x[:, 0], size=23, mode='linear')]
        return torch.cat([part.flatten() for part in parts])


class Letters(nn.Module):
    """einsum over stored and computed tensors: contractions, batches, sums, and products with nothing summed."""

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.randn(4, 3, 5))

    def forward(self, x):
        parts = [torch.einsum('bhtd,bhsd->bhts', x, x), torch.einsum('bhtd,hde->bteh', x, self.a[:2]),
            torch.einsum('bhtd->bd', x), torch.einsum('ijk,k->ji', self.a, torch.linspace(-1.0, 2.0, 5)), torch.einsum('bhtd,bhtd->bt', x, x),
            torch.einsum('bhtd,ijk->bi', x, self.a), torch.einsum('bt,bh->bht', x[:, 0, :, 0], x[:, :, 0, 0])]
        return torch.cat([part.expand_as(part).flatten() for part in parts])


class Trims(nn.Module):
    """Complex numbers cut and turned before they are read, and a spectrum brought to a scale by its largest value."""

    def forward(self, x):
        z = torch.stft(x, 32, 8, window=torch.hann_window(32, dtype=x.dtype), return_complex=True)
        loud = z[..., :-1].abs().square().clamp(min=0.1).log10()
        loud = torch.maximum(loud, loud.max() - 1.5)
        parts = [loud, z[:, 3:9].transpose(1, 2)[:, 1:].abs(), z.permute(2, 0, 1)[2:5].real.permute(1, 2, 0), z[:, -2].imag, z.unsqueeze(1).squeeze(1)[:, :4].abs(),
            torch.log2(x.abs() + 1.0), torch.log1p(x.abs()), x.max(1, keepdim=True)[0], x.min(-1).values[:, None], torch.min(x, 0.5 * x)]
        return torch.cat([part.flatten(1) for part in parts], 1)


class Axes(nn.Module):
    """Convolutions whose stride, padding and dilation differ from axis to axis, by both kernels."""

    def __init__(self):
        super().__init__()
        self.wide = nn.Conv2d(4, 40, (5, 3), stride=(2, 1), padding=(2, 1), dilation=(1, 2))
        self.apart = nn.Conv2d(4, 4, (3, 5), stride=(1, 3), padding=(0, 2), dilation=(2, 1), groups=4)

    def forward(self, x):
        return torch.cat([self.wide(x).flatten(), self.apart(x).flatten()])


class Places(nn.Module):
    """grid_sample between elements and at the nearest, with every edge, aligned or not, at places well past the plane."""

    def forward(self, x):
        grid = x[:, :2, :5].permute(0, 2, 3, 1) * 1.7
        parts = [F.grid_sample(x, grid, mode=mode, padding_mode=edge, align_corners=corners)
            for mode in ('bilinear', 'nearest') for edge in ('zeros', 'border', 'reflection') for corners in (False, True)]
        return torch.cat([part.flatten(1) for part in parts], 1)


class Picks(nn.Module):
    """topk and arithmetic on the places it gives, stacks, grids, constants, unit vectors, and zeros as long as the input or longer."""

    def forward(self, x):
        n = x.shape[0]
        best, at = torch.topk(x, 6, dim=-1)
        least, low = x.topk(3, largest=False)
        tall = x.reshape(n, 8, 5).topk(4, dim=1)[0]
        where = torch.stack([(at % 8) * 4.0 + 2.0, (at // 8) * 4.0 + 2.0], -1) / torch.tensor([64.0, 40.0])
        turned = torch.stack([(at - 21) % 7, (at - 21) // 7, torch.remainder(at, -6)], 1)
        y, across = torch.meshgrid(torch.linspace(0.5, 3.5, 4) / 4, torch.linspace(-1.0, 1.0, 5), indexing='ij')
        u, v = torch.meshgrid(torch.arange(5.0), torch.arange(8.0), indexing='xy')
        out = torch.zeros(n * 2, 4)
        out += x[:, :8].reshape(n * 2, 4)
        fixed = torch.zeros(2, 20)
        fixed += torch.stack([y.flatten(), across.flatten()])
        parts = [best, at, least, low, tall, where, turned, out.reshape(n, 8), x * (u * v).flatten(), x[:, :20] + fixed[1], x[:, :20] * fixed[0],
            F.normalize(x, dim=-1), F.normalize(x.reshape(n, 8, 5), dim=1), torch.linalg.vector_norm(x, dim=1, keepdim=True)]
        return torch.cat([part.flatten(1).to(x.dtype) for part in parts], 1)


class Finds(nn.Module):
    """Where the largest and smallest lie, the first of equal ones, and sines far out, as of positions worked out on each run."""

    def forward(self, x):
        n = x.shape[0]
        steps = torch.floor_divide(x, 0.5)
        most, at = x.max(-1)
        rate = torch.exp(torch.arange(6.0) * -0.7)
        turns = torch.arange(4.0)[:, None] * rate
        places = torch.cat([torch.sin(turns), torch.cos(turns)], -1)
        parts = [torch.sin(x * 64.0), torch.cos(x * 64.0), torch.sin(x), torch.cos(x), torch.erf(x), F.selu(x), F.mish(x), F.logsigmoid(4.0 * x),
            x.argmax(-1), x.argmin(1), steps.argmax(2, keepdim=True), steps.argmin(-1), steps.argmax(1), most, at, x.max(1)[1],
            x.min(-1, keepdim=True).indices, x.transpose(1, 2).argmax(1), x + places, x + 0.25 * x.argmax(0), x * x.argmin(0, keepdim=True),
            x[:, 0] + 0.5 * x.argmax(), x[:, 1] - 0.5 * x.argmin(), steps[:, 1] + steps.argmax()]
        return torch.cat([part.reshape(n, -1).to(x.dtype) for part in parts], 1)


class Running(nn.Module):
    """Running sums, products and extremes, along any axis and over a length that varies, and the positions a mask gives."""

    def forward(self, x):
        seen = (x > 0.0).to(x.dtype)
        low = 0.25 * x
        parts = [low.cumsum(-1), low.cumsum(1), low.transpose(1, 2).cumsum(1), (1.0 + 0.1 * x).cumprod(1), x.cummax(-1)[0], x.cummin(1).values, seen.cumsum(-1) * seen]
        return torch.cat([part.flatten(1) for part in parts], 1)


class Turns(nn.Module):
    """rfft and irfft by themselves and around a filter, of lengths that are powers of two and not, padded and cut."""

    def __init__(self):
        super().__init__()
        self.gains = nn.Parameter(torch.rand(3, 21, 2))

    def forward(self, x):
        z = torch.fft.rfft(x, norm='ortho')
        w = torch.view_as_complex(torch.view_as_real(torch.fft.rfft(x, n=64)) * 0.5)
        y = torch.fft.rfft(0.25 * x.transpose(1, 2), dim=1)
        parts = [torch.view_as_real(z), torch.fft.irfft(torch.view_as_complex(torch.view_as_real(z) * self.gains), n=40, norm='ortho'),
            torch.fft.irfft(w), torch.view_as_real(y), torch.fft.irfft(y, dim=1, n=33), torch.view_as_real(torch.fft.rfft(x, n=25, norm='forward')), z.abs()]
        return torch.cat([part.flatten(1) for part in parts], 1)


class PlainCells(nn.Module):
    """Plain recurrent layers by tanh and by ReLU, both ways and more than one, with their last states."""

    def __init__(self):
        super().__init__()
        self.a = nn.RNN(5, 7, 2, batch_first=True, bidirectional=True)
        self.b = nn.RNN(14, 6, nonlinearity='relu', bias=False)

    def forward(self, x):
        x, h = self.a(x)
        y, g = self.b(x.transpose(0, 1))
        return torch.cat([y.transpose(0, 1).flatten(1), h[0], h[3], g[0]], 1)


class Volumes(nn.Module):
    """Convolutions and pools over volumes, and pools over planes and sequences whose axes differ."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv3d(2, 6, 3, padding=1)
        self.norm = nn.BatchNorm3d(6)
        self.b = nn.Conv3d(6, 4, (1, 3, 2), stride=(1, 2, 1), padding=(0, 1, 0), dilation=(1, 1, 2), groups=2, bias=False)

    def forward(self, x):
        y = F.relu(self.norm(self.a(x)))
        plane = x[:, :, 1]
        line = x[:, :, 0, 0]
        parts = [self.b(F.max_pool3d(y, 2, stride=1)), F.avg_pool3d(y, (2, 3, 3), stride=(1, 2, 1), padding=(1, 1, 0)), F.adaptive_avg_pool3d(y, 1),
            F.avg_pool3d(y, 3, padding=1, count_include_pad=False), F.max_pool2d(plane, (3, 2), stride=(1, 2), padding=(1, 0)), F.avg_pool2d(plane, 2),
            F.max_pool2d(plane, 2, stride=1, dilation=2), F.avg_pool1d(line, 3, stride=2, padding=1), F.max_pool1d(line, 3)]
        return torch.cat([part.flatten(1) for part in parts], 1)


class Taken(nn.Module):
    """Elements picked by places known beforehand and worked out on each run, repeated, turned around and moved on."""

    def __init__(self):
        super().__init__()
        self.register_buffer('order', torch.tensor([2, 0, 3, 1]))
        self.register_buffer('table', torch.randn(5, 4))

    def forward(self, x):
        n = x.shape[0]
        at = x[:, 0].argmax(-1)
        each = torch.topk(x, 3)[1]
        parts = [x[:, self.order], x[..., torch.tensor([[0, 5], [-1, 2]])], x.index_select(2, torch.tensor([6, 6, 1])), torch.gather(x, 2, each), torch.gather(x, 1, each[:, :2] % 4),
            x[:, torch.tensor([0, 3, 1]), torch.tensor([-1, 2, 0])], self.table.T[x[:, :, 0].argmax(1)], x[:, :, 1::2], x[:, -3:, :-1:3], x.flip(-1), x.flip([0, 2]) * 0.5, x.roll(2, 2),
            x.roll((-1, 3), (1, 2)), x.repeat(1, 2, 3), x.tile(1, 2), x.repeat_interleave(3, 1), torch.arange(1.0, 15.0, 2.0) * x, self.table.flip(1)[:, 1:3].sum() * x[:, 0], x[:, :, 0].index_select(1, at[:1] % 4)]
        return torch.cat([part.reshape(n, -1) for part in parts], 1)


class Sorts(nn.Module):
    """Lines in order along any axis, where their values were, more of the largest than one pass keeps, and where extremes so far lie."""

    def forward(self, x):
        n = x.shape[0]
        steps = torch.floor_divide(x, 0.5)
        up, at = x.sort(-1)
        most, where = x.cummax(-1)
        parts = [up, at, x.sort(1, descending=True)[0], x.argsort(1), torch.sort(steps, dim=-1, stable=True)[1], torch.sort(steps, dim=2, descending=True, stable=True)[1], x.topk(40)[0], x.topk(35, largest=False)[1],
            most, where, x.cummin(1).indices, steps.cummax(2).indices]
        return torch.cat([part.reshape(n, -1).to(x.dtype) for part in parts], 1)


class PlanesOfBins(nn.Module):
    """Transforms over planes and of complex numbers, scaled each way, and their bins moved to the middle and back."""

    def forward(self, x):
        flat = lambda z: torch.view_as_real(z)
        z = torch.fft.fft(x[..., 0])
        w = torch.fft.rfft2(x, norm='ortho')
        parts = [flat(z), torch.fft.ifft(z * 1.0).real, flat(w), torch.fft.irfft2(w, s=x.shape[-2:], norm='ortho'), flat(torch.fft.fft2(x, s=(8, 5))), flat(torch.fft.fftn(x, dim=(1, 3))),
            flat(torch.fft.ifft2(torch.fft.fft2(x), norm='forward')) * 0.1, torch.fft.fftshift(x), torch.fft.ifftshift(x, dim=2), flat(torch.fft.fftshift(w, dim=-2)), torch.fft.irfftn(torch.fft.rfftn(x), s=x.shape)]
        return torch.cat([part.flatten() for part in parts])


class Names(nn.Module):
    """einsum with an ellipsis, on either side and repeated, and with three tensors."""

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.randn(4, 6))
        self.b = nn.Parameter(torch.randn(6, 5))
        self.c = nn.Parameter(torch.randn(1, 3, 1, 5))

    def forward(self, x):
        n = x.shape[0]
        parts = [torch.einsum('...i,ij->...j', x, self.a), torch.einsum('...ij->...ji', x), torch.einsum('b...i,ij,jk->b...k', x, self.a, self.b), torch.einsum('...ti,...si->...ts', x, x),
            torch.einsum('bhti,ij,bhtj->bht', x, self.a, torch.einsum('...i,ij->...j', x, self.a)), torch.einsum('...i,...i->...', torch.einsum('...i,ij->...j', x, self.a @ self.b), self.c)]
        return torch.cat([part.reshape(n, -1) for part in parts], 1)


class Roomier(nn.Module):
    """Pools whose last window reaches past the end, and the way back up and resizing over volumes."""

    def __init__(self):
        super().__init__()
        self.up = nn.ConvTranspose3d(2, 4, (2, 3, 4), stride=(1, 2, 3), padding=(0, 1, 2), output_padding=(0, 1, 2), groups=2, dilation=(2, 1, 1))

    def forward(self, x):
        plane = x[:, :, 1]
        parts = [self.up(x), F.interpolate(x, size=(5, 9, 7), mode='trilinear'), F.interpolate(x, scale_factor=2), F.max_pool2d(plane, 2, ceil_mode=True), F.max_pool2d(plane, 3, stride=2, padding=1, ceil_mode=True),
            F.avg_pool2d(plane, 3, stride=2, padding=1, ceil_mode=True), F.avg_pool2d(plane, 3, stride=2, padding=1, ceil_mode=True, count_include_pad=False), F.avg_pool1d(plane[:, 0], 4, ceil_mode=True),
            F.max_pool3d(x, 2, ceil_mode=True), F.max_pool2d(plane, 1, stride=4, ceil_mode=True)]
        return torch.cat([part.flatten() for part in parts])


class WritesOverZeros(nn.Module):
    def forward(self, x):
        kept = torch.zeros(8)
        part = kept[2:5]
        kept += x
        return part * 2.0 + x[:3]


class Cubic(nn.Module):
    def forward(self, x):
        return F.grid_sample(x, x[:, :2].permute(0, 2, 3, 1), mode='bicubic', align_corners=False) + x.flatten().topk(33)[0].sum()


def write(name, model, example, free=None, longer=None, runs=True, training=False, exact=False):
    """Exports a model and runs it. exact runs it in double precision, where PyTorch's own rounding would hide ours."""
    model.train(training)
    shapes = ({free: Dim.AUTO},) if free is not None else None
    program = torch.export.export(model, (example,), dynamic_shapes=shapes)
    torch.export.save(program, str(HERE / f'{name}.pt2'))
    for suffix, values in (('', example), ('.longer', longer)):
        if values is None or not runs:
            continue
        with torch.no_grad():
            result = model.double()(values.double()) if exact else model(values)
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
write('writes_over_view', WritesOverView(), torch.randn(3, 4))
write('unknown', Unknown(), torch.randn(3, 4), runs=False)
write('masked', Masked(), torch.randn(1, 2, 5, 4))
write('last_state', LastState(), torch.randn(1, 5, 4))
write('tokens', Tokens(), torch.randint(0, 10, (1, 5)))
write('training', nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5)), torch.randn(3, 4), runs=False, training=True)
write('gpt', Gpt(), torch.randn(1, 7, 16), 1, torch.randn(1, 70, 16))
write('mobile', Mobile(), torch.randn(2, 3, 9, 14))
write('wave', Wave(), torch.randn(1, 1, 60), 2, torch.randn(1, 1, 143))
write('functions', Functions(), 4.0 * torch.randn(3, 4, 37), 2, 30.0 * torch.randn(3, 4, 64))
write('broadcast', Broadcast(), torch.randn(2, 6, 5))
write('pads', Pads(), torch.randn(1, 3, 9), 2, torch.randn(1, 3, 21))
write('masks', Masks(), torch.randn(1, 9, 8), 1, torch.randn(1, 33, 8))
write('by_hand', ByHand(), torch.randn(1, 7, 16), 1, torch.randn(1, 60, 16))
write('made_masks', MadeMasks(), torch.randn(1, 7, 16), 1, torch.randn(1, 29, 16), exact=True)
write('products', Products(), torch.randn(3, 6, 5))
write('language', Language(), torch.randint(0, 40, (1, 7)), 1, torch.randint(0, 40, (1, 50)))
write('views', Views(), torch.randn(3, 2))
write('recurrent', Recurrent(), torch.randn(3, 8, 5))
write('projected', Projected(), torch.randn(1, 5, 4))

stream = Stream().eval()
given = (torch.randn(1, 5, 4), torch.randn(2, 1, 6), torch.randn(2, 1, 6))
torch.export.save(torch.export.export(stream, given), str(HERE / 'stream.pt2'))
with torch.no_grad():
    results = stream(*given)
torch.cat([part.flatten() for part in given]).numpy().astype('<f4').tofile(HERE / 'stream.in')
torch.cat([part.flatten() for part in results]).numpy().astype('<f4').tofile(HERE / 'stream.out')
write('separate', Separate(), 3.0 * torch.randn(1, 2, 64) + 0.5, 2, 0.2 * torch.randn(1, 2, 400) - 1.0)
write('up_planes', UpPlanes(), torch.randn(2, 3, 16, 24))
write('spreads', Spreads(), torch.randn(1, 4, 9), 2, torch.randn(1, 4, 77))
write('listen', Listen(), torch.randn(1, 400), 1, torch.randn(1, 1300))
write('spectra', Spectra(), torch.randn(2, 120), exact=True)
write('masks_spectrum', MasksSpectrum(), torch.randn(2, 400), 1, torch.randn(2, 960))
write('ends', Ends(), torch.randn(2, 3, 9), 2, torch.randn(2, 3, 40))
write('sizes', Sizes(), torch.randn(1, 2, 6, 10))
write('letters', Letters(), torch.randn(2, 2, 6, 3))
write('trims', Trims(), torch.randn(2, 100), 1, torch.randn(2, 333), exact=True)

write('axes', Axes(), torch.randn(2, 4, 21, 17))
write('places', Places(), torch.randn(2, 3, 7, 9), 0, torch.randn(5, 3, 7, 9))
write('picks', Picks(), torch.randn(3, 40), 0, torch.randn(11, 40))
write('finds', Finds(), 1.5 * torch.randn(3, 4, 12), 0, 2.0 * torch.randn(9, 4, 12), exact=True)
write('running', Running(), torch.randn(3, 4, 30), 2, torch.randn(3, 4, 301), exact=True)
write('turns', Turns(), torch.randn(2, 3, 40), 0, torch.randn(5, 3, 40), exact=True)
write('plain_cells', PlainCells(), torch.randn(3, 8, 5))
write('volumes', Volumes(), torch.randn(2, 2, 5, 9, 8), 0, torch.randn(3, 2, 5, 9, 8))
write('taken', Taken(), torch.randn(2, 4, 7), 0, torch.randn(6, 4, 7))
write('sorts', Sorts(), torch.randn(2, 3, 50), 0, torch.randn(4, 3, 50))
write('planes_of_bins', PlanesOfBins(), 0.25 * torch.randn(2, 3, 6, 5), exact=True)
write('names', Names(), 0.5 * torch.randn(2, 3, 7, 4), 0, 0.5 * torch.randn(5, 3, 7, 4), exact=True)
write('roomier', Roomier(), torch.randn(2, 2, 3, 6, 5))
write('writes_over_zeros', WritesOverZeros(), torch.randn(8))
write('cubic', Cubic(), torch.randn(1, 2, 6, 7))


class Hears(nn.Module):
    """A probability every 160 samples from 400 of them, with a state that carries the past."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 8, 400, stride=160)
        self.lstm = nn.LSTM(8, 8, batch_first=True)
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        x, _ = self.lstm(torch.relu(self.conv(x)).transpose(1, 2))
        return torch.sigmoid(4.0 * self.head(x))


class Pitches(nn.Module):
    """How much of each of 25 frequencies from 100 to 800 Hz is in 256 samples of 4 kHz sound, every 64."""

    def __init__(self, gives):
        super().__init__()
        self.gives = gives
        hz = 100.0 * 2.0 ** (torch.arange(25) / 8.0)
        turns = 2.0 * torch.pi * hz[:, None] * (torch.arange(256) - 128) / 4000.0
        window = torch.hann_window(256)
        self.register_buffer('taps', (torch.cat([turns.cos(), turns.sin()]) * window)[:, None])
        self.register_buffer('hz', hz)

    def forward(self, x):
        parts = torch.nn.functional.conv1d(x, self.taps, stride=64)
        scores = (parts[:, :25].square() + parts[:, 25:].square() + 1e-9).sqrt()
        if self.gives == 'scores':
            return scores
        sure = scores.transpose(1, 2).softmax(-1)
        if self.gives == 'probabilities':
            return sure
        frequency = (sure * self.hz).sum(-1)
        return (frequency, sure.amax(-1)) if self.gives == 'frequency' else frequency


write('hears', Hears(), 2.0 * torch.randn(1, 1, 1200), 2, 2.0 * torch.randn(1, 1, 8000))
for gives in ('scores', 'probabilities', 'frequency', 'frequency_alone'):
    write(f'pitch_{gives}', Pitches(gives), torch.zeros(1, 1, 1024), 2, runs=False)


class Projects(nn.Module):
    """Projections over two layers both ways, without biases, and from a state that is given."""

    def __init__(self):
        super().__init__()
        self.deep = nn.LSTM(4, 6, num_layers=2, proj_size=3, bidirectional=True, batch_first=True)
        self.bare = nn.LSTM(6, 5, proj_size=2, bias=False, batch_first=True)

    def forward(self, x):
        y, (h, c) = self.deep(x)
        start = (torch.tanh(y[:, 0:1, :2]).transpose(0, 1), torch.sigmoid(x[:, 1:2, :1].expand(-1, -1, 5) * 0.5).transpose(0, 1))
        z, (last, cell) = self.bare(y, start)
        return torch.cat([part.flatten() for part in (y, h, c, z, last, cell)])


class Lengths(nn.Module):
    """Norms of every order, and a convolution with groups and a dilation."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(4, 8, 3, stride=2, padding=3, dilation=2, groups=2)

    def forward(self, x):
        norms = [torch.linalg.vector_norm(x * (x > -0.5), order, dim=1) for order in (0, 1, 3, 2.5, float('inf'), float('-inf'))]
        return torch.cat([*norms, F.normalize(x, p=1.0, dim=1).sum(1), self.conv(x).flatten(1)], -1)


class Apart(nn.Module):
    """Places along axes that do not lie side by side, and of two axes in one tensor."""

    def forward(self, x):
        rows = torch.tensor([[0, 2, 1], [1, 1, 0]])
        planes = torch.tensor([3, 0, 2])
        return torch.cat([x[rows, :, planes].flatten(), x[:, torch.tensor([1, -1]), :, torch.tensor([0, 1])].flatten()])


class BothHalves(nn.Module):
    def forward(self, x):
        window = torch.hann_window(32)
        spectrum = torch.stft(x, 32, 8, window=window, onesided=False, return_complex=True)
        back = torch.istft(spectrum * 0.5, 32, 8, window=window, onesided=False)
        return torch.cat([spectrum.real.flatten(1), spectrum.imag.flatten(1), back], 1)


class SampledPlaces(nn.Module):
    """Planes by a cubic and volumes, at places inside and far outside them."""

    def forward(self, x):
        plane, volume = x[:, :2, 0], x[:, :2]
        at = 1.7 * torch.tanh(x[:, 2].unflatten(-1, (4, 2)))
        deep = 1.7 * torch.tanh(x[:, 2:5].permute(0, 2, 3, 4, 1))
        out = []
        for edge in ('zeros', 'border', 'reflection'):
            for aligned in (False, True):
                out.append(F.grid_sample(plane, at.flatten(1, 2), mode='bicubic', padding_mode=edge, align_corners=aligned))
                out.append(F.grid_sample(volume, deep, mode='bilinear', padding_mode=edge, align_corners=aligned))
                out.append(F.grid_sample(volume, deep, mode='nearest', padding_mode=edge, align_corners=aligned))
        return 0.25 * torch.cat([part.flatten(1) for part in out], 1)


class Stretches(nn.Module):
    """interpolate by whole factors over a length that varies."""

    def forward(self, x):
        line = [F.interpolate(x, scale_factor=k, mode=how) for k in (2, 3) for how in ('nearest', 'linear')]
        line.append(F.interpolate(x, scale_factor=3, mode='linear', align_corners=True))
        plane = x.unflatten(1, (2, 3))
        planes = [F.interpolate(plane, scale_factor=(2, 3), mode='bicubic'), F.interpolate(plane, scale_factor=(1, 2), mode='bilinear')]
        return torch.cat([part.flatten(1).flatten() for part in line + planes])


class StretchesByHalf(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=1.5, mode='linear')


write('projects', Projects(), torch.randn(1, 7, 4))
write('lengths', Lengths(), torch.randn(3, 4, 12))
write('apart', Apart(), torch.randn(3, 2, 5, 4))
write('both_halves', BothHalves(), torch.randn(2, 96), exact=True)
write('sampled', SampledPlaces(), torch.randn(2, 5, 4, 6, 8))
write('stretches', Stretches(), 0.25 * torch.randn(1, 6, 9), 2, 0.25 * torch.randn(1, 6, 40), exact=True)
write('stretches_by_half', StretchesByHalf(), torch.randn(1, 6, 9), 2, runs=False)


class Upward(nn.Module):
    """Transposed convolutions of every fit of kernel, stride and padding, with and without a bias, and what folds into the layer before it."""

    def __init__(self):
        super().__init__()
        lines = ((4, 2, 1, 0), (2, 2, 0, 0), (3, 2, 0, 0), (3, 2, 1, 1), (16, 8, 4, 0), (5, 3, 0, 2), (2, 3, 0, 0), (7, 2, 5, 0))
        self.lines = nn.ModuleList([nn.ConvTranspose1d(4, 3, k, stride=s, padding=p, output_padding=extra, bias=i % 2 == 0) for i, (k, s, p, extra) in enumerate(lines)])
        planes = (((4, 4), 2, 1, 0), ((3, 3), 2, 1, 1), ((2, 5), 2, (0, 1), 0), ((3, 3), (2, 3), 0, 0))
        self.planes = nn.ModuleList([nn.ConvTranspose2d(2, 3, k, stride=s, padding=p, output_padding=extra) for k, s, p, extra in planes])
        self.norm = nn.BatchNorm1d(3)
        self.conv = nn.Conv1d(4, 5, 3, padding=1)
        self.after = nn.BatchNorm1d(5)
        self.dense = nn.Linear(5, 6)
        self.scale = nn.Parameter(torch.linspace(-1.0, 1.0, 6))
        for norm in (self.norm, self.after):
            norm.running_mean.normal_()
            norm.running_var.uniform_(0.5, 2.0)

    def forward(self, x):
        parts = [line(x) for line in self.lines]
        parts.append(torch.relu(self.norm(parts[0])))
        parts += [plane(x.unflatten(1, (2, 2))) for plane in self.planes]
        y = torch.relu(self.after(self.conv(x))).transpose(1, 2)
        dense = self.dense(y)
        parts += [dense, dense * self.scale, F.gelu(self.dense(y)) * self.scale, torch.sigmoid(2.0 * (self.dense(y) * 3.0 - 1.0) + 0.5)]
        return torch.cat([part.flatten() for part in parts])


write('upward', Upward(), 0.5 * torch.randn(1, 4, 9), 2, 0.5 * torch.randn(1, 4, 31))


class Writes(nn.Module):
    """Every way to write by place, with places that meet and places that are left out."""

    def forward(self, x):
        places = x.argsort(1) // 2
        rows = torch.tensor([2, 0, 2])
        out = [torch.zeros_like(x).scatter(1, x.argsort(1), x), torch.ones_like(x).scatter(1, places, x), x.scatter(1, x.argmax(1, keepdim=True), 9.0)]
        out += [torch.zeros_like(x).scatter_add(1, places, x), x.scatter(1, places[:, :3], x[:, 2:5], reduce='multiply')]
        for how in ('sum', 'prod', 'mean', 'amax', 'amin'):
            for include in (True, False):
                out.append(x.scatter_reduce(1, places[:, :5], x[:, 1:6], reduce=how, include_self=include))
        out += [x.index_add(1, rows, x[:, :3], alpha=0.5), x.index_copy(1, rows, x[:, 3:6]), x.index_fill(1, rows, 3.0), x.index_add(0, torch.tensor([1, 1]), x[:2])]
        y = x.clone()
        y[:, rows] = x[:, 4:7]
        y[x > 0.5] = -1.0
        y[torch.tensor([-1, 1, -1]), rows] = 4.0
        out.append(y)
        cube = x.unflatten(1, (2, 2, 2)).clone()
        cube[:, torch.tensor([0, 1, 1]), torch.tensor([1, 0, 0])] = x[:, :6].unflatten(1, (3, 2))
        out += [cube.flatten(1), x.index_put((torch.tensor([1, 0, 1]),), x[:1] * 0.5, accumulate=True)]
        out.append(F.one_hot(x.argmax(1), 8).to(x.dtype))
        return torch.cat(out, 1)


class WritesApart(nn.Module):
    def forward(self, x):
        rows, last = torch.tensor([0, 2, 0]), torch.tensor([1, 3, 1])
        y = x.clone()
        y[rows, :, last] = x[1, :, :3].transpose(0, 1) * 2.0
        whole = x.index_put((rows, last - 1), x[0, 0, :2], accumulate=True) if x.shape[1] == x.shape[0] else x
        return y + whole + x.index_put((rows, last * 0), x[0, :, :1].transpose(0, 1).expand(3, 2)[:, :1] * 3.0, accumulate=True) + x.scatter(2, torch.tensor([[[3], [0]]]), 5.0)


class SomeOf(nn.Module):
    """What there is as many of as the values say, and what is made of it."""

    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(6, 3)

    def forward(self, x):
        above = x > 0.3
        some = x[above]
        rows = x[x[:, 0] > 0.0]
        at = torch.nonzero(above)
        i, j = torch.where(x < -0.2)
        changed = x.clone()
        changed[above] = torch.tanh(some) * 2.0 - 1.0
        kept = rows.softmax(1)
        out = [some.sum(), some.mean(), some.amax(), some.amin(), torch.masked_select(x, x[:1] > 0.0).mean(), x[i, j].sum(), (j + 1).to(x.dtype).mean(), x.index_select(0, at[:, 0]).sum()]
        return torch.cat([torch.stack(out), self.dense(torch.relu(rows)).sum(0), kept.mean(0), rows.amax(0), rows.mean().unsqueeze(0), changed.flatten()])


class Crowd(nn.Module):
    """Recurrent layers over as many sequences as there are."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(4, 5, num_layers=2, bidirectional=True, batch_first=True)
        self.gru = nn.GRU(10, 3, batch_first=True)

    def forward(self, x):
        y, (h, c) = self.lstm(x)
        z, last = self.gru(y)
        return torch.cat([z.flatten(1), last.transpose(0, 1).flatten(1), h.transpose(0, 1).flatten(1), c.transpose(0, 1).flatten(1)], 1)


class HowMany(nn.Module):
    def forward(self, x):
        return torch.nonzero(x > 0.5), x[x > 0.5] * 2.0


class HowManyMore(nn.Module):
    def forward(self, x):
        return x[x > 0.5].sort()[0]


write('writes', Writes(), torch.randn(3, 8), 0, torch.randn(7, 8))
write('writes_apart', WritesApart(), torch.randn(3, 2, 4))
write('some_of', SomeOf(), torch.randn(4, 6), 0, torch.randn(130, 6))
write('crowd', Crowd(), torch.randn(3, 6, 4), 0, torch.randn(8, 6, 4))
write('how_many', HowMany(), torch.randn(4, 6), 0, runs=False)
write('how_many_more', HowManyMore(), torch.randn(4, 6), runs=False)


class Clones(nn.Module):
    def forward(self, x):
        y = (2.0 * x).clone()
        z = y.clone()
        z.sigmoid_()
        return torch.cat([x, y, z, y.unflatten(1, (2, 3)).clone().tanh_().flatten(1), y], 1)


write('clones', Clones(), torch.randn(2, 6))


class Rounds(nn.Module):
    """Functions of each element that no layer of a common network has, and a change to whole numbers and back."""

    def forward(self, x):
        small = torch.tanh(x)
        broken = torch.where(x > 1.0, float('inf'), torch.where(x < -1.0, float('nan'), x))
        return torch.cat([
            torch.floor(x), torch.ceil(x), torch.round(torch.round(x * 4.0) / 2.0), torch.trunc(x), torch.sign(torch.trunc(x)),
            torch.tan(small), torch.asin(0.8 * small), torch.acos(0.8 * small), torch.atan(x), torch.atan2(x, small - 0.5),
            torch.sinh(x), torch.cosh(x), torch.expm1(x), torch.expm1(0.01 * x), torch.fmod(x, 0.75), torch.fmod(x, small * small + 0.5),
            2.0 ** x, x.to(torch.int64).to(x.dtype), (x * 3.0).int() * 0.5,
            torch.isnan(broken).to(x.dtype), torch.isinf(-broken).to(x.dtype), torch.logical_xor(x > 0.0, x.abs() > 1.0).to(x.dtype),
        ], 1)


class Judges(nn.Module):
    """Products and verdicts over axes, one of which varies."""

    def forward(self, x):
        above = x > 0.0
        whole = torch.floor(x)
        return torch.cat([x.prod(1), x.prod(0), x.prod()[None], above.any(1).to(x.dtype), above.all(1).to(x.dtype), (x > -1.0).all(0).to(x.dtype),
            whole.any(1, keepdim=True).flatten().to(x.dtype), whole.all(1).to(x.dtype), (x > 9.0).any()[None].to(x.dtype), (x > -9.0).all()[None].to(x.dtype)])


class Shorthands(nn.Module):
    """Operators PyTorch has for what others say in two or three."""

    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(torch.randn(4, 5))
        self.bias = nn.Parameter(torch.randn(5))

    def forward(self, x):
        n = x.shape[0]
        a, b, c, d = x.unbind(1)
        wide, tall = torch.broadcast_tensors(x[:, None], self.bias[:3, None])
        blank = torch.empty(2, 3).fill_(0.5)
        parts = [
            x.new_ones(n, 2) * x.new_full((2,), 1.5) + x.new_zeros(n, 1), torch.diff(x, dim=1), torch.diff(x, n=2, dim=1, prepend=x[:, :1]),
            torch.diff(x, dim=0).sum(0, keepdim=True).expand(n, -1), torch.concat([a[:, None], c[:, None]], 1), torch.concatenate([b[:, None] - d[:, None], x], 1),
            torch.outer(a, self.bias), torch.addmm(self.bias, x, self.table), torch.addmm(x @ self.table, x, self.table, beta=0.5, alpha=-2.0),
            (wide * tall).flatten(1), torch.movedim(x.unflatten(1, (2, 2)), 1, 2).flatten(1), torch.movedim(x.view(n, 2, 2, 1), (1, 3), (3, 1)).flatten(1),
            F.mse_loss(x, x * 0.5).expand(n, 1), F.mse_loss(x, x.flip(1), reduction='none'), F.mse_loss(a, b, reduction='sum').expand(n, 1),
            (x[:, :2] @ blank) + torch.empty_like(x[:, :1]).fill_(2.0),
        ]
        return torch.cat(parts, 1)


class PadsByName(nn.Module):
    """Convolutions padded to the size of their input, with more on the far side where it does not divide."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv1d(2, 4, 4, padding='same')
        self.b = nn.Conv1d(4, 4, 3, padding='same', dilation=3, groups=2)
        self.c = nn.Conv1d(4, 3, 3, padding='valid')
        self.d = nn.Conv2d(1, 2, (2, 5), padding='same', dilation=(3, 1))
        self.e = nn.Conv3d(1, 2, (1, 2, 3), padding='same')

    def forward(self, x):
        y = self.c(self.b(self.a(x)))
        return torch.cat([y.flatten(1), self.d(x[:, None]).flatten(1), self.e(x[:, None, None]).flatten(1)], 1)


class Windows(nn.Module):
    def forward(self, x):
        return torch.cat([x.unfold(1, 4, 3).flatten(), x.unfold(-1, 3, 3).transpose(1, 2).flatten(), x.unfold(0, 2, 1).sum(-1).flatten()])


class Distances(nn.Module):
    """How far rows lie apart, by differences and by a product of matrices, which PyTorch takes from 26 rows on."""

    def __init__(self):
        super().__init__()
        self.few = nn.Parameter(torch.randn(6, 5))
        self.many = nn.Parameter(torch.randn(40, 5))

    def forward(self, x):
        each = [torch.cdist(x, self.few), torch.cdist(x, self.many), torch.cdist(x, self.few, p=1.0), torch.cdist(x, self.few, p=float('inf')), torch.cdist(x, self.few, p=3.0),
            torch.cdist(x, self.few, compute_mode='use_mm_for_euclid_dist')]
        return torch.cat([*each, torch.cdist(x, self.many).argmin(-1, keepdim=True).to(x.dtype)], -1)


class Tables(nn.Module):
    """What depends on no input: distances in rounded steps of a logarithm, regions written into zeros through views of them, and a part with nothing in it."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Embedding(32, 2)

    def forward(self, x):
        unused = torch.rand([])
        at = torch.arange(40)
        apart = at[None, :] - at[:, None]
        far = 8 + (torch.log(apart.abs().float() / 8) / 2.772588722239781 * 8).to(torch.long)
        steps = torch.where(apart.abs() < 8, apart.abs(), torch.min(far, torch.full_like(far, 15))) + 16 * (apart > 0).to(torch.long)
        ends = torch.tensor([float('inf'), 2.5, 3.5, float('-inf')])
        kept = torch.round(ends)
        regions = torch.zeros(1, 8, 8, 1)
        for i, rows in enumerate((slice(0, -4), slice(-4, -2), slice(-2, None))):
            for j, columns in enumerate((slice(0, -4), slice(-4, None))):
                regions[:, rows, columns, :] = 0.25 * i + 0.125 * j
        nothing = x[..., 40:]
        return torch.cat([(self.bias(steps).permute(2, 0, 1) @ x).flatten(), (regions.view(2, 32).to(x.dtype) @ x[0, :32]).flatten(), torch.cat([x * 2.0, nothing], -1).flatten(), 1.0 / kept.to(x.dtype)])


class Turned(nn.Module):
    """Axes in orders that no single move of four runs reaches."""

    def forward(self, x):
        return torch.cat([x.permute(5, 4, 3, 2, 1, 0).flatten(), x.permute(1, 3, 5, 0, 2, 4).flatten(), x.permute(4, 1, 5, 2, 0, 3).flatten()])


class Frames(nn.Module):
    """Positions and masks as long as the frames a convolution makes, which follow from the length of the sound."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 8, 10, stride=5)
        self.more = nn.Conv1d(8, 8, 3, stride=2)
        self.kind = nn.Parameter(torch.randn(1, 1))

    def forward(self, x):
        y = self.more(torch.tanh(self.conv(x))).transpose(1, 2)
        n = y.shape[1]
        at = torch.arange(n)
        near = (at[None] - at[:, None]).abs() <= 2
        shown = near[None, None].expand(1, -1, n, n) & (torch.ones(1, 1, 1, 1) > 0).expand(1, 1, n, n)
        y = F.scaled_dot_product_attention(y, y, y, attn_mask=shown[:, 0])
        kinds = self.kind.expand(1, n)
        return y + torch.sin(0.3 * torch.arange(2, n + 2).to(x.dtype))[:, None] + kinds[..., None] * 0.5


class OneNumber(nn.Module):
    """An input with no axes."""

    def __init__(self):
        super().__init__()
        self.rates = nn.Parameter(torch.randn(3))
        self.gain = nn.Parameter(torch.tensor(0.7))

    def forward(self, x):
        return torch.cos(self.rates * x) * self.gain + (self.gain * 2.0).expand(3)


write('rounds', Rounds(), 2.5 * torch.randn(2, 3, 9), 2, 2.5 * torch.randn(2, 3, 50), exact=True)
write('judges', Judges(), 1.5 * torch.randn(4, 3), 0, 1.5 * torch.randn(9, 3))
write('shorthands', Shorthands(), torch.randn(3, 4), 0, torch.randn(7, 4))
write('pads_by_name', PadsByName(), torch.randn(2, 2, 11))
write('windows', Windows(), torch.randn(3, 11))
write('distances', Distances(), torch.randn(2, 7, 5), exact=True)
write('turned', Turned(), torch.randn(2, 3, 2, 4, 3, 2))
write('frames', Frames(), torch.randn(1, 1, 100), 2, torch.randn(1, 1, 377))
write('one_number', OneNumber(), torch.tensor(0.6))
write('tables', Tables(), torch.randn(2, 40, 40), exact=True)


class ThroughViews(nn.Module):
    """Writes to parts of a tensor, seen by the tensor and its other parts, and writes to the tensor, seen by parts taken before."""

    def forward(self, x):
        a = x * 2.0
        a[:, 0].div_(4.0)
        b = x + 1.0
        inner = b[:, 1:5]
        other = b[:, 3:]
        inner[:, 1:3].mul_(-3.0)
        c = x * 0.5
        early = c[:, 2:4]
        c.add_(1.0)
        later = early * 1.0
        early.fill_(0.25)
        d = x - 1.0
        d[:, ::2] = x[:, 1:4] * 10.0
        d[:, 5] = 7.0
        e = x * 3.0
        left, middle, right = e.split([1, 2, 3], 1)
        middle.mul_(-1.0)
        right.copy_(x[:, :1])
        f = x * 1.5
        f.unflatten(1, (2, 3)).transpose(1, 2)[:, 1].add_(100.0)
        g = x * 1.0
        g[2:].mul_(5.0)
        g[0] = 9.0
        h = torch.zeros(1, 6).expand(x.shape[0], 6).clone()
        h[:, 1:3] = x[:, :2]
        k = x * 1.0
        row = k.unbind(1)[3]
        same = row.relu_()
        k[:, 2:].zero_()
        return torch.cat([a, b, inner, other, c, early, later, d, e, left, middle, right, f, g, h, k, row[:, None], same[:, None]], 1)


class KnownThroughViews(nn.Module):
    """Values known beforehand written through their views, and then computed ones over them."""

    def forward(self, x):
        grid = torch.stack(torch.meshgrid(torch.arange(4.0), torch.arange(5.0), indexing='ij'), -1)
        grid[..., 0] /= 4.0
        grid[..., 1] /= 5.0
        whole = torch.zeros(6, dtype=torch.int64)
        whole[1:3] = torch.tensor([2.9, -2.9])
        whole[4:].fill_(3)
        kept = torch.zeros(2, 20)
        part = kept[1]
        kept[:, 5:15] = x
        part[:2] = 4.0
        return torch.cat([(grid.flatten(0, 1).t() * 2.0).flatten(), whole.to(x.dtype), kept.flatten(), part])


class MayShare(nn.Module):
    """Whether a reshape shares its memory depends on how PyTorch laid the tensor out."""

    def forward(self, x):
        y = x * 2.0
        y.transpose(0, 1).reshape(-1).relu_()
        return y


class MayShareUnread(nn.Module):
    def forward(self, x):
        y = (x * 2.0).transpose(0, 1).reshape(-1)
        y[1:3].mul_(3.0)
        return y


write('through_views', ThroughViews(), torch.randn(4, 6), 0, torch.randn(9, 6))
write('known_through_views', KnownThroughViews(), torch.randn(2, 10))
write('may_share', MayShare(), torch.randn(3, 4), runs=False)
write('may_share_unread', MayShareUnread(), torch.randn(3, 4))


class Pairs(nn.Module):
    """Places along two and three axes at once, the last of which varies, counted from either end."""

    def forward(self, x):
        n = x.shape[2]
        rows = torch.tensor([1, 0, -1])
        ends = torch.tensor([0, -1, 2])
        at = torch.arange(n)
        return torch.cat([x[rows, :, ends].flatten(), x[:, rows, ends].flatten(), x[rows, rows, ends], x[torch.zeros(1, dtype=torch.int64)[:, None], 1, at[None]].flatten(), x[0, rows[:, None], at].flatten()])


write('pairs', Pairs(), torch.randn(2, 3, 8), 2, torch.randn(2, 3, 21))


class Shades(nn.Module):
    """A plane for a picture of any size in one direction, as models of depth give."""

    def __init__(self, planes):
        super().__init__()
        self.conv = nn.Conv2d(3, planes, 3, padding=1)

    def forward(self, x):
        y = self.conv(x)
        return y[:, 0] if y.shape[1] == 1 else y


write('shade', Shades(1), torch.randn(1, 3, 12, 20))
write('shades', Shades(3), torch.randn(1, 3, 12, 20), 3, torch.randn(1, 3, 12, 30))
