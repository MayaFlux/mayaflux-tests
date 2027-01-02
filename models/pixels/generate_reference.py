"""Regenerates the picture and what PyTorch reads from it, for PixelExchange.

picture.u8 is 120 by 60 pixels of RGB, and each NAME.f32 the planes PyTorch's antialiased
resizing gives of it. A fit that crops or leaves margins is the whole picture resized, and
then cut or laid on black.

Usage, from the project root, with torch 2.16:
    python3 tests/models/pixels/generate_reference.py
"""

from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).parent
torch.manual_seed(3)

y, x = torch.meshgrid(torch.linspace(0, 1, 60), torch.linspace(0, 1, 120), indexing="ij")
smooth = torch.stack([0.5 + 0.4 * torch.sin(7 * x + 3 * y), x * y, (1 - x) * 0.8])
edges = ((x * 20).floor() % 2 == 0).float() * ((y - 0.5).abs() < 0.2).float()
picture = ((smooth * 0.7 + 0.2 * edges + 0.1 * torch.rand(3, 60, 120)).clamp(0, 1) * 255).round()
picture.permute(1, 2, 0).to(torch.uint8).numpy().tofile(HERE / "picture.u8")
planes = (picture.double() / 255)[None]


def resized(height, width, mode="bilinear"):
    return F.interpolate(planes, size=(height, width), mode=mode, antialias=True, align_corners=False)[0]


def write(name, values):
    values.contiguous().numpy().astype("<f4").tofile(HERE / f"{name}.f32")


write("smaller", resized(23, 37))
write("larger", resized(100, 170))
write("cubic", resized(23, 37, "bicubic"))
write("cubic_larger", resized(100, 170, "bicubic"))
write("cover", resized(20, 40)[:, :, 10:30])
contained = torch.zeros(3, 40, 40, dtype=torch.double)
contained[:, 10:30] = resized(20, 40)
write("contain", contained)
