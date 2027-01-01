"""Exports Track-On2 as three PyTorch programs that read_exported_model takes.

Around the reading of generate_reference.py beside this file:

- features.pt2: an image [1, 3, 384, 512] to its five feature planes.
- join.pt2: the merged plane and any number of points [points, 2], normalised, to what each looks like [points, 256].
- track.pt2: the five planes, what the points looked like, which slots of their memory to hide
  [points, 72] and the memory [points, 72, 256], to their places [points, 2], how likely each is
  visible [points], and what it looks like now [points, 256].

The caller keeps the memory: after a frame the oldest slot goes and the last result comes in, with its slot no longer hidden.

Usage, from the project root:
    python3 tests/models/trackon2/export_model.py data/tensors/trackon2_dinov2 data/tensors/dinov2_vits14 out_directory
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from generate_reference import Reading, read_safetensors

WEIGHTS = []


class Held:
    def __init__(self, owner, prefix, tensors):
        self.owner, self.prefix, self.names = owner, prefix, set(tensors)
        for k, v in tensors.items():
            owner.register_buffer(prefix + k.replace('.', '/'), v)

    def __getitem__(self, k):
        return getattr(self.owner, self.prefix + k.replace('.', '/'))

    def get(self, k):
        return self[k] if k in self.names else None


class Part(nn.Module, Reading):
    def __init__(self, keep, trunk_too=False):
        nn.Module.__init__(self)
        full = Reading(*WEIGHTS)
        self.w = Held(self, 'w/', {k: v for k, v in WEIGHTS[0].items() if v.dtype.is_floating_point and keep(k)})
        if trunk_too:
            self.d = Held(self, 'd/', WEIGHTS[1])
        self.register_buffer('time', full.time.clone())


class Features(Part):
    def __init__(self):
        super().__init__(lambda k: k.startswith(('backbone', 'fpn')), True)

    def forward(self, image):
        return tuple(self.features(image))


class Join(nn.Module):
    def forward(self, plane, points):
        return F.grid_sample(plane, points[None, :, None] * 2 - 1, mode='bilinear', padding_mode='border', align_corners=False)[0, :, :, 0].transpose(
            0, 1
        )


class Track(Part):
    def __init__(self):
        super().__init__(lambda k: not k.startswith(('backbone', 'fpn')))

    def forward(self, f4, f8, f16, f32, merged, starts, hidden, memory):
        return self.track([f4, f8, f16, f32, merged], starts, hidden, memory)


def main(tracker_dir, trunk_dir, out_dir):
    WEIGHTS.append(torch.load(Path(tracker_dir) / 'trackon2_dinov2_checkpoint.pt', map_location='cpu', weights_only=True))
    WEIGHTS.append(read_safetensors(Path(trunk_dir) / 'dinov2_vits14.safetensors'))
    any_count = {0: torch.export.Dim.AUTO}
    points = 6

    def save(name, model, example, lengths):
        torch.export.save(torch.export.export(model.eval(), example, dynamic_shapes=lengths), str(Path(out_dir) / f'{name}.pt2'))

    planes = [torch.randn(1, 256, 384 // stride, 512 // stride) for stride in (4, 8, 16, 32, 4)]
    save('features', Features(), (torch.randn(1, 3, 384, 512),), None)
    save('join', Join(), (planes[4], torch.rand(points, 2)), (None, any_count))
    save(
        'track',
        Track(),
        (*planes, torch.randn(points, 256), torch.zeros(points, 72, dtype=torch.bool), torch.randn(points, 72, 256)),
        (None,) * 5 + (any_count,) * 3,
    )


if __name__ == '__main__':
    main(*sys.argv[1:4])
