"""Models over streams that are not one channel of sound, and what PyTorch gives for the whole of each signal.

    python tests/models/streams/generate_reference.py

Needs torch. Each NAME.pt2 comes with NAME.txt, the shape of every tensor of a run, and NAME.ref, their values as
float32. Given in parts, a stream has to give the same.
"""
import pathlib
import tempfile
import zipfile

import torch
from torch import nn

HERE = pathlib.Path(__file__).parent
ANY = torch.export.Dim.AUTO


class Sensors(nn.Module):
    """Six sensors side by side: a convolution over their values and a recurrent layer over what it gives."""

    def __init__(self):
        super().__init__()
        self.near = nn.Conv1d(6, 8, 5, stride=2)
        self.far = nn.GRU(8, 12, batch_first=True)
        self.out = nn.Linear(12, 3)

    def forward(self, x):
        heard, _ = self.far(torch.tanh(self.near(x)).transpose(1, 2))
        return self.out(heard)


class Smooth(nn.Module):
    """Sensors whose layers pad, so that a result near the edge of a part needs what lies past it."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(4, 8, 3, padding=1), nn.ReLU(), nn.Conv1d(8, 2, 5, padding=2))

    def forward(self, x):
        return self.layers(x)


class HearsAndSees(nn.Module):
    """Sound and pictures into one answer for each picture, from the sound that goes with it and two pictures."""

    def __init__(self):
        super().__init__()
        self.sound = nn.Conv1d(1, 4, 12, stride=8)
        self.sight = nn.Conv3d(3, 4, (2, 8, 6))

    def forward(self, sound, pictures):
        seen = self.sight(pictures).flatten(2)
        heard = self.sound(sound)[:, :, : seen.shape[2]]
        return torch.tanh(heard + seen).transpose(1, 2)


def pack(program, path):
    with tempfile.NamedTemporaryFile(suffix=".pt2") as plain:
        torch.export.save(program, plain.name)
        with zipfile.ZipFile(plain.name) as whole, zipfile.ZipFile(path, "w") as small:
            root = whole.namelist()[0].split("/")[0]
            for entry in whole.infolist():
                if "/sample_inputs/" not in entry.filename:
                    name = path.stem + entry.filename.removeprefix(root)
                    small.writestr(zipfile.ZipInfo(name), whole.read(entry), zipfile.ZIP_DEFLATED, 9)


def write(name, model, example, free, given):
    model = model.eval()
    with torch.no_grad():
        pack(torch.export.export(model, example, dynamic_shapes=free), HERE / f"{name}.pt2")
        out = model(*given)
    with open(HERE / f"{name}.txt", "w") as shapes, open(HERE / f"{name}.ref", "wb") as values:
        for kind, tensors in (("in", given), ("out", (out,))):
            for tensor in tensors:
                shapes.write(" ".join([kind, *map(str, tensor.shape)]) + "\n")
                values.write(tensor.float().contiguous().numpy().tobytes())
    print(name, [tuple(g.shape) for g in given], "->", tuple(out.shape))


torch.manual_seed(11)
write("sensors", Sensors(), (torch.randn(1, 6, 21),), ({2: ANY},), (torch.randn(1, 6, 5 + 2 * 59),))
write("smooth", Smooth(), (torch.randn(1, 4, 21),), ({2: ANY},), (torch.randn(1, 4, 90),))
write(
    "hears_and_sees",
    HearsAndSees(),
    (torch.randn(1, 1, 12 + 8 * 4), torch.randn(1, 3, 6, 8, 6)),
    ({2: ANY}, {2: ANY}),
    (torch.randn(1, 1, 12 + 8 * 24), torch.randn(1, 3, 26, 8, 6)),
)
