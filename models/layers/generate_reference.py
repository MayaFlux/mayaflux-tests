"""What the layers inside two models give, as PyTorch's forward hooks see it.

    python tests/models/layers/generate_reference.py

Needs torch and transformers. NAME.txt has the shape of the input, and then a line for each tensor a layer gives:
the layer's name, its class, which run of it that is, and the shape. NAME.ref has their values as float32.
"""
import pathlib
import tempfile
import zipfile

import torch
import transformers as T
from torch import nn

HERE = pathlib.Path(__file__).parent


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.wide = nn.Linear(8, 16)
        self.act = nn.ReLU()
        self.back = nn.Linear(16, 8)

    def forward(self, x):
        return x + self.back(self.act(self.wide(x)))


class Mixed(nn.Module):
    """Layers that are joined when nobody asks, one that runs twice, one that gives two tensors, and writes behind a layer."""

    def __init__(self):
        super().__init__()
        self.front = nn.Sequential(nn.Conv1d(2, 8, 3, padding=1), nn.BatchNorm1d(8), nn.GELU())
        self.block = Block()
        self.memory = nn.GRU(8, 8, batch_first=True)
        self.scale = nn.Parameter(torch.rand(8) + 0.5)
        self.out = nn.Linear(8, 3)

    def forward(self, x):
        x = self.front(x).transpose(1, 2)
        once = self.block(x)
        kept = once * 1.0
        once.mul_(2.0)
        twice = self.block(once * self.scale)
        heard, last = self.memory(twice)
        return self.out(heard + last.transpose(0, 1)) + kept.mean()


class Words(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = T.LlamaForCausalLM(
            T.LlamaConfig(
                vocab_size=60,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=64,
                attn_implementation="sdpa",
            )
        )

    def forward(self, tokens):
        return self.model(tokens, use_cache=False).logits


def pack(program, path):
    with tempfile.NamedTemporaryFile(suffix=".pt2") as plain:
        torch.export.save(program, plain.name)
        with zipfile.ZipFile(plain.name) as whole, zipfile.ZipFile(path, "w") as small:
            root = whole.namelist()[0].split("/")[0]
            for entry in whole.infolist():
                if "/sample_inputs/" not in entry.filename:
                    name = path.stem + entry.filename.removeprefix(root)
                    small.writestr(zipfile.ZipInfo(name), whole.read(entry), zipfile.ZIP_DEFLATED, 9)


def write(name, model, example, given, free):
    model = model.eval()
    seen, runs = [], {}

    def note(path, kind):
        def hook(module, inputs, output):
            call = runs[path] = runs.get(path, -1) + 1
            tensors = output if isinstance(output, tuple) else tuple(output.values()) if isinstance(output, dict) else (output,)
            seen.extend((path, kind, call, t.detach().float().clone()) for t in tensors if isinstance(t, torch.Tensor))

        return hook

    with torch.no_grad():
        pack(torch.export.export(model, (example,), dynamic_shapes=free), HERE / f"{name}.pt2")
        hooks = [m.register_forward_hook(note(p, type(m).__name__)) for p, m in model.named_modules() if p]
        model(given)
        for hook in hooks:
            hook.remove()
    with open(HERE / f"{name}.txt", "w") as shapes, open(HERE / f"{name}.ref", "wb") as values:
        shapes.write(" ".join(["in", "-", "0", *map(str, given.shape)]) + "\n")
        values.write(given.float().contiguous().numpy().tobytes())
        for path, kind, call, tensor in seen:
            shapes.write(" ".join([path, kind, str(call), *map(str, tensor.shape)]) + "\n")
            values.write(tensor.contiguous().numpy().tobytes())
    print(name, len(seen), "tensors of", len(runs), "layers")


torch.manual_seed(13)
write("mixed", Mixed(), torch.randn(1, 2, 12), torch.randn(1, 2, 12), None)
write("words", Words(), torch.randint(0, 60, (1, 7)), torch.randint(0, 60, (1, 11)), ({1: torch.export.Dim.AUTO},))
