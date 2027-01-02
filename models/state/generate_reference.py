"""Models that keep something from one run to the next, and what PyTorch gives for them run after run.

    python tests/models/state/generate_reference.py

Needs torch and transformers. Each NAME.pt2 comes with NAME.txt, the shape of every tensor of every run, and NAME.ref,
their values as float32. The runs of a file follow one another, so each goes on from the one before.
"""
import pathlib
import tempfile
import zipfile

import torch
import transformers as T
from torch import nn
from transformers.integrations.executorch import TorchExportableModuleWithStaticCache

HERE = pathlib.Path(__file__).parent
ANY = torch.export.Dim.AUTO


def llama():
    torch.manual_seed(5)
    config = T.LlamaConfig(
        vocab_size=60,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        attn_implementation="sdpa",
    )
    return T.LlamaForCausalLM(config).eval()


class Growing(nn.Module):
    """The cache goes in and comes back longer, as plain tensors."""

    def __init__(self):
        super().__init__()
        self.model = llama()

    def forward(self, tokens, *past):
        cache = T.DynamicCache([(past[i], past[i + 1]) for i in range(0, len(past), 2)])
        out = self.model(input_ids=tokens, past_key_values=cache, use_cache=True)
        return (out.logits, *[kept for layer in out.past_key_values.layers for kept in (layer.keys, layer.values)])


class Attention(nn.Module):
    """One layer of attention over everything heard so far, written plainly."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(7)
        self.project = nn.Linear(16, 48)
        self.out = nn.Linear(16, 6)

    def forward(self, x, keys, values):
        q, k, v = [part.reshape(1, -1, 2, 8).transpose(1, 2) for part in self.project(x).chunk(3, -1)]
        keys = torch.cat([keys, k], 2)
        values = torch.cat([values, v], 2)
        mixed = nn.functional.scaled_dot_product_attention(q, keys, values)
        return self.out(mixed.transpose(1, 2).reshape(1, -1, 16)), keys, values


class Buffers(nn.Module):
    """Buffers written whole, in part, through a view, and from each other, and read before and after."""

    def __init__(self):
        super().__init__()
        self.register_buffer("count", torch.zeros(1, dtype=torch.long))
        self.register_buffer("mean", torch.arange(8.0).reshape(2, 4) / 7)
        self.register_buffer("ring", torch.zeros(6, 4))
        self.register_buffer("left", torch.full((4,), 2.0))
        self.register_buffer("right", torch.arange(4.0))

    def forward(self, x, at):
        before = self.ring.sum(0)
        self.count.add_(1)
        self.mean.mul_(0.75).add_(x * 0.25)
        self.ring.index_copy_(0, at, x[:1])
        self.ring[:, 1:3].mul_(0.5)
        old = self.left.clone()
        self.left.copy_(self.right + x[1])
        self.right.copy_(old)
        return self.mean * self.count, self.ring * 1.0, self.left - self.right, before


class Ring(nn.Module):
    """A buffer written in place at one place, which is all a run changes."""

    def __init__(self):
        super().__init__()
        self.register_buffer("kept", torch.zeros(1, 5, 4))

    def forward(self, x, at):
        self.kept.index_copy_(1, at, x)
        return self.kept * 2.0


def pack(program, path):
    with tempfile.NamedTemporaryFile(suffix=".pt2") as plain:
        torch.export.save(program, plain.name)
        with zipfile.ZipFile(plain.name) as whole, zipfile.ZipFile(path, "w") as small:
            root = whole.namelist()[0].split("/")[0]
            for entry in whole.infolist():
                if "/sample_inputs/" not in entry.filename:
                    name = path.stem + entry.filename.removeprefix(root)
                    small.writestr(zipfile.ZipInfo(name), whole.read(entry), zipfile.ZIP_DEFLATED, 9)


def write(name, program, model, runs, carried=()):
    """carried[i] is the output that the input behind the given ones is next time."""
    pack(program, HERE / f"{name}.pt2")
    with open(HERE / f"{name}.txt", "w") as shapes, open(HERE / f"{name}.ref", "wb") as values, torch.no_grad():
        state = None
        for run in runs:
            given = run if state is None else (*run[: len(run) - len(carried)], *state)
            out = model(*given)
            out = out if isinstance(out, tuple) else (out,)
            state = [out[i].clone() for i in carried] or None
            shapes.write("run\n")
            for kind, tensors in (("in", given[: len(given) - len(carried)]), ("out", out)):
                for tensor in tensors:
                    shapes.write(" ".join([kind, *map(str, tensor.shape)]) + "\n")
                    values.write(tensor.detach().float().contiguous().numpy().tobytes())
    print(name, len(runs), "runs")


def pieces(total, first):
    """A prompt and then one at a time: the places of each run."""
    return [torch.arange(0, first)] + [torch.arange(i, i + 1) for i in range(first, total)]


torch.manual_seed(3)
tokens = torch.randint(0, 60, (1, 12))



def fixed_cache():
    model = llama()
    model.generation_config = T.GenerationConfig(use_cache=True, cache_implementation="static", max_length=16)
    return TorchExportableModuleWithStaticCache(model, batch_size=1, max_cache_len=16, device=torch.device("cpu"))


fixed = fixed_cache()
program = torch.export.export(
    fixed,
    (),
    dict(input_ids=tokens[:, :3], cache_position=torch.arange(3)),
    dynamic_shapes=dict(input_ids={1: ANY}, cache_position={0: ANY}),
    strict=False,
)
fixed = fixed_cache()
write("fixed_cache", program, lambda t, p: fixed(input_ids=t, cache_position=p), [(tokens[:, at], at) for at in pieces(12, 5)])

growing = Growing()
example = [torch.randn(1, 2, 5, 8) for _ in range(4)]
with torch.no_grad():
    program = torch.export.export(growing, (tokens[:, :3], *example), dynamic_shapes=({1: ANY}, tuple({2: ANY} for _ in example)), strict=False)
nothing = [torch.zeros(1, 2, 0, 8) for _ in range(4)]
write("growing_cache", program, growing, [(tokens[:, at], *nothing) for at in pieces(12, 5)], (1, 2, 3, 4))

attention = Attention()
heard = torch.randn(1, 9, 16)
past = (torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8))
program = torch.export.export(attention, (heard[:, :3], *past), dynamic_shapes=({1: ANY}, {2: ANY}, {2: ANY}))
empty = (torch.zeros(1, 2, 0, 8), torch.zeros(1, 2, 0, 8))
write("growing_attention", program, attention, [(heard[:, at], *empty) for at in pieces(9, 4)], (1, 2))

steps = [(torch.randn(2, 4), torch.tensor([i % 6])) for i in (2, 5, 0, 2)]
program = torch.export.export(Buffers(), steps[0])
write("buffers", program, Buffers(), steps)
write("buffers_lowered", program.run_decompositions(), Buffers(), steps)

spots = [(torch.randn(1, 1, 4), torch.tensor([i])) for i in (1, 4, 1)]
write("ring", torch.export.export(Ring(), spots[0]), Ring(), spots)
