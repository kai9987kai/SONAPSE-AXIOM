"""Bounded CPU training with independently seeded shuffles and atomic checkpoints."""
import os
from pathlib import Path
import shutil
import struct
from time import perf_counter
import numpy as np
import torch
from torch import nn
from axiom.distillation import loss
from axiom.learning import Decoder
from datasets import DIM, MAX_STEPS, WIDTH

FEATURES = DIM + WIDTH + 1
TOKENS = MAX_STEPS + 1
ARCHITECTURES = ("mlp", "gru", "transformer", "representation")
BASELINE_HEADER = struct.Struct("<4sBBB")


class Predictor(nn.Module):
    def __init__(self, architecture, hidden, decoder=None):
        super().__init__()
        self.architecture = architecture
        self.hidden = hidden
        if architecture == "mlp":
            self.network = nn.Sequential(nn.Flatten(), nn.Linear(TOKENS * FEATURES, hidden),
                                         nn.ReLU(), nn.Linear(hidden, 8))
        elif architecture == "gru":
            self.network = nn.GRU(FEATURES, hidden, batch_first=True)
            self.out = nn.Linear(hidden, 8)
        elif architecture == "transformer":
            self.project = nn.Linear(FEATURES, hidden)
            self.position = nn.Parameter(torch.zeros(TOKENS, hidden))
            self.network = nn.TransformerEncoderLayer(hidden, 1, hidden * 2, 0.0, batch_first=True)
            self.out = nn.Linear(hidden, 8)
        elif architecture == "representation":
            if decoder is None:
                raise ValueError("representation baseline requires a frozen decoder")
            for name in ("w1", "b1", "w2", "b2"):
                self.register_buffer(name, torch.from_numpy(getattr(decoder, name)))
            self.network = nn.Sequential(nn.Flatten(), nn.Linear(TOKENS * 8, hidden),
                                         nn.ReLU(), nn.Linear(hidden, 8))
        else:
            raise ValueError("unknown architecture")

    def forward(self, x):
        if self.architecture == "mlp":
            return self.network(x)
        if self.architecture == "gru":
            outputs, _ = self.network(x)
            end = x[:, :, -1].sum(dim=1).long() - 1
            return self.out(outputs[torch.arange(len(x), device=x.device), end])
        if self.architecture == "transformer":
            return self.out(self.network(self.project(x) + self.position,
                                         src_key_padding_mask=x[:, :, -1] == 0)[:, 0])
        scores = (x[..., :DIM] @ self.w1.T + self.b1).relu() @ self.w2.T + self.b2
        return self.network(torch.cat((scores.clamp(-6, 6) / 6, x[..., DIM:]), dim=-1))


def size(model):
    return sum(x.numel() for x in model.parameters())


def predictor(architecture, budget, decoder=None, storage=False):
    candidates = [Predictor(architecture, n, decoder) for n in range(1, 49)]
    def cost(model):
        count = sum(x.numel() for x in model.state_dict().values())
        return BASELINE_HEADER.size + 4 * count if storage else count
    feasible = [m for m in candidates if cost(m) <= budget]
    if not feasible:
        raise ValueError("requested budget cannot hold the smallest model")
    return feasible[-1]


def baseline_bytes(model):
    header = BASELINE_HEADER.pack(b"AXB1", 1, ARCHITECTURES.index(model.architecture), model.hidden)
    return header + b"".join(x.detach().numpy().astype("<f4").tobytes()
                            for x in model.state_dict().values())


def load_baseline(raw):
    if len(raw) < BASELINE_HEADER.size:
        raise ValueError("truncated baseline package")
    magic, version, index, hidden = BASELINE_HEADER.unpack_from(raw)
    if magic != b"AXB1" or version != 1 or index >= len(ARCHITECTURES) or not 1 <= hidden <= 48:
        raise ValueError("invalid baseline package header")
    architecture = ARCHITECTURES[index]
    decoder = Decoder(*(np.zeros(shape, dtype=np.float32) for shape in ((12, 16), (12,), (4, 12), (4,))))
    model = Predictor(architecture, hidden, decoder)
    offset = BASELINE_HEADER.size
    state = {}
    for name, tensor in model.state_dict().items():
        end = offset + tensor.numel() * 4
        if end > len(raw):
            raise ValueError("truncated baseline tensor")
        values = np.frombuffer(raw, "<f4", tensor.numel(), offset).copy().reshape(tuple(tensor.shape))
        if not np.isfinite(values).all():
            raise ValueError("non-finite baseline tensor")
        state[name] = torch.from_numpy(values)
        offset = end
    if offset != len(raw):
        raise ValueError("trailing baseline package contents")
    model.load_state_dict(state)
    return model.eval()


def features(tasks):
    return (torch.from_numpy(np.stack([t.features() for t in tasks])),
            torch.tensor([t.answer for t in tasks]))


def sensors(tasks):
    return (torch.from_numpy(np.concatenate([t.sensor for t in tasks])),
            torch.tensor([op for t in tasks for op in t.symbols]))


def token_network(hidden):
    return nn.Sequential(nn.Linear(DIM, hidden), nn.ReLU(), nn.Linear(hidden, 4))


def train(model, data, epochs, seed, teacher=None, batch_size=64, weight=0.35):
    x, y = data
    shuffle = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    with torch.no_grad():
        guidance = teacher(x) if teacher is not None and weight else None
    history = []
    started = perf_counter()
    model.train()
    for _ in range(epochs):
        total = 0.0
        for index in torch.randperm(len(x), generator=shuffle).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            target = guidance[index] if guidance is not None else None
            objective = loss(model(x[index]), y[index], target, weight)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += float(objective.detach()) * len(index)
        history.append(total / len(x))
    return model.eval(), {"seconds": perf_counter() - started, "samples": len(x) * epochs,
                          "updates": epochs * ((len(x) + batch_size - 1) // batch_size),
                          "train_loss": history, "trainable_parameters": size(model)}


def save_checkpoint(model, path: Path):
    if shutil.disk_usage(path.parent).free < 100_000_000:
        raise OSError("100 MB checkpoint disk floor")
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(model.state_dict(), temp)
    os.replace(temp, path)


def decoder_from(model):
    return Decoder(*(x.detach().numpy().copy() for x in model.parameters()))
