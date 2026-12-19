"""Train a small shared visual classifier with exact partial-program likelihood."""
from time import perf_counter
import torch
from torch import nn
from torch.nn import functional as F
from axiom.learning.glyph import Glyph, validate_images


def outcome_loss(logits, allowed):
    """Negative log mass of every compatible pair. All-true masks carry zero gradient."""
    if logits.ndim != 3 or logits.shape[1:] != (2, 4) or not len(logits):
        raise ValueError("expected two four-way scores per training example")
    if (allowed.shape != (len(logits), 4, 4) or allowed.dtype != torch.bool
            or not bool(allowed.any(dim=(1, 2)).all())):
        raise ValueError("expected nonempty boolean pair masks")
    logp = F.log_softmax(logits, dim=-1)
    joint = logp[:, 0, :, None] + logp[:, 1, None, :]
    score = torch.logsumexp(joint.masked_fill(~allowed, -torch.inf), dim=(1, 2))
    return -torch.where(allowed.all(dim=(1, 2)), 0.0, score).mean()


def fit(examples, seed, config):
    """Only the images and the set of answer-compatible programs reach the optimiser."""
    if config["hidden"] != 16 or not 1 <= config["steps"] <= 1000:
        raise ValueError("unsupported architecture or step count")
    start = perf_counter()
    x = torch.from_numpy(validate_images(examples.images))
    masks = torch.from_numpy(examples.allowed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 4))
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"])
        history = []
        for step in range(config["steps"]):
            optimizer.zero_grad(set_to_none=True)
            loss = outcome_loss(model(x), masks)
            if not torch.isfinite(loss):
                raise ArithmeticError("nonfinite outcome objective")
            if step == 0 or (step + 1) % 20 == 0:
                history.append([step, float(loss.detach())])
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            logits = model(x)
            history.append([config["steps"], float(outcome_loss(logits, masks))])
        decoder = Glyph(*(p.detach().numpy() for p in model.parameters()))
        error = float(abs(decoder(examples.images) - logits.numpy()).max())
        if error > 1e-4:
            raise ArithmeticError("NumPy and PyTorch inference disagree")
    return decoder, {"seconds": perf_counter() - start, "loss_by_completed_steps": history,
                     "max_numpy_torch_error": error, "parameters": decoder.parameters,
                     "training_dense_mac_proxy": 3 * config["steps"] * len(x) * 2 * (64*16 + 16*4)}
