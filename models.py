"""Decoder architectures.

Every model:
  - takes a syndrome grid x of shape (batch, steps, checks) with 0/1 entries
    (steps = rounds + 1: the extra step is the final data-qubit measurement)
  - returns one logit per sample (> 0 means "logical flipped")
  - is built as Model(num_checks=..., num_steps=..., **hparams), so it may ignore num_steps if it doesn't need it

To add a model: write the class, put @register above it, then train it with
    python train.py --model YourModel --args dim=128 layers=2
"""
import torch
import torch.nn as nn

MODELS = {}


def register(cls):
    MODELS[cls.__name__] = cls
    return cls


def transformer_stack(dim, layers, heads):
    """`layers` standard transformer encoder layers (self-attention + MLP)."""
    layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=2 * dim, dropout=0.0, batch_first=True)
    return nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)


def readout(dim):
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))


@register
class RecurrentTransformer(nn.Module):
    """One memory vector per check. Each round: add that round's syndrome, then run `layers` transformer layers
    so checks can attend to each other. The same weights are reused every round."""

    def __init__(self, num_checks, num_steps, dim=64, layers=1, heads=4):
        super().__init__()
        self.dim = dim
        self.bit_embed = nn.Embedding(2, dim)  # fired / not fired
        self.pos_embed = nn.Embedding(num_checks, dim)  # which check qubit
        self.transformer = transformer_stack(dim, layers, heads)
        self.readout = readout(dim)

    def forward(self, x):  # x: (batch, steps, checks)
        batch, steps, checks = x.shape
        pos = self.pos_embed(torch.arange(checks, device=x.device))  # (checks, dim)
        state = torch.zeros(batch, checks, self.dim, device=x.device)  # one memory vector per check

        for t in range(steps):  # the "recurrent" part
            state = state + self.bit_embed(x[:, t]) + pos  # add this round's info
            state = self.transformer(state)  # checks attend to each other

        return self.readout(state.mean(dim=1)).squeeze(-1)  # one logit per sample


@register
class FullTransformer(nn.Module):
    """Not recurrent: every detector (check, step) is a token, and all of them attend to each other at once
    (space and time together). Sequence length = steps * checks, e.g. 6 * 24 = 144 at d=5."""

    def __init__(self, num_checks, num_steps, dim=64, layers=2, heads=4):
        super().__init__()
        self.bit_embed = nn.Embedding(2, dim)
        self.check_embed = nn.Embedding(num_checks, dim)  # where
        self.step_embed = nn.Embedding(num_steps, dim)  # when
        self.transformer = transformer_stack(dim, layers, heads)
        self.readout = readout(dim)

    def forward(self, x):  # x: (batch, steps, checks)
        batch, steps, checks = x.shape
        pos = self.step_embed(torch.arange(steps, device=x.device))[:, None] + self.check_embed(
            torch.arange(checks, device=x.device)
        )[None]  # (steps, checks, dim)
        tokens = (self.bit_embed(x) + pos).flatten(1, 2)  # (batch, steps * checks, dim)
        return self.readout(self.transformer(tokens).mean(dim=1)).squeeze(-1)


def build(name, num_checks, num_steps, **hparams):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Available: {', '.join(MODELS)}")
    return MODELS[name](num_checks=num_checks, num_steps=num_steps, **hparams)


def save(path, model, hparams, **config):
    """Save weights plus everything needed to rebuild the model (hparams) and its circuit (config)."""
    torch.save({"model": type(model).__name__, "hparams": hparams, "config": config, "state_dict": model.state_dict()}, path)


def load(path, device):
    """Rebuild a saved model. Returns (model, config)."""
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    model = build(ckpt["model"], cfg["num_checks"], cfg["num_steps"], **ckpt["hparams"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg
