"""Decoder architectures.

Every model:
  - takes a syndrome grid x of shape (batch, steps, checks) with 0/1 entries
    (steps = rounds + 1: the extra step is the final data-qubit measurement)
  - returns one logit per sample (> 0 means "logical flipped")
  - is built as Model(coords=..., num_steps=..., **hparams)
      coords: list of (x, y) lattice positions, one per check (neighbouring checks are 1 apart)
    and may ignore whichever of these it doesn't need.
  - pools with a plain mean before the readout, so the readout is the same for every model

To add a model: write the class, put @register above it, then train it with
    python train.py --model YourModel --args dim=128 layers=2

All transformers use the same Block, so differences between them come from *which tokens attend to which*,
not from implementation details.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MODELS = {}


def register(cls):
    MODELS[cls.__name__] = cls
    return cls


# ---------- shared pieces ----------

class Block(nn.Module):
    """One transformer layer, same design as nn.TransformerEncoderLayer (post-norm, ReLU MLP of width 2*dim),
    but attention takes an optional `attn` argument passed straight to scaled_dot_product_attention:
      bool  (L, L):          True = allowed to attend (sparse masks)
      float (heads, L, L):   added to the attention scores (learned biases)"""

    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0, f"dim={dim} must be divisible by heads={heads}"
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, x, attn=None):  # x: (batch, tokens, dim)
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn)  # (B, heads, L, D/heads)
        x = self.norm1(x + self.proj(a.transpose(1, 2).reshape(B, L, D)))
        return self.norm2(x + self.mlp(x))


def readout(dim):
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))


def token_positions(coords, num_steps):
    """(x, y, t) of every token when the (steps, checks) grid is flattened step-major. Shape (steps*checks, 3)."""
    xy = torch.tensor(coords, dtype=torch.float32)  # (checks, 2)
    t = torch.arange(num_steps, dtype=torch.float32)
    return torch.cat([xy.repeat(num_steps, 1), t.repeat_interleave(len(coords))[:, None]], dim=1)


class SpacetimeEmbed(nn.Module):
    """Token = embedding of (fired?) + which check + which step. Returns (batch, steps*checks, dim)."""

    def __init__(self, num_checks, num_steps, dim):
        super().__init__()
        self.bit = nn.Embedding(2, dim)
        self.check = nn.Embedding(num_checks, dim)
        self.step = nn.Embedding(num_steps, dim)

    def forward(self, x):
        _, steps, checks = x.shape
        pos = self.step.weight[:steps, None] + self.check.weight[None, :checks]  # (steps, checks, dim)
        return (self.bit(x) + pos).flatten(1, 2)


# ---------- baselines without attention ----------

@register
class MLP(nn.Module):
    """Flatten the whole syndrome and use a plain MLP. No notion of space or time at all."""

    def __init__(self, coords, num_steps, hidden=256, layers=3):
        super().__init__()
        sizes = [num_steps * len(coords)] + [hidden] * layers
        mods = []
        for a, b in zip(sizes, sizes[1:]):
            mods += [nn.Linear(a, b), nn.ReLU()]
        self.net = nn.Sequential(*mods, nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x.float().flatten(1)).squeeze(-1)


@register
class CNN3D(nn.Module):
    """Place the checks on their (x, y) lattice and run 3D convolutions over (t, x, y).
    Purely local (each layer sees a 3x3x3 neighbourhood) and translation invariant.
    A second input channel marks which lattice cells actually hold a check."""

    def __init__(self, coords, num_steps, dim=32, layers=4):
        super().__init__()
        xs, ys = zip(*coords)
        self.H, self.W = max(xs) + 1, max(ys) + 1
        self.register_buffer("cell", torch.tensor([x * self.W + y for x, y in coords]))  # check -> flat cell index
        is_check = torch.zeros(self.H * self.W)
        is_check[self.cell] = 1
        self.register_buffer("is_check", is_check.view(self.H, self.W))
        convs, ch = [], 2
        for _ in range(layers):
            convs += [nn.Conv3d(ch, dim, kernel_size=3, padding=1), nn.ReLU()]
            ch = dim
        self.convs = nn.Sequential(*convs)
        self.readout = readout(dim)

    def forward(self, x):  # (B, T, C)
        B, T, _ = x.shape
        lattice = torch.zeros(B, T, self.H * self.W, device=x.device)
        lattice[:, :, self.cell] = x.float()
        lattice = lattice.view(B, 1, T, self.H, self.W)
        inp = torch.cat([lattice, self.is_check.expand(B, 1, T, self.H, self.W)], dim=1)
        return self.readout(self.convs(inp).mean(dim=(2, 3, 4))).squeeze(-1)


# ---------- attention variants ----------

@register
class RecurrentTransformer(nn.Module):
    """One memory vector per check. Each round: add that round's syndrome, then run `layers` transformer layers
    so checks attend to each other (space only). The same weights are reused every round."""

    def __init__(self, coords, num_steps, dim=64, layers=1, heads=4):
        super().__init__()
        self.dim = dim
        self.bit_embed = nn.Embedding(2, dim)  # fired / not fired
        self.pos_embed = nn.Embedding(len(coords), dim)  # which check qubit
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.readout = readout(dim)

    def forward(self, x):  # x: (batch, steps, checks)
        batch, steps, checks = x.shape
        state = torch.zeros(batch, checks, self.dim, device=x.device)  # one memory vector per check
        for t in range(steps):  # the "recurrent" part
            state = state + self.bit_embed(x[:, t]) + self.pos_embed.weight  # add this round's info
            for block in self.blocks:
                state = block(state)  # checks attend to each other
        return self.readout(state.mean(dim=1)).squeeze(-1)


@register
class FullTransformer(nn.Module):
    """Every detector (check, step) is a token and all tokens attend to all others: space and time together.
    Sequence length = steps * checks, e.g. 6 * 24 = 144 at d=5."""

    def __init__(self, coords, num_steps, dim=64, layers=2, heads=4):
        super().__init__()
        self.embed = SpacetimeEmbed(len(coords), num_steps, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.readout = readout(dim)

    def attn(self, layer):  # subclasses override this to change the attention pattern
        return None

    def forward(self, x):
        h = self.embed(x)
        for i, block in enumerate(self.blocks):
            h = block(h, self.attn(i))
        return self.readout(h.mean(dim=1)).squeeze(-1)


@register
class LocalTransformer(FullTransformer):
    """Sparse attention: a token only attends to tokens within `radius` on the lattice AND within `time_window`
    steps. Information can still travel further by hopping across layers (reach grows ~radius per layer).
    radius=1 -> 4 nearest checks, radius=1.5 -> also diagonal ones.
    NOTE: implemented as a mask on dense attention, so it tests *accuracy* of locality, not speed."""

    def __init__(self, coords, num_steps, dim=64, layers=2, heads=4, radius=1.5, time_window=1):
        super().__init__(coords, num_steps, dim, layers, heads)
        pos = token_positions(coords, num_steps)
        space = torch.cdist(pos[:, :2], pos[:, :2])
        time = (pos[:, None, 2] - pos[None, :, 2]).abs()
        self.register_buffer("mask", (space <= radius) & (time <= time_window))  # True = may attend

    def attn(self, layer):
        return self.mask


@register
class BiasedTransformer(FullTransformer):
    """Full attention plus a learned score for every relative offset (dx, dy, dt) between two tokens, separately
    per head and per layer. Starts at zero (= plain full attention), so the model can *learn* soft locality
    (or any other spatial pattern) instead of having it imposed like LocalTransformer."""

    def __init__(self, coords, num_steps, dim=64, layers=2, heads=4):
        super().__init__(coords, num_steps, dim, layers, heads)
        pos = token_positions(coords, num_steps)
        offsets = (pos[:, None] - pos[None, :]).view(-1, 3)
        _, offset_id = torch.unique(offsets, dim=0, return_inverse=True)
        num_offsets = int(offset_id.max()) + 1
        self.register_buffer("offset_id", offset_id.view(len(pos), len(pos)))
        self.bias = nn.ModuleList(nn.Embedding(num_offsets, heads) for _ in range(layers))
        for b in self.bias:
            nn.init.zeros_(b.weight)

    def attn(self, layer):
        return self.bias[layer](self.offset_id).permute(2, 0, 1)  # (heads, L, L)


@register
class FactorizedTransformer(nn.Module):
    """Axial attention: each layer = attention across checks within one step (space), then attention across steps
    for each check (time). Cheaper than full attention (C^2*T + T^2*C instead of (C*T)^2) but two hops are needed to
    connect a detector to a different check at a different time.
    Each layer has two Blocks, so it has ~2x the parameters of one FullTransformer layer."""

    def __init__(self, coords, num_steps, dim=64, layers=1, heads=4):
        super().__init__()
        self.embed = SpacetimeEmbed(len(coords), num_steps, dim)
        self.space = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.time = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.readout = readout(dim)

    def forward(self, x):
        B, T, C = x.shape
        h = self.embed(x).view(B, T, C, -1)
        D = h.shape[-1]
        for space, time in zip(self.space, self.time):
            h = space(h.reshape(B * T, C, D)).view(B, T, C, D)  # checks attend within a step
            h = time(h.transpose(1, 2).reshape(B * C, T, D)).view(B, C, T, D).transpose(1, 2)  # steps attend per check
        return self.readout(h.mean(dim=(1, 2))).squeeze(-1)


# ---------- build / save / load ----------

def build(name, coords, num_steps, **hparams):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Available: {', '.join(MODELS)}")
    return MODELS[name](coords=coords, num_steps=num_steps, **hparams)


def save(path, model, hparams, **config):
    """Save weights plus everything needed to rebuild the model (hparams) and its circuit (config)."""
    torch.save({"model": type(model).__name__, "hparams": hparams, "config": config, "state_dict": model.state_dict()}, path)


def load(path, device):
    """Rebuild a saved model. Returns (model, config)."""
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    model = build(ckpt["model"], cfg["coords"], cfg["num_steps"], **ckpt["hparams"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg
