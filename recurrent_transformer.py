import numpy as np
import pymatching
import torch
import torch.nn as nn

from generate_data import make_circuit, sample, to_grid

# settings
DISTANCE = 5
ROUNDS = 5
NOISE = 0.01
TRAIN_SAMPLES = 1_000_000
TEST_SAMPLES = 50_000
EPOCHS = 30
DIM = 64  # size of each check qubit's memory vector
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# generate data
circuit = make_circuit(DISTANCE, ROUNDS, NOISE)
def make_data(n):
    """Sample n syndromes. Returns flat bits (for PyMatching) and (rounds, checks) grid (for the model)."""
    flat, labels = sample(circuit, n)
    grid = to_grid(circuit, flat)
    grid = torch.from_numpy(grid).to(DEVICE)
    labels = torch.from_numpy(labels.astype(np.float32)).to(DEVICE)
    return flat, grid, labels


# model
class RecurrentTransformer(nn.Module):
    def __init__(self, num_checks, dim):
        super().__init__()
        self.dim = dim
        self.bit_embed = nn.Embedding(2, dim)  # fired / not fired
        self.pos_embed = nn.Embedding(num_checks, dim)  # which check qubit
        self.transformer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=2 * dim, dropout=0.0, batch_first=True
        )
        self.readout = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, x):  # x: (batch, rounds, checks)
        batch, rounds, checks = x.shape
        pos = self.pos_embed(torch.arange(checks, device=x.device))  # (checks, dim)
        state = torch.zeros(batch, checks, self.dim, device=x.device)  # one memory vector per check

        for t in range(rounds):  # the "recurrent" part
            state = state + self.bit_embed(x[:, t]) + pos  # add this round's info
            state = self.transformer(state)  # checks attend to each other

        return self.readout(state.mean(dim=1)).squeeze(-1)  # one logit per sample


# train
torch.manual_seed(0)
_, train_x, train_y = make_data(TRAIN_SAMPLES)
model = RecurrentTransformer(num_checks=train_x.shape[2], dim=DIM).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()

print(f"device={DEVICE}, d={DISTANCE}, rounds={ROUNDS}, p={NOISE}, input shape per sample = {tuple(train_x.shape[1:])}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

for epoch in range(EPOCHS):
    order = torch.randperm(TRAIN_SAMPLES, device=DEVICE)
    total = 0.0
    for i in range(0, TRAIN_SAMPLES, 512):
        idx = order[i : i + 512]
        loss = loss_fn(model(train_x[idx]), train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(idx)
    print(f"epoch {epoch + 1}: loss = {total / TRAIN_SAMPLES:.4f}")


# compare with PyMatching MWPM
test_flat, test_x, test_y = make_data(TEST_SAMPLES)

with torch.no_grad():
    nn_pred = (model(test_x) > 0).cpu().numpy()  # back to CPU for numpy

matcher = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
pm_pred = matcher.decode_batch(test_flat)[:, 0]

truth = test_y.cpu().numpy().astype(bool)
print()
print(f"Raw flip rate (no decoder): {truth.mean():.4f}")
print(f"PyMatching error rate:      {(pm_pred != truth).mean():.4f}")
print(f"Transformer error rate:     {(nn_pred != truth).mean():.4f}")


"""
results:
d=3, rounds=3, p=0.01, input shape per sample = (4, 8)
Model parameters: 9953
epoch 1: loss = 0.1475
epoch 2: loss = 0.0708
epoch 3: loss = 0.0658
epoch 4: loss = 0.0628
epoch 5: loss = 0.0603
epoch 6: loss = 0.0588
epoch 7: loss = 0.0578
epoch 8: loss = 0.0566
epoch 9: loss = 0.0559
epoch 10: loss = 0.0550

Raw flip rate (no decoder): 0.1029
PyMatching error rate:      0.0188
Transformer error rate:     0.0180
----------------------------------

d=5, rounds=5, p=0.01, input shape per sample = (6, 24)
Model parameters: 10465
epoch 1: loss = 0.4555
epoch 2: loss = 0.3595
epoch 3: loss = 0.3062
epoch 4: loss = 0.2863
epoch 5: loss = 0.2857
epoch 6: loss = 0.2778
epoch 7: loss = 0.2701
epoch 8: loss = 0.2584
epoch 9: loss = 0.2537
epoch 10: loss = 0.2491

Raw flip rate (no decoder): 0.2519
PyMatching error rate:      0.0245
Transformer error rate:     0.1064
----------------------------------

device=mps, d=5, rounds=5, p=0.01, input shape per sample = (6, 24)
Model parameters: 39361
epoch 1: loss = 0.3056
epoch 2: loss = 0.2364
epoch 3: loss = 0.2169
epoch 4: loss = 0.2019
epoch 5: loss = 0.1891
epoch 6: loss = 0.1796
epoch 7: loss = 0.1701
epoch 8: loss = 0.1615
epoch 9: loss = 0.1542
epoch 10: loss = 0.1486
epoch 11: loss = 0.1418
epoch 12: loss = 0.1363
epoch 13: loss = 0.1321
epoch 14: loss = 0.1277
epoch 15: loss = 0.1240
epoch 16: loss = 0.1208
epoch 17: loss = 0.1179
epoch 18: loss = 0.1147
epoch 19: loss = 0.1127
epoch 20: loss = 0.1103
epoch 21: loss = 0.1079
epoch 22: loss = 0.1061
epoch 23: loss = 0.1046
epoch 24: loss = 0.1028
epoch 25: loss = 0.1006
epoch 26: loss = 0.0991
epoch 27: loss = 0.0979
epoch 28: loss = 0.0968
epoch 29: loss = 0.0949
epoch 30: loss = 0.0936

Raw flip rate (no decoder): 0.2527
PyMatching error rate:      0.0249
Transformer error rate:     0.0385
"""