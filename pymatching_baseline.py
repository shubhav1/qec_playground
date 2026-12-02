import numpy as np
import pymatching
import stim

# 1. Make a noisy surface code circuit
circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_z",
    distance=3,
    rounds=3,
    after_clifford_depolarization=0.01,
)

# 2. Take samples: syndromes (input) and labels (did the logical bit flip?)
sampler = circuit.compile_detector_sampler()
syndromes, labels = sampler.sample(10_000, separate_observables=True)

# 3. Build the PyMatching decoder from Stim's error model (MWPM)
error_model = circuit.detector_error_model(decompose_errors=True)
matcher = pymatching.Matching.from_detector_error_model(error_model)

# 4. Decode: PyMatching predicts whether the logical bit flipped
predictions = matcher.decode_batch(syndromes)

# 5. Count mistakes
mistakes = np.sum(predictions[:, 0] != labels[:, 0])
print("Samples:", len(labels))
print("Mistakes:", mistakes)
print("Logical error rate:", mistakes / len(labels))
print("Without any decoder (raw flip rate):", labels.mean())


"""
output:
Samples: 10000
Mistakes: 190
Logical error rate: 0.019
Without any decoder (raw flip rate): 0.0993
"""