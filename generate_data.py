import numpy as np
import stim


def make_circuit(distance=3, rounds=3, noise=0.01):
    """A noisy surface code circuit."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=noise,
    )


def sample(circuit, n):
    """Take n samples. Returns flat syndromes (n, num_detectors) and labels (n,)."""
    syndromes, labels = circuit.compile_detector_sampler().sample(n, separate_observables=True)
    return syndromes, labels[:, 0]


def to_grid(circuit, syndromes):
    """Reshape flat syndromes into (n, rounds, checks) using each detector's (x, y, t) coordinates."""
    coords = circuit.get_detector_coordinates()
    checks = sorted(set((c[0], c[1]) for c in coords.values()))  # one (x, y) per check qubit
    check_of = [checks.index((coords[d][0], coords[d][1])) for d in range(len(coords))]
    round_of = [int(coords[d][2]) for d in range(len(coords))]

    grid = np.zeros((len(syndromes), max(round_of) + 1, len(checks)), dtype=np.int64)  # missing checks stay 0
    grid[:, round_of, check_of] = syndromes
    return grid


if __name__ == "__main__":
    circuit = make_circuit()
    syndromes, labels = sample(circuit, 10)
    for s, l in zip(syndromes, labels):
        print("syndrome:", s.astype(int), " flipped:", int(l))


"""
output (from the earlier repetition-code version of this file):
syndrome: [0 0 0 0 0 0 0 0]  flipped: 0
syndrome: [0 0 1 0 0 0 0 0]  flipped: 0
syndrome: [0 0 0 0 0 0 0 0]  flipped: 0
syndrome: [0 1 0 0 0 0 0 0]  flipped: 1
syndrome: [0 0 0 0 0 0 0 0]  flipped: 0
syndrome: [0 0 0 0 0 0 0 0]  flipped: 0
syndrome: [0 0 0 0 0 0 0 0]  flipped: 0
syndrome: [0 0 0 0 0 0 0 0]  flipped: 0
syndrome: [0 0 0 0 0 0 0 0]  flipped: 0
syndrome: [0 0 0 0 0 0 0 0]  flipped: 0
"""
