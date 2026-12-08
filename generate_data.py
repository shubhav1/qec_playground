import numpy as np
import stim


def make_circuit(distance=3, rounds=3, noise=0.001, noise_model="si1000"):
    """A noisy rotated surface code memory-Z circuit.

    noise_model="si1000":  superconducting-inspired SI1000 noise (see add_si1000_noise)
    noise_model="uniform": old setup, DEPOLARIZE(noise) after every gate only
    """
    if noise_model == "uniform":
        return stim.Circuit.generated(
            "surface_code:rotated_memory_z", distance=distance, rounds=rounds, after_clifford_depolarization=noise
        )
    clean = stim.Circuit.generated("surface_code:rotated_memory_z", distance=distance, rounds=rounds)
    return add_si1000_noise(clean, noise)


# SI1000 (Gidney, Newman & McEwen 2022, "Benchmarking the planar honeycomb code"), physical error rate p:
#   two-qubit gate      DEPOLARIZE2(p) after   (Stim's circuit uses CX; SI1000 assumes CZ, same noise)
#   one-qubit gate      DEPOLARIZE1(p/10) after
#   reset               flip with prob 2p after
#   measurement         result flipped with prob 5p
#   idle, normal step   DEPOLARIZE1(p/10)
#   idle during a step with measurement/reset   DEPOLARIZE1(2p)
ANNOTATIONS = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}
MEASURE = {"M": None, "MZ": None, "MX": None, "MR": "X_ERROR", "MRZ": "X_ERROR", "MRX": "Z_ERROR"}  # -> reset error after
RESET = {"R": "X_ERROR", "RZ": "X_ERROR", "RX": "Z_ERROR"}


def add_si1000_noise(circuit, p):
    """Return a copy of a noiseless circuit with SI1000 noise added, one time step (TICK to TICK) at a time."""
    all_qubits = sorted(circuit.get_final_qubit_coordinates())

    def noisy_block(block):
        out = stim.Circuit()
        step = []  # instructions in the current time step

        def flush():
            touched, measure_or_reset = set(), False
            for inst in step:
                name, targets = inst.name, inst.targets_copy()
                qubits = [t.value for t in targets]
                if name in ANNOTATIONS:
                    out.append(inst)
                    continue
                touched.update(qubits)
                if name in MEASURE:
                    measure_or_reset = True
                    out.append(name, targets, 5 * p)  # noisy measurement: result flipped with prob 5p
                    if MEASURE[name]:
                        out.append(MEASURE[name], qubits, 2 * p)
                elif name in RESET:
                    measure_or_reset = True
                    out.append(inst)
                    out.append(RESET[name], qubits, 2 * p)
                elif stim.gate_data(name).is_two_qubit_gate:
                    out.append(inst)
                    out.append("DEPOLARIZE2", qubits, p)
                elif stim.gate_data(name).is_unitary:
                    out.append(inst)
                    out.append("DEPOLARIZE1", qubits, p / 10)
                else:
                    raise ValueError(f"SI1000: don't know how to add noise to {name}")
            idle = [q for q in all_qubits if q not in touched]
            if idle and touched:  # skip steps that are only annotations
                out.append("DEPOLARIZE1", idle, 2 * p if measure_or_reset else p / 10)
            step.clear()

        for inst in block:
            if isinstance(inst, stim.CircuitRepeatBlock):
                flush()
                out.append(stim.CircuitRepeatBlock(inst.repeat_count, noisy_block(inst.body_copy())))
            elif inst.name == "TICK":
                flush()
                out.append(inst)
            else:
                step.append(inst)
        flush()
        return out

    return noisy_block(circuit)


def sample(circuit, n, seed=None):
    """Take n samples. Returns flat syndromes (n, num_detectors) and labels (n,).
    Same seed + same circuit = exactly the same samples (used so every model is tested on identical syndromes)."""
    syndromes, labels = circuit.compile_detector_sampler(seed=seed).sample(n, separate_observables=True)
    return syndromes, labels[:, 0]


def _checks(circuit):
    """Sorted (x, y) of every check qubit, in Stim's coordinates. Index in this list = check index in the grid."""
    return sorted(set((c[0], c[1]) for c in circuit.get_detector_coordinates().values()))


def check_coords(circuit):
    """(x, y) lattice position of each check, in units of one check spacing (Stim coords / 2), same order as to_grid.
    Neighbouring checks are distance 1 apart; at distance d the checks fill a (d+1) x (d+1) grid."""
    return [(int(x) // 2, int(y) // 2) for x, y in _checks(circuit)]


def to_grid(circuit, syndromes):
    """Reshape flat syndromes into (n, rounds, checks) using each detector's (x, y, t) coordinates."""
    coords = circuit.get_detector_coordinates()
    checks = _checks(circuit)  # one (x, y) per check qubit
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
