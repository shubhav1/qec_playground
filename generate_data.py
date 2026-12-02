import stim

# Make a noisy repetition code circuit
circuit = stim.Circuit.generated(
    "repetition_code:memory",
    distance=3,
    rounds=3,
    before_round_data_depolarization=0.05,
)

# Take 10 samples
sampler = circuit.compile_detector_sampler()
syndromes, labels = sampler.sample(10, separate_observables=True)

# Print them
for s, l in zip(syndromes, labels):
    print("syndrome:", s.astype(int), " flipped:", int(l[0]))


"""
output:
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
