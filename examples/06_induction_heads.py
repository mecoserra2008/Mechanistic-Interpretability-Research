"""Example 06: Induction Head Detection
========================================

This example demonstrates:
1. Detecting induction heads in a small model
2. Computing induction scores on known repeated sequences
3. Analyzing the full induction circuit (previous token + induction heads)
4. Computing QK composition scores between head pairs

Induction heads implement a "match and copy" pattern: given [A B ... A],
they predict B. This is believed to be a key mechanism for in-context learning.

Reference: "In-context Learning and Induction Heads" (Olsson et al., 2022)
"""

import torch
from mech_interp.models import TransformerConfig, HookedTransformer
from mech_interp.induction_heads import (
    detect_induction_heads,
    compute_induction_score,
    analyze_induction_circuit,
    InductionCircuit,
)
from mech_interp.induction_heads.scoring import compute_prefix_matching_score
from mech_interp.induction_heads.detection import detect_previous_token_heads

# -------------------------------------------------------------------------
# 1. Create a small model
# -------------------------------------------------------------------------
cfg = TransformerConfig(
    d_model=64, n_layers=2, n_heads=2, d_vocab=100, n_ctx=32, device="cpu"
)
model = HookedTransformer(cfg)
print(f"Model: {cfg.n_layers} layers, {cfg.n_heads} heads/layer")

# -------------------------------------------------------------------------
# 2. Detect induction heads
# -------------------------------------------------------------------------
# detect_induction_heads generates repeated sequences [A B C ... A B C ...]
# and checks which heads attend from the second occurrence of each token
# to the position after its first occurrence (the induction pattern).
print("\n=== Induction Head Detection ===\n")

# Use short sequences for the small model
induction_heads = detect_induction_heads(
    model,
    seq_len=12,       # Length of unique segment (total seq = 24)
    n_samples=5,      # Number of random sequences to test
    threshold=0.1,    # Lower threshold to catch more candidates
)

print(f"Found {len(induction_heads)} candidate induction heads:")
for layer, head, score in induction_heads:
    print(f"  Layer {layer}, Head {head}: induction score = {score:.4f}")

if not induction_heads:
    print("  (No heads exceeded the threshold -- expected for a random model)")

# -------------------------------------------------------------------------
# 3. Detect previous token heads
# -------------------------------------------------------------------------
print("\n=== Previous Token Head Detection ===\n")

prev_token_heads = detect_previous_token_heads(
    model,
    seq_len=16,
    n_samples=5,
    threshold=0.1,
)

print(f"Found {len(prev_token_heads)} candidate previous-token heads:")
for layer, head, score in prev_token_heads:
    print(f"  Layer {layer}, Head {head}: prev-token score = {score:.4f}")

# -------------------------------------------------------------------------
# 4. Manually compute induction scores on a known pattern
# -------------------------------------------------------------------------
print("\n=== Manual Induction Score Computation ===\n")

# Create a repeated sequence
half_len = 10
unique_segment = torch.randint(1, cfg.d_vocab, (1, half_len))
repeated_tokens = unique_segment.repeat(1, 2)  # [A B C ... A B C ...]
print(f"Repeated sequence: {repeated_tokens[0].tolist()}")
print(f"  First half:  {repeated_tokens[0, :half_len].tolist()}")
print(f"  Second half: {repeated_tokens[0, half_len:].tolist()}")

# Get attention patterns
_, cache = model.run_with_cache(
    repeated_tokens,
    names_filter=lambda n: "hook_pattern" in n,
)

# Compute induction score for each head
print("\nInduction scores per head:")
for layer in range(cfg.n_layers):
    pattern = cache[f"blocks.{layer}.attn.hook_pattern"]
    for head in range(cfg.n_heads):
        head_pattern = pattern[:, head]  # (batch, seq_q, seq_k)
        ind_score = compute_induction_score(head_pattern, half_len)
        pref_score = compute_prefix_matching_score(head_pattern, half_len)
        print(f"  L{layer}H{head}: induction={ind_score:.4f}, prefix_matching={pref_score:.4f}")

# -------------------------------------------------------------------------
# 5. Analyze the full induction circuit
# -------------------------------------------------------------------------
print("\n=== Full Induction Circuit Analysis ===\n")

circuit = analyze_induction_circuit(
    model,
    seq_len=10,
    n_samples=5,
    induction_threshold=0.1,
    prev_token_threshold=0.1,
)

print(circuit.summary())

# Get the strongest circuit if available
strongest = circuit.get_strongest_circuit()
if strongest:
    print(f"\nStrongest induction circuit:")
    print(f"  Previous token head: L{strongest['previous_token_head'][0]}H{strongest['previous_token_head'][1]}")
    print(f"  Induction head:      L{strongest['induction_head'][0]}H{strongest['induction_head'][1]}")
    print(f"  Composition score:   {strongest['composition_score']:.4f}")
else:
    print("\nNo composition pairs found (expected for a random untrained model)")

# -------------------------------------------------------------------------
# 6. Examine attention patterns on repeated sequences
# -------------------------------------------------------------------------
print("\n=== Attention Patterns on Repeated Sequences ===\n")

# Show what each head attends to in the second half of the sequence
for layer in range(cfg.n_layers):
    for head in range(cfg.n_heads):
        pattern = cache[f"blocks.{layer}.attn.hook_pattern"][0, head]
        # For position half_len+2 in the second half, show top-3 attended positions
        query_pos = half_len + 2
        attn_weights = pattern[query_pos]  # (seq_len,)
        top3_pos = attn_weights.topk(3)

        print(f"  L{layer}H{head} at position {query_pos}:")
        for pos, weight in zip(top3_pos.indices.tolist(), top3_pos.values.tolist()):
            # For an induction head, we'd expect attention to position 3
            # (the token after the first occurrence of the token at position 12)
            marker = " <-- induction target" if pos == query_pos - half_len + 1 else ""
            print(f"    attends to position {pos} with weight {weight:.4f}{marker}")

print("\nDone! Induction head analysis complete.")
