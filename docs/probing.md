# Probing Classifiers

## Overview

Probing trains auxiliary classifiers on internal model representations to determine **what information is encoded at each layer**. The core idea: if a simple classifier can predict a property from a layer's activations, that property is represented there.

## The Linear Representation Hypothesis

Meaningful concepts are represented as **linear directions** in activation space. A linear probe's success at decoding a concept suggests it's linearly accessible; failure suggests the information may not be present or requires non-linear decoding.

## Linear Probes

```python
from mech_interp.probing import LinearProbe

probe = LinearProbe(d_model=768, n_classes=10)
metrics = probe.train_probe(activations, labels, epochs=50, lr=1e-3)
eval_metrics = probe.evaluate(test_activations, test_labels)

# Extract the learned direction
direction = probe.get_probe_direction(class_idx=1)
```

## Non-linear Probes

Compare linear vs non-linear probe accuracy to determine if information is stored linearly:

```python
from mech_interp.probing import NonlinearProbe

nl_probe = NonlinearProbe(d_model=768, hidden_dim=256, n_classes=10)
metrics = nl_probe.train_probe(activations, labels, epochs=50)

# If linear ≈ nonlinear: information is linearly represented
# If nonlinear >> linear: information requires nonlinear extraction
```

## Concept Probing Across Layers

```python
from mech_interp.probing import ConceptProbe

probe = ConceptProbe(model, concept_fn=is_noun, concept_name="noun", n_classes=2)
results = probe.probe_all_layers(tokens, positions=[5, 10])

for r in results:
    print(f"Layer {r.layer}: linear_acc={r.linear_val_accuracy:.3f}")
```

## References

- Hewitt & Manning, "A Structural Probe for Finding Syntax in Word Representations" (2019)
- Hewitt & Liang, "Designing and Interpreting Probes with Control Tasks" (2019)
- Tigges et al., "Linear Representations of Sentiment in LLMs" (2023)
- Gurnee & Tegmark, "Language Models Represent Space and Time" (2024)
