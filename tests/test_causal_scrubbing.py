"""Tests for causal scrubbing hypothesis specification and testing."""

import torch
import pytest

from mech_interp.causal_scrubbing.hypothesis import ComputationNode, ComputationGraph
from mech_interp.causal_scrubbing.scrubber import CausalScrubber, ScrubResult
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig


@pytest.fixture
def tiny_config():
    return TransformerConfig(
        d_model=32, n_layers=2, n_heads=2, d_vocab=100, n_ctx=16, device="cpu"
    )


@pytest.fixture
def tiny_model(tiny_config):
    return HookedTransformer(tiny_config)


class TestComputationNode:
    """Test computation node construction."""

    def test_creation(self):
        node = ComputationNode(name="blocks.0.attn.hook_result")
        assert node.name == "blocks.0.attn.hook_result"
        assert node.correspondence_fn is None
        assert node.parents == []
        assert node.children == []
        assert not node.is_leaf

    def test_with_correspondence(self):
        fn = lambda x: "class_a"
        node = ComputationNode(
            name="blocks.0.attn.hook_result",
            correspondence_fn=fn,
            parents=["embed"],
        )
        assert node.correspondence_fn is not None
        assert node.parents == ["embed"]

    def test_leaf_node(self):
        node = ComputationNode(name="embed", is_leaf=True)
        assert node.is_leaf


class TestComputationGraph:
    """Test computation graph construction and queries."""

    def test_add_node(self):
        graph = ComputationGraph()
        node = ComputationNode(name="blocks.0.attn.hook_result")
        graph.add_node(node)
        assert len(graph) == 1

    def test_get_node(self):
        graph = ComputationGraph()
        node = ComputationNode(name="test_node")
        graph.add_node(node)
        retrieved = graph.get_node("test_node")
        assert retrieved.name == "test_node"

    def test_get_missing_node_raises(self):
        graph = ComputationGraph()
        with pytest.raises(KeyError):
            graph.get_node("nonexistent")

    def test_set_output_node(self):
        graph = ComputationGraph()
        graph.add_node(ComputationNode(name="output"))
        graph.set_output_node("output")
        assert graph.output_node == "output"

    def test_get_leaf_nodes(self):
        graph = ComputationGraph()
        graph.add_node(ComputationNode(name="embed", is_leaf=True))
        graph.add_node(ComputationNode(name="attn", is_leaf=False))
        leaves = graph.get_leaf_nodes()
        assert len(leaves) == 1
        assert leaves[0].name == "embed"

    def test_get_internal_nodes(self):
        graph = ComputationGraph()
        graph.add_node(ComputationNode(name="embed", is_leaf=True))
        graph.add_node(ComputationNode(
            name="attn",
            correspondence_fn=lambda x: "a",
        ))
        internals = graph.get_internal_nodes()
        assert len(internals) == 1

    def test_topological_sort(self):
        graph = ComputationGraph()
        graph.add_node(ComputationNode(name="output", parents=["hidden"]))
        graph.add_node(ComputationNode(name="hidden", parents=["input"]))
        graph.add_node(ComputationNode(name="input", is_leaf=True))
        order = graph.topological_sort()
        assert order.index("input") < order.index("hidden")
        assert order.index("hidden") < order.index("output")

    def test_get_all_hook_names(self):
        graph = ComputationGraph()
        graph.add_node(ComputationNode(name="a"))
        graph.add_node(ComputationNode(name="b"))
        assert graph.get_all_hook_names() == {"a", "b"}

    def test_validate_missing_parent(self):
        graph = ComputationGraph()
        graph.add_node(ComputationNode(name="child", parents=["missing_parent"]))
        issues = graph.validate()
        assert len(issues) > 0
        assert "missing parent" in issues[0]

    def test_validate_missing_correspondence(self):
        graph = ComputationGraph()
        graph.add_node(ComputationNode(name="internal", is_leaf=False))
        issues = graph.validate()
        assert len(issues) > 0

    def test_validate_valid_graph(self):
        graph = ComputationGraph()
        graph.add_node(ComputationNode(name="input", is_leaf=True))
        graph.add_node(ComputationNode(
            name="output",
            correspondence_fn=lambda x: "a",
            parents=["input"],
        ))
        graph.set_output_node("output")
        issues = graph.validate()
        assert len(issues) == 0

    def test_repr(self):
        graph = ComputationGraph()
        graph.add_node(ComputationNode(name="a"))
        assert "1" in repr(graph)


class TestCausalScrubber:
    """Test causal scrubbing execution."""

    def test_scrub_returns_result(self, tiny_model):
        hypothesis = ComputationGraph()
        hook_names = tiny_model.hook_point_names()
        for name in hook_names[:2]:
            hypothesis.add_node(ComputationNode(
                name=name,
                correspondence_fn=lambda x: "all_same",
            ))

        metric_fn = lambda logits: logits[:, -1, :5].sum()
        scrubber = CausalScrubber(tiny_model, hypothesis, metric_fn)

        tokens = torch.randint(0, 100, (2, 8))
        scrub_data = torch.randint(0, 100, (4, 8))

        result = scrubber.scrub(tokens, scrub_data, n_samples=2)
        assert isinstance(result, ScrubResult)
        assert isinstance(result.reference_metric, float)
        assert isinstance(result.scrubbed_metric, float)
        assert isinstance(result.loss_recovered, float)
        assert isinstance(result.hypothesis_passes, bool)

    def test_scrub_per_node_importance(self, tiny_model):
        hypothesis = ComputationGraph()
        hook_names = tiny_model.hook_point_names()
        for name in hook_names[:2]:
            hypothesis.add_node(ComputationNode(
                name=name,
                correspondence_fn=lambda x: "same",
            ))

        metric_fn = lambda logits: logits[:, -1, :5].sum()
        scrubber = CausalScrubber(tiny_model, hypothesis, metric_fn)

        tokens = torch.randint(0, 100, (2, 8))
        scrub_data = torch.randint(0, 100, (4, 8))

        result = scrubber.scrub(tokens, scrub_data, n_samples=2)
        assert len(result.per_node_importance) == 2
