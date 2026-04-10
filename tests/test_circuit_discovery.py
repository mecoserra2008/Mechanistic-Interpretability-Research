"""Tests for Circuit dataclass, add_node, add_edge, subgraph extraction."""

import torch
import pytest

from mech_interp.circuit_discovery.subgraph import Circuit, CircuitSubgraph


class TestCircuitCreation:
    """Test Circuit dataclass creation."""

    def test_empty_circuit(self):
        c = Circuit()
        assert len(c.nodes) == 0
        assert len(c.edges) == 0
        assert len(c) == 0

    def test_repr(self):
        c = Circuit()
        c.add_node("A")
        c.add_edge("A", "B")
        r = repr(c)
        assert "nodes=2" in r
        assert "edges=1" in r


class TestAddNode:
    """Test adding nodes to circuits."""

    def test_add_single_node(self):
        c = Circuit()
        c.add_node("blocks.0.attn", score=0.9)
        assert "blocks.0.attn" in c.nodes
        assert c.node_scores["blocks.0.attn"] == 0.9

    def test_add_node_default_score(self):
        c = Circuit()
        c.add_node("A")
        assert c.node_scores["A"] == 0.0

    def test_add_multiple_nodes(self):
        c = Circuit()
        c.add_node("A")
        c.add_node("B")
        c.add_node("C")
        assert len(c.nodes) == 3


class TestAddEdge:
    """Test adding edges to circuits."""

    def test_add_edge(self):
        c = Circuit()
        c.add_edge("A", "B", score=0.8)
        assert ("A", "B") in c.edges
        assert c.edge_scores[("A", "B")] == 0.8

    def test_add_edge_creates_nodes(self):
        c = Circuit()
        c.add_edge("A", "B")
        assert "A" in c.nodes
        assert "B" in c.nodes

    def test_edge_count(self):
        c = Circuit()
        c.add_edge("A", "B")
        c.add_edge("B", "C")
        c.add_edge("A", "C")
        assert len(c) == 3

    def test_duplicate_edge(self):
        c = Circuit()
        c.add_edge("A", "B", score=0.5)
        c.add_edge("A", "B", score=0.9)
        # Sets: edge should exist once; score updated
        assert ("A", "B") in c.edges
        assert c.edge_scores[("A", "B")] == 0.9


class TestRemoveEdge:
    """Test removing edges."""

    def test_remove_existing_edge(self):
        c = Circuit()
        c.add_edge("A", "B")
        c.remove_edge("A", "B")
        assert ("A", "B") not in c.edges

    def test_remove_nonexistent_edge_is_noop(self):
        c = Circuit()
        c.add_edge("A", "B")
        c.remove_edge("X", "Y")  # should not raise
        assert ("A", "B") in c.edges

    def test_remove_edge_keeps_nodes(self):
        c = Circuit()
        c.add_edge("A", "B")
        c.remove_edge("A", "B")
        assert "A" in c.nodes  # Nodes remain
        assert "B" in c.nodes

    def test_remove_edge_cleans_score(self):
        c = Circuit()
        c.add_edge("A", "B", score=0.5)
        c.remove_edge("A", "B")
        assert ("A", "B") not in c.edge_scores


class TestRemoveNode:
    """Test removing nodes."""

    def test_remove_node_removes_edges(self):
        c = Circuit()
        c.add_edge("A", "B")
        c.add_edge("B", "C")
        c.remove_node("B")
        assert "B" not in c.nodes
        assert ("A", "B") not in c.edges
        assert ("B", "C") not in c.edges

    def test_remove_node_cleans_score(self):
        c = Circuit()
        c.add_node("A", score=1.0)
        c.remove_node("A")
        assert "A" not in c.node_scores


class TestGraphQueries:
    """Test graph traversal queries."""

    def test_get_downstream(self):
        c = Circuit()
        c.add_edge("A", "B")
        c.add_edge("A", "C")
        c.add_edge("B", "D")
        downstream = c.get_downstream("A")
        assert downstream == {"B", "C"}

    def test_get_upstream(self):
        c = Circuit()
        c.add_edge("A", "C")
        c.add_edge("B", "C")
        upstream = c.get_upstream("C")
        assert upstream == {"A", "B"}

    def test_get_downstream_empty(self):
        c = Circuit()
        c.add_edge("A", "B")
        assert c.get_downstream("B") == set()

    def test_get_upstream_empty(self):
        c = Circuit()
        c.add_edge("A", "B")
        assert c.get_upstream("A") == set()


class TestPruneIsolatedNodes:
    """Test removing isolated nodes."""

    def test_prune_removes_isolated(self):
        c = Circuit()
        c.add_node("A")
        c.add_node("B")
        c.add_edge("C", "D")
        c.prune_isolated_nodes()
        assert "A" not in c.nodes
        assert "B" not in c.nodes
        assert "C" in c.nodes
        assert "D" in c.nodes

    def test_prune_empty_circuit(self):
        c = Circuit()
        c.prune_isolated_nodes()  # should not raise
        assert len(c.nodes) == 0


class TestCircuitSubgraph:
    """Test subgraph extraction and merging."""

    def _make_circuit(self):
        c = Circuit()
        c.add_edge("blocks.0.attn.hook_q", "blocks.0.attn.hook_pattern")
        c.add_edge("blocks.0.attn.hook_pattern", "blocks.0.attn.hook_result")
        c.add_edge("blocks.0.mlp.hook_pre", "blocks.0.mlp.hook_post")
        c.add_edge("blocks.1.attn.hook_q", "blocks.1.attn.hook_result")
        c.add_edge("blocks.1.mlp.hook_pre", "blocks.1.mlp.hook_post")
        return c

    def test_extract_attention_circuit(self):
        c = self._make_circuit()
        attn = CircuitSubgraph.extract_attention_circuit(c)
        for node in attn.nodes:
            assert "attn" in node

    def test_extract_mlp_circuit(self):
        c = self._make_circuit()
        mlp = CircuitSubgraph.extract_mlp_circuit(c)
        for node in mlp.nodes:
            assert "mlp" in node

    def test_extract_by_layer(self):
        c = self._make_circuit()
        layer0_attn = CircuitSubgraph.extract_attention_circuit(c, layers=[0])
        for node in layer0_attn.nodes:
            assert "blocks.0" in node

    def test_merge_circuits(self):
        c1 = Circuit()
        c1.add_edge("A", "B", score=0.5)
        c2 = Circuit()
        c2.add_edge("B", "C", score=0.7)
        merged = CircuitSubgraph.merge_circuits(c1, c2)
        assert "A" in merged.nodes
        assert "C" in merged.nodes
        assert ("A", "B") in merged.edges
        assert ("B", "C") in merged.edges

    def test_merge_max_score(self):
        c1 = Circuit()
        c1.add_node("A", score=0.3)
        c2 = Circuit()
        c2.add_node("A", score=0.8)
        merged = CircuitSubgraph.merge_circuits(c1, c2)
        assert merged.node_scores["A"] == 0.8

    def test_merge_empty(self):
        c1 = Circuit()
        c2 = Circuit()
        merged = CircuitSubgraph.merge_circuits(c1, c2)
        assert len(merged.nodes) == 0
        assert len(merged.edges) == 0


class TestCircuitFaithfulness:
    """Test circuit faithfulness evaluation."""

    def test_faithfulness_returns_float(self, small_model, sample_tokens):
        c = Circuit()
        # Add some hook points as circuit nodes
        c.add_node("hook_embed")
        c.add_node("hook_pos_embed")
        c.add_node("blocks.0.hook_resid_pre")
        c.add_node("blocks.0.attn.hook_q")
        c.add_node("blocks.0.attn.hook_k")
        c.add_node("blocks.0.attn.hook_v")
        c.add_node("blocks.0.attn.hook_pattern")
        c.add_node("blocks.0.attn.hook_result")
        c.add_node("blocks.0.hook_resid_post")

        def metric(logits):
            return logits[0, -1].sum()

        faithfulness = c.verify_faithfulness(
            small_model, sample_tokens, metric,
        )
        assert isinstance(faithfulness, float)
