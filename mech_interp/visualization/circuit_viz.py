"""Circuit visualization using networkx.

Renders discovered circuits as directed graphs, showing nodes (model components)
and edges (computational connections) with importance scores.

Reference:
    Inspired by CircuitsVis visualization tools.
"""

from __future__ import annotations

from typing import Dict, Optional, Set, Tuple

import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.use("Agg")

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False


def plot_circuit(
    nodes: Set[str],
    edges: Set[Tuple[str, str]],
    node_scores: Optional[Dict[str, float]] = None,
    edge_scores: Optional[Dict[Tuple[str, str], float]] = None,
    title: str = "Discovered Circuit",
    figsize: Tuple[int, int] = (14, 10),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a circuit as a directed graph.

    Args:
        nodes: Set of node names (e.g., "blocks.0.attn.hook_result").
        edges: Set of (source, target) tuples.
        node_scores: Optional importance scores for nodes.
        edge_scores: Optional importance scores for edges.
        title: Plot title.
        figsize: Figure size.
        save_path: If provided, save the figure.

    Returns:
        matplotlib Figure object.
    """
    if not HAS_NETWORKX:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "networkx required for circuit visualization",
                ha="center", va="center", fontsize=14)
        return fig

    G = nx.DiGraph()

    for node in nodes:
        score = node_scores.get(node, 0.5) if node_scores else 0.5
        G.add_node(node, score=score)

    for src, dst in edges:
        score = edge_scores.get((src, dst), 0.5) if edge_scores else 0.5
        G.add_edge(src, dst, weight=score)

    fig, ax = plt.subplots(figsize=figsize)

    # Layout: organize by layer
    pos = _layer_layout(G)

    # Draw nodes
    node_colors = [G.nodes[n].get("score", 0.5) for n in G.nodes()]
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=node_colors, cmap=plt.cm.YlOrRd,
        node_size=800, edgecolors="black", linewidths=1.5,
    )

    # Draw edges
    edge_weights = [G.edges[e].get("weight", 0.5) for e in G.edges()]
    nx.draw_networkx_edges(
        G, pos, ax=ax, edge_color=edge_weights, edge_cmap=plt.cm.Blues,
        width=2.0, arrows=True, arrowsize=15, connectionstyle="arc3,rad=0.1",
    )

    # Labels (shortened)
    labels = {n: _shorten_name(n) for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, ax=ax, font_size=7)

    ax.set_title(title, fontsize=14)
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_computation_graph(
    model_cfg,
    highlighted_nodes: Optional[Set[str]] = None,
    title: str = "Full Computation Graph",
    figsize: Tuple[int, int] = (16, 12),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot the full computation graph of a transformer model.

    Args:
        model_cfg: TransformerConfig.
        highlighted_nodes: Optional set of node names to highlight.
        title: Plot title.
        figsize: Figure size.
        save_path: If provided, save the figure.

    Returns:
        matplotlib Figure object.
    """
    if not HAS_NETWORKX:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "networkx required", ha="center", va="center")
        return fig

    G = nx.DiGraph()
    highlighted_nodes = highlighted_nodes or set()

    # Build graph
    prev = "embed"
    G.add_node(prev)

    for layer in range(model_cfg.n_layers):
        attn_node = f"L{layer}.attn"
        mlp_node = f"L{layer}.mlp"
        resid_node = f"L{layer}.resid"

        G.add_node(attn_node)
        G.add_node(mlp_node)
        G.add_node(resid_node)

        G.add_edge(prev, attn_node)
        G.add_edge(attn_node, resid_node)
        if not model_cfg.attn_only:
            G.add_edge(resid_node, mlp_node)
            G.add_edge(mlp_node, f"L{layer}.out" if layer < model_cfg.n_layers - 1 else "unembed")
            G.add_node(f"L{layer}.out" if layer < model_cfg.n_layers - 1 else "unembed")
            prev = f"L{layer}.out" if layer < model_cfg.n_layers - 1 else "unembed"
        else:
            prev = resid_node

    fig, ax = plt.subplots(figsize=figsize)
    pos = nx.spring_layout(G, seed=42)

    node_colors = ["gold" if n in highlighted_nodes else "lightblue" for n in G.nodes()]
    nx.draw(G, pos, ax=ax, with_labels=True, node_color=node_colors,
            node_size=600, font_size=8, arrows=True, arrowsize=15)

    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def _shorten_name(name: str) -> str:
    """Shorten a hook point name for display."""
    name = name.replace("blocks.", "L").replace("hook_", "")
    name = name.replace(".attn.", ".A.").replace(".mlp.", ".M.")
    return name


def _layer_layout(G) -> Dict:
    """Create a layered layout for circuit visualization."""
    pos = {}
    nodes = list(G.nodes())
    for i, node in enumerate(nodes):
        layer = 0
        if "blocks." in node or "L" in node:
            parts = node.split(".")
            for p in parts:
                if p.startswith("L") or p.isdigit():
                    try:
                        layer = int(p.lstrip("L"))
                        break
                    except ValueError:
                        continue
        pos[node] = (i % 4, -layer)
    return pos
