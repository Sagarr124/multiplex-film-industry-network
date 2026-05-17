"""
metrics.py
----------
Cross-layer and single-layer metric computation for the multiplex network.

Functions
---------
compute_multiplex_degree        – per-node degree in every layer
compute_participation_coefficient – how evenly a node spreads across layers
compute_interlayer_degree_correlation – Pearson r between layer degrees
compute_edge_overlap            – fraction of L1 edges also in L2
compute_layer_statistics        – comprehensive single-layer stats dict
"""

import numpy as np
import networkx as nx
from scipy import stats as scipy_stats
from typing import Dict, Set, Tuple, List


# ---------------------------------------------------------------------------
# Multiplex degree
# ---------------------------------------------------------------------------

def compute_multiplex_degree(
    layers: Dict[str, nx.Graph],
    shared_nodes: Set,
) -> Dict:
    """
    For every node in *shared_nodes*, record its degree in each layer.

    Returns
    -------
    dict  {node: {layer_name: degree}}
    """
    result = {node: {} for node in shared_nodes}
    for layer_name, G in layers.items():
        for node in shared_nodes:
            result[node][layer_name] = G.degree(node) if node in G else 0
    return result


# ---------------------------------------------------------------------------
# Participation Coefficient
# ---------------------------------------------------------------------------

def compute_participation_coefficient(
    layers: Dict[str, nx.Graph],
    shared_nodes: Set,
) -> Dict[object, float]:
    """
    PC_i = (m / m-1) * (1 - Σ_α (k_i^α / k_i)²)

    where m = number of layers, k_i^α = degree of node i in layer α,
    k_i = total degree summed over all layers.

    PC = 0  →  all connections concentrated in a single layer.
    PC → 1  →  connections uniformly distributed across all layers.
    """
    m = len(layers)
    if m < 2:
        return {node: 0.0 for node in shared_nodes}

    pc: Dict[object, float] = {}
    for node in shared_nodes:
        k_per_layer = [G.degree(node) if node in G else 0 for G in layers.values()]
        k_total = sum(k_per_layer)
        if k_total == 0:
            pc[node] = 0.0
            continue
        sum_sq = sum((k / k_total) ** 2 for k in k_per_layer)
        pc[node] = (m / (m - 1)) * (1.0 - sum_sq)
    return pc


# ---------------------------------------------------------------------------
# Inter-layer degree correlation
# ---------------------------------------------------------------------------

def compute_interlayer_degree_correlation(
    L1: nx.Graph,
    L2: nx.Graph,
    shared_nodes: Set,
) -> Tuple[float, float, List[int], List[int]]:
    """
    Pearson correlation between the degrees of *shared_nodes* in two layers.

    Returns
    -------
    (r, p_value, degrees_in_L1, degrees_in_L2)
    """
    x, y = [], []
    for node in shared_nodes:
        d1 = L1.degree(node) if node in L1 else 0
        d2 = L2.degree(node) if node in L2 else 0
        if d1 > 0 or d2 > 0:       # skip fully isolated nodes
            x.append(d1)
            y.append(d2)

    if len(x) < 3:
        return 0.0, 1.0, x, y

    r, p_value = scipy_stats.pearsonr(x, y)
    return float(r), float(p_value), x, y


# ---------------------------------------------------------------------------
# Edge overlap
# ---------------------------------------------------------------------------

def compute_edge_overlap(
    L1: nx.Graph,
    L2: nx.Graph,
    shared_nodes: Set,
) -> float:
    """
    Fraction of edges in L1 (both endpoints in *shared_nodes*) that
    also appear as edges in L2.

    Measures structural redundancy between two layers.
    """
    l1_edges = {
        (min(u, v), max(u, v))
        for u, v in L1.edges()
        if u in shared_nodes and v in shared_nodes
    }
    if not l1_edges:
        return 0.0
    overlap = sum(1 for u, v in l1_edges if L2.has_edge(u, v))
    return overlap / len(l1_edges)


# ---------------------------------------------------------------------------
# Single-layer statistics
# ---------------------------------------------------------------------------

def compute_layer_statistics(G: nx.Graph, layer_name: str) -> dict:
    """
    Compute a rich statistics dictionary for a single network layer.
    Clustering metrics are skipped for bipartite graphs.
    """
    if G.number_of_nodes() == 0:
        return {"layer": layer_name}

    degrees = [d for _, d in G.degree()]
    node_types = set(nx.get_node_attributes(G, "type").values())
    is_bipartite = len(node_types) > 1          # company-film and dir-actor

    s: dict = {
        "layer":      layer_name,
        "nodes":      G.number_of_nodes(),
        "edges":      G.number_of_edges(),
        "avg_degree": float(np.mean(degrees)),
        "std_degree": float(np.std(degrees)),
        "max_degree": int(max(degrees)),
        "density":    nx.density(G),
    }

    if not is_bipartite:
        try:
            s["avg_clustering"] = nx.average_clustering(G)
            s["transitivity"]   = nx.transitivity(G)
        except Exception:
            s["avg_clustering"] = None
            s["transitivity"]   = None
        try:
            s["assortativity"] = nx.degree_assortativity_coefficient(G)
        except Exception:
            s["assortativity"] = None

    # Largest connected component fraction
    lcc = max(nx.connected_components(G), key=len)
    s["lcc_fraction"] = len(lcc) / G.number_of_nodes()
    s["n_components"] = nx.number_connected_components(G)

    return s

