"""
structural_analysis.py
----------------------
Structural properties of the multiplex film network layers.

Functions
---------
compute_avg_clustering          – average local clustering coefficient (L1)
compute_transitivity            – global clustering (transitivity)
compute_avg_path_length_sampled – estimated APL via BFS sampling on LCC
detect_communities              – Louvain (or greedy fallback) community detection
project_L2_to_actor_actor       – project Director-Actor bipartite → Actor-Actor
compute_structural_redundancy   – fraction of L1 actor-edges present in L2 projection
"""

import itertools
import random
from typing import Dict, Optional, Tuple

import networkx as nx
import numpy as np

# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def compute_avg_clustering(G: nx.Graph) -> Optional[float]:
    """Average local clustering coefficient of an undirected graph."""
    try:
        return nx.average_clustering(G)
    except Exception:
        return None


def compute_transitivity(G: nx.Graph) -> Optional[float]:
    """Global clustering coefficient (transitivity = 3·triangles / triads)."""
    try:
        return nx.transitivity(G)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Average path length (sampled)
# ---------------------------------------------------------------------------


def compute_avg_path_length_sampled(
    G: nx.Graph,
    sample_size: int = 500,
    seed: int = 42,
) -> Optional[float]:
    """
    Estimate average shortest path length on the largest connected component
    (LCC) by BFS from a random sample of source nodes.
    Exact computation is prohibitive for graphs with >10 K nodes.
    """
    if G.number_of_nodes() < 3:
        return None

    lcc_nodes = max(nx.connected_components(G), key=len)
    lcc = G.subgraph(lcc_nodes)
    if lcc.number_of_nodes() < 3:
        return None

    random.seed(seed)
    sources = random.sample(list(lcc.nodes()), min(sample_size, lcc.number_of_nodes()))

    total, count = 0, 0
    for src in sources:
        lengths = nx.single_source_shortest_path_length(lcc, src)
        for tgt, length in lengths.items():
            if tgt != src:
                total += length
                count += 1

    return total / count if count > 0 else None


# ---------------------------------------------------------------------------
# Community detection
# ---------------------------------------------------------------------------


def detect_communities(G: nx.Graph) -> Tuple[Dict, Optional[float]]:
    """
    Detect communities using the Louvain algorithm (python-louvain package).
    Falls back to NetworkX greedy modularity maximisation if Louvain is
    unavailable.

    Returns
    -------
    partition  : dict  {node: community_id}
    modularity : float or None
    """
    # --- Louvain (preferred) ---
    try:
        import community as community_louvain  # python-louvain

        partition = community_louvain.best_partition(G)
        modularity = community_louvain.modularity(partition, G)
        print(
            f"  Community detection: Louvain  "
            f"({len(set(partition.values()))} communities, Q={modularity:.4f})"
        )
        return partition, modularity
    except ImportError:
        pass

    # --- Label propagation (fast O(n+m) fallback) ---
    try:
        communities = list(nx.community.label_propagation_communities(G))
        partition = {node: i for i, comm in enumerate(communities) for node in comm}
        modularity = nx.community.modularity(G, communities)
        print(
            f"  Community detection: label propagation  "
            f"({len(communities)} communities, Q={modularity:.4f})"
        )
        return partition, modularity
    except Exception as exc:
        print(f"  Community detection failed: {exc}")
        return {}, None


# ---------------------------------------------------------------------------
# Project Director-Actor (L2) onto Actor-Actor space
# ---------------------------------------------------------------------------


def project_L2_to_actor_actor(L2: nx.Graph) -> nx.Graph:
    """
    Project the bipartite Director-Actor graph onto a Actor-Actor graph.
    Two actors share an edge if they were directed by the same director.
    Edge weight = number of shared directors.

    Node ids in the projected graph are raw integer actor ids (matching L1).
    """
    director_nodes = [n for n, d in L2.nodes(data=True) if d.get("type") == "director"]
    actor_nodes = {n: d for n, d in L2.nodes(data=True) if d.get("type") == "actor"}

    G_proj = nx.Graph()
    for a_node, data in actor_nodes.items():
        raw_id = data.get("raw_id")
        if raw_id is not None:
            G_proj.add_node(raw_id, name=data.get("name", ""), type="actor")

    for director in director_nodes:
        neighbours = list(L2.neighbors(director))
        for a1, a2 in itertools.combinations(neighbours, 2):
            id1 = L2.nodes[a1].get("raw_id")
            id2 = L2.nodes[a2].get("raw_id")
            if id1 is None or id2 is None:
                continue
            if G_proj.has_edge(id1, id2):
                G_proj[id1][id2]["weight"] += 1
            else:
                G_proj.add_edge(id1, id2, weight=1)

    print(
        f"  L2 projection → Actor-Actor: "
        f"{G_proj.number_of_nodes():,} nodes, {G_proj.number_of_edges():,} edges"
    )
    return G_proj


# ---------------------------------------------------------------------------
# Structural redundancy
# ---------------------------------------------------------------------------


def compute_structural_redundancy(
    L1: nx.Graph,
    L2_proj: nx.Graph,
) -> float:
    """
    Fraction of edges in L1 (actor co-starring) that are also present in
    the L2 projection (actor-actor via shared director).

    A high value indicates that actors who co-star also frequently share
    a director — strong structural redundancy across layers.
    """
    l1_edges = [(u, v) for u, v in L1.edges()]
    if not l1_edges:
        return 0.0
    overlap = sum(1 for u, v in l1_edges if L2_proj.has_edge(u, v))
    return overlap / len(l1_edges)
