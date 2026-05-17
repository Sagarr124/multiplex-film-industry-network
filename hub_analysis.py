"""
hub_analysis.py
---------------
Identify and classify multiplex hubs in the film industry network.

Definitions
-----------
Hub           : a node whose degree falls in the top *top_pct* percentile
                of its layer's degree distribution.
Single-layer hub : hub in exactly one layer.
Multiplex hub    : hub in two or more layers simultaneously.

The actor-actor (L1) and director-actor (L2) layers share actors as nodes,
but with different identifiers:
  L1  →  raw integer actor id  (e.g. 65731)
  L2  →  string "act_{id}"     (e.g. "act_65731")

This module handles the id mapping transparently.
"""

from typing import Dict, Set

import networkx as nx
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Hub identification
# ---------------------------------------------------------------------------


def identify_hubs(G: nx.Graph, top_pct: float = 0.10) -> Set:
    """Return the set of nodes in the top *top_pct* of degree."""
    if G.number_of_nodes() == 0:
        return set()
    degrees = [d for _, d in G.degree()]
    threshold = np.percentile(degrees, (1 - top_pct) * 100)
    return {n for n, d in G.degree() if d >= threshold}


# ---------------------------------------------------------------------------
# Actor-centric multiplex hub report (L1 + L2)
# ---------------------------------------------------------------------------


def get_top_actors_multiplex(
    L1: nx.Graph,
    L2: nx.Graph,
    n: int = 20,
) -> pd.DataFrame:
    """
    Rank actors by multiplex degree (degree in L1 + degree in L2).

    Actors appear as raw int ids in L1 and as "act_{id}" in L2.
    """
    l1_degrees = dict(L1.degree())

    records = []
    for node, data in L2.nodes(data=True):
        if data.get("type") != "actor":
            continue
        raw_id = data.get("raw_id")
        name = data.get("name", "Unknown")
        deg_l2 = L2.degree(node)
        deg_l1 = l1_degrees.get(raw_id, 0)
        records.append(
            {
                "actor_id": raw_id,
                "name": name,
                "degree_L1_actor_actor": deg_l1,
                "degree_L2_dir_actor": deg_l2,
                "multiplex_degree": deg_l1 + deg_l2,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return df
    return (
        df.sort_values("multiplex_degree", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Director-centric hub report (L2 only)
# ---------------------------------------------------------------------------


def get_top_directors(L2: nx.Graph, n: int = 20) -> pd.DataFrame:
    """Rank directors by their degree in the Director-Actor layer (L2)."""
    records = [
        {
            "director_id": data.get("raw_id"),
            "name": data.get("name", "Unknown"),
            "films_count": L2.degree(node),
        }
        for node, data in L2.nodes(data=True)
        if data.get("type") == "director"
    ]
    df = pd.DataFrame(records)
    if df.empty:
        return df
    return df.sort_values("films_count", ascending=False).head(n).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Company-centric hub report (L3 only)
# ---------------------------------------------------------------------------


def get_top_companies(L3: nx.Graph, n: int = 20) -> pd.DataFrame:
    """Rank production companies by the number of films they produced (degree in L3)."""
    records = [
        {
            "company_id": data.get("raw_id"),
            "name": data.get("name", "Unknown"),
            "films": L3.degree(node),
        }
        for node, data in L3.nodes(data=True)
        if data.get("type") == "company"
    ]
    df = pd.DataFrame(records)
    if df.empty:
        return df
    return df.sort_values("films", ascending=False).head(n).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Hub-type classification across L1 and L2 (actor nodes)
# ---------------------------------------------------------------------------


def classify_actor_hubs(
    L1: nx.Graph,
    L2: nx.Graph,
    top_pct: float = 0.10,
) -> pd.DataFrame:
    """
    For every actor present in L1 or L2, classify as:
      'non-hub'          – hub in 0 layers
      'single-layer hub' – hub in exactly 1 layer
      'multiplex hub'    – hub in both L1 and L2

    Returns a DataFrame with one row per actor.
    """
    hubs_l1 = identify_hubs(L1, top_pct)  # raw int ids
    hubs_l2 = identify_hubs(L2, top_pct)  # compute once (string node ids)
    # Map L2 hubs to raw_ids
    l2_hub_raw_ids = set()
    l2_all_raw_ids = set()
    for node, data in L2.nodes(data=True):
        if data.get("type") == "actor":
            raw_id = data.get("raw_id")
            if raw_id is not None:
                l2_all_raw_ids.add(raw_id)
                if node in hubs_l2:
                    l2_hub_raw_ids.add(raw_id)

    all_actor_ids = set(L1.nodes()) | l2_all_raw_ids

    records = []
    for actor_id in all_actor_ids:
        in_l1_hub = actor_id in hubs_l1
        in_l2_hub = actor_id in l2_hub_raw_ids

        n_layers = int(in_l1_hub) + int(in_l2_hub)
        if n_layers == 0:
            hub_type = "non-hub"
        elif n_layers == 1:
            hub_type = "single-layer hub"
        else:
            hub_type = "multiplex hub"

        name = L1.nodes[actor_id].get("name", "") if actor_id in L1 else ""
        records.append(
            {
                "actor_id": actor_id,
                "name": name,
                "hub_in_L1": in_l1_hub,
                "hub_in_L2": in_l2_hub,
                "hub_type": hub_type,
            }
        )

    df = pd.DataFrame(records)
    return df.sort_values("hub_type").reset_index(drop=True)
