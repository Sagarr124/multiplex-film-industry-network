"""
robustness.py
-------------
Network robustness simulations for the multiplex film industry network.

Experiments
-----------
1. Targeted attack     – remove nodes in descending degree order
2. Random failure      – remove nodes in random order (averaged over trials)
3. Company removal     – remove production companies by degree; track how
                         actor-actor (L1) connectivity degrades as company-
                         backed films lose their edges
4. Percolation threshold – the removal fraction at which GCC < 50 % of initial
"""

import random
import copy
import networkx as nx
import numpy as np
from typing import List, Tuple, Optional


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gcc_fraction(G: nx.Graph) -> float:
    """Fraction of nodes in the largest connected component."""
    if G.number_of_nodes() == 0:
        return 0.0
    if nx.is_connected(G):
        return 1.0
    return len(max(nx.connected_components(G), key=len)) / G.number_of_nodes()


def _n_components(G: nx.Graph) -> int:
    return nx.number_connected_components(G) if G.number_of_nodes() > 0 else 0


# ---------------------------------------------------------------------------
# Targeted attack
# ---------------------------------------------------------------------------

def simulate_targeted_attack(
    G: nx.Graph,
    n_steps: int = 50,
) -> List[Tuple[float, float, int]]:
    """
    Iteratively remove the highest-degree node (recalculated after each batch).
    Uses static initial degree ordering for efficiency (common approximation).

    Returns list of (fraction_removed, gcc_fraction, n_components).
    """
    G_work     = G.copy()
    n_initial  = G.number_of_nodes()
    if n_initial == 0:
        return []

    results = [(0.0, _gcc_fraction(G_work), _n_components(G_work))]

    # Pre-sort nodes by initial degree (descending)
    sorted_nodes = sorted(G_work.nodes(), key=lambda n: -G_work.degree(n))
    batch_size   = max(1, n_initial // n_steps)

    for i in range(0, len(sorted_nodes), batch_size):
        batch   = [n for n in sorted_nodes[i : i + batch_size] if n in G_work]
        G_work.remove_nodes_from(batch)
        if G_work.number_of_nodes() == 0:
            results.append((1.0, 0.0, 0))
            break
        f_removed = 1.0 - G_work.number_of_nodes() / n_initial
        results.append((f_removed, _gcc_fraction(G_work), _n_components(G_work)))

    return results


# ---------------------------------------------------------------------------
# Random failure
# ---------------------------------------------------------------------------

def simulate_random_failure(
    G: nx.Graph,
    n_steps: int = 50,
    n_trials: int = 10,
    seed: int = 42,
) -> List[Tuple[float, float, float]]:
    """
    Remove nodes uniformly at random; average GCC over *n_trials* independent
    runs to smooth stochastic variance.

    Returns list of (fraction_removed, avg_gcc_fraction, std_gcc_fraction).
    """
    n_initial = G.number_of_nodes()
    if n_initial == 0:
        return []

    checkpoints = np.linspace(0, 1, n_steps + 1)
    gcc_matrix  = np.zeros((n_trials, n_steps + 1))
    gcc_matrix[:, 0] = _gcc_fraction(G)

    rng = random.Random(seed)
    for trial in range(n_trials):
        G_work = G.copy()
        nodes  = list(G_work.nodes())
        rng.shuffle(nodes)
        batch_size = max(1, n_initial // n_steps)
        step = 1
        for i in range(0, len(nodes), batch_size):
            batch = [n for n in nodes[i : i + batch_size] if n in G_work]
            G_work.remove_nodes_from(batch)
            if step <= n_steps:
                gcc_matrix[trial, step] = (
                    _gcc_fraction(G_work) if G_work.number_of_nodes() > 0 else 0.0
                )
            step += 1

    avg_gcc = gcc_matrix.mean(axis=0)
    std_gcc = gcc_matrix.std(axis=0)
    return list(zip(checkpoints, avg_gcc, std_gcc))


# ---------------------------------------------------------------------------
# Company removal → actor-actor connectivity
# ---------------------------------------------------------------------------

def simulate_company_removal(
    L3: nx.Graph,
    L1: nx.Graph,
    n_steps: int = 50,
) -> List[Tuple[float, float, int]]:
    """
    Remove production companies from L3 in descending degree order (most
    prolific first).  For each removal batch, drop any L1 actor-actor edge
    whose *entire* film list is now wiped out.

    Tracks how actor-actor (L1) connectivity collapses under this cascade.

    Returns list of (fraction_companies_removed, gcc_fraction_L1, n_edges_L1).

    Note: L1 edges must carry a 'movies' attribute (list of movie_id ints)
    as built by network_builder.build_actor_actor_layer.
    """
    # Companies sorted by number of films (degree) — most influential first
    companies = [
        (n, L3.degree(n))
        for n, d in L3.nodes(data=True)
        if d.get("type") == "company"
    ]
    companies.sort(key=lambda x: -x[1])
    n_companies = len(companies)
    if n_companies == 0 or L1.number_of_nodes() == 0:
        return []

    # Map each company node → set of movie_ids it produced
    company_to_movies: dict = {}
    for comp_node, _ in companies:
        film_neighbors = [
            nb for nb in L3.neighbors(comp_node)
            if L3.nodes[nb].get("type") == "film"
        ]
        company_to_movies[comp_node] = {
            L3.nodes[f].get("movie_id") for f in film_neighbors
        }

    G_work       = L1.copy()
    removed_mids: set = set()
    batch_size   = max(1, n_companies // n_steps)
    results      = [(0.0, _gcc_fraction(G_work), G_work.number_of_edges())]

    for i in range(0, n_companies, batch_size):
        batch = companies[i : i + batch_size]
        for comp_node, _ in batch:
            removed_mids.update(company_to_movies.get(comp_node, set()))

        # Remove L1 edges fully covered by removed movies
        to_drop = []
        for u, v, data in G_work.edges(data=True):
            movie_set = set(data.get("movies", []))
            if movie_set and movie_set.issubset(removed_mids):
                to_drop.append((u, v))
            elif movie_set:
                remaining = movie_set - removed_mids
                G_work[u][v]["movies"] = list(remaining)
                G_work[u][v]["weight"] = len(remaining)
        G_work.remove_edges_from(to_drop)

        f_removed = min((i + batch_size) / n_companies, 1.0)
        results.append((f_removed, _gcc_fraction(G_work), G_work.number_of_edges()))

    return results


# ---------------------------------------------------------------------------
# Percolation threshold
# ---------------------------------------------------------------------------

def find_percolation_threshold(
    curve: List[Tuple[float, float, ...]],
    threshold_fraction: float = 0.5,
) -> Optional[float]:
    """
    Return the fraction of nodes removed at which the GCC drops below
    *threshold_fraction* × its initial value.

    curve : list of (fraction_removed, gcc_fraction, ...)
    """
    if not curve:
        return None
    initial_gcc = curve[0][1]
    target      = threshold_fraction * initial_gcc
    for f_removed, gcc, *_ in curve:
        if gcc <= target:
            return f_removed
    return 1.0     # threshold never reached within the simulation

