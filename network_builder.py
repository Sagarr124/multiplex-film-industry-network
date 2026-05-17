"""
network_builder.py
------------------
Construct the three multiplex network layers from the merged TMDB DataFrame.

Layer 1 – Actor-Actor (L1)
    Nodes  : actors  (TMDB actor id, integer)
    Edges  : co-starred in at least one film
    Weight : number of shared films
    Edge attr 'movies': list of movie_id integers (for robustness simulation)

Layer 2 – Director-Actor (L2)  [bipartite]
    Nodes  : directors ("dir_{id}") and actors ("act_{id}")
    Edges  : director worked with actor in at least one film
    Weight : number of shared films

Layer 3 – Company-Film (L3)  [bipartite]
    Nodes  : companies ("comp_{id}") and films ("film_{id}")
    Edges  : company produced the film  (unweighted)
"""

import networkx as nx
from itertools import combinations
import pandas as pd


# ---------------------------------------------------------------------------
# Layer 1: Actor – Actor
# ---------------------------------------------------------------------------

def build_actor_actor_layer(df: pd.DataFrame, top_n: int = 10) -> nx.Graph:
    """
    Co-starring network.  For each film, every pair among the top-*top_n*
    billed actors receives (or increments) a weighted edge.
    """
    print(f"Building Layer 1 — Actor-Actor (top {top_n} cast per film) …")
    G = nx.Graph()

    for _, row in df.iterrows():
        movie_id = int(row["id"])
        cast = row["cast"][:top_n]

        for actor in cast:
            if not G.has_node(actor["id"]):
                G.add_node(actor["id"], name=actor["name"], type="actor")

        for a1, a2 in combinations(cast, 2):
            u, v = a1["id"], a2["id"]
            if G.has_edge(u, v):
                G[u][v]["weight"] += 1
                G[u][v]["movies"].append(movie_id)
            else:
                G.add_edge(u, v, weight=1, movies=[movie_id])

    print(f"  Nodes: {G.number_of_nodes():,}   Edges: {G.number_of_edges():,}")
    return G


# ---------------------------------------------------------------------------
# Layer 2: Director – Actor  (bipartite)
# ---------------------------------------------------------------------------

def build_director_actor_layer(df: pd.DataFrame, top_n: int = 10) -> nx.Graph:
    """
    Bipartite graph linking each director to the actors they directed.
    Director nodes are prefixed "dir_"; actor nodes are prefixed "act_".
    The raw numeric TMDB id is stored as node attribute 'raw_id'.
    """
    print(f"Building Layer 2 — Director-Actor (top {top_n} cast per film) …")
    G = nx.Graph()

    for _, row in df.iterrows():
        movie_id = int(row["id"])
        directors = row["directors"]       # list of {id, name}
        cast      = row["cast"][:top_n]    # list of cast dicts

        if not directors or not cast:
            continue

        for d in directors:
            d_node = f"dir_{d['id']}"
            if not G.has_node(d_node):
                G.add_node(d_node, name=d["name"], type="director", raw_id=d["id"])

        for a in cast:
            a_node = f"act_{a['id']}"
            if not G.has_node(a_node):
                G.add_node(a_node, name=a["name"], type="actor", raw_id=a["id"])

        for d in directors:
            d_node = f"dir_{d['id']}"
            for a in cast:
                a_node = f"act_{a['id']}"
                if G.has_edge(d_node, a_node):
                    G[d_node][a_node]["weight"] += 1
                    G[d_node][a_node]["movies"].append(movie_id)
                else:
                    G.add_edge(d_node, a_node, weight=1, movies=[movie_id])

    n_directors = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "director")
    n_actors    = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "actor")
    print(f"  Nodes: {G.number_of_nodes():,} ({n_directors:,} dirs + {n_actors:,} actors)   "
          f"Edges: {G.number_of_edges():,}")
    return G


# ---------------------------------------------------------------------------
# Layer 3: Company – Film  (bipartite)
# ---------------------------------------------------------------------------

def build_company_film_layer(df: pd.DataFrame) -> nx.Graph:
    """
    Bipartite graph linking production companies to the films they produced.
    Company nodes: "comp_{id}",  film nodes: "film_{movie_id}".
    Film node carries revenue and vote_average as attributes.
    """
    print("Building Layer 3 — Company-Film …")
    G = nx.Graph()

    for _, row in df.iterrows():
        movie_id   = int(row["id"])
        film_node  = f"film_{movie_id}"

        G.add_node(
            film_node,
            name         = row["movie_title"],
            type         = "film",
            movie_id     = movie_id,
            revenue      = float(row.get("revenue", 0) or 0),
            vote_average = float(row.get("vote_average", 0) or 0),
        )

        for company in row["production_companies"]:
            comp_node = f"comp_{company['id']}"
            if not G.has_node(comp_node):
                G.add_node(comp_node, name=company["name"], type="company",
                           raw_id=company["id"])
            G.add_edge(film_node, comp_node)

    n_comp  = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "company")
    n_films = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "film")
    print(f"  Nodes: {G.number_of_nodes():,} ({n_comp:,} companies + {n_films:,} films)   "
          f"Edges: {G.number_of_edges():,}")
    return G


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def get_largest_component(G: nx.Graph) -> nx.Graph:
    """Return a copy of the largest connected component."""
    if G.number_of_nodes() == 0:
        return G.copy()
    nodes = max(nx.connected_components(G), key=len)
    return G.subgraph(nodes).copy()


def get_layer_stats(G: nx.Graph, name: str) -> dict:
    """Return a dictionary of basic statistics for a network layer."""
    if G.number_of_nodes() == 0:
        return {"layer": name}
    degrees = [d for _, d in G.degree()]
    lcc     = get_largest_component(G)
    return {
        "layer":         name,
        "nodes":         G.number_of_nodes(),
        "edges":         G.number_of_edges(),
        "avg_degree":    sum(degrees) / len(degrees),
        "max_degree":    max(degrees),
        "density":       nx.density(G),
        "lcc_size":      lcc.number_of_nodes(),
        "lcc_fraction":  lcc.number_of_nodes() / G.number_of_nodes(),
        "n_components":  nx.number_connected_components(G),
    }

