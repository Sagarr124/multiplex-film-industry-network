"""
main.py
-------
Orchestrator for the Multiplex Film Industry Network Analysis.

Research Question:
  "Is the film industry decentralised or controlled by multiplex hubs?"

Pipeline
--------
1. Load & preprocess TMDB data
2. Build three network layers (L1, L2, L3)
3. Compute multiplex metrics (degree, participation coefficient, inter-layer correlation)
4. Identify and classify hubs
5. Run structural analysis (clustering, APL, communities, redundancy)
6. Simulate robustness (targeted attack, random failure, company removal cascade)
7. Generate all figures
8. Print summary
"""

import time
import warnings

warnings.filterwarnings("ignore")

# ── Module imports ────────────────────────────────────────────────────────────
from data_loader import get_dataset_summary, load_and_preprocess
from hub_analysis import (
    classify_actor_hubs,
    get_top_actors_multiplex,
    get_top_companies,
    get_top_directors,
)
from metrics import (
    compute_edge_overlap,
    compute_interlayer_degree_correlation,
    compute_layer_statistics,
    compute_multiplex_degree,
    compute_participation_coefficient,
)
from network_builder import (
    build_actor_actor_layer,
    build_company_film_layer,
    build_director_actor_layer,
    get_layer_stats,
)
from robustness import (
    find_percolation_threshold,
    simulate_company_removal,
    simulate_random_failure,
    simulate_targeted_attack,
)
from structural_analysis import (
    compute_avg_clustering,
    compute_avg_path_length_sampled,
    compute_structural_redundancy,
    detect_communities,
    project_L2_to_actor_actor,
)
from visualization import (
    plot_bipartite_networks,
    plot_community_structure,
    plot_company_removal_cascade,
    plot_degree_distributions,
    plot_hub_classification,
    plot_interlayer_correlation,
    plot_participation_coefficient,
    plot_robustness_L1,
    plot_robustness_L3,
    plot_structural_properties,
    plot_top_multiplex_actors,
)

# ── Helpers ───────────────────────────────────────────────────────────────────


def _section(title: str):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def _elapsed(t0: float) -> str:
    s = time.time() - t0
    return f"{int(s // 60)}m {s % 60:.1f}s"


# ── Main pipeline ─────────────────────────────────────────────────────────────


def main():
    t_global = time.time()

    # ── 1. Load data ──────────────────────────────────────────────────────────
    _section("1 / 8  Loading & preprocessing data")
    df = load_and_preprocess()
    get_dataset_summary(df)

    # ── 2. Build layers ───────────────────────────────────────────────────────
    _section("2 / 8  Building multiplex network layers")
    L1 = build_actor_actor_layer(df)
    L2 = build_director_actor_layer(df)
    L3 = build_company_film_layer(df)

    stats_L1 = get_layer_stats(L1, "L1·Actor-Actor")
    stats_L2 = get_layer_stats(L2, "L2·Director-Actor")
    stats_L3 = get_layer_stats(L3, "L3·Company-Film")

    # ── 3. Metrics ────────────────────────────────────────────────────────────
    _section("3 / 8  Computing multiplex metrics")

    # Shared actor nodes: raw int ids present in L1 and also in L2 as act_<id>
    l2_actor_raw_ids = {
        d["raw_id"]
        for _, d in L2.nodes(data=True)
        if d.get("type") == "actor" and d.get("raw_id") is not None
    }
    shared_actors = set(L1.nodes()) & l2_actor_raw_ids

    # Build a degree-lookup for L2 keyed by raw actor id for the correlation
    l2_by_raw = {
        d["raw_id"]: L2.degree(n)
        for n, d in L2.nodes(data=True)
        if d.get("type") == "actor" and d.get("raw_id") is not None
    }

    # Participation coefficient over {L1, L2} using raw-id-keyed dicts
    class _RawDegreeView:
        """Wraps L2 so that G.degree(raw_int_id) works for PC computation."""

        def __init__(self, mapping):
            self._m = mapping

        def degree(self, n):
            return self._m.get(n, 0)

        def __contains__(self, n):
            return n in self._m

    layers_for_pc = {"L1": L1, "L2": _RawDegreeView(l2_by_raw)}
    pc_values = compute_participation_coefficient(layers_for_pc, shared_actors)
    print(f"  Participation coefficient computed for {len(pc_values):,} shared actors.")

    # Inter-layer degree correlation — use raw-id degree lookup for L2
    from scipy.stats import pearsonr as _pearsonr

    x_deg, y_deg = [], []
    for actor_id in shared_actors:
        d1 = L1.degree(actor_id) if actor_id in L1 else 0
        d2 = l2_by_raw.get(actor_id, 0)
        if d1 > 0 or d2 > 0:
            x_deg.append(d1)
            y_deg.append(d2)
    if len(x_deg) >= 3:
        r, p_value = _pearsonr(x_deg, y_deg)
        r, p_value = float(r), float(p_value)
    else:
        r, p_value = 0.0, 1.0
    print(
        f"  Inter-layer Pearson r = {r:.4f}  (p = {p_value:.2e},  n = {len(x_deg):,})"
    )

    # Build L2 projection early so edge overlap uses raw actor ids
    print("  Building L2 projection for edge-overlap metric …")
    L2_proj = project_L2_to_actor_actor(L2)

    # Edge overlap between L1 and L2_proj (both keyed by raw actor ids)
    overlap = compute_edge_overlap(L1, L2_proj, shared_actors)
    print(f"  Edge overlap L1 ∩ L2-proj  = {overlap:.4f}")

    layer_stats_list = [
        compute_layer_statistics(L1, "L1·Actor-Actor"),
        compute_layer_statistics(L2, "L2·Director-Actor"),
        compute_layer_statistics(L3, "L3·Company-Film"),
    ]

    # ── 4. Hub analysis ───────────────────────────────────────────────────────
    _section("4 / 8  Hub identification & classification")
    top_actors = get_top_actors_multiplex(L1, L2, n=20)
    top_directors = get_top_directors(L2, n=20)
    top_companies = get_top_companies(L3, n=20)
    hub_df = classify_actor_hubs(L1, L2)

    hub_counts = hub_df["hub_type"].value_counts()
    print(f"  Hub classification:\n{hub_counts.to_string()}\n")
    if not top_actors.empty:
        print("  Top-5 multiplex actors:")
        print(top_actors[["name", "multiplex_degree"]].head(5).to_string(index=False))

    # ── 5. Structural analysis ────────────────────────────────────────────────
    _section("5 / 8  Structural analysis")
    # L2_proj already built in section 3; reuse it here
    redundancy = compute_structural_redundancy(L1, L2_proj)
    print(f"  Structural redundancy (L1 ∩ L2-proj): {redundancy:.4f}")

    avg_clust = compute_avg_clustering(L1)
    print(
        f"  Average clustering (L1): {avg_clust:.4f}"
        if avg_clust
        else "  Clustering: N/A"
    )

    print("  Computing sampled APL (may take ~30 s) …")
    apl = compute_avg_path_length_sampled(L1, sample_size=300)
    print(f"  Est. average path length (L1 LCC): {apl:.4f}" if apl else "  APL: N/A")

    print("  Detecting communities (L1) …")
    partition, modularity = detect_communities(L1)

    # ── 6. Robustness simulations ─────────────────────────────────────────────
    _section("6 / 8  Robustness simulations")

    print("  L1 targeted attack …")
    l1_targeted = simulate_targeted_attack(L1, n_steps=50)
    print("  L1 random failure  …")
    l1_random = simulate_random_failure(L1, n_steps=50, n_trials=5)
    perc_l1_t = find_percolation_threshold(l1_targeted)
    perc_l1_r = find_percolation_threshold([(r[0], r[1]) for r in l1_random])

    print("  L3 targeted attack …")
    l3_targeted = simulate_targeted_attack(L3, n_steps=50)
    print("  L3 random failure  …")
    l3_random = simulate_random_failure(L3, n_steps=50, n_trials=5)
    perc_l3_t = find_percolation_threshold(l3_targeted)
    perc_l3_r = find_percolation_threshold([(r[0], r[1]) for r in l3_random])

    print("  Company removal cascade …")
    cascade = simulate_company_removal(L3, L1, n_steps=50)

    # ── 7. Visualisations ─────────────────────────────────────────────────────
    _section("7 / 8  Generating figures")
    plot_degree_distributions(L1, L2, L3)
    plot_interlayer_correlation(x_deg, y_deg, r, p_value)
    plot_participation_coefficient(pc_values)
    plot_top_multiplex_actors(top_actors)
    plot_hub_classification(hub_df, top_companies, top_directors)
    plot_community_structure(L1, partition)
    plot_structural_properties(layer_stats_list, redundancy, apl or 0)
    plot_robustness_L1(l1_targeted, l1_random, perc_l1_t, perc_l1_r)
    plot_robustness_L3(l3_targeted, l3_random, perc_l3_t, perc_l3_r)
    plot_company_removal_cascade(cascade)
    plot_bipartite_networks(L2, L3)

    # ── 8. Summary ───────────────────────────────────────────────────
    _section("8 / 8  Summary")

    multiplex_hub_count = hub_counts.get("multiplex hub", 0)
    single_hub_count = hub_counts.get("single-layer hub", 0)
    total_actors = len(hub_df)
    pct_multiplex = 100 * multiplex_hub_count / total_actors if total_actors else 0

    verdict = (
        "CENTRALISED — a small elite of multiplex hubs dominates connectivity."
        if pct_multiplex > 2
        else "DECENTRALISED — no dominant cross-layer hub structure detected."
    )

    print(f"""
Research Question: Is the film industry decentralised or controlled by multiplex hubs?

Key findings
------------
  Inter-layer correlation (r)  : {r:.4f}  {"(significant)" if p_value < 0.05 else "(not significant)"}
  Structural redundancy        : {redundancy:.4f}
  Multiplex hubs (actors)      : {multiplex_hub_count:,} / {total_actors:,}  ({pct_multiplex:.1f}%)
  Percolation threshold L1     : {perc_l1_t:.2f}  (targeted) vs {perc_l1_r:.2f}  (random)

Answer: {verdict}

Figures saved to: figures/
Total runtime   : {_elapsed(t_global)}
""")


if __name__ == "__main__":
    main()
