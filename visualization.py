"""
visualization.py
----------------
All publication-quality figures for the multiplex film industry analysis.

Figures produced
----------------
Fig 01  Degree distributions (log-log) for all three layers
Fig 02  Inter-layer degree correlation scatter (L1 vs L2 – actors)
Fig 03  Participation coefficient distribution
Fig 04  Top multiplex actors – stacked degree bar chart
Fig 05  Hub-type breakdown – pie + stacked bar
Fig 06  Community structure sample (L1 subgraph, coloured by community)
Fig 07  Structural properties summary panel
Fig 08  Robustness curves – Actor-Actor layer (L1)
Fig 09  Robustness curves – Company-Film layer (L3)
Fig 10  Company removal cascade on actor-actor connectivity
"""

import os
import warnings

import matplotlib
import networkx as nx
import numpy as np

matplotlib.use("Agg")
from collections import Counter

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

# ── Global style ────────────────────────────────────────────────────────────
PALETTE = ["#4a7c9e", "#7c4a9e", "#4a9e7c", "#e07b39", "#c94040"]
FIG_DIR = "figures"
DPI = 150


def _save(fig, name: str):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


def _style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )


# ── Figure 1 – Degree distributions ─────────────────────────────────────────
def plot_degree_distributions(L1, L2, L3):
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Degree Distributions across Multiplex Layers", fontsize=14, fontweight="bold"
    )

    layers = [
        (L1, "L1 · Actor-Actor", PALETTE[0], None),
        (L2, "L2 · Director-Actor", PALETTE[1], None),
        (L3, "L3 · Company-Film", PALETTE[2], "company"),
    ]

    for ax, (G, title, color, filter_type) in zip(axes, layers):
        if filter_type:
            nodes = [n for n, d in G.nodes(data=True) if d.get("type") == filter_type]
            degrees = [G.degree(n) for n in nodes]
        else:
            degrees = [d for _, d in G.degree()]

        cnt = Counter(degrees)
        xs, ys = zip(*sorted(cnt.items())) if cnt else ([1], [1])
        ax.scatter(xs, ys, color=color, alpha=0.7, s=20, edgecolors="none")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Degree k", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")

        # Power-law fit annotation (filter zeros jointly to keep x/y in sync)
        valid_pairs = [(x, y) for x, y in zip(xs, ys) if x > 0 and y > 0]
        if len(valid_pairs) > 5:
            log_x = np.log10([p[0] for p in valid_pairs])
            log_y = np.log10([p[1] for p in valid_pairs])
            coeffs = np.polyfit(log_x, log_y, 1)
            ax.annotate(
                f"γ ≈ {-coeffs[0]:.2f}",
                xy=(0.65, 0.90),
                xycoords="axes fraction",
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8),
            )

    plt.tight_layout()
    _save(fig, "fig01_degree_distributions.png")


# ── Figure 2 – Inter-layer degree correlation ────────────────────────────────
def plot_interlayer_correlation(x_degrees, y_degrees, r, p_value):
    _style()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        x_degrees, y_degrees, alpha=0.3, s=15, color=PALETTE[0], edgecolors="none"
    )

    if len(x_degrees) > 2:
        m, b = np.polyfit(np.log1p(x_degrees), np.log1p(y_degrees), 1)
        xs_fit = np.linspace(min(x_degrees), max(x_degrees), 200)
        ax.plot(
            xs_fit,
            np.expm1(m * np.log1p(xs_fit) + b),
            color=PALETTE[3],
            lw=2,
            label=f"trend",
        )

    ax.set_xlabel("Degree in L1 (Actor-Actor)", fontsize=12)
    ax.set_ylabel("Degree in L2 (Director-Actor)", fontsize=12)
    sig = (
        "***"
        if p_value < 0.001
        else ("**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns")
    )
    ax.set_title(
        f"Inter-layer Degree Correlation\nPearson r = {r:.3f} {sig}",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=10)
    plt.tight_layout()
    _save(fig, "fig02_interlayer_correlation.png")


# ── Figure 3 – Participation coefficient ────────────────────────────────────
def plot_participation_coefficient(pc_values: dict):
    _style()
    values = [v for v in pc_values.values() if v > 0]
    if not values:
        print("  Skipping Fig 3: no participation data.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Participation Coefficient (Actors across L1 & L2)",
        fontsize=13,
        fontweight="bold",
    )

    axes[0].hist(values, bins=40, color=PALETTE[1], edgecolor="white", alpha=0.85)
    axes[0].axvline(
        np.mean(values),
        color=PALETTE[3],
        lw=2,
        linestyle="--",
        label=f"mean = {np.mean(values):.3f}",
    )
    axes[0].set_xlabel("Participation Coefficient", fontsize=11)
    axes[0].set_ylabel("Number of actors", fontsize=11)
    axes[0].set_title("Distribution", fontsize=12)
    axes[0].legend()

    # CDF
    sorted_v = np.sort(values)
    cdf = np.arange(1, len(sorted_v) + 1) / len(sorted_v)
    axes[1].plot(sorted_v, cdf, color=PALETTE[0], lw=2)
    axes[1].set_xlabel("Participation Coefficient", fontsize=11)
    axes[1].set_ylabel("Cumulative fraction of actors", fontsize=11)
    axes[1].set_title("CDF", fontsize=12)

    plt.tight_layout()
    _save(fig, "fig03_participation_coefficient.png")


# ── Figure 4 – Top multiplex actors ─────────────────────────────────────────
def plot_top_multiplex_actors(top_actors_df):
    _style()
    if top_actors_df.empty:
        return
    df = top_actors_df.head(15).sort_values("multiplex_degree")
    fig, ax = plt.subplots(figsize=(11, 7))
    y = range(len(df))
    ax.barh(
        y,
        df["degree_L1_actor_actor"],
        color=PALETTE[0],
        label="L1 Actor-Actor",
        alpha=0.9,
    )
    ax.barh(
        y,
        df["degree_L2_dir_actor"],
        left=df["degree_L1_actor_actor"],
        color=PALETTE[1],
        label="L2 Director-Actor",
        alpha=0.9,
    )
    ax.set_yticks(list(y))
    ax.set_yticklabels(df["name"].tolist(), fontsize=10)
    ax.set_xlabel("Degree (stacked across layers)", fontsize=11)
    ax.set_title(
        "Top 15 Multiplex Hub Actors\n(combined degree across L1 + L2)",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=10)
    plt.tight_layout()
    _save(fig, "fig04_top_multiplex_actors.png")


# ── Figure 5 – Hub type pie + bar ───────────────────────────────────────────
def plot_hub_classification(hub_df, top_companies_df, top_directors_df):
    _style()
    fig = plt.figure(figsize=(16, 6))
    gs = GridSpec(1, 3, figure=fig, wspace=0.35)

    # -- Pie: actor hub types --
    ax1 = fig.add_subplot(gs[0])
    counts = hub_df["hub_type"].value_counts()
    colors_pie = [PALETTE[4], PALETTE[3], PALETTE[0]]
    wedges, texts, autotexts = ax1.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=colors_pie[: len(counts)],
        startangle=140,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
    )
    for at in autotexts:
        at.set_fontsize(9)
    ax1.set_title(
        "Actor Hub Types\n(top-10 % threshold)", fontsize=12, fontweight="bold"
    )

    # -- Bar: top 10 companies --
    ax2 = fig.add_subplot(gs[1])
    df_c = top_companies_df.head(10).sort_values("films")
    ax2.barh(
        df_c["name"], df_c["films"], color=PALETTE[2], alpha=0.88, edgecolor="white"
    )
    ax2.set_xlabel("Films produced", fontsize=10)
    ax2.set_title("Top 10 Production\nCompanies (L3)", fontsize=12, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=8)

    # -- Bar: top 10 directors --
    ax3 = fig.add_subplot(gs[2])
    df_d = top_directors_df.head(10).sort_values("films_count")
    ax3.barh(
        df_d["name"],
        df_d["films_count"],
        color=PALETTE[1],
        alpha=0.88,
        edgecolor="white",
    )
    ax3.set_xlabel("Actors directed (degree)", fontsize=10)
    ax3.set_title("Top 10 Directors\n(L2 degree)", fontsize=12, fontweight="bold")
    ax3.tick_params(axis="y", labelsize=8)

    plt.suptitle("Multiplex Hub Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "fig05_hub_classification.png")


# ── Figure 6 – Community structure sample ───────────────────────────────────
def plot_community_structure(L1, partition, n_sample=300, seed=42):
    _style()
    if not partition:
        print("  Skipping Fig 6: no community partition available.")
        return

    # Sample the top-degree nodes for a readable visualisation
    top_nodes = sorted(L1.nodes(), key=lambda n: -L1.degree(n))[:n_sample]
    sub = L1.subgraph(top_nodes).copy()

    communities = set(partition.get(n, 0) for n in sub.nodes())
    cmap = plt.cm.get_cmap("tab20", max(len(communities), 2))
    color = [cmap(partition.get(n, 0) % 20) for n in sub.nodes()]

    fig, ax = plt.subplots(figsize=(12, 10))
    pos = nx.spring_layout(sub, seed=seed, k=0.6)
    sizes = [15 + 5 * sub.degree(n) for n in sub.nodes()]
    nx.draw_networkx_nodes(
        sub, pos, node_color=color, node_size=sizes, alpha=0.85, ax=ax
    )
    nx.draw_networkx_edges(sub, pos, alpha=0.12, width=0.5, ax=ax)
    ax.set_title(
        f"Actor-Actor Community Structure\n"
        f"(top-{n_sample} nodes by degree, {len(communities)} communities shown)",
        fontsize=13,
        fontweight="bold",
    )
    ax.axis("off")
    patches = [
        mpatches.Patch(color=cmap(i % 20), label=f"C{i}")
        for i in list(communities)[:10]
    ]
    ax.legend(handles=patches, loc="lower left", fontsize=8, title="Community", ncol=2)
    plt.tight_layout()
    _save(fig, "fig06_community_structure.png")


# ── Figure 7 – Structural properties panel ──────────────────────────────────
def plot_structural_properties(layer_stats: list, redundancy: float, apl: float):
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Structural Properties of the Multiplex Network", fontsize=14, fontweight="bold"
    )

    # Panel A – density comparison
    names = [s["layer"] for s in layer_stats]
    densities = [s.get("density", 0) for s in layer_stats]
    axes[0].bar(names, densities, color=PALETTE[:3], alpha=0.85, edgecolor="white")
    axes[0].set_ylabel("Network Density", fontsize=11)
    axes[0].set_title("Layer Density", fontsize=12)
    axes[0].tick_params(axis="x", rotation=15)

    # Panel B – avg degree comparison
    avg_deg = [s.get("avg_degree", 0) for s in layer_stats]
    axes[1].bar(names, avg_deg, color=PALETTE[:3], alpha=0.85, edgecolor="white")
    axes[1].set_ylabel("Average Degree ⟨k⟩", fontsize=11)
    axes[1].set_title("Average Degree per Layer", fontsize=12)
    axes[1].tick_params(axis="x", rotation=15)

    # Panel C – text panel: key scalar metrics
    axes[2].axis("off")
    info_lines = [
        f"Structural Redundancy (L1∩L2): {redundancy:.3f}",
        f"Est. Avg Path Length (L1 LCC):  {apl:.2f}"
        if apl
        else "Est. Avg Path Length: N/A",
        "",
    ]
    for s in layer_stats:
        info_lines.append(
            f"{s['layer']}\n"
            f"  LCC: {s.get('lcc_fraction', 0):.1%} of nodes\n"
            f"  Components: {s.get('n_components', '?')}"
        )
    axes[2].text(
        0.05,
        0.95,
        "\n".join(info_lines),
        transform=axes[2].transAxes,
        fontsize=10,
        va="top",
        family="monospace",
        bbox=dict(boxstyle="round", fc="#f5f5f5", ec="#cccccc"),
    )
    axes[2].set_title("Key Metrics", fontsize=12)

    plt.tight_layout()
    _save(fig, "fig07_structural_properties.png")


# ── Figure 8 – Robustness curves: Actor-Actor (L1) ──────────────────────────
def plot_robustness_L1(
    targeted_curve, random_curve, percolation_targeted, percolation_random
):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Network Robustness — Actor-Actor Layer (L1)", fontsize=14, fontweight="bold"
    )

    # GCC fraction
    ax = axes[0]
    if targeted_curve:
        fx_t, gcc_t = zip(*[(r[0], r[1]) for r in targeted_curve])
        ax.plot(
            fx_t,
            gcc_t,
            color=PALETTE[4],
            lw=2.5,
            label="Targeted attack",
            marker="o",
            markersize=3,
            markevery=5,
        )
    if random_curve:
        fx_r, gcc_r, std_r = zip(*random_curve)
        ax.plot(fx_r, gcc_r, color=PALETTE[0], lw=2.5, label="Random failure")
        ax.fill_between(
            fx_r,
            [g - s for g, s in zip(gcc_r, std_r)],
            [g + s for g, s in zip(gcc_r, std_r)],
            alpha=0.2,
            color=PALETTE[0],
        )
    if percolation_targeted is not None:
        ax.axvline(
            percolation_targeted,
            color=PALETTE[4],
            lw=1.5,
            linestyle="--",
            label=f"Percolation (targeted) ≈ {percolation_targeted:.2f}",
        )
    if percolation_random is not None:
        ax.axvline(
            percolation_random,
            color=PALETTE[0],
            lw=1.5,
            linestyle=":",
            label=f"Percolation (random) ≈ {percolation_random:.2f}",
        )
    ax.set_xlabel("Fraction of nodes removed", fontsize=11)
    ax.set_ylabel("GCC fraction", fontsize=11)
    ax.set_title("GCC size under attack / failure", fontsize=12)
    ax.legend(fontsize=9)

    # Number of components
    ax2 = axes[1]
    if targeted_curve:
        fx_t, nc_t = zip(*[(r[0], r[2]) for r in targeted_curve])
        ax2.plot(
            fx_t,
            nc_t,
            color=PALETTE[4],
            lw=2.5,
            label="Targeted attack",
            marker="o",
            markersize=3,
            markevery=5,
        )
    ax2.set_xlabel("Fraction of nodes removed", fontsize=11)
    ax2.set_ylabel("Number of connected components", fontsize=11)
    ax2.set_title("Fragmentation under targeted attack", fontsize=12)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    _save(fig, "fig08_robustness_L1.png")


# ── Figure 9 – Robustness curves: Company-Film (L3) ─────────────────────────
def plot_robustness_L3(
    targeted_curve, random_curve, percolation_targeted, percolation_random
):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Network Robustness — Company-Film Layer (L3)", fontsize=14, fontweight="bold"
    )

    ax = axes[0]
    if targeted_curve:
        fx_t, gcc_t = zip(*[(r[0], r[1]) for r in targeted_curve])
        ax.plot(
            fx_t,
            gcc_t,
            color=PALETTE[2],
            lw=2.5,
            label="Targeted attack",
            marker="s",
            markersize=3,
            markevery=5,
        )
    if random_curve:
        fx_r, gcc_r, std_r = zip(*random_curve)
        ax.plot(fx_r, gcc_r, color=PALETTE[3], lw=2.5, label="Random failure")
        ax.fill_between(
            fx_r,
            [g - s for g, s in zip(gcc_r, std_r)],
            [g + s for g, s in zip(gcc_r, std_r)],
            alpha=0.2,
            color=PALETTE[3],
        )
    if percolation_targeted is not None:
        ax.axvline(
            percolation_targeted,
            color=PALETTE[2],
            lw=1.5,
            linestyle="--",
            label=f"Percolation (targeted) ≈ {percolation_targeted:.2f}",
        )
    if percolation_random is not None:
        ax.axvline(
            percolation_random,
            color=PALETTE[3],
            lw=1.5,
            linestyle=":",
            label=f"Percolation (random) ≈ {percolation_random:.2f}",
        )
    ax.set_xlabel("Fraction of nodes removed", fontsize=11)
    ax.set_ylabel("GCC fraction", fontsize=11)
    ax.set_title("GCC size under attack / failure", fontsize=12)
    ax.legend(fontsize=9)

    ax2 = axes[1]
    if targeted_curve:
        fx_t, nc_t = zip(*[(r[0], r[2]) for r in targeted_curve])
        ax2.plot(
            fx_t,
            nc_t,
            color=PALETTE[2],
            lw=2.5,
            label="Targeted attack",
            marker="s",
            markersize=3,
            markevery=5,
        )
    ax2.set_xlabel("Fraction of nodes removed", fontsize=11)
    ax2.set_ylabel("Number of connected components", fontsize=11)
    ax2.set_title("Fragmentation under targeted attack", fontsize=12)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    _save(fig, "fig09_robustness_L3.png")


# ── Figure 11 – Bipartite network layouts: L2 and L3 ────────────────────────
def plot_bipartite_networks(L2, L3, n_top=25, seed=42):
    """
    Draw sampled bipartite network layouts for the Director-Actor (L2) and
    Production Company-Film (L3) layers side by side.

    Sampling strategy
    -----------------
    L2 : top-n_top directors by degree + all their actor neighbours
         (actor set capped at 120 to keep the figure readable)
    L3 : top-n_top companies by degree + all their film neighbours
         (film set capped at 120)
    """
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    fig.suptitle(
        "Bipartite Network Layouts — Director-Actor (L2) and Company-Film (L3)",
        fontsize=14,
        fontweight="bold",
    )

    # ── helper: build & draw a bipartite subgraph ───────────────────────────
    def _draw_bipartite(
        ax,
        G,
        hub_type,
        leaf_type,
        hub_color,
        leaf_color,
        hub_label,
        leaf_label,
        title,
        n_top,
        max_leaves,
    ):
        hub_nodes = sorted(
            [n for n, d in G.nodes(data=True) if d.get("type") == hub_type],
            key=lambda n: -G.degree(n),
        )[:n_top]

        leaf_nodes = set()
        for h in hub_nodes:
            leaf_nodes.update(G.neighbors(h))
        # cap leaves for readability
        if len(leaf_nodes) > max_leaves:
            # keep the leaves with highest degree
            leaf_nodes = set(
                sorted(leaf_nodes, key=lambda n: -G.degree(n))[:max_leaves]
            )

        sub = G.subgraph(list(hub_nodes) + list(leaf_nodes)).copy()
        if sub.number_of_nodes() == 0:
            ax.axis("off")
            return

        pos = nx.bipartite_layout(sub, hub_nodes, align="vertical", scale=2)

        # Node sizes proportional to degree in the full graph
        hub_set = set(hub_nodes)
        node_colors = [hub_color if n in hub_set else leaf_color for n in sub.nodes()]
        node_sizes = [
            120 + 8 * G.degree(n) if n in hub_set else 20 + 2 * G.degree(n)
            for n in sub.nodes()
        ]

        nx.draw_networkx_nodes(
            sub, pos, node_color=node_colors, node_size=node_sizes, alpha=0.85, ax=ax
        )
        nx.draw_networkx_edges(sub, pos, alpha=0.15, width=0.6, ax=ax)

        # Label the hub nodes only
        hub_labels = {
            n: G.nodes[n].get("name", str(n))[:18]
            for n in hub_nodes
            if n in sub.nodes()
        }
        nx.draw_networkx_labels(sub, pos, labels=hub_labels, font_size=6.5, ax=ax)

        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.axis("off")

        legend_handles = [
            mpatches.Patch(color=hub_color, label=f"{hub_label}  (n={len(hub_nodes)})"),
            mpatches.Patch(
                color=leaf_color, label=f"{leaf_label} (n={len(leaf_nodes)})"
            ),
        ]
        ax.legend(handles=legend_handles, loc="lower left", fontsize=9, framealpha=0.85)

    # ── L2: Director-Actor ───────────────────────────────────────────────────
    _draw_bipartite(
        ax=axes[0],
        G=L2,
        hub_type="director",
        leaf_type="actor",
        hub_color=PALETTE[1],
        leaf_color=PALETTE[0],
        hub_label="Directors",
        leaf_label="Actors",
        title=f"Director-Actor (L2)\nTop-{n_top} directors by degree + neighbours",
        n_top=n_top,
        max_leaves=120,
    )

    # ── L3: Company-Film ─────────────────────────────────────────────────────
    _draw_bipartite(
        ax=axes[1],
        G=L3,
        hub_type="company",
        leaf_type="film",
        hub_color=PALETTE[2],
        leaf_color=PALETTE[3],
        hub_label="Companies",
        leaf_label="Films",
        title=f"Production Company-Film (L3)\nTop-{n_top} companies by degree + neighbours",
        n_top=n_top,
        max_leaves=120,
    )

    plt.tight_layout()
    _save(fig, "fig11_bipartite_networks.png")


# ── Figure 10 – Company removal cascade on L1 connectivity ──────────────────
def plot_company_removal_cascade(cascade_curve):
    _style()
    if not cascade_curve:
        print("  Skipping Fig 10: no cascade data.")
        return

    fx, gcc, edges = zip(*cascade_curve)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Production Company Removal Cascade\n(targeted by production volume → impact on Actor-Actor L1)",
        fontsize=13,
        fontweight="bold",
    )

    axes[0].plot(
        fx, gcc, color=PALETTE[4], lw=2.5, marker="o", markersize=3, markevery=5
    )
    axes[0].set_xlabel("Fraction of companies removed (by films produced)", fontsize=11)
    axes[0].set_ylabel("GCC fraction — Actor-Actor (L1)", fontsize=11)
    axes[0].set_title("Connectivity collapse in L1", fontsize=12)
    axes[0].fill_between(fx, gcc, alpha=0.15, color=PALETTE[4])

    axes[1].plot(
        fx, edges, color=PALETTE[3], lw=2.5, marker="s", markersize=3, markevery=5
    )
    axes[1].set_xlabel("Fraction of companies removed (by films produced)", fontsize=11)
    axes[1].set_ylabel("Remaining edges in L1", fontsize=11)
    axes[1].set_title("Edge erosion in Actor-Actor layer", fontsize=12)
    axes[1].fill_between(fx, edges, alpha=0.15, color=PALETTE[3])

    plt.tight_layout()
    _save(fig, "fig10_company_removal_cascade.png")
