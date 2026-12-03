# Multiplex Film Industry Network Analysis

This project builds and analyzes a multiplex network of people, films, and production companies using the bundled TMDB 5000 Movies and Credits CSV files. It explores the question:

> **Is the film industry decentralized, or controlled by multiplex hubs?**

Run the pipeline to calculate network statistics, simulate network failures, print a summary to the terminal, and generate figures in `figures/`.

## What the analysis models

The analysis constructs three undirected graph layers with NetworkX:

| Layer | Nodes | Edges | Edge information |
| --- | --- | --- | --- |
| **L1: Actor–Actor** | Actors, identified by TMDB IDs | Two actors are connected if they appeared in the same film | `weight` counts shared films; `movies` stores their IDs |
| **L2: Director–Actor** | Directors (`dir_<id>`) and actors (`act_<id>`) | A director is connected to actors they directed | `weight` counts shared films; `movies` stores their IDs |
| **L3: Company–Film** | Production companies (`comp_<id>`) and films (`film_<id>`) | A company is connected to films it produced | Unweighted; film nodes include revenue and vote-average attributes |

For L1 and L2, only the first ten billed cast members of each film are used. L3 includes the production companies listed for each film. For metrics that compare actor connectivity between L1 and L2, the director–actor layer is projected into an actor–actor graph: two actors are connected in that projection if they share a director.

## Analysis

The pipeline runs these stages:

1. **Load and preprocess data:** Parse JSON-like columns from the CSV files, join movies to credits by movie ID, discard films with no cast, and extract directors from crew records.
2. **Build the three network layers:** Construct L1, L2, and L3 as described above.
3. **Measure connectivity across layers:** Calculate degree, actor participation coefficients across L1 and L2, Pearson correlation of actor degrees, and the overlap between L1 edges and the L2 actor projection.
4. **Identify hubs:** Rank actors, directors, and companies by degree. A node is a hub at or above the 90th-percentile degree threshold in its layer. Actor classifications compare their hub status in L1 and L2; the L2 threshold is calculated from the degrees of both actor and director nodes.
5. **Analyze structure:** Calculate layer statistics, L1 clustering, an estimated average shortest-path length in the largest connected component, community assignments, and structural redundancy between L1 and the L2 projection.
6. **Simulate robustness:** Compare targeted node removal with random failure in L1 and L3, estimate percolation thresholds, and model how removing companies can remove actor-to-actor connections when all films supporting an edge have been removed.
7. **Generate figures and print a summary:** Save plots under `figures/` and print computed metrics and a heuristic centralized/decentralized verdict.

The participation coefficient describes how evenly an actor's degree is distributed across L1 and L2 (zero means all connections are in one layer; values closer to one mean a more even split). Inter-layer correlation is Pearson's correlation of actor degrees; fully isolated actors are excluded.

The verdict is a simple project-level heuristic: it reports “centralised” when multiplex hubs make up more than 2% of the actor classifications, and “decentralised” otherwise. It is not a causal claim about the film industry.

## Requirements

- Python with `pip`
- `pandas`
- `networkx`
- `numpy`
- `scipy`
- `matplotlib`

Install the required packages from the repository root:

```bash
python -m pip install pandas networkx numpy scipy matplotlib
```

Community detection uses `python-louvain` when it is installed. If it is unavailable, the code uses NetworkX label-propagation communities instead. Install the optional package to enable Louvain:

```bash
python -m pip install python-louvain
```

No API keys or external data downloads are required to run the bundled dataset.

## Run

From the repository root, run:

```bash
python main.py
```

The CSV paths default to `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in the current working directory. The loader also accepts alternative paths when called directly:

```python
from data_loader import load_and_preprocess

films = load_and_preprocess("path/to/movies.csv", "path/to/credits.csv")
```

It prints progress and analysis results to the terminal and creates the `figures/` directory if needed. The pipeline does not export analysis tables; running it again replaces generated images with the same filenames.

## Generated figures

The pipeline writes these PNGs to `figures/`:

| File | Contents |
| --- | --- |
| `fig01_degree_distributions.png` | Degree distributions across L1, L2, and L3 |
| `fig02_interlayer_correlation.png` | Actor-degree correlation between L1 and L2 |
| `fig03_participation_coefficient.png` | Actor participation-coefficient distribution |
| `fig04_top_multiplex_actors.png` | Highest combined-degree actors in L1 and L2 |
| `fig05_hub_classification.png` | Actor hub categories and top companies and directors |
| `fig06_community_structure.png` | Sample of high-degree L1 actors colored by community |
| `fig07_structural_properties.png` | Layer statistics, redundancy, and estimated path length |
| `fig08_robustness_L1.png` | Targeted-attack and random-failure results for L1 |
| `fig09_robustness_L3.png` | Targeted-attack and random-failure results for L3 |
| `fig10_company_removal_cascade.png` | Effect of company removal on L1 connectivity |
| `fig11_bipartite_networks.png` | Visual samples of the L2 and L3 bipartite networks |

Some figures may be skipped if their input data is empty (for example, the participation-coefficient or community plots).

## Repository map

| File | Purpose |
| --- | --- |
| `main.py` | Runs the end-to-end analysis and prints the final summary |
| `data_loader.py` | Reads, parses, joins, and summarizes the CSV data |
| `network_builder.py` | Constructs graph layers and layer statistics |
| `metrics.py` | Computes degree, participation, correlation, overlap, and layer metrics |
| `hub_analysis.py` | Ranks and classifies actor, director, and company hubs |
| `structural_analysis.py` | Computes structural metrics, detects communities, and projects L2 |
| `robustness.py` | Runs network-removal and percolation simulations |
| `visualization.py` | Generates and saves the figures |
| `tmdb_5000_movies.csv` | Bundled movie metadata, including production companies |
| `tmdb_5000_credits.csv` | Bundled cast and crew records |

## Interpretation and limitations

- The results describe this dataset and its modeling choices; they should not be treated as a complete or current census of the film industry.
- Limiting actor-based layers to the top ten billed cast members omits other cast members and may affect measured connectivity and hub rankings.
- L2 is bipartite, and its actor–actor projection represents shared directors, not co-starring. Edge overlap and redundancy compare that projection with L1.
- The sampled average path length is an estimate based on sampled source nodes in L1's largest connected component.
- Targeted attacks use the nodes' initial degree ordering as an efficiency approximation. The main pipeline uses 50 removal steps for these simulations and averages random-failure curves over five trials.
- A percolation threshold is the removal fraction at which the largest connected component (GCC) first falls to half or less of its initial fraction.
- Community detection may use Louvain or NetworkX label propagation, so assignments can differ by installed packages and algorithm behavior.
- The source repository does not specify a data or code license. Check the dataset's original terms before redistributing the bundled CSV files or derived material.
