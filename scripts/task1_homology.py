"""Task 1: sequence homology network and clustering comparison."""
from pathlib import Path
import random
import igraph as ig
import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def run_homology_analysis(
    sequences_path: str | Path = "sequences.txt",
    output_path: str | Path = "homology_network.png",
) -> dict:
    """Build a homology network and print its topology and cluster comparison."""
    sequences_path = Path(sequences_path)
    sequences = [
        line.strip()
        for line in sequences_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not sequences:
        raise ValueError(f"No sequences found in {sequences_path}")

    aligner = PairwiseAligner()
    aligner.mode = "global"
    score_matrix = np.zeros((len(sequences), len(sequences)))
    for i in range(len(sequences)):
        for j in range(i, len(sequences)):
            score = aligner.score(sequences[i], sequences[j])
            score_matrix[i, j] = score
            score_matrix[j, i] = score

    threshold = np.percentile(score_matrix[score_matrix > 0], 75)
    edges = []
    weights = []
    for i in range(len(sequences)):
        for j in range(i + 1, len(sequences)):
            if score_matrix[i, j] > threshold:
                edges.append((i, j))
                weights.append(score_matrix[i, j])

    graph = ig.Graph(n=len(sequences), edges=edges, directed=False)
    graph.es["weight"] = weights
    partition = graph.community_multilevel(weights=graph.es["weight"])
    graph.vs["community"] = partition.membership

    distance_matrix = np.max(score_matrix) - score_matrix
    condensed_dist = distance_matrix[np.triu_indices(len(sequences), k=1)]
    linkage_matrix = linkage(condensed_dist, method="average")
    community_count = len(partition)
    clusters = fcluster(linkage_matrix, community_count, criterion="maxclust")
    ari_score = adjusted_rand_score(graph.vs["community"], clusters)
    print(f"Adjusted Rand Index (Communities vs Clusters): {ari_score:.4f}")

    palette = ig.ClusterColoringPalette(community_count)
    graph.vs["color"] = [palette.get(m) for m in graph.vs["community"]]
    degrees = graph.degree()
    graph.vs["size"] = 10 + 2 * pd.qcut(
        degrees, 8, labels=False, duplicates="drop"
    )
    graph.es["color"] = "#99999933"
    for edge in graph.es:
        if (
            partition.membership[edge.source]
            == partition.membership[edge.target]
        ):
            edge["color"] = graph.vs[edge.source]["color"]

    ig.plot(
        graph,
        vertex_size=graph.vs["size"],
        vertex_color=graph.vs["color"],
        edge_color=graph.es["color"],
        edge_width=[weight / max(weights) * 2 for weight in weights],
        layout=graph.layout_kamada_kawai(),
        target=str(output_path),
    )

    properties = {
        "Number of Nodes": graph.vcount(),
        "Number of Edges": graph.ecount(),
        "Graph Density": graph.density(),
        "Global Clustering Coefficient": graph.transitivity_undirected(),
        "Average Path Length": graph.average_path_length(),
        "Number of Communities": community_count,
        "Modularity": partition.modularity,
    }
    topology = pd.DataFrame(
        list(properties.items()), columns=["Property", "Value"]
    )
    print(topology.to_markdown(index=False))
    return properties


def main() -> None:
    ig.set_random_number_generator(random.Random(42))
    output = PROJECT_ROOT / "results" / "homology_network.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    run_homology_analysis(
        PROJECT_ROOT / "data" / "sequences.txt",
        output,
    )


if __name__ == "__main__":
    main()
