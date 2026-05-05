"""Module 5: Graph Visualization using Matplotlib."""
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw_graph(G: nx.MultiDiGraph, output_path: str, title: str = "Knowledge Graph") -> None:
    """Draw and save graph image."""
    fig, ax = plt.subplots(1, 1, figsize=(20, 16))

    UG = G.to_undirected()
    pos = nx.spring_layout(UG, k=3, seed=42)

    nx.draw_networkx_nodes(G, pos, node_size=800, node_color="steelblue", alpha=0.9, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=7, font_color="white", font_weight="bold", ax=ax)
    nx.draw_networkx_edges(
        G, pos,
        edge_color="gray",
        arrows=True,
        arrowsize=10,
        width=0.8,
        alpha=0.6,
        ax=ax,
        connectionstyle="arc3,rad=0.1",
    )
    edge_labels = {(u, v): d.get("relation", "") for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=5, ax=ax)

    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Graph image saved to {output_path}")
