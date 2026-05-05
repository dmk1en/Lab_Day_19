"""Module 2: Knowledge Graph Construction using NetworkX."""
import json
import pickle
from typing import List, Tuple

import networkx as nx


def build_graph(triples: List[Tuple[str, str, str]]) -> nx.MultiDiGraph:
    """Build directed multigraph from (subject, relation, object) triples."""
    G = nx.MultiDiGraph()
    for subj, rel, obj in triples:
        G.add_node(subj)
        G.add_node(obj)
        G.add_edge(subj, obj, relation=rel)
    print(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def save_graph(G: nx.MultiDiGraph, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(G, f)
    print(f"Graph saved to {path}")


def load_graph(path: str) -> nx.MultiDiGraph:
    with open(path, "rb") as f:
        return pickle.load(f)


def export_graph_json(G: nx.MultiDiGraph, path: str) -> None:
    data = {
        "nodes": list(G.nodes()),
        "edges": [
            {"source": u, "target": v, "relation": d.get("relation", "")}
            for u, v, d in G.edges(data=True)
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Graph exported to {path}")


def get_graph_stats(G: nx.MultiDiGraph) -> dict:
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "top_nodes": sorted(G.degree(), key=lambda x: x[1], reverse=True)[:10],
    }
