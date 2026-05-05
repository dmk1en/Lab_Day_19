"""GraphRAG Pipeline — Lab Day 19.

Steps:
  1. Extract entity/relation triples from corpus via LLM
  2. Build NetworkX knowledge graph
  3. Visualize graph
  4. Run 20 benchmark questions on both FlatRAG and GraphRAG
  5. Save comparison results
"""
import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

from src.extraction import extract_all_triples
from src.graph_builder import build_graph, save_graph, export_graph_json, get_graph_stats
from src.graphrag import GraphRAG
from src.flat_rag import FlatRAG
from src.visualize import draw_graph

CORPUS_PATH = "data/corpus.txt"
GRAPH_PICKLE = "output/knowledge_graph.gpickle"
GRAPH_JSON = "output/graph_data.json"
RESULTS_JSON = "output/results.json"
GRAPH_IMAGE = "graphs/knowledge_graph.png"

BENCHMARK_QUESTIONS = [
    # Single-hop
    "Who founded OpenAI?",
    "Who is the CEO of Microsoft?",
    "Where is Apple headquartered?",
    "What did Google acquire in 2014?",
    "Who founded Meta (Facebook)?",
    # Multi-hop
    "Which company invested in both OpenAI and Anthropic?",
    "Who cofounded a company with Elon Musk and later became its CEO?",
    "What AI framework was developed by the company that acquired Instagram?",
    "Which company's CEO also leads the parent company Alphabet?",
    "What GPU company's chips are used to train large language models?",
    # Cross-entity reasoning
    "What do OpenAI and Anthropic have in common regarding their founders?",
    "Which tech companies are headquartered in San Francisco?",
    "Who left OpenAI to found Anthropic?",
    "What companies has Elon Musk founded or cofounded?",
    "Which venture capital firm invested in both Apple and Google?",
    # Complex multi-hop
    "What is the connection between Microsoft and the GPT-4 model in Bing?",
    "Who founded DeepMind and what major problem did their system solve?",
    "What is the relationship between Amazon and Anthropic?",
    "Which company developed both PyTorch and the LLaMA language model?",
    "What company did Google acquire that later developed AlphaGo?",
]


def main():
    os.makedirs("output", exist_ok=True)
    os.makedirs("graphs", exist_ok=True)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set — add it to .env")

    client = OpenAI(api_key=api_key)

    # Step 1: Extract triples
    print("=" * 60)
    print("STEP 1: ENTITY & RELATION EXTRACTION")
    print("=" * 60)
    t0 = time.time()
    triples = extract_all_triples(CORPUS_PATH, client)
    extraction_time = time.time() - t0
    print(f"Extraction time: {extraction_time:.1f}s")

    print("\nSample triples:")
    for t in triples[:10]:
        print(f"  {t[0]} --[{t[1]}]--> {t[2]}")

    # Step 2: Build graph
    print("\n" + "=" * 60)
    print("STEP 2: GRAPH CONSTRUCTION")
    print("=" * 60)
    G = build_graph(triples)
    save_graph(G, GRAPH_PICKLE)
    export_graph_json(G, GRAPH_JSON)

    stats = get_graph_stats(G)
    print(f"\nGraph stats: {stats['nodes']} nodes, {stats['edges']} edges")
    print("Top connected nodes:")
    for node, degree in stats["top_nodes"]:
        print(f"  {node}: degree {degree}")

    # Step 3: Visualize
    print("\n" + "=" * 60)
    print("STEP 3: VISUALIZATION")
    print("=" * 60)
    draw_graph(G, GRAPH_IMAGE, title="Tech Company Knowledge Graph — Lab 19")

    # Step 4: Build RAG systems
    print("\n" + "=" * 60)
    print("STEP 4: BUILDING RAG SYSTEMS")
    print("=" * 60)
    print("Building FlatRAG index...")
    flat_rag = FlatRAG(CORPUS_PATH, client)
    print("Building GraphRAG index...")
    graph_rag = GraphRAG(G, client)

    # Step 5: Benchmark
    print("\n" + "=" * 60)
    print("STEP 5: BENCHMARK — 20 QUESTIONS")
    print("=" * 60)
    results = []

    for i, question in enumerate(BENCHMARK_QUESTIONS):
        print(f"\n[{i+1}/20] {question}")
        flat_result = flat_rag.query(question)
        graph_result = graph_rag.query(question)

        row = {
            "id": i + 1,
            "question": question,
            "flat_rag_answer": flat_result["answer"],
            "flat_rag_chunks": flat_result["chunks_used"],
            "graphrag_answer": graph_result["answer"],
            "graphrag_triples": graph_result["triples_used"],
            "graphrag_nodes": graph_result["matched_nodes"],
        }
        results.append(row)

        print(f"  FlatRAG  : {flat_result['answer'][:120]}")
        print(f"  GraphRAG : {graph_result['answer'][:120]}")

    output = {
        "stats": {
            "graph_nodes": stats["nodes"],
            "graph_edges": stats["edges"],
            "total_triples": len(triples),
            "extraction_time_seconds": round(extraction_time, 2),
        },
        "results": results,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"  Graph image  : {GRAPH_IMAGE}")
    print(f"  Results JSON : {RESULTS_JSON}")
    print(f"  Graph pickle : {GRAPH_PICKLE}")
    print("=" * 60)


if __name__ == "__main__":
    main()
