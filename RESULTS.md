# Lab Day 19 — GraphRAG vs Flat RAG: Results & Deliverables

## Overview

Built a complete GraphRAG pipeline on a Tech Company corpus. Compared knowledge-graph-based retrieval (GraphRAG) against traditional vector chunk retrieval (FlatRAG) across 20 benchmark questions.

---

## Deliverables

| File | Description |
|------|-------------|
| `src/extraction.py` | LLM-powered entity & relation triple extractor |
| `src/graph_builder.py` | NetworkX knowledge graph builder |
| `src/graphrag.py` | GraphRAG query engine (2-hop BFS traversal) |
| `src/flat_rag.py` | FlatRAG query engine (vector similarity search) |
| `src/visualize.py` | Graph visualization using matplotlib |
| `pipeline.py` | End-to-end pipeline orchestrator |
| `output/knowledge_graph.gpickle` | Serialized NetworkX graph |
| `output/graph_data.json` | Graph nodes & edges in JSON |
| `output/results.json` | Full benchmark results |
| `graphs/knowledge_graph.png` | Visual graph image |

---

## Pipeline Steps

```
Corpus (15 paragraphs)
       │
       ▼
[Step 1] Entity & Relation Extraction  ── LLM extracts (subject, relation, object) triples
       │   211 raw → 199 after deduplication   (108.7s)
       ▼
[Step 2] Graph Construction            ── NetworkX MultiDiGraph
       │   157 nodes, 199 edges
       ▼
[Step 3] Visualization                 ── graphs/knowledge_graph.png
       │
       ▼
[Step 4] Index Both Systems            ── FlatRAG: 15 chunks | GraphRAG: 157 nodes
       │
       ▼
[Step 5] Benchmark 20 Questions        ── Side-by-side comparison
```

---

## Knowledge Graph Stats

| Metric | Value |
|--------|-------|
| Nodes | 157 |
| Edges | 199 |
| Total triples extracted | 199 |
| Extraction time | 108.7s |

**Top connected nodes (by degree):**

| Node | Degree |
|------|--------|
| Google | 21 |
| OpenAI | 20 |
| Meta Platforms | 14 |
| Elon Musk | 14 |
| DeepMind | 14 |
| Microsoft | 13 |
| Amazon | 13 |
| NVIDIA | 12 |
| Anthropic | 11 |
| Apple | 11 |

**Sample triples extracted:**
- `Larry Page --[CEO_OF]--> Google`
- `Anthropic --[FOUNDED_BY]--> Daniela Amodei`
- `Microsoft --[ACQUIRED]--> GitHub`
- `Elon Musk --[FOUNDED]--> xAI`
- `Amazon --[INVESTED_IN]--> Anthropic`

---

## Benchmark Results — 20 Questions

| # | Question | FlatRAG | GraphRAG | Winner |
|---|----------|---------|----------|--------|
| 1 | Who founded OpenAI? | Sam Altman, Greg Brockman, Ilya Sutskever, Elon Musk, Wojciech Zaremba | Same 5 founders | Tie |
| 2 | Who is the CEO of Microsoft? | Satya Nadella | Satya Nadella | Tie |
| 3 | Where is Apple headquartered? | Apple Park, Cupertino, California ✓ | Cupertino, California | **FlatRAG** |
| 4 | What did Google acquire in 2014? | DeepMind, ~$500 million ✓ | DeepMind | **FlatRAG** |
| 5 | Who founded Meta (Facebook)? | Zuckerberg, Saverin, McCollum, Moskovitz, Hughes | Same 5 founders | Tie |
| 6 | Which company invested in both OpenAI and Anthropic? | *Not found* ✗ | **Amazon** ✓ | **GraphRAG** |
| 7 | Who cofounded a company with Elon Musk and later became its CEO? | *Not found* ✗ | **Sam Altman / OpenAI** ✓ | **GraphRAG** |
| 8 | What AI framework was developed by the company that acquired Instagram? | PyTorch ✓ | LLaMA ✗ | **FlatRAG** |
| 9 | Which company's CEO also leads Alphabet? | Sundar Pichai (Google + Alphabet) ✓ | Sundar Pichai / Alphabet | Tie |
| 10 | What GPU company trains large language models? | NVIDIA ✓ | *Not found* ✗ | **FlatRAG** |
| 11 | What do OpenAI and Anthropic have in common re: founders? | Amodei siblings left OpenAI to found Anthropic ✓ | General AI safety answer ✗ | **FlatRAG** |
| 12 | Which tech companies are HQ'd in San Francisco? | *Not found* | *Not found* | Both fail |
| 13 | Who left OpenAI to found Anthropic? | Dario & Daniela Amodei ✓ | *Not found* ✗ | **FlatRAG** |
| 14 | What companies has Elon Musk founded or cofounded? | Zip2, X.com, SpaceX, xAI (4) | OpenAI, xAI, SpaceX, Tesla, Zip2, X.com (6) ✓ | **GraphRAG** |
| 15 | Which VC invested in both Apple and Google? | Sequoia Capital | Sequoia Capital | Tie |
| 16 | Connection between Microsoft and GPT-4 in Bing? | GPT-4 integrated into Bing 2023 ✓ | *Not found* ✗ | **FlatRAG** |
| 17 | Who founded DeepMind and what did AlphaFold solve? | Hassabis, Legg, Suleyman / protein folding | Same answer | Tie |
| 18 | Relationship between Amazon and Anthropic? | $4B investment in 2023 | INVESTED IN + $4B | Tie |
| 19 | Which company made PyTorch and LLaMA? | Meta Platforms | Meta Platforms | Tie |
| 20 | What did Google acquire that developed AlphaGo? | DeepMind | DeepMind | Tie |

---

## Score Summary

| System | Wins | Ties | Losses |
|--------|------|------|--------|
| FlatRAG | 7 | 9 | 4 |
| GraphRAG | 4 | 9 | 7 |

---

## Analysis

### GraphRAG strengths — multi-hop relational queries

GraphRAG excels when the answer requires connecting **multiple entities** through graph traversal:

- **Q6** (Amazon invested in both OpenAI AND Anthropic): Required finding a shared investor node across two entities — impossible for single-chunk retrieval.
- **Q7** (cofounder → CEO): Traced the `COFOUNDED` + `CEO_OF` edge chain through Elon Musk's neighborhood.
- **Q14** (all Elon Musk companies): BFS from single node yielded 6 companies vs FlatRAG's 4.

### FlatRAG strengths — dense factual detail

FlatRAG retains **fine-grained facts** from source text that triple extraction loses:

- **Q4**: Captured "$500 million" acquisition price — not in any extracted triple.
- **Q8**: Correctly traced Meta → Instagram → PyTorch; GraphRAG anchored on wrong node.
- **Q10**: Found NVIDIA/LLM connection from contextual paragraph; GraphRAG missed due to sparse node neighborhood.

### Shared failure — Q12

Neither system answered "Which tech companies are HQ'd in San Francisco?" — corpus doesn't contain that data. Not a retrieval failure, a **coverage gap**.

### Root cause of GraphRAG misses

| Miss | Cause |
|------|-------|
| Q8 (PyTorch) | BFS started from `Instagram` node, not `Meta` — traversal didn't reach `PyTorch` |
| Q10 (NVIDIA) | `A100 GPU` node weakly connected; relation to LLM training not explicitly extracted |
| Q13 (Anthropic founders) | `LEFT_OPENAI` relation not extracted from corpus |

---

## Key Takeaways

1. **GraphRAG > FlatRAG** for queries spanning multiple entities (investment relationships, founder chains, company portfolios).
2. **FlatRAG > GraphRAG** for dense factual detail (prices, dates) preserved in raw text but lost in triple extraction.
3. **Hybrid approach** (graph traversal + vector rerank) would outperform either alone.
4. **Triple extraction quality** is the ceiling for GraphRAG — missed relations = missed answers.
5. **Deduplication matters**: 211 raw → 199 unique triples; 6% reduction prevents graph noise.
