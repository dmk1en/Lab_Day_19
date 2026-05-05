"""Module 3: GraphRAG — 2-hop graph traversal + LLM answering."""
import json
import re
from typing import List, Set, Tuple

import networkx as nx
from openai import OpenAI


class GraphRAG:
    def __init__(self, G: nx.MultiDiGraph, client: OpenAI):
        self.G = G
        self.client = client
        self._node_index = {n.lower(): n for n in G.nodes()}

    def _find_node(self, entity: str) -> str | None:
        key = entity.lower()
        if key in self._node_index:
            return self._node_index[key]
        for node_lower, node in self._node_index.items():
            if key in node_lower or node_lower in key:
                return node
        return None

    def _extract_entities(self, query: str) -> List[str]:
        prompt = f"""List the key named entities (companies, people, products) in this question.
Return only a JSON array of strings, no other text.
Question: {query}"""
        msg = self.client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = msg.choices[0].message.content.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        try:
            return json.loads(raw)
        except Exception:
            return []

    def _traverse_2hop(self, start_node: str) -> List[Tuple[str, str, str]]:
        """BFS 2-hop: collect all triples within 2 edges of start_node."""
        triples = []
        visited: Set[str] = {start_node}
        queue = [(start_node, 0)]

        while queue:
            node, depth = queue.pop(0)
            if depth >= 2:
                continue
            for _, neighbor, data in self.G.out_edges(node, data=True):
                triples.append((node, data.get("relation", "RELATED_TO"), neighbor))
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))
            for neighbor, _, data in self.G.in_edges(node, data=True):
                triples.append((neighbor, data.get("relation", "RELATED_TO"), node))
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))

        return triples

    def _textualize(self, triples: List[Tuple[str, str, str]]) -> str:
        lines = [f"- {s} {r.replace('_', ' ')} {o}" for s, r, o in triples]
        return "\n".join(lines)

    def query(self, question: str) -> dict:
        entities = self._extract_entities(question)
        all_triples = []
        matched_nodes = []

        for ent in entities:
            node = self._find_node(ent)
            if node:
                matched_nodes.append(node)
                triples = self._traverse_2hop(node)
                all_triples.extend(triples)

        all_triples = list(set(all_triples))
        context = self._textualize(all_triples) if all_triples else "No relevant graph data found."

        prompt = f"""Answer this question using ONLY the provided knowledge graph context.
If the answer is not in the context, say "Not found in knowledge base."

Context (knowledge graph facts):
{context}

Question: {question}

Answer:"""

        msg = self.client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )

        return {
            "question": question,
            "matched_nodes": matched_nodes,
            "triples_used": len(all_triples),
            "answer": msg.choices[0].message.content.strip(),
            "method": "GraphRAG",
        }
