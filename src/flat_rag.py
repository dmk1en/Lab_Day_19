"""Module 4: Flat RAG using ChromaDB in-memory vector store."""
from typing import List

from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions


class FlatRAG:
    def __init__(self, corpus_path: str, client: OpenAI):
        self.client = client
        self._collection = self._build_index(corpus_path)

    def _build_index(self, corpus_path: str) -> chromadb.Collection:
        with open(corpus_path, "r", encoding="utf-8") as f:
            text = f.read()

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        chroma_client = chromadb.Client()
        ef = embedding_functions.DefaultEmbeddingFunction()
        collection = chroma_client.create_collection(
            name="flat_rag",
            embedding_function=ef,
        )
        collection.add(
            documents=paragraphs,
            ids=[f"doc_{i}" for i in range(len(paragraphs))],
        )
        print(f"FlatRAG index built: {len(paragraphs)} chunks")
        return collection

    def _retrieve(self, query: str, top_k: int = 3) -> List[str]:
        results = self._collection.query(query_texts=[query], n_results=top_k)
        return results["documents"][0]

    def query(self, question: str) -> dict:
        chunks = self._retrieve(question)
        context = "\n\n".join(chunks)

        prompt = f"""Answer this question using ONLY the provided context.
If the answer is not in the context, say "Not found in knowledge base."

Context:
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
            "chunks_used": len(chunks),
            "answer": msg.choices[0].message.content.strip(),
            "method": "FlatRAG",
        }
