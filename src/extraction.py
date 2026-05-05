"""Module 1: Entity & Relation Extraction using LLM."""
import json
import re
from typing import List, Tuple

from openai import OpenAI


def extract_triples(text: str, client: OpenAI) -> List[Tuple[str, str, str]]:
    """Extract (subject, relation, object) triples from a text paragraph."""
    prompt = f"""Extract all entity relationships from this text as JSON triples.
Return ONLY a JSON array of objects with keys: "subject", "relation", "object".
Normalize entity names (e.g., "Sam Altman" not "Altman").
Relations should be short uppercase strings like FOUNDED_BY, INVESTED_IN, CEO_OF, ACQUIRED, DEVELOPED, HEADQUARTERED_IN, PARTNERED_WITH, FOUNDED_IN_YEAR.

Text: {text}

Return only the JSON array, no other text."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        data = json.loads(raw)
        triples = [(d["subject"], d["relation"], d["object"]) for d in data]
        return triples
    except (json.JSONDecodeError, KeyError):
        return []


def extract_all_triples(corpus_path: str, client: OpenAI) -> List[Tuple[str, str, str]]:
    """Extract triples from all paragraphs in corpus file."""
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    all_triples = []

    print(f"Extracting triples from {len(paragraphs)} paragraphs...")
    for i, para in enumerate(paragraphs):
        triples = extract_triples(para, client)
        all_triples.extend(triples)
        print(f"  Paragraph {i+1}/{len(paragraphs)}: {len(triples)} triples extracted")

    unique_triples = list(set(all_triples))
    print(f"\nTotal: {len(all_triples)} raw -> {len(unique_triples)} after deduplication")
    return unique_triples
