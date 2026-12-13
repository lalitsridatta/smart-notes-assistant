"""Reproduce keyword and MiniLM hit rate at three on the starter notes."""
import json
import re

import numpy as np

from models.v2_minilm import ENCODER, ROOT, encode


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


def main():
    from sentence_transformers import SentenceTransformer

    data = ROOT / "data"
    notes = json.loads((data / "starter_notes.json").read_text(encoding="utf-8-sig"))
    queries = json.loads((data / "search_queries.json").read_text(encoding="utf-8-sig"))
    encoder = SentenceTransformer(ENCODER, device="cpu", local_files_only=True)
    note_tokens = [words(note["text"]) for note in notes]
    vectors = encode(encoder, [note["text"] for note in notes])
    query_vectors = encode(encoder, [case["query"] for case in queries])
    hits = {"Keyword overlap": 0, "MiniLM": 0}
    for case, scores in zip(queries, query_vectors @ vectors.T):
        query_tokens = words(case["query"])
        overlap = np.array([len(query_tokens & tokens) for tokens in note_tokens])
        for name, values, floor in (("Keyword overlap", overlap, 1), ("MiniLM", scores, 0.30)):
            ranked = np.argsort(-values, kind="stable")[:3]
            returned = {notes[index]["id"] for index in ranked if values[index] >= floor}
            hits[name] += bool(returned.intersection(case["expected"]))
    for name, count in hits.items():
        print(f"{name} hit rate@3: {count}/{len(queries)} ({count / len(queries):.1%})")


if __name__ == "__main__":
    main()
