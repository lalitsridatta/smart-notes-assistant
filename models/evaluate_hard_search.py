"""Evaluate the fixed search floor and inspect training neighbors for V2 misses."""
import json

import numpy as np
import pandas as pd

from models.v2_minilm import ENCODER, ROOT, encode, load_dataset


def main():
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(ENCODER, device="cpu", local_files_only=True)
    data = ROOT / "data"
    starter = json.loads((data / "starter_notes.json").read_text(encoding="utf-8-sig"))
    queries = json.loads((data / "hard_search_queries.json").read_text(encoding="utf-8-sig"))
    starter_vectors = encode(encoder, [note["text"] for note in starter])
    query_vectors = encode(encoder, [case["query"] for case in queries])
    for case, scores in zip(queries, query_vectors @ starter_vectors.T):
        results = [
            (starter[index]["id"], round(float(scores[index]), 3))
            for index in np.argsort(-scores, kind="stable")[:10]
            if scores[index] >= 0.30
        ]
        print(case["query"], "expected", case["expected"], "returned", results)

    train = load_dataset(data / "train.csv")
    scope = pd.read_csv(data / "out_of_scope_examples.csv")["text"].tolist()
    misses = ("Doctor's appointment on Tuesday at 4 PM.", "Charge the power bank tonight.")
    train_vectors = encode(encoder, [*train["text"], *scope])
    for note, scores in zip(misses, encode(encoder, misses) @ train_vectors.T):
        print("\n", note)
        for index in [i for i in np.argsort(-scores) if i != len(train) + scope.index(note)][:3]:
            if index < len(train):
                label, text = train.iloc[index][["category", "text"]]
            else:
                label, text = "Other", scope[index - len(train)]
            print(f"{scores[index]:.3f} {label}: {text}")


if __name__ == "__main__":
    main()
