"""Score frozen, labeled notes against the two prespecified V2 thresholds."""
import argparse
from pathlib import Path

import pandas as pd

from models.experiment_v2_other import OTHER, OTHER_MODEL_PATH, predict
from models.v2_minilm import CATEGORIES, ENCODER, ROOT, encode, load_model


def main():
    from sentence_transformers import SentenceTransformer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notes", type=Path, nargs="+", help="Frozen CSV files with text and category columns")
    args = parser.parse_args()
    notes = pd.concat([pd.read_csv(path, keep_default_na=False) for path in args.notes], ignore_index=True)
    notes["text"] = notes["text"].str.strip()
    if notes["text"].eq("").any() or not notes["category"].isin([*CATEGORIES, OTHER]).all():
        parser.error("Each note needs text and an expected category")
    existing = set()
    for name in ("train", "validation", "out_of_scope_examples", "v2_fresh_out_of_scope"):
        existing.update(pd.read_csv(ROOT / f"data/{name}.csv")["text"].str.strip().str.casefold())
    canonical = notes["text"].str.casefold()
    if canonical.duplicated().any() or canonical.isin(existing).any():
        parser.error("The frozen test set must contain unique, previously unseen notes")
    regular = notes["category"] != OTHER
    if not regular.any() or regular.all():
        parser.error("Include both regular and out-of-scope notes")

    model, _ = load_model(OTHER_MODEL_PATH)
    encoder = SentenceTransformer(ENCODER, device="cpu", local_files_only=True)
    probabilities = model.predict_proba(encode(encoder, notes["text"]))
    regular_flags = []
    scope_flags = []
    for threshold in (0.22, 0.25):
        categories, flags = predict(probabilities, model.classes_, threshold)
        regular_flags.append(int(flags[regular].sum()))
        scope_flags.append(int(flags[~regular].sum()))
        correct = (categories[regular] == notes.loc[regular, "category"]).sum()
        print(f"{threshold:.2f}: regular flagged {regular_flags[-1]}/{regular.sum()}, "
              f"out-of-scope flagged {scope_flags[-1]}/{(~regular).sum()}, "
              f"regular correct {correct}/{regular.sum()}")
    selected = 0.25 if regular_flags[1] == regular_flags[0] and scope_flags[1] > scope_flags[0] else 0.22
    print(f"Selected threshold: {selected:.2f}")


if __name__ == "__main__":
    main()
