"""Streamlit demo for the shipped Smart Notes classifier and semantic search."""
import json
from uuid import uuid4

import streamlit as st
from sentence_transformers import SentenceTransformer

from models.experiment_v2_other import OTHER_MODEL_PATH, predict
from models.v2_minilm import CATEGORIES, ENCODER, ROOT, encode, load_model


@st.cache_resource
def load_resources():
    """Load the shared encoder, classifier, and shipped cutoff once."""
    try:
        encoder = SentenceTransformer(ENCODER, device="cpu", local_files_only=True)
    except OSError:
        encoder = SentenceTransformer(ENCODER, device="cpu")
    model, threshold = load_model(OTHER_MODEL_PATH)
    return encoder, model, threshold


def classify_notes(texts):
    """Classify notes with the same category and uncertainty rule as the API."""
    encoder, model, threshold = load_resources()
    scores = model.predict_proba(encode(encoder, texts))
    categories, uncertain = predict(scores, model.classes_, threshold)
    return [
        {"text": text, "category": str(category), "uncertain": bool(flag)}
        for text, category, flag in zip(texts, categories, uncertain)
    ]


def starter_notes():
    """Classify the bundled sample notes while preserving their original IDs."""
    samples = json.loads((ROOT / "data/starter_notes.json").read_text(encoding="utf-8"))
    predictions = classify_notes([sample["text"] for sample in samples])
    return [{"id": sample["id"], **note} for sample, note in zip(samples, predictions)]


def search_notes(query, notes):
    """Rank the filtered notes by cosine similarity and suppress weak matches."""
    if not query or not notes:
        return notes
    encoder, _, _ = load_resources()
    vectors = encode(encoder, [query, *(note["text"] for note in notes)])
    ranked = sorted(zip(vectors[1:] @ vectors[0], notes), key=lambda match: -match[0])
    return [note for similarity, note in ranked if similarity >= 0.30][:10]


def main():
    st.set_page_config(page_title="Smart Notes Assistant")
    st.title("Smart Notes Assistant")
    st.caption("Demo notes and new saves are kept for this session.")

    if "notes" not in st.session_state:
        with st.spinner("Loading the model and demo notes…"):
            st.session_state.notes = starter_notes()

    with st.form("add_note", clear_on_submit=True):
        text = st.text_area("New note", max_chars=1000)
        submitted = st.form_submit_button("Save note")
    if submitted:
        if text.strip():
            note = classify_notes([text.strip()])[0]
            st.session_state.notes.insert(0, {"id": str(uuid4()), **note})
            status = " (uncertain)" if note["uncertain"] else ""
            st.success(f"Saved as {note['category']}{status}.")
        else:
            st.error("Enter a note before saving.")

    query = st.text_input("Search notes").strip()
    category = st.selectbox("Filter by category", ("All categories", *CATEGORIES))
    notes = [
        note for note in st.session_state.notes
        if category == "All categories" or note["category"] == category
    ]
    matches = search_notes(query, notes)
    st.subheader("Saved notes")
    if not matches:
        st.info("No matching notes." if query else "No notes in this view.")
    for note in matches:
        with st.container(border=True):
            status = " · Uncertain" if note["uncertain"] else ""
            st.caption(f"{note['category']}{status}")
            st.text(note["text"])
            st.caption(note["id"])


if __name__ == "__main__":
    main()
