# Smart Notes Assistant

Save a short note, get a suggested category, and find it again by meaning. The app classifies notes as **Study**, **Money**, **Travel**, or **Shopping** and shows **Uncertain** when the model is unsure.

For example, you can save “Pay the electricity bill before Friday” and find it later by searching for “utility payment.” The two phrases can match even though they share no words.

## Quick start

Use **Python 3.12**. First-time setup needs access to PyPI for dependencies and Hugging Face for the MiniLM encoder. The bundled classifier runs on CPU without an API key.

From the repository root on Windows:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

On macOS or Linux, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` in the commands below.

### Local web app and API

```powershell
.venv/Scripts/python -u app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Click **Load starter notes** to import 12 examples, or write your own. Use the category filter and search box to find saved notes. Notes persist across restarts in `notes.sqlite3`. Use `--database PATH` to choose a different database and `--port PORT` to change the port.

### Streamlit demo

```powershell
.venv/Scripts/python -m streamlit run streamlit_app.py
```

For Streamlit Community Cloud, select the GitHub repository, branch `main`, entry point `streamlit_app.py`, and Python 3.12. The demo starts with the 12 sample notes. Refresh the same demo URL to keep saved notes. Anyone with the demo URL can view its notes. The server-local database can be lost if the cloud host recreates the app. The local web app provides SQLite persistence and the HTTP API.

## How it works

- **Classification.** MiniLM encodes each note into a 384-dimensional vector. A trained logistic regression model scores the four public categories and an internal `Other` category.
- **Uncertainty.** The API returns the highest-scoring public category. It sets `uncertain` to `true` when `Other` wins or the best public category’s original probability is below **0.25**.
- **Search.** MiniLM encodes the query and saved notes. The app ranks matches by cosine similarity and shows up to ten results with a score of at least **0.30**.

## Example API request

With the local app running, use a separate PowerShell terminal:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/classify -ContentType 'application/json' -Body '{"text":"Pay the electricity bill."}'
```

The response contains `category` and `uncertain`. The full request and response contract is in [API_CONTRACT.md](API_CONTRACT.md).

## Evaluation

The original dataset has **156 training notes** and **50 validation notes**.

| Model | What it uses | Correct on validation | Macro-F1 |
| --- | --- | ---: | ---: |
| V0 | Keyword rules | 35/50 | 0.6980 |
| V1 | Word and character TF-IDF with logistic regression | 43/50 | 0.8611 |
| V2 | MiniLM with four-class logistic regression | 48/50 | 0.9594 |

The shipped V2 model adds the internal `Other` class. It classified **50/50** validation notes correctly and flagged **2/50** as uncertain. The starter search benchmark found the expected note in the top three for **12/12** queries with MiniLM, compared with **3/12** for keyword overlap.

These small datasets were inspected during development. Grouped cross-validation selected an uncertainty cutoff of **0.22**. We later chose **0.25** to catch more out-of-scope notes after observing the trade-off. For example, “pack snacks for journey” can still be classified as Shopping. Search can also retrieve a related note that lacks the specific detail requested. See [RESULTS.md](RESULTS.md) for the evaluation design, raw counts, and failure examples.

## Reproduce and test

The classifier is bundled. Use the rebuild command to reproduce the shipped model after downloading MiniLM.

```powershell
.venv/Scripts/python -m models.experiment_v2_other --grouped --app-threshold 0.25 --save-model
.venv/Scripts/python -m models.evaluate_search
.venv/Scripts/python -m models.evaluate_hard_search
.venv/Scripts/python -m pytest -q tests
```

With the local app still running, run the API smoke test from a separate terminal:

```powershell
.venv/Scripts/python -X utf8 examples/test_api.py --url http://127.0.0.1:8000/classify
```

| Path | Contents |
| --- | --- |
| `app.py`, `web/` | Local HTTP API, SQLite-backed app, and browser interface |
| `streamlit_app.py` | Streamlit demo |
| `models/` | Classifiers, training scripts, and evaluation commands |
| `data/`, `results/` | Training and evaluation examples, predictions, and metrics |
| `tests/`, `examples/` | Automated tests and API smoke test |

See [AI_WORKFLOW.md](AI_WORKFLOW.md) for development notes and how AI-assisted changes were verified.
