# Smart Notes Assistant

The submitted app runs V2 with a 0.25 uncertainty threshold. Use Python 3.12.
The first setup requires access to the Python package index and Hugging Face.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-v2.txt
.venv/Scripts/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
.venv/Scripts/python -m models.experiment_v2_other --grouped --app-threshold 0.25 --save-model
.venv/Scripts/python -u app.py
```

On macOS or Linux, use `.venv/bin/python` after creating the environment.
Open http://127.0.0.1:8000 and use **Load starter notes** to import the samples.
In a separate terminal, run the checks below.

```powershell
.venv/Scripts/python -m pytest -q tests
.venv/Scripts/python -X utf8 examples/test_api.py --url http://127.0.0.1:8000/classify
.venv/Scripts/python -m models.evaluate_search
```

The tests use disposable databases. The search command reproduces the
two starter-set hit rates. See RESULTS.md for the travel-packing errors
and the search false match.

## V0 keyword baseline

V0 is the CPU-only keyword classification baseline for the Vaulth AI assessment. Run the commands from this folder with Python 3.12. No credentials are required.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m models.v0_baseline
.venv/Scripts/python -m pytest -q tests
```

On macOS or Linux, use `python3.12` for setup and `.venv/bin/python` for the other commands. Run tests under `tests` to exclude the supplied API smoke-check script.

The evaluator prints validation metrics and writes `results/v0_predictions.csv` in input order. Each row includes the original text, actual and predicted labels, matched input tokens grouped by category, four scores, and a correctness flag.

## Classification rules

Read `models/v0_baseline.py` for the keyword groups. The classifier lowercases and tokenizes each note, then awards each category one point per matching group. Variants and repeated mentions count once. The highest score wins. Ties go to the more frequent training label, then to the first label in the fixed order Study, Money, Travel, Shopping. All-zero scores fall back to Study, the training majority. The evaluator counts all-zero scores separately from ties with positive evidence.

See [RESULTS.md](RESULTS.md) for the measured errors and their causes. The baseline depends on vocabulary coverage, gives every keyword group equal weight, and cannot infer the meaning of a word in context. The full assessment requires a trained classifier, uncertainty, search, persistence, and an application with an API. Those items are outside V0.


## V1 and tuned V1

Run these commands from the project directory after installing the pinned dependencies.

```powershell
python -m models.v0_baseline
python -m models.v1_tfidf
python -m models.tune_v1
python -m pytest -q tests
```

V1 uses TF-IDF to represent notes as sparse word and phrase features. Logistic regression learns weights for the four categories and produces class probabilities. Train and inspect the original model with `python -m models.v1_tfidf --predict "Finish the assignment"` after running training. The tuning command uses only training folds for parameter selection and writes a separate fitted model and predictions. It compares against the existing V0 and V1 prediction CSVs after verifying that both match the supplied validation rows.

## V2 MiniLM classifier

V2 uses a frozen MiniLM encoder on CPU and a logistic regression head. Install the optional dependency with `python -m pip install -r requirements-v2.txt`. On a machine with network access, populate the model cache once with `python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"`. V2 runs from the local cache.

```powershell
python -m models.v2_minilm
python -m models.v2_minilm --predict "Pack my luggage for the trip"
```

Training saves the fitted classifier head in `models/v2_minilm_model.joblib`. Prediction also requires the cached MiniLM encoder. See the `v2_minilm_*.csv` files in `results` for fold scores and per-note predictions.

## Run the Smart Notes app

Use the V2 environment and cached MiniLM encoder described above. Run `python -m models.experiment_v2_other --grouped --save-model --app-threshold 0.25` to reproduce the experiment and rebuild the selected app model. Then run:

```powershell
python app.py
python examples/test_api.py --url http://127.0.0.1:8000/classify
```

Open http://127.0.0.1:8000 in your browser. Use **Load starter notes** to import the 12 examples. Notes are saved in a local SQLite database. Pass `--database PATH` to use a different database or `--port PORT` to change the port. Run the API smoke test in a separate terminal while the app is running.

The app uses V2 with an internal Other class. It returns the highest-scoring public category and flags a note when Other wins or the public category's original probability is below 0.25. Previously saved notes retain their original classifications and flags. Search ranks notes by cosine similarity with the same MiniLM encoder and returns up to ten matches above 0.30. These thresholds are initial settings for the working app.

The startup log shows the loaded model path, threshold, database path,
process ID, and server instance. The UI footer and `/health` display the
instance and threshold. API responses carry the same instance in
`X-Smart-Notes-Instance`. Use `python app.py --database PATH` with a new
path to exercise a clean database.

## Streamlit demo

From the project folder, install `requirements.txt` and run
`python -m streamlit run streamlit_app.py` with Python 3.12.

For Streamlit Community Cloud, push this folder's contents to GitHub and
select `streamlit_app.py` as the entry point and Python 3.12 in deployment
settings. The demo downloads MiniLM on first use and loads the bundled
classifier with its saved 0.25 cutoff. It starts with the 12 starter notes.
Notes added in the demo are session-only. The local HTTP app and its SQLite
storage remain available through `python app.py`.
