# AI-assisted development

Tool used: OpenAI Codex in ChatGPT Work Mode.

The prompt delegated the scope directly as “For now, implement **ONLY V0**. Do not implement V1, V2, uncertainty detection, semantic search, frontend or backend yet.” It also instructed “Do not use validation examples to develop or refine keyword rules.”

Codex inspected the candidate pack and read the training notes and category definitions. It manually picked category cues that described the purpose of notes, such as `assignment`, `bill`, `flight`, and `coupon`. It omitted dates and cities and grouped common variants explicitly to avoid substring matches and double-counting. Training label counts determine the tie priority. Before freezing the implementation, the validation inspection was limited to schema and aggregate label counts. After freezing, a split overlap check compared exact texts without feeding them into the rules.

A fresh Python 3.12 environment could not download packages because pip failed to resolve the index hostname. Codex found the required libraries in an existing local Python 3.12.10 environment, used its interpreter for verification, and pinned the versions used for that run. The evaluation completed and 15 pytest cases passed. Clean dependency installation remains unverified on this machine.

The validation run showed that `return` misclassifies three travel notes as Shopping and that 21 notes had zero keyword matches. The stored CSV verifies these paths. The rules were kept as written to preserve the baseline. Codex performed the verification described here.


## V1 tuning

The user approved the proposed training-only grid search. Codex implemented the separate tuning command, checked alignment of both baseline prediction files with validation, and recorded the measured results. Hyperparameters were selected by cross-validation on training data, then the selected model was evaluated on the supplied validation data. The earlier models and datasets were preserved.

## V2 MiniLM

Codex implemented the approved frozen-encoder experiment with a cached CPU model. It selected the logistic regression regularization using training CV and checked that the V0 and final V1 predictions used the same validation rows. It compared note-level errors and reported the new Shopping-to-Study failures in RESULTS.md.

### Final threshold and save verification

The grouped experiment and frozen-test rule selected 0.22. After the
unflagged “do gym” save and review of frozen test results, we chose 0.25
for the shipped app to prioritize warnings. The same frozen examples
therefore serve as descriptive evidence for the trade-off. The grouped
experiment command rebuilds the shipped model and prints the 0.25 metrics.
The classification API and browser saves share one server-side classifier.
Startup and the browser footer identify the serving instance.

I used AI assistance to compare model versions, inspect incorrect predictions,
and verify the save path. After seeing two travel-preparation notes land in
Shopping, I evaluated an eight-example augmentation. I did not adopt it
because the probes were small and written around the errors I had already
seen. RESULTS.md records the scores and the measured training neighbors.
