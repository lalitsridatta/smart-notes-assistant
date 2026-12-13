# Classification results

| Metric | V0 | V1 | V2 |
| --- | --- | --- | --- |
| Approach | Keywords | Word + character TF-IDF + LR | MiniLM + LR |
| Accuracy | 70.00% | 86.00% | 96.00% |
| Macro-F1 | 0.6980 | 0.8611 | 0.9594 |
| Correct predictions | 35 | 43 | 48 |
| Incorrect predictions | 15 | 7 | 2 |

Both CSVs have columns `text,category`. Training has 156 rows (Study 48, Money 36, Travel 39, Shopping 33). Validation has 50 rows (Study 15, Money 11, Travel 13, Shopping 11). The splits share zero note texts after case folding and collapsing whitespace. Some notes follow repeated templates, so row-level performance may overstate generalization to novel phrasing.

## V0 per-category metrics

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Study | 0.5556 | 1.0000 | 0.7143 | 15 |
| Money | 1.0000 | 0.6364 | 0.7778 | 11 |
| Travel | 1.0000 | 0.5385 | 0.7000 | 13 |
| Shopping | 0.6667 | 0.5455 | 0.6000 | 11 |

## V0 confusion matrix

| Actual / Predicted | Study | Money | Travel | Shopping |
| --- | ---: | ---: | ---: | ---: |
| Study | 15 | 0 | 0 | 0 |
| Money | 4 | 7 | 0 | 0 |
| Travel | 3 | 0 | 7 | 3 |
| Shopping | 5 | 0 | 0 | 6 |

21 notes matched no keywords and defaulted to Study. That fallback accounted for 9 of Study's 15 correct predictions and all 12 incorrect no-match predictions. There were 0 ties for the highest positive score. If all-zero scores are included, there were 21 ties in total.

## V0 error analysis

| Original note | Actual | Predicted | Matched keywords | Cause and possible ML approach |
| --- | --- | --- | --- | --- |
| Our return journey from Jaipur is on Wednesday. | Travel | Shopping | Shopping: `return` | Shopping scored 1 and Travel scored 0. The rule treats a word for returning an item the same as a word for traveling back. A model with bigrams could distinguish these uses if similar phrases appear in training. |
| Plan sightseeing stops in Bengaluru. | Travel | Study | None | All scores were 0. The rules miss sightseeing as travel intent. A semantic encoder may place this note closer to travel planning examples. |
| Reconcile the expenses for this month. | Money | Study | None | All scores were 0. The rules miss bookkeeping phrasing. A learned model could associate expense reconciliation with budgeting given suitable examples or representations. |
| Put snacks and cleaning items in the cart. | Shopping | Study | None | All scores were 0. The purchase is implied by putting goods in a cart. A model trained on varied shopping reminders could learn cues for this stage of a purchase. |

The keyword rules were finalized before reading validation note texts and were kept frozen. The proposed ML approaches are hypotheses for future experiments.



## Final V1 per-category metrics

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Study | 0.8333 | 1.0000 | 0.9091 | 15 |
| Money | 1.0000 | 0.7273 | 0.8421 | 11 |
| Travel | 0.7143 | 0.7692 | 0.7407 | 13 |
| Shopping | 1.0000 | 0.9091 | 0.9524 | 11 |

## Final V1 confusion matrix

Rows are actual labels. Columns are predicted labels.

| Actual / Predicted | Study | Money | Travel | Shopping |
| --- | ---: | ---: | ---: | ---: |
| Study | 15 | 0 | 0 | 0 |
| Money | 0 | 8 | 3 | 0 |
| Travel | 3 | 0 | 10 | 0 |
| Shopping | 0 | 0 | 1 | 10 |

Each of the 50 notes moves accuracy by 2 percentage points. V1 got eight more notes right than V0. A gap of one or two notes (2–4 points) is too small to treat as a reliable ranking on this split. Report paired prediction changes alongside aggregate scores.

Each tuning search selected settings using training CV. We compared several classifiers on the same validation split before settling on final V1, so 86% may be optimistic as an estimate of performance on new notes. Select V2 settings using training CV only, then use the supplied validation set for a final follow-up comparison. A fresh labeled test set would give an independent estimate.

## Four examples to revisit in V2

These V0 errors are diagnostic examples. Use them to describe changes after scoring V2 on the full validation split.

| Validation note | Actual | V0 | Final V1 | V2 MiniLM |
| --- | --- | --- | --- | --- |
| Our return journey from Jaipur is on Wednesday. | Travel | Shopping | Travel | Travel |
| Plan sightseeing stops in Bengaluru. | Travel | Study | Travel | Travel |
| Reconcile the expenses for this month. | Money | Study | Money | Money |
| Put snacks and cleaning items in the cart. | Shopping | Study | Travel | Shopping |

V1 corrects three of these four V0 errors. V2 gets all four right, including the cart note.

## V1 tuning experiment

| Model | Validation accuracy | Validation macro-F1 | Correct |
| --- | ---: | ---: | ---: |
| V0 keywords | 70% | 0.6980 | 35/50 |
| Original V1 | 64% | 0.6659 | 32/50 |
| Tuned V1 | 70% | 0.7284 | 35/50 |

GridSearchCV ranked 36 full-pipeline configurations by five-fold stratified macro-F1 on the 156 training notes. Folds were shuffled with seed 42. The grid covered C values 0.1, 1, and 10, optional balanced class weights, minimum document frequencies 1 and 2, and word unigrams, word unigrams plus bigrams, or character-within-word 2–5-grams. The selected configuration used word unigrams, C=10, min_df=1, and no class balancing. Mean held-out fold F1 was 0.9794 versus 0.9472 for the original V1 configuration. Both had 1.0000 mean training-fold F1, so the original fit does not show obvious underfitting on that metric. Fold scores can be optimistic when notes share templates. The supplied validation set had already been used for the earlier baselines, and this is a follow-up comparison rather than a fresh test.

Tuning corrected four original V1 errors and introduced one. Compared with V0 it corrected 15 errors and introduced 15. Money and Shopping gained three and one correct notes respectively versus original V1. Study lost one, with nine of its 15 notes predicted as Travel.

| Actual / Predicted | Study | Money | Travel | Shopping |
| --- | ---: | ---: | ---: | ---: |
| Study | 6 | 0 | 9 | 0 |
| Money | 0 | 8 | 3 | 0 |
| Travel | 3 | 0 | 10 | 0 |
| Shopping | 0 | 0 | 0 | 11 |

Reproduce with `python -m models.tune_v1`. See the CSVs for per-fold scores and validation predictions.

## V1 word and character TF-IDF

The follow-up search compared 27 configurations with the same five stratified training folds and macro-F1 objective. The selected logistic regression used C=100 and equal weights for word unigrams and bigrams (min_df=1) and character-within-word 2–5-grams (min_df=2). Mean CV macro-F1 increased from 0.9794 to 0.9862.

| V1 configuration | Validation accuracy | Macro-F1 | Correct |
| --- | ---: | ---: | ---: |
| Original | 64% | 0.6659 | 32/50 |
| Tuned word-only | 70% | 0.7284 | 35/50 |
| Word and character | 86% | 0.8611 | 43/50 |

The selected pipeline fixed 12 word-only errors and introduced four. Study recall rose from 6/15 to 15/15. Remaining errors include three Money notes predicted as Travel, three Travel notes predicted as Study, and one Shopping note predicted as Travel. These results use the previously inspected validation split. Run from the project directory with `python -m models.compare_v1_features` after producing the original tuned V1 outputs.

## V1 classifier comparison

With the word and character feature configuration fixed, LinearSVC was tuned on the same five training folds over C values 0.1, 0.3, 1, 3, 10, 30, and 100. C=1 was the first highest-scoring candidate. Both the logistic regression baseline and selected SVM scored 0.9862 mean training CV macro-F1.

| V1 classifier | Validation accuracy | Validation macro-F1 | Correct |
| --- | ---: | ---: | ---: |
| Logistic regression | 86% | 0.8611 | 43/50 |
| LinearSVC | 86% | 0.8670 | 43/50 |

SVM correctly classified “Check the credit card balance on Wednesday.” as Money and newly misclassified “The teacher moved our history quiz to Monday.” as Travel. Study recall went from 15/15 to 14/15 and Money recall rose from 8/11 to 9/11. Travel and Shopping correct counts stayed at 10/13 and 10/11. This is a follow-up result on the previously inspected validation split. The SVM export contains decision scores. Run `python -m models.compare_v1_svm` after generating the hybrid logistic regression model and predictions.

## V1 SGD classifier comparison

SGDClassifier used log loss with the same word and character TF-IDF features. With the original five stratified training folds and classifier seed 42, cross-validation selected alpha=0.0001 from 0.01 through 0.000001 in powers of ten. The selected mean CV macro-F1 was 0.9933. With alpha fixed and the folds held constant, changing only the classifier seed to 7, 123, and 2026 yielded 0.9862, 0.9800, and 0.9862. Validation was evaluated with seed 42.

| V1 classifier | Validation accuracy | Validation macro-F1 | Correct |
| --- | ---: | ---: | ---: |
| Logistic regression | 86% | 0.8611 | 43/50 |
| LinearSVC | 86% | 0.8670 | 43/50 |
| SGD with log loss | 86% | 0.8645 | 43/50 |

SGD fixed two logistic regression errors (cart and credit card) and introduced two (internet bill and history quiz). It got 14/15 Study, 8/11 Money, 10/13 Travel, and 11/11 Shopping notes correct. The validation split had already been inspected. All 27 existing tests passed. Reproduce with `python -m models.compare_v1_sgd`.

## V1 final logistic regression and ablation

Selected V1: lowercase TF-IDF with sublinear term frequency, default L2 normalization per branch, and equal FeatureUnion weights. The word branch uses unigrams and bigrams with min_df=1. The char_wb branch uses 2–5-grams with min_df=2. Logistic regression uses C=100, default L2 penalty and lbfgs solver, max_iter=1000, random_state=42, and class_weight=None. Class balancing was absent in both the 70% and 86% configurations.

| Features | C | Mean 5-fold training CV macro-F1 | Validation accuracy | Validation macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Word unigrams | 10 | 0.9794 | 70% | 0.7284 |
| Word unigrams | 100 | 0.9791 | 72% | 0.7476 |
| Word unigrams and bigrams | 10 | 0.9602 | 64% | 0.6659 |
| Word unigrams and bigrams | 100 | 0.9670 | 64% | 0.6659 |
| Word unigrams and bigrams + characters | 10 | 0.9665 | 84% | 0.8381 |
| Word unigrams and bigrams + characters | 100 | 0.9862 | 86% | 0.8611 |

At fixed word features and C, adding characters increased validation accuracy from 64% to 84% at C=10 and from 64% to 86% at C=100. Raising C on the combined features added one correct prediction. CV used the same shuffled stratified training folds (seed 42). The final configuration scored 0.9862 CV macro-F1 with a fold SD of 0.0170. The larger CV-to-validation difference could reflect repeated templates or differences in wording. The ablation reused the inspected validation split and is descriptive. Use training CV to choose future configurations and a fresh labeled test set for an independent final estimate.

| Repeated error pattern | Actual → predicted | Rows | Maximum predicted probability |
| --- | --- | ---: | ---: |
| Reach the railway station by a specified time | Travel → Study | 3 | 0.697–0.783 |
| Check the credit card balance on a specified date | Money → Travel | 3 | 0.416–0.510 |
| Put snacks and cleaning items in the cart | Shopping → Travel | 1 | 0.412 |

Six of seven errors come from two repeated templates. The railway-station prediction was the most confident error pattern. The other two patterns were lower-confidence errors. Future collection could target diverse railway and credit-card reminders as well as similar-looking examples from the confused categories. Keep the existing validation examples out of that collection.



## V2 frozen MiniLM + logistic regression

V2 used normalized frozen all-MiniLM-L6-v2 embeddings on CPU. Five shuffled stratified folds on the training notes selected C=0.1 as the first maximum from C values 0.1, 1, 10, and 100. Mean CV macro-F1 was 1.0000. The supplied validation split was scored after selecting the model. The result is a follow-up comparison on a previously inspected split, and recurring templates can make random-fold CV optimistic.

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Study | 0.8824 | 1.0000 | 0.9375 | 15 |
| Money | 1.0000 | 1.0000 | 1.0000 | 11 |
| Travel | 1.0000 | 1.0000 | 1.0000 | 13 |
| Shopping | 1.0000 | 0.8182 | 0.9000 | 11 |

| Actual / Predicted | Study | Money | Travel | Shopping |
| --- | ---: | ---: | ---: | ---: |
| Study | 15 | 0 | 0 | 0 |
| Money | 0 | 11 | 0 | 0 |
| Travel | 0 | 0 | 13 | 0 |
| Shopping | 2 | 0 | 0 | 9 |

V2 fixed all seven final V1 errors and introduced two. Both new errors are Shopping notes asking for a product's return window (water bottle and desk lamp), predicted as Study. Checking a product's return policy is a different shopping intent from buying an item or returning it outright. These examples provide a concrete case for follow-up error analysis without changing V2 based on validation.

## App uncertainty and search evaluation

An uncertainty flag is set when V2's maximum predicted probability falls below the threshold.

| Threshold | In-scope validation flagged | Out-of-scope examples flagged |
| --- | ---: | ---: |
| 0.30 (app) | 2/50 (4%) | 9/12 (75%) |
| 0.35 | 15/50 (30%) | 12/12 (100%) |

On the 12 authored starter-note queries in `data/search_queries.json`, lowercase whole-word overlap achieved hit rate@3 of 3/12 (25%). MiniLM cosine search with a 0.30 similarity floor achieved 12/12 (100%). Nine queries share zero words with their target note. This small starter-note benchmark emphasizes paraphrases.

## V2 internal Other class

The baseline uses the original four-class V2 model. The experiment keeps the
encoder and logistic regression C=0.1 fixed. For each of the 12 original
out-of-scope notes, its model trains on the 156 regular training notes and
the other 11 out-of-scope notes. Each outer fold selects class weighting
(none or balanced) and threshold (0.20 to 0.60 in 0.01 steps) by five-fold
stratified CV on its training data. Selection minimizes the sum of the
regular-note flag rate and out-of-scope miss rate. Ties favor higher category
accuracy, then fewer regular flags. The same procedure on all training
examples selected balanced weights and 0.25 for the final classifier.
The 50 validation notes and 15 fresh notes were excluded from fitting and
selection. The fresh notes were written before the experiment.

| Model | Original out-of-scope flagged | Fresh out-of-scope flagged | Validation flagged | Validation correct |
| --- | ---: | ---: | ---: | ---: |
| Four classes, 0.30 | 9/12 | 2/15 | 2/50 | 48/50 |
| Four classes, 0.35 | 12/12 | 14/15 | 15/50 | 48/50 |
| Internal Other, CV threshold | 11/12 | 15/15 | 2/50 | 50/50 |

The original-set counts for Other are leave-one-out predictions. The vitamins
reminder returned Study with an uncertainty flag in its held-out fold.
The remaining miss was "Charge the power bank tonight." The improved
classification count is on the previously inspected validation set.

The app uses the selected five-class model. It returns the strongest public
category and flags uncertainty when Other wins or the public category's
original probability is below the selected threshold.

## Grouped cross-validation follow-up

Run `python -m models.experiment_v2_other --grouped` in the V2 environment.
The experiment groups the 168 training-pool notes into 62 normalized
templates by masking schedules, cities, subjects, numbers, and recurring
product names. Each five-fold stratified split keeps templates together.
The outer leave-one-out loop also excludes any note sharing the held-out
note's template. These rules catch the observed slot substitutions.
Paraphrases with different sentence structures can still form separate groups.

| Model | Original out-of-scope flagged | Fresh out-of-scope flagged | Validation flagged | Validation correct |
| --- | ---: | ---: | ---: | ---: |
| Four classes, 0.30 | 9/12 | 2/15 | 2/50 | 48/50 |
| Four classes, 0.35 | 12/12 | 14/15 | 15/50 | 48/50 |
| Other, random-fold CV | 11/12 | 15/15 | 2/50 | 50/50 |
| Other, grouped CV | 10/12 | 13/15 | 0/50 | 50/50 |

Grouped CV selected balanced weights and a final threshold of 0.22.
The original-set counts use the threshold selected separately inside each
outer fold. C stays fixed at 0.1, so this experiment checks weighting and
threshold selection. The vitamins note still returned Study with an
uncertainty flag in its outer fold. The two original misses were the
doctor's appointment and power-bank reminders. The two fresh misses were
a physiotherapist follow-up and a request about family album photos.

The 15 fresh notes were AI-authored before the first Other experiment.
They overlap thematically with the original set, including health,
family, and chores. The grouped run reuses that set for comparison.
The original shipped threshold was 0.25. See the frozen comparison below for the final app threshold.

## Harder search cases

Run `python -m models.evaluate_hard_search`. Five queries and their expected
matches were written before scoring. The evaluation used the app's existing
0.30 cosine floor with no retuning. The floor's original tuning provenance
was not established.

| Query | Expected | Result |
| --- | --- | --- |
| What do I owe the landlord when the calendar rolls over? | N010 | N010 first (0.585) |
| Send the faulty audio gear back to the seller | N008 | N008 first (0.610) |
| Which thing on my list will raise the screen to eye level? | N004 | N004 first (0.310) |
| gym membership | No match | No match |
| How much is the late fee for the chemistry lab report? | No match | N009 (0.453), false match |

Answerable hit rate@3 was 3/3 and no-answer rejection was 1/2. N009 records
the lab report deadline but contains no late-fee information. The app retrieves
topically related notes, so a close topic match can pass the floor even when
the note lacks the requested detail. The empty search state displays
“No matching notes.”

## Training neighbors for grouped-CV misses

Cosine similarity in the frozen MiniLM embedding space, with each missed
note excluded from its own neighbor list:

| Miss | Three nearest outer-training notes |
| --- | --- |
| Doctor's appointment on Tuesday at 4 PM | Biology exam time (Study, 0.446), mathematics exam time (Study, 0.422), statistics exam time (Study, 0.418) |
| Charge the power bank tonight | Electricity bill due Saturday (Money, 0.611), Monday (Money, 0.608), Sunday (Money, 0.604) |

These similarities suggest that the appointment resembles scheduled exams
and the charging reminder resembles bill reminders in the embedding space.
Nearest neighbors provide context for the errors. The logistic regression
classifier uses its learned weights to make the prediction.

## Frozen comparison of the two app thresholds

Run `python -m models.evaluate_frozen_thresholds data/v2_fresh_in_scope.csv data/v2_human_out_of_scope.csv`.
The same fitted model scored 20 AI-authored in-scope notes and 10
user-authored out-of-scope notes once. Three additional notes from the
user already appeared in the original out-of-scope set and were excluded.
The notes were frozen before scoring. Short, underspecified entries such as
“bring charts” were treated as out of scope because they lack an explicit
category intent.

| Threshold | In-scope flagged | Out-of-scope flagged | In-scope correct |
| --- | ---: | ---: | ---: |
| 0.22 | 2/20 | 5/10 | 20/20 |
| 0.25 | 7/20 | 10/10 | 20/20 |

The prespecified rule selected 0.22 for the initial release. Raising the threshold flagged
five additional out-of-scope notes and five additional valid notes. These
small sets describe the observed trade-off.

After reviewing the saved-note experience, the app switched to 0.25 to prioritize out-of-scope warnings. This is a product decision informed by the frozen test and the live examples. The table above remains the measured trade-off.

## Shipped setting at 0.25

Reproduce from the supplied CSVs and cached encoder with
`python -m models.experiment_v2_other --grouped --app-threshold 0.25 --save-model`.
This rebuilds both classifier heads for the comparison. The original-note
column uses outer held-out predictions with grouped weighting selection and
a fixed 0.25 cutoff. The fresh and validation columns use the rebuilt
full-training model at 0.25.

| Configuration | Original out-of-scope flagged | Fresh out-of-scope flagged | Validation flagged | Validation correct |
| --- | ---: | ---: | ---: | ---: |
| Grouped selection | 10/12 | 13/15 | 0/50 | 50/50 |
| Shipped 0.25 | 11/12 | 15/15 | 2/50 | 50/50 |

Grouped CV and the prespecified decision rule both selected 0.22.
After observing the unflagged “do gym” save and reviewing the frozen test
counts, we shipped 0.25 as a product decision. Because the choice used
those test outcomes, the frozen-test counts are descriptive and no longer
provide a clean held-out estimate of the shipped threshold.

## Travel preparation error analysis

| Note | Expected | Predicted | Shopping score | Travel score | Uncertain |
| --- | --- | --- | ---: | ---: | --- |
| pack luggage bags | Travel | Shopping | 0.259 | 0.226 | No |
| pack snacks for journey | Travel | Shopping | 0.254 | 0.231 | No |

Nearest original training notes by MiniLM cosine similarity:

| Error | Nearest Shopping note | Nearest Travel note |
| --- | --- | --- |
| pack luggage bags | Add a backpack to my shopping list. (0.506) | Check baggage allowance before flying. (0.514) |
| pack snacks for journey | Add a backpack to my shopping list. (0.462) | Pack my luggage for the Pune trip. (0.380) |

For the luggage note, the second-closest Travel example was “Pack my
luggage for the Kochi trip.” (0.458). Bag-related wording has close
neighbors in both classes. The luggage note even has a closer Travel
neighbor than Shopping neighbor. These similarities describe the
embedding space. The logistic regression head makes the classification.

Both winning Shopping scores cleared 0.25. A higher cutoff could add a
warning. Changing the cutoff cannot make Travel outrank Shopping.

After inspecting these failures, we tried eight additional Travel examples.
At the same cutoff, accuracy on five related probes rose from 1/5 to 3/5.
The candidate fixed “pack snacks for journey” and still missed “pack luggage
bags.” It retained 50/50 validation accuracy and flagged 10/10 human-written
out-of-scope notes. Warnings on the 20 fresh in-scope notes fell from 7 to 5.
This exploratory comparison used small, previously inspected sets and
examples written around known errors. The candidate was not adopted.

A future experiment would pair travel preparations with similar shopping
actions, such as packing a bag for a trip versus buying a bag, then use
test notes from someone who has not seen these failures.

Reproduce the starter-set keyword and MiniLM hit rate@3 with `python -m models.evaluate_search`.
