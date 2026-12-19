# finetunelab

Fine-tuning with curves, baselines, and error analysis — every gradient visible.

finetunelab fine-tunes text classifiers on a support-ticket intent task and
shows its work: per-epoch training curves, two baselines the fine-tuned models
must beat, a LoRA-style adapter with exact parameter accounting, and an error
analysis that lists every misclassified test example with its cause. The
training loops are written in plain numpy — Adam, cosine LR decay, early
stopping, gradient computation — so nothing about the optimization is a black
box.

One honest label up front. "Fine-tune" here means gradient training of a
classifier on task data, and the adapter's frozen base is a TF-IDF linear
model briefly trained on the same task — **not a pretrained transformer**. What
transfers to transformer fine-tuning is the discipline: curves, early
stopping, LR schedules, adapter parameter math, and reading your errors. What
does not transfer is representation learning; TF-IDF features are fixed, so
this lab cannot show the gains (or pathologies) of updating a deep network's
representations. The design-decisions section says more.

## What it does

- **Dataset** (`data.py`): 1,500 synthetic support tickets across 6 intents
  (billing, delivery, bug_report, account_access, returns, feature_request),
  generated from per-class templates with slot fillers at a fixed seed.
  Four example kinds: clean (55%), short (10%), ambiguous two-intent tickets
  (20%), and typo-noised (15%). The kind is stored on every example so errors
  can be grouped by cause. Splits are ~70/15/15, stratified by (label, kind)
  and grouped by text, so no verbatim text appears in two splits.
- **Features**: TF-IDF (1–2 grams, sublinear, L2-normalized), 3,347 dimensions
  on this dataset. Identical features for every model.
- **Models** (`models.py`):
  - `majority` — always predicts the most frequent training class.
  - `sklearn_logreg` — scikit-learn logistic regression (the library baseline).
  - `numpy_full` — full fine-tune: softmax head trained with hand-written
    Adam, minibatches, cosine LR decay, L2, early stopping on validation loss.
  - `numpy_lora` — adapter fine-tune: base weights trained for 1 epoch then
    frozen; only a rank-3 low-rank update `A @ B` plus the bias train.
- **Artifacts**: `results.json` (everything, machine-readable), `RESULTS.md`,
  `curves.csv` + `curves.svg` (per-epoch train/val loss and accuracy; the run also writes a PNG locally),
  `error_analysis.md` (confusion matrix, errors by kind, every misclassified
  example).
- **CLI**: `run` regenerates all artifacts deterministically; `predict`
  classifies one ticket with the numpy model.

## Results

Test set: 189 examples (train 1,066 / val 245 / test 189), seed 42. Full
output in `RESULTS.md` / `results.json`.

| Model | Accuracy | Macro-F1 | Trainable params | Test errors |
| --- | --- | --- | --- | --- |
| majority | 0.1587 | 0.0457 | 0 | 159 |
| sklearn_logreg | 0.9630 | 0.9636 | 20,088 | 7 |
| numpy_full | 0.9524 | 0.9528 | 20,088 | 9 |
| numpy_lora (r=3) | 0.9471 | 0.9475 | 10,065 | 10 |

What the numbers say, including where things lose:

- **The hand-written training loop matches the library.** numpy_full (0.9524)
  and sklearn_logreg (0.9630) disagree on only 2 of 189 test predictions. On
  identical features with a convex loss, a correct Adam implementation and
  sklearn's L-BFGS land in nearly the same place — the 2-example gap is
  regularization and stopping differences, not a bug. That agreement is the
  correctness check for the numpy loop.
- **The adapter trades 0.5 accuracy points for half the trainable
  parameters.** numpy_lora trains 10,065 parameters against the full model's
  20,088 (50.1%) and scores 0.9471 vs 0.9524 — one additional test error. It
  also improves on its own frozen base: the 1-epoch base alone scores 0.9365,
  so the rank-3 adapter contributes +1.06 points. With only 6 classes the
  saving is capped: rank must stay below the class count, and rank 8 would
  train *more* parameters than the full model (the test suite asserts this).
  LoRA's dramatic savings in transformer practice come from width ≫ rank;
  here the head is only 6 wide, so 2× is what the math allows.
- **All three trained models are within 2–3 disagreements of each other.**
  The remaining errors are mostly irreducible label ambiguity (below), so
  model choice matters less than the data's noise ceiling. Differences of
  1–2 test examples (0.5–1.0 points) on 189 examples are within noise; the
  honest claim is "adapter ≈ full ≈ sklearn, at half the adapter's trainable
  parameters", not a ranking.
- **Per-class F1 (numpy_full)** ranges from 0.918 (bug_report) to 0.983
  (billing). bug_report is weakest because ambiguous tickets borrow its
  vocabulary ("error", "crashes") as the secondary intent.

## Training curves

![Training curves](curves.svg)

`curves.svg` plots both numpy models; `curves.csv` has every epoch.

- **Full fine-tune**: train loss falls 0.508 → 0.406 and plateaus; train
  accuracy stalls at 0.986–0.991 and never reaches 1.0. That plateau is the
  two-intent conflicts: roughly 1% of training examples carry a label the
  features genuinely argue against, so the loss has a floor. Validation loss
  bottoms at 0.5147 at epoch 9; early stopping (patience 6) halts at epoch 15
  and restores the epoch-9 weights. Validation *accuracy* is noisy
  (0.927–0.963 epoch to epoch on 245 examples) and its maximum lands on the
  last epoch — stopping on accuracy would have kept training on noise.
  Stopping on loss, which moves smoothly, is the right call, and the curves
  show why.
- **LoRA adapter**: train loss falls 0.245 → 0.046 and train accuracy reaches
  1.000 by epoch 9 — the frozen base plus adapter memorizes the training set,
  conflicts included. Validation loss bottoms earlier (0.1949, epoch 7) and
  early stopping halts at epoch 13. The adapter's validation loss is much
  lower than the full model's (0.195 vs 0.515) at similar accuracy: the full
  model's L2 penalty on all 20k weights keeps its probabilities soft, while
  the adapter path produces sharper probabilities. Lower loss here means more
  confidence, not more correctness — the curves make that distinction visible.
- **LR schedule**: cosine decay from 0.05 to 0.005 over the 60-epoch budget;
  both models early-stop long before the schedule ends, so the effective
  final LR is ~0.045. The schedule matters less than the stopping rule on a
  task this size, which is itself a finding worth seeing in the curves.

## Error analysis

numpy_full misclassifies 9 of 189 test examples (8 unique texts). Grouped by
the generation kind stored on each example:

| Kind | Errors | Test total | Error rate |
| --- | --- | --- | --- |
| ambiguous | 7 | 40 | 0.175 |
| short | 2 | 6 | 0.333 |
| clean | 0 | 116 | 0.000 |
| noisy | 0 | 27 | 0.000 |

- **Clean and noisy examples are fully solved** (0 errors in 143). Typos and
  dropped words do not hurt: TF-IDF bigrams plus sublinear scaling absorb
  them, and the "hard" clean templates that borrow neighbouring vocabulary
  are still classified correctly.
- **Ambiguous two-intent tickets are the failure mode** (17.5% error rate).
  Every ambiguous error has the same shape: the second intent's template is
  more distinctive than the first, so the model follows it. Examples from
  `error_analysis.md`:
  - "I want to dispute a charge of 99 dollars for smart speaker. The password
    reset link opens the note taking app but shows an error page" — true:
    billing, predicted: account_access. "Password reset" outweighs "dispute
    a charge".
  - "I wish the weather app had offline mode for travel. The weather app
    charged me after crashing during checkout, error E402" — true:
    feature_request, predicted: bug_report. The borrowed clause is itself a
    hard bug_report template; the wish is one weak sentence.
  - "Please refund my card for the music player I returned, the money has
    not arrived. I paid for express shipping on order 2054 but the weather
    app is still not here" — true: returns, predicted: delivery.
  These labels follow the convention "first-named problem wins". A human
  triager might route several of them to the predicted class instead, so part
  of the 17.5% is irreducible convention noise, not model failure. The lab
  keeps the convention explicit so the error rate can be interpreted.
- **Short texts**: "where is my parcel" (×2 in test, never seen in training
  because the split groups identical texts) is predicted returns — "where is
  my…" matches returns templates ("where is my refund") more than delivery's
  longer phrasings. With only 6 short test examples the 0.333 rate is two
  copies of one text; the honest reading is "one unseen short phrasing
  failed", not a rate.
- **Confusion pairs** are diffuse (delivery→returns 2, feature_request→
  bug_report 2, bug_report→account_access 2, three singletons): no single
  class pair dominates, which fits the ambiguity story rather than a
  systematic class-boundary problem.

## Design decisions

- **Numpy training loops, deliberately.** Writing Adam, the softmax gradient,
  and the LoRA backward pass by hand makes every quantity inspectable: the
  test suite checks that loss decreases, that the adapter starts exactly at
  the base's predictions (B initialized to zero), and that parameter counts
  match the closed-form math. A framework would hide all three.
- **Early stopping on validation loss, weights restored.** The best-epoch
  weights are kept, not the final ones. Both models' curves show validation
  accuracy swinging ±2 points between epochs while loss moves smoothly.
- **Identical features for every model.** TF-IDF is fitted on the training
  split only, then shared. Differences in the table come from training, not
  preprocessing.
- **The adapter base is weak on purpose.** One epoch of base training leaves
  it at 0.9365 test accuracy, so the adapter's +1.06-point contribution is
  measurable instead of hidden inside a strong base. A stronger base would
  flatter the adapter; this lab measures the adapter, so the base stays weak
  and its score is reported next to the adapter's.
- **Grouped, stratified splits.** Identical texts never cross splits
  (verbatim leakage would inflate short-text accuracy), and (label, kind)
  stratification keeps difficulty comparable across splits. The cost:
  split sizes are approximate (1,066/245/189, not exact 70/15/15).
- **Deterministic everything.** One seed drives generation, splits,
  initialization, and shuffling; the test suite asserts two runs produce
  identical metrics.
- **Metrics implemented by hand** (`metrics.py`) and verified against
  hand-computed precision/recall/F1 on a 6-example case, so the headline
  numbers do not depend on trusting a library's averaging choices.

### What "fine-tune" means here, and its limits

In transformer practice, fine-tuning updates pretrained representations;
LoRA freezes a large pretrained model and learns a low-rank delta. This lab
reproduces the *mechanics* — full vs adapter parameter counts, frozen-base
accounting, curves, early stopping — on a linear head over fixed TF-IDF
features. It does not reproduce representation learning, catastrophic
forgetting, or the reason adapters help most when the base is already strong.
Treat the adapter result as "the training discipline works and the parameter
math is exact", not as evidence about transformer adapters. The natural next
step is the same experiment on a small pretrained encoder, judged by the same
baselines and error groups.

## How to run

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

.venv/bin/python -m finetunelab run                 # regenerates all artifacts
.venv/bin/python -m finetunelab predict "my parcel never arrived"
.venv/bin/python -m pytest                          # 20 tests
```

`run` accepts `--seed`, `--n`, and `--rank`. Changing `--rank` is the fastest
way to see the parameter/accuracy trade: rank 1 trains 3,359 parameters,
rank 3 trains 10,065, and rank 6 or more trains at least as many as the full
model on a 6-class head.

## Layout

```
src/finetunelab/
  data.py          seeded template generator, kinds, grouped stratified split
  models.py        majority, numpy softmax (Adam/cosine/early-stop), LoRA adapter
  metrics.py       accuracy, confusion matrix, per-class P/R/F1, macro-F1
  experiment.py    full run + artifact writers (JSON/MD/CSV/PNG)
  cli.py           `run` and `predict` commands
tests/             data determinism/splits, training-loop and LoRA math,
                   metrics hand-checks, artifact smoke, run determinism
results.json       all metrics, curves summary, error groups
RESULTS.md         headline table
curves.csv/.png    per-epoch train/val loss and accuracy
error_analysis.md  confusion matrix + every misclassified example
```

## Limits

- The dataset is synthetic and template-generated. Template text is far more
  regular than real tickets, so absolute accuracies (0.95+) are optimistic;
  the transferable findings are the model comparisons, the curve behaviour,
  and the error grouping.
- 189 test examples: one example is 0.53 accuracy points. The three trained
  models differ by 1–3 examples; treat their ordering as noise and their
  agreement as the result.
- Ambiguous labels follow a stated convention (first problem wins); some
  "errors" are defensible routings. Real multi-intent tickets need
  multi-label targets, which this lab does not attempt.
- TF-IDF features cannot represent word order beyond bigrams or paraphrase
  beyond shared vocabulary. The short-text failure ("where is my parcel")
  is exactly that ceiling.
- The adapter's frozen base is trained on the same task for 1 epoch. It is a
  stand-in for a pretrained base, not the real thing.

## License

MIT — see `LICENSE`.
