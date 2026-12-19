# finetunelab results

- Dataset: 1500 synthetic support tickets, 6 intents, seed 42
- Splits: train 1066 / val 245 / test 189 (stratified)
- Features: TF-IDF 1-2 grams, dim 3347
- Test kinds: {'clean': 116, 'ambiguous': 40, 'noisy': 27, 'short': 6}

| Model | Accuracy | Macro-F1 | Trainable params |
| --- | --- | --- | --- |
| majority | 0.1587 | 0.0457 | 0 |
| sklearn_logreg | 0.9630 | 0.9636 | 20,088 |
| numpy_full | 0.9524 | 0.9528 | 20,088 |
| numpy_lora | 0.9471 | 0.9475 | 10,065 |

- numpy_full: best epoch 9 of 15 run (early stopping on val loss)
- numpy_lora: rank 3, best epoch 7 of 13 run; frozen base (1 epoch) alone scored test accuracy 0.9365

Curves: `curves.csv` / `curves.svg` (PNG regenerated locally). Errors: `error_analysis.md`.
Machine-readable everything: `results.json`.
