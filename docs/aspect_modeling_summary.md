# Aspect-Axis Modeling Summary

## Executive summary

The final Aspect experiments compare six-label CamemBERT models with TF-IDF SVC, KNN, and MLP baselines. All corrected models use the same frozen Motivation split. Weighted CamemBERT is the best model by test Macro-F1 (`0.3570`), the primary metric here because it gives each of the six labels equal weight. Its threshold-tuned evaluation selected the default `0.50` threshold and therefore made no change to the result. Unweighted CamemBERT has a higher Hamming Score but predicts only the General label, so that score does not indicate strong performance across Aspect labels.

The Aspect axis is modeled as six independent binary labels from `data/raw/Dataset_full.csv`:

| Canonical label | Raw column |
|---|---|
| presentation | `Présentation` |
| content | `Contenu` |
| design | `Design` |
| general | `Général` |
| communication | `Communication` |
| structure | `Structure` |

## Split

The canonical Motivation split is `full-corpus-seed42`, seed 42, bundled at `data/processed/splits/full-corpus-seed42.json`, with these partitions:

| Partition | Rows |
|---|---:|
| train | 2,142 |
| validation | 455 |
| test | 459 |

Its dataset fingerprint is `dc453727f54f3b12`. The same comment-ID assignments are used for the canonical CamemBERT and classical runs.

**Split provenance correction:** an earlier step regenerated a different split with the same ID under `data/processed/splits/` (2,148 / 454 / 454). The initial Aspect runs and results in the earlier sections of this document used that regenerated split. They are retained as exploratory history but are superseded for comparisons to Motivation. The corrected runs below explicitly load the canonical notebook split.

## CamemBERT runs

The implementation is in `src/aspect_classification/train.py`.

Initial three-epoch parameters (the superseded-split runs below):

- Model: `camembert-base`
- Maximum sequence length: 128
- Batch size: 16
- Learning rate: `2e-5`
- Optimizer: AdamW
- Weight decay: `0.01`
- Epochs: 3
- Checkpoint selection: highest validation Macro-F1
- Output: six independent logits
- Loss: either unweighted BCE or weighted positive-class BCE
- Decision: sigmoid probability `>=` threshold

The executable six-epoch configurations are bundled under `experiments/configs/`. The command guide in [`README.md`](../README.md) shows how to launch them from this standalone project. The three-epoch configs mentioned in the historical run records are not included as runnable configs.

The weighted run computes each label weight from the training partition only:

```text
weight = negative training examples / positive training examples
```

### Threshold tuning

After a weighted or baseline checkpoint exists, follow the threshold-tuning instructions in [`README.md`](../README.md).

The threshold is searched from `0.10` to `0.90` in `0.05` increments using validation Macro-F1 only. The test partition is evaluated once after the threshold is frozen.

## Classical baselines

The Aspect classical implementation is in `src/aspect_classification/baselines.py`.

It creates six-label Binary-Relevance models:

- TF-IDF + six independent SVC classifiers
- TF-IDF + six independent KNN classifiers
- TF-IDF + six independent MLP classifiers

Run:

```bash
python -m aspect_classification.baselines --family svc --run-id <unique-run-id>
python -m aspect_classification.baselines --family knn --run-id <unique-run-id>
python -m aspect_classification.baselines --family mlp --run-id <unique-run-id>
```

Shared TF-IDF parameters:

- 1–2 word n-grams
- `sublinear_tf=True`
- `min_df=5`
- `max_df=0.7`
- `norm=l2`
- Fitted on training text only

The threshold is selected on validation Macro-F1 and frozen before test evaluation.

Estimator parameters:

| Model | Parameters |
|---|---|
| SVC | `C=1.0`, `kernel="sigmoid"`, `degree=3`, `gamma=1`, `probability=True`, `random_state=42` |
| KNN | `n_neighbors=26`, `metric="euclidean"` |
| MLP | scikit-learn defaults, `random_state=42` |

## Initial classical results (superseded split)

These runs used the regenerated 2,148 / 454 / 454 split and must not be used for same-split comparisons:

| Model | Selected threshold | Test Macro-F1 | Test Hamming Score |
|---|---:|---:|---:|
| SVC | 0.10 | 0.2977 | 0.4262 |
| KNN | 0.10 | 0.3120 | 0.4258 |
| MLP | 0.10 | 0.2534 | 0.6847 |

## CamemBERT results

The initial three-epoch CamemBERT runs below also used the regenerated split and are retained as exploratory history only. Corrected six-epoch runs using the canonical Motivation split are reported in the next section.

The initial three-epoch runs below are retained as historical runs. Fresh six-epoch runs were subsequently started from pretrained `camembert-base` (not resumed from the three-epoch checkpoints); the six-epoch results below are the corrected runs on the canonical Motivation split.

### Unweighted BCE baseline

Configuration:

- Run: `aspect_camembert_unweighted_bce`
- Loss: unweighted BCE
- Epochs: 3
- Threshold: `0.5`
- Selected epoch: 1
- Checkpoint: `experiments/runs/aspect_camembert_unweighted_bce/checkpoint/model.pt`

At epoch 1 the model predicted no positive Aspect labels on validation or test. Validation and test Macro-F1 are both `0.0`.

| Metric | Validation | Test |
|---|---:|---:|
| Macro-F1 | 0.0000 | 0.0000 |
| Hamming Score | 0.8014 | 0.8010 |
| Hamming Loss | 0.1986 | 0.1990 |

### Weighted BCE

Configuration:

- Run: `aspect_camembert_weighted_bce`
- Loss: weighted BCE
- Epochs: 3
- Threshold: `0.5`
- Selected epoch: 2
- Checkpoint: `experiments/runs/aspect_camembert_weighted_bce/checkpoint/model.pt`

Training-set positive weights:

| Label | Weight |
|---|---:|
| presentation | 3.7839643652561246 |
| content | 2.201192250372578 |
| design | 10.24607329842932 |
| general | 1.8300395256916997 |
| communication | 9.326923076923077 |
| structure | 7.2298850574712645 |

Validation trajectory:

| Epoch | Macro-F1 | Hamming Score |
|---:|---:|---:|
| 1 | 0.2605 | 0.4706 |
| 2 | 0.3426 | 0.5110 |
| 3 | 0.3142 | 0.4842 |

Test result at epoch-2 checkpoint and threshold `0.5`:

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| Presentation | 0.2589 | 0.7526 | 0.3852 |
| Content | 0.3380 | 0.8231 | 0.4792 |
| Design | 0.1071 | 0.7714 | 0.1882 |
| General | 0.5034 | 0.4933 | 0.4983 |
| Communication | 0.1628 | 0.8400 | 0.2727 |
| Structure | 0.1837 | 0.7143 | 0.2922 |

Test Macro-F1: `0.3526395114257508`  
Test Hamming Score: `0.5154185022026432`

### Weighted BCE threshold tuning

No retraining was performed. The epoch-2 checkpoint was reused and a threshold grid was searched on validation:

- Threshold grid: `0.10` to `0.90` in `0.05` increments
- Selected threshold: `0.45`
- Test evaluated once after freezing the threshold

Test result:

| Metric | Value |
|---|---:|
| Macro-F1 | 0.3499577482752833 |
| Hamming Score | 0.40859030837004406 |
| Hamming Loss | 0.5914096916299559 |

The tuned threshold `0.45` has slightly lower test Macro-F1 than the default `0.50` threshold. The default threshold remains the better test result of these two tested operating points, although threshold selection was validation-driven.

### Archived six-epoch CamemBERT runs on the regenerated split (superseded)

These six-epoch runs used the different 2,148 / 454 / 454 split, so they are retained for experiment history only and are excluded from the final comparison.

Each epoch cell shows `validation Macro-F1 / Hamming Score`:

| Run | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Epoch 6 | Selected epoch | Test Macro-F1 | Test Hamming Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unweighted BCE | 0.0000 / 0.8014 | 0.0000 / 0.8014 | 0.0000 / 0.8014 | 0.0898 / 0.8062 | 0.0886 / 0.8065 | 0.0693 / 0.8113 | 4 | 0.0836 | 0.7999 |
| Weighted BCE | 0.2605 / 0.4706 | 0.3426 / 0.5110 | 0.3142 / 0.4842 | 0.3632 / 0.5452 | 0.3604 / 0.5694 | 0.3628 / 0.5485 | 4 | 0.3771 | 0.5595 |

Threshold tuning on the archived weighted checkpoint selected `0.40`; test Macro-F1 was `0.3673` and Hamming Score `0.4578`. This threshold result is also superseded because it used the different split.

## Fresh six-epoch CamemBERT runs on the canonical Motivation split

These are separate experiments initialized from pretrained `camembert-base`, not continuations of the earlier runs. Both used the original Motivation assignments from the bundled `data/processed/splits/full-corpus-seed42.json`: 2,142 train / 455 validation / 459 test, seed 42, max sequence length 128, batch size 16, learning rate `2e-5`, AdamW, weight decay `0.01`, and threshold `0.50` during checkpoint selection. The architecture is a pretrained CamemBERT encoder with a six-output linear classification head over the first token representation; training uses `BCEWithLogitsLoss`. Training examples were shuffled; the validation and test examples were not. No learning-rate scheduler or gradient clipping was used. The weighted run computed `negative_train / positive_train` weights from the training partition only. Training was executed on CPU on 2026-12-17 with Python 3.15.2, PyTorch 2.15.0, Transformers 5.27.1, and scikit-learn 1.10.0.

### All epochs: unweighted BCE

Run: `aspect_camembert_unweighted_bce_motivation_split_6epochs`  
Config: `experiments/configs/aspect_camembert_unweighted_6epochs.yaml`  
Checkpoint selected by validation Macro-F1: epoch 6  
Checkpoint: `experiments/runs/aspect_camembert_unweighted_bce_motivation_split_6epochs/checkpoint/model.pt`

| Epoch | Train loss | Validation Macro-F1 | Validation Hamming Score | Presentation F1 | Content F1 | Design F1 | General F1 | Communication F1 | Structure F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5394 | 0.0000 | 0.8011 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 2 | 0.4930 | 0.0000 | 0.8011 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 3 | 0.4800 | 0.0000 | 0.8011 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 4 | 0.4692 | 0.0651 | 0.8048 | 0.0000 | 0.0000 | 0.0000 | 0.3906 | 0.0000 | 0.0000 |
| 5 | 0.4579 | 0.0794 | 0.8095 | 0.0000 | 0.0000 | 0.0000 | 0.4762 | 0.0000 | 0.0000 |
| 6 | 0.4451 | 0.0954 | 0.8132 | 0.0000 | 0.0000 | 0.0000 | 0.5723 | 0.0000 | 0.0000 |

Selected epoch 6 test results at threshold `0.50`:

| Metric | Value |
|---|---:|
| Macro-F1 | 0.0877 |
| Hamming Score | 0.8137 |
| Hamming Loss | 0.1863 |

At this checkpoint, only the General label had nonzero test F1 (`0.5263`); the other five label F1 values were zero.

### All epochs: weighted BCE

Run: `aspect_camembert_weighted_bce_motivation_split_6epochs`  
Config: `experiments/configs/aspect_camembert_weighted_6epochs.yaml`  
Checkpoint selected by validation Macro-F1: epoch 5  
Checkpoint: `experiments/runs/aspect_camembert_weighted_bce_motivation_split_6epochs/checkpoint/model.pt`

Training-set positive weights (`negative / positive`):

| Label | Weight |
|---|---:|
| Presentation | 3.7180616740088106 |
| Content | 2.2065868263473054 |
| Design | 10.516129032258064 |
| General | 1.8790322580645162 |
| Communication | 8.736363636363636 |
| Structure | 6.7328519855595665 |

| Epoch | Train loss | Validation Macro-F1 | Validation Hamming Score | Presentation F1 | Content F1 | Design F1 | General F1 | Communication F1 | Structure F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.1132 | 0.1975 | 0.4908 | 0.1739 | 0.0000 | 0.1391 | 0.5147 | 0.1622 | 0.1950 |
| 2 | 1.0906 | 0.3199 | 0.4974 | 0.3702 | 0.4271 | 0.1841 | 0.4939 | 0.2288 | 0.2152 |
| 3 | 1.0393 | 0.3164 | 0.5923 | 0.3064 | 0.4360 | 0.1660 | 0.5455 | 0.2317 | 0.2129 |
| 4 | 1.0067 | 0.3430 | 0.5553 | 0.3909 | 0.4393 | 0.1894 | 0.5681 | 0.2294 | 0.2408 |
| 5 | 0.9701 | 0.3458 | 0.5458 | 0.4021 | 0.4468 | 0.2230 | 0.5394 | 0.2305 | 0.2331 |
| 6 | 0.9504 | 0.3453 | 0.5355 | 0.3696 | 0.4539 | 0.2215 | 0.5407 | 0.2327 | 0.2537 |

Selected epoch 5 test results at threshold `0.50`:

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| Presentation | 0.1958 | 0.7179 | 0.3077 |
| Content | 0.4625 | 0.5139 | 0.4868 |
| Design | 0.1301 | 0.7442 | 0.2215 |
| General | 0.5641 | 0.5466 | 0.5552 |
| Communication | 0.1609 | 0.9767 | 0.2763 |
| Structure | 0.1801 | 0.8033 | 0.2943 |

Test Macro-F1: `0.3569671385398814`  
Test Hamming Score: `0.5537400145243283`  
Test Hamming Loss: `0.44625998547567175`

### Six-epoch weighted threshold tuning

The epoch-5 weighted checkpoint was reused without retraining. The validation-only threshold grid selected `0.50`.

| Metric | Validation at 0.50 | Test at 0.50 |
|---|---:|---:|
| Macro-F1 | 0.3458 | 0.3570 |
| Hamming Score | 0.5458 | 0.5537 |
| Hamming Loss | 0.4542 | 0.4463 |

The selected threshold equals the default threshold, so this selection does not change predictions. The test result is reported, not used to retune.

Threshold-tuned checkpoint reference: `experiments/runs/aspect_camembert_weighted_bce_motivation_split_6epochs_threshold_tuning/`, reusing the epoch-5 checkpoint at `experiments/runs/aspect_camembert_weighted_bce_motivation_split_6epochs/checkpoint/model.pt`.

## Classical baselines on the canonical Motivation split

These are the corrected runs, trained and evaluated with the canonical `2,142 / 455 / 459` split. The earlier classical runs above used the regenerated split and are not their comparison values.

| Model | Selected threshold | Validation Macro-F1 | Test Macro-F1 | Test Hamming Score |
|---|---:|---:|---:|---:|
| SVC | 0.10 | 0.3041 | 0.3026 | 0.3951 |
| KNN | 0.10 | 0.3113 | 0.3082 | 0.3987 |
| MLP | 0.10 | 0.2484 | 0.2538 | 0.6855 |

Artifacts: `experiments/runs/aspect_legacy_style_{svc,knn,mlp}_motivation_split/`.

## Legacy comparison

The one loadable legacy Aspect artifact is `FL_13_kpp_30_a`, a historical single-label six-class KNN. It reports 0.7370 accuracy and 0.7363 Macro-F1 on its own 460-row stored test partition.

This is **not** directly comparable with the new six-label Binary-Relevance KNN/SVC/MLP results because the datasets, label formulations, test partitions, and metrics differ. The full comparison is in `docs/experiments/aspect_legacy_vs_new_comparison.md`.

## Final comparison and conclusion

The table below compares the corrected experiments on the canonical 2,142 / 455 / 459 split. CamemBERT checkpoint epochs were chosen using validation Macro-F1; classical thresholds were selected using validation Macro-F1. Test data was used only for the final evaluation.

| Model | Selection | Validation Macro-F1 | Test Macro-F1 | Test Hamming Score | Test Hamming Loss |
|---|---|---:|---:|---:|---:|
| CamemBERT, weighted BCE | Epoch 5, threshold 0.50 | 0.3458 | **0.3570** | 0.5537 | 0.4463 |
| KNN, TF-IDF | Threshold 0.10 | 0.3113 | 0.3082 | 0.3987 | 0.6013 |
| SVC, TF-IDF | Threshold 0.10 | 0.3041 | 0.3026 | 0.3951 | 0.6049 |
| MLP, TF-IDF | Threshold 0.10 | 0.2484 | 0.2538 | 0.6855 | 0.3145 |
| CamemBERT, unweighted BCE | Epoch 6, threshold 0.50 | 0.0954 | 0.0877 | **0.8137** | **0.1863** |

Test F1 by Aspect label for the corrected classical runs:

| Label | SVC | KNN | MLP |
|---|---:|---:|---:|
| Presentation | 0.2905 | 0.2945 | 0.2634 |
| Content | 0.4776 | 0.4784 | 0.4264 |
| Design | 0.1020 | 0.1209 | 0.0860 |
| General | 0.5194 | 0.5219 | 0.4875 |
| Communication | 0.1891 | 0.1846 | 0.1197 |
| Structure | 0.2368 | 0.2493 | 0.1399 |

Macro-F1 is the most useful primary comparison for this imbalanced multi-label task because it averages the six label F1 scores equally. On that metric, weighted CamemBERT is the best evaluated model, followed by KNN, SVC, MLP, and unweighted CamemBERT. The weighted model improves test Macro-F1 by about 0.049 over the strongest classical baseline (KNN).

Hamming Score tells a different story: unweighted CamemBERT is highest, but its predictions have nonzero F1 only for General and zero F1 for the other five labels. Its high score is therefore driven by correct negative predictions and should not be used alone to select the model. MLP also has a relatively high Hamming Score while achieving lower Macro-F1 than KNN and SVC.

**Recommendation:** use the six-epoch weighted CamemBERT checkpoint (`aspect_camembert_weighted_bce_motivation_split_6epochs`, selected epoch 5) when choosing one model based on the reported Macro-F1 objective. The validation threshold search selected `0.50`, so no threshold adjustment improved this run. This is the best among the experiments evaluated here, not evidence that it is universally best; the legacy single-label KNN result is not directly comparable, and further tuning or independent-seed evaluation could change the ranking.

The legacy single-label Aspect KNN artifact separately reports Accuracy `0.7370` and Macro-F1 `0.7363` on its own 460-row test set. It is not included in the ranking because it uses a mutually exclusive six-class target and a different historical dataset/split, unlike the new six-independent-label experiments.
