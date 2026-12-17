# Aspect-Axis: Legacy KNN vs. Newly Rebuilt Classical Baselines

## Scope

This comparison separates two fundamentally different model records:

| Group | Task | Test size | Source |
|---|---|---:|---|
| Legacy KNN artifact | Single-label, six-class Aspect | 460 | Stored artifact `FL_13_kpp_30_a` |
| Newly rebuilt SVC/KNN/MLP | Six independent binary labels | 459 corrected (454 initial) | Motivation split `full-corpus-seed42` |

These groups are **not a controlled like-for-like benchmark**. They use different datasets, label formulations, preprocessing, split sizes, and evaluation protocols.

**Split provenance update:** the first Aspect classical/CamemBERT runs used a regenerated split (2,148 / 454 / 454), not the original Motivation assignments. Those results are exploratory and superseded for same-split comparisons. Corrected runs below use the bundled `data/processed/splits/full-corpus-seed42.json` (fingerprint `dc453727f54f3b12`; 2,142 / 455 / 459).

## 1. Legacy artifact replay

The only loadable legacy artifact that is clearly Aspect-related is:

```text
legacy/PFE_sentiment_analysis-master/classification/models/FL_13_kpp_30_a
```

It is a `KNeighborsClassifier` with stored predictions and labels. The artifact reports:

- Test rows: 460
- Class formulation: mutually-exclusive six-class Aspect
- Split: the legacy artifact's own stored test partition
- Vectorizer: TF-IDF with stored one-to-three word n-grams
- Accuracy: 0.7370
- Macro-F1: 0.7363
- Weighted-F1: 0.7343

The stored artifact loaded only with compatibility warnings from the old scikit-learn/pandas environment. It was created with scikit-learn 0.24.2 and cannot be treated as a fully reproducible modern replay.

| Legacy class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Contenu (`C`) | 0.8382 | 0.7500 | 0.7917 | 76 |
| Communication (`CO`) | 0.7647 | 0.8442 | 0.8025 | 77 |
| Design (`D`) | 0.7342 | 0.7733 | 0.7532 | 75 |
| General (`G`) | 0.7059 | 0.6000 | 0.6486 | 80 |
| Presentation (`P`) | 0.6533 | 0.6125 | 0.6323 | 80 |
| Structure (`S`) | 0.7294 | 0.8611 | 0.7898 | 72 |

No saved legacy SVC or MLP Aspect artifact was used. The file named `FLV_11_rna_30_at` is Attitude, not Aspect.

## 2. Initial rebuilt classical baselines (superseded split)

The three new baselines use the six Aspect columns from `Dataset_full.csv` as independent binary labels:

- Presentation
- Content
- Design
- General
- Communication
- Structure

Each family was implemented with Binary Relevance: six classifiers per family.

### Shared setup

- Dataset: `data/raw/Dataset_full.csv`
- Frozen split: `full-corpus-seed42`
- Train / validation / test: 2,148 / 454 / 454
- TF-IDF: unigram/bigram, `sublinear_tf=True`, `min_df=5`, `max_df=0.7`, `norm=l2`
- TF-IDF fitted on training rows only
- Threshold selected on validation Macro-F1
- Test evaluated once after threshold selection

### Test results

| New model | Selected threshold | Test Macro-F1 | Test Hamming Score | Test Hamming Loss |
|---|---:|---:|---:|---:|
| SVC | 0.10 | 0.2977 | 0.4262 | 0.5738 |
| KNN | 0.10 | 0.3120 | 0.4258 | 0.5742 |
| MLP | 0.10 | 0.2534 | 0.6847 | 0.3153 |

The MLP and KNN/SVC baselines should not be ordered primarily by Macro-F1 here because MLP Hamming Score differs because of both the model and threshold behavior.

## 3. Corrected results on the original Motivation split

These classical and CamemBERT runs share the original Motivation split assignments:

| Model | Threshold | Test Macro-F1 | Test Hamming Score | Test Hamming Loss |
|---|---:|---:|---:|---:|
| SVC | 0.10 | 0.3026 | 0.3951 | 0.6049 |
| KNN | 0.10 | 0.3082 | 0.3987 | 0.6013 |
| MLP | 0.10 | 0.2538 | 0.6855 | 0.3145 |
| CamemBERT unweighted, 6 epochs (epoch 6) | 0.50 | 0.0877 | 0.8137 | 0.1863 |
| CamemBERT weighted, 6 epochs (epoch 5) | 0.50 | 0.3570 | 0.5537 | 0.4463 |

Validation-only threshold search for the weighted model selected `0.50`, so it matches the fixed-threshold result.

## 4. Why a direct legacy ranking is invalid

The legacy result uses:

- the smaller historical 1,531-row dataset,
- a mutually-exclusive six-class target,
- the legacy artifact's own 460-row test partition,
- legacy preprocessing and TF-IDF vocabulary,
- plain six-class accuracy/Macro-F1.

The corrected new results use:

- the 3,056-row full corpus,
- six independent 0/1 labels,
- a 459-row held-out test partition,
- only the legacy regex preprocessing adaptation,
- per-label Macro-F1 and Hamming metrics.

The legacy Macro-F1 of 0.7363 is therefore not directly comparable with the corrected KNN Macro-F1 of 0.3082. The earlier 0.3120 KNN value came from the different regenerated split and is superseded.

## 5. Model-specific conclusion

- The only replayable legacy result available is KNN.
- It scores 0.7370 accuracy and 0.7363 Macro-F1 on its own historical test partition.
- The corrected newly rebuilt KNN has test Macro-F1 0.3082 on the full-corpus binary-relevance protocol.
- The numbers cannot establish that either KNN is better than the other.
- The new SVC and MLP results are evidence about the newly adapted Binary-Relevance baselines, not validated historical legacy implementations.
