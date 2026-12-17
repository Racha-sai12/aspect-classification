# Projet autonome — axe Aspect

Ce dossier contient le code, les données, le split de référence, les configurations et les résultats nécessaires pour reproduire les expériences multi-label de l'axe Aspect sans importer de code depuis le projet parent.

## Résumé des résultats

Sur le split de référence (2 142 entraînement / 455 validation / 459 test), le meilleur modèle évalué par Macro-F1 test est CamemBERT avec BCE pondérée : **0,3570**, checkpoint de l'époque 5. Le meilleur modèle classique est KNN TF-IDF : **0,3082**. La BCE non pondérée obtient un Hamming Score plus élevé, mais ne détecte que le label Général ; son Macro-F1 n'est que de 0,0877.

Le rapport complet en français, avec les paramètres, étapes, résultats par époque et par label, choix expérimentaux et limites, se trouve dans [`docs/rapport_complet_axe_aspect.md`](docs/rapport_complet_axe_aspect.md).

## Contenu du projet

```text
aspect_axis_standalone/
├── data/
│   ├── raw/Dataset_full.csv                 # corpus nécessaire aux entraînements
│   └── processed/splits/full-corpus-seed42.json
├── docs/rapport_complet_axe_aspect.md       # rapport complet et conclusion
├── experiments/
│   ├── configs/                             # configurations exécutables
│   ├── reference_runs/                      # métriques, historiques et poids de classes
│   └── runs/                                # résultats des nouveaux entraînements
├── src/aspect_classification/               # code autonome des modèles et utilitaires
├── tests/unit/                              # tests du chargeur et des métriques
├── pyproject.toml
└── README.md
```

Les poids binaires des checkpoints entraînés (environ 422 Mo chacun) ne sont pas dupliqués dans ce dossier. Le code télécharge `camembert-base` depuis Hugging Face lors du premier entraînement ou tuning CamemBERT, puis enregistre les checkpoints des nouvelles exécutions sous `experiments/runs/`. Les sorties de référence et les métriques sont incluses. Les modèles classiques n'ont pas besoin de poids pré-entraînés.

## Installation

Depuis le dossier `aspect_axis_standalone` :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Les versions utilisées pour les exécutions canoniques étaient Python 3.15.2, PyTorch 2.15.0, Transformers 5.27.1, scikit-learn 1.10.0, NumPy 2.5.5, pandas 3.1.2 et PyYAML 6.0.5. Le `pyproject.toml` fixe les versions des bibliothèques de calcul et de modélisation. CamemBERT requiert un accès réseau à Hugging Face lors du premier téléchargement de `camembert-base`.

## Lancer et entraîner les modèles

Toutes les commandes sont à exécuter depuis la racine de ce dossier.

### Entraîner CamemBERT pondéré

```bash
python -m aspect_classification.train \
  --config experiments/configs/aspect_camembert_weighted_6epochs.yaml \
  --device cpu
```

Pour un GPU compatible avec PyTorch, remplacer `cpu` par `cuda`.

### Entraîner CamemBERT non pondéré

```bash
python -m aspect_classification.train \
  --config experiments/configs/aspect_camembert_unweighted_6epochs.yaml \
  --device cpu
```

Chaque configuration entraîne six sorties binaires pendant six époques, avec `camembert-base`, longueur maximale 128, batch 16, taux d'apprentissage `2e-5`, AdamW, weight decay `0.01` et graine 42. Le meilleur checkpoint est celui qui obtient le meilleur Macro-F1 sur validation. La BCE pondérée calcule `négatifs_train / positifs_train` séparément pour chaque label.

Chaque `run_id` est unique : le code refuse d'écraser un résultat existant. Avant de relancer une même configuration, changer son `run_id` dans le YAML.

### Optimiser le seuil de CamemBERT sur validation

Après avoir terminé le run pondéré, on peut réutiliser son checkpoint sans le réentraîner :

```bash
python -m aspect_classification.threshold_tuning \
  --source-run-id aspect_camembert_weighted_6epochs \
  --run-id aspect_camembert_weighted_6epochs_threshold_tuning \
  --device cpu
```

Le programme teste les seuils de 0,10 à 0,90 par pas de 0,05, choisit celui qui maximise le Macro-F1 validation, puis évalue une fois le seuil fixé sur test. Le résultat de référence a retenu 0,50, identique au seuil initial.

### Entraîner les modèles classiques

```bash
python -m aspect_classification.baselines \
  --family svc --run-id aspect_svc
python -m aspect_classification.baselines \
  --family knn --run-id aspect_knn
python -m aspect_classification.baselines \
  --family mlp --run-id aspect_mlp
```

Chaque famille entraîne un classifieur indépendant par label sur TF-IDF unigramme/bigramme (`sublinear_tf=True`, `min_df=5`, `max_df=0.7`, normalisation L2). Le vocabulaire est ajusté uniquement sur train. Les paramètres des classifieurs :

- SVC : `C=1.0`, noyau sigmoid, `gamma=1`, probabilités activées, graine 42.
- KNN : 26 voisins, distance euclidienne.
- MLP : paramètres scikit-learn par défaut, graine 42.

Les seuils sont choisis par Macro-F1 sur validation. Le code enregistre les métriques complètes, le seuil et la grille testée.

### Vérifier le projet

```bash
pytest -q
```

Les tests vérifient le chargement du corpus Aspect et le calcul des métriques. Les premiers contrôles de configuration et d'exécution peuvent aussi s'effectuer avec :

```bash
python -m aspect_classification.train --help
python -m aspect_classification.baselines --help
```

## Naviguer dans le code

| Fichier | Rôle |
|---|---|
| `src/aspect_classification/data.py` | Chargement/validation des six labels Aspect et empreinte du corpus |
| `src/aspect_classification/splitting.py` | Chargement du split JSON figé, sans dépendance au projet parent |
| `src/aspect_classification/train.py` | Entraînement CamemBERT pondéré ou non et sélection du checkpoint |
| `src/aspect_classification/threshold_tuning.py` | Recherche du seuil sur validation et évaluation finale |
| `src/aspect_classification/baselines.py` | Entraînement des modèles SVC, KNN et MLP TF-IDF |
| `src/aspect_classification/metrics.py` | Précision, rappel, F1, Macro-F1 et métriques Hamming |
| `src/aspect_classification/tokenizer.py` | Tokenisation CamemBERT |
| `src/aspect_classification/reproducibility.py` | Fixation des graines aléatoires |
| `data/raw/Dataset_full.csv` | Corpus d'entrée |
| `data/processed/splits/full-corpus-seed42.json` | Affectations train/validation/test canoniques |
| `experiments/configs/` | Paramètres d'entraînement CamemBERT |
| `experiments/reference_runs/` | Résultats de référence archivés (sans checkpoints binaires) |
| `experiments/runs/` | Résultats générés par vos commandes |
| `tests/unit/` | Tests ciblés |

Ne pas régénérer ni remplacer le fichier de split si l'objectif est de reproduire les résultats rapportés. Le rapport de référence décrit aussi les expériences historiques sur un autre split ; elles sont explicitement exclues des comparaisons finales.

## Fichiers de résultats de référence inclus

- `experiments/reference_runs/unweighted_6epochs/` : configuration, environnement, historique des six époques et métriques test du modèle non pondéré.
- `experiments/reference_runs/weighted_6epochs/` : les mêmes éléments, plus les poids de classes du modèle pondéré.
- `experiments/reference_runs/weighted_6epochs_threshold_tuning/` : grille et métriques de la recherche de seuil.
- `experiments/reference_runs/{svc,knn,mlp}/` : résultats détaillés des baselines.
- `experiments/runs/standalone_verification_knn/` : exécution de contrôle de KNN relancée depuis ce projet autonome ; elle reproduit le Macro-F1 test de référence (0,3082).

Les résultats sont des références enregistrées ; leurs checkpoints et leurs modèles scikit-learn sérialisés ne sont pas inclus. Les commandes ci-dessus recréent les modèles et les nouvelles sorties localement.
