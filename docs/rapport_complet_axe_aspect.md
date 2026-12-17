# Rapport complet des expériences — Axe Aspect

## 1. Synthèse

Ce rapport décrit la préparation des données, les choix méthodologiques, l'entraînement, l'évaluation et la comparaison des modèles de l'axe Aspect. Les expériences finales comparables utilisent les mêmes commentaires et les mêmes partitions que les expériences Motivation de référence.

**Meilleur modèle évalué : CamemBERT avec BCE pondérée**, sélectionné à l'époque 5. Il obtient un Macro-F1 test de **0,3570**, contre **0,3082** pour le meilleur modèle classique (KNN TF-IDF). Le seuil final est 0,50. La recherche de seuil sur validation a retenu cette même valeur et n'a donc pas modifié les prédictions.

Le Macro-F1 est retenu comme critère principal, car les six labels ont le même poids dans cette moyenne. Le Hamming Score, qui favorise aussi les prédictions négatives correctes, doit être interprété avec prudence : le CamemBERT sans pondération obtient le meilleur score Hamming (0,8137), mais ne détecte que le label Général et a un F1 nul sur les cinq autres labels.

Cette conclusion signifie que CamemBERT pondéré est le meilleur **parmi les modèles évalués et selon le Macro-F1**. Elle ne démontre pas qu'il sera supérieur pour tout usage, toute métrique ou tout autre échantillon.

## 2. Définition de la tâche et données

### 2.1 Labels Aspect

La tâche est une classification multi-label : chaque commentaire est associé à six indicateurs binaires indépendants. Plusieurs labels peuvent donc être vrais pour un même commentaire.

| Label utilisé par le modèle | Colonne d'origine |
|---|---|
| Présentation | `Présentation` |
| Contenu | `Contenu` |
| Design | `Design` |
| Général | `Général` |
| Communication | `Communication` |
| Structure | `Structure` |

Le corpus complet contient 3 056 commentaires. Les effectifs positifs observés sont :

| Label | Positifs | Proportion du corpus |
|---|---:|---:|
| Présentation | 634 | 20,7 % |
| Contenu | 953 | 31,2 % |
| Design | 268 | 8,8 % |
| Général | 1 071 | 35,0 % |
| Communication | 304 | 9,9 % |
| Structure | 392 | 12,8 % |

La fréquence varie fortement entre labels. Cette asymétrie justifie de comparer une BCE standard à une BCE qui pénalise davantage les erreurs sur les positifs des labels minoritaires.

### 2.2 Split de référence

Les expériences finales Aspect réutilisent le split Motivation canonique :

- Identifiant : `full-corpus-seed42`
- Fichier : [`data/processed/splits/full-corpus-seed42.json`](../data/processed/splits/full-corpus-seed42.json)
- Graine : 42
- Empreinte du jeu : `dc453727f54f3b12`
- Entraînement : 2 142 commentaires
- Validation : 455 commentaires
- Test : 459 commentaires

Le fichier du split contient les affectations par identifiant de commentaire. Les modèles CamemBERT et SVC/KNN/MLP corrigés utilisent ces mêmes affectations. Le jeu de test est réservé à l'évaluation finale ; les époques et seuils sont choisis à partir de la validation.

**Correction de provenance importante :** certaines premières expériences Aspect ont utilisé un split régénéré sous le même identifiant mais différent du split canonique : 2 148 / 454 / 454, empreinte `78e7bb6380083277`. Elles sont signalées ci-dessous comme historiques/supersédées et ne sont pas incluses dans le classement final.

## 3. Protocole commun et critères d'évaluation

### 3.1 Sélection et évaluation

1. Charger les données et le split figé.
2. Entraîner sur la partition d'entraînement.
3. Calculer les métriques de validation à chaque époque pour CamemBERT, ou à chaque seuil candidat pour les modèles classiques.
4. Choisir l'époque ou le seuil qui maximise le Macro-F1 de validation.
5. Évaluer une seule fois les paramètres sélectionnés sur le jeu de test.

Pour CamemBERT, les checkpoints sont sélectionnés selon le Macro-F1 de validation à seuil 0,50. Pour les modèles classiques, le seuil est choisi sur validation. La recherche de seuil CamemBERT réutilise le checkpoint entraîné : elle ne réentraîne pas le réseau.

### 3.2 Métriques

- **Précision, rappel et F1 par label** : décrivent les performances de chacun des six labels.
- **Macro-F1** : moyenne non pondérée des six F1 ; c'est la métrique principale de sélection et de comparaison.
- **Hamming Score** : fraction des décisions binaires correctes sur l'ensemble des commentaires et des labels.
- **Hamming Loss** : fraction de ces décisions binaires erronées ; elle vaut `1 - Hamming Score`.

Le corpus est clairsemé en labels positifs. Un modèle qui prédit surtout zéro peut donc obtenir un Hamming Score élevé sans reconnaître les labels rares. C'est pourquoi Macro-F1 et F1 par label sont nécessaires pour interpréter les résultats.

## 4. Expériences CamemBERT

### 4.1 Architecture et paramètres communs

L'implémentation est dans [`src/aspect_classification/train.py`](../src/aspect_classification/train.py). Le réseau utilise `camembert-base` pré-entraîné et une couche linéaire à six sorties appliquée à la représentation du premier token. Chaque sortie produit un logit pour un label. La fonction de perte est `BCEWithLogitsLoss`.

| Paramètre | Valeur |
|---|---|
| Modèle pré-entraîné | `camembert-base` |
| Nombre de sorties | 6 logits indépendants |
| Longueur maximale | 128 tokens |
| Taille de batch | 16 |
| Taux d'apprentissage | `2e-5` |
| Optimiseur | AdamW |
| Weight decay | `0.01` |
| Graine | 42 |
| Décision | sigmoid puis seuil `>= 0,50` |
| Sélection de checkpoint | Macro-F1 de validation |
| Appareil pour les expériences canoniques | CPU |
| Versions de l'environnement canonique | Python 3.15.2, PyTorch 2.15.0, Transformers 5.27.1, scikit-learn 1.10.0 |

Les exemples d'entraînement sont mélangés à chaque époque ; validation et test ne le sont pas. Aucune planification du taux d'apprentissage ni aucun gradient clipping n'est utilisé.

### 4.2 Pourquoi comparer BCE standard et BCE pondérée ?

La BCE standard apprend les six décisions sans rééquilibrer explicitement les classes. Avec des labels rares, le réseau peut privilégier la prédiction négative, qui est fréquente.

La variante pondérée applique pour chaque label un poids aux exemples positifs :

`poids(label) = nombre de négatifs dans train / nombre de positifs dans train`

Les poids sont calculés exclusivement sur la partition d'entraînement :

| Label | Poids positif |
|---|---:|
| Présentation | 3,7181 |
| Contenu | 2,2066 |
| Design | 10,5161 |
| Général | 1,8790 |
| Communication | 8,7364 |
| Structure | 6,7329 |

Cette stratégie doit permettre au modèle d'apprendre les labels moins fréquents, au prix possible d'une hausse des faux positifs.

### 4.3 CamemBERT non pondéré — six époques, split canonique

- Exécution : `aspect_camembert_unweighted_bce_motivation_split_6epochs`
- Configuration : [`aspect_camembert_unweighted_6epochs.yaml`](../experiments/configs/aspect_camembert_unweighted_6epochs.yaml)
- Sélection : époque 6, meilleur Macro-F1 validation
- Seuil : 0,50

Chaque cellule de F1 par label correspond au F1 de validation à seuil 0,50.

| Époque | Perte train | Macro-F1 val. | Hamming Score val. | Présentation | Contenu | Design | Général | Communication | Structure |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,5394 | 0,0000 | 0,8011 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| 2 | 0,4930 | 0,0000 | 0,8011 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| 3 | 0,4800 | 0,0000 | 0,8011 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| 4 | 0,4692 | 0,0651 | 0,8048 | 0,0000 | 0,0000 | 0,0000 | 0,3906 | 0,0000 | 0,0000 |
| 5 | 0,4579 | 0,0794 | 0,8095 | 0,0000 | 0,0000 | 0,0000 | 0,4762 | 0,0000 | 0,0000 |
| 6 | 0,4451 | 0,0954 | 0,8132 | 0,0000 | 0,0000 | 0,0000 | 0,5723 | 0,0000 | 0,0000 |

Résultats test du checkpoint sélectionné :

| Macro-F1 | Hamming Score | Hamming Loss |
|---:|---:|---:|
| 0,0877 | 0,8137 | 0,1863 |

Sur le test, le F1 de Général vaut 0,5263 ; les cinq autres F1 valent zéro. Le Hamming Score élevé vient donc principalement des décisions négatives correctes, et ne signifie pas que le modèle couvre correctement les six aspects.

### 4.4 CamemBERT pondéré — six époques, split canonique

- Exécution : `aspect_camembert_weighted_bce_motivation_split_6epochs`
- Configuration : [`aspect_camembert_weighted_6epochs.yaml`](../experiments/configs/aspect_camembert_weighted_6epochs.yaml)
- Sélection : époque 5, meilleur Macro-F1 validation
- Seuil : 0,50

| Époque | Perte train | Macro-F1 val. | Hamming Score val. | Présentation | Contenu | Design | Général | Communication | Structure |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,1132 | 0,1975 | 0,4908 | 0,1739 | 0,0000 | 0,1391 | 0,5147 | 0,1622 | 0,1950 |
| 2 | 1,0906 | 0,3199 | 0,4974 | 0,3702 | 0,4271 | 0,1841 | 0,4939 | 0,2288 | 0,2152 |
| 3 | 1,0393 | 0,3164 | 0,5923 | 0,3064 | 0,4360 | 0,1660 | 0,5455 | 0,2317 | 0,2129 |
| 4 | 1,0067 | 0,3430 | 0,5553 | 0,3909 | 0,4393 | 0,1894 | 0,5681 | 0,2294 | 0,2408 |
| 5 | 0,9701 | **0,3458** | 0,5458 | 0,4021 | 0,4468 | 0,2230 | 0,5394 | 0,2305 | 0,2331 |
| 6 | 0,9504 | 0,3453 | 0,5355 | 0,3696 | 0,4539 | 0,2215 | 0,5407 | 0,2327 | 0,2537 |

Métriques test par label du checkpoint de l'époque 5 :

| Label | Précision | Rappel | F1 |
|---|---:|---:|---:|
| Présentation | 0,1958 | 0,7179 | 0,3077 |
| Contenu | 0,4625 | 0,5139 | 0,4868 |
| Design | 0,1301 | 0,7442 | 0,2215 |
| Général | 0,5641 | 0,5466 | 0,5552 |
| Communication | 0,1609 | 0,9767 | 0,2763 |
| Structure | 0,1801 | 0,8033 | 0,2943 |

| Macro-F1 | Hamming Score | Hamming Loss |
|---:|---:|---:|
| **0,3570** | 0,5537 | 0,4463 |

La pondération améliore nettement le Macro-F1 et donne un F1 non nul aux six labels. Les rappels élevés de Design, Communication et Structure accompagnés de précisions faibles signalent toutefois de nombreux faux positifs. Le choix de pondérer les positifs améliore donc la couverture des labels rares, mais ne résout pas entièrement leur difficulté.

### 4.5 Recherche de seuil sur CamemBERT pondéré

Le checkpoint de l'époque 5 a été réutilisé sans réentraînement. Les seuils de 0,10 à 0,90, par pas de 0,05, ont été comparés sur validation avec le Macro-F1. Le seuil retenu est **0,50**, identique au seuil initial.

| Mesure au seuil 0,50 | Validation | Test |
|---|---:|---:|
| Macro-F1 | 0,3458 | 0,3570 |
| Hamming Score | 0,5458 | 0,5537 |
| Hamming Loss | 0,4542 | 0,4463 |

Le test n'a pas servi à choisir ou ajuster ce seuil. Puisque la recherche retrouve 0,50, le tuning n'apporte aucune différence de prédiction dans cette expérience.

## 5. Modèles classiques TF-IDF

L'implémentation est dans [`src/aspect_classification/baselines.py`](../src/aspect_classification/baselines.py). Chaque famille entraîne six classifieurs binaires indépendants (approche *Binary Relevance*), un par label. Cette formulation rend la comparaison cohérente avec les six sorties de CamemBERT.

### 5.1 Prétraitement et vectorisation

Le texte est converti en minuscules, les balises HTML et caractères non retenus sont supprimés, puis les espaces sont normalisés. Le TF-IDF est ajusté uniquement sur les textes d'entraînement ; validation et test utilisent le vocabulaire ainsi appris.

| Paramètre TF-IDF | Valeur |
|---|---|
| N-grammes | unigrammes et bigrammes (`ngram_range=(1, 2)`) |
| `sublinear_tf` | `True` |
| `min_df` | 5 |
| `max_df` | 0,7 |
| Normalisation | L2 |

Les seuils candidats vont de 0,10 à 0,90 par pas de 0,05. Le seuil commun qui maximise le Macro-F1 validation est figé avant le calcul des métriques test.

### 5.2 Classifieurs et paramètres

| Modèle | Paramètres explicitement fixés |
|---|---|
| SVC | `C=1.0`, `kernel="sigmoid"`, `gamma=1`, `probability=True`, `random_state=42` ; `degree=3` est défini mais n'intervient pas pour le noyau sigmoid |
| KNN | `n_neighbors=26`, `metric="euclidean"` |
| MLP | `random_state=42` ; autres paramètres par défaut de scikit-learn (`hidden_layer_sizes=(100,)`, activation ReLU, solveur Adam, `max_iter=200`, notamment) |

Les probabilités sont utilisées pour SVC/KNN/MLP, puis converties en décisions binaires à l'aide du seuil retenu sur validation.

### 5.3 Résultats classiques sur le split canonique

| Modèle | Seuil choisi | Macro-F1 validation | Macro-F1 test | Hamming Score test | Hamming Loss test |
|---|---:|---:|---:|---:|---:|
| SVC | 0,10 | 0,3041 | 0,3026 | 0,3951 | 0,6049 |
| KNN | 0,10 | 0,3113 | **0,3082** | 0,3987 | 0,6013 |
| MLP | 0,10 | 0,2484 | 0,2538 | 0,6855 | 0,3145 |

F1 test par label :

| Label | SVC | KNN | MLP |
|---|---:|---:|---:|
| Présentation | 0,2905 | 0,2945 | 0,2634 |
| Contenu | 0,4776 | 0,4784 | 0,4264 |
| Design | 0,1020 | 0,1209 | 0,0860 |
| Général | 0,5194 | 0,5219 | 0,4875 |
| Communication | 0,1891 | 0,1846 | 0,1197 |
| Structure | 0,2368 | 0,2493 | 0,1399 |

KNN obtient le meilleur Macro-F1 classique ; il devance légèrement SVC. MLP obtient un Hamming Score plus élevé, mais un Macro-F1 inférieur, ce qui reflète un compromis différent entre les étiquettes positives et négatives, et non une meilleure détection uniforme des aspects.

## 6. Comparaison finale des modèles corrigés

Tous les résultats de cette comparaison utilisent le split canonique 2 142 / 455 / 459. Le Macro-F1 est le critère principal.

| Rang Macro-F1 | Modèle | Sélection | Macro-F1 validation | Macro-F1 test | Hamming Score test | Hamming Loss test |
|---:|---|---|---:|---:|---:|---:|
| 1 | **CamemBERT, BCE pondérée** | époque 5, seuil 0,50 | 0,3458 | **0,3570** | 0,5537 | 0,4463 |
| 2 | KNN TF-IDF | seuil 0,10 | 0,3113 | 0,3082 | 0,3987 | 0,6013 |
| 3 | SVC TF-IDF | seuil 0,10 | 0,3041 | 0,3026 | 0,3951 | 0,6049 |
| 4 | MLP TF-IDF | seuil 0,10 | 0,2484 | 0,2538 | 0,6855 | 0,3145 |
| 5 | CamemBERT, BCE non pondérée | époque 6, seuil 0,50 | 0,0954 | 0,0877 | **0,8137** | **0,1863** |

CamemBERT pondéré gagne environ **0,049 point de Macro-F1 test** sur le meilleur modèle classique, KNN. Le F1 par label et le comportement de la BCE non pondérée montrent pourquoi le Hamming Score seul ne convient pas à la sélection : les prédictions négatives dominent le corpus, et un modèle qui ignore cinq labels peut malgré tout obtenir beaucoup de décisions correctes.

### Conclusion et choix recommandé

Pour une application qui cherche à reconnaître les six labels Aspect et dont l'objectif est d'équilibrer leur performance, le choix recommandé parmi les expériences actuelles est le **CamemBERT pondéré à six époques, checkpoint de l'époque 5**. Il possède le meilleur Macro-F1 test parmi les modèles corrigés et un F1 non nul sur chaque label.

Le KNN TF-IDF constitue le meilleur modèle classique et une référence plus légère. Le MLP n'est pas retenu malgré son Hamming Score supérieur à celui de KNN/SVC, car son Macro-F1 est plus faible. Le CamemBERT non pondéré n'est pas recommandé pour la prédiction des six aspects : son score Hamming est trompeur puisqu'il ne prédit effectivement que Général.

La recommandation est conditionnelle aux données, au split, à la graine et à la métrique étudiés. Une évaluation avec plusieurs graines, une calibration ou des seuils propres à chaque label pourrait modifier les résultats ; elle n'a pas été réalisée ici.

## 7. Essais historiques conservés, mais exclus du classement final

### 7.1 Premiers modèles classiques sur le split régénéré

Ces exécutions ont utilisé 2 148 / 454 / 454 au lieu du split canonique :

| Modèle | Seuil | Macro-F1 test | Hamming Score test |
|---|---:|---:|---:|
| SVC | 0,10 | 0,2977 | 0,4262 |
| KNN | 0,10 | 0,3120 | 0,4258 |
| MLP | 0,10 | 0,2534 | 0,6847 |

Elles sont conservées comme historique et ne doivent pas être comparées aux modèles finaux.

### 7.2 Premières expériences CamemBERT de trois époques

Les premières expériences CamemBERT (BCE standard et pondérée) ont également utilisé le split régénéré. Le modèle standard a choisi l'époque 1, prédit aucun positif à seuil 0,50 et obtenu un Macro-F1 validation/test de 0,0000. Le modèle pondéré a choisi l'époque 2.

Pour ce run pondéré de trois époques, le Macro-F1 validation par époque était :

| Époque | Macro-F1 val. | Hamming Score val. |
|---:|---:|---:|
| 1 | 0,2605 | 0,4706 |
| 2 | 0,3426 | 0,5110 |
| 3 | 0,3142 | 0,4842 |

Au checkpoint de l'époque 2 et au seuil 0,50, le Macro-F1 test était 0,3526 et le Hamming Score 0,5154. La recherche de seuil sur validation a sélectionné 0,45 ; le Macro-F1 test était alors 0,3500 et le Hamming Score 0,4086. Ces résultats ne sont pas comparables au classement final car ils utilisent l'autre split.

### 7.3 Six époques CamemBERT sur le split régénéré

Chaque cellule ci-dessous indique `Macro-F1 validation / Hamming Score validation`. Ces exécutions ont été lancées à nouveau depuis `camembert-base`, elles ne poursuivent pas les checkpoints de trois époques. Elles utilisent toujours le split régénéré et sont donc exclues du classement final.

| Run | Ép. 1 | Ép. 2 | Ép. 3 | Ép. 4 | Ép. 5 | Ép. 6 | Meilleure époque | Macro-F1 test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BCE non pondérée | 0,0000 / 0,8014 | 0,0000 / 0,8014 | 0,0000 / 0,8014 | 0,0898 / 0,8062 | 0,0886 / 0,8065 | 0,0693 / 0,8113 | 4 | 0,0836 |
| BCE pondérée | 0,2605 / 0,4706 | 0,3426 / 0,5110 | 0,3142 / 0,4842 | 0,3632 / 0,5452 | 0,3604 / 0,5694 | 0,3628 / 0,5485 | 4 | 0,3771 |

Sur le checkpoint pondéré, le seuil choisi par validation était 0,40 ; le Macro-F1 test après tuning était 0,3673. Ce résultat est lui aussi associé au split régénéré.

## 8. Modèle historique à six classes : comparaison non équivalente

Un artefact KNN historique Aspect, `FL_13_kpp_30_a`, a été rejoué à partir de prédictions enregistrées. Il traite l'Aspect comme **une classe unique parmi six classes mutuellement exclusives**, sur son ancien corpus et son propre test de 460 lignes. Il obtient une Accuracy de 0,7370, un Macro-F1 de 0,7363 et un Weighted-F1 de 0,7343.

Ces valeurs ne peuvent pas être classées face aux nouveaux modèles : la cible, le corpus, le split, le prétraitement et le protocole de métriques sont différents. Le résultat historique ne démontre donc pas que ce KNN est meilleur que le KNN ou CamemBERT multi-label. Aucun artefact SVC ou MLP historique Aspect équivalent n'a été utilisé.

La comparaison détaillée de cet artefact se trouve dans [`aspect_legacy_vs_new_comparison.md`](./aspect_legacy_vs_new_comparison.md).

## 9. Justification des choix expérimentaux

1. **Six sorties binaires plutôt qu'une classe unique** : le corpus encode six colonnes Aspect pouvant être présentes simultanément. La formulation multi-label conserve cette information.
2. **Même split que Motivation** : rendre les résultats directement comparables sur les mêmes commentaires et éviter de confondre l'effet du modèle avec celui d'un autre découpage.
3. **BCE standard et pondérée** : mesurer l'effet de la rareté des labels sur le réseau. Les poids sont calculés sur train uniquement pour éviter la fuite d'information.
4. **Six époques redémarrées depuis le modèle pré-entraîné** : répondre à la demande d'ajouter trois époques tout en comparant des entraînements frais de six époques plutôt que de reprendre un checkpoint antérieur.
5. **Sélection sur validation** : choisir checkpoint et seuil sans consulter les scores test pour le réglage.
6. **SVC, KNN et MLP TF-IDF** : fournir des références classiques à partir des mêmes textes, labels et partitions. Le TF-IDF n'est ajusté que sur train.
7. **Macro-F1 comme critère principal** : les fréquences sont inégales ; la moyenne non pondérée évite que Général ou Contenu domine la conclusion.
8. **Conserver les essais sur l'ancien split en les marquant supersédés** : préserver la traçabilité, sans les mélanger aux résultats canoniques.

## 10. Limites et reproductibilité

- Les expériences finales utilisent une seule graine et un seul split ; aucune variance inter-split n'est estimée.
- Les seuils des modèles classiques sont communs aux six labels ; le tuning par label n'a pas été testé.
- Les seuils sont optimisés pour le Macro-F1 validation, qui ne garantit pas la meilleure calibration ni le meilleur compromis métier.
- Les scores de classes rares, notamment Design, restent faibles.
- Les exécutions SVC ont émis un avertissement de dépréciation lié à `probability=True` ; les exécutions MLP ont émis un avertissement de convergence. Les résultats sont enregistrés, mais ces avertissements méritent une attention avant une utilisation en production.
- L'artefact KNN historique a été construit avec scikit-learn 0.24.2 et a nécessité une compatibilité d'environnement lors de sa lecture.
- Les résultats et choix détaillés sont également consignés dans [`aspect_modeling_summary.md`](./aspect_modeling_summary.md), tandis que le code des modèles se trouve dans [`src/aspect_classification/`](../src/aspect_classification/).

## 11. Conclusion générale

Le choix expérimental qui répond le mieux à l'objectif de prédire l'ensemble des six aspects est la **BCE pondérée avec CamemBERT**, checkpoint sélectionné à l'époque 5. Elle atteint le meilleur Macro-F1 test (0,3570) parmi les modèles multi-label sur le split canonique et obtient des résultats non nuls pour chaque label.

Le choix est soutenu par une comparaison contrôlée du split et de la sélection, mais reste un meilleur modèle observé dans ce protocole, pas une garantie de performance universelle. Le KNN TF-IDF (Macro-F1 0,3082) est la meilleure alternative classique. Le Hamming Score élevé du modèle non pondéré ne justifie pas son choix, car il masque l'absence de prédictions positives sur cinq labels.
