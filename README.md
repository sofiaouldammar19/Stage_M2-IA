# stage_llm — Active learning et augmentation pour la reconnaissance de concepts (NER) sur MEDIA

Projet de stage de fin d'études évaluant l'apport d'un **cycle d'active learning**
(annotation automatique, correction manuelle, ré-entraînement) et de
**l'augmentation de données** sur un modèle de reconnaissance de concepts entraîné
sur le corpus **MEDIA** (dialogues de réservation hôtelière).

## But du stage

Améliorer la reconnaissance des concepts d'un modèle de type CamemBERT,
**en particulier pour les concepts rares ou jamais vus** à l'entraînement, en
enrichissant le corpus d'apprentissage par un processus d'active learning plutôt
que par de la donnée synthétique brute non vérifiée.

La performance est mesurée par le **CER** (Concept Error Rate) et le **F1**,
calculés par concept, pour identifier non seulement l'amélioration globale mais
**quels concepts précisément** gagnent ou perdent.

## Méthodologie : cycle d'active learning

Plutôt que d'ajouter directement des phrases synthétiques, on a suivi une boucle
d'active learning qui garantit la qualité des annotations ajoutées :

1. **Génération** (`generation/`) : production de phrases candidates via LLaMA 70B
   pour couvrir les concepts sous-représentés.
2. **Pré-annotation automatique** : les phrases candidates sont annotées en
   concepts par les **modèles originaux** (CameMedia / camembertav2), entraînés
   sur MEDIA seul.
3. **Correction manuelle** : ces pré-annotations sont **relues et corrigées à la
   main**, ce qui produit des exemples fiables et ciblés sur les concepts
   faibles — c'est le cœur de l'active learning : on ne réentraîne que sur des
   données vérifiées, pas sur du bruit de génération.
4. **Ré-entraînement (fine-tuning)** (`training/`) : les modèles sont réentraînés
   sur MEDIA + les phrases corrigées, donnant les versions augmentées
   (CamMedPhActivLr et CamV2MedPhActivLr).
5. **Évaluation par concept** (`scripts/`, `evaluation/`) : profiling du CER par
   concept, fusion baseline / augmenté, et graphes de variation de CER.

## Modèles comparés

| Famille        | Baseline (MEDIA seul) | Augmenté (active learning) |
|----------------|-----------------------|----------------------------|
| CamemBERT v1   | CameMedia             | CamMedPhActivLr            |
| CamemBERTav2   | camembertav2          | CamV2MedPhActivLr          |

Les deux modèles augmentés partagent le même corpus enrichi
(`train_ph_activ_lr.conll`), ce qui permet une comparaison à dose égale entre les
deux modèles de base.

## Derniers résultats

| Modèle                          | CER test | F1 test | CER dev | F1 dev  |
|---------------------------------|----------|---------|---------|---------|
| CameMedia (baseline v1)         | 7,65     | 89,34   | 8,88    | 89,42   |
| camembertav2 (baseline v2)      | 7,81     | 89,05   | 8,52    | 88,98   |
| CamMedPhActivLr (augmenté v1)   | 7,49     | 89,43   | 8,16    | 89,29   |
| **CamV2MedPhActivLr (augmenté v2)** | **6,90** | **89,82** | 8,19 | **89,77** |

(CER : plus bas = mieux ; F1 : plus haut = mieux. Valeurs en %.)

**Principaux constats :**

- Le cycle d'active learning **améliore les deux modèles** par rapport à leur
  baseline, en CER comme en F1, sur test et sur dev.
- **CamV2MedPhActivLr est le meilleur modèle** : CER test 6,90 % et F1 test
  89,82 %, soit le meilleur compromis des deux métriques.
- L'analyse par concept montre que le gain se concentre sur les concepts
  **ciblés** (absents / à revoir), les concepts déjà bien appris restant stables.
- Les concepts **jamais vus** (`nom-client`, `localisation-pays`,
  `nombre-restaurant`, `sejour-nbLitBebe`) sont les plus fortement améliorés.
- **CamemBERTav2 est plus stable que CamemBERT v1** : mêmes gains, sans les fortes
  dégradations observées chez v1 (visible sur dev et test).
- Réserve : les variations extrêmes portent sur des concepts à très faible
  support (< 5 occurrences) et sont à interpréter avec prudence.

## Structure du projet

- `scripts/` : profiling d'erreur par concept, fusion des profils
- `training/` : code de fine-tuning des modèles CamemBERT
- `generation/` : génération des phrases candidates (LLaMA 70B)
- `evaluation/` : visualisation, graphes de delta CER
- `concepts/`, `analyse_conc/` : profils d'erreur (CSV) et analyses
- `models/` : poids des modèles (non versionnés, voir .gitignore)
- `data/` : corpus MEDIA et phrases annotées/corrigées (non versionnés)

## Installation

```bash
pip install -r requirements_env_full_ft.txt
```

Ou pour recréer l'environnement conda complet :

```bash
conda env create -f env_full_ft.yml
```

## Remarques

Les dossiers `models/`, `data/` et `logs/` ne sont pas inclus dans le dépôt car
trop volumineux. Ils doivent être recréés (génération, correction manuelle,
fine-tuning) ou obtenus séparément.
