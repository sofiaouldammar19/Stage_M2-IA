# Active Learning for Concept Recognition on MEDIA

This is the repository for a Master's internship project studying **active
learning and data augmentation** for spoken-language concept recognition (NER)
on the **MEDIA** corpus (French hotel-booking dialogues).

The goal is to improve concept recognition — especially for **rare or unseen
concepts** — by enriching the training corpus through an active-learning loop
(LLM generation, automatic pre-annotation, manual correction, re-training),
rather than through unchecked synthetic data. Performance is measured with the
**Concept Error Rate (CER)** and **F1**, computed per concept.

## Method

The pipeline follows an active-learning loop that guarantees the quality of the
annotations added to the training set:

1. **Generation** — candidate sentences are generated with **LLaMA 70B** to cover
   under-represented concepts.
2. **Automatic pre-annotation** — the candidates are labelled by the **original
   models** (trained on MEDIA only).
3. **Manual correction** — these pre-annotations are reviewed and corrected by
   hand, yielding reliable, targeted examples for the weak concepts.
4. **Re-training (fine-tuning)** — the models are fine-tuned on MEDIA + the
   corrected sentences, producing the augmented models.
5. **Per-concept evaluation** — CER profiling per concept, baseline/augmented
   merge, and delta-CER plots.

## Repository structure

├── generation/ # LLaMA 70B candidate generation
├── training/ # Fine-tuning of CamemBERT / CamemBERTav2
├── scripts/
│ ├── error_profiling.py # Per-concept CER from dev/test predictions
│ └── fusion_profils_erreur.py # Baseline/augmented merge, delta CER & counts
├── evaluation/
│ └── delta_cer_graphe.py # Per-concept delta-CER plots (dev / test)
├── concepts/ # Error-profile CSVs and merged results
├── analyse_conc/ # Concept-level analyses
├── data/ # MEDIA corpus, annotated/corrected sentences (not versioned)
├── models/ # Model weights (not versioned)
├── logs/ # Run logs (not versioned)
├── requirements_env_full_ft.txt

## Models

Two base-model families, each in an original version (trained on MEDIA only) and
an augmented version (trained on MEDIA + corrected sentences). Both augmented
models share the same enriched corpus (`train_ph_activ_lr.conll`), allowing a
fair, equal-dose comparison between the two base models.

| Family        | Base model    | Baseline (MEDIA only) | Augmented (active learning) |
|---------------|---------------|-----------------------|-----------------------------|
| CamemBERT v1  | camembert     | CameMedia             | CamMedPhActivLr             |
| CamemBERTav2  | camembertav2  | camembertav2          | CamV2MedPhActivLr           |

## Results

Concept Error Rate (lower is better) and F1 (higher is better), in %.

| Model                             | CER test | F1 test | CER dev | F1 dev  |
|-----------------------------------|----------|---------|---------|---------|
| CameMedia (baseline v1)           | 7.65     | 89.34   | 8.88    | 89.42   |
| camembertav2 (baseline v2)        | 7.81     | 89.05   | 8.52    | 88.98   |
| CamMedPhActivLr (augmented v1)    | 7.49     | 89.43   | 8.16    | 89.29   |
| **CamV2MedPhActivLr (augmented v2)** | **6.90** | **89.82** | 8.19 | **89.77** |

**Key findings:**

- Active learning **improves both models** over their baselines, in CER and F1,
  on dev and test.
- **CamV2MedPhActivLr is the best model** (test CER 6.90 %, test F1 89.82 %).
- The gain concentrates on **targeted concepts** (unseen / to-review); already
  well-learned concepts stay stable.
- **Unseen concepts** (`nom-client`, `localisation-pays`, `nombre-restaurant`,
  `sejour-nbLitBebe`) improve the most.
- **CamemBERTav2 is more stable than CamemBERT v1**: comparable gains without the
  strong degradations seen on v1 (on both dev and test).
- Caveat: the most extreme per-concept variations involve concepts with very low
  support (< 5 occurrences) and should be read with caution.

## Installation

pip install -r requirements_env_full_ft.txt

## Note

`models/`, `data/` and `logs/` are excluded from the repository (too large).
They must be regenerated (generation, manual correction, fine-tuning) or obtained
separately.
