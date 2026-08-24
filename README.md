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

1. **Generation** — candidate sentences generated with **LLaMA 70B** (and other
   LLMs) to cover under-represented concepts.
2. **Automatic pre-annotation** — candidates labelled by the **original models**
   (trained on MEDIA only).
3. **Manual correction** — pre-annotations reviewed and corrected by hand,
   yielding reliable, targeted examples for the weak concepts.
4. **Re-training (fine-tuning)** — models fine-tuned on MEDIA + corrected
   sentences, producing the augmented models.
5. **Per-concept evaluation** — CER / F1 profiling, baseline/augmented merge,
   and delta-CER plots.

## Repository structure

Each folder groups scripts by role (a `.py` and its `.sh` SLURM launcher share
the same name). Only key entry points are listed; see the tree on GitHub for the
full contents.

├── generation/ # Candidate-sentence generation with LLMs
│ ├── text_generation.py # generation driver
│ ├── job_llama70b.sh # LLaMA 70B generation job (also mistral/qwen/llama8b)
│ └── llm_judge.py # LLM-as-judge filtering of candidates
├── training/ # Fine-tuning of CamemBERT, CamemBERTav2 and the LLMs
│ ├── fine_tune_camemb_base.py # fine-tune CamemBERT v1
│ ├── fine_tune_camemb_v2.py # fine-tune CamemBERTav2
│ ├── llm_fine_tune_causal.py # fine-tune the causal LLM
│ ├── active_learning.py # active-learning loop
│ └── inf_model.py # model inference / prediction
├── scripts/ # Data prep, concept profiling and profile merging
│ ├── error_profiling.py # per-concept CER from dev/test predictions
│ ├── fusion_profils_erreur.py # baseline/augmented merge, delta CER & counts
│ ├── concept_aug_priority.py # ranks concepts to prioritise for augmentation
│ ├── text_to_conll.py # converts generated text to CoNLL
│ └── garder_correction.py # keeps manually corrected annotations
├── evaluation/ # All evaluation scripts (CER, F1, similarity, etc.)
│ ├── cer_wer.py / metrics.py # CER / WER and global metrics
│ ├── f1_per_concept.py # per-concept F1
│ ├── delta_cer_graphe.py # per-concept delta-CER plots (dev / test)
│ ├── matrice_confusion.py # concept confusion matrix
│ ├── spearman_conc.py # dose/CER Spearman analysis
│ └── cosine_sim.py # embedding similarity of generated text
├── concepts/ # Error-profile CSVs and merged results
├── data/ # MEDIA corpus + annotated/corrected sentences (not versioned)
├── models/ # Model weights (not versioned)
├── logs/ # Run logs (not versioned)
├── requirements_env_full_ft.txt # pip dependencies (fine-tuning env)
└── env_full_ft.yml # full conda environment


## Models

Two base-model families, each with an original version (MEDIA only) and an
augmented version (MEDIA + corrected sentences). Both augmented models share the
same enriched corpus (`train_ph_activ_lr.conll`) for a fair, equal-dose
comparison.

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
  strong degradations seen on v1.
- Caveat: extreme per-concept variations involve concepts with very low support
  (< 5 occurrences) and should be read with caution.

## Installation

pip install -r requirements_env_full_ft.txt

## Note

`models/`, `data/` and `logs/` are excluded from the repository (too large).
They must be regenerated (generation, manual correction, fine-tuning) or obtained
separately.
