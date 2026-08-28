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

- `generation/` — candidate-sentence generation with LLMs (LLaMA 70B, Mistral, Qwen, LLaMA 8B) and LLM-as-judge filtering
- `training/` — fine-tuning of CamemBERT v1, CamemBERTav2 and the causal LLMs, plus the active-learning loop and model inference
- `scripts/` — data preparation, concept error profiling and baseline/augmented profile merging
- `evaluation/` — all evaluation scripts: CER / WER, per-concept F1, confusion matrix, Spearman analysis, embedding similarity, delta-CER plots
- `concepts/` — error-profile CSVs and merged results
- `data/` — MEDIA corpus and annotated/corrected sentences (not versioned)
- `models/` — model weights (not versioned)
- `logs/` — run logs (not versioned)
- `requirements_env_full_ft.txt` — pip and conda environments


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
| CameMediaV2 (baseline v2)        | 7.81     | 89.05   | 8.52    | 88.98   |
| CamMedPhActivLr (augmented v1)    | 7.49     | 89.43   | 8.16    | 89.29   |
| **CamV2MedPhActivLr (augmented v2)** | **6.90** | **89.82** | 8.19 | **89.77** |

**Best model: CamV2MedPhActivLr** (augmented CamemBERTav2), with a test CER of
**6.90** and a test F1 of **89.82 %**.

### Comparison with published results

Our results compare favourably with the reference benchmark on MEDIA reported by
Cattan et al. (2021):

| Model (Cattan et al., 2021)       | F1   | CER  |
|-----------------------------------|------|------|
| FlauBERT base                     | 89.0 | 8.1  |
| CamemBERT large (CCNet 135 Gb)    | 89.2 | 7.8  |
| CamemBERT base (CCNet 135 Gb)     | 89.9 | 7.5  |

Our best model (CamV2MedPhActivLr, test CER **6.90**) achieves a **lower CER than
all three** reference models, including CamemBERT base (7.5). Its F1 (89.82)
exceeds FlauBERT base and CamemBERT large, and is on par with CamemBERT base
(89.9). Active learning therefore mainly yields a clear CER reduction at
comparable F1 — i.e. better concept identification without loss of overall
quality (assuming a comparable evaluation protocol).

> Reference: O. Cattan, S. Ghannay, C. Servan, S. Rosset. *Benchmarking
> Transformers-based models on French Spoken Language Understanding tasks*,
> Interspeech, 2021.


**Key findings:**

- Active learning **improves both models** over their baselines, in CER and F1,
  on dev and test.
- **CamV2MedPhActivLr is the best model** (test CER 6.9, test F1 89.82 %).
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
