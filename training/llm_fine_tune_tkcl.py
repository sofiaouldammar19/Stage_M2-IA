"""
Fine-tuning LLaMA 3.1-8B en TOKEN CLASSIFICATION pour le slot filling sur MEDIA,
via le Trainer HuggingFace, avec recherche d'hyperparamètres (lr, seed) via Optuna.

Contrairement à la version causale (llm_fine_tune.py), il n'y a ici ni prompt,
ni chat template, ni génération : le modèle reçoit les mots de la phrase et
prédit un label BIO par token, exactement comme CamemBERT.

L'attention de LLaMA est rendue BIDIRECTIONNELLE (cf. enable_bidirectional_attention) :
par défaut LlamaForTokenClassification conserve l'attention causale, ce qui empêche
chaque token de voir son contexte droit et plafonne fortement le F1 en token
classification. On lève ce masquage causal (mécanisme transformers 5.x).

Sélection du modèle final (option B) : chaque trial sauvegarde son meilleur
checkpoint dev, et l'on ne conserve sur disque que le modèle du trial ayant le
MEILLEUR dev F1 global (dossier best_optuna_model/, écrasé à chaque record). Le
modèle gardé EST donc celui qui a produit le best_f1 rapporté par Optuna : pas de
réentraînement final, pas d'écart possible entre le F1 rapporté et le F1 conservé.

Pipeline :
    1. Recherche Optuna sur (learning_rate, seed) en maximisant le F1 dev, avec
       sauvegarde du modèle du meilleur trial au fil de l'eau.
    2. Évaluation sur test et dev du modèle du meilleur trial, sauvegarde des
       prédictions.
"""

import torch
import random
import numpy as np
import os
import gc
import json
import shutil

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    AutoConfig,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForTokenClassification,
)
from torch.utils.data import Dataset
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from typing import cast
import argparse
import optuna
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.backends.cuda.matmul.allow_tf32 = True


# =========================
# Arguments
# =========================
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size",    type=int, required=True)
parser.add_argument("--model_name",    type=str, required=True)
parser.add_argument("--train_path",    type=str, required=True)
parser.add_argument("--dev_path",      type=str, required=True)
parser.add_argument("--test_path",     type=str, required=True)
parser.add_argument("--output_dir",    type=str, required=True)
parser.add_argument("--pred_path",     type=str, required=True,
                    help="Chemin de sortie des prédictions test")
parser.add_argument("--dev_pred_path", type=str, required=True,
                    help="Chemin de sortie des prédictions dev")
parser.add_argument("--n_trials",      type=int, default=15)
parser.add_argument("--lr_min",       type=float, default=1e-6,
                    help="Borne inférieure de la plage de LR Optuna")
parser.add_argument("--lr_max",       type=float, default=2e-4,
                    help="Borne supérieure de la plage de LR Optuna")
args = parser.parse_args()

BATCH_SIZE = args.batch_size
OUTPUT_DIR = args.output_dir

# Dossier unique où l'on conserve le modèle du MEILLEUR trial (écrasé à chaque
# nouveau record). C'est le modèle final : pas de réentraînement.
BEST_MODEL_DIR = os.path.join(OUTPUT_DIR, "best_optuna_model")


# =========================
# Seed
# =========================
def set_seed(seed=1):
    """Fixe la graine aléatoire pour random, numpy et torch (CPU + GPU) afin
    d'assurer la reproductibilité d'un essai Optuna donné."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# Attention bidirectionnelle (transformers 5.x)
# =========================
def enable_bidirectional_attention(model):
    """Rend l'attention de LLaMA bidirectionnelle en transformers 5.x.

    Deux verrous à lever, TOUS LES DEUX nécessaires :

    1) Construction du masque. LlamaModel.forward appelle la fonction libre
       create_causal_mask du module modeling_llama. On la remplace par un
       wrapper qui délègue à create_bidirectional_mask (masque sans
       triangulaire, padding respecté), en filtrant les kwargs que cette
       dernière n'accepte pas selon la version (ex. position_ids). Ce verrou
       agit sur les séquences AVEC padding (le cas d'entraînement, max_len=512).

    2) Drapeau is_causal des couches. Quand une séquence n'a AUCUN padding, la
       lib "saute" le masque (renvoie None) et SDPA rebranche sa triangulaire
       via l'attribut is_causal des couches (True par défaut sur un décodeur).
       On force donc is_causal=False sur chaque couche, sinon le bidirectionnel
       est court-circuité sur les séquences pleines.

    Mécanisme validé empiriquement (le token 0 devient sensible au contexte
    droit une fois les deux verrous posés).
    """
    import inspect
    import transformers.models.llama.modeling_llama as llama_mod
    from transformers.masking_utils import create_bidirectional_mask

    # Verrou 1 : swap de la fonction de masque, avec filtrage des kwargs.
    accepted = set(inspect.signature(create_bidirectional_mask).parameters)

    def _bidirectional_wrapper(*call_args, **call_kwargs):
        """Ne transmet que les kwargs connus de create_bidirectional_mask
        (les extras comme position_ids sont ignorés), positionnels intacts."""
        filtered = {k: v for k, v in call_kwargs.items() if k in accepted}
        return create_bidirectional_mask(*call_args, **filtered)

    llama_mod.create_causal_mask = _bidirectional_wrapper

    # Verrou 2 : neutralise le drapeau causal de chaque couche d'attention.
    # On modifie l'attribut d'INSTANCE de chaque couche (déjà construite) : agir
    # seulement sur config.is_causal ne rétroagirait pas sur les couches en place.
    model.config.is_causal = False
    for layer in model.model.layers:
        layer.self_attn.is_causal = False

    return model


# =========================
# Libération mémoire
# =========================
def free_memory(*objects):
    """Supprime les références passées en argument (modèle, trainer...) et force
    la libération de la mémoire GPU. Indispensable entre deux essais Optuna sur
    un modèle de 8B, sinon la mémoire CUDA s'accumule et le trial suivant
    part en OOM."""
    for obj in objects:
        del obj
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


# =========================
# Lecture CoNLL
# =========================
def read_conll(path):
    """Lit un fichier au format CoNLL (token <espace> label par ligne, phrases
    séparées par une ligne vide) et retourne deux listes parallèles :
    les phrases (listes de tokens) et leurs séquences de labels BIO."""
    sentences, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        tokens, tags = [], []
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    sentences.append(tokens)
                    labels.append(tags)
                    tokens, tags = [], []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    tokens.append(parts[0])
                    tags.append(parts[1])
        if tokens:
            sentences.append(tokens)
            labels.append(tags)
    return sentences, labels


train_texts, train_labels = read_conll(args.train_path)
dev_texts,   dev_labels   = read_conll(args.dev_path)
test_texts,  test_labels  = read_conll(args.test_path)


# =========================
# label2id / id2label
# =========================
def build_label2id(datasets):
    """Construit les mappings label2id / id2label à partir d'un ou plusieurs
    jeux de données (train + dev + test) afin de couvrir tous les labels
    présents, avec 'O' fixé à l'indice 0."""
    labels = set()
    for data in datasets:
        for _, label_seq in data:
            labels.update(label_seq)
    label2id = {'O': 0}
    idx = 1
    for label in sorted(labels):
        if label != 'O':
            label2id[label] = idx
            idx += 1
    id2label = {v: k for k, v in label2id.items()}
    print(f"[INFO] Total labels: {len(label2id)}")
    return label2id, id2label

datasets_all = [
    list(zip(train_texts, train_labels)),
    list(zip(dev_texts,   dev_labels)),
    list(zip(test_texts,  test_labels)),
]
label2id, id2label = build_label2id(datasets_all)
num_labels = len(label2id)

MODEL_NAME = args.model_name
MAX_LEN    = 512
NUM_EPOCHS = 5

print(f"[INFO] Using model: {MODEL_NAME}")
print(f"[INFO] Batch size:  {BATCH_SIZE}")


# =========================
# Tokenizer
# LLaMA n'a pas de pad_token par défaut : on réutilise l'eos_token, comme dans
# le script causal. Le risque habituel de cette astuce (le modèle n'apprend
# jamais à s'arrêter) n'existe pas ici puisqu'il n'y a aucune génération : le
# padding est de toute façon masqué par -100 et par l'attention_mask.
# Le padding reste à DROITE, standard en token classification.
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
tokenizer.padding_side = "right"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"[TOKENIZER] pad={tokenizer.pad_token!r} eos={tokenizer.eos_token!r}")
print(f"[TOKENIZER] padding_side={tokenizer.padding_side}")


# =========================
# Dataset CoNLL avec labels
# Identique à celui de CamemBERT : is_split_into_words=True + word_ids() est
# valide pour le tokenizer LLaMA (fast tokenizer). Le label va sur le PREMIER
# sous-token de chaque mot, -100 ailleurs — même stratégie que les CamemBERT,
# indispensable pour que les entropies des 3 modèles soient comparables.
# =========================
class ConllDataset(Dataset):
    """Dataset PyTorch qui tokenize des phrases pré-découpées en mots et
    aligne les labels BIO sur les sous-tokens produits par le tokenizer
    (un seul vrai label par mot, -100 pour les sous-tokens supplémentaires
    et les tokens spéciaux)."""

    def __init__(self, texts, labels, tokenizer, max_len=512):
        """Stocke les phrases, leurs labels, le tokenizer et la longueur
        maximale de séquence utilisée pour la troncature/padding."""
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        """Retourne le nombre de phrases dans le dataset."""
        return len(self.texts)

    def __getitem__(self, idx):
        """Tokenize la phrase d'indice idx et aligne ses labels mot-à-mot
        sur les sous-tokens produits, puis retourne un dict prêt pour le
        modèle (input_ids, attention_mask, labels)."""
        words      = self.texts[idx]
        labels_seq = self.labels[idx]
        encoding   = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        word_ids          = encoding.word_ids()
        aligned_labels    = []
        previous_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                aligned_labels.append(-100)
            elif word_idx != previous_word_idx:
                aligned_labels.append(label2id.get(labels_seq[word_idx], -100))
            else:
                aligned_labels.append(-100)
            previous_word_idx = word_idx
        item           = {k: v.squeeze(0) for k, v in encoding.items()}
        item["labels"] = torch.tensor(aligned_labels)
        return item


train_ds = ConllDataset(train_texts, train_labels, tokenizer, MAX_LEN)
dev_ds   = ConllDataset(dev_texts,   dev_labels,   tokenizer, MAX_LEN)
test_ds  = ConllDataset(test_texts,  test_labels,  tokenizer, MAX_LEN)


# =========================
# Chargement du modèle
# AutoModelForTokenClassification résout automatiquement vers
# LlamaForTokenClassification : corps LLaMA + couche linéaire vers num_labels.
# =========================
def load_model():
    """Charge LLaMA en token classification avec la tête de num_labels sorties,
    en bfloat16, et lui communique le pad_token_id (absent de la config LLaMA
    par défaut, ce qui ferait planter le padding). Désactive le cache KV, inutile
    hors génération et coûteux en mémoire. Bascule enfin l'attention en mode
    bidirectionnel via enable_bidirectional_attention."""
    config = AutoConfig.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label={str(i): label for i, label in id2label.items()},
        label2id={label: i for label, i in label2id.items()},
    )
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        config=config,
        torch_dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    # Bascule LLaMA en attention bidirectionnelle pour la token classification.
    enable_bidirectional_attention(model)

    return model


# =========================
# Métrique seqeval pour le Trainer
# =========================
def compute_metrics(eval_pred):
    """Fonction appelée par le Trainer après chaque évaluation : reçoit les
    logits et les labels vrais, applique argmax, retire les positions à -100
    (tokens spéciaux, sous-tokens non-premiers, padding), reconstitue les
    séquences de labels sous forme de chaînes, et retourne le F1 seqeval."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    preds, trues = [], []
    for pred_seq, label_seq in zip(predictions, labels):
        pred_labels, true_labels = [], []
        for p, l in zip(pred_seq, label_seq):
            if l != -100:
                pred_labels.append(id2label[int(p)])
                true_labels.append(id2label[int(l)])
        preds.append(pred_labels)
        trues.append(true_labels)

    return {"f1": cast(float, f1_score(trues, preds))}


# =========================
# Callback Optuna
# Reporte le F1 dev à Optuna après chaque évaluation pour permettre le pruning,
# et mémorise le meilleur F1 observé sur l'essai.
# =========================
class OptunaPruneCallback(TrainerCallback):
    """Callback qui, à chaque évaluation du Trainer, récupère le F1 dev calculé
    par compute_metrics, le mémorise s'il améliore le meilleur de l'essai, et
    le reporte au trial Optuna. Lève TrialPruned si Optuna décide d'interrompre
    l'essai (via MedianPruner)."""

    def __init__(self, trial=None):
        """Initialise le meilleur F1 de l'essai, le compteur d'epochs, et
        stocke le trial Optuna (None pendant le réentraînement final)."""
        self.trial    = trial
        self.best_f1  = 0.0
        self._epoch   = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Appelé après chaque évaluation : lit metrics['eval_f1'], met à jour
        le meilleur F1, et reporte à Optuna avec test de pruning."""
        if metrics is None or "eval_f1" not in metrics:
            return
        f1 = metrics["eval_f1"]
        self.best_f1 = max(self.best_f1, f1)
        self._epoch += 1

        print(f"Evaluation epoch={self._epoch} | dev F1={f1:.4f} | best={self.best_f1:.4f}")

        if self.trial is not None:
            self.trial.report(f1, step=self._epoch - 1)
            if self.trial.should_prune():
                print(f"[PRUNING] Trial {self.trial.number} pruné à l'epoch {self._epoch} "
                      f"(Dev F1={f1:.4f})")
                raise optuna.TrialPruned()


# =========================
# Construction des TrainingArguments
# Reprend EXACTEMENT les réglages mémoire éprouvés du script causal :
# paged_adamw_8bit (états d'optimiseur en 8 bits au lieu de fp32 → ~48 Go
# économisés sur un 8B), gradient_checkpointing (activations recalculées),
# bf16, et accumulation de gradient pour garder un batch effectif large.
# =========================
def build_training_args(lr, seed, output_dir, save_best=True):
    """Construit les TrainingArguments du Trainer HF. En option B, save_best est
    TOUJOURS True pendant Optuna : chaque trial sauvegarde son meilleur
    checkpoint dev (save_strategy='epoch' + load_best_model_at_end), afin de
    pouvoir persister le modèle du trial gagnant. Le disque ne garde à terme
    qu'un seul modèle (best_optuna_model/) grâce au nettoyage des dossiers
    temporaires par trial."""
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=NUM_EPOCHS,
        eval_strategy="epoch",
        save_strategy="epoch" if save_best else "no",
        save_total_limit=1 if save_best else None,
        load_best_model_at_end=save_best,
        metric_for_best_model="f1" if save_best else None,
        greater_is_better=True if save_best else None,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=16,
        fp16=False,
        bf16=True,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=0.3,
        optim="paged_adamw_8bit",
        logging_steps=50,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=4,
        seed=seed,
    )


# Le collator gère le padding des labels à -100 dans le batch.
data_collator = DataCollatorForTokenClassification(tokenizer, label_pad_token_id=-100)


# =========================
# Fonction objective Optuna
# =========================
def objective(trial):
    """Fonction objective Optuna pour un essai donné : échantillonne (lr, seed),
    entraîne LLaMA en token classification avec sauvegarde du meilleur
    checkpoint dev du trial (load_best_model_at_end), reporte le F1 dev à Optuna
    après chaque epoch (pour permettre le pruning), puis :
      - si ce trial bat le record global de dev F1 (study.user_attrs), persiste
        SON modèle dans BEST_MODEL_DIR (écrase l'ancien) et met à jour le record ;
      - nettoie systématiquement son dossier temporaire.
    Retourne le meilleur F1 dev observé sur cet essai. Prune l'essai en cas d'OOM."""
    lr   = trial.suggest_float("lr", args.lr_min, args.lr_max, log=True)
    seed = trial.suggest_categorical("seed", [2, 3, 4])
    set_seed(seed)

    print(f"\n[TRIAL {trial.number}] lr={lr:.2e} seed={seed}")

    # Dossier temporaire PROPRE à ce trial : évite toute collision entre trials.
    trial_dir = os.path.join(OUTPUT_DIR, "tmp_optuna", f"trial_{trial.number}")

    model = None
    trainer = None
    callback = OptunaPruneCallback(trial=trial)

    try:
        model = load_model()

        training_args = build_training_args(
            lr, seed, output_dir=trial_dir, save_best=True
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=dev_ds,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[callback],
        )

        trainer.train()

    except torch.cuda.OutOfMemoryError:
        print(f"[TRIAL {trial.number}] OOM avec batch_size={BATCH_SIZE} → pruné")
        free_memory(model, trainer)
        shutil.rmtree(trial_dir, ignore_errors=True)
        raise optuna.TrialPruned()

    except optuna.TrialPruned:
        free_memory(model, trainer)
        shutil.rmtree(trial_dir, ignore_errors=True)
        raise

    best_f1 = callback.best_f1
    print(f"[TRIAL {trial.number}] meilleur F1 dev={best_f1:.4f}")

    # Record global stocké dans la study (survit à load_if_exists, contrairement
    # à une variable Python). Si ce trial le bat, on persiste SON modèle (déjà
    # rechargé au meilleur checkpoint par load_best_model_at_end).
    best_global = trial.study.user_attrs.get("best_f1_global", -1.0)
    if best_f1 > best_global:
        print(f"[TRIAL {trial.number}] nouveau record global "
              f"({best_f1:.4f} > {best_global:.4f}) → sauvegarde dans {BEST_MODEL_DIR}")
        # On écrase proprement l'ancien meilleur modèle.
        shutil.rmtree(BEST_MODEL_DIR, ignore_errors=True)
        trainer.save_model(BEST_MODEL_DIR)
        tokenizer.save_pretrained(BEST_MODEL_DIR)
        # Mémorise le record ET les hyperparamètres du trial gagnant.
        trial.study.set_user_attr("best_f1_global", best_f1)
        trial.study.set_user_attr("best_trial_number", trial.number)
        trial.study.set_user_attr("best_params", {"lr": lr, "seed": seed})

    # Nettoyage du dossier temporaire du trial : on ne garde que BEST_MODEL_DIR.
    free_memory(model, trainer)
    shutil.rmtree(trial_dir, ignore_errors=True)

    return best_f1


# =========================
# Lancement Optuna
# =========================
os.makedirs(OUTPUT_DIR, exist_ok=True)

storage = optuna.storages.RDBStorage(
    url=f"sqlite:///{OUTPUT_DIR}/optuna_study_llama_tokclf.db"
)

study = optuna.create_study(
    study_name="llama_tokclf_media",
    direction="maximize",
    pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
    storage=storage,
    load_if_exists=True,
)

print(f"[OPTUNA] Study prête | trials existants : {len(study.trials)}")
study.optimize(objective, n_trials=args.n_trials)

print("\n=== Meilleurs hyperparamètres ===")
print(study.best_params)
print(f"Meilleur F1 dev : {study.best_value:.4f}")

optuna_results = {
    "best_trial"  : study.best_trial.number,
    "best_params" : study.best_params,
    "best_value"  : study.best_value,
    "lr_min"      : args.lr_min,
    "lr_max"      : args.lr_max,
    "trials"      : [
        {"number": t.number, "params": t.params,
         "value": t.value,   "state": str(t.state)}
        for t in study.trials
    ],
}

optuna_path = os.path.join(OUTPUT_DIR, "optuna_results.json")
with open(optuna_path, "w", encoding="utf-8") as f:
    json.dump(optuna_results, f, indent=4)
print(f"\n[OPTUNA] Résultats sauvegardés → {optuna_path}")


# =========================
# Chargement du modèle du MEILLEUR trial (pas de réentraînement)
# Le dossier BEST_MODEL_DIR contient déjà le modèle du trial ayant le meilleur
# dev F1, à son epoch de meilleur checkpoint. On le recharge tel quel pour
# l'évaluation. On réapplique enable_bidirectional_attention : le swap de masque
# est une modification de MODULE (non sérialisée dans le checkpoint), il faut
# donc le reposer après tout chargement.
# =========================
print(f"\n[FINAL] Chargement du meilleur modèle depuis {BEST_MODEL_DIR}")
print(f"[FINAL] Meilleur trial : {study.user_attrs.get('best_trial_number')} "
      f"| dev F1 = {study.user_attrs.get('best_f1_global'):.4f}")

model = AutoModelForTokenClassification.from_pretrained(
    BEST_MODEL_DIR,
    torch_dtype=torch.bfloat16,
)
model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False
enable_bidirectional_attention(model)

# Trainer léger uniquement pour predict() (pas d'entraînement).
eval_args = build_training_args(lr=1e-5, seed=1, output_dir=OUTPUT_DIR, save_best=False)
trainer = Trainer(
    model=model,
    args=eval_args,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)


# =========================
# Évaluation finale sur le test
# =========================
test_output = trainer.predict(test_ds)
test_logits     = cast(np.ndarray, test_output.predictions)
test_labels_ids = cast(np.ndarray, test_output.label_ids)
test_predictions = np.argmax(test_logits, axis=-1)

test_preds, test_trues, test_tokens = [], [], []
for sent_idx, (pred_seq, label_seq) in enumerate(zip(test_predictions, test_labels_ids)):
    pred_labels, true_labels, tokens = [], [], []
    word_idx = 0                       # indice du mot courant dans la phrase d'origine
    for p, l in zip(pred_seq, label_seq):
        if l != -100:
            # Un label non-(-100) = premier sous-token d'un mot, dans l'ordre :
            # on récupère donc le mot correspondant dans test_texts.
            pred_labels.append(id2label[int(p)])
            true_labels.append(id2label[int(l)])
            tokens.append(test_texts[sent_idx][word_idx])
            word_idx += 1
    test_preds.append(pred_labels)
    test_trues.append(true_labels)
    test_tokens.append(tokens)

print(f"\nTEST Precision : {precision_score(test_trues, test_preds):.4f}")
print(f"TEST Recall    : {recall_score(test_trues, test_preds):.4f}")
print(f"TEST F1        : {f1_score(test_trues, test_preds):.4f}")
print("\n\n", classification_report(test_trues, test_preds))

with open(args.pred_path, "w") as f:
    for token_seq, true_seq, pred_seq in zip(test_tokens, test_trues, test_preds):
        for token, true, pred in zip(token_seq, true_seq, pred_seq):
            f.write(f"{token}\t{true}\t{pred}\n")
        f.write("\n")


# =========================
# Évaluation finale sur le dev
# =========================
dev_output = trainer.predict(dev_ds)
dev_logits     = cast(np.ndarray, dev_output.predictions)
dev_labels_ids = cast(np.ndarray, dev_output.label_ids)
dev_predictions = np.argmax(dev_logits, axis=-1)

dev_preds, dev_trues, dev_tokens = [], [], []
for sent_idx, (pred_seq, label_seq) in enumerate(zip(dev_predictions, dev_labels_ids)):
    pred_labels, true_labels, tokens = [], [], []
    word_idx = 0
    for p, l in zip(pred_seq, label_seq):
        if l != -100:
            pred_labels.append(id2label[int(p)])
            true_labels.append(id2label[int(l)])
            tokens.append(dev_texts[sent_idx][word_idx])
            word_idx += 1
    dev_preds.append(pred_labels)
    dev_trues.append(true_labels)
    dev_tokens.append(tokens)

print(f"\nDEV Precision : {precision_score(dev_trues, dev_preds):.4f}")
print(f"DEV Recall    : {recall_score(dev_trues, dev_preds):.4f}")
print(f"DEV F1        : {f1_score(dev_trues, dev_preds):.4f}")
print("\n\n", classification_report(dev_trues, dev_preds))

with open(args.dev_pred_path, "w") as f:
    for token_seq, true_seq, pred_seq in zip(dev_tokens, dev_trues, dev_preds):
        for token, true, pred in zip(token_seq, true_seq, pred_seq):
            f.write(f"{token}\t{true}\t{pred}\n")
        f.write("\n")