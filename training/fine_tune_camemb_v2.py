"""
Fine-tuning CamemBERTav2 base pour le slot filling sur MEDIA,
avec recherche d'hyperparamètres (lr, seed) via Optuna.

Pipeline :
    1. Recherche Optuna sur (learning_rate, seed) en maximisant le F1 dev.
       Le meilleur checkpoint rencontré, toutes epochs et tous trials confondus,
       est sauvegardé au fil de l'eau : chaque nouveau record écrase le précédent,
       de sorte qu'il ne reste à la fin que le modèle définitif.
    2. Évaluation de ce checkpoint sur test et dev, sauvegarde des prédictions.

Ce script doit être exécuté sous un environnement où AutoTokenizer résout
RobertaTokenizerFast (transformers 4.48.0). Sous transformers 5.6.2, la même
résolution renvoie un backend byte-level qui segmente les mots caractère par
caractère et détruit l'alignement mot/label.
"""

import torch
import random
import numpy as np
from tqdm import tqdm
import os
import json

from transformers import AutoTokenizer, AutoModelForTokenClassification, AutoConfig, get_linear_schedule_with_warmup
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from typing import cast
import argparse
import optuna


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
parser.add_argument("--n_trials",      type=int, default=10)
parser.add_argument("--adam_eps",     type=float, default=1e-8,
                    help="Epsilon de l'optimiseur AdamW (1e-8 par défaut = comportement actuel)")
parser.add_argument("--adam_beta2",   type=float, default=0.999,
                    help="Beta2 de l'optimiseur AdamW (0.999 par défaut = comportement actuel)")
parser.add_argument("--weight_decay", type=float, default=0.0,
                    help="Weight decay sur les poids hors bias/LayerNorm (0.0 par défaut = actuel)")
parser.add_argument("--lr_min",       type=float, default=1e-5,
                    help="Borne inférieure de la plage de LR Optuna (1e-5 par défaut = actuel)")
parser.add_argument("--lr_max",       type=float, default=5e-5,
                    help="Borne supérieure de la plage de LR Optuna (5e-5 par défaut = actuel)")
args = parser.parse_args()

BATCH_SIZE = args.batch_size
OUTPUT_DIR = args.output_dir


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

MODEL_NAME   = args.model_name
MAX_LEN      = 512
NUM_EPOCHS   = 100
WEIGHT_DECAY = args.weight_decay
WARMUP_STEPS = 0

print(f"[INFO] Using model: {MODEL_NAME}")
print(f"[INFO] Batch size:  {BATCH_SIZE}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

# Contrôle de segmentation : un découpage caractère par caractère signalerait que
# le mauvais backend a été résolu et que l'entraînement serait sans objet.
print(f"[TOKENIZER] classe   = {type(tokenizer).__name__}  is_fast={tokenizer.is_fast}")
print(f"[TOKENIZER] chambre  = {tokenizer.tokenize('chambre')}")
assert tokenizer.tokenize("chambre") == ["chambre"], \
    "tokenizer incorrect : segmentation inattendue, entraînement annulé"


# =========================
# Dataset CoNLL avec labels
# =========================
class ConllDataset(Dataset):
    """Dataset PyTorch qui tokenize des phrases pré-découpées en mots et
    aligne les labels BIO sur les sous-tokens produits par le tokenizer
    (un seul vrai label par mot, -100 pour les sous-tokens supplémentaires
    et les tokens spéciaux)."""

    def __init__(self, texts, labels, tokenizer, max_len=256):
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

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
dev_loader   = DataLoader(dev_ds,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)


# =========================
# Évaluation dev
# =========================
def evaluate_dev(model):
    """Passe le modèle en mode évaluation, prédit sur tout le dev_loader et
    retourne le F1 (seqeval), les séquences de labels prédits et les
    séquences de labels vrais (tokens spéciaux/sous-tokens -100 exclus)."""
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in dev_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)
            outputs        = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            predictions    = torch.argmax(outputs.logits, dim=-1)
            for pred, label in zip(predictions, labels):
                pred_np, label_np = pred.cpu().numpy(), label.cpu().numpy()
                pred_labels, true_labels = [], []
                for p, l in zip(pred_np, label_np):
                    if l != -100:
                        pred_labels.append(id2label[p])
                        true_labels.append(id2label[l])
                preds.append(pred_labels)
                trues.append(true_labels)
    return cast(float, f1_score(trues, preds)), preds, trues


# =========================
# Suivi du meilleur checkpoint global
# Partagé par tous les trials : le modèle sauvegardé dans OUTPUT_DIR est
# toujours celui du meilleur F1 dev rencontré depuis le début de la recherche.
# =========================
best_f1_global       = 0.0
best_checkpoint_info = None


# =========================
# Fonction objective Optuna
# maximise le F1 dev (meilleur sur toutes les epochs du trial)
# À chaque epoch : calcule train loss + F1 dev, reporte F1 dev à Optuna
# et sauvegarde le modèle s'il bat le record global
# =========================
def objective(trial):
    """Fonction objective Optuna pour un essai donné : échantillonne (lr, seed),
    entraîne un modèle CamemBERTav2 depuis zéro sur NUM_EPOCHS epochs en
    reportant le F1 dev à Optuna après chaque epoch (pour permettre le
    pruning), sauvegarde le modèle à chaque nouveau record global de F1 dev,
    puis retourne le meilleur F1 dev observé sur cet essai."""
    global best_f1_global, best_checkpoint_info

    lr   = trial.suggest_float("lr", args.lr_min, args.lr_max, log=True)
    seed = trial.suggest_categorical("seed", [2, 3, 4])
    set_seed(seed)

    config = AutoConfig.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label={str(i): label for i, label in id2label.items()},
        label2id={label: i for label, i in label2id.items()},
    )
    model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME, config=config)
    model.to(device)

    GRAD_ACC_STEPS = 1
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer   = AdamW(optimizer_grouped_parameters, lr=lr,
                        eps=args.adam_eps, betas=(0.9, args.adam_beta2))
    total_steps = (len(train_loader) // GRAD_ACC_STEPS) * NUM_EPOCHS
    scheduler   = get_linear_schedule_with_warmup(optimizer, WARMUP_STEPS, total_steps)

    print(f"lr={lr:.2e}  seed={seed}  | Total steps: {total_steps}")

    best_f1_trial = 0.0

    try:
        for epoch in range(NUM_EPOCHS):
            model.train()
            model.zero_grad()
            total_loss = 0
            for step, batch in enumerate(tqdm(train_loader,
                    desc=f"Trial {trial.number} | Epoch {epoch+1}/{NUM_EPOCHS}")):
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels         = batch["labels"].to(device)
                outputs        = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss           = outputs.loss / GRAD_ACC_STEPS
                loss.backward()
                total_loss += loss.item()
                if (step + 1) % GRAD_ACC_STEPS == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    model.zero_grad()

            avg_train_loss = total_loss / len(train_loader)

            f1_dev, _, _ = evaluate_dev(model)
            best_f1_trial = max(best_f1_trial, f1_dev)

            print(f"Trial {trial.number} | Epoch {epoch+1}/{NUM_EPOCHS} | "
                  f"Train loss: {avg_train_loss:.4f} | Dev F1: {f1_dev:.4f}")

            # sauvegarde provisoire : écrase le checkpoint précédent dès qu'un
            # meilleur F1 dev est atteint, tous trials confondus
            if f1_dev > best_f1_global:
                best_f1_global       = f1_dev
                best_checkpoint_info = {
                    "trial"  : trial.number,
                    "epoch"  : epoch + 1,
                    "lr"     : lr,
                    "seed"   : seed,
                    "f1_dev" : f1_dev,
                }
                model.save_pretrained(OUTPUT_DIR)
                tokenizer.save_pretrained(OUTPUT_DIR)
                print(f"  => Nouveau meilleur F1 dev global : {f1_dev:.4f} "
                      f"(trial {trial.number}, epoch {epoch+1}) — sauvegardé")

            trial.report(f1_dev, epoch)
            if trial.should_prune():
                print(f"[PRUNING] Trial {trial.number} pruné à l'epoch {epoch+1} "
                      f"(Dev F1={f1_dev:.4f})")
                raise optuna.TrialPruned()

    except optuna.TrialPruned:
        del model, optimizer, scheduler
        torch.cuda.empty_cache()
        raise

    del model, optimizer, scheduler
    torch.cuda.empty_cache()

    return best_f1_trial


# =========================
# Lancement Optuna
# direction="maximize" car on maximise le F1 dev
# =========================
os.makedirs(OUTPUT_DIR, exist_ok=True)

storage = optuna.storages.RDBStorage(
    url=f"sqlite:///{OUTPUT_DIR}/optuna_study_cam.db"
)

study = optuna.create_study(
    study_name="camembert_media",
    direction="maximize",
    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    storage=storage,
    load_if_exists=True,
)

print(f"[OPTUNA] Study prête | trials existants : {len(study.trials)}")
study.optimize(objective, n_trials=args.n_trials)

print("\n=== Meilleurs hyperparamètres ===")
print(study.best_params)
print(f"Meilleur F1 dev : {study.best_value:.4f}")

print("\n=== Checkpoint définitif conservé ===")
print(best_checkpoint_info)
print(f"[INFO] Modèle final dans : {OUTPUT_DIR}")

optuna_results = {
    "best_trial"      : study.best_trial.number,
    "best_params"     : study.best_params,
    "best_value"      : study.best_value,
    "best_checkpoint" : best_checkpoint_info,
    "adam_eps"        : args.adam_eps,
    "adam_beta2"      : args.adam_beta2,
    "weight_decay"    : args.weight_decay,
    "lr_min"          : args.lr_min,
    "lr_max"          : args.lr_max,
    "trials"          : [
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
# Chargement du meilleur checkpoint sauvegardé pendant la recherche
# =========================
model = AutoModelForTokenClassification.from_pretrained(OUTPUT_DIR)
model.to(device)
model.eval()


# =========================
# Évaluation finale sur le test
# =========================
test_preds, test_trues = [], []
total_test_loss = 0
with torch.no_grad():
    for batch in tqdm(test_loader, desc="Test"):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)
        outputs        = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_test_loss += outputs.loss.item()
        predictions = torch.argmax(outputs.logits, dim=-1)
        for pred, label in zip(predictions, labels):
            pred_np, label_np = pred.cpu().numpy(), label.cpu().numpy()
            pred_labels, true_labels = [], []
            for p, l in zip(pred_np, label_np):
                if l != -100:
                    pred_labels.append(id2label[p])
                    true_labels.append(id2label[l])
            test_preds.append(pred_labels)
            test_trues.append(true_labels)

avg_test_loss = total_test_loss / len(test_loader)
print(f"\nTest loss      : {avg_test_loss:.4f}")
print(f"TEST Precision : {precision_score(test_trues, test_preds):.4f}")
print(f"TEST Recall    : {recall_score(test_trues, test_preds):.4f}")
print(f"TEST F1        : {f1_score(test_trues, test_preds):.4f}")
print("\n\n", classification_report(test_trues, test_preds))

with open(args.pred_path, "w") as f:
    for pred_seq, true_seq in zip(test_preds, test_trues):
        for pred, true in zip(pred_seq, true_seq):
            f.write(f"{true}\t{pred}\n")
        f.write("\n")


# =========================
# Évaluation finale sur le dev
# =========================
_, dev_preds, dev_trues = evaluate_dev(model)

print(f"\nDEV Precision : {precision_score(dev_trues, dev_preds):.4f}")
print(f"DEV Recall    : {recall_score(dev_trues, dev_preds):.4f}")
print(f"DEV F1        : {f1_score(dev_trues, dev_preds):.4f}")
print("\n\n", classification_report(dev_trues, dev_preds))

with open(args.dev_pred_path, "w") as f:
    for pred_seq, true_seq in zip(dev_preds, dev_trues):
        for pred, true in zip(pred_seq, true_seq):
            f.write(f"{true}\t{pred}\n")
        f.write("\n")