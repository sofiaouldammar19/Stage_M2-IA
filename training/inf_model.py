"""
Inférence CamemBERT fine-tuné (inf_model.py) :
    1. Évaluation classique sur test et dev avec métriques seqeval
       (precision, recall, F1, classification_report) — format de sortie
       token / label vrai / label prédit.
    2. Prédiction sur des corpus synthétiques ("fics", tokens seuls, sans
       labels), avec en plus deux scores de confiance par mot :
       conf_C(t)  = confiance sur le label prédit (max softmax),
       P_C(O|x_t) = probabilité spécifique du label O, utilisés en aval pour des règles de filtrage par catégorie de concept
"""

import torch
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForTokenClassification
from torch.utils.data import Dataset, DataLoader
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
import re
import os


# =========================
# Arguments
# =========================
parser = argparse.ArgumentParser()

parser.add_argument("--model_dir",      type=str, required=True)
parser.add_argument("--test_path",      type=str, required=True)
parser.add_argument("--test_pred_path", type=str, required=True)
parser.add_argument("--dev_path",       type=str, required=True)
parser.add_argument("--dev_pred_path",  type=str, required=True)
parser.add_argument("--fics",           nargs="+", required=True)
parser.add_argument("--fics_pred",      nargs="+", required=True)
parser.add_argument("--batch_size",     type=int, default=32)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# Lecture CoNLL
# =========================
def clean_token(token):
    """Retire la ponctuation en début et fin de token via une expression
    régulière Unicode-aware.
    NOTE : `return token if token else token` ne fait rien — les deux
    branches renvoient la même valeur, donc le résultat du re.sub est
    toujours retourné tel quel, même s'il est devenu une chaîne vide.
    Comportement inchangé ici, signalé pour vérification ultérieure."""
    token = re.sub(r'^[^\w]+|[^\w]+$', '', token, flags=re.UNICODE)
    return token if token else token


def read_conll(path):
    """Lit un fichier CoNLL avec labels (token <espace> label par ligne,
    phrases séparées par une ligne vide) et retourne deux listes
    parallèles : les phrases (listes de tokens) et leurs labels."""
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
                tok, tag = line.split()
                tokens.append(tok)
                tags.append(tag)
        if tokens:
            sentences.append(tokens)
            labels.append(tags)
    return sentences, labels


def read_conll_tokens_only(path):
    """Lit un fichier CoNLL sans labels (tokens seuls, un par ligne,
    phrases séparées par une ligne vide), nettoie chaque token via
    clean_token, et retourne la liste des phrases (listes de tokens)."""
    sentences = []
    with open(path, "r", encoding="utf-8") as f:
        tokens = []
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    sentences.append(tokens)
                    tokens = []
            else:
                tokens.append(clean_token(line.split()[0]))
        if tokens:
            sentences.append(tokens)
    return sentences


test_texts, test_labels = read_conll(args.test_path)
dev_texts,  dev_labels  = read_conll(args.dev_path)
fics_texts = [read_conll_tokens_only(p) for p in args.fics]


# =========================
# Chargement modèle et tokenizer
# =========================
tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
model     = AutoModelForTokenClassification.from_pretrained(args.model_dir)
model.to(device)
model.eval()

id2label = {int(k): v for k, v in model.config.id2label.items()}
label2id = {v: k for k, v in id2label.items()}
id_O     = label2id["O"]  # indice du label O, utilisé pour prob_O dans predict_only
print(f"[INFO] {len(id2label)} labels chargés depuis {args.model_dir}")


# =========================
# Datasets
# =========================
MAX_LEN = 512


class ConllDataset(Dataset):
    """Dataset PyTorch pour des phrases avec labels (test/dev) : tokenize
    chaque phrase et aligne les labels mot-à-mot sur les sous-tokens
    produits (un seul vrai label par mot, -100 pour le reste)."""

    def __init__(self, texts, labels, tokenizer, max_len=256):
        """Stocke les phrases, leurs labels, le tokenizer et la longueur
        maximale de séquence."""
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        """Retourne le nombre de phrases dans le dataset."""
        return len(self.texts)

    def __getitem__(self, idx):
        """Tokenize la phrase d'indice idx et aligne ses labels sur les
        sous-tokens produits, puis retourne un dict prêt pour le modèle
        (input_ids, attention_mask, labels)."""
        words      = self.texts[idx]
        labels_seq = self.labels[idx]
        encoding   = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        word_ids = encoding.word_ids()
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


class ConllDatasetTokensOnly(Dataset):
    """Dataset PyTorch pour des phrases sans labels (corpus synthétiques),
    utilisé uniquement pour l'inférence."""

    def __init__(self, texts, tokenizer, max_len=256):
        """Stocke les phrases, le tokenizer et la longueur maximale de
        séquence."""
        self.texts     = texts
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        """Retourne le nombre de phrases dans le dataset."""
        return len(self.texts)

    def __getitem__(self, idx):
        """Tokenize la phrase d'indice idx et retourne un dict prêt pour
        le modèle (input_ids, attention_mask), sans labels."""
        words    = self.texts[idx]
        encoding = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {k: v.squeeze(0) for k, v in encoding.items()}


test_ds     = ConllDataset(test_texts, test_labels, tokenizer, MAX_LEN)
test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

dev_ds     = ConllDataset(dev_texts, dev_labels, tokenizer, MAX_LEN)
dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False)

fics_loaders = []
for texts in fics_texts:
    ds = ConllDatasetTokensOnly(texts, tokenizer, MAX_LEN)
    fics_loaders.append(DataLoader(ds, batch_size=args.batch_size, shuffle=False))


# =========================
# Évaluation test/dev  (inchangée — pas besoin de conf ici)
# =========================
def evaluate(loader, texts, desc):
    """Évalue le modèle sur un loader avec labels (test ou dev) : prédit
    batch par batch, ne garde que le premier sous-token de chaque mot
    (alignement word_ids), reconstruit pour chaque phrase les labels
    prédits, les labels vrais et les tokens originaux, et calcule la
    perte moyenne sur l'ensemble du loader. Retourne ces trois listes
    alignées ainsi que la perte moyenne."""
    all_preds, all_trues, all_tokens = [], [], []
    total_loss = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc=desc)):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)
            outputs        = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss    += outputs.loss.item()
            predictions    = torch.argmax(outputs.logits, dim=-1)

            start = batch_idx * loader.batch_size

            for i, (pred, label) in enumerate(zip(predictions, labels)):
                pred_np  = pred.cpu().numpy()
                label_np = label.cpu().numpy()

                sent_tokens = texts[start + i]
                encoding = tokenizer(
                    sent_tokens,
                    is_split_into_words=True,
                    truncation=True,
                    padding="max_length",
                    max_length=MAX_LEN
                )
                word_ids = encoding.word_ids()

                pred_labels, true_labels, token_list = [], [], []
                previous_word_idx = None
                for j, (p, l) in enumerate(zip(pred_np, label_np)):
                    if l != -100:
                        word_idx = word_ids[j]
                        pred_labels.append(id2label[p])
                        true_labels.append(id2label[l])
                        if word_idx != previous_word_idx:
                            token_list.append(sent_tokens[word_idx])
                        previous_word_idx = word_idx

                all_preds.append(pred_labels)
                all_trues.append(true_labels)
                all_tokens.append(token_list)

    avg_loss = total_loss / len(loader)
    return all_preds, all_trues, all_tokens, avg_loss


# =========================
# Prédiction sur les fics — avec conf_C(t) et P_C(O|x_t)
# =========================
def predict_only(loader, texts, desc):
    """
    Retourne pour chaque phrase quatre listes alignées mot par mot :
      all_preds   : label prédit par CamemBERT
      all_tokens  : token original
      all_confs   : conf_C(t)   = max_l softmax(logits)[l]
                    → probabilité du label prédit, signal de confiance pour ROBUST_HARD et UNSTABLE
      all_probs_O : P_C(O|x_t) = softmax(logits)[id_O]
                    → probabilité spécifique de O, signal de plausibilité pour UNSEEN
    """
    all_preds, all_tokens, all_confs, all_probs_O = [], [], [], []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc=desc)):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs        = model(input_ids=input_ids, attention_mask=attention_mask)

            # probs : (batch, seq_len, num_labels)
            probs = torch.softmax(outputs.logits, dim=-1)

            # conf_all : (batch, seq_len) — max_l softmax[l] = confiance sur le label prédit
            # pred_ids : (batch, seq_len) — indice du label prédit (argmax)
            conf_all, pred_ids = probs.max(dim=-1)

            # prob_O : (batch, seq_len) — probabilité spécifique du label O
            prob_O = probs[:, :, id_O]

            # passage en numpy pour indexation par phrase
            conf_all_np = conf_all.cpu().numpy()   # (batch, seq_len)
            prob_O_np   = prob_O.cpu().numpy()     # (batch, seq_len)
            pred_ids_np = pred_ids.cpu().numpy()   # (batch, seq_len)

            start = batch_idx * loader.batch_size

            for i in range(len(pred_ids_np)):
                sent_tokens = texts[start + i]
                encoding = tokenizer(
                    sent_tokens,
                    is_split_into_words=True,
                    truncation=True,
                    padding="max_length",
                    max_length=MAX_LEN
                )
                word_ids = encoding.word_ids()

                pred_labels = []
                token_list  = []
                conf_list   = []
                probO_list  = []

                previous_word_idx = None
                for j, word_idx in enumerate(word_ids):
                    if word_idx is None:
                        # token spécial ([CLS], [SEP], padding) — on ignore
                        continue
                    if word_idx != previous_word_idx:
                        # premier sous-token du mot word_idx — on prend ses scores
                        pred_labels.append(id2label[pred_ids_np[i, j]])
                        token_list.append(sent_tokens[word_idx])
                        conf_list.append(float(conf_all_np[i, j]))
                        probO_list.append(float(prob_O_np[i, j]))
                    # sous-tokens suivants du même mot — on ignore (alignement premier sous-token)
                    previous_word_idx = word_idx

                all_preds.append(pred_labels)
                all_tokens.append(token_list)
                all_confs.append(conf_list)
                all_probs_O.append(probO_list)

    return all_preds, all_tokens, all_confs, all_probs_O


# =========================
# Résultats évaluation
# =========================
test_preds, test_trues, test_tokens, avg_test_loss = evaluate(test_loader, test_texts, "Test")
dev_preds,  dev_trues,  dev_tokens,  avg_dev_loss  = evaluate(dev_loader,  dev_texts,  "Dev")

print(f"\nTest loss      : {avg_test_loss:.4f}")
print(f"TEST Precision : {precision_score(test_trues, test_preds):.4f}")
print(f"TEST Recall    : {recall_score(test_trues, test_preds):.4f}")
print(f"TEST F1        : {f1_score(test_trues, test_preds):.4f}")
print("\n", classification_report(test_trues, test_preds))

print(f"\nDev loss       : {avg_dev_loss:.4f}")
print(f"DEV Precision  : {precision_score(dev_trues, dev_preds):.4f}")
print(f"DEV Recall     : {recall_score(dev_trues, dev_preds):.4f}")
print(f"DEV F1         : {f1_score(dev_trues, dev_preds):.4f}")
print("\n", classification_report(dev_trues, dev_preds))


# =========================
# Sauvegarde évaluation — format : token  true  pred
# =========================
def sauvegarder(path, tokens_list, trues_list, preds_list):
    """Écrit les résultats d'évaluation (test ou dev) dans un fichier au
    format CoNLL à trois colonnes : token, label vrai, label prédit,
    phrases séparées par une ligne vide."""
    with open(path, "w", encoding="utf-8") as f:
        for tokens, trues, preds in zip(tokens_list, trues_list, preds_list):
            for token, true_label, pred_label in zip(tokens, trues, preds):
                f.write(f"{token}\t{true_label}\t{pred_label}\n")
            f.write("\n")


sauvegarder(args.test_pred_path, test_tokens, test_trues, test_preds)
sauvegarder(args.dev_pred_path,  dev_tokens,  dev_trues,  dev_preds)


# =========================
# Sauvegarde fics — format : token  cam_pred  cam_conf  cam_prob_O
#
# cam_conf   = conf_C(t)   = max_l softmax(logits)[l]
#              → utilisé dans conf_C_span pour ROBUST_HARD et UNSTABLE
# cam_prob_O = P_C(O|x_t) = softmax(logits)[id_O]
#              → utilisé dans plaus_unseen pour UNSEEN
# =========================
def sauvegarder_pred_only(path, tokens_list, preds_list, confs_list, probs_O_list):
    """Écrit les prédictions sur un corpus synthétique dans un fichier au
    format token / label prédit / conf_C(t) / P_C(O|x_t), phrases
    séparées par une ligne vide — ces deux derniers scores servent en
    aval aux règles de filtrage par catégorie de concept."""
    with open(path, "w", encoding="utf-8") as f:
        for tokens, preds, confs, probs_O in zip(
            tokens_list, preds_list, confs_list, probs_O_list
        ):
            for tok, pred, conf, prob_O in zip(tokens, preds, confs, probs_O):
                f.write(f"{tok}\t{pred}\t{conf:.6f}\t{prob_O:.6f}\n")
            f.write("\n")


for path_in, path_out, loader, texts in zip(
    args.fics, args.fics_pred, fics_loaders, fics_texts
):
    name = os.path.basename(path_in)
    preds, tokens, confs, probs_O = predict_only(loader, texts, name)
    sauvegarder_pred_only(path_out, tokens, preds, confs, probs_O)