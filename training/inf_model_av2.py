"""
Inférence CamemBERTav2 fine-tuné (inf_model_av2.py) :
    Évaluation sur test et dev avec métriques seqeval (precision, recall, F1,
    classification_report) — format de sortie token / label vrai / label prédit.

Le tokenizer est instancié directement depuis tokenizer.json, sans passer par
AutoTokenizer. Pour CamemBERTav2 sous transformers 5.6.2, la résolution
automatique renvoie un backend byte-level qui segmente les mots caractère par
caractère (« chambre » -> ['Ġ','c',...]), ce qui détruit l'alignement mot/label.
La voie directe restitue la segmentation attendue (['chambre']) quel que soit
l'environnement, et doit être identique à celle utilisée à l'entraînement.
"""

import torch
import argparse
from tqdm import tqdm
from transformers import AutoModelForTokenClassification, PreTrainedTokenizerFast
from torch.utils.data import Dataset, DataLoader
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score


# =========================
# Arguments
# =========================
parser = argparse.ArgumentParser()

parser.add_argument("--model_dir",      type=str, required=True)
parser.add_argument("--test_path",      type=str, required=True)
parser.add_argument("--test_pred_path", type=str, required=True)
parser.add_argument("--dev_path",       type=str, required=True)
parser.add_argument("--dev_pred_path",  type=str, required=True)
parser.add_argument("--batch_size",     type=int, default=32)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# Lecture CoNLL
# =========================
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


test_texts, test_labels = read_conll(args.test_path)
dev_texts,  dev_labels  = read_conll(args.dev_path)


# =========================
# Chargement modèle et tokenizer
# =========================
# Tokenizer chargé directement depuis tokenizer.json, sans passer par
# AutoTokenizer : pour CamemBERTav2 sous transformers 5.6.2, la résolution
# automatique renvoie un backend byte-level qui segmente les mots caractère par
# caractère (« chambre » -> ['Ġ','c','h','a','m','b','r','e']), ce qui détruit
# l'alignement mot/label. La voie directe restitue la segmentation attendue
# (['chambre']) quel que soit l'environnement, et doit être identique à celle
# utilisée à l'entraînement.
tokenizer = PreTrainedTokenizerFast(
    tokenizer_file=f"{args.model_dir}/tokenizer.json",
    pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]",
    unk_token="[UNK]", mask_token="[MASK]",
    bos_token="[CLS]", eos_token="[SEP]",
)

# Contrôle de segmentation : un découpage caractère par caractère signale que le
# mauvais backend a été chargé et que les prédictions seraient fausses.
print(f"[TOKENIZER] classe   = {type(tokenizer).__name__}  is_fast={tokenizer.is_fast}")
print(f"[TOKENIZER] chambre  = {tokenizer.tokenize('chambre')}")
assert tokenizer.tokenize("chambre") == ["chambre"], \
    "tokenizer incorrect : segmentation inattendue, inférence annulée"

model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
model.to(device)
model.eval()

id2label = {int(k): v for k, v in model.config.id2label.items()}
label2id = {v: k for k, v in id2label.items()}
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


test_ds     = ConllDataset(test_texts, test_labels, tokenizer, MAX_LEN)
test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

dev_ds     = ConllDataset(dev_texts, dev_labels, tokenizer, MAX_LEN)
dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False)


# =========================
# Évaluation test/dev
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