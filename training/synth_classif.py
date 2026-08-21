"""
[Inférence-diagnostic] Annotation d'un corpus synthétique par un modèle de
token classification (CamemBERT base OU CamemBERTav2), en vue de l'active learning.

Pour CHAQUE mot du corpus synthétique, on produit :
    - le token,
    - le top-4 des labels prédits avec leur probabilité (du plus sûr au moins sûr),
    - la margin = proba(top-1) - proba(top-2).

Sortie : fichier JSON indenté, une phrase = un bloc multi-lignes séparé par une
ligne vide (format lisible). Le même script sert pour les deux modèles : seuls
--model_dir et --model_key changent.
"""

import torch
import argparse
import json
import os
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForTokenClassification, PreTrainedTokenizerFast
from torch.utils.data import Dataset, DataLoader


# =========================
# Arguments
# =========================
parser = argparse.ArgumentParser()
parser.add_argument("--model_dir",  type=str, required=True,
                    help="Checkpoint du modèle de token classification (CamemBERT ou av2)")
parser.add_argument("--model_key",  type=str, required=True,
                    help="Nom court du modèle dans le JSON (ex: 'camembert' ou 'av2')")
parser.add_argument("--fic_path",   type=str, required=True,
                    help="Corpus synthétique CoNLL (mots seuls, sans labels)")
parser.add_argument("--out_path",   type=str, required=True,
                    help="Fichier JSON de sortie")
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--max_len",    type=int, default=512)
parser.add_argument("--top_k",      type=int, default=4)
args = parser.parse_args()

device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = args.max_len


# =========================
# Lecture CoNLL sans labels (mots seuls)
# On NE nettoie PAS les tokens : les deux modèles doivent voir EXACTEMENT les
# mêmes mots pour que la fusion mot-à-mot soit correcte.
# =========================
def read_conll_tokens_only(path):
    """Lit un fichier CoNLL sans labels (un mot par ligne, phrases séparées par
    une ligne vide) et retourne la liste des phrases (listes de mots), sans
    aucun nettoyage des tokens."""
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
                tokens.append(line.split()[0])
        if tokens:
            sentences.append(tokens)
    return sentences


fic_texts = read_conll_tokens_only(args.fic_path)
print(f"[INFO] Phrases lues : {len(fic_texts)}")


# =========================
# Chargement modèle et tokenizer
# =========================
if args.model_key == "av2":
    # CamemBERTav2 : son tokenizer_config.json déclare tokenizer_class =
    # "RobertaTokenizer" (héritage de transformers 4.18). Sous transformers 5.x,
    # cette déclaration impose un pré-tokenizer ByteLevel par-dessus le backend
    # WordPiece de tokenizer.json et détruit la tokenisation : 'chambre' devient
    # ['Ġ','c','h','a','m','b','r','e'] et le modèle s'effondre sur 'O'.
    # On instancie donc le backend directement depuis tokenizer.json, ce qui
    # court-circuite entièrement la lecture de tokenizer_config.json.
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(args.model_dir, "tokenizer.json"),
        pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]",
        unk_token="[UNK]", mask_token="[MASK]",
        bos_token="[CLS]", eos_token="[SEP]",
    )
else:
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)

# Garde-fou : le 'Ġ' est le marqueur d'espace byte-level. Sa présence signifie
# que le backend WordPiece a été écrasé. Mieux vaut échouer ici que produire
# un corpus entier annoté 'O'.
assert "Ġ" not in "".join(tokenizer.tokenize("chambre")), \
    f"Tokenisation ByteLevel détectée pour '{args.model_key}' : {tokenizer.tokenize('chambre')}"

model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
model.to(device)
model.eval()

id2label = {int(k): v for k, v in model.config.id2label.items()}
num_labels = len(id2label)
print(f"[INFO] {num_labels} labels chargés depuis {args.model_dir}")
print(f"[INFO] Clé modèle dans le JSON : '{args.model_key}'")

# =========================
# Dataset tokens-only
# =========================
class ConllDatasetTokensOnly(Dataset):
    """Dataset PyTorch pour des phrases sans labels : tokenize chaque phrase
    pré-découpée en mots, pour l'inférence uniquement."""

    def __init__(self, texts, tokenizer, max_len):
        self.texts, self.tokenizer, self.max_len = texts, tokenizer, max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        words    = self.texts[idx]
        encoding = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in encoding.items()}


ds     = ConllDatasetTokensOnly(fic_texts, tokenizer, MAX_LEN)
loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)


# =========================
# Inférence-diagnostic : top-4 + probas + margin par mot
# =========================
def infer_diagnostic(loader, texts):
    """Pour chaque phrase, produit la phrase brute et une liste de mots ; pour
    chaque mot, le top-4 des labels prédits avec leur probabilité (triés du
    plus au moins probable) et la margin (proba top-1 - proba top-2). On ne
    conserve que le PREMIER sous-token de chaque mot (aligné via word_ids)."""
    results = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc=args.model_key)):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs        = model(input_ids=input_ids, attention_mask=attention_mask)

            # probs : (batch, seq_len, num_labels) — distribution complète par token
            probs = torch.softmax(outputs.logits, dim=-1)

            # top-k labels et probas, déjà triés du plus grand au plus petit
            topk_vals, topk_idx = torch.topk(probs, k=args.top_k, dim=-1)

            topk_vals_np = topk_vals.cpu().numpy()
            topk_idx_np  = topk_idx.cpu().numpy()

            start = batch_idx * loader.batch_size

            for i in range(input_ids.size(0)):
                sent_tokens = texts[start + i]
                encoding = tokenizer(
                    sent_tokens,
                    is_split_into_words=True,
                    truncation=True,
                    padding="max_length",
                    max_length=MAX_LEN,
                )
                word_ids = encoding.word_ids()

                mots = []
                previous_word_idx = None
                for j, word_idx in enumerate(word_ids):
                    if word_idx is None:
                        continue  # token spécial ([CLS], [SEP], padding)
                    if word_idx != previous_word_idx:
                        top4 = [
                            [id2label[int(topk_idx_np[i, j, r])],
                             round(float(topk_vals_np[i, j, r]), 6)]
                            for r in range(args.top_k)
                        ]
                        margin = round(top4[0][1] - top4[1][1], 6)
                        mots.append({
                            "mot":    sent_tokens[word_idx],
                            "top4":   top4,
                            "margin": margin,
                        })
                    previous_word_idx = word_idx

                results.append({
                    "phrase_id": start + i,
                    "phrase":    " ".join(sent_tokens),
                    "mots":      mots,
                })

    return results


# =========================
# Écriture JSON indentée
# Une phrase = un bloc multi-lignes, séparé du suivant par une ligne vide.
# =========================
diagnostic = infer_diagnostic(loader, fic_texts)

os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
with open(args.out_path, "w", encoding="utf-8") as f:
    for entry in diagnostic:
        obj = {
            "phrase_id": entry["phrase_id"],
            "model_key": args.model_key,
            "phrase":    entry["phrase"],
            "mots":      entry["mots"],
        }
        f.write(json.dumps(obj, ensure_ascii=False, indent=2))
        f.write("\n\n")   # ligne vide entre chaque phrase = séparateur

# ── Sondes de contrôle : cohérence tokenizer / encodeur ───────────────────────
print(f"[INFO] classe tokenizer  = {type(tokenizer).__name__}")
print(f"[INFO] is_fast           = {tokenizer.is_fast}")
print(f"[INFO] vocab tokenizer   = {len(tokenizer)}")
print(f"[INFO] embeddings modèle = {model.get_input_embeddings().weight.shape[0]}")
print(f"[INFO] num_labels        = {model.config.num_labels}")
print(f"[INFO] témoin 'chambre'  = {tokenizer.tokenize('chambre')}")

print(f"[INFO] Diagnostic écrit → {args.out_path}")
print(f"[INFO] {len(diagnostic)} phrases annotées par '{args.model_key}'")