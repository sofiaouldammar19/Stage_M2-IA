"""
Calcul de la similarité cosinus nearest-neighbor entre les corpus synthétiques
(tgen_*.txt) et MEDIA train, via sentence-transformers (MiniLM multilingue).
Produit un CSV pivoté par modèle × taille avec les statistiques de distribution
(moyenne, écart-type, quasi-duplicats, proches, éloignés).
"""

import argparse
import os
import csv
import torch
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME  = "paraphrase-multilingual-MiniLM-L12-v2"
BATCH_SIZE  = 512   # phrases encodées par batch
CHUNK_SIZE  = 2000  # phrases synthétiques traitées par chunk pour la similarité


def load_corpus(path: str) -> list:
    """Charge un fichier texte brut (une phrase par ligne) en ignorant les lignes vides et les commentaires."""
    sentences = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                sentences.append(line)
    return sentences


def parse_tgen_filename(path: str) -> tuple:
    """Extrait (model, size, prompt) depuis un nom de fichier tgen_model_size_prompt.txt."""
    name  = os.path.splitext(os.path.basename(path))[0]
    name  = name.replace("_clean", "")
    parts = name.split("_")
    model  = parts[1] if len(parts) > 1 else "unknown"
    size   = parts[2] if len(parts) > 2 else "unknown"
    prompt = parts[3] if len(parts) > 3 else "p1"
    return model, size, prompt


def encode(model: SentenceTransformer, sentences: list, device: str) -> torch.Tensor:
    """Encode une liste de phrases en embeddings L2-normalisés via sentence-transformers."""
    embeddings = model.encode(
        sentences,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,      # numpy d'abord, plus stable entre versions
        device=device,
        normalize_embeddings=True,
    )
    # Conversion numpy → tensor pour la multiplication matricielle GPU
    return torch.tensor(embeddings, dtype=torch.float32)


def nearest_neighbor_cosine(synth_emb: torch.Tensor,
                             train_emb: torch.Tensor,
                             device: str) -> np.ndarray:
    """
    Pour chaque phrase synthétique, retourne la similarité cosinus maximale
    avec MEDIA train via multiplication matricielle par chunks.

    synth_emb : (n_synth, 768) normalisé
    train_emb : (n_train, 768) normalisé
    → max_sims : (n_synth,) float numpy

    Comme les embeddings sont normalisés L2, le produit scalaire = cosine similarity.
    Plus la valeur est proche de 1, plus la phrase est proche de MEDIA train.
    """
    synth_emb = synth_emb.float().to(device)
    train_emb = train_emb.float().to(device)
    max_sims  = []

    for i in range(0, len(synth_emb), CHUNK_SIZE):
        chunk = synth_emb[i:i + CHUNK_SIZE]         # (chunk, 768)
        sims  = torch.mm(chunk, train_emb.T)         # (chunk, n_train)
        max_s = sims.max(dim=1).values               # (chunk,)
        max_sims.append(max_s.cpu().numpy())

    return np.concatenate(max_sims)


def compute_stats(max_sims: np.ndarray) -> dict:
    """
    Calcule les statistiques de distribution des similarités cosinus.

    Seuils :
      > 0.9  = quasi-duplicat avec MEDIA train (très proche)
      0.5-0.9 = proche
      < 0.5  = éloigné (hors distribution)

    Un bon corpus synthétique a une moyenne élevée (proche de MEDIA)
    sans trop de quasi-duplicats (diversité préservée).
    """
    return {
        "cosine_mean":   round(float(np.mean(max_sims)), 4),
        "cosine_std":    round(float(np.std(max_sims)),  4),
        "pct_quasi_dup": round(float(np.mean(max_sims > 0.9))  * 100, 2),
        "pct_proche":    round(float(np.mean((max_sims >= 0.5) & (max_sims <= 0.9))) * 100, 2),
        "pct_eloigne":   round(float(np.mean(max_sims < 0.5))  * 100, 2),
    }


def save_csv_pivoted(rows: list, path: str):
    """
    CSV pivoté :
    lignes   = modèles (llama70b, llama8b, mistral7b, qwen8b)
    colonnes = cosine_mean_5k, cosine_mean_10k, cosine_mean_50k,
               pct_quasi_dup_5k, ..., pct_proche_5k, ..., pct_eloigne_5k, ...
    """
    sizes  = ["5k", "10k", "50k"]
    models = ["llama70b", "llama8b", "mistral7b", "qwen8b"]
    stats  = ["cosine_mean", "cosine_std", "pct_quasi_dup", "pct_proche", "pct_eloigne"]

    index = {(r["model"], r["size"]): r for r in rows if "model" in r}

    out_rows = []
    for model in models:
        row = {"corpus": model}
        for size in sizes:
            key = (model, size)
            for s in stats:
                col = f"{s}_{size}"
                row[col] = index[key][s] if key in index else ""
        out_rows.append(row)

    fieldnames = ["corpus"] + [f"{s}_{sz}" for sz in sizes for s in stats]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"[OK] {path} ({len(out_rows)} lignes)")


def parse_args():
    """Parse les arguments en ligne de commande : dossier des synthétiques, corpus MEDIA train, dossier de sortie."""
    p = argparse.ArgumentParser()
    p.add_argument("--gen_dir",     required=True)
    p.add_argument("--media_train", required=True)
    p.add_argument("--output_dir",  required=True)
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device : {device}")

    # Chargement modèle sentence-transformers
    print(f"[INFO] Chargement {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME, device=device)
    print("[OK] Modèle chargé")

    # Encodage MEDIA train une seule fois (réutilisé pour tous les fichiers synthétiques)
    print("\n[INFO] Encodage MEDIA train...")
    train_sentences = load_corpus(args.media_train)
    print(f"  {len(train_sentences)} phrases")
    train_emb = encode(model, train_sentences, device)
    print(f"  Embeddings train : {train_emb.shape}")

    # Découverte automatique des fichiers tgen_*.txt dans gen_dir
    # Règle : pour Mistral, on prend la version _clean.txt si elle existe
    all_files = os.listdir(args.gen_dir)
    gen_files = []
    for f in sorted(all_files):
        if not f.startswith("tgen_") or not f.endswith(".txt"):
            continue
        if "mistral" in f and not f.endswith("_clean.txt"):
            if f.replace(".txt", "_clean.txt") in all_files:
                continue
        if "mistral" not in f and f.endswith("_clean.txt"):
            continue
        gen_files.append(os.path.join(args.gen_dir, f))

    print(f"\n[INFO] {len(gen_files)} fichiers synthétiques détectés")

    rows = []

    for filepath in sorted(gen_files):
        model_name, size, prompt = parse_tgen_filename(filepath)
        label = f"{model_name}_{size}_{prompt}"
        sentences = load_corpus(filepath)

        print(f"\n[{label}] {len(sentences)} phrases")
        print("  Encodage...")
        synth_emb = encode(model, sentences, device)

        print("  Calcul nearest-neighbor cosine...")
        max_sims = nearest_neighbor_cosine(synth_emb, train_emb, device)

        stats = compute_stats(max_sims)
        print(f"  cosine_mean    : {stats['cosine_mean']}")
        print(f"  cosine_std     : {stats['cosine_std']}")
        print(f"  % quasi-dup    : {stats['pct_quasi_dup']}%")
        print(f"  % proche       : {stats['pct_proche']}%")
        print(f"  % éloigné      : {stats['pct_eloigne']}%")

        rows.append({
            "model":  model_name,
            "size":   size,
            "prompt": prompt,
            **stats,
        })

    out_path = os.path.join(args.output_dir, "cosine_similarity.csv")
    save_csv_pivoted(rows, out_path)
    print(f"\n[DONE] → {out_path}")