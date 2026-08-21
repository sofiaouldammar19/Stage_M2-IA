"""
Déduplication par MinHash LSH (datasketch) sur n-grammes caractères :
détecte et supprime les phrases trop proches (similarité Jaccard > seuil)
dans les fichiers *_kept.txt, et écrit les phrases conservées dans
*_kept_dedup.txt. Traite tous les fichiers *_kept.txt d'un dossier en batch.
"""

import argparse
import os
import re
import glob
from datasketch import MinHash, MinHashLSH
from tqdm import tqdm

# ── Configuration ──────────────────────────────────────────────────────
NUM_PERM   = 128   # nombre de permutations MinHash (plus = précis, plus lent)
THRESHOLD  = 0.8   # seuil de similarité Jaccard au-dessus duquel on considère doublon
NGRAM_SIZE = 3     # taille des n-grammes caractères pour la signature MinHash

# ── Normalisation légère d'une phrase ──────────────────────────────────
def normalize(text):
    """Met le texte en minuscules et collapse les espaces multiples."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text

# ── Génération des n-grammes caractères d'une phrase ───────────────────
def char_ngrams(text, n):
    """Retourne l'ensemble des n-grammes caractères de longueur n présents dans text."""
    return set(text[i:i+n] for i in range(len(text) - n + 1))

# ── Création de la signature MinHash d'une phrase ──────────────────────
def make_minhash(text, num_perm, ngram_size):
    """Normalise le texte, extrait ses n-grammes caractères et retourne sa signature MinHash."""
    m   = MinHash(num_perm=num_perm)
    ngs = char_ngrams(normalize(text), ngram_size)
    for ng in ngs:
        m.update(ng.encode("utf-8"))
    return m

# ── Déduplication d'un fichier via MinHash LSH ─────────────────────────
def dedup_file(input_path, output_path, num_perm, threshold, ngram_size):
    """Déduplique un fichier *_kept.txt via MinHash LSH et écrit les phrases uniques dans output_path."""
    # ── Chargement des phrases ─────────────────────────────────────────
    with open(input_path, "r", encoding="utf-8") as f:
        phrases = [l.strip() for l in f if l.strip()]
    print(f"[INFO] {len(phrases)} phrases chargées depuis {input_path}")

    # ── Initialisation du LSH ──────────────────────────────────────────
    lsh   = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept  = []
    n_dup = 0

    for idx, phrase in enumerate(tqdm(phrases, desc=f"MinHash {os.path.basename(input_path)}")):
        m   = make_minhash(phrase, num_perm, ngram_size)
        key = f"phrase_{idx}"

        # ── Recherche de voisins proches déjà indexés ──────────────────
        result = lsh.query(m)

        if len(result) == 0:
            # ── Aucun doublon trouvé → on garde et on indexe ───────────
            lsh.insert(key, m)
            kept.append(phrase)
        else:
            # ── Doublon détecté → on rejette ───────────────────────────
            n_dup += 1

    # ── Sauvegarde des phrases conservées ─────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for phrase in kept:
            f.write(phrase + "\n")

    n_kept = len(kept)
    taux   = round(n_kept / len(phrases) * 100, 1) if phrases else 0.0
    print(f"[INFO] Conservées : {n_kept}/{len(phrases)} ({taux}%) | Doublons : {n_dup}")
    print(f"[INFO] Sauvegardé : {output_path}")

    return {"fichier": input_path, "total": len(phrases), "conservees": n_kept, "doublons": n_dup}

# ── Main ───────────────────────────────────────────────────────────────
def main():
    """Détecte tous les *_kept.txt dans input_dir, les déduplique et affiche un récapitulatif global."""
    parser = argparse.ArgumentParser(
        description="Déduplication MinHash — détecte les fichiers *_kept.txt automatiquement"
    )
    parser.add_argument("--input_dir",  required=True,
                        help="Dossier contenant les fichiers *_kept.txt")
    parser.add_argument("--output_dir", required=True,
                        help="Dossier de sortie pour les fichiers *_kept_dedup.txt")
    parser.add_argument("--threshold",  type=float, default=THRESHOLD,
                        help=f"Seuil Jaccard (défaut : {THRESHOLD})")
    parser.add_argument("--num_perm",   type=int,   default=NUM_PERM,
                        help=f"Nombre de permutations (défaut : {NUM_PERM})")
    parser.add_argument("--ngram_size", type=int,   default=NGRAM_SIZE,
                        help=f"Taille n-grammes caractères (défaut : {NGRAM_SIZE})")
    args = parser.parse_args()

    # ── Détection automatique de tous les *_kept.txt dans input_dir ────
    pattern     = os.path.join(args.input_dir, "*_kept.txt")
    input_files = sorted(glob.glob(pattern))

    if not input_files:
        print(f"[ERROR] Aucun fichier *_kept.txt trouvé dans {args.input_dir}")
        return

    print(f"[INFO] {len(input_files)} fichier(s) détecté(s) :")
    for f in input_files:
        print(f"       {os.path.basename(f)}")

    os.makedirs(args.output_dir, exist_ok=True)
    all_stats = []

    for input_path in input_files:
        # ── Nom de sortie : _kept.txt → _kept_dedup.txt ────────────────
        out_name    = os.path.basename(input_path).replace("_kept.txt", "_kept_dedup.txt")
        output_path = os.path.join(args.output_dir, out_name)

        stats = dedup_file(
            input_path, output_path,
            args.num_perm, args.threshold, args.ngram_size
        )
        all_stats.append(stats)

    # ── Récapitulatif global ───────────────────────────────────────────
    print("\n[RÉCAP]")
    print(f"{'Fichier':<50} {'Total':>7} {'Gardées':>8} {'Doublons':>9} {'Taux':>6}")
    print("-" * 85)
    for s in all_stats:
        taux = round(s["conservees"] / s["total"] * 100, 1) if s["total"] else 0.0
        print(f"{os.path.basename(s['fichier']):<50} {s['total']:>7} "
              f"{s['conservees']:>8} {s['doublons']:>9} {taux:>5.1f}%")

if __name__ == "__main__":
    main()