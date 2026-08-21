"""
Calcule MATTR (fenêtre glissante numpy), Self-BLEU-3 micro (corpus_bleu avec
sous-échantillonnage) et BLEU-3 macro vs MEDIA train (sentence_bleu method4
rescale) pour MEDIA train et les corpus synthétiques gen_*_kept_dedup.txt
(prompt 1). Produit un JSON de résultats et un récapitulatif terminal.
"""

import argparse
import os
import glob
import json
import random
import numpy as np
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction

# ── Configuration ──────────────────────────────────────────────────────
MATTR_W         = 100
SEED            = 42
SELF_BLEU_N     = 3
SELF_BLEU_N_HYP = 1000
SELF_BLEU_N_REF = 1000
BLEU_N          = 3
BLEU_N_REF      = 1000

# ── Chargement des phrases d'un fichier ────────────────────────────────
def load_phrases(path):
    """Charge un fichier texte brut (une phrase par ligne) et retourne la liste des lignes non vides."""
    with open(path, "r", encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]

# ── MATTR sur flux concaténé ───────────────────────────────────────────
# Fenêtre glissante de taille w sur tous les tokens du corpus concaténés.
# À chaque position, on calcule le ratio types uniques / taille de fenêtre.
# Le score final est la moyenne de ces ratios sur toutes les fenêtres.
# Plus la valeur est haute, plus le corpus est lexicalement varié.
def compute_mattr(phrases, w):
    """Calcule le MATTR par fenêtre glissante numpy sur le corpus concaténé ; retourne None si trop court."""
    tokens = []
    for phrase in phrases:
        tokens.extend(phrase.lower().split())
    if len(tokens) < w:
        return None
    scores = []
    for i in range(len(tokens) - w + 1):
        window = tokens[i:i + w]
        scores.append(len(set(window)) / w)
    return round(float(np.mean(scores)), 6)

# ── Self-BLEU micro (corpus-level) ────────────────────────────────────
# Chaque phrase est l'hypothèse ; toutes les autres sont ses références.
# corpus_bleu agrège les counts n-gram sur toutes les paires avant de
# calculer la précision → mode micro (statistiques globales).
# Plus la valeur est haute, plus le corpus est répétitif.
# On échantillonne n_hyp hypothèses et n_ref références par hypothèse
# pour rendre le calcul tractable sur les grands corpus.
def compute_self_bleu_micro(phrases, n=3, n_hyp=1000, n_ref=1000, seed=42):
    """Calcule le Self-BLEU-n en mode micro via corpus_bleu avec sous-échantillonnage des hypothèses et références."""
    rng       = random.Random(seed)
    tokenized = [p.lower().split() for p in phrases]
    if len(tokenized) > n_hyp:
        idx_hyp = rng.sample(range(len(tokenized)), n_hyp)
    else:
        idx_hyp = list(range(len(tokenized)))
    weights      = tuple([1 / n] * n)
    list_of_refs = []
    hyps         = []
    for i in idx_hyp:
        hyp    = tokenized[i]
        others = [tokenized[j] for j in range(len(tokenized)) if j != i]
        refs   = rng.sample(others, n_ref) if len(others) > n_ref else others
        list_of_refs.append(refs)
        hyps.append(hyp)
        score: float = float(corpus_bleu(list_of_refs, hyps, weights=weights))  # type: ignore[arg-type]
        return round(score, 6)

# ── BLEU macro vs MEDIA avec rescale ──────────────────────────────────
# Pour chaque phrase synthétique, on calcule un sentence_bleu contre
# n_ref phrases du train MEDIA tirées aléatoirement, puis on moyenne.
# method4 (rescale) : interpolation géométrique des précisions n-gram,
# évite les zéros quand un ordre est absent dans l'hypothèse courte.
# Plus la valeur est haute, plus les phrases ressemblent à MEDIA.
def compute_bleu_macro_vs_ref(synth_phrases, ref_phrases, n=3, n_ref=1000, seed=42):
    """Calcule le BLEU-n macro de chaque phrase synthétique contre n_ref phrases MEDIA train tirées aléatoirement."""
    rng            = random.Random(seed)
    tokenized_synt = [p.lower().split() for p in synth_phrases]
    tokenized_ref  = [p.lower().split() for p in ref_phrases]
    weights        = tuple([1 / n] * n)
    sf             = SmoothingFunction().method4
    scores = []
    for hyp in tqdm(tokenized_synt, desc="  BLEU vs MEDIA", leave=False):
        refs  = rng.sample(tokenized_ref, n_ref) if len(tokenized_ref) > n_ref \
                else tokenized_ref
        score = sentence_bleu(refs, hyp, weights=weights, smoothing_function=sf)
        scores.append(score)
    return round(float(np.mean(scores)), 6)

# ── Calcul des trois métriques pour un corpus ─────────────────────────
def evaluate_corpus(name, phrases, ref_phrases,
                    mattr_w, self_bleu_n, self_bleu_n_hyp, self_bleu_n_ref,
                    bleu_n, bleu_n_ref, seed):
    """Orchestre le calcul de MATTR, Self-BLEU micro et BLEU macro pour un corpus donné et retourne un dict de résultats."""
    print(f"\n[INFO] Évaluation : {name} ({len(phrases)} phrases)")

    print(f"  → MATTR (w={mattr_w})...")
    mattr = compute_mattr(phrases, mattr_w)

    print(f"  → Self-BLEU-{self_bleu_n} micro ({self_bleu_n_hyp} hyp, {self_bleu_n_ref} ref/hyp)...")
    sb = compute_self_bleu_micro(phrases, n=self_bleu_n,
                                  n_hyp=self_bleu_n_hyp,
                                  n_ref=self_bleu_n_ref,
                                  seed=seed)

    print(f"  → BLEU-{bleu_n} macro vs MEDIA train ({bleu_n_ref} ref, rescale)...")
    bleu_ref = compute_bleu_macro_vs_ref(phrases, ref_phrases,
                                          n=bleu_n, n_ref=bleu_n_ref,
                                          seed=seed) \
               if ref_phrases is not None else None

    return {
        "corpus":                         name,
        "n_phrases":                      len(phrases),
        "mattr":                          mattr,
        f"self_bleu_{self_bleu_n}_micro": sb,
        f"bleu_{bleu_n}_macro_vs_media":  bleu_ref,
    }

# ── Main ───────────────────────────────────────────────────────────────
def main():
    """Parse les arguments, évalue MEDIA train et tous les gen_*_kept_dedup.txt, sauvegarde les résultats en JSON."""
    parser = argparse.ArgumentParser(
        description="MATTR + Self-BLEU micro + BLEU macro vs MEDIA"
    )
    parser.add_argument("--train_file",        required=True)
    parser.add_argument("--synth_dir",         required=True)
    parser.add_argument("--output_json",       required=True)
    parser.add_argument("--mattr_w",           type=int, default=MATTR_W)
    parser.add_argument("--self_bleu_n",       type=int, default=SELF_BLEU_N)
    parser.add_argument("--self_bleu_n_hyp",   type=int, default=SELF_BLEU_N_HYP)
    parser.add_argument("--self_bleu_n_ref",   type=int, default=SELF_BLEU_N_REF)
    parser.add_argument("--bleu_n",            type=int, default=BLEU_N)
    parser.add_argument("--bleu_n_ref",        type=int, default=BLEU_N_REF)
    parser.add_argument("--seed",              type=int, default=SEED)
    args = parser.parse_args()

    train_phrases = load_phrases(args.train_file)
    print(f"[INFO] MEDIA train : {len(train_phrases)} phrases")

    all_results = []

    # MEDIA train évalué en référence (BLEU vs lui-même ≈ plafond)
    all_results.append(evaluate_corpus(
        name             = "media_train",
        phrases          = train_phrases,
        ref_phrases      = train_phrases,
        mattr_w          = args.mattr_w,
        self_bleu_n      = args.self_bleu_n,
        self_bleu_n_hyp  = args.self_bleu_n_hyp,
        self_bleu_n_ref  = args.self_bleu_n_ref,
        bleu_n           = args.bleu_n,
        bleu_n_ref       = args.bleu_n_ref,
        seed             = args.seed,
    ))

    pattern     = os.path.join(args.synth_dir, "gen_*_kept_dedup.txt")
    synth_files = sorted(glob.glob(pattern))

    if not synth_files:
        print(f"[WARN] Aucun fichier gen_*_kept_dedup.txt dans {args.synth_dir}")
    else:
        print(f"[INFO] {len(synth_files)} fichier(s) détecté(s)")

    for fpath in synth_files:
        name    = os.path.splitext(os.path.basename(fpath))[0]
        phrases = load_phrases(fpath)
        all_results.append(evaluate_corpus(
            name             = name,
            phrases          = phrases,
            ref_phrases      = train_phrases,
            mattr_w          = args.mattr_w,
            self_bleu_n      = args.self_bleu_n,
            self_bleu_n_hyp  = args.self_bleu_n_hyp,
            self_bleu_n_ref  = args.self_bleu_n_ref,
            bleu_n           = args.bleu_n,
            bleu_n_ref       = args.bleu_n_ref,
            seed             = args.seed,
        ))

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] Résultats sauvegardés : {args.output_json}")

    sb_key   = f"self_bleu_{args.self_bleu_n}_micro"
    bleu_key = f"bleu_{args.bleu_n}_macro_vs_media"
    print("\n[RÉCAP]")
    hdr = (f"{'Corpus':<50} {'N':>7} {'MATTR':>8} "
           f"{f'SB-{args.self_bleu_n}':>8} {f'BLEU-{args.bleu_n}':>9}")
    print(hdr)
    print("-" * len(hdr))
    for r in all_results:
        print(
            f"{r['corpus']:<50} {r['n_phrases']:>7} "
            f"{str(r.get('mattr',   '-')):>8} "
            f"{str(r.get(sb_key,   '-')):>8} "
            f"{str(r.get(bleu_key, '-')):>9}"
        )

if __name__ == "__main__":
    main()