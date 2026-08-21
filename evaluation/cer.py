"""
Calcul du CER (Concept Error Rate) par distance de Levenshtein sur séquences
de concepts BIO, pour deux formats de fichiers de prédictions (inspiré du code
cer.cpp de Sahar Ghannay) :
  - cam  : un seul fichier ref_label|pred_label (format CamemBERT augmenté)
  - llama: deux fichiers séparés token|label (format LLM fine-tuné)
"""

from typing import List, Tuple
import argparse


def load_conll_single(filepath: str) -> List[List[str]]:
    """Lit un fichier token|label et retourne la liste des séquences de labels par phrase."""
    sentences, current = [], []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if current:
                    sentences.append(current)
                    current = []
            else:
                parts = line.split("\t") if "\t" in line else line.split()
                if len(parts) >= 2:
                    current.append(parts[1])
    if current:
        sentences.append(current)
    return sentences


def load_conll_ref_pred(filepath: str) -> Tuple[List[List[str]], List[List[str]]]:
    """Lit un fichier ref_label|pred_label et retourne les deux séquences séparément."""
    ref_sentences, hyp_sentences = [], []
    current_ref, current_hyp = [], []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if current_ref:
                    ref_sentences.append(current_ref)
                    hyp_sentences.append(current_hyp)
                    current_ref, current_hyp = [], []
            else:
                parts = line.split("\t") if "\t" in line else line.split()
                if len(parts) >= 2:
                    current_ref.append(parts[0])
                    current_hyp.append(parts[1])
    if current_ref:
        ref_sentences.append(current_ref)
        hyp_sentences.append(current_hyp)
    return ref_sentences, hyp_sentences

def load_conll_token_ref_pred(filepath: str) -> Tuple[List[List[str]], List[List[str]]]:
    """Lit un fichier token|ref_label|pred_label (3 colonnes) et retourne les
    séquences de référence et d'hypothèse. Format produit par inf_model_av2.py :
    la colonne 0 est le token (ignorée ici), la 1 la référence, la 2 la prédiction."""
    ref_sentences, hyp_sentences = [], []
    current_ref, current_hyp = [], []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if current_ref:
                    ref_sentences.append(current_ref)
                    hyp_sentences.append(current_hyp)
                    current_ref, current_hyp = [], []
            else:
                parts = line.split("\t") if "\t" in line else line.split()
                if len(parts) >= 3:
                    current_ref.append(parts[1])
                    current_hyp.append(parts[2])
    if current_ref:
        ref_sentences.append(current_ref)
        hyp_sentences.append(current_hyp)
    return ref_sentences, hyp_sentences


def compute_cer_from_token_ref_pred(filepath: str) -> float:
    """Calcule le CER depuis un seul fichier token|ref_label|pred_label (3 colonnes)."""
    ref_sentences, hyp_sentences = load_conll_token_ref_pred(filepath)
    total_err, total_ref = 0, 0
    for ref_labels, hyp_labels in zip(ref_sentences, hyp_sentences):
        err, ref_len = levenshtein(bio_to_concepts(ref_labels), bio_to_concepts(hyp_labels))
        total_err += err
        total_ref += ref_len
    return 0.0 if total_ref == 0 else 100.0 * total_err / total_ref


def bio_to_concepts(labels: List[str]) -> List[str]:
    """Extrait la séquence de noms de concepts depuis des labels BIO (ignore O et I- orphelins)."""
    concepts, current = [], None
    for lab in labels:
        if lab in ("O", "null"):
            current = None
        elif lab.startswith("B-"):
            current = lab[2:]
            concepts.append(current)
        elif lab.startswith("I-"):
            if current is None:
                current = lab[2:]
                concepts.append(current)
    return concepts


def levenshtein(ref: List[str], hyp: List[str]) -> Tuple[int, int]:
    """Calcule la distance de Levenshtein entre deux séquences et retourne (nb_erreurs, longueur_ref)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i-1] == hyp[j-1] else 1
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
    return dp[n][m], n


def compute_cer_from_two_files(ref_filepath: str, hyp_filepath: str) -> float:
    """Calcule le CER depuis deux fichiers séparés token|label (format LLaMA fine-tuné)."""
    ref_sentences = load_conll_single(ref_filepath)
    hyp_sentences = load_conll_single(hyp_filepath)
    total_err, total_ref = 0, 0
    for ref_labels, hyp_labels in zip(ref_sentences, hyp_sentences):
        err, ref_len = levenshtein(bio_to_concepts(ref_labels), bio_to_concepts(hyp_labels))
        total_err += err
        total_ref += ref_len
    return 0.0 if total_ref == 0 else 100.0 * total_err / total_ref


def compute_cer_from_single_file(filepath: str) -> float:
    """Calcule le CER depuis un seul fichier ref_label|pred_label (format CamemBERT augmenté)."""
    ref_sentences, hyp_sentences = load_conll_ref_pred(filepath)
    total_err, total_ref = 0, 0
    for ref_labels, hyp_labels in zip(ref_sentences, hyp_sentences):
        err, ref_len = levenshtein(bio_to_concepts(ref_labels), bio_to_concepts(hyp_labels))
        total_err += err
        total_ref += ref_len
    return 0.0 if total_ref == 0 else 100.0 * total_err / total_ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name",   type=str, required=True,
                        help="Nom du modèle (affichage uniquement)")
    parser.add_argument("--split",  type=str, required=True,
                        help="dev ou test (affichage uniquement)")
    parser.add_argument("--format", type=str, required=True, choices=["cam", "cam3", "llama"],
                        help="cam : ref|pred ; cam3 : token|ref|pred ; llama : deux fichiers token|label")
    parser.add_argument("--pred",   type=str, required=True,
                        help="Fichier de prédictions")
    parser.add_argument("--ref",    type=str, default=None,
                        help="Fichier de référence (requis seulement pour --format llama)")
    args = parser.parse_args()

    if args.format == "cam":
        cer = compute_cer_from_single_file(args.pred)
    elif args.format == "cam3":
        cer = compute_cer_from_token_ref_pred(args.pred)
    else:
        if args.ref is None:
            raise ValueError("--ref est requis pour le format llama")
        cer = compute_cer_from_two_files(args.ref, args.pred)

    print(f"CER {args.name} {args.split}: {cer:.2f}")