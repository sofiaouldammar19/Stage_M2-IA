"""
Calcul du F1 par concept MEDIA (précision, rappel, F1 exact sur spans BIO)
pour trois formats de fichiers de prédiction :
  - cam_baseline : token | true_label | pred_label (CamemBERT baseline)
  - cam_aug      : ref_label | pred_label sans token (CamemBERT augmenté)
  - llama        : token | pred_label + fichier ref séparé (LLM fine-tuné)
Produit un CSV récapitulatif et un affichage terminal trié par TP décroissant.
"""

import argparse
import csv
from collections import defaultdict
from typing import List, Tuple, Dict


def parse_args():
    """Parse les arguments : format de fichier, chemins pred/ref dev et test, chemin CSV de sortie."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--format",     required=True,
                        choices=["cam_baseline", "cam_aug", "llama"])
    parser.add_argument("--pred_dev",   required=True)
    parser.add_argument("--pred_test",  required=True)
    parser.add_argument("--ref_dev",    default=None)
    parser.add_argument("--ref_test",   default=None)
    parser.add_argument("--output_csv", default="f1_per_concept.csv")
    return parser.parse_args()


def load_conll_3col(filepath: str) -> Tuple[List[List[str]], List[List[str]]]:
    """
    Format CamemBERT baseline : token TAB true_label TAB pred_label.
    Retourne (ref_sents, hyp_sents).
    """
    ref_sents, hyp_sents = [], []
    cur_ref, cur_hyp = [], []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if cur_ref:
                    ref_sents.append(cur_ref)
                    hyp_sents.append(cur_hyp)
                    cur_ref, cur_hyp = [], []
            else:
                parts = line.split("\t") if "\t" in line else line.split()
                if len(parts) >= 3:
                    cur_ref.append(parts[1])
                    cur_hyp.append(parts[2])
    if cur_ref:
        ref_sents.append(cur_ref)
        hyp_sents.append(cur_hyp)
    return ref_sents, hyp_sents


def load_conll_ref_pred(filepath: str) -> Tuple[List[List[str]], List[List[str]]]:
    """
    Format CamemBERT augmenté : ref_label TAB pred_label, sans token.
    Retourne (ref_sents, hyp_sents).
    """
    ref_sents, hyp_sents = [], []
    cur_ref, cur_hyp = [], []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if cur_ref:
                    ref_sents.append(cur_ref)
                    hyp_sents.append(cur_hyp)
                    cur_ref, cur_hyp = [], []
            else:
                parts = line.split("\t") if "\t" in line else line.split()
                if len(parts) >= 2:
                    cur_ref.append(parts[0])
                    cur_hyp.append(parts[1])
    if cur_ref:
        ref_sents.append(cur_ref)
        hyp_sents.append(cur_hyp)
    return ref_sents, hyp_sents


def load_conll_single(filepath: str) -> List[List[str]]:
    """
    Format LLaMA : token TAB pred_label.
    Retourne uniquement les labels (colonne 1).
    """
    sents, cur = [], []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if cur:
                    sents.append(cur)
                    cur = []
            else:
                parts = line.split("\t") if "\t" in line else line.split()
                if len(parts) >= 2:
                    cur.append(parts[1])
    if cur:
        sents.append(cur)
    return sents


def bio_to_spans(labels: List[str]) -> List[Tuple[str, int, int]]:
    """
    Convertit une séquence BIO en liste de spans (concept, idx_debut, idx_fin).
    idx_fin est inclusif.
    Un I- orphelin ouvre un nouveau span.
    Un changement de concept en I- ferme l'ancien et ouvre le nouveau.
    """
    spans = []
    current_concept = None
    start = None
    for i, lab in enumerate(labels):
        if lab in ("O", "null"):
            if current_concept is not None:
                spans.append((current_concept, start, i - 1))
                current_concept = None
                start = None
        elif lab.startswith("B-"):
            if current_concept is not None:
                spans.append((current_concept, start, i - 1))
            current_concept = lab[2:]
            start = i
        elif lab.startswith("I-"):
            concept = lab[2:]
            if current_concept is None:
                current_concept = concept
                start = i
            elif concept != current_concept:
                spans.append((current_concept, start, i - 1))
                current_concept = concept
                start = i
    if current_concept is not None:
        spans.append((current_concept, start, len(labels) - 1))
    return spans


def compute_f1_per_concept(
    ref_sents: List[List[str]],
    hyp_sents: List[List[str]]
) -> Dict[str, Dict]:
    """
    Calcule TP, FP, FN, précision, rappel et F1 par concept.
    Un span est TP uniquement si concept ET bornes exactes correspondent.
    """
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for ref_labels, hyp_labels in zip(ref_sents, hyp_sents):
        ref_spans = set(bio_to_spans(ref_labels))
        hyp_spans = set(bio_to_spans(hyp_labels))

        for span in ref_spans:
            concept = span[0]
            if span in hyp_spans:
                tp[concept] += 1
            else:
                fn[concept] += 1

        for span in hyp_spans:
            concept = span[0]
            if span not in ref_spans:
                fp[concept] += 1

    all_concepts = set(tp.keys()) | set(fp.keys()) | set(fn.keys())
    result = {}
    for c in all_concepts:
        t = tp.get(c, 0)
        f = fp.get(c, 0)
        n = fn.get(c, 0)
        precision = t / (t + f) if (t + f) > 0 else None
        recall    = t / (t + n) if (t + n) > 0 else None
        if precision is not None and recall is not None and (precision + recall) > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = None
        result[c] = {
            "TP": t, "FP": f, "FN": n,
            "precision": round(precision, 4) if precision is not None else None,
            "recall":    round(recall,    4) if recall    is not None else None,
            "F1":        round(f1,        4) if f1        is not None else None,
        }
    return result


def print_summary(combined: Dict, split_names: List[str]) -> None:
    """Affiche en terminal un tableau F1/précision/rappel/TP par concept, trié par TP décroissant."""
    print("\n" + "=" * 100)
    print("F1 PAR CONCEPT — RÉSUMÉ")
    print("=" * 100)
    print(f"{'Concept':<40} {'F1_dev':>8} {'P_dev':>7} {'R_dev':>7} {'TP_dev':>7}"
          f" {'F1_test':>8} {'P_test':>7} {'R_test':>7} {'TP_test':>7}")
    print("-" * 100)

    all_concepts = set()
    for s in split_names:
        all_concepts |= set(combined[s].keys())

    def sort_key(c):
        total = 0
        for s in split_names:
            total += combined[s].get(c, {}).get("TP", 0)
        return total

    for c in sorted(all_concepts, key=sort_key, reverse=True):
        dev  = combined.get("dev",  {}).get(c, {})
        test = combined.get("test", {}).get(c, {})
        fmt  = lambda x: f"{x:.3f}" if x is not None else "None"
        print(f"{c:<40}"
              f" {fmt(dev.get('F1')):>8} {fmt(dev.get('precision')):>7}"
              f" {fmt(dev.get('recall')):>7} {str(dev.get('TP','')):>7}"
              f" {fmt(test.get('F1')):>8} {fmt(test.get('precision')):>7}"
              f" {fmt(test.get('recall')):>7} {str(test.get('TP','')):>7}")
    print("=" * 100)


def save_csv(combined: Dict, split_names: List[str], output_path: str) -> None:
    """Écrit un CSV avec une ligne par concept et les métriques dev/test en colonnes."""
    all_concepts = set()
    for s in split_names:
        all_concepts |= set(combined[s].keys())

    def sort_key(c):
        total = 0
        for s in split_names:
            total += combined[s].get(c, {}).get("TP", 0)
        return total

    header = [
        "concept",
        "F1_dev", "precision_dev", "recall_dev", "TP_dev", "FP_dev", "FN_dev",
        "F1_test", "precision_test", "recall_test", "TP_test", "FP_test", "FN_test",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for c in sorted(all_concepts, key=sort_key, reverse=True):
            dev  = combined.get("dev",  {}).get(c, {})
            test = combined.get("test", {}).get(c, {})
            writer.writerow([
                c,
                dev.get("F1", ""),  dev.get("precision", ""), dev.get("recall", ""),
                dev.get("TP", ""),  dev.get("FP", ""),        dev.get("FN", ""),
                test.get("F1", ""), test.get("precision", ""), test.get("recall", ""),
                test.get("TP", ""), test.get("FP", ""),        test.get("FN", ""),
            ])
    print(f"[INFO] CSV sauvegardé : {output_path}")


if __name__ == "__main__":
    args = parse_args()

    if args.format == "llama" and (args.ref_dev is None or args.ref_test is None):
        raise ValueError("--ref_dev et --ref_test sont requis pour --format llama")

    splits = {
        "dev":  (args.pred_dev,  args.ref_dev),
        "test": (args.pred_test, args.ref_test),
    }
    combined = {}

    for split_name, (pred_path, ref_path) in splits.items():
        print(f"[INFO] Chargement {split_name} : {pred_path}")
        if args.format == "cam_baseline":
            ref_sents, hyp_sents = load_conll_3col(pred_path)
        elif args.format == "cam_aug":
            ref_sents, hyp_sents = load_conll_ref_pred(pred_path)
        else:
            ref_sents = load_conll_single(ref_path)
            hyp_sents = load_conll_single(pred_path)
        print(f"[INFO] {len(ref_sents)} phrases chargées")
        combined[split_name] = compute_f1_per_concept(ref_sents, hyp_sents)

    print_summary(combined, ["dev", "test"])
    save_csv(combined, ["dev", "test"], args.output_csv)