"""
Calcule le CER (Concept Error Rate) par concept MEDIA via distance de Levenshtein
avec backtrace (substitutions / suppressions / insertions), pour trois formats :
  - cam         : ref_label | pred_label sans token (CamemBERT augmenté)
  - llama       : deux fichiers séparés token | label (LLM fine-tuné)
  - cam_baseline: token | ref_label | pred_label sur 3 colonnes (CamemBERT baseline)
Produit un CSV et un affichage terminal triés par erreur pondérée décroissante,
enrichis par train_count et quartile_position comptés directement sur le corpus
d'apprentissage passé en argument.
Produit également un CSV des couples (concept_ref, concept_hyp) observés en
substitution, matière première de la matrice de confusion.
La segmentation BIO et le comptage des opérations reproduisent à l'identique
cer.cpp (Ghannay), afin que le CER par concept soit réconciliable avec le CER global.
"""

import argparse
import csv
from collections import defaultdict, Counter
from statistics import quantiles
from typing import List, Tuple, Dict


def parse_args():
    """Parse les arguments : format de fichier, chemins pred/ref dev et test, train CoNLL, CSV de sortie."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dev",   required=True,
                        help="Fichier prédictions dev")
    parser.add_argument("--input_test",  required=True,
                        help="Fichier prédictions test")
    parser.add_argument("--format",      required=True,
                        choices=["cam", "llama", "cam_baseline"],
                        help="cam : ref|pred sans token ; llama : deux fichiers token|label ; cam_baseline : token|ref|pred")
    parser.add_argument("--ref_dev",     default=None,
                        help="Référence dev token|label (requis pour --format llama)")
    parser.add_argument("--ref_test",    default=None,
                        help="Référence test token|label (requis pour --format llama)")
    parser.add_argument("--train_conll", required=True,
                        help="Corpus d'apprentissage token|label sur lequel le modèle a été entraîné "
                             "(original ou augmenté) — train_count en est compté")
    parser.add_argument("--output_csv",  default="error_profiles.csv")
    return parser.parse_args()


def load_conll_ref_pred(filepath: str) -> Tuple[List[List[str]], List[List[str]]]:
    """Lit un fichier ref_label | pred_label sans token (format CamemBERT augmenté)."""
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


def load_conll_single(filepath: str) -> List[List[str]]:
    """Lit un fichier token | label et retourne uniquement les labels (colonne 1) — format LLaMA."""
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


def load_conll_3col(filepath: str) -> Tuple[List[List[str]], List[List[str]]]:
    """Lit un fichier token | ref_label | pred_label sur 3 colonnes (format CamemBERT baseline)."""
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
                parts = line.split("\t")
                if len(parts) >= 3:
                    current_ref.append(parts[1])
                    current_hyp.append(parts[2])
    if current_ref:
        ref_sentences.append(current_ref)
        hyp_sentences.append(current_hyp)
    return ref_sentences, hyp_sentences


def bio_to_concepts(labels: List[str]) -> List[str]:
    """
    Extrait la séquence de noms de concepts depuis des labels BIO (ignore O et I- orphelins).

    Règle de segmentation reproduisant à l'identique celle de cer.cpp (Ghannay) :
      - O / null                : ferme le segment courant.
      - B-x                     : ouvre toujours un nouveau segment x.
      - I-x sans segment ouvert : ouvre un segment x (I- orphelin).
      - I-x avec segment ouvert : ignoré, quel que soit x.

    Le dernier point est délibéré. Dans cer.cpp le drapeau `in_annot` est un booléen :
    il mémorise qu'un segment est ouvert, jamais lequel. Un I-y placé à l'intérieur
    d'un B-x n'y déclenche donc aucune ouverture de segment, et y est absent du cdag
    aligné. Détecter cette violation BIO ici produirait un CER plus sévère mais NON
    comparable au CER de référence MEDIA ni aux valeurs publiées par Ghannay et al.
    La fidélité à la métrique de référence prime.
    """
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


def count_train_concepts(filepath: str) -> Tuple[Counter, int]:
    """
    Compte les occurrences de chaque concept dans un corpus d'apprentissage token|label.

    La segmentation passe par bio_to_concepts, donc par la règle exacte de cer.cpp.
    Ce choix n'est pas cosmétique : train_count et total_ref doivent compter la même
    chose, sinon leur mise en regard (Spearman CER vs train_count, axe x des figures)
    compare des unités différentes. Un B-x suivi de trois I-x compte pour UNE
    occurrence de x, pas quatre — la même convention que celle qui produit total_ref.

    Retourne le Counter et le nombre de phrases lues, ce dernier servant à vérifier
    quel corpus a réellement été chargé.
    """
    sentences = load_conll_single(filepath)
    counter = Counter()
    for labels in sentences:
        for c in bio_to_concepts(labels):
            counter[c] += 1
    return counter, len(sentences)


def compute_quartile_positions(counts: Counter) -> Dict[str, int]:
    """
    Assigne à chaque concept son quartile de fréquence dans le corpus d'apprentissage.

    Les seuils sont les quartiles empiriques de la distribution des train_count sur les
    concepts effectivement présents dans le corpus (méthode inclusive de
    statistics.quantiles). Quartile 1 = concepts les plus rares, 4 = les plus fréquents.

    Les seuils sont recalculés à chaque corpus. Deux CSV issus de corpus différents ont
    donc des quartiles NON comparables entre eux : sur un corpus augmenté, un concept
    peut changer de quartile sans que sa fréquence relative ait bougé, simplement parce
    que la distribution entière s'est déplacée. Seul train_count reste comparable.
    """
    valeurs = sorted(counts.values())
    if len(valeurs) < 4:
        return {c: 1 for c in counts}

    q1, q2, q3 = quantiles(valeurs, n=4, method="inclusive")
    positions = {}
    for c, n in counts.items():
        if   n <= q1: positions[c] = 1
        elif n <= q2: positions[c] = 2
        elif n <= q3: positions[c] = 3
        else:         positions[c] = 4
    return positions


def levenshtein_backtrace(ref: List[str], hyp: List[str]):
    """Calcule la distance de Levenshtein et retrace les opérations (match/substitution/insertion/deletion)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0 and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1)
        ):
            if ref[i - 1] == hyp[j - 1]:
                ops.append(("match", ref[i - 1], hyp[j - 1]))
            else:
                ops.append(("substitution", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ops.append(("insertion", None, hyp[j - 1]))
            j -= 1
        else:
            ops.append(("deletion", ref[i - 1], None))
            i -= 1
    ops.reverse()
    return ops


def error_profiling(ref_sents: List[List[str]], hyp_sents: List[List[str]]):
    """
    Calcule, par concept, le nombre de suppressions, substitutions, insertions et
    d'occurrences de référence, via backtrace Levenshtein sur les séquences de concepts.

    Convention d'imputation reproduisant do_slu_alignments() de cer.cpp, où
    refw est incrémenté sur C, D et S mais jamais sur I, et err sur I, D et S :
      - deletion et substitution sont imputées au concept de la RÉFÉRENCE ;
      - insertion est imputée au concept de l'HYPOTHÈSE, aucun concept de référence
        ne lui correspondant par définition.

    CER_raw[c] = (del[c] + sub[c] + ins[c]) / total_ref[c].
    Quand total_ref[c] == 0 (concept jamais présent en référence mais halluciné par le
    modèle), le ratio n'est pas défini : on renvoie None, mais on conserve ins[c], sans
    quoi ces erreurs disparaîtraient du décompte et la micro-recomposition
    sum(D + S + I) / sum(N_ref) ne redonnerait plus le CER global.

    Retourne également sub_pairs : Counter des couples (concept_ref, concept_hyp)
    observés en substitution.
    """
    concept_del = defaultdict(int)
    concept_sub = defaultdict(int)
    concept_ins = defaultdict(int)
    concept_ref = defaultdict(int)
    sub_pairs   = Counter()

    for ref_lab, hyp_lab in zip(ref_sents, hyp_sents):
        ref_c = bio_to_concepts(ref_lab)
        hyp_c = bio_to_concepts(hyp_lab)
        ops   = levenshtein_backtrace(ref_c, hyp_c)
        for op, ref_concept, hyp_concept in ops:
            if op == "match":
                concept_ref[ref_concept] += 1
            elif op == "deletion":
                concept_ref[ref_concept] += 1
                concept_del[ref_concept] += 1
            elif op == "substitution":
                concept_ref[ref_concept] += 1
                concept_sub[ref_concept] += 1
                sub_pairs[(ref_concept, hyp_concept)] += 1
            elif op == "insertion":
                concept_ins[hyp_concept] += 1

    all_concepts = set(concept_ref.keys()) | set(concept_ins.keys())
    result = {}
    for c in all_concepts:
        total_ref  = concept_ref.get(c, 0)
        del_count  = concept_del.get(c, 0)
        sub_count  = concept_sub.get(c, 0)
        ins_count  = concept_ins.get(c, 0)
        erreurs_ds = del_count + sub_count + ins_count
        cer_raw    = erreurs_ds / total_ref if total_ref > 0 else None
        result[c] = {
            "CER_raw":   round(cer_raw, 4) if cer_raw is not None else None,
            "total_ref": total_ref,
            "del":       del_count,
            "sub":       sub_count,
            "ins":       ins_count,
        }
    return result, sub_pairs


def check_global_cer(result: Dict, split_name: str) -> None:
    """
    Recompose le CER global à partir de la décomposition par concept et l'affiche.

    Test de non-régression : ce nombre doit être égal, à l'arrondi près, au CER renvoyé
    par cer.py / cer.cpp sur les mêmes fichiers. La propriété tient parce que
    sum_c(D_c + S_c + I_c) = D + S + I et sum_c(N_c) = N, chaque opération du backtrace
    étant imputée à exactement un concept. Si les deux valeurs divergent, la segmentation
    BIO, le chargement des fichiers ou l'imputation est cassé, et tout le CSV est faux.
    """
    D = sum(v["del"] for v in result.values())
    S = sum(v["sub"] for v in result.values())
    I = sum(v["ins"] for v in result.values())
    N = sum(v["total_ref"] for v in result.values())
    if N == 0:
        print(f"[WARN] {split_name} : aucun concept en référence")
        return
    print(f"[CHECK] {split_name} : N_ref={N}  D={D}  S={S}  I={I}")
    print(f"[CHECK] {split_name} : CER global recomposé = {100.0 * (D + S + I) / N:.2f} %")
    print(f"[CHECK] {split_name} :   dont Del={100.0*D/N:.2f} %  Sub={100.0*S/N:.2f} %  Ins={100.0*I/N:.2f} %")


def print_summary(combined: Dict, split_names: List[str], concept_data: Dict) -> None:
    """Affiche en terminal un tableau CER_raw/total_ref par concept, trié par erreur pondérée décroissante."""
    print("\n" + "=" * 90)
    print("ERROR PROFILING — RÉSUMÉ")
    print("=" * 90)
    print(f"{'Concept':<40} {'train_count':>12} {'quartile':>9}"
          f" {'CER_dev':>8} {'Ref_dev':>8} {'CER_test':>9} {'Ref_test':>9}")
    print("-" * 90)

    all_concepts = set()
    for s in split_names:
        all_concepts |= set(combined[s].keys())
    all_concepts |= set(concept_data.keys())

    def sort_key(c):
        vals = []
        for s in split_names:
            if c in combined[s]:
                cer  = combined[s][c]["CER_raw"]
                tref = combined[s][c]["total_ref"]
                if cer is not None and tref > 0:
                    vals.append(cer * tref)
        return max(vals) if vals else 0.0

    for c in sorted(all_concepts, key=sort_key, reverse=True):
        cp        = concept_data.get(c, {})
        tc        = cp.get("train_count", "")
        qp        = cp.get("quartile_position", "")
        dev_data  = combined.get("dev",  {}).get(c, {})
        test_data = combined.get("test", {}).get(c, {})
        cer_dev   = dev_data.get("CER_raw")
        ref_dev   = dev_data.get("total_ref", "")
        cer_test  = test_data.get("CER_raw")
        ref_test  = test_data.get("total_ref", "")
        cer_dev_str  = f"{cer_dev:.3f}"  if cer_dev  is not None else "None"
        cer_test_str = f"{cer_test:.3f}" if cer_test is not None else "None"
        print(f"{c:<40} {str(tc):>12} {str(qp):>9}"
              f" {cer_dev_str:>8} {str(ref_dev):>8}"
              f" {cer_test_str:>9} {str(ref_test):>9}")
    print("=" * 90)


def save_csv(combined: Dict, split_names: List[str],
             concept_data: Dict, output_path: str) -> None:
    """
    Écrit un CSV avec une ligne par concept : train_count, quartile, puis pour chaque
    split CER_raw, total_ref et la décomposition del / sub / ins.

    La décomposition est exportée explicitement pour deux raisons :
      1. Elle permet de recomposer le CER global depuis le CSV seul :
         (sum(del) + sum(sub) + sum(ins)) / sum(total_ref).
      2. Un concept avec total_ref == 0 a CER_raw = None mais peut avoir ins > 0 :
         ses erreurs seraient invisibles si seul CER_raw était exporté.
    Elle est aussi la condition pour distinguer un concept limité par le volume de
    données (deletions dominantes) d'un concept limité par le registre ou la taxonomie
    (substitutions dominantes), et pour détecter la sur-génération après augmentation
    (insertions en hausse).
    """
    all_concepts = set()
    for s in split_names:
        all_concepts |= set(combined[s].keys())
    all_concepts |= set(concept_data.keys())

    def sort_key(c):
        vals = []
        for s in split_names:
            if c in combined[s]:
                cer  = combined[s][c]["CER_raw"]
                tref = combined[s][c]["total_ref"]
                if cer is not None and tref > 0:
                    vals.append(cer * tref)
        return max(vals) if vals else 0.0

    header = [
        "concept", "train_count", "quartile_position",
        "CER_raw_dev",  "total_ref_dev",  "del_dev",  "sub_dev",  "ins_dev",
        "CER_raw_test", "total_ref_test", "del_test", "sub_test", "ins_test",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for c in sorted(all_concepts, key=sort_key, reverse=True):
            cp     = concept_data.get(c, {})
            dev_d  = combined.get("dev",  {}).get(c, {})
            test_d = combined.get("test", {}).get(c, {})
            writer.writerow([
                c,
                cp.get("train_count", ""),
                cp.get("quartile_position", ""),
                dev_d.get("CER_raw",   ""),
                dev_d.get("total_ref", ""),
                dev_d.get("del", ""),
                dev_d.get("sub", ""),
                dev_d.get("ins", ""),
                test_d.get("CER_raw",   ""),
                test_d.get("total_ref", ""),
                test_d.get("del", ""),
                test_d.get("sub", ""),
                test_d.get("ins", ""),
            ])
    print(f"[INFO] CSV sauvegardé : {output_path}")


def save_sub_pairs(sub_pairs: Dict[str, Counter], output_path: str) -> None:
    """
    Écrit les couples (concept_ref, concept_hyp) observés en substitution, par split.

    Ces couples sont les cellules hors-diagonale de la matrice de confusion. Ils ne la
    remplissent pas entièrement : un concept manqué produit une deletion (aucun concept
    d'hypothèse en face) et un concept halluciné produit une insertion (aucun concept de
    référence). La matrice complète exige donc une ligne et une colonne supplémentaires
    notées « ø », alimentées respectivement par ins et del ; sans elles les marges de la
    matrice ne bouclent pas sur total_ref.
    """
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "concept_ref", "concept_hyp", "count"])
        for split_name, counter in sub_pairs.items():
            for (ref_c, hyp_c), n in counter.most_common():
                writer.writerow([split_name, ref_c, hyp_c, n])
    print(f"[INFO] CSV substitutions sauvegardé : {output_path}")


if __name__ == "__main__":
    args = parse_args()

    if args.format == "llama" and (args.ref_dev is None or args.ref_test is None):
        raise ValueError("--ref_dev et --ref_test sont requis pour --format llama")

    # Comptage des concepts dans le corpus d'apprentissage, en remplacement du
    # concept_profiles.csv externe. Le train_count devient ainsi solidaire du corpus
    # réellement utilisé pour entraîner le modèle évalué : passer le corpus augmenté
    # à un modèle augmenté, l'original à un modèle baseline.
    train_counts, n_phrases_train = count_train_concepts(args.train_conll)
    if n_phrases_train == 0:
        raise ValueError(f"{args.train_conll} : 0 phrase chargée — vérifier le format token|label")
    print(f"[INFO] Train : {n_phrases_train} phrases, {len(train_counts)} concepts distincts, "
          f"{sum(train_counts.values())} occurrences de concepts")

    quartiles_pos = compute_quartile_positions(train_counts)
    concept_data = {
        c: {"train_count": n, "quartile_position": quartiles_pos[c]}
        for c, n in train_counts.items()
    }

    combined  = {}
    sub_pairs = {}

    splits = {
        "dev":  (args.input_dev,  args.ref_dev),
        "test": (args.input_test, args.ref_test),
    }

    for split_name, (pred_path, ref_path) in splits.items():
        print(f"[INFO] Chargement {split_name} : {pred_path}")
        if args.format == "cam":
            ref_sents, hyp_sents = load_conll_ref_pred(pred_path)
        elif args.format == "cam_baseline":
            ref_sents, hyp_sents = load_conll_3col(pred_path)
        else:  # llama
            ref_sents = load_conll_single(ref_path)
            hyp_sents = load_conll_single(pred_path)

        # Garde-fou 1 — un fichier vide n'est jamais une situation normale. Le cas le
        # plus fréquent est load_conll_3col appliqué à un fichier séparé par des espaces :
        # len(parts) >= 3 est toujours faux, aucune ligne n'est retenue, et le script
        # produirait un CSV vide sans lever la moindre exception.
        if len(ref_sents) == 0:
            raise ValueError(f"{split_name} : 0 phrase chargée depuis {pred_path} — vérifier --format")

        # Garde-fou 2 — en format llama, ref et hyp proviennent de deux fichiers distincts
        # appariés par position. zip() tronquerait sur la plus courte sans avertir : une
        # seule phrase manquante côté hypothèse (phrase vide, ou phrase dont toutes les
        # lignes sont malformées et donc écartée par load_conll_single) décale
        # l'appariement de toutes les phrases suivantes. Le CER par concept deviendrait
        # faux tout en restant numériquement plausible.
        if len(ref_sents) != len(hyp_sents):
            raise ValueError(
                f"{split_name} : désalignement — {len(ref_sents)} phrases en référence "
                f"vs {len(hyp_sents)} phrases en hypothèse"
            )

        print(f"[INFO] {len(ref_sents)} phrases chargées")
        combined[split_name], sub_pairs[split_name] = error_profiling(ref_sents, hyp_sents)

        # Test de réconciliation : le CER recomposé depuis la décomposition par concept
        # doit reproduire le CER de cer.py / cer.cpp sur les mêmes fichiers.
        check_global_cer(combined[split_name], split_name)

    # Garde-fou 3 — un concept observé en dev/test mais absent du corpus d'apprentissage
    # est un concept UNSEEN au sens strict. Il ressortirait avec train_count vide, et
    # toute analyse ultérieure (Spearman CER vs train_count) l'écarterait silencieusement
    # ou le traiterait en NaN.
    vus = set()
    for s in ["dev", "test"]:
        vus |= set(combined[s].keys())
    manquants = vus - set(concept_data.keys())
    if manquants:
        print(f"[WARN] {len(manquants)} concepts absents du corpus d'apprentissage "
              f"(UNSEEN) : {sorted(manquants)}")

    print_summary(combined, ["dev", "test"], concept_data)
    save_csv(combined, ["dev", "test"], concept_data, args.output_csv)
    save_sub_pairs(sub_pairs, args.output_csv.replace(".csv", "_sub_pairs.csv"))