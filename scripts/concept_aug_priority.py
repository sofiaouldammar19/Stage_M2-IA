"""
Calcule la priorité d'augmentation par concept MEDIA en croisant deux axes :
  - axe fréquence : train_count + quartile → unseen / rare / medium / frequent
  - axe difficulté : CER_raw dev + test → badly_predicted / well_predicted /
    divergent / badly_one_split / ambiguous / unevaluable
La combinaison des deux axes est résolue via une table de priorité fixe (PRIORITY_MAP)
qui assigne high / medium / low / review à chaque concept.
Produit un CSV par groupe et un affichage terminal récapitulatif.
"""

import argparse
import csv
import os


def parse_args():
    """Parse les arguments : chemins des CSV error et concept, dossier de sortie, nom du modèle, seuils CER."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_error_csv",   required=True)
    parser.add_argument("--input_concept_csv", required=True)
    parser.add_argument("--output_dir",        required=True)
    parser.add_argument("--model_name",        required=True, help="cam ou llama")
    parser.add_argument("--cer_low",           type=float, default=0.3,
                        help="CER < cer_low sur dev ET test → bien prédit")
    parser.add_argument("--cer_high",          type=float, default=0.5,
                        help="CER >= cer_high sur dev ET test → mal prédit")
    return parser.parse_args()


OUTPUT_COLS = [
    "concept",
    "train_count_train",
    "quartile_position_train",
    "CER_raw_dev",
    "total_ref_dev",
    "CER_raw_test",
    "total_ref_test",
    "freq_axis",
    "diff_axis",
    "augmentation_priority",
]


def load_csv(path):
    """Charge un CSV et retourne les lignes et les noms de colonnes."""
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    return rows, fieldnames


def merge_csvs(error_path, concept_path):
    """
    Jointure externe sur 'concept'.
    Renommage : train_count → train_count_train
                quartile_position → quartile_position_train
    """
    error_rows,   error_fields   = load_csv(error_path)
    concept_rows, concept_fields = load_csv(concept_path)

    assert error_fields   is not None, f"Aucun header dans {error_path}"
    assert concept_fields is not None, f"Aucun header dans {concept_path}"

    RENAME = {
        "train_count":       "train_count_train",
        "quartile_position": "quartile_position_train",
    }

    error_index   = {r["concept"]: r for r in error_rows}
    concept_index = {r["concept"]: r for r in concept_rows}

    merged = []
    for c in set(error_index) | set(concept_index):
        row = {"concept": c}
        for f in error_fields:
            if f != "concept":
                row[f] = error_index.get(c, {}).get(f, "")
        for f in concept_fields:
            if f == "concept":
                continue
            row[RENAME.get(f, f)] = concept_index.get(c, {}).get(f, "")
        merged.append(row)

    return merged


def safe_float(val):
    """Convertit une valeur en float, retourne None si impossible."""
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def safe_int(val):
    """Convertit une valeur en int via float intermédiaire, retourne None si impossible."""
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return None


# ── Axe fréquence ─────────────────────────────────────────────────────────────
# Sur 76 concepts MEDIA : Q1+Q2 → rare, Q3 → medium, Q4 → frequent
def classify_frequency(train_count, quartile):
    """Classifie un concept sur l'axe fréquence selon son train_count et son quartile."""
    if train_count is None or train_count == 0:
        return "unseen"
    if quartile is None:
        return "undefined_freq"
    if quartile <= 2:
        return "rare"
    if quartile == 3:
        return "medium"
    return "frequent"


# ── Axe difficulté — seuils fixes ─────────────────────────────────────────────
def classify_difficulty(cer_dev, cer_test, cer_low, cer_high):
    """
    unevaluable uniquement si absent des deux splits (cer_dev ET cer_test None).
    Si un seul split a un CER, on l'utilise pour les deux — le total_ref
    n'est plus un critère d'exclusion, on utilise le CER tel quel.

    Seuils :
      badly_predicted  : CER >= cer_high sur les deux splits
      well_predicted   : CER <  cer_low  sur les deux splits
      divergent        : bien prédit sur un split, mal sur l'autre
      badly_one_split  : CER >= cer_high sur un seul split, l'autre ambigu
      ambiguous        : tout le reste
    """
    if cer_dev is None and cer_test is None:
        return "unevaluable"

    # Un seul split disponible → on réplique le CER disponible
    if cer_dev  is None: cer_dev  = cer_test
    if cer_test is None: cer_test = cer_dev

    hard_dev  = cer_dev  >= cer_high
    hard_test = cer_test >= cer_high
    easy_dev  = cer_dev  <  cer_low
    easy_test = cer_test <  cer_low

    if hard_dev and hard_test:
        return "badly_predicted"
    if easy_dev and easy_test:
        return "well_predicted"
    if (easy_dev and hard_test) or (hard_dev and easy_test):
        return "divergent"
    if hard_dev != hard_test:
        return "badly_one_split"
    return "ambiguous"


# ── Priorité d'augmentation ───────────────────────────────────────────────────
PRIORITY_MAP = {
    ("badly_predicted",  "rare"):           "high",
    ("badly_predicted",  "medium"):         "high",
    ("badly_predicted",  "frequent"):       "high",
    ("badly_predicted",  "undefined_freq"): "high",
    ("divergent",        "rare"):           "high",
    ("divergent",        "medium"):         "high",
    ("divergent",        "frequent"):       "medium",
    ("divergent",        "undefined_freq"): "high",
    ("badly_one_split",  "rare"):           "high",
    ("badly_one_split",  "medium"):         "high",
    ("badly_one_split",  "frequent"):       "medium",
    ("badly_one_split",  "undefined_freq"): "high",
    ("ambiguous",        "rare"):           "medium",
    ("ambiguous",        "medium"):         "medium",
    ("ambiguous",        "frequent"):       "low",
    ("ambiguous",        "undefined_freq"): "medium",
    ("well_predicted",   "rare"):           "medium",
    ("well_predicted",   "medium"):         "medium",
    ("well_predicted",   "frequent"):       "low",
    ("well_predicted",   "undefined_freq"): "medium",
    ("unevaluable",      "rare"):           "review",
    ("unevaluable",      "medium"):         "review",
    ("unevaluable",      "frequent"):       "review",
    ("unevaluable",      "undefined_freq"): "review",
}

def compute_priority(diff, freq):
    """Retourne la priorité d'augmentation depuis PRIORITY_MAP, 'review' si combinaison inconnue."""
    return PRIORITY_MAP.get((diff, freq), "review")


# ── Affichage ─────────────────────────────────────────────────────────────────
def print_table(title, rows):
    """Affiche un groupe de concepts en tableau terminal aligné, trié alphabétiquement."""
    if not rows:
        return
    print(f"\n{'═' * 130}")
    print(f"  {title}  ({len(rows)} concepts)")
    print(f"{'═' * 130}")
    col_w = {c: max(len(c), 12) for c in OUTPUT_COLS}
    print("  ".join(f"{c:<{col_w[c]}}" for c in OUTPUT_COLS))
    print("─" * sum(col_w[c] + 2 for c in OUTPUT_COLS))
    for row in sorted(rows, key=lambda r: r.get("concept", "")):
        print("  ".join(f"{str(row.get(c, '')):<{col_w[c]}}" for c in OUTPUT_COLS))


# ── Sauvegarde ────────────────────────────────────────────────────────────────
def save_group(path, rows):
    """Écrit un groupe de concepts dans un CSV avec les colonnes OUTPUT_COLS."""
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[INFO] Sauvegardé → {path}  ({len(rows)} concepts)")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    rows = merge_csvs(args.input_error_csv, args.input_concept_csv)
    os.makedirs(args.output_dir, exist_ok=True)
    m = args.model_name

    print(f"[INFO] Seuils — CER_low={args.cer_low}  CER_high={args.cer_high}")
    print(f"[INFO] Fréquence — 76 concepts : Q1+Q2=rare  Q3=medium  Q4=frequent")
    print(f"[INFO] unevaluable = absent de dev ET test uniquement")

    groups = {
        "unseen":                      [],  # absent du train → high inconditionnelle
        "badly_predicted_rare":        [],  # CER >= 0.5 sur les deux, rare
        "badly_predicted_medium":      [],  # CER >= 0.5 sur les deux, medium
        "badly_predicted_frequent":    [],  # CER >= 0.5 sur les deux, frequent
        "divergent_rare":              [],  # bien sur un split, mal sur l'autre, rare
        "divergent_medium":            [],  # bien sur un split, mal sur l'autre, medium
        "divergent_frequent":          [],  # bien sur un split, mal sur l'autre, frequent
        "badly_one_split_rare":        [],  # CER >= 0.5 sur un seul split, rare
        "badly_one_split_medium":      [],  # CER >= 0.5 sur un seul split, medium
        "badly_one_split_frequent":    [],  # CER >= 0.5 sur un seul split, frequent
        "well_predicted_rare":         [],  # CER < 0.3 sur les deux, rare
        "well_predicted_medium":       [],  # CER < 0.3 sur les deux, medium
        "well_predicted_frequent":     [],  # CER < 0.3 sur les deux, frequent
        "ambiguous_rare":              [],  # zone 0.3–0.5, rare
        "ambiguous_medium":            [],  # zone 0.3–0.5, medium
        "ambiguous_frequent":          [],  # zone 0.3–0.5, frequent
        "unevaluable":                 [],  # absent de dev ET test (total_ref==0 partout)
    }

    for row in rows:
        train_count    = safe_float(row.get("train_count_train"))
        quartile       = safe_float(row.get("quartile_position_train"))
        cer_dev        = safe_float(row.get("CER_raw_dev"))
        total_ref_dev  = safe_int(row.get("total_ref_dev"))
        cer_test       = safe_float(row.get("CER_raw_test"))
        total_ref_test = safe_int(row.get("total_ref_test"))

        freq = classify_frequency(train_count, quartile)

        # ── Cas 1 : absent du train ───────────────────────────────────────────
        if freq == "unseen":
            row["freq_axis"]             = "unseen"
            row["diff_axis"]             = "unevaluable"
            row["augmentation_priority"] = "high"
            groups["unseen"].append(row)
            continue

        # ── Cas 2 : absent de tout split d'évaluation ────────────────────────
        # total_ref == 0 sur dev ET test → pas de CER calculable du tout
        absent_eval = (
            (total_ref_dev  is None or total_ref_dev  == 0) and
            (total_ref_test is None or total_ref_test == 0)
        )
        if absent_eval:
            row["freq_axis"]             = freq
            row["diff_axis"]             = "unevaluable"
            row["augmentation_priority"] = "review"
            groups["unevaluable"].append(row)
            continue

        # ── Cas 3 : concept évaluable (au moins un split a un CER) ───────────
        diff = classify_difficulty(
            cer_dev, cer_test,
            cer_low=args.cer_low,
            cer_high=args.cer_high,
        )
        prio = compute_priority(diff, freq)

        row["freq_axis"]             = freq
        row["diff_axis"]             = diff
        row["augmentation_priority"] = prio

        # Suffix fréquence exact : rare / medium / frequent séparés
        if freq == "frequent":
            fsuffix = "frequent"
        elif freq == "medium":
            fsuffix = "medium"
        else:
            fsuffix = "rare"  # rare + undefined_freq

        key = f"{diff}_{fsuffix}"
        if key in groups:
            groups[key].append(row)
        else:
            # diff == "unevaluable" → concept sans CER sur aucun split
            groups["unevaluable"].append(row)

    total = sum(len(v) for v in groups.values())
    assert total == len(rows), \
        f"[ERREUR] {len(rows) - total} concepts non classifiés"

    for name, grp in groups.items():
        print_table(name.upper(), grp)

    base = args.output_dir.rstrip("/") + "/"
    for name, grp in groups.items():
        save_group(f"{base}{name}_{m}.csv", grp)

    print(f"\n[RÉSUMÉ] {len(rows)} concepts total")
    for name, grp in groups.items():
        print(f"  {name:<35} : {len(grp)}")
    print(f"\n[SEUILS] CER_low={args.cer_low}  CER_high={args.cer_high}")
    print(f"[EXHAUSTIVITÉ] {total}/{len(rows)} concepts classifiés")