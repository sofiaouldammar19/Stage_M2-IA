"""
Variation de CER par concept pour une famille de modèle et un split donnés.

Trace, en un seul panneau, la variation de CER par concept entre la baseline
(modèle original) et le modèle augmenté (entraîné sur corpus augmenté).
Négatif = amélioration, positif = dégradation. Les concepts sont triés par
variation croissante ; la couleur situe la catégorie (absent / à revoir / reste)
et l'étiquette porte le nombre d'occurrences ajoutées dans le corpus augmenté.

Un seul CSV, un seul split par appel : appeler le script séparément pour
camembert et camembertav2, sur dev et sur test.
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

COULEURS_CATEGORIE = {
    "absent": "#c44e52",
    "à revoir": "#dd8452",
    "reste": "#7f7f7f",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Graphe delta CER par concept, une famille et un split."
    )
    parser.add_argument("--csv", required=True,
                        help="CSV mergé d'une famille (baseline vs augmenté)")
    parser.add_argument("--famille", required=True,
                        help="nom affiché en titre, ex. 'camembert' ou 'camembertav2'")
    parser.add_argument("--split", default="test", choices=["dev", "test"],
                        help="split à tracer (défaut : test)")
    parser.add_argument("--sortie", required=True,
                        help="chemin du PNG de sortie")
    return parser.parse_args()


def main():
    args = parse_args()
    split = args.split
    col_cer = f"delta_CER_{split}_aug"

    df = pd.read_csv(args.csv)

    # On ne garde que les concepts dont la variation de CER est définie sur ce
    # split : un delta CER manquant signifie que le concept n'apparaît pas dans
    # la référence d'évaluation, il n'a donc rien à tracer.
    df = df.dropna(subset=[col_cer]).copy()
    df = df.sort_values(col_cer, na_position="first")

    positions = np.arange(len(df))
    valeurs = df[col_cer].to_numpy(dtype=float)
    couleurs = [COULEURS_CATEGORIE.get(c, "#7f7f7f") for c in df["categorie"]]

    fig, ax = plt.subplots(figsize=(8, 16))

    ax.barh(positions, valeurs, color=couleurs,
            edgecolor="black", linewidth=0.3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.set_xlabel("variation du taux d'erreur de concept (cer)", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.tick_params(axis="x", labelrotation=90)

    # Étiquette de chaque concept avec le nombre d'occurrences ajoutées dans le
    # corpus augmenté : une barre longue reste ambiguë sans savoir si le concept
    # a reçu dix occurrences ou dix mille.
    etiquettes = [
        f"{ligne['concept']}  (+{int(ligne['delta_train_count_aug'])})"
        if pd.notna(ligne["delta_train_count_aug"]) else ligne["concept"]
        for _, ligne in df.iterrows()
    ]
    ax.set_yticks(positions)
    ax.set_yticklabels(etiquettes, fontsize=6)
    ax.set_ylim(-1, len(df))

    poignees = [plt.Rectangle((0, 0), 1, 1, color=COULEURS_CATEGORIE[c])
                for c in COULEURS_CATEGORIE]
    fig.legend(poignees, list(COULEURS_CATEGORIE), loc="lower center",
               ncol=3, fontsize=9)
    fig.suptitle(
        f"variation de cer par concept — {args.famille} — {split}\n"
        f"(négatif = amélioration, positif = dégradation ; "
        f"entre parenthèses : occurrences ajoutées)",
        fontsize=11
    )
    plt.tight_layout(rect=(0.0, 0.03, 1.0, 0.95))

    fig.savefig(args.sortie, dpi=150)
    plt.close(fig)
    print(f"[ok] figure écrite : {args.sortie}")


if __name__ == "__main__":
    main()