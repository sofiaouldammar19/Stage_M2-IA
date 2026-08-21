#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyse de corrélation entre variation d'occurrences d'apprentissage et
variation de CER, par concept, sur les corpus augmentés 2k/5k/10k.

Répond à la question : l'augmentation d'occurrences se traduit-elle par une
baisse de CER de la même façon partout, ou seuls les concepts ciblés
(UNSEEN + TO_REVIEW) en profitent-ils ?

Chaque corrélation est accompagnée de son effectif, de sa p-value, d'un
intervalle de confiance bootstrap et du taux d'ex aequo de la variable
expliquée, sans lesquels un coefficient seul n'est pas interprétable.
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.stats import spearmanr, mannwhitneyu

TAILLES = ["2k", "5k", "10k"]
SPLITS = ["dev", "test"]
GROUPES = ["ciblé", "non ciblé"]

# Deux définitions concurrentes de la dose reçue par un concept.
# L'absolue est le nombre brut d'occurrences ajoutées ; la relative rapporte ce
# nombre à la fréquence d'origine du concept. Les deux sont calculées pour
# vérifier si la fréquence d'origine agit comme facteur de confusion : un
# concept fréquent reçoit beaucoup d'occurrences par simple effet de bord, sans
# avoir été visé par la stratégie d'augmentation.
DOSES = {
    "absolue": "delta_train_count_{taille}",
    "relative": "delta_train_count_rel_{taille}",
}

# Un CER calculé sur moins de 5 occurrences de référence ne peut prendre que
# quelques valeurs discrètes : sa variation reflète davantage le tirage du
# corpus d'évaluation qu'un effet de l'augmentation. La variante filtrée permet
# de vérifier si les corrélations reposent sur ces concepts à support minuscule.
FILTRES = {"complet": 0, "support_min_5": 5}

N_BOOTSTRAP = 5000
GRAINE = 42

COULEURS_CATEGORIE = {
    "absent": "#c44e52",
    "à revoir": "#dd8452",
    "reste": "#7f7f7f",
}


def taux_ex_aequo(valeurs):
    """
    Proportion d'observations partageant leur valeur avec au moins une autre.

    Spearman travaille sur les rangs : des observations de valeur identique
    reçoivent toutes le même rang moyen et cessent de porter de l'information
    sur l'ordre. Un taux élevé signifie que le coefficient est en réalité
    calculé sur une poignée de points, quelle que soit la taille annoncée de
    l'échantillon.
    """
    comptes = pd.Series(valeurs).value_counts()
    return comptes[comptes > 1].sum() / len(valeurs)


def rho_bootstrap(x, y, rng, n_tirages=N_BOOTSTRAP):
    """
    Intervalle de confiance à 95 % de rho par rééchantillonnage des paires.

    La p-value de spearmanr indique seulement si rho diffère de zéro ; elle ne
    dit rien de la précision de l'estimation. L'intervalle bootstrap la donne
    directement : rééchantillonner les paires (x, y) avec remise simule d'autres
    échantillons possibles de concepts, et la dispersion des rho obtenus mesure
    la stabilité du coefficient.

    Les tirages dégénérés (variance nulle sur x ou y) sont ignorés : rho n'y est
    pas défini. Leur proportion est retournée pour signaler les cas où
    l'intervalle repose sur trop peu de tirages valides.
    """
    n = len(x)
    if n < 3:
        return np.nan, np.nan, 0
    rhos = []
    for _ in range(n_tirages):
        indices = rng.integers(0, n, n)
        x_tire, y_tire = x[indices], y[indices]
        if np.ptp(x_tire) == 0 or np.ptp(y_tire) == 0:
            continue
        rho, _ = spearmanr(x_tire, y_tire)
        if not np.isnan(rho):
            rhos.append(rho)
    if len(rhos) < n_tirages * 0.5:
        return np.nan, np.nan, len(rhos)
    return float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5)), len(rhos)


def difference_rho_bootstrap(x_a, y_a, x_b, y_b, rng, n_tirages=N_BOOTSTRAP):
    """
    Intervalle de confiance de l'écart entre le rho d'un groupe et celui de l'autre.

    Comparer deux coefficients en les regardant côte à côte n'est pas un test :
    deux valeurs peuvent sembler éloignées sans que l'écart soit distinguable du
    hasard. Les deux groupes sont rééchantillonnés indépendamment, l'écart est
    recalculé à chaque tirage, et l'intervalle obtenu tranche directement la
    question posée : si zéro y figure, rien ne permet d'affirmer que les
    concepts ciblés réagissent différemment des autres.
    """
    if len(x_a) < 3 or len(x_b) < 3:
        return np.nan, np.nan
    ecarts = []
    for _ in range(n_tirages):
        i_a = rng.integers(0, len(x_a), len(x_a))
        i_b = rng.integers(0, len(x_b), len(x_b))
        xa, ya, xb, yb = x_a[i_a], y_a[i_a], x_b[i_b], y_b[i_b]
        if np.ptp(xa) == 0 or np.ptp(ya) == 0 or np.ptp(xb) == 0 or np.ptp(yb) == 0:
            continue
        rho_a, _ = spearmanr(xa, ya)
        rho_b, _ = spearmanr(xb, yb)
        if not (np.isnan(rho_a) or np.isnan(rho_b)):
            ecarts.append(rho_a - rho_b)
    if len(ecarts) < n_tirages * 0.5:
        return np.nan, np.nan
    return float(np.percentile(ecarts, 2.5)), float(np.percentile(ecarts, 97.5))


def extraire(df, split, taille, dose, seuil_support, groupe=None):
    """
    Extrait les paires (dose, variation de CER) exploitables pour une condition.

    Un concept est retenu si sa dose et sa variation de CER sont toutes deux
    définies. Une variation de CER manquante signifie que le concept n'apparaît
    pas dans la référence d'évaluation : aucun CER n'existe pour lui et aucun
    filtrage ne peut le récupérer.
    """
    col_x = DOSES[dose].format(taille=taille)
    col_y = f"delta_CER_{split}_{taille}"
    col_support = f"total_ref_{split}_baseline"

    sous_df = df.dropna(subset=[col_x, col_y]).copy()
    if seuil_support > 0:
        sous_df = sous_df[sous_df[col_support] >= seuil_support]
    if groupe is not None:
        sous_df = sous_df[sous_df["groupe_regression"] == groupe]
    return sous_df, col_x, col_y


def calculer_correlations(df, rng):
    """
    Calcule rho, sa p-value, son intervalle et les diagnostics associés pour
    chaque combinaison de split, taille, dose, filtre et groupe.
    """
    lignes = []
    for split in SPLITS:
        for taille in TAILLES:
            for dose in DOSES:
                for filtre, seuil in FILTRES.items():
                    for groupe in GROUPES:
                        sous_df, col_x, col_y = extraire(
                            df, split, taille, dose, seuil, groupe
                        )
                        x = sous_df[col_x].to_numpy(dtype=float)
                        y = sous_df[col_y].to_numpy(dtype=float)

                        if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
                            rho, p = np.nan, np.nan
                            ic_bas, ic_haut = np.nan, np.nan
                        else:
                            rho, p = spearmanr(x, y)
                            ic_bas, ic_haut, _ = rho_bootstrap(x, y, rng)

                        lignes.append({
                            "split": split,
                            "taille": taille,
                            "dose": dose,
                            "filtre": filtre,
                            "groupe": groupe,
                            "n": len(x),
                            "rho": rho,
                            "p": p,
                            "ic_bas": ic_bas,
                            "ic_haut": ic_haut,
                            "part_delta_cer_nul": (
                                float((y == 0).mean()) if len(y) else np.nan
                            ),
                            "taux_ex_aequo_cer": (
                                taux_ex_aequo(y) if len(y) else np.nan
                            ),
                        })
    return pd.DataFrame(lignes)


def calculer_interactions(df, rng):
    """
    Teste, pour chaque condition, si la relation dose/CER diffère entre les
    concepts ciblés et les autres.

    Deux tests complémentaires, qui ne posent pas la même question. L'écart des
    rho porte sur la relation dose/CER : les concepts ciblés répondent-ils
    différemment au volume ajouté ? Le test de Mann-Whitney porte sur la
    variation de CER elle-même : les concepts ciblés se sont-ils davantage
    améliorés que les autres, indépendamment de toute dose ? Chaque concept
    reste une observation individuelle dans les deux cas.
    """
    lignes = []
    for split in SPLITS:
        for taille in TAILLES:
            for dose in DOSES:
                for filtre, seuil in FILTRES.items():
                    donnees = {}
                    for groupe in GROUPES:
                        sous_df, col_x, col_y = extraire(
                            df, split, taille, dose, seuil, groupe
                        )
                        donnees[groupe] = (
                            sous_df[col_x].to_numpy(dtype=float),
                            sous_df[col_y].to_numpy(dtype=float),
                        )

                    x_cible, y_cible = donnees["ciblé"]
                    x_reste, y_reste = donnees["non ciblé"]

                    def rho_sur(x, y):
                        if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
                            return np.nan
                        return spearmanr(x, y)[0]

                    rho_cible = rho_sur(x_cible, y_cible)
                    rho_reste = rho_sur(x_reste, y_reste)
                    ic_bas, ic_haut = difference_rho_bootstrap(
                        x_cible, y_cible, x_reste, y_reste, rng
                    )

                    if len(y_cible) >= 1 and len(y_reste) >= 1:
                        u, p_mw = mannwhitneyu(y_cible, y_reste, alternative="two-sided")
                    else:
                        u, p_mw = np.nan, np.nan

                    lignes.append({
                        "split": split,
                        "taille": taille,
                        "dose": dose,
                        "filtre": filtre,
                        "n_cible": len(x_cible),
                        "n_reste": len(x_reste),
                        "rho_cible": rho_cible,
                        "rho_reste": rho_reste,
                        "ecart_rho": rho_cible - rho_reste,
                        "ecart_ic_bas": ic_bas,
                        "ecart_ic_haut": ic_haut,
                        "mediane_delta_cer_cible": float(np.median(y_cible)) if len(y_cible) else np.nan,
                        "mediane_delta_cer_reste": float(np.median(y_reste)) if len(y_reste) else np.nan,
                        "mannwhitney_u": u,
                        "mannwhitney_p": p_mw,
                    })
    return pd.DataFrame(lignes)


def tracer_delta_par_concept(df, split, dossier):
    """
    Variation de CER concept par concept, chaque concept nommé sur son axe.

    Un nuage de points ne peut pas identifier soixante-seize concepts : aucune
    palette ne fournit autant de couleurs distinguables. Cette figure répond à
    la question complémentaire, celle que le nuage ne peut pas traiter : quels
    concepts précisément se sont améliorés, et lesquels se sont dégradés. Le
    calcul reste individuel, la couleur ne sert qu'à situer la catégorie.

    Les trois panneaux partagent le même axe des abscisses et le même pas de
    graduation : sans cela, chaque panneau adapte son échelle à ses propres
    valeurs et une barre de même longueur ne représente plus la même variation
    d'un panneau à l'autre, ce qui rend la comparaison entre tailles de corpus
    trompeuse à l'œil.

    L'étiquette de chaque concept porte le nombre d'occurrences ajoutées par
    rapport à la baseline dans les trois corpus augmentés. Sans cette
    information, une barre longue reste ambiguë : elle ne dit pas si le concept a
    reçu dix occurrences supplémentaires ou dix mille, et donc pas si sa
    variation de CER répond à une dose massive ou à un ajout négligeable.
    """
    colonnes = [f"delta_CER_{split}_{t}" for t in TAILLES]
    sous_df = df.dropna(subset=colonnes, how="all").copy()
    sous_df = sous_df.sort_values(f"delta_CER_{split}_10k", na_position="first")

    fig, axes = plt.subplots(1, 3, figsize=(15, 16), sharey=True, sharex=True)
    positions = np.arange(len(sous_df))

    for j, taille in enumerate(TAILLES):
        ax = axes[j]
        valeurs = sous_df[f"delta_CER_{split}_{taille}"].to_numpy(dtype=float)
        couleurs = [COULEURS_CATEGORIE[c] for c in sous_df["categorie"]]
        ax.barh(positions, np.nan_to_num(valeurs), color=couleurs,
                edgecolor="black", linewidth=0.3)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.xaxis.set_major_locator(MultipleLocator(0.25))
        ax.set_title(f"corpus augmenté de {taille}", fontsize=10)
        ax.set_xlabel("variation du taux d'erreur de concept (cer)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.tick_params(axis="x", labelrotation=90)

    # Les trois panneaux partageant l'axe des ordonnées, seul le premier porte
    # les étiquettes : les trois doses y figurent donc ensemble, dans l'ordre des
    # tailles de corpus, plutôt qu'une par panneau.
    etiquettes = [
        f"{ligne['concept']}  (+{int(ligne['delta_train_count_2k'])}"
        f" / +{int(ligne['delta_train_count_5k'])}"
        f" / +{int(ligne['delta_train_count_10k'])})"
        for _, ligne in sous_df.iterrows()
    ]

    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(etiquettes, fontsize=6)
    axes[0].set_ylim(-1, len(sous_df))

    poignees = [plt.Rectangle((0, 0), 1, 1, color=COULEURS_CATEGORIE[c])
                for c in COULEURS_CATEGORIE]
    fig.legend(poignees, list(COULEURS_CATEGORIE), loc="lower center",
               ncol=3, fontsize=9)
    fig.suptitle(
        f"variation de cer par concept - {split} "
        f"(négatif = amélioration, positif = dégradation)\n"
        f"entre parenthèses : occurrences ajoutées par rapport à la baseline "
        f"dans les corpus 2k / 5k / 10k", fontsize=12
    )
    plt.tight_layout(rect=(0.0, 0.03, 1.0, 0.96))

    chemin = os.path.join(dossier, f"delta_cer_par_concept_{split}.png")
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    print(f"[ok] figure écrite : {chemin}")

def main():
    parser = argparse.ArgumentParser(
        description="Analyse de corrélation dose / cer par concept."
    )
    parser.add_argument("--csv", required=True,
                        help="error_profiles_merged_camemb_llama70b.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    dossier = os.path.dirname(args.csv)
    rng = np.random.default_rng(GRAINE)

    print("=== corrélations ===")
    resultats = calculer_correlations(df, rng)
    chemin_resultats = os.path.join(dossier, "spearman_resultats.csv")
    resultats.to_csv(chemin_resultats, index=False)
    print(f"[ok] table écrite : {chemin_resultats}")

    print("\n=== comparaison entre groupes ===")
    interactions = calculer_interactions(df, rng)
    chemin_interactions = os.path.join(dossier, "spearman_interactions.csv")
    interactions.to_csv(chemin_interactions, index=False)
    print(f"[ok] table écrite : {chemin_interactions}")

    print("\n=== figures ===")
    for split in SPLITS:
        tracer_delta_par_concept(df, split, dossier)

    print("\n=== résumé (filtre complet) ===")
    apercu = resultats[resultats["filtre"] == "complet"][
        ["split", "taille", "dose", "groupe", "n", "rho", "p",
         "ic_bas", "ic_haut", "part_delta_cer_nul"]
    ]
    print(apercu.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n=== corrélations significatives au seuil de 5 % ===")
    significatives = resultats[resultats["p"] < 0.05]
    if significatives.empty:
        print("aucune")
    else:
        print(significatives.to_string(index=False,
                                       float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()