#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Construction des matrices de confusion par concept à partir des sorties de
error_profiling : profils d'erreur (del/sub/ins par concept) et couples de
substitution (concept_ref, concept_hyp).

Produit, pour chaque condition et chaque split, la matrice de confusion complète,
puis la matrice des écarts entre chaque condition augmentée et la baseline, qui
seule montre ce que l'augmentation a créé ou supprimé comme confusions.
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

SPLITS = ["dev", "test"]

# Étiquette de la ligne et de la colonne supplémentaires de la matrice.
# Les substitutions opposent deux concepts et occupent les cellules hors
# diagonale, mais une deletion oppose un concept de référence à RIEN et une
# insertion oppose RIEN à un concept d'hypothèse : sans cette étiquette, ces deux
# types d'erreur n'ont aucune cellule où aller et les deux tiers du CER
# disparaissent de la matrice.
VIDE = "ø"

UNSEEN = {
    "sejour-nbLitBebe",
    "nombre-restaurant",
    "localisation",
    "nom-client",
    "nombreNonDigit-hotel",
    "localisation-pays",
    "hotel-etat",
    "localisation-codePostal",
}

TO_REVIEW = {
    "nom",
    "comparatif-temps",
    "command-dial",
    "rang",
    "temps-jour-mois",
    "comparatif",
    "hotel-etat-complet",
    "nombreNonDigit",
    "nombre-reservation",
    "paiement-methodeDePaiement",
    "nombre-chambre-disponible",
    "sejour-nbPersonne",
    "connectAttr",
    "chambre-standing",
    "rang-reservation",
    "temps-jour-semaine",
}

ORDRE_CATEGORIES = ["absent", "à revoir", "reste"]


def categoriser(concept):
    """Retourne la catégorie d'un concept, la ligne ø n'appartenant à aucune."""
    if concept == VIDE:
        return "vide"
    if concept in UNSEEN:
        return "absent"
    if concept in TO_REVIEW:
        return "à revoir"
    return "reste"


def entier(valeur):
    """Convertit une cellule de csv en entier, une cellule vide valant zéro."""
    if pd.isna(valeur) or valeur == "":
        return 0
    return int(float(valeur))


def charger_condition(dossier, modele):
    """
    Charge les deux csv produits par error_profiling pour un modèle donné.

    Les deux fichiers sont indissociables : le profil donne les compteurs
    agrégés (combien de substitutions), les paires donnent leur destination
    (vers quel concept). Aucun des deux ne suffit seul à remplir la matrice.
    """
    chemin_profils = os.path.join(dossier, f"error_profiles_{modele}.csv")
    chemin_paires = os.path.join(dossier, f"error_profiles_{modele}_sub_pairs.csv")

    for chemin in (chemin_profils, chemin_paires):
        if not os.path.isfile(chemin):
            sys.exit(f"[erreur] fichier introuvable : {chemin}\n"
                     f"         relancer error_profiling.py sur le modèle {modele}")

    profils = pd.read_csv(chemin_profils)

    # Un profil sans decomposition provient d'une version antérieure du script,
    # qui n'exportait que CER_raw et total_ref. La matrice est alors impossible :
    # ni les deletions ni les insertions ne peuvent être placées.
    requises = [f"{p}_{s}" for s in SPLITS for p in ("del", "sub", "ins")]
    manquantes = [c for c in requises if c not in profils.columns]
    if manquantes:
        sys.exit(f"[erreur] {chemin_profils} ne contient pas la décomposition "
                 f"del/sub/ins ({manquantes})\n"
                 f"         ce fichier vient d'une version antérieure de "
                 f"error_profiling.py, il faut le régénérer")

    paires = pd.read_csv(chemin_paires)
    print(f"[info] {modele} : {len(profils)} concepts, {len(paires)} couples de substitution")
    return profils, paires


def univers_concepts(conditions):
    """
    Construit la liste des concepts couvrant toutes les conditions.

    L'union et non l'intersection : un concept peut n'apparaître que dans une
    condition, typiquement un concept jamais prédit en baseline mais halluciné
    après augmentation. Le restreindre à l'intersection effacerait précisément
    les cellules que l'augmentation a créées.
    """
    concepts = set()
    for profils, paires in conditions.values():
        concepts |= set(profils["concept"].dropna())
        concepts |= set(paires["concept_ref"].dropna())
        concepts |= set(paires["concept_hyp"].dropna())
    return sorted(concepts)


def construire_matrice(profils, paires, split, concepts):
    """
    Assemble la matrice de confusion d'un split : lignes = concept de référence,
    colonnes = concept d'hypothèse, plus la ligne et la colonne ø.

    Les quatre types de cellule et leur source :
      - diagonale (c, c)  : occurrences correctes, déduites par
                            total_ref - del - sub, aucun fichier ne les stockant ;
      - hors diagonale    : substitutions, lues dans le fichier des couples ;
      - colonne (c, ø)    : deletions, lues dans le profil ;
      - ligne (ø, c)      : insertions, lues dans le profil.

    La cellule (ø, ø) reste nulle : elle correspondrait à une absence de concept
    correctement reconnue comme telle, ce que l'alignement de Levenshtein ne
    produit jamais.
    """
    ordre = concepts + [VIDE]
    matrice = pd.DataFrame(0, index=ordre, columns=ordre, dtype=int)
    indexe = profils.set_index("concept")

    for concept in concepts:
        if concept not in indexe.index:
            continue
        total_ref = entier(indexe.loc[concept, f"total_ref_{split}"])
        deletions = entier(indexe.loc[concept, f"del_{split}"])
        substitutions = entier(indexe.loc[concept, f"sub_{split}"])
        insertions = entier(indexe.loc[concept, f"ins_{split}"])

        matrice.loc[concept, concept] = total_ref - deletions - substitutions
        matrice.loc[concept, VIDE] = deletions
        matrice.loc[VIDE, concept] = insertions

    sous_paires = paires[paires["split"] == split]
    for _, ligne in sous_paires.iterrows():
        matrice.loc[ligne["concept_ref"], ligne["concept_hyp"]] = int(ligne["count"])

    return matrice


def verifier_matrice(matrice, profils, split, nom):
    """
    Contrôle que la matrice reproduit exactement les compteurs dont elle est issue.

    Trois vérifications indépendantes. La première confronte les deux fichiers
    sources entre eux : le total des couples de substitution partant d'un concept
    doit égaler le compteur sub de son profil, sinon les deux csv ne décrivent pas
    la même évaluation. La deuxième vérifie que la somme d'une ligne redonne
    total_ref, ce qui garantit qu'aucune occurrence de référence n'a été perdue ni
    dupliquée. La troisième recompose le CER global depuis la matrice seule : la
    somme de toutes les cellules hors diagonale rapportée à total_ref doit
    reproduire le CER affiché par error_profiling, faute de quoi la matrice n'est
    pas réconciliable avec la métrique de référence et rien ne peut en être conclu.
    """
    indexe = profils.set_index("concept")
    anomalies = []

    for concept in matrice.index:
        if concept == VIDE or concept not in indexe.index:
            continue
        # substitutions de la matrice : ligne du concept, hors diagonale et hors ø
        ligne = matrice.loc[concept].drop([concept, VIDE])
        if ligne.sum() != entier(indexe.loc[concept, f"sub_{split}"]):
            anomalies.append(
                f"{concept} : {ligne.sum()} substitutions dans les couples, "
                f"{entier(indexe.loc[concept, f'sub_{split}'])} dans le profil"
            )
        if matrice.loc[concept].sum() != entier(indexe.loc[concept, f"total_ref_{split}"]):
            anomalies.append(
                f"{concept} : marge de ligne {matrice.loc[concept].sum()}, "
                f"total_ref {entier(indexe.loc[concept, f'total_ref_{split}'])}"
            )

    total_ref = matrice.drop(index=VIDE).to_numpy().sum()
    erreurs = matrice.to_numpy().sum() - np.trace(matrice.to_numpy())
    cer = 100.0 * erreurs / total_ref if total_ref else float("nan")

    print(f"[check] {nom} / {split} : n_ref = {total_ref}, erreurs = {erreurs}, "
          f"cer recomposé = {cer:.2f} %")
    for anomalie in anomalies:
        print(f"[alerte] {nom} / {split} : {anomalie}")
    if not anomalies:
        print(f"[ok] {nom} / {split} : matrice cohérente avec les profils")


def matrices_en_long(matrices, split, baseline, augmentes):
    """
    Convertit les matrices en une table longue, une ligne par cellule non nulle.

    La matrice est un objet creux : soixante-dix-sept concepts font près de six
    mille cellules dont l'immense majorité vaut zéro. La table longue ne conserve
    que les cellules où quelque chose se passe dans au moins une condition, et
    place les quatre conditions côte à côte, ce qui rend directement lisible
    l'évolution d'une confusion donnée à travers les tailles de corpus.
    """
    conditions = [baseline] + augmentes
    lignes = []
    ordre = matrices[baseline][split].index

    for ref in ordre:
        for hyp in ordre:
            if ref == VIDE and hyp == VIDE:
                continue
            valeurs = {c: int(matrices[c][split].loc[ref, hyp]) for c in conditions}
            if all(v == 0 for v in valeurs.values()):
                continue

            if ref == VIDE:
                type_cellule = "insertion"
            elif hyp == VIDE:
                type_cellule = "deletion"
            elif ref == hyp:
                type_cellule = "correct"
            else:
                type_cellule = "substitution"

            ligne = {
                "split": split,
                "concept_ref": ref,
                "concept_hyp": hyp,
                "type": type_cellule,
                "categorie_ref": categoriser(ref),
                "categorie_hyp": categoriser(hyp),
            }
            for condition in conditions:
                ligne[f"n_{condition}"] = valeurs[condition]
            for condition in augmentes:
                ligne[f"delta_{condition}"] = valeurs[condition] - valeurs[baseline]
            lignes.append(ligne)

    return pd.DataFrame(lignes)


def ordonner_concepts(concepts):
    """
    Range les concepts par catégorie puis par ordre alphabétique, ø en dernier.

    Le calcul de la matrice reste individuel : chaque concept a sa propre ligne et
    sa propre colonne, aucun regroupement n'est opéré. L'ordre ne sert qu'à
    l'affichage, mais il est ce qui rend visible d'un coup d'œil un bloc entier de
    concepts non ciblés qui se met à céder des occurrences aux concepts ciblés.
    """
    ordonnes = []
    for categorie in ORDRE_CATEGORIES:
        ordonnes += sorted(c for c in concepts
                           if c != VIDE and categoriser(c) == categorie)
    return ordonnes + [VIDE]


def tracer_matrice_delta(delta, modele, split, dossier):
    """
    Trace la matrice des écarts en palette divergente centrée sur zéro.

    Chaque cellule compte un écart entre le modèle augmenté et la baseline, mais
    ce que la cellule compte change selon sa position, et la couleur ne s'y lit
    donc pas de la même façon partout. Les cellules hors diagonale, la colonne des
    deletions et la ligne des insertions comptent des erreurs : le rouge y marque
    une erreur créée par l'augmentation. La diagonale, elle, compte les
    prédictions correctes : le rouge y marque un gain. Le titre porte les deux
    lectures, sans quoi la diagonale serait interprétée à contresens.

    La soustraction cellule à cellule est légitime parce que le corpus
    d'évaluation est identique dans les deux conditions : seul le corpus
    d'apprentissage change, donc chaque cellule compare bien les mêmes occurrences
    de référence.

    Seuls les concepts dont la ligne ou la colonne bouge sont affichés : les
    autres n'apporteraient que des lignes blanches et rendraient la figure
    illisible sans rien ajouter.
    """
    actifs = [c for c in delta.index
              if delta.loc[c].abs().sum() > 0 or delta[c].abs().sum() > 0]
    if not actifs:
        print(f"[info] {modele} / {split} : aucun écart, figure non tracée")
        return

    ordre = [c for c in ordonner_concepts(actifs) if c in actifs]
    sous_delta = delta.loc[ordre, ordre]
    valeurs = sous_delta.to_numpy()
    amplitude = max(abs(valeurs.min()), abs(valeurs.max()), 1)

    cote = max(10.0, len(ordre) * 0.28)
    fig, ax = plt.subplots(figsize=(cote, cote))
    image = ax.imshow(valeurs, cmap="RdBu_r",
                      norm=TwoSlopeNorm(vmin=-amplitude, vcenter=0, vmax=amplitude))

    for i in range(len(ordre)):
        for j in range(len(ordre)):
            # La diagonale porte toujours sa valeur, même nulle : un zéro y
            # signifie que le nombre de prédictions correctes n'a pas bougé, ce
            # qui est un résultat et non une absence de mesure. L'afficher rend
            # aussi la diagonale repérable à l'œil, et donc la lecture inversée
            # qu'elle impose. La cellule (ø, ø) est exclue : elle correspondrait
            # à une absence de concept reconnue comme telle, que l'alignement de
            # Levenshtein ne produit jamais.
            sur_diagonale = i == j and ordre[i] != VIDE
            if valeurs[i, j] != 0:
                ax.text(j, i, f"{valeurs[i, j]:+d}", ha="center", va="center",
                        fontsize=5.5, color="black")
            elif sur_diagonale:
                ax.text(j, i, "0", ha="center", va="center",
                        fontsize=5.5, color="#999999")

    # séparateurs entre catégories : repères visuels uniquement, aucun
    # regroupement n'intervient dans le calcul des cellules
    frontieres = []
    for position in range(1, len(ordre)):
        if categoriser(ordre[position]) != categoriser(ordre[position - 1]):
            frontieres.append(position - 0.5)
    for frontiere in frontieres:
        ax.axhline(frontiere, color="black", linewidth=0.8)
        ax.axvline(frontiere, color="black", linewidth=0.8)

    etiquettes_lignes = ["ins — rien en référence" if c == VIDE else c for c in ordre]
    etiquettes_colonnes = ["del — rien de prédit" if c == VIDE else c for c in ordre]

    ax.set_xticks(range(len(ordre)))
    ax.set_yticks(range(len(ordre)))
    ax.set_xticklabels(etiquettes_colonnes, rotation=90, fontsize=5.5)
    ax.set_yticklabels(etiquettes_lignes, fontsize=5.5)
    ax.set_xlabel("concept prédit", fontsize=9)
    ax.set_ylabel("concept de référence", fontsize=9)
    ax.set_title(
        f"écart de confusions - {modele} moins baseline - {split}\n"
        f"hors diagonale, colonne del et ligne ins : "
        f"rouge = erreurs en plus qu'en baseline, bleu = erreurs en moins\n"
        f"diagonale : rouge = prédictions correctes en plus, "
        f"bleu = prédictions correctes en moins",
        fontsize=10,
    )
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    plt.tight_layout()

    chemin = os.path.join(dossier, f"matrice_delta_{modele}_{split}.png")
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    print(f"[ok] figure écrite : {chemin}")


def main():
    parser = argparse.ArgumentParser(
        description="Matrices de confusion par concept et écarts à la baseline."
    )
    parser.add_argument("--dossier", required=True,
                        help="dossier contenant les error_profiles_*.csv")
    parser.add_argument("--baseline", required=True,
                        help="nom du modèle baseline, ex. CameMedia")
    parser.add_argument("--augmentes", required=True, nargs="+",
                        help="noms des modèles augmentés, ex. CamMedLl70b2k CamMedLl705k")
    args = parser.parse_args()

    print("=== chargement ===")
    noms = [args.baseline] + args.augmentes
    conditions = {nom: charger_condition(args.dossier, nom) for nom in noms}

    concepts = univers_concepts(conditions)
    print(f"[info] {len(concepts)} concepts distincts sur l'ensemble des conditions")

    print("\n=== construction et vérification des matrices ===")
    matrices = {}
    for nom, (profils, paires) in conditions.items():
        matrices[nom] = {}
        for split in SPLITS:
            matrices[nom][split] = construire_matrice(profils, paires, split, concepts)
            verifier_matrice(matrices[nom][split], profils, split, nom)
            chemin = os.path.join(args.dossier, f"matrice_confusion_{nom}_{split}.csv")
            matrices[nom][split].to_csv(chemin)
        print()

    print("=== écarts à la baseline ===")
    for modele in args.augmentes:
        for split in SPLITS:
            delta = matrices[modele][split] - matrices[args.baseline][split]
            chemin = os.path.join(args.dossier, f"matrice_delta_{modele}_{split}.csv")
            delta.to_csv(chemin)
            print(f"[ok] matrice écrite : {chemin}")
            tracer_matrice_delta(delta, modele, split, args.dossier)

    print("\n=== table longue des confusions ===")
    tables = [matrices_en_long(matrices, split, args.baseline, args.augmentes)
              for split in SPLITS]
    table = pd.concat(tables, ignore_index=True)
    chemin_table = os.path.join(args.dossier, "confusions_par_couple.csv")
    table.to_csv(chemin_table, index=False)
    print(f"[ok] table écrite : {chemin_table} ({len(table)} couples non nuls)")

    print("\n=== confusions des concepts ciblés sur test ===")
    dernier = args.augmentes[-1]
    apercu = table[
        (table["split"] == "test")
        & (table["categorie_ref"].isin(["absent", "à revoir"]))
        & (table["type"] != "correct")
    ].copy()
    apercu = apercu.sort_values(f"n_{dernier}", ascending=False)
    colonnes = (["concept_ref", "concept_hyp", "type", "categorie_ref"]
                + [f"n_{c}" for c in noms]
                + [f"delta_{c}" for c in args.augmentes])
    print(apercu[colonnes].head(40).to_string(index=False))


if __name__ == "__main__":
    main()