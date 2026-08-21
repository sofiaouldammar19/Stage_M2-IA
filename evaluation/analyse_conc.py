#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fusion des profils d'erreur par concept (CamemBERT) : baseline + corpus augmentés 2k/5k/10k.

Produit un csv unique, une ligne par concept, contenant les train_count et CER de
chaque condition, les variations d'occurrences (absolues et relatives) et les
variations de CER sur dev et test, prêtes pour l'analyse de corrélation.
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd

TAILLES = ["2k", "5k", "10k"]
SPLITS = ["dev", "test"]
CONDITIONS = ["baseline"] + TAILLES

COLONNES_COMMUNES = [
    "concept", "train_count", "quartile_position",
    "CER_raw_dev", "total_ref_dev", "CER_raw_test", "total_ref_test",
]

# Concepts absents ou quasi absents du corpus d'apprentissage d'origine
# (train_count baseline de 0 ou 1), visés en priorité par l'augmentation.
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

# Concepts rares ou ambigus identifiés par le profilage d'erreurs, également
# visés par l'augmentation. La liste ne découle pas d'un seuil sur train_count :
# elle est issue de l'analyse des erreurs du modèle baseline.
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


def normaliser_quartile(valeur):
    """
    Harmonise le format des quartiles.

    Les fichiers 5k et 10k stockent 'Q1'..'Q4', la baseline et le 2k stockent 1..4.
    Sans harmonisation, une colonne fusionnée mélangerait chaînes et entiers et
    tout filtrage ultérieur serait faux. On retient le format numérique.
    """
    if pd.isna(valeur):
        return np.nan
    texte = str(valeur).strip()
    if texte.upper().startswith("Q"):
        texte = texte[1:]
    try:
        return int(float(texte))
    except ValueError:
        return np.nan


def verifier_invariant_dsi(chemin_2k):
    """
    Vérifie CER_raw == (del + sub + ins) / total_ref sur le fichier 2k.

    C'est le seul fichier portant la décomposition D/S/I, donc le seul où
    l'invariant du CER est vérifiable. Une violation signale une cellule
    corrompue : le CER stocké et les compteurs ne racontent pas la même histoire,
    et il faut trancher lequel des deux est faux avant d'utiliser le fichier.
    """
    df = pd.read_csv(chemin_2k)
    anomalies = []
    for split in SPLITS:
        requises = [f"CER_raw_{split}", f"total_ref_{split}",
                    f"del_{split}", f"sub_{split}", f"ins_{split}"]
        if not all(colonne in df.columns for colonne in requises):
            print(f"[info] pas de décomposition d/s/i pour {split} dans {chemin_2k}, "
                  f"invariant non vérifiable")
            continue
        for _, ligne in df.iterrows():
            n_ref = ligne[f"total_ref_{split}"]
            cer = ligne[f"CER_raw_{split}"]
            if pd.isna(n_ref) or pd.isna(cer) or n_ref == 0:
                continue
            somme = ligne[f"del_{split}"] + ligne[f"sub_{split}"] + ligne[f"ins_{split}"]
            attendu = somme / n_ref
            # tolérance large : le CER est stocké arrondi à 4 décimales
            if abs(attendu - cer) > 1e-3:
                anomalies.append(
                    f"{ligne['concept']} / {split} : cer stocké {cer}, "
                    f"recalculé {attendu:.4f} (d+s+i = {somme:.0f}, n_ref = {n_ref:.0f})"
                )
    return anomalies


def charger_profil(chemin, condition):
    """
    Charge un fichier error_profiles_*.csv, le restreint aux colonnes communes
    aux quatre conditions, et suffixe ses colonnes par le nom de la condition.

    On ignore volontairement les colonnes del/sub/ins du fichier 2k : elles
    n'existent dans aucun des trois autres fichiers, donc aucune comparaison
    entre conditions n'est possible sur elles.
    """
    if not os.path.isfile(chemin):
        sys.exit(f"[erreur] fichier introuvable : {chemin}")

    df = pd.read_csv(chemin)

    manquantes = [c for c in COLONNES_COMMUNES if c not in df.columns]
    if manquantes:
        sys.exit(f"[erreur] colonnes manquantes dans {chemin} : {manquantes}")

    df = df[COLONNES_COMMUNES].copy()

    # un concept en doublon ferait exploser la jointure en produit cartésien
    doublons = df.loc[df["concept"].duplicated(), "concept"].tolist()
    if doublons:
        sys.exit(f"[erreur] concepts en doublon dans {chemin} : {doublons}")

    df["quartile_position"] = df["quartile_position"].map(normaliser_quartile)

    renommage = {c: f"{c}_{condition}" for c in COLONNES_COMMUNES if c != "concept"}
    print(f"[info] {condition} : {len(df)} concepts chargés depuis {os.path.basename(chemin)}")
    return df.rename(columns=renommage)


def corriger_train_count_absent(df):
    """
    Remplace les train_count manquants par 0.

    Un train_count vide ne veut pas dire « valeur inconnue » mais « concept jamais
    présent dans le corpus d'apprentissage » : le script de comptage amont n'émet
    pas de ligne pour un concept absent. Laisser le NaN propage l'absence à tous
    les deltas et fait disparaître de l'analyse les concepts UNSEEN, c'est-à-dire
    précisément la cible de la stratégie d'augmentation.
    """
    for condition in CONDITIONS:
        colonne = f"train_count_{condition}"
        concepts = df.loc[df[colonne].isna(), "concept"].tolist()
        if concepts:
            print(f"[info] train_count absent -> 0 dans {condition} : {concepts}")
        df[colonne] = df[colonne].fillna(0).astype(int)
    return df


def verifier_total_ref(df):
    """
    Contrôle que total_ref est identique dans les quatre conditions.

    Les corpus dev et test ne changent pas entre conditions : seul le corpus
    d'apprentissage varie. Le nombre d'occurrences d'un concept dans la référence
    d'évaluation doit donc être strictement constant. Une divergence signifierait
    que les fichiers ne portent pas sur le même corpus d'évaluation, et aucune
    comparaison de CER ne serait légitime.

    NaN et 0 sont traités comme équivalents : les deux signifient « aucune
    occurrence dans la référence », le NaN venant simplement d'une version du
    script amont qui n'émettait pas de ligne dans ce cas.
    """
    for split in SPLITS:
        colonnes = [f"total_ref_{split}_{c}" for c in CONDITIONS]
        valeurs = df[colonnes].fillna(0)
        ecart = valeurs.max(axis=1) - valeurs.min(axis=1)
        divergents = df.loc[ecart > 0, "concept"].tolist()
        if divergents:
            print(f"[alerte] total_ref_{split} diverge entre conditions : {divergents}")
        else:
            print(f"[ok] total_ref_{split} constant sur les 4 conditions")


def verifier_monotonie(df):
    """
    Contrôle que train_count ne décroît pas de baseline vers 2k, 5k puis 10k.

    L'augmentation ne fait qu'ajouter des phrases au corpus d'apprentissage : le
    nombre d'occurrences d'un concept ne peut donc que croître ou stagner. Une
    décroissance signalerait qu'un fichier source a été apparié à la mauvaise
    condition.
    """
    for precedent, suivant in zip(CONDITIONS[:-1], CONDITIONS[1:]):
        masque = df[f"train_count_{suivant}"] < df[f"train_count_{precedent}"]
        if masque.any():
            print(f"[alerte] train_count décroît de {precedent} vers {suivant} : "
                  f"{df.loc[masque, 'concept'].tolist()}")
        else:
            print(f"[ok] train_count croissant de {precedent} vers {suivant}")


def calculer_deltas(df):
    """
    Calcule les variations d'occurrences et de CER par rapport à la baseline.

    Convention de signe, identique pour les deux familles : augmenté moins
    baseline. Un delta_CER positif signifie donc plus d'erreurs qu'en baseline,
    c'est-à-dire une dégradation.

    Le delta relatif divise par (train_count_baseline + 1). Le delta absolu seul
    confond « combien d'occurrences ont été ajoutées » et « à quel point le
    concept était déjà fréquent » : +200 occurrences sur un concept qui en avait
    3000 est du bruit, +200 sur un concept qui en avait 2 change sa nature. Comme
    les concepts ciblés sont par construction les plus rares, ce confondant est
    corrélé au groupe. Le +1 permet de traiter les concepts UNSEEN, dont le
    train_count baseline vaut 0.
    """
    for taille in TAILLES:
        df[f"delta_train_count_{taille}"] = (
            df[f"train_count_{taille}"] - df["train_count_baseline"]
        )
        df[f"delta_train_count_rel_{taille}"] = (
            df[f"delta_train_count_{taille}"] / (df["train_count_baseline"] + 1)
        )
        for split in SPLITS:
            df[f"delta_CER_{split}_{taille}"] = (
                df[f"CER_raw_{split}_{taille}"] - df[f"CER_raw_{split}_baseline"]
            )
    return df


def ajouter_categories(df, unseen, to_review):
    """
    Ajoute les colonnes categorie et groupe_regression.

    categorie distingue les trois familles de concepts pour l'affichage,
    groupe_regression regroupe les deux familles ciblées pour le calcul des
    corrélations, qui a besoin d'au moins deux observations par groupe.
    """
    chevauchement = unseen & to_review
    if chevauchement:
        print(f"[alerte] concepts présents dans unseen et to_review : {sorted(chevauchement)}")

    presents = set(df["concept"])
    orphelins = (unseen | to_review) - presents
    if orphelins:
        print(f"[alerte] concepts listés mais absents des profils : {sorted(orphelins)}")

    def categoriser(concept):
        if concept in unseen:
            return "absent"
        if concept in to_review:
            return "à revoir"
        return "reste"

    df["categorie"] = df["concept"].map(categoriser)
    df["groupe_regression"] = np.where(df["categorie"] == "reste", "non ciblé", "ciblé")

    repartition = df["categorie"].value_counts().to_dict()
    print(f"[info] répartition des catégories : {repartition}")
    return df


def ordonner_colonnes(df):
    """Range les colonnes par famille pour rendre le csv lisible à l'œil."""
    ordre = ["concept", "categorie", "groupe_regression"]
    ordre += [f"train_count_{c}" for c in CONDITIONS]
    ordre += [f"delta_train_count_{t}" for t in TAILLES]
    ordre += [f"delta_train_count_rel_{t}" for t in TAILLES]
    ordre += [f"quartile_position_{c}" for c in CONDITIONS]
    for split in SPLITS:
        # une seule colonne total_ref par split : la valeur est invariante entre
        # conditions, la dupliquer quatre fois n'apporterait rien
        ordre += [f"total_ref_{split}_baseline"]
        ordre += [f"CER_raw_{split}_{c}" for c in CONDITIONS]
        ordre += [f"delta_CER_{split}_{t}" for t in TAILLES]
    return df[ordre]


def main():
    parser = argparse.ArgumentParser(
        description="Fusionne les profils d'erreur par concept des 4 conditions."
    )
    parser.add_argument("--baseline", required=True, help="error_profiles_CameMedia.csv")
    parser.add_argument("--csv_2k", required=True, help="error_profiles_CamMedLl70b2k.csv")
    parser.add_argument("--csv_5k", required=True, help="error_profiles_CamMedLl705k.csv")
    parser.add_argument("--csv_10k", required=True, help="error_profiles_CamMedLl7010k.csv")
    parser.add_argument("--sortie", required=True, help="chemin du csv fusionné à écrire")
    args = parser.parse_args()

    print("=== vérification de l'invariant d/s/i sur le fichier 2k ===")
    anomalies = verifier_invariant_dsi(args.csv_2k)
    if anomalies:
        for anomalie in anomalies:
            print(f"[alerte] {anomalie}")
    else:
        print("[ok] invariant cer = (d+s+i)/n_ref vérifié sur toutes les lignes")

    print("\n=== chargement ===")
    chemins = {
        "baseline": args.baseline,
        "2k": args.csv_2k,
        "5k": args.csv_5k,
        "10k": args.csv_10k,
    }
    profils = {c: charger_profil(chemins[c], c) for c in CONDITIONS}

    # jointure externe : un concept présent dans une seule condition est conservé
    # avec des NaN ailleurs, plutôt que supprimé silencieusement
    df = profils["baseline"]
    for condition in TAILLES:
        df = df.merge(profils[condition], on="concept", how="outer")
    print(f"[info] {len(df)} concepts après jointure externe")

    print("\n=== contrôles d'intégrité ===")
    df = corriger_train_count_absent(df)
    verifier_total_ref(df)
    verifier_monotonie(df)

    print("\n=== calculs ===")
    df = calculer_deltas(df)
    df = ajouter_categories(df, UNSEEN, TO_REVIEW)
    df = ordonner_colonnes(df)
    df = df.sort_values(["groupe_regression", "categorie", "concept"])

    df.to_csv(args.sortie, index=False)
    print(f"\n[ok] csv fusionné écrit : {args.sortie}")

    print("\n=== effectifs exploitables pour la corrélation ===")
    for split in SPLITS:
        for taille in TAILLES:
            sous_df = df.dropna(subset=[f"delta_CER_{split}_{taille}"])
            effectifs = sous_df["groupe_regression"].value_counts().to_dict()
            print(f"{split} / {taille} : {effectifs}")


if __name__ == "__main__":
    main()