"""
Fusionne un profil d'erreur baseline (modèle original) avec un profil augmenté
(même modèle de base entraîné sur corpus augmenté), concept par concept, et
calcule les variations d'occurrences et de CER par concept.
"""

import argparse
import pandas as pd

UNSEEN = {
    "hotel-etat", "localisation", "localisation-codePostal", "localisation-pays",
    "nom-client", "nombre-restaurant", "nombreNonDigit-hotel", "sejour-nbLitBebe",
}
# Concepts présents mais rares/ambigus dans l'original, désignés pour révision.
TO_REVIEW = {
    "chambre-standing", "command-dial", "comparatif", "comparatif-temps",
    "connectAttr", "hotel-etat-complet", "nombre-chambre-disponible",
    "nombre-reservation", "nombreNonDigit", "nom", "paiement-methodeDePaiement",
    "rang", "rang-reservation", "sejour-nbPersonne", "temps-jour-mois",
    "temps-jour-semaine",
}


def categorie(concept):
    """absent = UNSEEN, à revoir = TO_REVIEW, reste = tout le reste."""
    if concept in UNSEEN:
        return "absent"
    if concept in TO_REVIEW:
        return "à revoir"
    return "reste"


def groupe(concept):
    """ciblé = UNSEEN ou TO_REVIEW ; non ciblé = REST."""
    return "ciblé" if concept in (UNSEEN | TO_REVIEW) else "non ciblé"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fusion baseline / augmenté du CER par concept."
    )
    parser.add_argument("--baseline", required=True,
                        help="CSV error_profiles du modèle ORIGINAL")
    parser.add_argument("--aug", required=True,
                        help="CSV error_profiles du modèle AUGMENTÉ")
    parser.add_argument("--output", required=True,
                        help="CSV mergé de sortie")
    return parser.parse_args()


def main():
    args = parse_args()

    df_base = pd.read_csv(args.baseline)
    df_aug = pd.read_csv(args.aug)

    # Côté baseline : on conserve total_ref (la référence dev/test est identique
    # pour tous les modèles, total_ref ne dépend que d'elle, donc une seule copie
    # suffit).
    base = df_base.rename(columns={
        "train_count": "train_count_baseline",
        "quartile_position": "quartile_position_baseline",
        "CER_raw_dev": "CER_raw_dev_baseline",
        "total_ref_dev": "total_ref_dev_baseline",
        "CER_raw_test": "CER_raw_test_baseline",
        "total_ref_test": "total_ref_test_baseline",
    })[[
        "concept",
        "train_count_baseline", "quartile_position_baseline",
        "total_ref_dev_baseline", "CER_raw_dev_baseline",
        "total_ref_test_baseline", "CER_raw_test_baseline",
    ]]

    aug = df_aug.rename(columns={
        "train_count": "train_count_aug",
        "quartile_position": "quartile_position_aug",
        "CER_raw_dev": "CER_raw_dev_aug",
        "CER_raw_test": "CER_raw_test_aug",
    })[[
        "concept",
        "train_count_aug", "quartile_position_aug",
        "CER_raw_dev_aug", "CER_raw_test_aug",
    ]]

    # Jointure externe : un concept peut être absent de la baseline (introduit par
    # l'augmentation, ex. hotel-etat-ferme) ; aucun ne doit disparaître.
    df = pd.merge(base, aug, on="concept", how="outer")

    df["categorie"] = df["concept"].map(categorie)
    df["groupe_regression"] = df["concept"].map(groupe)

    # Delta d'occurrences. Un concept absent de la baseline a train_count_baseline
    # NaN : lu comme 0 pour le delta, sinon le delta serait NaN et le concept
    # sortirait de l'analyse. Le rel rapporte le gain à la fréquence d'origine
    # (baseline + 1) pour éviter la division par zéro et neutraliser l'effet de
    # bord des concepts déjà fréquents.
    base_count = df["train_count_baseline"].fillna(0)
    df["delta_train_count_aug"] = df["train_count_aug"].fillna(0) - base_count
    df["delta_train_count_rel_aug"] = df["delta_train_count_aug"] / (base_count + 1)

    # Delta de CER. Si le CER baseline est NaN (concept jamais en référence sur ce
    # split), le delta reste NaN : pas de variation mesurable sans point de départ.
    # Négatif = amélioration, positif = dégradation.
    df["delta_CER_dev_aug"] = df["CER_raw_dev_aug"] - df["CER_raw_dev_baseline"]
    df["delta_CER_test_aug"] = df["CER_raw_test_aug"] - df["CER_raw_test_baseline"]

    # Ordre de colonnes calqué sur l'ancien merge (baseline + une condition).
    colonnes = [
        "concept", "categorie", "groupe_regression",
        "train_count_baseline", "train_count_aug",
        "delta_train_count_aug", "delta_train_count_rel_aug",
        "quartile_position_baseline", "quartile_position_aug",
        "total_ref_dev_baseline", "CER_raw_dev_baseline", "CER_raw_dev_aug",
        "delta_CER_dev_aug",
        "total_ref_test_baseline", "CER_raw_test_baseline", "CER_raw_test_aug",
        "delta_CER_test_aug",
    ]
    df = df[colonnes]

    # Audit : combien de concepts, combien manquent de chaque côté.
    print(f"[INFO] concepts après fusion : {df['concept'].nunique()}")
    print(f"[INFO] absents de la baseline : {df['train_count_baseline'].isna().sum()}")
    print(f"[INFO] absents de l'augmenté  : {df['train_count_aug'].isna().sum()}")

    df.to_csv(args.output, index=False)
    print(f"[INFO] merge sauvegardé : {args.output}")


if __name__ == "__main__":
    main()