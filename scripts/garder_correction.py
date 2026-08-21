#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Réduit un fichier d'annotation multi-modèles à deux colonnes : mot + CORRECTION.

Le fichier source est organisé en blocs séparés par des lignes vides :
  - lignes de commentaire (#) : métadonnées du bloc (rang, phrase_id, phrase, entête)
  - lignes de données : mot suivi des étiquettes de chaque modèle, séparées par tabulation

Toutes les lignes de commentaire sont supprimées en sortie ; la ligne d'entête est
néanmoins lue avant d'être écartée, car elle porte l'indice de la colonne CORRECTION.
Cet indice est déduit de l'entête plutôt que codé en dur : le nombre de modèles peut
varier d'un bloc à l'autre (mode=3_modeles vs mode=2_modeles), donc une position fixe
serait fausse.

Un contrôle de couverture est effectué phrase par phrase sur le fichier d'entrée puis
sur le fichier de sortie : chaque bloc alimente le compteur des concepts UNSEEN et
TO_REVIEW présents dans la colonne CORRECTION. La comparaison des deux relevés permet
de vérifier qu'aucun concept ciblé n'a été perdu ni ajouté lors de la réduction.
"""

import argparse

NOM_COLONNE = "CORRECTION"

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


def trouver_index_correction(ligne):
    """
    Retourne l'indice de la colonne CORRECTION si la ligne est une ligne d'entête,
    sinon None (commentaire ordinaire : rang, phrase, ...).
    """
    champs = [c.strip() for c in ligne.lstrip("#").strip().split("\t")]
    if NOM_COLONNE in champs:
        return champs.index(NOM_COLONNE)
    return None


def extraire_concept(etiquette):
    """
    Retire le préfixe BIO d'une étiquette et retourne le concept nu.
    Retourne None pour O ou pour une étiquette vide : ces cas ne correspondent
    à aucun concept et ne doivent pas alimenter les compteurs.
    """
    etiquette = etiquette.strip()
    if not etiquette or etiquette == "O":
        return None
    if etiquette.startswith("B-") or etiquette.startswith("I-"):
        return etiquette[2:]
    return etiquette


def calculer_couverture(chemin):
    """
    Parcourt un fichier d'annotation et retourne (compte_phrases, nb_phrases).

    Fonctionne indifféremment sur le fichier d'entrée (colonnes multiples, entête
    présente) et sur le fichier de sortie (deux colonnes, aucune entête) : faute
    d'entête, l'indice reste None et la lecture retombe sur la dernière colonne,
    qui est justement CORRECTION dans le fichier réduit.
    """
    concepts_cibles = UNSEEN | TO_REVIEW
    compte_phrases = {concept: 0 for concept in concepts_cibles}
    concepts_bloc = set()   # concepts vus dans le bloc courant
    bloc_ouvert = False     # vrai dès qu'une ligne de données a été lue
    nb_phrases = 0
    index_correction = None

    with open(chemin, encoding="utf-8") as f_in:
        for ligne in f_in:
            ligne = ligne.rstrip("\n")

            # ligne vide : clôture du bloc courant
            if not ligne.strip():
                if bloc_ouvert:
                    # un concept vu n fois dans la phrase ne compte que pour une phrase
                    for concept in concepts_bloc:
                        compte_phrases[concept] += 1
                    nb_phrases += 1
                    concepts_bloc = set()
                    bloc_ouvert = False
                continue

            # commentaires : lus uniquement pour récupérer l'indice de CORRECTION
            if ligne.startswith("#"):
                nouvel_index = trouver_index_correction(ligne)
                if nouvel_index is not None:
                    index_correction = nouvel_index
                continue

            # ligne de données
            champs = ligne.split("\t")
            if index_correction is not None and index_correction < len(champs):
                correction = champs[index_correction]
            else:
                # repli : si aucune entête n'a été vue ou si la ligne est tronquée,
                # la correction est par convention la dernière colonne
                correction = champs[-1]

            bloc_ouvert = True
            concept = extraire_concept(correction)
            if concept in concepts_cibles:
                concepts_bloc.add(concept)

        # dernier bloc : le fichier peut se terminer sans ligne vide finale
        if bloc_ouvert:
            for concept in concepts_bloc:
                compte_phrases[concept] += 1
            nb_phrases += 1

    return compte_phrases, nb_phrases


def afficher_couverture(compte_entree, nb_entree, compte_sortie, nb_sortie):
    """
    Affiche côte à côte la couverture du fichier d'entrée et celle du fichier de
    sortie, avec l'écart entre les deux, puis la liste des concepts absents.
    """
    concepts = sorted(compte_entree)

    print("phrases traitées : entrée {} | sortie {}".format(nb_entree, nb_sortie))
    print("concepts ciblés : {}".format(len(concepts)))

    print("\ncouverture par concept (nombre de phrases) :")
    print("  {:<32} {:>7} {:>7} {:>7}   {}".format(
        "concept", "entrée", "sortie", "écart", "catégorie"))
    for concept in concepts:
        n_entree = compte_entree[concept]
        n_sortie = compte_sortie[concept]
        categorie = "UNSEEN" if concept in UNSEEN else "TO_REVIEW"
        print("  {:<32} {:>7} {:>7} {:>+7}   [{}]".format(
            concept, n_entree, n_sortie, n_sortie - n_entree, categorie))

    ecarts = [c for c in concepts if compte_sortie[c] != compte_entree[c]]
    if ecarts:
        print("\nécart entrée/sortie sur {} concept(s) : {}".format(
            len(ecarts), ", ".join(ecarts)))
    else:
        print("\naucun écart entrée/sortie : la réduction conserve tous les concepts")

    absents = [c for c in concepts if compte_sortie[c] == 0]
    if absents:
        print("\nconcepts absents du fichier de sortie :")
        for concept in absents:
            categorie = "UNSEEN" if concept in UNSEEN else "TO_REVIEW"
            print("  {:<32}      [{}]".format(concept, categorie))
    else:
        print("\ntous les concepts ciblés sont présents dans les phrases de sortie")


def main(chemin_source, chemin_sortie):
    index_correction = None

    with open(chemin_source, encoding="utf-8") as f_in, \
         open(chemin_sortie, "w", encoding="utf-8") as f_out:

        for ligne in f_in:
            ligne = ligne.rstrip("\n")

            # ligne vide : séparateur de blocs, conservé tel quel
            if not ligne.strip():
                f_out.write("\n")
                continue

            # commentaires : lus si entête (pour l'indice), jamais écrits
            if ligne.startswith("#"):
                nouvel_index = trouver_index_correction(ligne)
                if nouvel_index is not None:
                    index_correction = nouvel_index
                continue

            # ligne de données
            champs = ligne.split("\t")
            mot = champs[0]
            if index_correction is not None and index_correction < len(champs):
                correction = champs[index_correction]
            else:
                # repli : si aucune entête n'a été vue ou si la ligne est tronquée,
                # la correction est par convention la dernière colonne
                correction = champs[-1]
            f_out.write("{}\t{}\n".format(mot, correction))

    # relevés effectués après écriture : le fichier de sortie est relu sur disque
    compte_entree, nb_entree = calculer_couverture(chemin_source)
    compte_sortie, nb_sortie = calculer_couverture(chemin_sortie)
    afficher_couverture(compte_entree, nb_entree, compte_sortie, nb_sortie)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ne conserve que les colonnes mot et CORRECTION d'un fichier d'annotation."
    )
    parser.add_argument(
        "--input_file",
        required=True,
        help="fichier source annoté (colonnes modèles + CORRECTION)",
    )
    parser.add_argument(
        "--output_file",
        required=True,
        help="fichier de sortie à deux colonnes",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.input_file, args.output_file)