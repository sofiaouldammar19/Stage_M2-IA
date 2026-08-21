import os
import argparse
from collections import Counter

CONCEPTS_MEDIA = [
    "chambre-equipement", "chambre-fumeur", "chambre-standing", "chambre-type",
    "chambre-voisine", "command-dial", "command-tache", "comparatif",
    "comparatif-paiement", "comparatif-temps", "connectAttr", "connectProp",
    "evenement", "hotel-etat", "hotel-etat-complet", "hotel-etoile",
    "hotel-marque", "hotel-parking", "hotel-services", "lienRef-coDom",
    "lienRef-coRef", "lienRef-elsEns", "localisation", "localisation-arrondissement",
    "localisation-cardinal", "localisation-codePostal", "localisation-departement",
    "localisation-distanceRelative", "localisation-lieuRelatif", "localisation-pays",
    "localisation-quartier", "localisation-region", "localisation-rue",
    "localisation-ville", "nom", "nom-client", "nom-hotel", "nombre",
    "nombre-chambre", "nombre-chambre-disponible", "nombre-hotel",
    "nombre-reservation", "nombre-restaurant", "nombre-temps", "nombreNonDigit",
    "nombreNonDigit-hotel", "objet", "objetBD", "paiement-methodeDePaiement",
    "paiement-monnaie", "paiement-montant-entier", "paiement-montantQualitatif",
    "personne-nomDeFamille", "rang", "rang-hotel", "rang-reservation", "rang-temps",
    "reponse", "sejour-nbAdulte", "sejour-nbCouple", "sejour-nbEnfant",
    "sejour-nbLitBebe", "sejour-nbNuit", "sejour-nbPersonne", "temps-annee",
    "temps-axeTps", "temps-date", "temps-heure", "temps-jour-mois",
    "temps-jour-semaine", "temps-jourFerie", "temps-mois", "temps-plageRelative",
    "temps-plageTps", "temps-unite", "unknown",
]

FILES_FINAL = [
    "phrases_identiques_final.conll",
    "divergentes_voted_final.conll",
    "unseen_keep_final.conll",
    "divergentes_drop_cible_final.conll",
]


def lire_conll(chemin):
    phrases = []
    courante = []
    with open(chemin, encoding='utf-8') as f:
        for ligne in f:
            ligne = ligne.rstrip('\n')
            if not ligne.strip():
                if courante:
                    phrases.append(courante)
                    courante = []
            else:
                champs = ligne.split('\t')
                if len(champs) < 2:
                    champs = ligne.split()
                if len(champs) >= 2:
                    courante.append((champs[0], champs[1]))
    if courante:
        phrases.append(courante)
    return phrases


def compter_concepts(phrases):
    compteur = Counter()
    for phrase in phrases:
        for _, label in phrase:
            if label.startswith('B-'):
                compteur[label[2:]] += 1
    return compteur


def afficher_stats(titre, n_phrases, compteur, n_runs=None):
    entete = f"RÉSUMÉ GLOBAL — {n_runs} runs" if n_runs else f"RUN : {titre}"
    print(f"\n{'='*65}")
    print(entete)
    print(f"  Phrases gardées : {n_phrases}")
    print(f"\n  {'Concept':45s}  {'Occ':>6}  Flag")
    print(f"  {'-'*60}")
    n_absents = n_insuffisants = 0
    for concept in CONCEPTS_MEDIA:
        n    = compteur.get(concept, 0)
        flag = "  *** < 5 ***" if 0 < n < 5 else ("  *** ABSENT ***" if n == 0 else "")
        if n == 0:
            n_absents += 1
        elif n < 5:
            n_insuffisants += 1
        print(f"  {concept:45s}  {n:6d}{flag}")
    if n_runs:
        print(f"\n  Concepts absents  : {n_absents}")
        print(f"  Concepts < 5 occ  : {n_insuffisants}")
        print(f"  Concepts OK ≥ 5   : {len(CONCEPTS_MEDIA) - n_absents - n_insuffisants}")
    print(f"{'='*65}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', required=True,
                        help="Dossier contenant les sous-dossiers run")
    args = parser.parse_args()

    compteur_global  = Counter()
    n_phrases_global = 0
    n_runs           = 0

    for run_name in sorted(os.listdir(args.out_dir)):
        run_dir = os.path.join(args.out_dir, run_name)
        if not os.path.isdir(run_dir):
            continue

        compteur_run  = Counter()
        n_phrases_run = 0
        n_files_found = 0

        # Fichier de sortie dans le sous-dossier du run
        out_run = os.path.join(run_dir, f"phrases_syn_{run_name}.conll")

        with open(out_run, 'w', encoding='utf-8') as f_out:
            for fname in FILES_FINAL:
                fpath = os.path.join(run_dir, fname)
                if not os.path.isfile(fpath):
                    continue
                phrases        = lire_conll(fpath)
                n_phrases_run += len(phrases)
                n_files_found += 1
                compteur_run  += compter_concepts(phrases)

                for phrase in phrases:
                    for token, label in phrase:
                        f_out.write(f"{token}\t{label}\n")
                    f_out.write('\n')

        if n_files_found == 0:
            os.remove(out_run)
            continue

        print(f"→ {out_run}  ({n_phrases_run} phrases)")
        afficher_stats(run_name, n_phrases_run, compteur_run)
        compteur_global  += compteur_run
        n_phrases_global += n_phrases_run
        n_runs           += 1

    afficher_stats("", n_phrases_global, compteur_global, n_runs=n_runs)
    print(f"\nTotal : {n_phrases_global} phrases dans {n_runs} fichiers phrases_syn_*.conll")
if __name__ == '__main__':
    main()