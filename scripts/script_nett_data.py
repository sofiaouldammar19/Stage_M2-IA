import os
import argparse
import random
from collections import Counter

CONCEPTS_CIBLES = {
    "sejour-nbLitBebe", "nombre-restaurant", "localisation", "nom-client",
    "nombreNonDigit-hotel", "localisation-pays", "hotel-etat",
    "localisation-codePostal", "nom", "comparatif-temps", "command-dial",
    "rang", "temps-jour-mois", "comparatif", "hotel-etat-complet",
    "nombreNonDigit", "nombre-reservation", "paiement-methodeDePaiement",
    "nombre-chambre-disponible", "sejour-nbPersonne", "connectAttr",
    "chambre-standing",
}

CONCEPTS_MEDIA = {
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
}

MIN_TOKENS  = 3
SEUIL_RARE  = 5   # concept avec < SEUIL_RARE occ → toutes ses phrases sont mandatory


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


def ecrire_conll(phrases, chemin):
    with open(chemin, 'w', encoding='utf-8') as f:
        for phrase in phrases:
            for token, label in phrase:
                f.write(f"{token}\t{label}\n")
            f.write('\n')


def concepts_de_phrase(phrase):
    """Retourne le set des concepts B- présents dans la phrase."""
    return {label[2:] for _, label in phrase if label.startswith('B-')}


def compter_concepts(phrases):
    compteur = Counter()
    for phrase in phrases:
        for _, label in phrase:
            if label.startswith('B-'):
                compteur[label[2:]] += 1
    return compteur


def afficher_stats_selection(phrases_sel, label=""):
    compteur = compter_concepts(phrases_sel)
    print(f"\n  {'Concept':45s}  {'Occ':>6}  Flag")
    print(f"  {'-'*60}")
    n_absents = n_insuf = 0
    for concept in sorted(CONCEPTS_MEDIA):
        n    = compteur.get(concept, 0)
        flag = "  *** < 5 ***" if 0 < n < 5 else ("  *** ABSENT ***" if n == 0 else "")
        if n == 0:
            n_absents += 1
        elif n < 5:
            n_insuf += 1
        print(f"  {concept:45s}  {n:6d}{flag}")
    print(f"\n  Concepts absents  : {n_absents}")
    print(f"  Concepts < 5 occ  : {n_insuf}")
    print(f"  Concepts OK ≥ 5   : {len(CONCEPTS_MEDIA) - n_absents - n_insuf}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--syn',       required=True,
                        help="Fichier phrases synthétiques (phrases_syn_*.conll)")
    parser.add_argument('--train_org', required=True,
                        help="Fichier train original (train_org.conll)")
    parser.add_argument('--output',    required=True,
                        help="Fichier de sortie (train_gen_*.conll)")
    parser.add_argument('--seed',      type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # ── Lecture ───────────────────────────────────────────────────────────────
    phrases_syn = lire_conll(args.syn)
    phrases_org = lire_conll(args.train_org)
    print(f"\nFichier syn    : {os.path.basename(args.syn)} → {len(phrases_syn)} phrases")
    print(f"Fichier org    : {os.path.basename(args.train_org)} → {len(phrases_org)} phrases")

    # ── Étape 1 : supprimer doublons et phrases trop courtes ──────────────────
    vus = set()
    phrases_propres = []
    n_doublons = n_courtes = 0
    for phrase in phrases_syn:
        if len(phrase) < MIN_TOKENS:
            n_courtes += 1
            continue
        cle = tuple(t for t, _ in phrase)
        if cle in vus:
            n_doublons += 1
            continue
        vus.add(cle)
        phrases_propres.append(phrase)

    print(f"\nAprès nettoyage :")
    print(f"  Doublons supprimés     : {n_doublons}")
    print(f"  Trop courtes supprimées: {n_courtes}")
    print(f"  Phrases utilisables    : {len(phrases_propres)}")

    cible = len(phrases_propres) // 2
    print(f"  Cible (moitié)         : {cible}")

    # ── Étape 2 : comptage des concepts pour identifier les rares ─────────────
    compteur_global = compter_concepts(phrases_propres)

    # Concepts cibles avec < SEUIL_RARE occurrences dans le fichier
    concepts_rares = {
        c for c in CONCEPTS_CIBLES
        if compteur_global.get(c, 0) < SEUIL_RARE
    }
    print(f"\nConcepts cibles rares (< {SEUIL_RARE} occ) → toutes leurs phrases sont mandatory :")
    for c in sorted(concepts_rares):
        print(f"  {c:45s} : {compteur_global.get(c, 0)} occ")

    # ── Étape 3 : séparer mandatory / pool ────────────────────────────────────
    # Mandatory : phrase contenant au moins un concept cible rare
    # Pool      : toutes les autres
    mandatory = []
    pool      = []
    for phrase in phrases_propres:
        concepts = concepts_de_phrase(phrase)
        if concepts & concepts_rares:
            mandatory.append(phrase)
        else:
            pool.append(phrase)

    print(f"\nMandatory (concepts rares garantis) : {len(mandatory)}")
    print(f"Pool (disponible pour compléter)    : {len(pool)}")

    if len(mandatory) > cible:
        # Cas rare : les mandatory seuls dépassent déjà la cible
        # On garde tous les mandatory et on avertit
        selection = mandatory
        print(f"\n[WARN] mandatory ({len(mandatory)}) > cible ({cible}) "
              f"— on garde tous les mandatory")
    else:
        # Compléter avec un échantillon aléatoire du pool
        n_complement = cible - len(mandatory)
        n_complement = min(n_complement, len(pool))
        complement   = random.sample(pool, n_complement)
        selection    = mandatory + complement
        print(f"\nComplémentaires tirés du pool      : {len(complement)}")

    print(f"Phrases sélectionnées (syn)         : {len(selection)}")

    # ── Étape 4 : stats sur la sélection ─────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"Stats de la sélection ({len(selection)} phrases) :")
    afficher_stats_selection(selection)

    # ── Étape 5 : écriture train_org + sélection ─────────────────────────────
    ecrire_conll(phrases_org + selection, args.output)

    print(f"\n{'='*65}")
    print(f"→ {args.output}")
    print(f"  train_org    : {len(phrases_org)} phrases")
    print(f"  synthétiques : {len(selection)} phrases")
    print(f"  TOTAL        : {len(phrases_org) + len(selection)} phrases")


if __name__ == '__main__':
    main()