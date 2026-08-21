import os
import argparse
from collections import Counter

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

CONCEPTS_MEDIA_ORDERED = sorted(CONCEPTS_MEDIA)
MIN_TOKENS = 3
MAX_TOKENS = 256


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


def verifier_fichier(chemin, phrases):
    """
    Effectue 8 vérifications sur un fichier CoNLL 2 colonnes.
    Retourne un dict de résultats.
    """
    resultats = {}

    # ── 1. Concepts inventés ──────────────────────────────────────────────────
    # Un concept est inventé si son nom n'est pas dans CONCEPTS_MEDIA.
    concepts_inventes = Counter()
    for phrase in phrases:
        for _, label in phrase:
            if label in ("O", ""):
                continue
            if label.startswith(("B-", "I-")):
                concept = label[2:]
                if concept not in CONCEPTS_MEDIA:
                    concepts_inventes[concept] += 1
            else:
                # Label mal formé (ni O, ni B-, ni I-)
                concepts_inventes[f"[MAL_FORME] {label}"] += 1
    resultats["concepts_inventes"] = dict(concepts_inventes)

    # ── 2. Violations BIO (I- orphelins) ─────────────────────────────────────
    # Un I-X est orphelin si son prédécesseur n'est pas B-X ou I-X.
    bio_violations = []
    for num_phrase, phrase in enumerate(phrases):
        for i, (token, label) in enumerate(phrase):
            if not label.startswith('I-'):
                continue
            concept = label[2:]
            if i == 0:
                bio_violations.append((num_phrase, i, token, label, "début de phrase"))
            else:
                label_prec = phrase[i - 1][1]
                if label_prec not in (f"B-{concept}", f"I-{concept}"):
                    bio_violations.append((
                        num_phrase, i, token, label,
                        f"précédent '{phrase[i-1][0]}' {label_prec}"
                    ))
    resultats["bio_violations"] = bio_violations

    # ── 3. Doublons exacts ────────────────────────────────────────────────────
    # Deux phrases sont en doublon si leurs tokens (surface) sont identiques.
    vus = {}
    doublons = []
    for num_phrase, phrase in enumerate(phrases):
        cle = tuple(t for t, _ in phrase)
        if cle in vus:
            doublons.append((num_phrase, vus[cle]))
        else:
            vus[cle] = num_phrase
    resultats["doublons"] = doublons

    # ── 4. Phrases trop courtes ───────────────────────────────────────────────
    trop_courtes = [
        (i, len(p)) for i, p in enumerate(phrases) if len(p) < MIN_TOKENS
    ]
    resultats["trop_courtes"] = trop_courtes

    # ── 5. Phrases trop longues ───────────────────────────────────────────────
    trop_longues = [
        (i, len(p)) for i, p in enumerate(phrases) if len(p) > MAX_TOKENS
    ]
    resultats["trop_longues"] = trop_longues

    # ── 6. Ratio O / non-O ────────────────────────────────────────────────────
    # Un ratio O > 0.98 signifie que la phrase est presque entièrement non annotée.
    # On compte les phrases avec ratio O > 0.98 et le ratio global.
    n_total_tokens = 0
    n_O_tokens     = 0
    phrases_ratio_O_eleve = []
    for num_phrase, phrase in enumerate(phrases):
        n_tok = len(phrase)
        n_O   = sum(1 for _, l in phrase if l == "O")
        n_total_tokens += n_tok
        n_O_tokens     += n_O
        if n_tok > 0 and n_O / n_tok > 0.98:
            phrases_ratio_O_eleve.append((num_phrase, round(n_O / n_tok, 3)))
    ratio_O_global = round(n_O_tokens / n_total_tokens, 3) if n_total_tokens > 0 else 0.0
    resultats["ratio_O_global"]       = ratio_O_global
    resultats["phrases_ratio_O_eleve"] = phrases_ratio_O_eleve

    # ── 7. Concepts présents, absents, insuffisants ───────────────────────────
    compteur = Counter()
    for phrase in phrases:
        for _, label in phrase:
            if label.startswith('B-'):
                compteur[label[2:]] += 1
    resultats["compteur_concepts"] = dict(compteur)

    return resultats


def afficher_resultats(chemin, phrases, resultats):
    sep = '=' * 65
    print(f"\n{sep}")
    print(f"FICHIER : {os.path.basename(chemin)}")
    print(f"  Phrases : {len(phrases)}")
    print(sep)

    # 1. Concepts inventés
    inv = resultats["concepts_inventes"]
    if inv:
        print(f"\n  [CRITIQUE] Concepts inventés ({len(inv)}) :")
        for concept, n in sorted(inv.items(), key=lambda x: -x[1]):
            print(f"    {concept:45s} : {n} occ")
    else:
        print(f"\n  [OK] Aucun concept inventé.")

    # 2. Violations BIO
    viol = resultats["bio_violations"]
    if viol:
        print(f"\n  [CRITIQUE] Violations BIO : {len(viol)}")
        for num_p, pos, tok, lbl, raison in viol[:10]:
            print(f"    phrase {num_p:4d} pos {pos:3d} : '{tok}' {lbl} → {raison}")
        if len(viol) > 10:
            print(f"    ... et {len(viol) - 10} autres")
    else:
        print(f"  [OK] Aucune violation BIO.")

    # 3. Doublons
    doub = resultats["doublons"]
    if doub:
        print(f"\n  [IMPORTANT] Doublons : {len(doub)} phrases en double")
        for num_p, num_orig in doub[:5]:
            print(f"    phrase {num_p} == phrase {num_orig}")
        if len(doub) > 5:
            print(f"    ... et {len(doub) - 5} autres")
    else:
        print(f"  [OK] Aucun doublon.")

    # 4. Phrases trop courtes
    tc = resultats["trop_courtes"]
    if tc:
        print(f"\n  [IMPORTANT] Phrases < {MIN_TOKENS} tokens : {len(tc)}")
        for num_p, n in tc[:5]:
            print(f"    phrase {num_p} : {n} token(s)")
    else:
        print(f"  [OK] Aucune phrase trop courte.")

    # 5. Phrases trop longues
    tl = resultats["trop_longues"]
    if tl:
        print(f"\n  [IMPORTANT] Phrases > {MAX_TOKENS} tokens : {len(tl)}")
        for num_p, n in tl[:5]:
            print(f"    phrase {num_p} : {n} tokens")
    else:
        print(f"  [OK] Aucune phrase trop longue.")

    # 6. Ratio O
    print(f"\n  [INFO] Ratio O global : {resultats['ratio_O_global']:.1%}")
    phrases_O = resultats["phrases_ratio_O_eleve"]
    if phrases_O:
        print(f"  [INFO] Phrases avec ratio O > 98% : {len(phrases_O)}")

    # 7. Concepts
    compteur = resultats["compteur_concepts"]
    concepts_inventes_set = set(resultats["concepts_inventes"].keys())
    absents       = [c for c in CONCEPTS_MEDIA_ORDERED if compteur.get(c, 0) == 0]
    insuffisants  = [c for c in CONCEPTS_MEDIA_ORDERED
                     if 0 < compteur.get(c, 0) < 5]
    presents      = [c for c in CONCEPTS_MEDIA_ORDERED if compteur.get(c, 0) >= 5]

    print(f"\n  [INFO] Concepts MEDIA présents (≥ 5 occ) : {len(presents)}")
    print(f"  [INFO] Concepts MEDIA insuffisants (< 5)  : {len(insuffisants)}")
    if insuffisants:
        for c in insuffisants:
            print(f"    {c:45s} : {compteur[c]}")
    print(f"  [INFO] Concepts MEDIA absents              : {len(absents)}")
    if absents:
        for c in absents:
            print(f"    {c}")

    print(f"\n  Tous les concepts présents dans ce fichier :")
    print(f"  {'Concept':45s}  {'Occ':>6}  Flag")
    print(f"  {'-'*60}")
    # D'abord les concepts MEDIA
    for concept in CONCEPTS_MEDIA_ORDERED:
        n    = compteur.get(concept, 0)
        flag = "  *** < 5 ***" if 0 < n < 5 else ("  *** ABSENT ***" if n == 0 else "")
        print(f"  {concept:45s}  {n:6d}{flag}")
    # Puis les inventés s'il y en a
    for concept in sorted(concepts_inventes_set):
        n = inv[concept]
        print(f"  {concept:45s}  {n:6d}  *** INVENTÉ ***")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phrases_dir', required=True,
                        help="Dossier contenant les sous-dossiers run "
                             "(ex: /users/.../phrases_gardes/)")
    args = parser.parse_args()

    n_critiques_global = 0

    for run_name in sorted(os.listdir(args.phrases_dir)):
        run_dir = os.path.join(args.phrases_dir, run_name)
        if not os.path.isdir(run_dir):
            continue

        fname = f"phrases_syn_{run_name}.conll"
        fpath = os.path.join(run_dir, fname)
        if not os.path.isfile(fpath):
            continue

        phrases    = lire_conll(fpath)
        resultats  = verifier_fichier(fpath, phrases)
        afficher_resultats(fpath, phrases, resultats)

        n_inv  = len(resultats["concepts_inventes"])
        n_bio  = len(resultats["bio_violations"])
        if n_inv > 0 or n_bio > 0:
            n_critiques_global += 1

    print(f"\n{'='*65}")
    if n_critiques_global == 0:
        print("✓ Aucun problème critique détecté — fichiers prêts pour le train.")
    else:
        print(f"✗ {n_critiques_global} fichier(s) avec problèmes critiques "
              f"(concepts inventés ou violations BIO).")
    print(f"{'='*65}")


if __name__ == '__main__':
    main()