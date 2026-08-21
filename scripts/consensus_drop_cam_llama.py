import argparse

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

CONCEPTS_CIBLES = UNSEEN | TO_REVIEW


def lire_conll_3col(chemin):
    """
    Lit un fichier CoNLL 3 colonnes : token pred_cam pred_llama.
    Retourne une liste de phrases, chaque phrase = liste de tuples
    (token, pred_cam, pred_llama).
    """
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
                if len(champs) >= 3:
                    courante.append((champs[0], champs[1], champs[2]))
                elif len(champs) == 2:
                    # ligne vide de label llama — on met O par défaut
                    courante.append((champs[0], champs[1], 'O'))
    if courante:
        phrases.append(courante)
    return phrases


def contient_concept_cible(phrase):
    """
    Retourne True si la phrase contient au moins un token dont
    pred_cam OU pred_llama est un B-concept avec concept dans CONCEPTS_CIBLES.
    """
    for token, pred_cam, pred_llama in phrase:
        for label in (pred_cam, pred_llama):
            if label.startswith('B-') and label[2:] in CONCEPTS_CIBLES:
                return True
    return False


def choisir_label(pred_cam, pred_llama):
    """
    Consensus token par token entre cam et llama.
    cam == llama          → cam
    cam == O, llama != O  → llama
    cam != O, llama == O  → cam
    cam != llama, les deux != O → cam (meilleur CER)
    """
    if pred_cam == pred_llama:
        return pred_cam
    if pred_cam == 'O':
        return pred_llama
    if pred_llama == 'O':
        return pred_cam
    return pred_cam


def ecrire_conll_consensus(phrases, chemin):
    """
    Écrit les phrases au format 2 colonnes token\tlabel_consensus.
    """
    with open(chemin, 'w', encoding='utf-8') as f:
        for phrase in phrases:
            for token, pred_cam, pred_llama in phrase:
                label = choisir_label(pred_cam, pred_llama)
                f.write(f"{token}\t{label}\n")
            f.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--drop', required=True,
                        help="Fichier divergentes_drop.conll (3 colonnes)")
    parser.add_argument('--output', required=True,
                        help="Fichier de sortie 2 colonnes (token pred_cam)")
    args = parser.parse_args()

    phrases = lire_conll_3col(args.drop)
    print(f"\nFichier : {args.drop}")
    print(f"Phrases lues : {len(phrases)}")

    phrases_gardees = [p for p in phrases if contient_concept_cible(p)]

    print(f"Phrases avec concept cible : {len(phrases_gardees)}")
    print(f"Phrases ignorées           : {len(phrases) - len(phrases_gardees)}")

    ecrire_conll_consensus(phrases_gardees, args.output)
    print(f"\n→ Fichier de sortie : {args.output}")


if __name__ == '__main__':
    main()