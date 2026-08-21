"""
Applique des corrections manuelles sur un fichier CoNLL annoté en BIO.
Lit un fichier JSON de corrections (produit par une revue manuelle), localise
chaque span à corriger par correspondance normalisée (sans accents, minuscules),
et applique l'action correspondante : SUPPRIMER (→ O), AUTO (→ concept_attendu),
CORRIGER:concept (→ concept explicite). Les entrées GARDER et VERIFIER sont ignorées.
"""

import argparse
import json
import unicodedata


def normaliser(texte):
    """Normalise un texte en minuscules sans accents pour la comparaison de spans."""
    return ''.join(
        c for c in unicodedata.normalize('NFD', texte.lower())
        if unicodedata.category(c) != 'Mn'
    )


def lire_conll(chemin):
    """Lit un fichier CoNLL (token TAB label) et retourne une liste de phrases, chacune étant une liste [token, label]."""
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
                    courante.append([champs[0], champs[1]])
    if courante:
        phrases.append(courante)
    return phrases


def ecrire_conll(phrases, chemin):
    """Écrit une liste de phrases au format CoNLL (token TAB label, phrases séparées par une ligne vide)."""
    with open(chemin, 'w', encoding='utf-8') as f:
        for phrase in phrases:
            for token, label in phrase:
                f.write(f"{token}\t{label}\n")
            f.write('\n')


def trouver_span(phrase, span_tokens_norm, concept_annote):
    """Localise dans la phrase le span correspondant aux tokens normalisés et au concept annoté ; retourne les indices ou None."""
    n = len(span_tokens_norm)
    for i in range(len(phrase) - n + 1):
        if normaliser(phrase[i][0]) != span_tokens_norm[0]:
            continue
        if phrase[i][1] != f"B-{concept_annote}":
            continue
        match = True
        for k in range(1, n):
            if normaliser(phrase[i + k][0]) != span_tokens_norm[k]:
                match = False
                break
            if phrase[i + k][1] != f"I-{concept_annote}":
                match = False
                break
        if match:
            return list(range(i, i + n))
    return None


def appliquer_action(phrase, indices, action, concept_attendu):
    """Applique l'action sur les indices du span : SUPPRIMER → O, AUTO → concept_attendu, CORRIGER:X → X."""
    if action == "SUPPRIMER":
        for idx in indices:
            phrase[idx][1] = 'O'

    elif action == "AUTO":
        if not concept_attendu:
            return False
        nouveau = concept_attendu[0] if isinstance(concept_attendu, list) else concept_attendu
        phrase[indices[0]][1] = f"B-{nouveau}"
        for idx in indices[1:]:
            phrase[idx][1] = f"I-{nouveau}"

    elif action.startswith("CORRIGER:"):
        nouveau = action.split(":", 1)[1].strip()
        phrase[indices[0]][1] = f"B-{nouveau}"
        for idx in indices[1:]:
            phrase[idx][1] = f"I-{nouveau}"

    return True


def main():
    """Charge le CoNLL et le JSON de corrections, applique chaque correction, et écrit le fichier CoNLL corrigé."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--conll',            required=True)
    parser.add_argument('--corrections_json', required=True)
    parser.add_argument('--output',           required=True)
    args = parser.parse_args()

    phrases = lire_conll(args.conll)

    with open(args.corrections_json, encoding='utf-8') as f:
        corrections = json.load(f)

    n_auto = n_non_trouve = 0

    for corr in corrections:
        action          = corr.get("action", "GARDER")
        num_phrase      = corr["num_phrase"]
        valeur          = corr["valeur"]
        concept_annote  = corr["concept_annote"]
        concept_attendu = corr.get("concept_attendu")

        if action in ("GARDER", "VERIFIER"):
            continue

        if num_phrase >= len(phrases):
            n_non_trouve += 1
            continue

        phrase           = phrases[num_phrase]
        span_tokens_norm = [normaliser(t) for t in valeur.split()]
        indices          = trouver_span(phrase, span_tokens_norm, concept_annote)

        if indices is None:
            n_non_trouve += 1
            continue

        ok = appliquer_action(phrase, indices, action, concept_attendu)
        if not ok:
            n_non_trouve += 1
            continue

        if action == "AUTO":
            n_auto += 1

    ecrire_conll(phrases, args.output)
    print(f"  [appliquer] {args.output.split('/')[-1]} : "
          f"{n_auto} AUTO appliqués | {n_non_trouve} non trouvés | "
          f"→ {len(phrases)} phrases finales")


if __name__ == '__main__':
    main()