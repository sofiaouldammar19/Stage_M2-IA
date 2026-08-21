"""
Fonctions de parsing et d'alignement utilisées par l'inférence LLM
(llama_inf.py) : parsing de la sortie générée selon le format BIO ou XML,
alignement dynamique des labels prédits sur les mots de référence en cas
de désaccord (mots manquants, ajoutés ou substitués), et utilitaires de
debug pour visualiser ces désalignements.
"""

import re
from difflib import SequenceMatcher


def parse_bio_output(raw_output: str) -> list[tuple[str, str]]:
    """Parse une sortie LLM au format BIO ligne par ligne ("mot label"),
    ne retient que les lignes dont le label respecte le motif O/B-.../I-...,
    et retourne la liste des paires (mot, label) dans l'ordre."""
    pairs = []
    for line in raw_output.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            word, label = parts
            if re.match(r"^(O|B-.+|I-.+)$", label):
                pairs.append((word, label))
    return pairs


def parse_bio_reference(reference: str) -> tuple[list[str], list[str]]:
    """Parse une référence au format BIO et retourne séparément la liste
    des mots et la liste des labels correspondants."""
    pairs      = parse_bio_output(reference)
    ref_words  = [w for w, _ in pairs]
    ref_labels = [l for _, l in pairs]
    return ref_words, ref_labels


def parse_xml_output(raw_output: str) -> list[tuple[str, str]]:
    """
    Parse XML inline et retourne des labels BIO directement.
    Chaque <concept> ouvre une nouvelle entité → B-concept sur le premier mot.
    Les mots suivants jusqu'au > prennent I-concept.
    Deux <concept> identiques consécutifs produisent deux B- séparés.
    """
    pairs           = []
    current_concept = "O"
    is_start        = False
    tokens          = raw_output.split()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if re.match(r"^<[^>]+>$", tok):
            current_concept = tok[1:-1]
            is_start        = True
            i += 1
        elif tok == ">":
            current_concept = "O"
            is_start        = False
            i += 1
        else:
            if current_concept == "O":
                bio_label = "O"
            elif is_start:
                bio_label = f"B-{current_concept}"
                is_start  = False
            else:
                bio_label = f"I-{current_concept}"
            pairs.append((tok, bio_label))
            i += 1
    return pairs


def parse_xml_reference(reference: str) -> tuple[list[str], list[str]]:
    """Parse une référence au format XML inline et retourne séparément la
    liste des mots et la liste des labels BIO correspondants."""
    pairs      = parse_xml_output(reference)
    ref_words  = [w for w, _ in pairs]
    ref_labels = [l for _, l in pairs]
    return ref_words, ref_labels


def get_parser(fmt: str):
    """Retourne le couple de fonctions (parse_output_fn, parse_ref_fn)
    adapté au format de données demandé ("bio" ou "xml"). Lève une
    ValueError pour tout autre format."""
    if fmt == "bio":
        return parse_bio_output, parse_bio_reference
    elif fmt == "xml":
        return parse_xml_output, parse_xml_reference
    else:
        raise ValueError(f"Format inconnu : {fmt}. Valeurs acceptées : bio, xml")


def align_to_reference(ref_words: list[str],
                        pred_pairs: list[tuple[str, str]],
                        fallback_label: str = "O") -> list[str]:
    """Aligne dynamiquement les labels prédits sur les mots de référence
    quand les séquences de mots prédite et attendue ne correspondent pas
    exactement (mots manquants, ajoutés ou substitués par le LLM). Utilise
    SequenceMatcher pour repérer les segments identiques ('equal') et les
    substitutions ('replace') entre les deux séquences de mots ; les mots
    de référence sans correspondance reçoivent le label de repli
    (fallback_label, "O" par défaut). Retourne une liste de labels de
    même longueur que ref_words."""
    pred_words  = [w for w, _ in pred_pairs]
    pred_labels = [l for _, l in pred_pairs]

    if pred_words == ref_words:
        return pred_labels

    aligned = [fallback_label] * len(ref_words)
    matcher = SequenceMatcher(None, ref_words, pred_words, autojunk=False)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for ri, pi in zip(range(i1, i2), range(j1, j2)):
                aligned[ri] = pred_labels[pi]
        elif tag == "replace":
            for k in range(min(i2 - i1, j2 - j1)):
                aligned[i1 + k] = pred_labels[j1 + k]

    return aligned


def get_ref_words_and_labels(phrase: str,
                              reference: str,
                              parse_ref_fn) -> tuple[list[str], list[str]]:
    """Retourne les mots et labels de référence à utiliser comme vérité
    terrain pour l'évaluation. Privilégie un découpage simple de la
    phrase d'origine (phrase.split()) ; si la référence annotée ne
    redonne pas exactement les mêmes mots (incohérence de tokenisation),
    réaligne les labels de la référence sur les mots de la phrase via
    align_to_reference plutôt que d'utiliser directement les mots issus
    de la référence."""
    ref_words                        = phrase.split()
    ref_words_from_ref, ref_labels_from_ref = parse_ref_fn(reference)

    if ref_words_from_ref == ref_words:
        return ref_words, ref_labels_from_ref

    print(f"[WARN] Incohérence phrase/ref : {len(ref_words)} mots phrase "
          f"vs {len(ref_words_from_ref)} mots ref → alignement labels")
    ref_labels = align_to_reference(
        ref_words,
        list(zip(ref_words_from_ref, ref_labels_from_ref)),
        fallback_label="O",
    )
    return ref_words, ref_labels


def evaluate_sample(ref_words: list[str],
                    ref_labels: list[str],
                    raw_llm_output: str,
                    parse_fn) -> tuple[list[str], list[str]]:
    """Compare la sortie brute générée par le LLM à la référence pour un
    exemple donné. Si la sortie est vide ou illisible, retourne un
    fallback "O" sur tous les mots de référence. Si les mots prédits
    correspondent exactement aux mots de référence, retourne directement
    les labels prédits. Sinon (désalignement), aligne dynamiquement les
    labels prédits sur les mots de référence via align_to_reference.
    Retourne toujours le couple (labels de référence, labels prédits
    alignés), de même longueur."""
    pred_pairs = parse_fn(raw_llm_output)

    if not pred_pairs:
        print("[WARN] Output vide ou illisible → fallback O sur tout le sample")
        return ref_labels, ["O"] * len(ref_words)

    pred_words = [w for w, _ in pred_pairs]

    if len(pred_words) != len(ref_words):
        print(f"[WARN] Phrase incomplète : {len(ref_words)} mots attendus, {len(pred_words)} produits")

    if pred_words == ref_words:
        return ref_labels, [l for _, l in pred_pairs]

    print(f"[WARN] Désalignement : {len(ref_words)} ref vs {len(pred_words)} pred → alignement dynamique")
    return ref_labels, align_to_reference(ref_words, pred_pairs)


def debug_alignment(ref_words: list[str], pred_words: list[str]):
    """Affiche côte à côte, opération par opération (égal/remplacé/ajouté/
    supprimé selon SequenceMatcher), les segments de mots de référence et
    de mots prédits qui ne correspondent pas, pour faciliter le diagnostic
    visuel d'un désalignement."""
    matcher = SequenceMatcher(None, ref_words, pred_words, autojunk=False)
    print(f"{'REF':<25} {'PRED':<25} {'OP'}")
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        print(f"{str(ref_words[i1:i2]):<25} {str(pred_words[j1:j2]):<25} {tag}")