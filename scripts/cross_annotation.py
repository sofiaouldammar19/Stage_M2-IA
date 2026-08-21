"""
Pipeline de cross-annotation avec vote majoritaire à trois annotateurs :
CamemBERT (annotateur principal avec score de confiance), CamemBERTav2
(tiebreaker) et LLaMA. Classe chaque phrase synthétique dans un des cinq
buckets : IDENTIQUES (accord cam==llama), DIVERGENTES_VOTED (vote résolu
via camv2 sur concepts TO_REVIEW), DIVERGENTES_DROP (vote non résolu),
UNSEEN_KEEP / UNSEEN_EXCLUDE (concepts absents du train, validés par règles
sémantiques). Les DROP contenant des concepts cibles (UNSEEN ∪ TO_REVIEW)
passent par un consensus cam/llama simplifié avant rejet ou conservation.
"""

import os
import re
import unicodedata
import argparse
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

# =============================================================
# Constantes
# =============================================================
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
}

CONCEPTS_CIBLES = UNSEEN | TO_REVIEW

CONF_SEUIL = 0.95   # seuil de confiance CamemBERT pour accepter son label en cas de désaccord

OUTPUT_FILES = {
    "IDENTIQUES":        "phrases_identiques.conll",
    "DIVERGENTES_VOTED": "divergentes_voted.conll",
    "DIVERGENTES_DROP":  "divergentes_drop.conll",
    "UNSEEN_KEEP":       "unseen_keep.conll",
    "UNSEEN_EXCLUDE":    "unseen_excluded.conll",
}

BEBE_CONSECUTIF   = {("lit", "bebe"), ("lits", "bebe")}
BEBE_SEMANTIC     = {"bebe", "nourrisson", "bambin", "age", "ans"}
RESTAURANT_VALIDE = {"restaurant", "restaurants"}

# =============================================================
# Argparse
# =============================================================

parser = argparse.ArgumentParser(
    description="Filtrage des annotations synthétiques CamemBERT + CamemBERTav2 + LLaMA"
)
parser.add_argument("--cam_dir",   type=str, required=True)
parser.add_argument("--camv2_dir", type=str, required=True)
parser.add_argument("--llama_dir", type=str, required=True)
parser.add_argument("--out_dir",   type=str, required=True)
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)

# =============================================================
# Structures de données
# =============================================================

@dataclass
class Token:
    """Représente un token avec ses prédictions et score de confiance des trois annotateurs."""
    word:       str
    cam_pred:   str
    cam_conf:   float
    llama_pred: str
    camv2_pred: str

@dataclass
class Sentence:
    """Représente une phrase alignée avec ses tokens, son indice et son fichier source."""
    tokens:   List[Token]
    sent_id:  int
    src_file: str

# =============================================================
# Découverte automatique des triplets
# =============================================================

def discover_pairs(
    cam_dir: str, camv2_dir: str, llama_dir: str
) -> List[Tuple[str, str, str, str]]:
    """Construit la liste des triplets (cam, camv2, llama) en faisant correspondre les noms de fichiers par clé normalisée."""
    llama_index = {}
    for fname in os.listdir(llama_dir):
        if fname.endswith("_llama.conll"):
            base       = fname[:-len("_llama.conll")]
            normalized = re.sub(r'(_p\d+)?(_clean)?$', '', base)
            llama_index[normalized] = os.path.join(llama_dir, fname)

    camv2_index = {}
    for fname in os.listdir(camv2_dir):
        if fname.endswith("_pred_camv2.conll"):
            base       = fname[:-len("_pred_camv2.conll")]
            normalized = re.sub(r'(_p\d+)?(_clean)?$', '', base)
            camv2_index[normalized] = os.path.join(camv2_dir, fname)

    pairs = []
    for fname in sorted(os.listdir(cam_dir)):
        if not fname.endswith("_cam.conll"):
            continue
        cam_path  = os.path.join(cam_dir, fname)
        run_name  = fname[:-len("_cam.conll")]
        match_key = re.sub(r'_p\d+$', '', run_name)

        if match_key not in llama_index:
            print(f"[WARN] aucun fichier llama pour {fname} (clé: {match_key}) — triplet ignoré")
            continue
        if match_key not in camv2_index:
            print(f"[WARN] aucun fichier camv2 pour {fname} (clé: {match_key}) — triplet ignoré")
            continue

        pairs.append((cam_path, camv2_index[match_key], llama_index[match_key], run_name))

    if not pairs:
        raise FileNotFoundError(
            f"Aucun triplet trouvé entre {cam_dir}, {camv2_dir} et {llama_dir}"
        )
    return pairs

# =============================================================
# Lecteurs
# =============================================================

def read_cam_file(path: str) -> List[List[Tuple]]:
    """Lit un fichier CamemBERT (4 colonnes : word, pred, conf, prob_O) et retourne une liste de phrases."""
    sentences, current = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if current:
                    sentences.append(current)
                    current = []
            else:
                parts = line.split("\t")
                if len(parts) != 4:
                    print(f"[WARN cam] ligne ignorée ({path}) : {repr(line)}")
                    continue
                word, cam_pred, cam_conf, _cam_prob_O = parts
                current.append((word, cam_pred, float(cam_conf)))
    if current:
        sentences.append(current)
    return sentences

def read_camv2_file(path: str) -> List[List[Tuple]]:
    """Lit un fichier CamemBERTav2 (2 colonnes : word, pred) et retourne une liste de phrases."""
    sentences, current = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if current:
                    sentences.append(current)
                    current = []
            else:
                parts = line.split("\t")
                if len(parts) < 2:
                    print(f"[WARN camv2] ligne ignorée ({path}) : {repr(line)}")
                    continue
                current.append((parts[0], parts[1]))
    if current:
        sentences.append(current)
    return sentences

def read_llama_file(path: str) -> List[List[Tuple]]:
    """Lit un fichier LLaMA (2 colonnes : word, pred) et retourne une liste de phrases."""
    sentences, current = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if current:
                    sentences.append(current)
                    current = []
            else:
                parts = line.split("\t")
                if len(parts) < 2:
                    print(f"[WARN llama] ligne ignorée ({path}) : {repr(line)}")
                    continue
                current.append((parts[0], parts[1]))
    if current:
        sentences.append(current)
    return sentences

# =============================================================
# Alignement
# =============================================================

def align_sentences(
    cam_sents: List, camv2_sents: List, llama_sents: List, run_name: str
) -> Tuple[List[Sentence], int, int]:
    """Aligne les phrases des trois annotateurs token par token ; exclut les phrases désalignées en longueur ou en mots."""
    aligned      = []
    n_misaligned = 0

    n_cam, n_camv2, n_llama = len(cam_sents), len(camv2_sents), len(llama_sents)
    n_total_tried = min(n_cam, n_camv2, n_llama)
    n_lost        = max(n_cam, n_camv2, n_llama) - n_total_tried
    if n_lost > 0:
        print(f"[WARN] {run_name} : cam={n_cam} / camv2={n_camv2} / llama={n_llama} "
              f"→ {n_lost} phrase(s) perdues")

    for i in range(n_total_tried):
        cam_toks, camv2_toks, llama_toks = cam_sents[i], camv2_sents[i], llama_sents[i]

        if len(cam_toks) != len(llama_toks) or len(cam_toks) != len(camv2_toks):
            n_misaligned += 1
            print(f"[ALIGN] {run_name} phrase {i} exclue : "
                  f"cam={len(cam_toks)} / camv2={len(camv2_toks)} / llama={len(llama_toks)} tokens")
            continue

        words_differ = [
            (j, cw, lw)
            for j, ((cw, *_), (lw, *_)) in enumerate(zip(cam_toks, llama_toks))
            if cw != lw
        ]
        if words_differ:
            n_misaligned += 1
            print(f"[ALIGN] {run_name} phrase {i} exclue : mots différents sur "
                  f"{len(words_differ)} position(s) — ex. pos {words_differ[0][0]} : "
                  f"cam={words_differ[0][1]!r} llama={words_differ[0][2]!r}")
            continue

        tokens = [
            Token(word=cw, cam_pred=cp, cam_conf=cc, llama_pred=lp, camv2_pred=v2p)
            for (cw, cp, cc), (lw, lp), (v2w, v2p)
            in zip(cam_toks, llama_toks, camv2_toks)
        ]
        aligned.append(Sentence(tokens=tokens, sent_id=i, src_file=run_name))

    return aligned, n_total_tried, n_misaligned

# =============================================================
# Helpers
# =============================================================

def get_concept(label: str) -> Optional[str]:
    """Retourne le nom du concept depuis un label BIO (B-X ou I-X → X), None si O."""
    if label == "O":
        return None
    if label.startswith("B-") or label.startswith("I-"):
        return label[2:]
    return None

def normalize_word(word: str) -> str:
    """Normalise un mot en minuscules sans accents pour la comparaison sémantique."""
    return ''.join(
        c for c in unicodedata.normalize('NFD', word.lower())
        if unicodedata.category(c) != 'Mn'
    )

# =============================================================
# Filtre UNSEEN
# =============================================================

def get_unseen_spans(tokens: List[Token], concept: str) -> List[List[int]]:
    """Extrait les spans prédits par LLaMA pour un concept UNSEEN donné et retourne leurs indices."""
    spans, current_span = [], []
    for i, tok in enumerate(tokens):
        c = get_concept(tok.llama_pred)
        if tok.llama_pred.startswith("B-") and c == concept:
            if current_span:
                spans.append(current_span)
            current_span = [i]
        elif tok.llama_pred.startswith("I-") and c == concept and current_span:
            current_span.append(i)
        else:
            if current_span:
                spans.append(current_span)
                current_span = []
    if current_span:
        spans.append(current_span)
    return spans

def span_valid(tokens: List[Token], span: List[int], concept: str) -> bool:
    """Valide un span UNSEEN par règles sémantiques : présence de mots-clés attendus selon le concept."""
    mots = [normalize_word(tokens[i].word) for i in span]
    if concept == "sejour-nbLitBebe":
        paires = {(mots[k], mots[k + 1]) for k in range(len(mots) - 1)}
        if paires & BEBE_CONSECUTIF:
            return True
        if set(mots) & BEBE_SEMANTIC:
            return True
        return False
    if concept == "nombre-restaurant":
        return bool(set(mots) & RESTAURANT_VALIDE)
    return True

def unseen_sentence_keep(tokens: List[Token]) -> bool:
    """Retourne True si tous les spans UNSEEN de la phrase sont sémantiquement valides."""
    for concept in UNSEEN:
        for span in get_unseen_spans(tokens, concept):
            if not span_valid(tokens, span, concept):
                return False
    return True

# =============================================================
# Vote majoritaire (VOTED)
# =============================================================

def vote_sentence(tokens: List[Token]) -> Tuple[Optional[List[str]], str]:
    """
    Applique le vote token par token avec CamemBERTav2 comme tiebreaker.
    Retourne (labels_votés, 'voted') si la phrase peut être résolue,
    ou (None, 'drop') si un token reste non résolu avec confiance suffisante.
    La phrase n'est conservée en VOTED que si au moins un concept TO_REVIEW est impliqué dans la divergence.
    """
    voted_labels            = []
    has_to_review_divergent = False

    for tok in tokens:
        if tok.cam_pred == tok.llama_pred:
            voted_labels.append(tok.cam_pred)
        else:
            if (get_concept(tok.cam_pred) in TO_REVIEW
                    or get_concept(tok.llama_pred) in TO_REVIEW):
                has_to_review_divergent = True

            if tok.camv2_pred == tok.cam_pred:
                if tok.cam_conf > CONF_SEUIL:
                    voted_labels.append(tok.cam_pred)
                else:
                    return None, "drop"
            elif tok.camv2_pred == tok.llama_pred:
                voted_labels.append(tok.llama_pred)
            else:
                voted_labels.append(tok.cam_pred)

    if not has_to_review_divergent:
        return None, "drop"

    return voted_labels, "voted"

# =============================================================
# Consensus strict pour les DROP avec concepts cibles
# =============================================================

def contient_concept_cible(sent: Sentence) -> bool:
    """Retourne True si la phrase contient au moins un concept UNSEEN ou TO_REVIEW prédit par cam ou llama."""
    for tok in sent.tokens:
        for label in (tok.cam_pred, tok.llama_pred):
            if label.startswith("B-") and label[2:] in CONCEPTS_CIBLES:
                return True
    return False


def consensus_drop(sent: Sentence) -> Optional[List[str]]:
    """
    cam == llama              → cam
    cam == O, llama != O      → llama
    cam != O, llama == O      → cam
    les deux != O, différents → None (rejet total de la phrase)
    """
    labels = []
    for tok in sent.tokens:
        cam, llama = tok.cam_pred, tok.llama_pred
        if cam == llama:
            labels.append(cam)
        elif cam == "O":
            labels.append(llama)
        elif llama == "O":
            labels.append(cam)
        else:
            return None
    return labels

# =============================================================
# Classification
# =============================================================

def classify_sentence(sent: Sentence) -> Tuple[str, Optional[List[str]]]:
    """Classe une phrase dans un des cinq buckets selon la présence de concepts UNSEEN/TO_REVIEW et l'accord entre annotateurs."""
    has_unseen    = False
    has_to_review = False

    for tok in sent.tokens:
        for label in (tok.cam_pred, tok.llama_pred):
            c = get_concept(label)
            if c in UNSEEN:
                has_unseen = True
            elif c in TO_REVIEW:
                has_to_review = True

    if has_unseen:
        status = "UNSEEN_KEEP" if unseen_sentence_keep(sent.tokens) else "UNSEEN_EXCLUDE"
        return status, None

    if all(tok.cam_pred == tok.llama_pred for tok in sent.tokens):
        return "IDENTIQUES", None

    if has_to_review:
        voted_labels, status = vote_sentence(sent.tokens)
        if status == "voted":
            return "DIVERGENTES_VOTED", voted_labels

    return "DIVERGENTES_DROP", None

# =============================================================
# Formatage
# =============================================================

def format_2col_cam(sent: Sentence) -> str:
    """Formate une phrase en CoNLL 2 colonnes avec les labels CamemBERT."""
    lines = [f"{tok.word}\t{tok.cam_pred}" for tok in sent.tokens]
    return "\n".join(lines) + "\n\n"

def format_2col_llama(sent: Sentence) -> str:
    """Formate une phrase en CoNLL 2 colonnes avec les labels LLaMA."""
    lines = [f"{tok.word}\t{tok.llama_pred}" for tok in sent.tokens]
    return "\n".join(lines) + "\n\n"

def format_2col_voted(sent: Sentence, voted_labels: List[str]) -> str:
    """Formate une phrase en CoNLL 2 colonnes avec les labels issus du vote majoritaire."""
    lines = [f"{tok.word}\t{label}" for tok, label in zip(sent.tokens, voted_labels)]
    return "\n".join(lines) + "\n\n"

def format_2col_labels(sent: Sentence, labels: List[str]) -> str:
    """Formate une phrase en CoNLL 2 colonnes avec une liste de labels externe (consensus DROP)."""
    lines = [f"{tok.word}\t{label}" for tok, label in zip(sent.tokens, labels)]
    return "\n".join(lines) + "\n\n"

def format_3col(sent: Sentence) -> str:
    """Formate une phrase en CoNLL 3 colonnes (word, cam_pred, llama_pred) pour les DIVERGENTES_DROP."""
    lines = [f"{tok.word}\t{tok.cam_pred}\t{tok.llama_pred}" for tok in sent.tokens]
    return "\n".join(lines) + "\n\n"

# =============================================================
# Comptage des concepts
# =============================================================

def count_concepts_in_bucket(
    sents: List[Sentence],
    bucket_key: str,
    voted_map: Dict[int, List[str]]
) -> Dict[str, int]:
    """Compte les occurrences de chaque concept (via B-) dans un bucket, en choisissant la source de labels adaptée."""
    counts: Dict[str, int] = {}
    for sent in sents:
        if bucket_key == "DIVERGENTES_VOTED":
            labels = voted_map.get(id(sent), [])
        elif bucket_key.startswith("UNSEEN"):
            labels = [tok.llama_pred for tok in sent.tokens]
        else:
            labels = [tok.cam_pred for tok in sent.tokens]
        for label in labels:
            if label.startswith("B-"):
                concept = label[2:]
                counts[concept] = counts.get(concept, 0) + 1
    return counts

# =============================================================
# Traitement d'un run
# =============================================================

def process_run(cam_path: str, camv2_path: str, llama_path: str, run_name: str):
    """Traite un triplet de fichiers (cam, camv2, llama), classe les phrases dans les buckets et écrit les fichiers de sortie."""
    run_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"[RUN] {run_name}")
    print(f"  cam   : {os.path.basename(cam_path)}")
    print(f"  camv2 : {os.path.basename(camv2_path)}")
    print(f"  llama : {os.path.basename(llama_path)}")
    print(f"  out   : {run_dir}")

    cam_sents   = read_cam_file(cam_path)
    camv2_sents = read_camv2_file(camv2_path)
    llama_sents = read_llama_file(llama_path)

    sentences, n_total_tried, n_misaligned = align_sentences(
        cam_sents, camv2_sents, llama_sents, run_name
    )
    n_aligned      = n_total_tried - n_misaligned
    pct_misaligned = 100 * n_misaligned / n_total_tried if n_total_tried > 0 else 0.0

    print(f"  Alignement : {n_aligned}/{n_total_tried} phrases alignées "
          f"| {n_misaligned} exclues ({pct_misaligned:.1f}% désalignées)")

    buckets: Dict[str, List[Sentence]] = {k: [] for k in OUTPUT_FILES}
    voted_map: Dict[int, List[str]]    = {}

    for sent in sentences:
        bucket, voted_labels = classify_sentence(sent)
        buckets[bucket].append(sent)
        if voted_labels is not None:
            voted_map[id(sent)] = voted_labels

    # ── Écriture des buckets principaux ──────────────────────────────────────
    for bucket_key, fname in OUTPUT_FILES.items():
        out_path = os.path.join(run_dir, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            for sent in buckets[bucket_key]:
                if bucket_key == "DIVERGENTES_VOTED":
                    f.write(format_2col_voted(sent, voted_map[id(sent)]))
                elif bucket_key.startswith("UNSEEN"):
                    f.write(format_2col_llama(sent))
                elif bucket_key == "IDENTIQUES":
                    f.write(format_2col_cam(sent))
                else:
                    f.write(format_3col(sent))

    # ── Filtrage DROP avec concepts cibles ────────────────────────────────────
    n_drop_sans_cible    = 0
    n_drop_rejet_conflit = 0
    drop_cible_labels: List[Tuple[Sentence, List[str]]] = []

    for sent in buckets["DIVERGENTES_DROP"]:
        if not contient_concept_cible(sent):
            n_drop_sans_cible += 1
            continue
        labels = consensus_drop(sent)
        if labels is None:
            n_drop_rejet_conflit += 1
            continue
        drop_cible_labels.append((sent, labels))

    out_drop_cible = os.path.join(run_dir, "divergentes_drop_cible.conll")
    with open(out_drop_cible, "w", encoding="utf-8") as f:
        for sent, labels in drop_cible_labels:
            f.write(format_2col_labels(sent, labels))

    # ── Stats ─────────────────────────────────────────────────────────────────
    print(f"  Phrases alignées traitées  : {len(sentences)}")
    for key, fname in OUTPUT_FILES.items():
        print(f"    {key:25s} : {len(buckets[key]):5d}  ({fname})")
    print(f"    {'DROP → sans concept cible':25s} : {n_drop_sans_cible:5d}  (ignorées)")
    print(f"    {'DROP → conflit cam/llama':25s} : {n_drop_rejet_conflit:5d}  (rejetées)")
    print(f"    {'DROP → CIBLE gardées':25s} : {len(drop_cible_labels):5d}  "
          f"(divergentes_drop_cible.conll)")

    print(f"\n  [CONCEPTS PAR BUCKET]")
    for key in OUTPUT_FILES:
        concept_counts = count_concepts_in_bucket(buckets[key], key, voted_map)
        if not concept_counts:
            continue
        print(f"    {key}")
        for concept, n in sorted(concept_counts.items()):
            flag = "  *** < 5 ***" if n < 5 else ""
            print(f"      {concept:45s} : {n:5d}{flag}")

    counts_drop_cible: Dict[str, int] = {}
    for _, labels in drop_cible_labels:
        for label in labels:
            if label.startswith("B-"):
                concept = label[2:]
                counts_drop_cible[concept] = counts_drop_cible.get(concept, 0) + 1
    if counts_drop_cible:
        print(f"    DROP_CIBLE (consensus)")
        for concept, n in sorted(counts_drop_cible.items()):
            flag = "  *** < 5 ***" if n < 5 else ""
            print(f"      {concept:45s} : {n:5d}{flag}")

    counts = {k: len(v) for k, v in buckets.items()}
    counts["DIVERGENTES_DROP_CIBLE"] = len(drop_cible_labels)
    return counts, n_total_tried, n_misaligned

# =============================================================
# Main
# =============================================================

def main():
    """Découvre tous les triplets disponibles, les traite un par un et affiche un résumé global."""
    pairs = discover_pairs(args.cam_dir, args.camv2_dir, args.llama_dir)
    print(f"[INFO] {len(pairs)} triplets trouvés")
    for cam_path, camv2_path, llama_path, run_name in pairs:
        print(f"  {run_name}")

    global_counts: Dict[str, int] = {k: 0 for k in OUTPUT_FILES}
    global_counts["DIVERGENTES_DROP_CIBLE"] = 0
    grand_n_total_tried = 0
    grand_n_misaligned  = 0

    for cam_path, camv2_path, llama_path, run_name in pairs:
        counts, n_total_tried, n_misaligned = process_run(
            cam_path, camv2_path, llama_path, run_name
        )
        grand_n_total_tried += n_total_tried
        grand_n_misaligned  += n_misaligned
        for k in global_counts:
            global_counts[k] += counts.get(k, 0)

    grand_n_aligned       = grand_n_total_tried - grand_n_misaligned
    pct_misaligned_global = (
        100 * grand_n_misaligned / grand_n_total_tried
        if grand_n_total_tried > 0 else 0.0
    )

    print(f"\n{'='*60}")
    print(f"RÉSUMÉ GLOBAL — {len(pairs)} runs")
    print(f"  Phrases tentées (alignement) : {grand_n_total_tried}")
    print(f"  Phrases alignées             : {grand_n_aligned}  "
          f"({100 - pct_misaligned_global:.1f}%)")
    print(f"  Phrases exclues (désalign.)  : {grand_n_misaligned}  "
          f"({pct_misaligned_global:.1f}%)")
    for key, fname in OUTPUT_FILES.items():
        print(f"    {key:25s} : {global_counts[key]:5d}  ({fname})")
    print(f"    {'DIVERGENTES_DROP_CIBLE':25s} : "
          f"{global_counts['DIVERGENTES_DROP_CIBLE']:5d}  (divergentes_drop_cible.conll)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()