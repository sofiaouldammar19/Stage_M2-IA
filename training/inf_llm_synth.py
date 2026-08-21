"""
Inférence du LLM causal fine-tuné (LLaMA) sur les phrases SYNTHÉTIQUES générées,
pour produire l'annotation BIO du membre causal du comité (active learning, palier 1).

Aucune référence gold sur ces phrases : pas de seqeval. Les mots de référence sont
ceux de la phrase elle-même (phrase.split()), et les labels générés sont alignés
dessus, ce qui GARANTIT un label par mot — condition pour que le causal vote aux
côtés des CamemBERT.

Sortie : blocs JSON indentés séparés par une ligne vide, au format des fichiers
diag_<modele>, lisibles par le script de fusion (découpage sur "\\n\\n").
"""

import os
import json
import torch
import argparse
from difflib import SequenceMatcher
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils_llm_align import get_parser


# ── Arguments ─────────────────────────────────────────────────────────────────

def parse_args():
    """Déclare et parse les arguments : modèle fine-tuné, JSON de prompts en
    entrée, fichier de sortie, et paramètres de génération. Pas de config YAML
    comme inf_llm.py : celle-ci décrit un couple dev/test avec références,
    structure sans objet ici (un seul fichier, aucun gold)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir",      type=str, required=True,
                        help="Modèle causal fine-tuné")
    parser.add_argument("--input_json",     type=str, required=True,
                        help="JSON de prompts (sans completion)")
    parser.add_argument("--output_file",    type=str, required=True,
                        help="Fichier de sortie : blocs JSON format diag_<modele>")
    parser.add_argument("--format",         type=str, default="bio",
                        choices=["bio", "xml"])
    parser.add_argument("--batch_size",     type=int, default=8)
    parser.add_argument("--max_prompt_len", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    return parser.parse_args()


# ── Formatage prompt ──────────────────────────────────────────────────────────

def format_prompt(example, tokenizer):
    """Applique le chat template sur les messages de prompt d'un exemple, avec
    add_generation_prompt=True pour ajouter l'en-tête assistant attendant la
    génération. Identique à inf_llm.py."""
    return tokenizer.apply_chat_template(
        example["prompt"],
        tokenize=False,
        add_generation_prompt=True,
    )


# ── Alignement tracé ──────────────────────────────────────────────────────────

def align_traced(ref_words, pred_pairs, fallback_label="O"):
    """Aligne les labels prédits sur les mots de référence ET trace, mot par mot,
    si le label provient réellement du modèle ou d'un repli.

    Même logique que align_to_reference (utils_llm_align) : SequenceMatcher entre
    la séquence de mots attendue et celle produite, report des labels sur les
    segments 'equal' et 'replace'. On duplique cette logique ici plutôt que de
    modifier la fonction partagée, dont la signature est utilisée par inf_llm.py.

    L'ajout est le second retour, `covered` : True = le mot a reçu un label
    réellement prédit ; False = le mot a reçu le repli (fallback_label). Cette
    distinction est indispensable car un 'O' de repli est INDISCERNABLE d'un vrai
    'O' prédit : sans elle, la fusion créerait de faux désaccords avec les
    CamemBERT sur des mots que le causal n'a jamais annotés.

    Garantit len(labels) == len(covered) == len(ref_words).
    """
    pred_words  = [w for w, _ in pred_pairs]
    pred_labels = [l for _, l in pred_pairs]

    if pred_words == ref_words:
        return pred_labels, [True] * len(ref_words)

    labels  = [fallback_label] * len(ref_words)
    covered = [False] * len(ref_words)
    matcher = SequenceMatcher(None, ref_words, pred_words, autojunk=False)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for ri, pi in zip(range(i1, i2), range(j1, j2)):
                labels[ri]  = pred_labels[pi]
                covered[ri] = True
        elif tag == "replace":
            # Report position par position sur la partie commune ; l'excédent
            # côté référence reste au repli.
            for k in range(min(i2 - i1, j2 - j1)):
                labels[i1 + k]  = pred_labels[j1 + k]
                covered[i1 + k] = True

    return labels, covered


# ── Inférence batch ───────────────────────────────────────────────────────────

def run_inference(data, model, tokenizer, terminators, args, parse_output_fn):
    """Génère l'annotation BIO du causal sur les phrases synthétiques et l'écrit
    au format diag_<modele> (blocs JSON indentés séparés par une ligne vide).

    Trois différences assumées avec les diag_camembert :

    - PAS de probabilités. Un causal génère du texte, il n'y a pas de distribution
      sur les labels. On écrit top4 avec UNE entrée [label, null] et margin=null,
      plutôt qu'un 1.0 fictif qui contaminerait tout calcul de marge en aval. La
      fusion utilise son top-1 (désaccord, bio_illegal, concept_rare) et ignore
      sa marge.

    - Champ "aligned" par phrase + "covered" par mot, pour distinguer les labels
      réellement prédits des replis (cf. align_traced).

    - Champ "truncated" par phrase : la génération a atteint max_new_tokens sans
      émettre de token de fin, donc la sortie est coupée. C'est une cause de
      désalignement DISTINCTE d'une erreur du modèle, et corrigeable en
      augmentant max_new_tokens — d'où sa traçabilité séparée.

    Écriture au fil de l'eau (flush) : sur un corpus de cette taille, une
    interruption ne doit pas tout perdre.

    Retourne (n_misaligned, n_empty, n_truncated, n_skipped).
    """
    total        = len(data)
    n_misaligned = 0
    n_empty      = 0
    n_truncated  = 0
    n_skipped    = 0

    out_dir = os.path.dirname(args.output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    f_out = open(args.output_file, "w", encoding="utf-8")

    for start in range(0, total, args.batch_size):
        batch   = data[start:start + args.batch_size]
        prompts = [format_prompt(ex, tokenizer) for ex in batch]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_prompt_len,
            padding=True,
        ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=terminators,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Padding à GAUCHE : longueur paddée identique pour tout le batch, donc
        # les tokens générés commencent tous au même indice.
        prompt_len = inputs["input_ids"].shape[1]

        for i in range(len(batch)):
            generated_ids = output_ids[i][prompt_len:]
            response      = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            phrase    = batch[i]["prompt"][-1]["content"]
            ref_words = phrase.split()          # pas de gold : la phrase fait référence
            phrase_id = start + i

            # Phrase vide : rien à annoter, on n'écrit pas de bloc vide qui
            # perturberait la fusion.
            if not ref_words:
                n_skipped += 1
                print(f"[WARN] phrase {phrase_id} vide → ignorée")
                continue

            # Génération coupée : aucun token de fin dans la sortie.
            truncated = not any(int(t) in terminators for t in generated_ids)
            if truncated:
                n_truncated += 1

            if start == 0 and i < 3:
                print(f"\n{'─'*50}")
                print(f"[DEBUG EXEMPLE {i+1}]")
                print(f"Phrase  : {phrase!r}")
                print(f"Réponse : {response!r}")
                print(f"{'─'*50}")

            pred_pairs = parse_output_fn(response)

            if not pred_pairs:
                n_empty      += 1
                n_misaligned += 1
                aligned     = False
                pred_labels = ["O"] * len(ref_words)
                covered     = [False] * len(ref_words)
            else:
                pred_words  = [w for w, _ in pred_pairs]
                aligned     = (pred_words == ref_words)
                if not aligned:
                    n_misaligned += 1
                    print(f"[WARN] phrase {phrase_id} : {len(ref_words)} mots attendus, "
                          f"{len(pred_words)} produits{' (générationtronquée)' if truncated else ''}")
                pred_labels, covered = align_traced(ref_words, pred_pairs)

            # Garde-fou : un zip de longueurs inégales tronquerait SILENCIEUSEMENT
            # la phrase. align_traced garantit l'égalité, on la vérifie quand même.
            assert len(pred_labels) == len(ref_words) == len(covered), (
                f"phrase {phrase_id} : {len(ref_words)} mots, {len(pred_labels)} labels"
            )

            bloc = {
                "phrase_id" : phrase_id,
                "model_key" : "llama_causal",
                "phrase"    : phrase,
                "aligned"   : aligned,
                "truncated" : truncated,
                "mots"      : [
                    {
                        "mot"    : mot,
                        "top4"   : [[label, None]],
                        "margin" : None,
                        "covered": cov,
                    }
                    for mot, label, cov in zip(ref_words, pred_labels, covered)
                ],
            }

            # Indentation + ligne vide : le lecteur de fusion découpe sur "\n\n".
            # json.dumps(indent=2) ne produit jamais de ligne vide interne, le
            # séparateur est donc sans ambiguïté.
            f_out.write(json.dumps(bloc, ensure_ascii=False, indent=2))
            f_out.write("\n\n")
            f_out.flush()

        print(f"[INF] {min(start + args.batch_size, total)}/{total} phrases traitées")

    f_out.close()
    return n_misaligned, n_empty, n_truncated, n_skipped


# ── Point d'entrée ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    parse_output_fn, _ = get_parser(args.format)   # pas de parse_ref_fn : aucun gold

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    tokenizer.padding_side = "left"                # obligatoire pour la génération batchée
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[TOKENIZER] pad={tokenizer.pad_token!r} eos={tokenizer.eos_token!r}")
    print(f"[TOKENIZER] padding_side={tokenizer.padding_side}")

    # Filtrage des None : convert_tokens_to_ids renvoie None si le token spécial
    # n'existe pas dans ce tokenizer. Un None dans terminators ferait planter
    # generate et rendrait la détection de troncature fausse.
    terminators = [
        t for t in [
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|eot_id|>"),
        ] if t is not None
    ]
    print(f"[TERMINATORS] {terminators}")
    print(f"[CONFIG] format={args.format} | max_new_tokens={args.max_new_tokens} "
          f"| max_prompt_len={args.max_prompt_len} | batch_size={args.batch_size}")
    print(f"[CONFIG] do_sample=False → déterministe")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.eval()
    print("[MODEL] Chargé")

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f, strict=False)

    print(f"\n{'='*50}")
    print(f"INFÉRENCE SUR {len(data)} PHRASES SYNTHÉTIQUES")
    print(f"{'='*50}")

    n_misaligned, n_empty, n_truncated, n_skipped = run_inference(
        data, model, tokenizer, terminators, args, parse_output_fn,
    )

    # Aucune métrique seqeval : pas de référence gold. Le taux d'alignement est
    # le seul indicateur disponible, et il conditionne l'utilisabilité du causal
    # dans le comité.
    total   = len(data)
    written = total - n_skipped
    print(f"\n[SYNTH] Total en entrée      : {total}")
    print(f"[SYNTH] Phrases vides ignorées : {n_skipped}")
    print(f"[SYNTH] Blocs écrits         : {written}")
    if written:
        print(f"[SYNTH] Alignement parfait   : {written - n_misaligned} "
              f"({100*(written-n_misaligned)/written:.1f}%)")
        print(f"[SYNTH] Désalignements       : {n_misaligned} ({100*n_misaligned/written:.1f}%)")
        print(f"[SYNTH]   dont sorties vides : {n_empty}")
        print(f"[SYNTH] Générations tronquées : {n_truncated} ({100*n_truncated/written:.1f}%)")
    print(f"[SYNTH] Sortie               → {args.output_file}")