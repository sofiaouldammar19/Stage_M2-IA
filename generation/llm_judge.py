"""
Pipeline LLM-as-Judge (LLaMA 3.1-70B-Instruct) pour filtrer les phrases
synthétiques sur 5 critères de qualité :
  - (binaire) rôle client    : la phrase est bien prononcée par un client, pas un agent
  - (binaire) cohérence      : pas de contradiction logique évidente
  - (gradué 1-5) oralité     : ressemble à du français oral spontané
  - (gradué 1-5) sujet       : contient une information hôtelière concrète
  - (gradué 1-5) plausibilité: réaliste dans le contexte d'un appel hôtelier

Les critères binaires utilisent des log-probabilités normalisées (RocketEval-style).
Les critères gradués utilisent l'espérance de score G-Eval sur les tokens {1,2,3,4,5}.
Les seuils sont calibrés au P25 sur MEDIA train, puis appliqués à tous les tgen_*.txt.
"""

import argparse
import glob
import os
import json
import torch
import numpy as np
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────────────────────────────────────

PROMPT_CLIENT = """\
Tu es un évaluateur expert en analyse de dialogues téléphoniques français dans le domaine de la réservation hôtelière.

On te donne une phrase prononcée dans le cadre d'un appel à un service hôtelier.

Un CLIENT est la personne qui appelle l'hôtel pour faire une demande, une réservation, une question ou une réclamation. Un client peut parler à l'impératif , poser des questions, exprimer des souhaits, donner des informations sur son séjour, ou demander confirmation.

Un EMPLOYÉ est la personne qui répond au téléphone pour l'hôtel : elle accueille, des services, confirme des disponibilités, donne des informations sur l'établissement.

Réponds UNIQUEMENT par "Oui" si la phrase est dite par un CLIENT, ou "Non" si elle est dite par un employé ou si le rôle est vraiment ambigu.

Ne génère rien d'autre que "Oui" ou "Non".

Phrase à évaluer :
{phrase}"""

PROMPT_COHERENCE = """\
Tu es un évaluateur expert en analyse de dialogues téléphoniques français dans le domaine de la réservation hôtelière.

On te donne une phrase prononcée dans le cadre d'un appel à un service hôtelier.

Tu dois détecter UNIQUEMENT les contradictions logiques ÉVIDENTES et les informations FACTUELLEMENT IMPOSSIBLES dans la phrase elle-même.

Une phrases est INCOHÉRENTE si elle contient une contradiction interne, une impossibilité factuelle comme une date impossible, quantité absurde, ou une affirmation qui contredit une autre dans la même phrase.

Réponds UNIQUEMENT par "Oui" si la phrase est cohérente (pas de contradiction évidente), ou "Non" si elle contient une impossibilité factuelle claire.

Ne génère rien d'autre que "Oui" ou "Non".

Phrase à évaluer :
{phrase}"""

PROMPT_ORALITE = """\
Tu es un évaluateur expert en linguistique française spécialisé dans les corpus oraux spontanés et le domaine hôtelier.

On te donne une phrase prononcée par un client dans le cadre d'un appel téléphonique à un service de réservation hôtelière en France.

Évalue le degré d'ORALITÉ de cette phrase : dans quelle mesure ressemble-t-elle à du français parlé spontané au téléphone, et non à du français écrit ou formel ?

Score 1 : phrase entièrement écrite et formelle, comme un email ou un formulaire.
Score 2 : phrase majoritairement formelle avec une légère touche orale.
Score 3 : phrase intermédiaire, quelques tournures orales mais reste lisse.
Score 4 : phrase clairement orale, rythme naturel de conversation téléphonique.
Score 5 : phrase parfaitement spontanée, typique du corpus MEDIA, avec disfluences naturelles.

Réponds UNIQUEMENT par un chiffre entier entre 1 et 5. Ne génère rien d'autre.

Phrase à évaluer :
{phrase}"""

PROMPT_SUJET = """\
Tu es un évaluateur expert en linguistique française spécialisé dans les corpus oraux spontanés et le domaine hôtelier.

On te donne une phrase prononcée par un client dans le cadre d'un appel à un service de réservation hôtelière en France.

Évalue si la phrase contient une INFORMATION HÔTELIÈRE CONCRÈTE et identifiable, c'est-à-dire une information directement utilisable pour une réservation ou une demande de service.

Informations hôtelières concrètes : dates d'arrivée ou de départ, nombre de nuits, nombre de personnes ou d'adultes ou d'enfants, nombre de lits bébé, type de chambre (simple, double, twin, suite), standing (luxe, économique, étoiles), ville ou région en France, code postal, nom ou prénom pour la réservation, moyen de paiement (carte, espèces, chèque), prix ou budget, comparaison d'hôtels ou de prix, numéro de réservation, demande de parking, restaurant de l'hôtel ou à proximité, disponibilité de l'hôtel.

Score 1 : aucune information hôtelière. Phrase générique utilisable dans n'importe quel contexte.
Score 3 : sujet hôtelier présent mais information imprécise ou très générale.
Score 4 : une information hôtelière claire et identifiable.
Score 5 : information hôtelière spécifique et directement exploitable.

Réponds UNIQUEMENT par un chiffre entier entre 1 et 5. Ne génère rien d'autre.

Phrase à évaluer :
{phrase}"""

PROMPT_PLAUSIBILITE = """\
Tu es un évaluateur expert en linguistique française spécialisé dans les corpus oraux spontanés et le domaine hôtelier.

On te donne une phrase prononcée par un client dans le cadre d'un appel à un service de réservation hôtelière en France.

Évalue si la phrase est PLAUSIBLE et RÉALISTE dans ce contexte : est-ce qu'un vrai client pourrait prononcer cette phrase lors d'un vrai appel à un hôtel ?

Une phrase peut être plausible même si elle est incomplète, hésitante, ou informelle. Elle est implausible si elle contient des demandes impossibles, des informations fantaisistes, ou si elle semble générée artificiellement avec des incohérences sémantiques.

Score 1 : phrase impossible ou absurde dans ce contexte.
Score 2 : phrase très improbable ou contenant des éléments suspects.
Score 3 : phrase globalement plausible mais avec un détail inhabituel ou légèrement incongru.
Score 4 : phrase plausible et réaliste, un vrai client pourrait la dire.
Score 5 : phrase parfaitement naturelle et courante dans un appel hôtelier.

Réponds UNIQUEMENT par un chiffre entier entre 1 et 5. Ne génère rien d'autre.

Phrase à évaluer :
{phrase}"""


# ─────────────────────────────────────────────────────────────────────────────
# MODÈLE
# ─────────────────────────────────────────────────────────────────────────────

def load_model(model_path):
    """Charge LLaMA 70B en NF4 4-bit avec padding_side=left (requis pour le batching en génération)."""
    print(f"[{datetime.now()}] Chargement du modèle depuis {model_path}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # padding_side="left" pour que les tokens générés soient alignés à droite en batch
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        # torch_dtype (et non dtype) est le paramètre attendu par from_pretrained
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    model.eval()
    print(f"[{datetime.now()}] Modèle chargé.")
    return tokenizer, model


# ─────────────────────────────────────────────────────────────────────────────
# LOG-PROBS
# ─────────────────────────────────────────────────────────────────────────────

def normalized_binary_score(logits, tokenizer, token_oui, token_non):
    """Score normalisé RocketEval : p(Oui) / (p(Oui) + p(Non)) — évite la sensibilité à l'échelle des logits."""
    id_oui = tokenizer.encode(token_oui, add_special_tokens=False)[0]
    id_non = tokenizer.encode(token_non, add_special_tokens=False)[0]
    probs  = torch.softmax(logits, dim=-1)
    p_oui  = probs[id_oui].item()
    p_non  = probs[id_non].item()
    denom  = p_oui + p_non
    return p_oui / denom if denom > 1e-10 else 0.5


def expected_score(logits, tokenizer):
    """Espérance G-Eval : E = Σ i·p(i) pour i ∈ {1,2,3,4,5}, normalisée sur ces 5 tokens."""
    probs     = torch.softmax(logits, dim=-1)
    score_ids = {i: tokenizer.encode(str(i), add_special_tokens=False)[0]
                 for i in range(1, 6)}
    total = sum(probs[score_ids[i]].item() for i in range(1, 6))
    if total < 1e-10:
        return 3.0  # valeur neutre si le modèle ne génère aucun chiffre valide
    return sum(i * probs[score_ids[i]].item() for i in range(1, 6)) / total


# ─────────────────────────────────────────────────────────────────────────────
# INFÉRENCE
# ─────────────────────────────────────────────────────────────────────────────

def build_chat_prompt(tokenizer, user_content):
    """Construit le prompt au format chat (system + user) en appliquant le chat template du tokenizer."""
    messages = [
        {"role": "system", "content": "Tu es un assistant d'évaluation linguistique."},
        {"role": "user",   "content": user_content},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def run_batch_single_binary(tokenizer, model, phrases, prompt_template,
                             batch_size, desc):
    """Évalue un batch de phrases sur un critère binaire Oui/Non via score normalisé sur le token de position 0."""
    results = []
    for i in tqdm(range(0, len(phrases), batch_size), desc=desc):
        batch   = phrases[i:i + batch_size]
        prompts = [build_chat_prompt(tokenizer,
                                     prompt_template.format(phrase=p.strip()))
                   for p in batch]
        inputs  = tokenizer(
            prompts, return_tensors="pt",
            padding=True, truncation=True, max_length=3072,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=2,   # 2 tokens pour couvrir les cas où "Oui"/"Non" se décompose
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )

        for b_idx in range(len(batch)):
            # scores[0] = logits du premier token généré, quel que soit le padding
            score = normalized_binary_score(
                outputs.scores[0][b_idx], tokenizer, "Oui", "Non"
            )
            generated_ids  = outputs.sequences[b_idx][inputs.input_ids.shape[1]:]
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            results.append({
                "phrase":     batch[b_idx],
                "score":      round(score, 4),
                "generated":  generated_text.strip(),
            })
    return results


def run_batch_single_score(tokenizer, model, phrases, prompt_template,
                            batch_size, desc):
    """Évalue un batch de phrases sur un critère gradué 1-5 via espérance G-Eval sur le token de position 0."""
    results = []
    for i in tqdm(range(0, len(phrases), batch_size), desc=desc):
        batch   = phrases[i:i + batch_size]
        prompts = [build_chat_prompt(tokenizer,
                                     prompt_template.format(phrase=p.strip()))
                   for p in batch]
        inputs  = tokenizer(
            prompts, return_tensors="pt",
            padding=True, truncation=True, max_length=1024,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1,   # un seul token suffit pour un chiffre 1-5
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )

        for b_idx in range(len(batch)):
            e = expected_score(outputs.scores[0][b_idx], tokenizer)
            generated_ids  = outputs.sequences[b_idx][inputs.input_ids.shape[1]:]
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            results.append({
                "phrase":    batch[b_idx],
                "score":     round(e, 4),
                "generated": generated_text.strip(),
            })
    return results


def run_all_criteria(tokenizer, model, phrases, batch_size):
    """Lance les 5 critères séquentiellement et assemble les résultats en deux listes (binaire + score)."""
    print("[INFO] Critère 1/5 : client")
    res_client    = run_batch_single_binary(
        tokenizer, model, phrases, PROMPT_CLIENT,    batch_size, "Client")

    print("[INFO] Critère 2/5 : cohérence")
    res_coherence = run_batch_single_binary(
        tokenizer, model, phrases, PROMPT_COHERENCE, batch_size, "Cohérence")

    print("[INFO] Critère 3/5 : oralité")
    res_oralite   = run_batch_single_score(
        tokenizer, model, phrases, PROMPT_ORALITE,   batch_size, "Oralité")

    print("[INFO] Critère 4/5 : sujet")
    res_sujet     = run_batch_single_score(
        tokenizer, model, phrases, PROMPT_SUJET,     batch_size, "Sujet")

    print("[INFO] Critère 5/5 : plausibilité")
    res_plaus     = run_batch_single_score(
        tokenizer, model, phrases, PROMPT_PLAUSIBILITE, batch_size, "Plausibilité")

    # Assemblage en deux structures parallèles attendues par apply_filter
    bin_results   = []
    score_results = []
    for c, co, o, s, p in zip(res_client, res_coherence,
                               res_oralite, res_sujet, res_plaus):
        bin_results.append({
            "phrase":            c["phrase"],
            "score_client":      c["score"],
            "score_coherence":   co["score"],
            "generated_binaire": f"{c['generated']} / {co['generated']}",
        })
        score_results.append({
            "phrase":          o["phrase"],
            "E_oralite":       o["score"],
            "E_sujet":         s["score"],
            "E_plausibilite":  p["score"],
            "generated_score": f"{o['generated']} / {s['generated']} / {p['generated']}",
        })

    return bin_results, score_results


# ─────────────────────────────────────────────────────────────────────────────
# SEUILS
# ─────────────────────────────────────────────────────────────────────────────

def compute_thresholds(score_results, percentile=25):
    """Calcule les seuils de filtrage au percentile donné sur les scores MEDIA — P25 par défaut."""
    e_oralite      = [r["E_oralite"]      for r in score_results]
    e_sujet        = [r["E_sujet"]        for r in score_results]
    e_plausibilite = [r["E_plausibilite"] for r in score_results]
    return {
        "seuil_oralite":      round(float(np.percentile(e_oralite,      percentile)), 4),
        "seuil_sujet":        round(float(np.percentile(e_sujet,        percentile)), 4),
        "seuil_plausibilite": round(float(np.percentile(e_plausibilite, percentile)), 4),
        "percentile":         percentile,
        "n_phrases_media":    len(score_results),
        "stats": {
            "oralite_median":      round(float(np.median(e_oralite)),      4),
            "sujet_median":        round(float(np.median(e_sujet)),        4),
            "plausibilite_median": round(float(np.median(e_plausibilite)), 4),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# FILTRAGE
# ─────────────────────────────────────────────────────────────────────────────

def apply_filter(bin_results, score_results, thresholds, seuil_binaire=0.5):
    """Applique les 5 critères séquentiellement : une phrase rejetée à l'étape N n'est plus évaluée au-delà."""
    assert len(bin_results) == len(score_results)
    kept     = []
    rejected = {k: [] for k in ("client", "coherence", "oralite", "sujet", "plausibilite")}

    for b, s in zip(bin_results, score_results):
        row = {
            "phrase":          b["phrase"],
            "score_client":    b["score_client"],
            "score_coherence": b["score_coherence"],
            "E_oralite":       s["E_oralite"],
            "E_sujet":         s["E_sujet"],
            "E_plausibilite":  s["E_plausibilite"],
        }
        if b["score_client"]   < seuil_binaire:                    row["rejet_motif"] = "client";       rejected["client"].append(row);       continue
        if b["score_coherence"]< seuil_binaire:                    row["rejet_motif"] = "coherence";    rejected["coherence"].append(row);    continue
        if s["E_oralite"]      < thresholds["seuil_oralite"]:      row["rejet_motif"] = "oralite";      rejected["oralite"].append(row);      continue
        if s["E_sujet"]        < thresholds["seuil_sujet"]:        row["rejet_motif"] = "sujet";        rejected["sujet"].append(row);        continue
        if s["E_plausibilite"] < thresholds["seuil_plausibilite"]: row["rejet_motif"] = "plausibilite"; rejected["plausibilite"].append(row); continue
        row["rejet_motif"] = None
        kept.append(row)

    return kept, rejected


# ─────────────────────────────────────────────────────────────────────────────
# I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_phrases(filepath):
    """Charge un fichier texte brut (une phrase par ligne) en ignorant les lignes vides."""
    with open(filepath, "r", encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def save_json(data, filepath):
    """Sérialise data en JSON indenté avec caractères Unicode préservés."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Sauvegardé : {filepath}")


# ─────────────────────────────────────────────────────────────────────────────
# ÉVALUATION D'UN FICHIER SYNTHÉTIQUE
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_and_filter(tokenizer, model, input_file, output_dir,
                        thresholds, batch_size):
    """Évalue toutes les phrases d'un fichier tgen_*.txt sur les 5 critères et écrit les fichiers de sortie."""
    phrases    = load_phrases(input_file)
    basename   = os.path.splitext(os.path.basename(input_file))[0]
    out_prefix = os.path.join(output_dir, basename)
    print(f"[INFO] {len(phrases)} phrases chargées depuis {input_file}")

    bin_results, score_results = run_all_criteria(tokenizer, model, phrases, batch_size)

    # Sauvegarde des scores bruts pour audit
    save_json(bin_results,   f"{out_prefix}_binaire.json")
    save_json(score_results, f"{out_prefix}_score.json")

    kept, rejected = apply_filter(bin_results, score_results, thresholds)

    # Fichier des phrases conservées (entrée de la déduplication MinHash)
    with open(f"{out_prefix}_kept.txt", "w", encoding="utf-8") as f:
        for row in kept:
            f.write(row["phrase"] + "\n")

    save_json(
        [r for rows in rejected.values() for r in rows],
        f"{out_prefix}_rejected.json"
    )

    stats = {
        "fichier":             input_file,
        "total":               len(phrases),
        "conservees":          len(kept),
        "taux_conservation":   round(len(kept) / len(phrases), 4),
        "rejets_par_motif":    {k: len(v) for k, v in rejected.items()},
        "thresholds_utilises": thresholds,
    }
    save_json(stats, f"{out_prefix}_stats.json")
    print(f"[INFO] Conservées : {len(kept)}/{len(phrases)} "
          f"({stats['taux_conservation']*100:.1f}%) "
          f"| rejets : {stats['rejets_par_motif']}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """Charge le modèle une seule fois, calibre les seuils sur MEDIA, puis filtre tous les tgen_*.txt."""
    parser = argparse.ArgumentParser(
        description="LLM-as-judge : calibration MEDIA + évaluation synthétique en un seul run"
    )
    parser.add_argument("--model_path", required=True,
                        help="Chemin vers LLaMA 70B Instruct")
    parser.add_argument("--media_file", required=True,
                        help="Fichier de phrases MEDIA pour calibration des seuils (P25)")
    parser.add_argument("--tgen_dir",   required=True,
                        help="Dossier contenant les fichiers tgen_*.txt à évaluer")
    parser.add_argument("--output_dir", required=True,
                        help="Dossier de sortie pour tous les résultats")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--percentile", type=int, default=25)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Chargement unique du modèle — réutilisé pour calibration et évaluation
    tokenizer, model = load_model(args.model_path)

    # ── Calibration sur MEDIA ──────────────────────────────────────────────
    print(f"[{datetime.now()}] === Calibration MEDIA ===")
    media_phrases = load_phrases(args.media_file)
    print(f"[INFO] {len(media_phrases)} phrases MEDIA chargées.")

    basename   = os.path.splitext(os.path.basename(args.media_file))[0]
    out_prefix = os.path.join(args.output_dir, basename)

    media_bin, media_score = run_all_criteria(
        tokenizer, model, media_phrases, args.batch_size
    )

    save_json(media_bin,   f"{out_prefix}_media_binaire.json")
    save_json(media_score, f"{out_prefix}_media_score.json")

    thresholds      = compute_thresholds(media_score, args.percentile)
    thresholds_path = os.path.join(args.output_dir, "thresholds.json")
    save_json(thresholds, thresholds_path)
    print(f"[INFO] Seuils : {thresholds}")

    # scan automatique de tous les tgen_*.txt (remplace SYNTH_FILES hardcodé) ──
    synth_files = sorted(glob.glob(os.path.join(args.tgen_dir, "tgen_*.txt")))
    if not synth_files:
        print(f"[WARN] Aucun fichier tgen_*.txt trouvé dans {args.tgen_dir}")

    for input_file in synth_files:
        print(f"[{datetime.now()}] === Traitement : {input_file} ===")
        evaluate_and_filter(
            tokenizer, model,
            input_file, args.output_dir,
            thresholds, args.batch_size
        )

    print(f"[{datetime.now()}] Pipeline terminé.")


if __name__ == "__main__":
    main()