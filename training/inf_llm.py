"""
Inférence d'un LLM causal fine-tuné (LLaMA, Mistral...) pour le slot
filling sur MEDIA. Génère en mode déterministe (greedy, do_sample=False)
sur dev et test, parse la sortie générée (format BIO ou XML selon
config), aligne les labels prédits sur les mots de référence si besoin,
et calcule les métriques seqeval (précision, rappel, F1).
"""

import os
import json
import yaml
import torch
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from utils_llm_align import get_parser, evaluate_sample, debug_alignment, get_ref_words_and_labels
import re


# ── Arguments ─────────────────────────────────────────────────────────────────

def parse_args():
    """Déclare et parse l'unique argument en ligne de commande : le chemin
    du fichier de configuration YAML décrivant le modèle et les données
    à utiliser pour l'inférence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


# ── Formatage prompt ──────────────────────────────────────────────────────────

def format_prompt(example, tokenizer):
    """Applique le chat template du tokenizer sur les messages de prompt
    d'un exemple, avec add_generation_prompt=True pour ajouter l'en-tête
    assistant attendant la génération."""
    return tokenizer.apply_chat_template(
        example["prompt"],
        tokenize=False,
        add_generation_prompt=True,
    )


# ── Vérification tokenizer détaillée ─────────────────────────────────────────

def verify_tokenizer(prompt_text, tokenizer, cfg):
    """Affiche un diagnostic détaillé de la tokenisation d'un prompt :
    nombre de tokens, détection de troncature, détail token par token
    des 50 premiers tokens, recherche des marqueurs de rôle
    (system/user/assistant) dans la séquence, et affichage des 5
    derniers tokens pour vérifier que le prompt se termine bien là où
    la génération doit commencer."""
    print("\n── Vérification tokenizer ──")

    encoding  = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=cfg["max_prompt_len"],
        padding=False,
    )
    input_ids = encoding["input_ids"][0]
    n_tokens  = len(input_ids)

    print(f"Nb tokens total       : {n_tokens}")
    print(f"Max prompt len        : {cfg['max_prompt_len']}")
    print(f"Tronqué               : {'OUI ⚠' if n_tokens == cfg['max_prompt_len'] else 'NON ✓'}")

    print("\n── Découpe token par token (50 premiers) ──")
    for i, tok_id in enumerate(input_ids[:50]):
        tok_str = tokenizer.decode([tok_id])
        print(f"  [{i:3d}] id={int(tok_id):6d}  repr={tok_str!r}")
    if n_tokens > 50:
        print(f"  ... ({n_tokens - 50} tokens supplémentaires non affichés)")

    print("\n── Rôles détectés dans le prompt ──")
    for role in ["system", "user", "assistant"]:
        marker     = f"<|start_header_id|>{role}<|end_header_id|>"
        marker_ids = tokenizer.encode(marker, add_special_tokens=False)
        found      = False
        for i in range(len(input_ids) - len(marker_ids) + 1):
            if input_ids[i:i+len(marker_ids)].tolist() == marker_ids:
                print(f"  {role:<12} → trouvé à position {i} ✓")
                found = True
                break
        if not found:
            print(f"  {role:<12} → NON TROUVÉ ⚠")

    last_tokens = tokenizer.decode(input_ids[-5:])
    print(f"\n── 5 derniers tokens (doit finir par génération) ──")
    print(f"  {last_tokens!r}")


# ── Génération un seul exemple ────────────────────────────────────────────────

def generate_one(prompt_text, model, tokenizer, terminators, cfg):
    """Tokenize un prompt unique et génère la réponse du modèle en mode
    déterministe (greedy decoding), puis retourne uniquement le texte
    généré (sans le prompt) décodé et nettoyé des tokens spéciaux."""
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=cfg["max_prompt_len"],
        padding=False,
    ).to(model.device)

    print(f"[INPUT] Tokens : {inputs['input_ids'].shape[1]}")

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=cfg["max_new_tokens"],
            eos_token_id=terminators,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


# ── Vérification sur un exemple ───────────────────────────────────────────────

def verify_one_example(example, model, tokenizer, terminators, cfg,
                        parse_output_fn, parse_ref_fn):
    """Exécute et affiche en détail tout le pipeline d'inférence sur un
    seul exemple (utilisé en sanity check avant l'inférence en masse) :
    extraction de la référence, formatage du prompt, vérification du
    tokenizer, génération, parsing de la sortie, calcul des labels
    alignés, et affichage du détail d'alignement en cas de désaccord
    entre mots prédits et mots de référence. Retourne la réponse brute
    générée ainsi que les paires (mot, label prédit)."""
    phrase    = example["prompt"][-1]["content"]
    reference = example["completion"][0]["content"]

    ref_words, ref_labels = get_ref_words_and_labels(phrase, reference, parse_ref_fn)

    print("\n── Utterance ──")
    print(phrase)
    print(f"Nb mots référence : {len(ref_words)}")
    print("\n── Label attendu ──")
    print(reference)

    prompt_text = format_prompt(example, tokenizer)
    print("\n── Prompt complet ──")
    print(prompt_text)

    verify_tokenizer(prompt_text, tokenizer, cfg)

    print("\n── Génération ──")
    response = generate_one(prompt_text, model, tokenizer, terminators, cfg)
    print(f"Réponse brute :\n{response}")

    ref_lab, pred_lab = evaluate_sample(ref_words, ref_labels, response, parse_output_fn)
    print(f"\nNb labels référence : {len(ref_lab)}")
    print(f"Nb labels prédits   : {len(pred_lab)}")

    pred_pairs = parse_output_fn(response)
    pred_words = [w for w, _ in pred_pairs]
    if pred_words != ref_words:
        print("\n── Debug alignement ──")
        debug_alignment(ref_words, pred_words)

    return response, list(zip(ref_words, pred_lab))


# ── Inférence batch ───────────────────────────────────────────────────────────

def run_full_inference(data, model, tokenizer, terminators, cfg,
                       parse_output_fn, parse_ref_fn, output_file):
    """Exécute l'inférence en batchs sur l'intégralité d'un split (dev ou
    test) : génère les réponses du modèle batch par batch (padding à
    gauche, longueur de prompt identique pour tout le batch donc
    découpage simple des tokens générés), parse et aligne chaque
    prédiction sur sa référence, écrit les paires mot/label prédit au
    format CoNLL dans output_file au fil de l'eau, et affiche un aperçu
    des 3 premiers exemples du premier batch pour contrôle visuel.
    Retourne la liste des résultats détaillés par exemple ainsi que le
    nombre total d'exemples désalignés (mots prédits ≠ mots de référence)."""
    results      = []
    total        = len(data)
    n_misaligned = 0
    batch_size   = cfg["batch_size"]

    f_out = open(output_file, "w", encoding="utf-8")

    for start in range(0, total, batch_size):
        batch   = data[start:start + batch_size]
        prompts = [format_prompt(ex, tokenizer) for ex in batch]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            max_length=cfg["max_prompt_len"],
            padding=True,
        ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=cfg["max_new_tokens"],
                eos_token_id=terminators,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]  # longueur paddée, identique pour tout le batch

        for i in range(len(batch)):
            generated_ids = output_ids[i][prompt_len:]
            response      = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            # ── Affichage des 3 premiers exemples du premier batch ────────────
            if start == 0 and i < 3:
                print(f"\n{'─'*50}")
                print(f"[DEBUG EXEMPLE {i+1}]")
                print(f"Phrase    : {batch[i]['prompt'][-1]['content']!r}")
                print(f"Référence : {batch[i]['completion'][0]['content']!r}")
                print(f"Réponse   : {response!r}")
                print(f"{'─'*50}")

            phrase    = batch[i]["prompt"][-1]["content"]
            reference = batch[i]["completion"][0]["content"]

            ref_words, ref_labels = get_ref_words_and_labels(phrase, reference, parse_ref_fn)
            ref_lab, pred_lab     = evaluate_sample(ref_words, ref_labels, response, parse_output_fn)

            pred_pairs = parse_output_fn(response)
            if [w for w, _ in pred_pairs] != ref_words:
                n_misaligned += 1

            for word, label in zip(ref_words, pred_lab):
                f_out.write(f"{word} {label}\n")
            f_out.write("\n")
            f_out.flush()

            results.append({
                "utterance"  : phrase,
                "reference"  : reference,
                "prediction" : response,
                "ref_labels" : ref_lab,
                "pred_labels": pred_lab,
            })

        print(f"[INF] {min(start + batch_size, total)}/{total} exemples traités")

    f_out.close()
    return results, n_misaligned


# ── Affichage métriques ───────────────────────────────────────────────────────

def print_metrics(results, n_misaligned, split, output_file):
    """Affiche le taux d'alignement parfait entre mots prédits et mots de
    référence, le chemin du fichier de prédictions, ainsi que le rapport
    de classification seqeval complet (precision/recall/F1 par label et
    globaux) pour un split donné (dev ou test)."""
    total = len(results)
    print(f"\n[{split}] Total               : {total}")
    print(f"[{split}] Alignement parfait  : {total - n_misaligned} ({100*(total-n_misaligned)/total:.1f}%)")
    print(f"[{split}] Désalignements      : {n_misaligned} ({100*n_misaligned/total:.1f}%)")
    print(f"[{split}] Prédictions         → {output_file}")

    y_true = [r["ref_labels"]  for r in results]
    y_pred = [r["pred_labels"] for r in results]

    print(f"\n[{split}] Classification Report :")
    print(classification_report(y_true, y_pred, digits=4))
    print(f"[{split}] F1-score global  : {f1_score(y_true, y_pred):.4f}")
    print(f"[{split}] Precision global : {precision_score(y_true, y_pred):.4f}")
    print(f"[{split}] Recall global    : {recall_score(y_true, y_pred):.4f}")


# ── Point d'entrée ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    parse_output_fn, parse_ref_fn = get_parser(cfg["format"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_dir"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[TOKENIZER] pad={tokenizer.pad_token!r} eos={tokenizer.eos_token!r}")
    print(f"[TOKENIZER] padding_side={tokenizer.padding_side}")
    print(f"[TOKENIZER] vocab_size={tokenizer.vocab_size}")

    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>"),
    ]
    print(f"[TERMINATORS] {terminators}")
    print(f"[CONFIG] format={cfg['format']} | max_new_tokens={cfg['max_new_tokens']} "
          f"| max_prompt_len={cfg['max_prompt_len']} | batch_size={cfg['batch_size']}")
    print(f"[CONFIG] do_sample=False | temperature=None | top_p=None | top_k=None → déterministe")

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_dir"],
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.eval()
    print("[MODEL] Chargé")

    with open(cfg["dev_path"], "r", encoding="utf-8") as f:
        dev_data = json.load(f, strict=False)

    print("\nVÉRIFICATION SUR 1 EXEMPLE (DEV)")
    verify_one_example(
        dev_data[0], model, tokenizer, terminators,
        cfg, parse_output_fn, parse_ref_fn,
    )

    for split, data_path, out_file in [
        ("DEV",  cfg["dev_path"],  cfg["dev_output_file"]),
        ("TEST", cfg["test_path"], cfg["test_output_file"]),
    ]:
        print(f"\n{'='*50}")
        print(f"INFÉRENCE SUR {split}")
        print(f"{'='*50}")

        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f, strict=False)

        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        results, n_misaligned = run_full_inference(
            data, model, tokenizer, terminators,
            cfg, parse_output_fn, parse_ref_fn,
            out_file,
        )

        print_metrics(results, n_misaligned, split, out_file)