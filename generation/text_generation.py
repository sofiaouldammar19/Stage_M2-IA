"""
Génère des énoncés clients synthétiques par batch via un LLM causal (LLaMA, Mistral, Qwen),
avec reprise automatique sur interruption SLURM. Charge le modèle en NF4 4-bit pour llama70b
et en float16 pour les autres, génère par batches de taille définie dans model_config,
et écrit les lignes produites dans un fichier .txt au fil de l'eau en mode append.
"""

import torch
import os
import time
import argparse
from typing import Any
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from configs.model_config import MODELS, GENERATION_PARAMS_TEXTE
from configs.prompt_config import SYSTEM_PROMPT, USER_PROMPT

# Configuration quantification NF4 4-bit pour LLaMA 70B uniquement
BNB_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)


def parse_args():
    """Parse les arguments : clé du modèle, nombre total d'utterances à générer, chemin de sortie."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        choices=list(MODELS.keys()),
                        help="Clé du modèle définie dans model_config.py")
    parser.add_argument("--size", type=int, required=True,
                        help="Nombre total d'utterances à générer (ex: 5000, 10000, 50000)")
    parser.add_argument("--output", type=str, required=True,
                        help="Chemin du fichier de sortie .txt")
    return parser.parse_args()


def load_model(model_key):
    """Charge le tokenizer et le modèle : NF4 4-bit pour llama70b, float16 pour les autres."""
    cfg = MODELS[model_key]
    use_4bit = model_key == "llama70b"

    print(f"Chargement de {cfg['name']} ({'4-bit NF4' if use_4bit else 'float16'})...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(cfg["path"])

    kwargs: dict[str, Any] = {"device_map": "auto"}
    if use_4bit:
        kwargs["quantization_config"] = BNB_CONFIG
    else:
        kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(cfg["path"], **kwargs)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"Paramètres : {n_params:.2f}B")
    print(f"Modèle chargé en {time.time()-t0:.1f}s")
    return tokenizer, model


def generate_batch(tokenizer, model, n, model_key):
    """Formate le prompt pour n utterances, génère avec le modèle et retourne le texte brut + durée."""
    cfg = MODELS[model_key]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": USER_PROMPT.format(n=n)},
    ]
    template_kwargs = dict(
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    # Qwen3 : désactive le mode thinking (chain-of-thought interne) pour la génération directe
    if model_key == "qwen":
        template_kwargs["enable_thinking"] = False

    inputs = tokenizer.apply_chat_template(
        messages, **template_kwargs
    ).to(model.device)

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            pad_token_id=tokenizer.eos_token_id,
            max_new_tokens=cfg["max_new_tokens"],
            **GENERATION_PARAMS_TEXTE,
        )
    gen_time = time.time() - t0

    # Ne décoder que les tokens générés (pas le prompt)
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
    )
    return response, gen_time


def run_generation(model_key, n_total, output_file):
    """Orchestre la génération complète avec reprise automatique depuis la dernière ligne écrite."""
    cfg = MODELS[model_key]
    batch_size = cfg["batch_size"]
    n_batches  = n_total // batch_size

    tokenizer, model = load_model(model_key)

    # évite le crash si output_file est un nom seul sans répertoire parent
    dirname = os.path.dirname(output_file)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    # compte les lignes déjà écrites pour savoir à quel batch reprendre
    start_batch = 0
    if os.path.exists(output_file):
        with open(output_file, encoding="utf-8") as f:
            lines_done = sum(1 for l in f if l.strip())
        start_batch = lines_done // batch_size
        print(f"[REPRISE] {lines_done} lignes existantes → batch {start_batch + 1}")

    print(f"\nFichier de sortie : {os.path.abspath(output_file)}")
    print(f"Batches : {n_batches} × {batch_size}  (reprise : {start_batch})\n")

    total_time      = 0.0
    total_generated = start_batch * batch_size

    # Mode append pour ne pas écraser les lignes déjà générées en cas de reprise
    with open(output_file, "a", encoding="utf-8") as f:
        for i in range(start_batch, n_batches):
            print(f"=== Batch {i + 1}/{n_batches} ===")
            response, gen_time = generate_batch(tokenizer, model, batch_size, model_key)
            total_time += gen_time

            # Nettoie les lignes vides avant écriture
            lines = [l.strip() for l in response.strip().split("\n") if l.strip()]
            total_generated += len(lines)

            for line in lines:
                f.write(line + "\n")
            f.flush()

            print(f"  {gen_time:.1f}s — {len(lines)} lignes — total : {total_generated}")

    print(f"\nTerminé : {total_generated} utterances en {total_time / 3600:.1f}h")
    print(f"Fichier : {output_file}")


if __name__ == "__main__":
    args = parse_args()
    run_generation(args.model, args.size, args.output)