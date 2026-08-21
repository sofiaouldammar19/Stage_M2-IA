"""
Fine-tuning d'un LLM causal (LLaMA, Mistral, Qwen...) pour le slot filling
sur MEDIA, format prompt/completion, via SFTTrainer (TRL).

La perte n'est calculée que sur la réponse de l'assistant (le reste du
prompt est masqué à -100). Les hyperparamètres learning_rate et
num_train_epochs sont recherchés via Optuna en maximisant le F1 dev
(mesuré par génération), puis le modèle final est réentraîné avec les
meilleurs hyperparamètres trouvés et le meilleur checkpoint (au F1 dev)
est sauvegardé.
"""

import os
import gc
import json
import torch
import optuna
import argparse
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainerCallback,
    DataCollatorForSeq2Seq,
)
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.sft_config import SFTConfig
from seqeval.metrics import f1_score
from typing import cast
from utils_llm_align import get_parser, evaluate_sample, get_ref_words_and_labels
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.backends.cuda.matmul.allow_tf32 = True

# ── Arguments ─────────────────────────────────────────────────────────────────
def parse_args():
    """Déclare et parse les arguments en ligne de commande : chemins des
    données train/dev, nom ou chemin du modèle de base, et dossier de
    sortie du modèle fine-tuné."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--dev_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


args = parse_args()
TRAIN_PATH = args.train_path
DEV_PATH = args.dev_path
MODEL_ID = args.model_name
OUTPUT_DIR = args.output_dir

MAX_SEQ_LENGTH = 2048

# ── Tokenizer ─────────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "right"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(
    f"[TOKENIZER] pad={tokenizer.pad_token!r} eos={tokenizer.eos_token!r} vocab={tokenizer.vocab_size}"
)
print(f"[TOKENIZER] padding_side={tokenizer.padding_side}")

# ── Preprocessing ─────────────────────────────────────────────────────────────
def format_example(example):
    """Concatène les messages prompt + completion d'un exemple et applique
    le chat template du tokenizer pour produire le texte brut complet
    (sans le prompt de génération final, puisque la réponse est déjà incluse)."""
    messages = example["prompt"] + example["completion"]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


def tokenize_and_mask(example):
    """Tokenize le texte complet (prompt + réponse) puis masque à -100 tous
    les labels avant le début de la réponse de l'assistant, afin que la
    perte ne soit calculée que sur la complétion générée par le modèle.
    Repère la position de la dernière balise <|start_header_id|>assistant...
    dans la séquence pour localiser ce début de réponse."""
    full = tokenizer(
        example["text"],
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding=False,
        return_tensors=None,
    )

    input_ids = full["input_ids"]

    assistant_header_ids = tokenizer.encode(
        "<|start_header_id|>assistant<|end_header_id|>",
        add_special_tokens=False,
    )
    newline_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    skip = len(assistant_header_ids) + len(newline_ids)

    start_response = None
    for i in range(len(input_ids) - len(assistant_header_ids), -1, -1):
        if input_ids[i : i + len(assistant_header_ids)] == assistant_header_ids:
            start_response = i + skip
            break

    if start_response is None:
        labels = [-100] * len(input_ids)
    else:
        labels = [-100] * start_response + input_ids[start_response:]

    full["labels"] = labels
    return full


def verify_masking(example_raw):
    """Vérifie visuellement le masquage des labels sur un exemple brut :
    affiche la longueur totale, le nombre de tokens masqués/supervisés,
    le texte effectivement supervisé (devrait être la réponse attendue),
    et alerte si le dernier token supervisé n'est pas le token de fin
    de séquence (signe d'une troncature) ou si aucun en-tête assistant
    n'a été trouvé (signe d'un échec de masquage)."""
    formatted = format_example(example_raw)
    tokenized = tokenize_and_mask(formatted)

    input_ids = tokenized["input_ids"]
    labels = tokenized["labels"]
    first_real = next((i for i, l in enumerate(labels) if l != -100), None)
    supervised_ids = [t for t in labels if t != -100]

    print(f"Longueur totale      : {len(input_ids)} tokens")
    print(f"Tokens masqués (-100): {first_real}")
    print(f"Tokens supervisés    : {len(supervised_ids)}")
    print(f"Texte supervisé      : {tokenizer.decode(supervised_ids)[:200]}")

    if supervised_ids and supervised_ids[-1] == tokenizer.eos_token_id:
        print(f"Dernier token = eot_id")
    else:
        print(f"Dernier token != eot_id → séquence probablement tronquée")

    if first_real is None:
        print(f"start_response non trouvé → tous les labels sont -100")
    else:
        print(f"start_response trouvé à position {first_real}")


def build_dataset(path):
    """Charge un fichier JSON de données prompt/completion, le convertit en
    Dataset HuggingFace, applique le formatage en texte puis la
    tokenisation + masquage, et retourne un Dataset prêt pour
    l'entraînement (colonnes input_ids, attention_mask, labels)."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f, strict=False)

    dataset = Dataset.from_list(raw)
    dataset = dataset.map(format_example)
    dataset = dataset.map(
        tokenize_and_mask,
        remove_columns=["text", "prompt", "completion"],
    )

    assert "input_ids" in dataset.column_names
    assert "attention_mask" in dataset.column_names
    assert "labels" in dataset.column_names

    return dataset


# ── Libération mémoire ────────────────────────────────────────────────────────
def free_memory(*objects):
    """Supprime les références passées en argument (modèle, optimiseur,
    scheduler...) et force la libération de la mémoire GPU, utile entre
    deux essais Optuna pour éviter une accumulation de mémoire CUDA."""
    for obj in objects:
        del obj
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


# ── Évaluation F1 dev par génération ──────────────────────────────────────────
def evaluate_dev_f1(model, dev_raw, parse_output_fn, parse_ref_fn):
    """Calcule le F1 seqeval sur le dev par génération réelle (greedy,
    déterministe), exactement comme à l'inférence : construit le prompt avec
    add_generation_prompt=True, génère, parse la sortie et la référence,
    aligne les labels prédits sur les mots de référence via evaluate_sample
    (mêmes phrases et même alignement qu'à l'inférence finale), puis agrège
    via seqeval. Bascule temporairement le padding à gauche et réactive
    use_cache le temps de la génération, puis restaure l'état initial."""
    model.eval()
    prev_padding = tokenizer.padding_side
    prev_use_cache = model.config.use_cache
    tokenizer.padding_side = "left"
    model.config.use_cache = True

    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>"),
    ]

    all_true, all_pred = [], []
    try:
        for start in range(0, len(dev_raw), 8):
            batch = dev_raw[start : start + 8]
            prompts = [
                tokenizer.apply_chat_template(
                    ex["prompt"], tokenize=False, add_generation_prompt=True
                )
                for ex in batch
            ]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
                padding=True,
            ).to(model.device)

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    eos_token_id=terminators,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                )

            prompt_len = inputs["input_ids"].shape[1]
            for i, ex in enumerate(batch):
                generated_ids = output_ids[i][prompt_len:]
                response = tokenizer.decode(
                    generated_ids, skip_special_tokens=True
                ).strip()

                phrase = ex["prompt"][-1]["content"]
                reference = ex["completion"][0]["content"]
                ref_words, ref_labels = get_ref_words_and_labels(
                    phrase, reference, parse_ref_fn
                )
                ref_lab, pred_lab = evaluate_sample(
                    ref_words, ref_labels, response, parse_output_fn
                )
                all_true.append(ref_lab)
                all_pred.append(pred_lab)
    finally:
        tokenizer.padding_side = prev_padding
        model.config.use_cache = prev_use_cache

    return cast(float, f1_score(all_true, all_pred))


# ── Callback F1 dev ───────────────────────────────────────────────────────────
class F1EvalCallback(TrainerCallback):
    """Callback HuggingFace Trainer qui, à chaque évaluation, calcule le F1
    dev par génération, enregistre l'historique et le meilleur F1 observé
    jusqu'ici, et, si un trial Optuna est fourni, lui reporte le F1 à chaque
    epoch pour permettre le pruning des essais peu prometteurs. Si
    save_on_improve est activé, sauvegarde le modèle et le tokenizer dès que
    le F1 dev s'améliore."""

    def __init__(self, dev_raw, parse_output_fn, parse_ref_fn,
                 trial=None, save_on_improve=False, output_dir=None):
        """Initialise l'historique des F1, le meilleur F1/epoch, le trial
        Optuna optionnel (fourni seulement pendant la recherche d'HP) et les
        options de sauvegarde du meilleur checkpoint (entraînement final)."""
        self.dev_raw = dev_raw
        self.parse_output_fn = parse_output_fn
        self.parse_ref_fn = parse_ref_fn
        self.trial = trial
        self.save_on_improve = save_on_improve
        self.output_dir = output_dir
        self.history = []
        self.best_f1 = 0.0
        self.best_epoch = 0
        self._epoch = 0

    def on_evaluate(self, args, state, control, **kwargs):
        """Appelé automatiquement par le Trainer après chaque évaluation :
        génère sur le dev, calcule le F1, l'ajoute à l'historique, affiche
        le meilleur checkpoint jusqu'ici (avec sauvegarde éventuelle), et
        reporte la valeur à Optuna (avec levée de TrialPruned si l'essai
        doit être interrompu)."""
        model = kwargs["model"]
        f1 = evaluate_dev_f1(model, self.dev_raw,
                             self.parse_output_fn, self.parse_ref_fn)
        model.train()

        step = state.global_step
        self.history.append((step, f1))
        self._epoch += 1
        print(f"Evaluation step={step} | dev F1={f1:.4f}")

        if f1 > self.best_f1:
            self.best_f1 = f1
            self.best_epoch = self._epoch
            if self.save_on_improve and self.output_dir is not None:
                model.save_pretrained(self.output_dir)
                tokenizer.save_pretrained(self.output_dir)
                print(f"  => Meilleur F1 dev : {self.best_f1:.4f} "
                      f"(epoch {self.best_epoch}) — sauvegardé")

        best_step, best_f1 = max(self.history, key=lambda x: x[1])
        print(f"Meilleur checkpoint : step={best_step} | F1={best_f1:.4f}")

        if self.trial is not None:
            self.trial.report(f1, step=self._epoch - 1)
            if self.trial.should_prune():
                print(
                    f"[PRUNING] Trial {self.trial.number} pruné à l'époque {self._epoch} "
                    f"(F1={f1:.4f})"
                )
                raise optuna.TrialPruned()


# ── Fonction objective Optuna ─────────────────────────────────────────────────
def objective(trial, train_dataset, dev_dataset, dev_raw,
              parse_output_fn, parse_ref_fn):
    """Fonction objective Optuna pour un essai donné : suggère un learning_rate et un nombre d'époques,
    entraine le modèle sur train_dataset, évalue le F1 dev par génération sur dev_dataset, et retourne le meilleur F1 dev observé. Si une erreur CUDA OOM survient, l'essai est pruné."""
    lr = trial.suggest_float("learning_rate", 1e-6, 5e-5, log=True)
    n_epochs = trial.suggest_int("num_train_epochs", 3, 5)
    batch_size = 8

    print(
        f"\n[TRIAL {trial.number}] lr={lr:.2e} epochs={n_epochs} batch_size={batch_size}"
    )

    model = None
    trainer = None
    f1_callback = None

    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
        )
        model = model.to("cuda")  # type: ignore
        model.config.use_cache = False

        data_collator = DataCollatorForSeq2Seq(
            tokenizer,
            model=model,
            padding=True,
            pad_to_multiple_of=8,
            label_pad_token_id=-100,
        )

        training_args = SFTConfig(
            output_dir=OUTPUT_DIR,
            num_train_epochs=n_epochs,
            eval_strategy="epoch",
            save_strategy="no",
            load_best_model_at_end=False,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=16,
            fp16=False,
            bf16=True,
            learning_rate=lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            weight_decay=0.01,
            max_grad_norm=0.3,
            optim="paged_adamw_8bit",
            max_length=MAX_SEQ_LENGTH,
            packing=False,
            logging_steps=50,
            report_to="none",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            activation_offloading=True,
            dataloader_num_workers=4,
            remove_unused_columns=False,
        )

        f1_callback = F1EvalCallback(
            dev_raw, parse_output_fn, parse_ref_fn, trial=trial
        )

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=dev_dataset,
            data_collator=data_collator,
            callbacks=[f1_callback],
        )

        trainer.train()

    except torch.cuda.OutOfMemoryError:
        print(f"[TRIAL {trial.number}] OOM avec batch_size={batch_size} → pruné")
        free_memory(model, trainer)
        raise optuna.exceptions.TrialPruned()

    except optuna.TrialPruned:
        free_memory(model, trainer)
        raise

    best_f1 = f1_callback.best_f1
    print(f"[TRIAL {trial.number}] meilleur F1 dev={best_f1:.4f}")

    free_memory(model, trainer)
    return best_f1


# ── Training final ─────────────────────────────────────────────────────────────
def train_best(best_params, train_dataset, dev_dataset, dev_raw,
               parse_output_fn, parse_ref_fn):
    """Réentraîne le modèle depuis zéro avec les meilleurs hyperparamètres
    trouvés par Optuna (learning_rate, num_train_epochs), en calculant le F1
    dev par génération à chaque epoch et en sauvegardant le meilleur
    checkpoint (au sens du F1 dev) dans OUTPUT_DIR."""
    print(f"\n[BEST] Hyperparams : {best_params}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
    )
    model = model.to("cuda")  # type: ignore
    model.config.use_cache = False

    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    # batch_size n'est pas un hyperparamètre recherché par Optuna (il est
    # fixé à 8 dans objective()) : best_params ne contient donc jamais la
    # clé "batch_size" et ce .get() retombe systématiquement sur 8.
    batch_size = best_params.get("batch_size", 8)

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=best_params["num_train_epochs"],
        eval_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=16,
        fp16=False,
        bf16=True,
        learning_rate=best_params["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=0.3,
        optim="paged_adamw_8bit",
        max_length=MAX_SEQ_LENGTH,
        packing=False,
        logging_steps=50,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        activation_offloading=True,
        dataloader_num_workers=4,
        remove_unused_columns=False,
    )

    f1_callback = F1EvalCallback(
        dev_raw, parse_output_fn, parse_ref_fn,
        trial=None, save_on_improve=True, output_dir=OUTPUT_DIR,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=data_collator,
        callbacks=[f1_callback],
    )

    trainer.train()

    print(f"\n[INFO] Meilleur checkpoint : epoch {f1_callback.best_epoch} "
          f"| F1 dev = {f1_callback.best_f1:.4f}")
    print(f"[INFO] Modèle final dans : {OUTPUT_DIR}")


# ── Point d'entrée ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parse_output_fn, parse_ref_fn = get_parser("bio")

    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f, strict=False)

    for i in range(3):
        print(f"\n=== Exemple {i+1} ===")
        verify_masking(raw[i])

    train_dataset = build_dataset(TRAIN_PATH)
    dev_dataset = build_dataset(DEV_PATH)

    with open(DEV_PATH, "r", encoding="utf-8") as f:
        dev_raw = json.load(f, strict=False)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{OUTPUT_DIR}/optuna_study_bal.db"
    )

    study = optuna.create_study(
        study_name="llama_ft",
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
        storage=storage,
        load_if_exists=True,
    )

    print(f"[OPTUNA] Study prête | trials existants : {len(study.trials)}")

    study.optimize(
        lambda trial: objective(
            trial, train_dataset, dev_dataset, dev_raw,
            parse_output_fn, parse_ref_fn,
        ),
        n_trials=10,
    )

    optuna_results = {
        "best_trial": study.best_trial.number,
        "best_params": study.best_params,
        "best_value": study.best_value,
        "trials": [
            {
                "number": t.number,
                "params": t.params,
                "value": t.value,
                "state": str(t.state),
            }
            for t in study.trials
        ],
    }

    optuna_path = os.path.join(OUTPUT_DIR, "optuna_results.json")
    with open(optuna_path, "w", encoding="utf-8") as f:
        json.dump(optuna_results, f, indent=4)
    print(f"\n[OPTUNA] Résultats sauvegardés → {optuna_path}")

    train_best(study.best_params, train_dataset, dev_dataset, dev_raw,
               parse_output_fn, parse_ref_fn)