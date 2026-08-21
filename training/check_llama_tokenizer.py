"""
[DIAGNOSTIC] Vérifie que l'attention de LLaMA en token classification est bien
BIDIRECTIONNELLE une fois create_causal_mask remplacée par create_bidirectional_mask
dans le module modeling_llama (mécanisme transformers 5.x).

Deux niveaux :
  1. Disponibilité (instantané, sans modèle) : create_bidirectional_mask est-elle
     importable depuis transformers.masking_utils sur cette installation ?
  2. Comportemental (charge le 8B) : un token voit-il son contexte DROIT ?
       - AVANT swap (causal)  : le token 0 ne doit PAS bouger  -> delta ~ 0
       - APRES swap (bidir.)  : le token 0 DOIT bouger         -> delta >> 0
"""

import torch
import argparse
from transformers import AutoTokenizer, AutoModelForTokenClassification, AutoConfig


# =========================
# Arguments
# =========================
parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str, required=True,
                    help="Chemin du modèle LLaMA")
parser.add_argument("--train_path", type=str, required=True,
                    help="Fichier CoNLL dont on tire une phrase réelle pour le test")
parser.add_argument("--max_len",    type=int, default=512)
parser.add_argument("--skip_model", action="store_true",
                    help="Ne fait que le test de disponibilité (aucun chargement 8B)")
parser.add_argument("--n_sentences", type=int, default=10,
                    help="Nombre de phrases à tester dans le TEST 2")
args = parser.parse_args()

MAX_LEN = args.max_len
EPS = 1e-3   # seuil en dessous duquel un delta est considéré comme "nul"


# =========================
# Helper : bascule bidirectionnelle (transformers 5.x)
# STRICTEMENT identique à celui du script de fine-tuning.
# =========================
def enable_bidirectional_attention(model):
    """Rend l'attention de LLaMA bidirectionnelle en transformers 5.x.

    Deux verrous à lever, TOUS LES DEUX nécessaires :

    1) Construction du masque. LlamaModel.forward appelle la fonction libre
       create_causal_mask du module modeling_llama. On la remplace par un
       wrapper qui délègue à create_bidirectional_mask (masque sans
       triangulaire, padding respecté), en filtrant les kwargs que cette
       dernière n'accepte pas selon la version (ex. position_ids). Ce verrou
       agit sur les séquences AVEC padding (ton cas d'entraînement).

    2) Drapeau is_causal des couches. Quand une séquence n'a AUCUN padding, la
       lib "saute" le masque (renvoie None) et SDPA rebranche sa triangulaire
       via l'attribut is_causal des couches (True par défaut sur un décodeur).
       On force donc is_causal=False sur chaque couche, sinon le bidirectionnel
       est court-circuité sur les séquences pleines.
    """
    import inspect
    import transformers.models.llama.modeling_llama as llama_mod
    from transformers.masking_utils import create_bidirectional_mask

    # Verrou 1 : swap de la fonction de masque, avec filtrage des kwargs.
    accepted = set(inspect.signature(create_bidirectional_mask).parameters)

    def _bidirectional_wrapper(*call_args, **call_kwargs):
        """Ne transmet que les kwargs connus de create_bidirectional_mask
        (les extras comme position_ids sont ignorés), positionnels intacts."""
        filtered = {k: v for k, v in call_kwargs.items() if k in accepted}
        return create_bidirectional_mask(*call_args, **filtered)

    llama_mod.create_causal_mask = _bidirectional_wrapper

    # Verrou 2 : neutralise le drapeau causal de chaque couche d'attention.
    # On modifie l'attribut d'INSTANCE de chaque couche (déjà construite) : agir
    # seulement sur config.is_causal ne rétroagirait pas sur les couches en place.
    model.config.is_causal = False
    for layer in model.model.layers:
        layer.self_attn.is_causal = False

    return model
# =========================
# Lecture CoNLL (identique au fine-tuning)
# =========================
def read_conll(path):
    """Lit un fichier CoNLL et retourne les phrases (listes de mots) et leurs
    séquences de labels BIO."""
    sentences, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        tokens, tags = [], []
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    sentences.append(tokens)
                    labels.append(tags)
                    tokens, tags = [], []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    tokens.append(parts[0])
                    tags.append(parts[1])
        if tokens:
            sentences.append(tokens)
            labels.append(tags)
    return sentences, labels


# =========================
# TEST 1 — Disponibilité de create_bidirectional_mask (sans modèle)
# =========================
def test_disponibilite():
    """Vérifie que create_bidirectional_mask est importable depuis
    transformers.masking_utils, et affiche sa signature. C'est la brique sur
    laquelle repose enable_bidirectional_attention : si elle manque, le swap
    échouerait. Ne charge aucun modèle."""
    print("\n" + "=" * 60)
    print("TEST 1 — Disponibilité de create_bidirectional_mask (sans modèle)")
    print("=" * 60)

    import inspect
    import transformers

    print(f"transformers version : {transformers.__version__}")

    try:
        from transformers.masking_utils import create_bidirectional_mask, create_causal_mask
    except ImportError as e:
        print("\n  [FAIL]")
        print("   - Import impossible :", e)
        print("   - create_bidirectional_mask absente : le mécanisme 5.x n'est")
        print("     pas disponible sur cette installation.")
        return False

    sig_bi = inspect.signature(create_bidirectional_mask)
    sig_ca = inspect.signature(create_causal_mask)
    print(f"\nsignature create_causal_mask       : {sig_ca}")
    print(f"signature create_bidirectional_mask : {sig_bi}")

    # Les deux fonctions doivent partager les mêmes paramètres pour que le swap
    # soit un remplacement direct.
    if list(sig_bi.parameters) != list(sig_ca.parameters):
        print("\n  [ATTENTION] Signatures non identiques : le swap peut rester")
        print("              valide (mêmes noms utilisés par forward), mais à vérifier.")

    print("\n  [PASS] create_bidirectional_mask est disponible et importable.")
    return True


# =========================
# TEST 2 — Test comportemental sur le vrai modèle
# =========================
def _delta_token0(model, ids, ids_mod, attn):
    """Passe deux séquences (identiques sauf le DERNIER token) dans le corps du
    modèle et retourne la norme L2 du changement de représentation au token 0
    (sensibilité au contexte droit) et au dernier token (contrôle : doit
    toujours bouger, son propre input ayant changé)."""
    with torch.no_grad():
        h1 = model.model(input_ids=ids,     attention_mask=attn).last_hidden_state
        h2 = model.model(input_ids=ids_mod, attention_mask=attn).last_hidden_state
    last = ids.shape[1] - 1
    delta0    = (h1[0, 0]    - h2[0, 0]).float().norm().item()
    delta_end = (h1[0, last] - h2[0, last]).float().norm().item()
    return delta0, delta_end


def test_comportemental(model_name, sentences):
    """Charge LLaMA UNE fois, puis mesure sur PLUSIEURS phrases l'effet d'une
    modification du DERNIER token sur le PREMIER token, avant puis après
    enable_bidirectional_attention :
      - avant swap (causal)  -> delta token0 attendu ≈ 0 pour chaque phrase ;
      - après swap (bidir.)  -> delta token0 attendu >> 0 pour chaque phrase.
    Le delta sur le dernier token sert de contrôle (doit être > 0 partout).
    Le swap étant un remplacement de module définitif, on mesure TOUTES les
    phrases en causal d'abord, puis on swappe une seule fois, puis on remesure
    TOUTES les phrases en bidirectionnel."""
    print("\n" + "=" * 60)
    print(f"TEST 2 — Comportement de l'attention sur {len(sentences)} phrases")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(model_name, num_labels=2)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, config=config, torch_dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.eval()
    device = next(model.parameters()).device

    # Pré-encodage de chaque phrase : on prépare (ids, ids_mod, attn) une fois.
    encoded = []
    for words in sentences:
        enc = tokenizer(words, is_split_into_words=True, truncation=True,
                        max_length=MAX_LEN, return_tensors="pt").to(device)
        ids  = enc["input_ids"]
        attn = enc["attention_mask"]
        ids_mod = ids.clone()
        last = ids.shape[1] - 1
        # On modifie le dernier token par un autre id valide.
        ids_mod[0, last] = (int(ids[0, last]) + 500) % tokenizer.vocab_size
        encoded.append((ids, ids_mod, attn))

    # --- Phase 1 : TOUTES les phrases en causal (avant swap) ---
    print("\n[CAUSAL - avant swap]")
    causal_results = []
    for i, (ids, ids_mod, attn) in enumerate(encoded):
        d0, dend = _delta_token0(model, ids, ids_mod, attn)
        causal_results.append((d0, dend))
        print(f"  phrase {i:>2} | len={ids.shape[1]:>3} | "
              f"delta token0={d0:.4e} | delta fin={dend:.4e}")

    # --- Swap unique ---
    enable_bidirectional_attention(model)

    # --- Phase 2 : TOUTES les phrases en bidirectionnel (après swap) ---
    print("\n[BIDIRECTIONNEL - après swap]")
    bidir_results = []
    for i, (ids, ids_mod, attn) in enumerate(encoded):
        d0, dend = _delta_token0(model, ids, ids_mod, attn)
        bidir_results.append((d0, dend))
        print(f"  phrase {i:>2} | len={ids.shape[1]:>3} | "
              f"delta token0={d0:.4e} | delta fin={dend:.4e}")

    # --- Vérdict phrase par phrase ---
    problems = []
    for i in range(len(sentences)):
        d0_c, dend_c = causal_results[i]
        d0_b, dend_b = bidir_results[i]
        if dend_c <= EPS:
            problems.append(f"phrase {i} : contrôle causal nul, le modèle ne réagit pas.")
        if d0_c > EPS:
            problems.append(f"phrase {i} : token0 bouge déjà en causal ({d0_c:.2e}).")
        if d0_b <= EPS:
            problems.append(f"phrase {i} : token0 figé après swap ({d0_b:.2e}), "
                            "pas bidirectionnel.")

    print("\n" + "-" * 60)
    if problems:
        print("  [FAIL]")
        for p in problems:
            print("   -", p)
        return False
    print(f"  [PASS] {len(sentences)}/{len(sentences)} phrases : figées en causal, "
          "sensibles au contexte droit en bidirectionnel.")
    return True
# =========================
# Lancement
# =========================
ok_dispo = test_disponibilite()

ok_model = True
if not args.skip_model:
    train_texts, _ = read_conll(args.train_path)
    # On garde les n premières phrases d'au moins 4 mots, pour des tests lisibles.
    phrases = [w for w in train_texts if len(w) >= 4][:args.n_sentences]
    if not phrases:
        phrases = train_texts[:args.n_sentences]
    ok_model = test_comportemental(args.model_name, phrases)
else:
    print("\n[INFO] --skip_model : test comportemental ignoré.")

print("\n" + "=" * 60)
print(f"TEST 1 (disponibilité)     : {'PASS' if ok_dispo else 'FAIL'}")
if not args.skip_model:
    print(f"TEST 2 (comportement réel) : {'PASS' if ok_model else 'FAIL'}")
if ok_dispo and ok_model:
    print("\n[OK] Le masquage bidirectionnel est confirmé actif.")
else:
    print("\n[ATTENTION] Le masquage ne se comporte pas comme attendu.")