"""
Configuration centralisée des LLMs utilisés dans le pipeline de génération et de filtrage.
Chaque entrée de MODELS définit le nom d'affichage, le chemin local sur le cluster,
la taille de batch par appel LLM et le nombre maximum de nouveaux tokens générés.
GENERATION_PARAMS_TEXTE est utilisé pour la génération (sampling activé, température 0.8).
GENERATION_PARAMS_ANNOT est utilisé pour l'annotation déterministe (do_sample=False).

Note : SIZES est défini ici pour documentation mais n'est pas importé par les scripts
de génération — la taille cible est passée via --size en argument CLI.
"""

MODELS = {
    "llama70b": {
        "name"           : "LLaMA-3.1-70B-Instruct",
        "path"           : "/data/coros4/souldammar/models/Llama-3.1-70B-Instruct",
        "batch_size"     : 16,
        "max_new_tokens" : 3072,
        # Chargé en NF4 4-bit dans text_generation.py (use_4bit = model_key == "llama70b")
    },
    "llama8b": {
        "name"           : "LLaMA-3.1-8B-Instruct",
        "path"           : "/data/coros4/souldammar/models/Llama-3.1-8B-Instruct",
        "batch_size"     : 16,
        "max_new_tokens" : 4096,
    },
    "mistral": {
        "name"           : "Mistral-7B-Instruct-v0.3",
        "path"           : "/data/coros4/souldammar/models/Mistral-7B-Instruct-v0.3",
        "batch_size"     : 16,
        "max_new_tokens" : 4096,
    },
    "qwen": {
        "name"           : "Qwen3-8B",
        "path"           : "/data/coros4/souldammar/models/Qwen3-8B",
        "batch_size"     : 16,
        "max_new_tokens" : 4096,
        # enable_thinking=False appliqué dans text_generation.py pour désactiver le CoT interne
    },
}

# Tailles de corpus ciblées — documentées ici, passées via --size en CLI
SIZES = [5000, 10000, 50000]

# Paramètres de génération pour les énoncés synthétiques (sampling stochastique)
GENERATION_PARAMS_TEXTE = {
    "temperature"       : 0.8,
    "top_p"             : 0.9,
    "top_k"             : 50,
    "repetition_penalty": 1.1,
    "do_sample"         : True,
}