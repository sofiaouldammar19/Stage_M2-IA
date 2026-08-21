"""
Convertit un fichier texte (une phrase par ligne) en format CoNLL tokens-only
sans labels : chaque token sur une ligne, phrases séparées par une ligne vide.
Nettoie les tokens en retirant la ponctuation en début et fin de mot.
Produit les fichiers .conll qui alimentent l'inférence CamemBERT (parsmed.py
via --fics) pour l'annotation des corpus synthétiques.
"""

import re
import argparse
import os


def clean_token(token):
    """Retire les caractères non alphanumériques en début et fin de token ; retourne une chaîne vide si le token est entièrement ponctuation."""
    cleaned = re.sub(r'^[^\w]+|[^\w]+$', '', token, flags=re.UNICODE)
    return cleaned if cleaned else ""


def sentences_to_conll_clean(input_path, output_path):
    """Lit les phrases du fichier d'entrée, nettoie chaque token, et écrit le résultat au format CoNLL tokens-only."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    n_sentences  = 0
    n_removed    = 0
    with open(input_path,  "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            sentence = line.strip()
            if not sentence:
                continue
            tokens_clean = []
            for token in sentence.split():
                cleaned = clean_token(token)
                if cleaned:
                    tokens_clean.append(cleaned)
                else:
                    n_removed += 1
            if tokens_clean:
                for token in tokens_clean:
                    fout.write(token + "\n")
                fout.write("\n")
                n_sentences += 1
    print(f"Conversion terminée : {output_path}")
    print(f"  {n_sentences} phrases écrites | {n_removed} tokens ponctuation supprimés")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convertit des phrases en CoNLL en supprimant les tokens ponctuation."
    )
    parser.add_argument("--input",  required=True, help="Fichier de phrases (une par ligne)")
    parser.add_argument("--output", required=True, help="Fichier CoNLL de sortie")
    args = parser.parse_args()

    sentences_to_conll_clean(args.input, args.output)