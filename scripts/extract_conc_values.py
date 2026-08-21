"""
Extrait depuis les fichiers CoNLL train/dev/test toutes les valeurs distinctes
de chaque concept MEDIA avec leurs fréquences par split, et sauvegarde le résultat
dans un JSON structuré par concept. Utilisé pour analyser la diversité lexicale
de chaque concept et repérer les concepts UNSEEN ou à faible couverture.
"""

import argparse
from collections import defaultdict
import json


def extract_concept_values(filepath):
    """Parcourt un fichier CoNLL BIO et retourne pour chaque concept un dictionnaire valeur → fréquence."""
    concept_values = defaultdict(lambda: defaultdict(int))

    with open(filepath, 'r', encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]

    current_concept = None
    current_tokens  = []

    for line in lines:
        parts = line.split()
        if len(parts) < 2:
            continue
        token = parts[0]
        label = parts[-1]

        if label.startswith('B-'):
            # Clôture le span précédent s'il y en a un, puis ouvre un nouveau
            if current_concept and current_tokens:
                value = ' '.join(current_tokens)
                concept_values[current_concept][value] += 1
            current_concept = label[2:]
            current_tokens  = [token]

        elif label.startswith('I-'):
            # Continue le span en cours
            current_tokens.append(token)

        else:
            # Token O : clôture le span en cours s'il y en a un
            if current_concept and current_tokens:
                value = ' '.join(current_tokens)
                concept_values[current_concept][value] += 1
            current_concept = None
            current_tokens  = []

    # Clôture le dernier span si la phrase se termine sans token O
    if current_concept and current_tokens:
        value = ' '.join(current_tokens)
        concept_values[current_concept][value] += 1

    return concept_values


def main(train_path, dev_path, test_path, output_path):
    """Agrège les valeurs des trois splits, construit le JSON par concept et le sauvegarde."""
    splits = {
        "train": extract_concept_values(train_path),
        "dev":   extract_concept_values(dev_path),
        "test":  extract_concept_values(test_path),
    }

    all_concepts = set()
    for split_data in splits.values():
        all_concepts |= set(split_data.keys())

    result = {}

    for concept in sorted(all_concepts):
        entries = []
        for split_name, split_data in splits.items():
            for value, freq in split_data[concept].items():
                entries.append({
                    "valeur": value,
                    "freq":   freq,
                    "split":  split_name
                })

        # Tri par fréquence décroissante pour avoir les valeurs les plus communes en tête
        entries.sort(key=lambda x: x["freq"], reverse=True)

        result[concept] = {
            "nb_valeurs_uniques_train": len(splits["train"][concept]),
            "nb_valeurs_uniques_dev":   len(splits["dev"][concept]),
            "nb_valeurs_uniques_test":  len(splits["test"][concept]),
            "valeurs": entries
        }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Fichier JSON sauvegardé : {output_path}")
    print(f"Nombre total de concepts : {len(result)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train",  required=True)
    parser.add_argument("--dev",    required=True)
    parser.add_argument("--test",   required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    main(args.train, args.dev, args.test, args.output)