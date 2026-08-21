"""
Convertit un fichier CoNLL annoté en BIO (token TAB label) en un fichier JSON
au format prompt/completion pour le fine-tuning d'un LLM (LLaMA 8B).
Chaque phrase devient un exemple : le prompt contient les tokens en clair (séparés
par des espaces), la completion contient les paires "token label" ligne par ligne.
Le system prompt embarqué liste les 76 concepts MEDIA utilisables et les règles BIO.
"""

import argparse
import json

# Prompt système embarqué : rôle d'annotateur, contrainte d'alignement token/label,
# format de sortie strict et liste exhaustive des concepts MEDIA autorisés.
system_content = "Tu es un expert en annotation linguistique spécialisé dans la compréhension du langage parlé pour la réservation hôtelière. Ta tâche est d'annoter chaque mot d'une phrase en français avec son label BIO correspondant.\n\nCONTRAINTE ABSOLUE : Tu dois produire EXACTEMENT autant de lignes que de mots dans la phrase d'entrée. Ni plus, ni moins. Ne saute aucun mot, n'en ajoute aucun.\n\nFormat strict : un mot par ligne suivi d'un espace et de son label.\n\nRègles :\n  - O : le mot n'appartient à aucune entité\n  - B-concept : le mot est le premier mot d'une entité de type concept\n  - I-concept : le mot est la continuation d'une entité de type concept déjà commencée par un B-concept\n  - Annote chaque mot de la phrase sans en sauter aucun et sans en rajouter\n  - Réponds uniquement avec l'annotation, sans texte supplémentaire\n\nLes seuls concepts à utiliser :\n  - chambre-equipement\n  - chambre-fumeur\n  - chambre-standing\n  - chambre-type\n  - chambre-voisine\n  - command-dial\n  - command-tache\n  - comparatif\n  - comparatif-paiement\n  - comparatif-temps\n  - connectAttr\n  - connectProp\n  - evenement\n  - hotel-etat\n  - hotel-etat-complet\n  - hotel-etoile\n  - hotel-marque\n  - hotel-parking\n  - hotel-services\n  - lienRef-coDom\n  - lienRef-coRef\n  - lienRef-elsEns\n  - localisation\n  - localisation-arrondissement\n  - localisation-cardinal\n  - localisation-codePostal\n  - localisation-departement\n  - localisation-distanceRelative\n  - localisation-lieuRelatif\n  - localisation-pays\n  - localisation-quartier\n  - localisation-region\n  - localisation-rue\n  - localisation-ville\n  - nom\n  - nom-client\n  - nom-hotel\n  - nombre\n  - nombre-chambre\n  - nombre-chambre-disponible\n  - nombre-hotel\n  - nombre-reservation\n  - nombre-restaurant\n  - nombre-temps\n  - nombreNonDigit\n  - nombreNonDigit-hotel\n  - objet\n  - objetBD\n  - paiement-methodeDePaiement\n  - paiement-monnaie\n  - paiement-montant-entier\n  - paiement-montantQualitatif\n  - personne-nomDeFamille\n  - rang\n  - rang-hotel\n  - rang-reservation\n  - rang-temps\n  - reponse\n  - sejour-nbAdulte\n  - sejour-nbCouple\n  - sejour-nbEnfant\n  - sejour-nbLitBebe\n  - sejour-nbNuit\n  - sejour-nbPersonne\n  - temps-annee\n  - temps-axeTps\n  - temps-date\n  - temps-heure\n  - temps-jour-mois\n  - temps-jour-semaine\n  - temps-jourFerie\n  - temps-mois\n  - temps-plageRelative\n  - temps-plageTps\n  - temps-unite\n  - unknown"


def read_tokens_and_labels(path):
    """Lit un fichier CoNLL (token TAB label) et retourne une liste de phrases, chacune étant une liste de paires (token, label)."""
    sentences = []
    with open(path, "r", encoding="utf-8") as f:
        pairs = []
        for line in f:
            line = line.strip()
            if not line:
                if pairs:
                    sentences.append(pairs)
                    pairs = []
            else:
                cols = line.split()
                token = cols[0]
                label = cols[-1]  # dernière colonne = label BIO
                pairs.append((token, label))
        if pairs:
            sentences.append(pairs)
    return sentences


parser = argparse.ArgumentParser()
parser.add_argument("--input_conll", type=str, required=True)
parser.add_argument("--output_json", type=str, required=True)
args = parser.parse_args()

sentences = read_tokens_and_labels(args.input_conll)

# Construction des exemples prompt/completion : le prompt est la phrase en clair,
# la completion est la liste alignée "token label" séparée par des sauts de ligne.
data = []
for pairs in sentences:
    user_content = " ".join(token for token, _ in pairs)
    completion_content = "\n".join(f"{token} {label}" for token, label in pairs)
    data.append({
        "prompt": [
            {"role": "system", "content": system_content},
            {"role": "user",   "content": user_content},
        ],
        "completion": [
            {"role": "assistant", "content": completion_content},
        ],
    })

with open(args.output_json, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"{len(data)} phrases écrites dans {args.output_json}")