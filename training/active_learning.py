"""
[Active learning] Sélection et tri des phrases synthétiques à faire corriger
par un humain, à partir des diagnostics des trois modèles du comité.

Entrée : les trois fichiers diag_<modele>.jsonl (format indenté, blocs séparés
par une ligne vide) produits par l'inférence-diagnostic.

Logique :
  1. Fusion mot-à-mot des trois modèles. Les phrases où LLaMA est désaligné
     (aligned=false ou nombre de mots différent) basculent en mode 2 modèles
     (CamemBERT + av2) plutôt que d'être perdues.
  2. Calcul des signaux par mot :
       - desaccord     : les top-1 des modèles présents diffèrent-ils ?
       - bio_illegal   : un I-X sans B-X du même concept avant, chez au moins
                         un modèle présent ?
       - concept_rare  : un concept UNSEEN/TO_REVIEW dans le top-1 (tous
                         modèles), ou dans le top-4 des CamemBERT avec une
                         proba >= seuil ?
  3. Agrégation vers la phrase, puis tri en groupes de priorité, chaque groupe
     trié par margin minimale croissante (margin = CamemBERT et av2 seulement,
     LLaMA causal génératif n'en fournit pas).
  4. Deux sorties séparées, car leur usage diffère :
       - phrases A RÉVISER (groupes 1 à 4) : CoNLL étendu à 4 colonnes
         (camembert, av2, llama, CORRECTION pré-remplie avec CamemBERT).
       - phrases à CONSENSUS (groupe 'reste') : CoNLL pur (mot + label), les
         trois modèles étant d'accord, une seule annotation suffit. Directement
         concaténable au corpus d'entraînement, sans révision humaine.
"""

import json
import argparse
import random
import os
from collections import Counter


# =========================
# Concepts prioritaires
# =========================
UNSEEN = {
    "sejour-nbLitBebe", "nombre-restaurant", "localisation", "nom-client",
    "nombreNonDigit-hotel", "localisation-pays", "hotel-etat",
    "localisation-codePostal",
}

TO_REVIEW = {
    "nom", "comparatif-temps", "command-dial", "rang", "temps-jour-mois",
    "comparatif", "hotel-etat-complet", "nombreNonDigit", "nombre-reservation",
    "paiement-methodeDePaiement", "nombre-chambre-disponible", "sejour-nbPersonne",
    "connectAttr", "chambre-standing",
}

CONCEPTS_PRIORITAIRES = UNSEEN | TO_REVIEW


# =========================
# Arguments
# =========================
parser = argparse.ArgumentParser()
parser.add_argument("--diag_camembert", type=str, required=True)
parser.add_argument("--diag_av2",       type=str, required=True)
parser.add_argument("--diag_llama",     type=str, required=True)
parser.add_argument("--out_path",       type=str, required=True,
                    help="Phrases à réviser : CoNLL étendu 4 colonnes, trié par priorité")
parser.add_argument("--out_consensus",  type=str, default=None,
                    help="Phrases à consensus fort : CoNLL pur (mot + label), "
                         "utilisables sans révision humaine")
parser.add_argument("--out_random",     type=str, default=None,
                    help="Baseline passif : N phrases tirées au hasard, pour "
                         "démontrer que le tri bat la sélection aléatoire")
parser.add_argument("--n_random",       type=int, default=1000,
                    help="Taille du baseline passif")
parser.add_argument("--rare_prob_min",  type=float, default=0.10,
                    help="Proba minimale pour qu'un concept rare hors top-1 compte")
parser.add_argument("--seed",           type=int, default=42,
                    help="Graine du tirage aléatoire du baseline passif")
args = parser.parse_args()


# =========================
# Lecture d'un fichier diag au format indenté (blocs séparés par ligne vide)
# =========================
def load_diag(path):
    """Charge un fichier diag indenté et retourne {phrase_id: entry}."""
    by_id = {}
    with open(path, "r", encoding="utf-8") as f:
        contenu = f.read()
    blocs = [b for b in contenu.split("\n\n") if b.strip()]
    for bloc in blocs:
        entry = json.loads(bloc)
        by_id[entry["phrase_id"]] = entry
    return by_id


diag_cam   = load_diag(args.diag_camembert)
diag_av2   = load_diag(args.diag_av2)
diag_llama = load_diag(args.diag_llama)

print(f"[INFO] camembert : {len(diag_cam)} phrases")
print(f"[INFO] av2       : {len(diag_av2)} phrases")
print(f"[INFO] llama     : {len(diag_llama)} phrases")

# Ordre de référence : les phrase_id de CamemBERT.
phrase_ids = sorted(diag_cam.keys())


# =========================
# Outils BIO / concepts
# =========================
def bio_illegal_flags(labels):
    """Prend la séquence de labels top-1 d'une phrase (un label par mot) et
    retourne une liste de booléens : True si le label crée une transition BIO
    invalide. Un I-X est illégal s'il ne suit pas un B-X ou un I-X du MÊME
    concept X. Tout le reste (B-*, O) est légal."""
    flags = []
    prev = "O"
    for lab in labels:
        illegal = False
        if lab.startswith("I-"):
            concept = lab[2:]
            if prev != f"B-{concept}" and prev != f"I-{concept}":
                illegal = True
        flags.append(illegal)
        prev = lab
    return flags


def concept_nu(label):
    """Retourne le concept sans préfixe B-/I- ('O' reste 'O')."""
    if label == "O":
        return "O"
    return label[2:] if (label.startswith("B-") or label.startswith("I-")) else label


def is_rare(label):
    """True si le concept nu du label appartient à la liste prioritaire."""
    return concept_nu(label) in CONCEPTS_PRIORITAIRES


def mot_touche_rare_camembert(top4, seuil):
    """Pour un CamemBERT : True si le top-1 est un concept rare (quelle que soit
    sa proba), OU si un concept rare apparaît ailleurs dans le top-4 avec une
    proba >= seuil. Le seuil évite de lever le flag pour des concepts présents
    en fin de top-4 à proba négligeable, ce qui le déclencherait partout."""
    if is_rare(top4[0][0]):
        return True
    for lbl, prob in top4[1:]:
        if prob is not None and is_rare(lbl) and prob >= seuil:
            return True
    return False


# =========================
# Fusion + calcul des signaux, phrase par phrase
# =========================
phrases = []
n_3models = 0
n_2models = 0

for pid in phrase_ids:
    e_cam = diag_cam[pid]
    e_av2 = diag_av2.get(pid)
    e_lla = diag_llama.get(pid)

    if e_av2 is None:
        print(f"[WARN] phrase_id {pid} absente de l'av2 → ignorée")
        continue

    mots_cam = e_cam["mots"]
    mots_av2 = e_av2["mots"]
    n_mots   = len(mots_cam)

    if len(mots_av2) != n_mots:
        print(f"[WARN] phrase_id {pid} : désalignement camembert/av2 → ignorée")
        continue

    # LLaMA est-il utilisable pour cette phrase ?
    # Trois conditions : présent, marqué aligned, et même nombre de mots.
    # On mémorise directement la liste des mots (ou None) plutôt qu'un booléen :
    # cela permet au vérificateur de type de savoir que mots_lla n'est pas None
    # dans les blocs qui l'utilisent.
    mots_lla = None
    if (e_lla is not None
            and e_lla.get("aligned", False)
            and len(e_lla["mots"]) == n_mots):
        mots_lla = e_lla["mots"]

    llama_ok = mots_lla is not None
    mode = "3_modeles" if llama_ok else "2_modeles"
    if llama_ok:
        n_3models += 1
    else:
        n_2models += 1

    # Séquences de labels top-1 par modèle présent
    seq_cam = [m["top4"][0][0] for m in mots_cam]
    seq_av2 = [m["top4"][0][0] for m in mots_av2]
    seqs = {"camembert": seq_cam, "av2": seq_av2}
    if mots_lla is not None:
        seqs["llama"] = [m["top4"][0][0] for m in mots_lla]

    # Drapeaux BIO par modèle, sur la séquence entière
    bio_flags = {mk: bio_illegal_flags(seq) for mk, seq in seqs.items()}

    # Signaux agrégés au niveau phrase
    has_desaccord   = False
    has_bio_illegal = False
    has_rare        = False
    margins_all     = []

    lignes = []  # une ligne par mot, pour la sortie

    for k in range(n_mots):
        mot = mots_cam[k]["mot"]

        lab_cam = seq_cam[k]
        lab_av2 = seq_av2[k]
        lab_lla = seqs["llama"][k] if llama_ok else "-"

        # Désaccord : sur les top-1 des modèles PRÉSENTS
        labels_presents = [lab_cam, lab_av2] + ([lab_lla] if llama_ok else [])
        if len(set(labels_presents)) > 1:
            has_desaccord = True

        # BIO illégal : chez au moins un modèle présent
        if any(bio_flags[mk][k] for mk in seqs.keys()):
            has_bio_illegal = True

        # Concept rare : top-4 des CamemBERT + top-1 de LLaMA
        if mot_touche_rare_camembert(mots_cam[k]["top4"], args.rare_prob_min):
            has_rare = True
        if mot_touche_rare_camembert(mots_av2[k]["top4"], args.rare_prob_min):
            has_rare = True
        if llama_ok and is_rare(lab_lla):
            has_rare = True

        # Margins : CamemBERT et av2 uniquement (LLaMA causal n'en a pas)
        for m in (mots_cam[k], mots_av2[k]):
            if m.get("margin") is not None:
                margins_all.append(m["margin"])

        lignes.append((mot, lab_cam, lab_av2, lab_lla))

    margin_min = min(margins_all) if margins_all else 1.0

    # Attribution du groupe de priorité
    if has_rare and (has_desaccord or has_bio_illegal):
        groupe, rang_groupe = "rare+signal", 1
    elif has_rare:
        groupe, rang_groupe = "rare", 2
    elif has_desaccord:
        groupe, rang_groupe = "desaccord", 3
    elif has_bio_illegal:
        groupe, rang_groupe = "bio_illegal", 4
    else:
        groupe, rang_groupe = "reste", 5

    phrases.append({
        "phrase_id":   pid,
        "phrase":      e_cam.get("phrase", " ".join(l[0] for l in lignes)),
        "groupe":      groupe,
        "rang_groupe": rang_groupe,
        "margin_min":  margin_min,
        "mode":        mode,
        "lignes":      lignes,
    })


print(f"\n[INFO] Phrases fusionnées : {len(phrases)}")
print(f"[INFO]   mode 3 modèles : {n_3models}")
print(f"[INFO]   mode 2 modèles : {n_2models} (LLaMA désaligné)")


# =========================
# Tri : groupe de priorité d'abord, puis margin minimale croissante
# =========================
phrases.sort(key=lambda p: (p["rang_groupe"], p["margin_min"]))

compte = Counter(p["groupe"] for p in phrases)
print("\n[INFO] Répartition par groupe :")
for g in ["rare+signal", "rare", "desaccord", "bio_illegal", "reste"]:
    print(f"[INFO]   {g:<14} : {compte.get(g, 0)}")


# =========================
# Écriture — phrases à réviser (CoNLL étendu, 4 colonnes)
# =========================
def ecrire_a_reviser(chemin, liste_phrases, avec_rang=True):
    """Écrit les phrases à réviser au format CoNLL étendu : lignes d'en-tête
    commentées (#) portant le contexte, puis une ligne par mot avec 4 colonnes
    séparées par des tabulations (camembert, av2, llama, CORRECTION). La colonne
    CORRECTION est pré-remplie avec la prédiction de CamemBERT : l'humain ne
    modifie que ce qui est faux. Une ligne vide sépare chaque phrase."""
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        for i, p in enumerate(liste_phrases, start=1):
            entete = f"# phrase_id={p['phrase_id']} | groupe={p['groupe']} | " \
                     f"margin_min={p['margin_min']:.4f} | mode={p['mode']}"
            if avec_rang:
                entete = f"# rang={i} | " + entete[2:]
            f.write(entete + "\n")
            f.write(f"# phrase: {p['phrase']}\n")
            f.write("# mot\tcamembert\tav2\tllama\tCORRECTION\n")
            for mot, lab_cam, lab_av2, lab_lla in p["lignes"]:
                f.write(f"{mot}\t{lab_cam}\t{lab_av2}\t{lab_lla}\t{lab_cam}\n")
            f.write("\n")


# =========================
# Écriture — phrases à consensus (CoNLL pur, 2 colonnes)
# =========================
def ecrire_consensus(chemin, liste_phrases):
    """Écrit les phrases à consensus au format CoNLL standard : mot + label
    séparés par une tabulation, une ligne vide entre les phrases. Comme les
    modèles prédisent tous la même chose, une seule colonne d'annotation suffit
    (on prend celle de CamemBERT, identique aux autres par définition du groupe).

    AUCUNE ligne d'en-tête commentée : le fichier doit être directement
    concaténable au corpus d'entraînement, dont le lecteur CoNLL interpréterait
    un '#' comme un token."""
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        for p in liste_phrases:
            for mot, lab_cam, _, _ in p["lignes"]:
                f.write(f"{mot}\t{lab_cam}\n")
            f.write("\n")


# On sépare les phrases à réviser (groupes 1 à 4) de celles à consensus fort
# (groupe 'reste'), car leur usage diffère : les premières demandent une
# révision humaine, les secondes sont exploitables telles quelles
# (pseudo-étiquetage fiable) pour le réentraînement.
a_reviser = [p for p in phrases if p["groupe"] != "reste"]
consensus = [p for p in phrases if p["groupe"] == "reste"]

ecrire_a_reviser(args.out_path, a_reviser, avec_rang=True)
print(f"\n[INFO] Phrases à réviser  → {args.out_path}")
print(f"[INFO] {len(a_reviser)} phrases, triées par priorité "
      f"(corriger les N premières)")

if args.out_consensus:
    ecrire_consensus(args.out_consensus, consensus)
    n_consensus_3m = sum(1 for p in consensus if p["mode"] == "3_modeles")
    print(f"[INFO] Phrases à consensus → {args.out_consensus}")
    print(f"[INFO] {len(consensus)} phrases où les modèles s'accordent "
          f"(dont {n_consensus_3m} en accord sur les 3 modèles)")


# =========================
# Baseline passif : N phrases tirées au hasard parmi celles à réviser.
# Sert de témoin pour prouver que le tri de l'active learning bat le hasard.
# =========================
if args.out_random:
    random.seed(args.seed)
    echantillon = random.sample(phrases, min(args.n_random, len(phrases)))
    ecrire_a_reviser(args.out_random, echantillon, avec_rang=False)
    print(f"[INFO] Baseline passif    → {args.out_random}")
    print(f"[INFO] {len(echantillon)} phrases tirées au hasard (seed={args.seed})")