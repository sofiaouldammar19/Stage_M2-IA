"""
Trace, pour chaque modèle, un nuage de points concept par concept :
  - abscisse : train_count (nombre d'occurrences dans le corpus d'apprentissage)
  - ordonnée : CER_raw
  - un rond par couple (concept, split), marqueur distinct pour dev et test
Deux droites de seuil délimitent quatre quadrants : au-dessus de --seuil_cer les
concepts mal prédits, à gauche de --seuil_rare les concepts rares. Les concepts
situés dans l'un de ces deux domaines sont annotés de leur nom ; les autres restent
tracés sans étiquette, comme contexte de la distribution.
L'abscisse est en symlog afin que les concepts à train_count = 0 (absents du
concept_csv) restent plaçables, une échelle log pure rejetant le zéro.
Le placement des étiquettes est anti-collision : plusieurs concepts pouvant occuper
des coordonnées identiques, un offset constant les superposerait.
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")          # backend sans affichage, obligatoire sur nœud de calcul
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox


# Colonnes sans lesquelles la figure est vide. Leur absence signale un CSV produit
# par une autre version d'error_profiling.py, ou un mauvais chemin.
COLONNES_REQUISES = ["concept", "train_count", "CER_raw_dev", "CER_raw_test"]

# Décalages candidats en points typographiques, essayés dans l'ordre. Les premiers
# sont proches du point, les suivants s'en éloignent progressivement : une étiquette
# n'est déplacée loin que si toutes les positions proches sont déjà occupées.
OFFSETS_CANDIDATS = [
    (0, 8), (0, -14), (12, 6), (-12, 6), (12, -12), (-12, -12),
    (0, 22), (0, -28), (22, 20), (-22, 20), (22, -26), (-22, -26),
    (0, 36), (0, -42), (34, 34), (-34, 34), (34, -40), (-34, -40),
    (0, 50), (0, -56), (46, 48), (-46, 48),
]

# Au-delà de ce déplacement, l'étiquette n'est plus visuellement rattachable à son
# point : une ligne de rappel devient nécessaire.
SEUIL_LIGNE_RAPPEL = 20.0


def parse_args():
    """Parse les arguments : CSV d'entrée, noms de modèles associés, seuils, dossier de sortie."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", nargs="+", required=True,
                        help="Chemins des CSV error_profiles, un par modèle")
    parser.add_argument("--noms", nargs="+", required=True,
                        help="Noms des modèles, dans le même ordre que --csv")
    parser.add_argument("--seuil_cer", type=float, default=0.25,
                        help="Seuil de CER au-dessus duquel un concept est dit mal prédit")
    parser.add_argument("--seuil_rare", type=int, default=10,
                        help="Seuil de train_count en dessous duquel un concept est dit rare")
    parser.add_argument("--output_dir", required=True,
                        help="Dossier de sortie des figures")
    return parser.parse_args()


def parse_float(valeur):
    """Convertit un champ CSV en float, ou None si le champ est vide ou vaut None."""
    if valeur is None:
        return None
    valeur = valeur.strip()
    if valeur == "" or valeur == "None":
        return None
    return float(valeur)


def parse_int(valeur):
    """
    Convertit un champ CSV en int, ou 0 si le champ est vide.

    Un train_count vide correspond aux concepts absents du concept_profiles.csv
    (localisation, nombre-restaurant, sejour-nbLitBebe). Leur train_count réel est
    bien 0 : ils n'apparaissent jamais en apprentissage. Les convertir en 0 les place
    donc au bon endroit sur l'axe, et non à une position arbitraire.
    """
    if valeur is None:
        return 0
    valeur = valeur.strip()
    if valeur == "" or valeur == "None":
        return 0
    return int(valeur)


def load_error_profiles(path):
    """
    Charge un CSV error_profiles et retourne la liste de ses lignes sous forme de dicts.

    L'encodage utf-8-sig retire un éventuel BOM. Sans lui, la première colonne serait
    nommée '\ufeffconcept' et introuvable par row.get("concept").

    La vérification des en-têtes est indispensable : csv.DictReader ne signale jamais
    une colonne absente, et row.get() renvoie alors la valeur par défaut. Un CSV au
    mauvais schéma produirait donc une figure vide, sans la moindre exception.
    """
    with open(path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        entetes = reader.fieldnames or []

    manquantes = [c for c in COLONNES_REQUISES if c not in entetes]
    if manquantes:
        raise ValueError(
            f"{path} : colonnes absentes {manquantes}\n"
            f"En-têtes trouvés : {entetes}"
        )
    return rows


def extraire_points(rows, split):
    """
    Extrait les triplets (train_count, CER_raw, concept) d'un split donné.

    Les concepts dont CER_raw est vide sont écartés : ce sont ceux dont total_ref = 0
    sur ce split, pour lesquels le ratio n'est pas défini. Les tracer à une ordonnée
    quelconque reviendrait à inventer une valeur.
    """
    xs, ys, noms = [], [], []
    for row in rows:
        cer = parse_float(row.get(f"CER_raw_{split}", ""))
        if cer is None:
            continue
        xs.append(parse_int(row.get("train_count", "")))
        ys.append(cer)
        noms.append(row.get("concept", "").strip())
    return xs, ys, noms


def placer_etiquettes(ax, etiquettes, tous_les_points):
    """
    Place les étiquettes en évitant les collisions mutuelles et les collisions avec
    les points tracés.

    Algorithme glouton : les étiquettes sont traitées par ordonnée décroissante, ordre
    déterministe indispensable pour que deux exécutions produisent la même figure.
    Pour chacune, les offsets d'OFFSETS_CANDIDATS sont essayés dans l'ordre et le
    premier libre est retenu. Le test de collision se fait en coordonnées d'affichage,
    seul repère où l'encombrement réel d'un texte est mesurable — en coordonnées de
    données, la largeur d'une étiquette dépendrait de l'échelle symlog et n'aurait
    aucun sens constant.

    fig.canvas.draw() est requis avant tout appel : sans renderer, get_window_extent()
    ne peut pas mesurer un texte. L'appel doit aussi suivre tight_layout(), qui déplace
    les axes et invalide donc les coordonnées d'affichage calculées avant lui.

    etiquettes      : liste de (x, y, texte, couleur)
    tous_les_points : liste de (x, y) de tous les points tracés, étiquetés ou non
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # Les points eux-mêmes sont des obstacles : une étiquette posée sur un rond
    # masquerait la donnée qu'elle est censée désigner.
    boites_occupees = []
    for x, y in tous_les_points:
        px, py = ax.transData.transform((x, y))
        boites_occupees.append(Bbox.from_bounds(px - 4, py - 4, 8, 8))

    n_deplacees = 0
    for x, y, texte, couleur in sorted(etiquettes, key=lambda e: -e[1]):
        retenu = None
        for dx, dy in OFFSETS_CANDIDATS:
            t = ax.annotate(texte, (x, y),
                            xytext=(dx, dy), textcoords="offset points",
                            ha="center", va="bottom",
                            fontsize=6.5, color=couleur, zorder=4)
            bb = t.get_window_extent(renderer=renderer)
            # expanded() ajoute une marge : deux étiquettes qui se touchent exactement
            # restent illisibles même sans recouvrement strict.
            bb_marge = bb.expanded(1.10, 1.35)
            if not any(bb_marge.overlaps(autre) for autre in boites_occupees):
                retenu = (t, bb_marge, dx, dy)
                break
            t.remove()

        # Aucun offset libre : l'étiquette est posée au dernier candidat plutôt
        # qu'omise. Un concept manquant serait une perte d'information ; un
        # chevauchement résiduel reste lisible en zoomant.
        if retenu is None:
            dx, dy = OFFSETS_CANDIDATS[-1]
            t = ax.annotate(texte, (x, y),
                            xytext=(dx, dy), textcoords="offset points",
                            ha="center", va="bottom",
                            fontsize=6.5, color=couleur, zorder=4)
            retenu = (t, t.get_window_extent(renderer=renderer).expanded(1.10, 1.35), dx, dy)

        t, bb_marge, dx, dy = retenu
        boites_occupees.append(bb_marge)

        if (dx ** 2 + dy ** 2) ** 0.5 > SEUIL_LIGNE_RAPPEL:
            n_deplacees += 1
            t.set_arrowprops = None
            t.arrow_patch = None
            # Réinstancier avec une ligne de rappel : arrowprops n'est pas modifiable
            # après coup sur une Annotation existante.
            t.remove()
            ax.annotate(texte, (x, y),
                        xytext=(dx, dy), textcoords="offset points",
                        ha="center", va="bottom",
                        fontsize=6.5, color=couleur, zorder=4,
                        arrowprops=dict(arrowstyle="-", color=couleur,
                                        lw=0.4, alpha=0.5,
                                        shrinkA=0, shrinkB=2))

    print(f"[INFO]   {len(etiquettes)} étiquettes placées, dont {n_deplacees} avec ligne de rappel")


def tracer_modele(rows, nom_modele, seuil_cer, seuil_rare, output_path):
    """
    Trace et sauvegarde le nuage de points d'un modèle.

    Un concept présent en dev et en test produit deux ronds, donc deux étiquettes.
    C'est délibéré : l'écart vertical entre les deux ronds d'un même concept mesure
    l'instabilité de son CER d'un split à l'autre, laquelle est d'autant plus forte
    que total_ref est petit. Fusionner les deux splits masquerait cette information.
    """
    # dpi fixé à la création : les extents de texte sont mesurés dans le renderer de
    # la figure. Si savefig utilisait un dpi différent, le placement calculé ici ne
    # correspondrait pas au rendu final.
    fig, ax = plt.subplots(figsize=(15, 9), dpi=200)

    styles = [
        ("dev",  "o", "#4c72b0"),
        ("test", "^", "#c44e52"),
    ]

    etiquettes      = []
    tous_les_points = []

    for split, marqueur, couleur in styles:
        xs, ys, noms = extraire_points(rows, split)
        ax.scatter(xs, ys, marker=marqueur, s=55, c=couleur,
                   alpha=0.7, edgecolors="white", linewidths=0.6,
                   label=split, zorder=3)
        tous_les_points.extend(zip(xs, ys))

        # Annotation restreinte aux deux domaines d'intérêt : mal prédits (au-dessus
        # du seuil de CER) ou rares (à gauche du seuil de rareté). Annoter les 76
        # concepts des deux splits produirait 152 étiquettes chevauchantes.
        for x, y, nom in zip(xs, ys, noms):
            if y >= seuil_cer or x < seuil_rare:
                etiquettes.append((x, y, nom, couleur))

    # Garde-fou — aucun point tracé signale un CSV au bon schéma mais vide de valeurs
    # exploitables. La figure produite serait des axes nus.
    if len(tous_les_points) == 0:
        raise ValueError(f"{nom_modele} : aucun point exploitable (tous les CER_raw sont vides)")

    # linthresh=1 : l'intervalle [0, 1] est linéaire, le reste logarithmique.
    # Sans cela, les train_count = 0 seraient purement et simplement omis du tracé.
    ax.set_xscale("symlog", linthresh=1)

    ax.axhline(seuil_cer, color="black", linestyle="--", linewidth=1,
               alpha=0.6, zorder=2, label=f"seuil cer = {seuil_cer}")
    ax.axvline(seuil_rare, color="grey", linestyle=":", linewidth=1,
               alpha=0.8, zorder=2, label=f"seuil rareté = {seuil_rare} occurrences")

    ax.set_xlabel("nombre d'occurrences dans le corpus d'apprentissage (échelle symlog)")
    ax.set_ylabel("cer par concept")
    ax.set_title(f"cer par concept en fonction de la fréquence en apprentissage — {nom_modele}")
    ax.set_ylim(bottom=-0.08)
    ax.grid(True, alpha=0.25, linestyle=":", zorder=1)
    ax.legend(loc="upper right", framealpha=0.9)

    # tight_layout AVANT le placement : il repositionne les axes, donc modifie la
    # transformation données -> affichage sur laquelle repose l'anti-collision.
    fig.tight_layout()
    placer_etiquettes(ax, etiquettes, tous_les_points)

    fig.savefig(output_path)
    plt.close(fig)
    print(f"[INFO] Figure sauvegardée : {output_path}")


if __name__ == "__main__":
    args = parse_args()

    if len(args.csv) != len(args.noms):
        raise ValueError(
            f"--csv contient {len(args.csv)} chemins mais --noms contient "
            f"{len(args.noms)} noms : l'appariement est positionnel"
        )

    os.makedirs(args.output_dir, exist_ok=True)

    for chemin, nom in zip(args.csv, args.noms):
        rows = load_error_profiles(chemin)
        if len(rows) == 0:
            raise ValueError(f"{chemin} : 0 ligne chargée")
        print(f"[INFO] {nom} : {len(rows)} concepts chargés depuis {chemin}")

        sortie = os.path.join(args.output_dir, f"cer_frequence_{nom}.png")
        tracer_modele(rows, nom, args.seuil_cer, args.seuil_rare, sortie)