"""
Normalise les phrases synthétiques (*_kept_dedup.txt) pour les rendre compatibles
avec le registre oral de MEDIA : conversion des chiffres en lettres (heures, codes
postaux, euros, ordinaux, codes alphanumériques), séparation des mots collés aux
chiffres, suppression de la numérotation, gestion des apostrophes clitiques et
nettoyage de la ponctuation. L'ordre des étapes dans normalize() est critique.
Produit des fichiers *_kept_dedup_norm.txt.
"""

import argparse
import os
import re
import glob
from num2words import num2words

# ── Clitiques ─────────────────────────────────────────────────────────
CLITICS = [
    "qu", "c", "j", "m", "t", "s", "l", "d", "n",
    "lorsqu", "puisqu", "quoiqu", "jusque", "jusqu",
]

# ── Superscripts unicode → ASCII (6ᵉ, 1ᵉʳ, etc.) ─────────────────────
_SUPERSCRIPT_MAP = str.maketrans({
    '\u00b2': '2', '\u00b3': '3', '\u00b9': '1',
    '\u2070': '0', '\u2074': '4', '\u2075': '5',
    '\u2076': '6', '\u2077': '7', '\u2078': '8', '\u2079': '9',
    '\u1d49': 'e', '\u02b3': 'r', '\u2071': 'i',
})

# ─────────────────────────────────────────────────────────────────────
# PATTERNS
# ─────────────────────────────────────────────────────────────────────

# Numérotation début de ligne : "1. ", "2- ", "a) "
_PAT_NUMBERING = re.compile(r"^\s*(\d+[\.\-\)]\s+|[a-zA-Z][\.\-\)]\s+)")

# Heures : 14h30, 14h, 8:00
_PAT_HOUR = re.compile(
    r"\b(\d{1,2})[hH](\d{2})\b"   # 14h30
    r"|\b(\d{1,2})[hH]\b"         # 14h
    r"|\b(\d{1,2}):(\d{2})\b"     # 14:30
)

# Codes postaux : exactement 5 chiffres
_PAT_POSTAL = re.compile(r"\b(\d{5})\b")

# Euros
_PAT_EURO_SYM  = re.compile(r"(\d+)\s*€")
_PAT_EURO_WORD = re.compile(r"(\d+)\s+euros")

# Ordinaux : 1er, 2ème, 6e — 'er' avant 'e' pour éviter collision
_PAT_ORDINAL = re.compile(r"\b(\d+)(er|ème|eme|ième|ieme|e)\b", re.IGNORECASE)

# Tokens chiffres + x (codes postaux partiels : 7500x, 33xxxx)
# Doit contenir au moins un chiffre ET au moins un x
_PAT_X_DIGITS = re.compile(r"\b(?=[0-9x]*\d)(?=[0-9x]*[xX])[0-9xX]+\b")

# Mot long (≥4 chars accent inclus) accolé à des chiffres : hôtel2024
# Seuil 4 : évite de splitter les codes courts kil, abc, rsf
_PAT_WORD_NUM = re.compile(
    r"([a-zA-Zàâäéèêëîïôùûüçœæ]{4,})(\d+)", re.IGNORECASE
)
_PAT_NUM_WORD = re.compile(
    r"(\d+)([a-zA-Zàâäéèêëîïôùûüçœæ]{4,})", re.IGNORECASE
)

# Tokens alphanumériques mixtes (codes, autoroutes, chambres)
# Au moins une lettre ASCII ET un chiffre — appliqué après split_word_digits
_PAT_ALPHANUM = re.compile(
    r"\b(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]+\b", re.IGNORECASE
)

# Catch-all : entiers restants
_PAT_NUMBER = re.compile(r"\b\d+\b")

# Ponctuation
_PAT_PUNCT = re.compile(r"[;:«»\"\(\)\[\]\.{}_\-]")

# Caractères hors alphabet FR attendu
_PAT_EXOTIC = re.compile(
    r"[^\x00-\x7FàâäéèêëîïôùûüçœæÀÂÄÉÈÊËÎÏÔÙÛÜÇŒÆ\s''\-]"
)


# ─────────────────────────────────────────────────────────────────────
# DÉTECTION (stats / logging uniquement — ne conditionne pas le pipeline)
# ─────────────────────────────────────────────────────────────────────
def detect_patterns(text):
    """Retourne un dict de comptages de patterns détectés dans text, utilisé uniquement pour les stats."""
    return {
        "numbering": bool(_PAT_NUMBERING.match(text)),
        "hours":     len(_PAT_HOUR.findall(text)),
        "postal":    len(_PAT_POSTAL.findall(text)),
        "euros":     len(_PAT_EURO_SYM.findall(text)) +
                     len(_PAT_EURO_WORD.findall(text)),
        "ordinals":  len(_PAT_ORDINAL.findall(text)),
        "x_digits":  len(_PAT_X_DIGITS.findall(text)),
        "word_num":  len(_PAT_WORD_NUM.findall(text)) +
                     len(_PAT_NUM_WORD.findall(text)),
        "alphanum":  len(_PAT_ALPHANUM.findall(text)),
        "numbers":   len(_PAT_NUMBER.findall(text)),
        "exotic":    bool(_PAT_EXOTIC.search(text)),
    }


# ─────────────────────────────────────────────────────────────────────
# CONVERSIONS
# ─────────────────────────────────────────────────────────────────────
def normalize_superscripts(text):
    """6ᵉ → 6e, 1ᵉʳ → 1er"""
    return text.translate(_SUPERSCRIPT_MAP)


def remove_numbering(text):
    """Supprime la numérotation en début de ligne ('1. ', '2- ', 'a) ')."""
    return _PAT_NUMBERING.sub("", text)


def split_word_digits(text):
    """
    hôtel2024 → hôtel 2024
    marseille13 → marseille 13
    Seuil ≥4 chars pour ne pas toucher kil, abc, rsf (codes courts).
    """
    text = _PAT_WORD_NUM.sub(r"\1 \2", text)
    text = _PAT_NUM_WORD.sub(r"\1 \2", text)
    return text


def convert_x_digits(text):
    """
    Supprime les x et convertit les chiffres restants comme un nombre entier.
    7500x  → sept mille cinq cents
    33xxxx → trente-trois
    3x5    → trente-cinq
    Si aucun chiffre ne reste : supprime le token.
    """
    def _handle(m):
        digits = re.sub(r"[xX]", "", m.group(0))
        if not digits:
            return ""
        return num2words(int(digits), lang="fr")   # ← nombre entier, pas digit par digit
    return _PAT_X_DIGITS.sub(_handle, text)


def convert_hours(text):
    """
    14h30 / 14H30 → quatorze heures trente
    8h / 8h00     → huit heures
    14:30         → quatorze heures trente
    """
    def _fmt(h, m):
        h_str = num2words(int(h), lang="fr")
        return (h_str + " heures") if int(m) == 0 \
            else (h_str + " heures " + num2words(int(m), lang="fr"))

    text = re.sub(
        r"\b(\d{1,2})[hH](\d{2})\b",
        lambda m: _fmt(m.group(1), m.group(2)), text
    )
    text = re.sub(
        r"\b(\d{1,2})[hH]\b",
        lambda m: num2words(int(m.group(1)), lang="fr") + " heures", text
    )
    text = re.sub(
        r"\b(\d{1,2}):(\d{2})\b",
        lambda m: _fmt(m.group(1), m.group(2)), text
    )
    return text


def convert_postal(text):
    """
    33000 → trente-trois mille
    75001 → soixante-quinze mille un
    06000 → six mille  (zéro initial perdu, correct à l'oral)
    """
    return _PAT_POSTAL.sub(
        lambda m: num2words(int(m.group(1)), lang="fr"), text
    )


def convert_euros(text):
    """Convertit les montants en euros (symbole ou mot) en lettres : 50€ → cinquante euros."""
    text = _PAT_EURO_SYM.sub(
        lambda m: num2words(int(m.group(1)), lang="fr") + " euros", text
    )
    text = _PAT_EURO_WORD.sub(
        lambda m: num2words(int(m.group(1)), lang="fr") + " euros", text
    )
    return text


def convert_ordinals(text):
    """
    1er → premier, 2ème → deuxième, 16e → seizième
    Fonctionne aussi sur de grands nombres.
    """
    return _PAT_ORDINAL.sub(
        lambda m: num2words(int(m.group(1)), lang="fr", to="ordinal"),
        text
    )


def spell_alphanum_code(token):
    """
    Blocs de lettres gardés groupés, blocs de chiffres convertis en nombre.
    abc123  → abc cent vingt-trois
    a40     → a quarante
    rsf125  → rsf cent vingt-cinq
    kil0166 → kil cent soixante-six
    zh2541  → zh deux mille cinq cent quarante et un
    t2      → t deux
    a7      → a sept
    """
    parts = re.findall(r"[a-z]+|\d+", token.lower())
    result = []
    for part in parts:
        if part.isalpha():
            result.append(part)                             # lettres groupées
        else:
            result.append(num2words(int(part), lang="fr")) # nombre entier
    return " ".join(result)


def convert_alphanum_codes(text):
    """Applique spell_alphanum_code sur tous les tokens alphanumériques mixtes du texte."""
    return _PAT_ALPHANUM.sub(lambda m: spell_alphanum_code(m.group(0)), text)


def convert_numbers(text):
    """Catch-all : tout entier restant → nombre en lettres."""
    return _PAT_NUMBER.sub(
        lambda m: num2words(int(m.group(0)), lang="fr"), text
    )


def split_apostrophes(text):
    """Normalise les apostrophes typographiques et sépare les clitiques de leur mot suivant."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    pattern = re.compile(
        r"\b(" + "|".join(sorted(CLITICS, key=len, reverse=True)) + r")'(\w)",
        re.IGNORECASE,
    )
    return pattern.sub(r"\1' \2", text)


def remove_punctuation(text):
    """Retire la ponctuation finale, les virgules hors contexte numérique, et la ponctuation interne."""
    text = text.rstrip(".?!…")
    text = re.sub(r"(?<!\d),(?!\d)", " ", text)
    text = _PAT_PUNCT.sub(" ", text)
    return text


def clean_spaces(text):
    """Collapse les espaces multiples et retire les espaces de début/fin."""
    return re.sub(r"\s+", " ", text).strip()


# ─────────────────────────────────────────────────────────────────────
# PIPELINE — ordre critique
# ─────────────────────────────────────────────────────────────────────
def normalize(line):
    """Applique séquentiellement les 14 étapes de normalisation sur une phrase ; l'ordre est critique."""
    # 0. Superscripts unicode → ASCII (6ᵉ → 6e, 1ᵉʳ → 1er)
    line = normalize_superscripts(line)

    # 1. Suppression numérotation début de ligne
    line = remove_numbering(line)

    # 2. Minuscules
    line = line.lower()

    # 3. Séparation mot long + chiffres (hôtel2024 → hôtel 2024)
    #    Seuil ≥4 chars : kil/abc/rsf non touchés ici
    line = split_word_digits(line)

    # 4. Codes partiels x+chiffres (7500x → sept mille cinq cents)
    #    Avant postal pour éviter collision sur 5 chiffres avec x
    line = convert_x_digits(line)

    # 5. Heures (avant nombres : évite que 14 soit converti avant h30)
    line = convert_hours(line)

    # 6. Codes postaux 5 chiffres (avant nombres génériques)
    line = convert_postal(line)

    # 7. Euros
    line = convert_euros(line)

    # 8. Ordinaux (après superscripts : 6ᵉ → 6e → seizième)
    line = convert_ordinals(line)

    # 9. Codes alphanumériques mixtes (a7, t2, abc123, kil0166)
    #    Après ordinaux pour ne pas capturer 16e avant sa conversion
    line = convert_alphanum_codes(line)

    # 10. Catch-all : tous les entiers restants (chambres, dossiers, etc.)
    line = convert_numbers(line)

    # 11. Apostrophes
    line = split_apostrophes(line)

    # 12. Ponctuation
    line = remove_punctuation(line)

    # 13. Nettoyage espaces
    line = clean_spaces(line)

    return line


# ─────────────────────────────────────────────────────────────────────
# TRAITEMENT FICHIER
# ─────────────────────────────────────────────────────────────────────
def normalize_file(input_path, output_path):
    """Normalise toutes les phrases d'un fichier et écrit le résultat, avec stats sur les patterns détectés."""
    with open(input_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    normalized = []
    stats = {"exotic": 0, "alphanum": 0, "x_digits": 0}

    for line in lines:
        flags = detect_patterns(line)
        if flags["exotic"]:    stats["exotic"]   += 1
        if flags["alphanum"]:  stats["alphanum"]  += flags["alphanum"]
        if flags["x_digits"]:  stats["x_digits"]  += flags["x_digits"]
        norm = normalize(line)
        if norm:
            normalized.append(norm)

    with open(output_path, "w", encoding="utf-8") as f:
        for line in normalized:
            f.write(line + "\n")

    print(
        f"[INFO] {len(lines):>6} → {len(normalized):>6} phrases | "
        f"exotic: {stats['exotic']} | "
        f"alphanum: {stats['alphanum']} | "
        f"x_digits: {stats['x_digits']} | "
        f"{os.path.basename(output_path)}"
    )
    return len(lines), len(normalized)


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────
def main():
    """Détecte tous les fichiers correspondant au pattern dans input_dir et les normalise en batch."""
    parser = argparse.ArgumentParser(
        description="Normalisation corpus synthétiques MEDIA"
    )
    parser.add_argument("--input_dir",  required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--pattern",    default="*_kept_dedup.txt")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))

    if not files:
        print(f"[ERROR] Aucun fichier trouvé : {args.pattern}")
        return

    print(f"[INFO] {len(files)} fichier(s) détecté(s)")
    total_in = total_out = 0
    for fpath in files:
        out_name = os.path.basename(fpath).replace(
            "_kept_dedup.txt", "_kept_dedup_norm.txt"
        )
        n_in, n_out = normalize_file(
            fpath, os.path.join(args.output_dir, out_name)
        )
        total_in  += n_in
        total_out += n_out

    print(f"\n[RÉCAP] {total_in} → {total_out} phrases normalisées")


if __name__ == "__main__":
    main()