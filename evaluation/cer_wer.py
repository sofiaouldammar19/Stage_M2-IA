"""
Analyse détaillée CER (Concept Error Rate) et WER (Word Error Rate) avec
backtrace Levenshtein : décompte substitutions / suppressions / insertions,
rapport par phrase et global, affichage ou sauvegarde dans un fichier texte.
"""

import argparse
from typing import List, Tuple, Dict

parser = argparse.ArgumentParser()
parser.add_argument("--pred",   type=str, required=True)
parser.add_argument("--ref",    type=str, required=True)
parser.add_argument("--output", type=str, default=None)
args = parser.parse_args()


# ── Chargement ────────────────────────────────────────────────────────────────

def load_conll(filepath: str) -> List[Tuple[List[str], List[str]]]:
    """Lit un fichier CoNLL token|label et retourne une liste de (mots, labels) par phrase."""
    sentences = []
    words, labels = [], []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if words:
                    sentences.append((words, labels))
                    words, labels = [], []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    words.append(parts[0])
                    labels.append(parts[1])
    if words:
        sentences.append((words, labels))
    return sentences


# ── Labels → concepts ─────────────────────────────────────────────────────────

def bio_to_concepts(labels: List[str]) -> List[str]:
    """
    Pour le fichier ref au format BIO : B-X ouvre, I-X continue, O ignore.
    ex: ["O","B-command-tache","I-command-tache","B-temps-mois"]
     → ["command-tache", "temps-mois"]
    """
    concepts = []
    current  = None
    for lab in labels:
        if lab == "O":
            current = None
        elif lab.startswith("B-"):
            current = lab[2:]
            concepts.append(current)
        elif lab.startswith("I-"):
            if current is None:
                current = lab[2:]
                concepts.append(current)
    return concepts


# ── Levenshtein avec backtrace ────────────────────────────────────────────────

def levenshtein_backtrace(ref: List[str], hyp: List[str]) -> Tuple[int, List]:
    """Calcule la distance de Levenshtein et retrace les opérations (equal/sub/ins/del) effectuées."""
    n, m = len(ref), len(hyp)
    dp   = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost     = 0 if ref[i-1] == hyp[j-1] else 1
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)

    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + (0 if ref[i-1] == hyp[j-1] else 1):
            ops.append(("equal" if ref[i-1] == hyp[j-1] else "sub", ref[i-1], hyp[j-1]))
            i -= 1; j -= 1
        elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
            ops.append(("ins", "", hyp[j-1]))
            j -= 1
        else:
            ops.append(("del", ref[i-1], ""))
            i -= 1
    ops.reverse()
    return dp[n][m], ops


# ── CER ───────────────────────────────────────────────────────────────────────

def compute_cer(ref_sents, hyp_sents) -> Dict:
    """Calcule le CER global et par phrase avec décompte sub/del/ins sur séquences de concepts."""
    total_err = total_ref = total_sub = total_del = total_ins = n_perfect = 0
    details = []

    for i, ((_, ref_lab), (_, hyp_lab)) in enumerate(zip(ref_sents, hyp_sents)):
        ref_c = bio_to_concepts(ref_lab)
        hyp_c = bio_to_concepts(hyp_lab)

        dist, ops = levenshtein_backtrace(ref_c, hyp_c)
        subs = [(r, h) for op, r, h in ops if op == "sub"]
        dels = [r      for op, r, h in ops if op == "del"]
        ins  = [h      for op, r, h in ops if op == "ins"]

        total_err += dist
        total_ref += len(ref_c)
        total_sub += len(subs)
        total_del += len(dels)
        total_ins += len(ins)
        if dist == 0:
            n_perfect += 1

        details.append({
            "idx": i, "ref_c": ref_c, "hyp_c": hyp_c,
            "subs": subs, "dels": dels, "ins": ins,
            "dist": dist, "n_ref": len(ref_c),
            "cer_phrase": 100.0 * dist / len(ref_c) if ref_c else 0.0,
        })

    return {
        "cer": 100.0 * total_err / total_ref if total_ref else 0.0,
        "total_err": total_err, "total_ref": total_ref,
        "total_sub": total_sub, "total_del": total_del, "total_ins": total_ins,
        "n_perfect": n_perfect, "details": details,
    }


# ── WER ───────────────────────────────────────────────────────────────────────

def compute_wer(ref_sents, hyp_sents) -> Dict:
    """Calcule le WER global et par phrase avec décompte sub/del/ins sur séquences de mots."""
    total_err = total_ref = total_sub = total_del = total_ins = n_perfect = n_diff = 0
    details = []

    for i, ((ref_w, _), (hyp_w, _)) in enumerate(zip(ref_sents, hyp_sents)):
        dist, ops = levenshtein_backtrace(ref_w, hyp_w)
        subs = [(r, h) for op, r, h in ops if op == "sub"]
        dels = [r      for op, r, h in ops if op == "del"]
        ins  = [h      for op, r, h in ops if op == "ins"]

        total_err += dist
        total_ref += len(ref_w)
        total_sub += len(subs)
        total_del += len(dels)
        total_ins += len(ins)
        if dist == 0:
            n_perfect += 1
        else:
            n_diff += 1

        details.append({
            "idx": i, "ref_w": ref_w, "hyp_w": hyp_w,
            "subs": subs, "dels": dels, "ins": ins,
            "dist": dist, "n_ref": len(ref_w),
            "wer_phrase": 100.0 * dist / len(ref_w) if ref_w else 0.0,
        })

    return {
        "wer": 100.0 * total_err / total_ref if total_ref else 0.0,
        "total_err": total_err, "total_ref": total_ref,
        "total_sub": total_sub, "total_del": total_del, "total_ins": total_ins,
        "n_perfect": n_perfect, "n_diff": n_diff, "details": details,
    }


# ── Erreurs par concept ───────────────────────────────────────────────────────

def concept_errors(details: List[Dict]) -> Dict:
    """Agrège les substitutions, suppressions et insertions de concepts sur toutes les phrases."""
    subs, dels, ins = {}, {}, {}
    for d in details:
        for r, h in d["subs"]:
            subs[f"{r} → {h}"] = subs.get(f"{r} → {h}", 0) + 1
        for r in d["dels"]:
            dels[r] = dels.get(r, 0) + 1
        for h in d["ins"]:
            ins[h] = ins.get(h, 0) + 1
    return {"subs": subs, "dels": dels, "ins": ins}


# ── Rapport ───────────────────────────────────────────────────────────────────

def print_report(cer, wer, errors, n, out=None):
    """Formate et affiche le rapport CER/WER global, puis les 10 premières phrases erronées."""
    lines = []
    a = lines.append

    a("=" * 60)
    a("RAPPORT CER / WER")
    a("=" * 60)
    a(f"\nNombre de phrases : {n}")

    a("\n── CER (Concept Error Rate) ──────────────────────────────")
    a(f"  CER            : {cer['cer']:.2f}%")
    a(f"  Erreurs        : {cer['total_err']} / {cer['total_ref']} concepts")
    a(f"  Substitutions  : {cer['total_sub']}")
    a(f"  Suppressions   : {cer['total_del']}")
    a(f"  Insertions     : {cer['total_ins']}")
    a(f"  Phrases parfaites : {cer['n_perfect']} / {n} ({100*cer['n_perfect']/n:.1f}%)")

    a("\n── WER (Word Error Rate) ─────────────────────────────────")
    a(f"  WER            : {wer['wer']:.2f}%")
    a(f"  Erreurs        : {wer['total_err']} / {wer['total_ref']} mots")
    a(f"  Substitutions  : {wer['total_sub']}")
    a(f"  Suppressions   : {wer['total_del']}")
    a(f"  Insertions     : {wer['total_ins']}")
    a(f"  Phrases identiques  : {wer['n_perfect']} / {n} ({100*wer['n_perfect']/n:.1f}%)")
    a(f"  Phrases différentes : {wer['n_diff']} / {n} ({100*wer['n_diff']/n:.1f}%)")

    a("\n── Phrases avec mots différents (WER > 0, 10 premiers) ──")
    diff = [d for d in wer["details"] if d["dist"] > 0]
    a(f"  {len(diff)} phrases concernées")
    for d in diff[:10]:
        a(f"\n  [Phrase {d['idx']+1}] WER phrase = {d['wer_phrase']:.1f}%")
        a(f"  REF : {' '.join(d['ref_w'])}")
        a(f"  HYP : {' '.join(d['hyp_w'])}")
        if d["subs"]: a(f"  SUB : {d['subs']}")
        if d["dels"]: a(f"  DEL : {d['dels']}")
        if d["ins"]:  a(f"  INS : {d['ins']}")

    a("\n── Phrases avec CER > 0 (10 premières) ──────────────────")
    cerr = [d for d in cer["details"] if d["dist"] > 0]
    a(f"  {len(cerr)} phrases concernées")
    for d in cerr[:10]:
        a(f"\n  [Phrase {d['idx']+1}] CER phrase = {d['cer_phrase']:.1f}%")
        a(f"  REF concepts : {d['ref_c']}")
        a(f"  HYP concepts : {d['hyp_c']}")
        if d["subs"]: a(f"  SUB : {d['subs']}")
        if d["dels"]: a(f"  DEL : {d['dels']}")
        if d["ins"]:  a(f"  INS : {d['ins']}")

    a("\n" + "=" * 60)

    report = "\n".join(lines)
    print(report)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n[RAPPORT] → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ref_sents = load_conll(args.ref)
    hyp_sents = load_conll(args.pred)

    print(f"[INFO] {len(ref_sents)} phrases ref | {len(hyp_sents)} phrases pred")

    if len(ref_sents) != len(hyp_sents):
        n = min(len(ref_sents), len(hyp_sents))
        print(f"[WARN] Nombre différent → troncature à {n} phrases")
        ref_sents = ref_sents[:n]
        hyp_sents = hyp_sents[:n]

    cer = compute_cer(ref_sents, hyp_sents)
    wer = compute_wer(ref_sents, hyp_sents)
    err = concept_errors(cer["details"])

    print_report(cer, wer, err, len(ref_sents), out=args.output)