"""Score a stage-1 run against the hand-labelled gold set.

The run must be made on the gold posts in gold order, so that row_id == gold_no:
  python simple_symptom_finder.py --input gold_input.csv --output candidates.csv
  python score_gold.py candidates.csv --candidates          # script 1 alone: no filters
  python drug_attribution.py --input gold_input.csv --candidates candidates.csv --debug \
      --output kept.csv --rejected-output rejected.csv
  python score_gold.py kept.csv rejected.csv [--judged earlier_scored_run.csv]
  python score_gold.py kept.csv rejected.csv --positional --ablate   # each filter check off / alone

gold_input.csv is the subset rows of gold_set_200.csv, in the same order
(python score_gold.py --make-input gold_input.csv writes it).

Reports:
  candidate recall  - gold mentions with any MedDRA-coded candidate (kept or rejected) whose
                      text shares a content word with the gold span
  final             - kept mentions matched to gold spans the same way; side-effect precision,
                      precision counting intended effects, and recall. Kept mentions that match
                      no gold span are listed (with an earlier hand judgement when --judged has one).
Matching (default): a flagged mention matches a gold span when their texts share a content word
(stop words and words of 1-2 letters are ignored; words are cut to 5 letters, so "pounds" =
"pound"). The MedDRA term is not checked. --pt-match also requires the PT to agree with the
gold PT (pt_agrees: same PT, same HLT and direction, RELATED_PTS, or a shared whole word with
the same direction). It is approximate; the listings show every match.
--positional: a flagged mention matches only where it overlaps the gold span's place in the
post (curly/straight quotes, case and the annotators' "a / b", "a ... b", "a (note)" shorthand
are handled; all 92 gold mentions are found). Stricter: no matches through a shared word in
another sentence.
"""
import argparse
import os
import re

import pandas as pd
from spacy.lang.en.stop_words import STOP_WORDS

GOLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold", "gold_set_200.csv")
SUBSET = "glp1_single_drug_5pct_subset.csv"
COLS = {"side": "gold_side_effects", "intended": "gold_intended_effects"}


def gold_items(cell):
    """'span [PT]; span [PT]' -> [(span, PT)]"""
    return [(m.group(1).strip(" ;/"), m.group(2))
            for m in re.finditer(r"([^;\[]+)\[([^\]]+)\]", cell or "")]


def words(text):
    out = set()
    for w in re.findall(r"[a-z]+|\d+", str(text).lower()):
        if (len(w) > 2 or w.isdigit()) and w not in STOP_WORDS:
            out.add(w[:5])  # crude stem: "pounds"/"pound", "nauseous"/"nausea"
    return out


def matches(cands, span):
    sw = words(span)
    return [c for c in cands if words(c["symptom_text"]) & sw]


# Gold labels use straight quotes; Reddit posts often curly ones (don’t, “like”).
QUOTES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "“": '"',
                        "”": '"'})


def _norm(text):
    """Lowercase with curly quotes made straight; keeps the length, so offsets still hold."""
    out = str(text).translate(QUOTES)
    low = out.lower()
    return low if len(low) == len(out) else out


def gold_pieces(span):
    """The pieces of a gold span that are written in the post. Annotators use shorthand:
    "a / b" (two places), "a ... b" (words left out), "a (note)" (their own note, never in
    the post; it may name nearby text: "helped a lot (binge eating)"). Returns (main pieces,
    note pieces)."""
    notes = re.findall(r"\(([^)]*)\)", span)
    text = re.sub(r"\([^)]*\)", " ", span)
    split = lambda s: [p.strip(" .,;:") for p in re.split(r"\s+/\s+|\.\.\.|…", s)
                       if p.strip(" .,;:")]
    return split(text), [p for n in notes for p in split(n)]


def locate(body, span):
    """Character ranges [(start, end)] where a gold span's pieces occur in its post: quote
    and case differences ignored, any run of whitespace matches any other. Every occurrence
    is returned ("nausea" twice in a post: either one is the symptom). A note's words count
    where they occur within NOTE_WINDOW characters of the main text ("...binge eating. I
    then moved on to semaglutide. Both have helped a lot."), or anywhere if the main text
    is not found."""
    body_n = _norm(body)

    def find(pieces):
        out = []
        for p in pieces:
            pat = r"\s+".join(re.escape(w) for w in _norm(p).split())
            out += [(m.start(), m.end()) for m in re.finditer(pat, body_n)]
        return out
    main, notes = gold_pieces(span)
    found, near = find(main), find(notes)
    if not found:
        return near
    return found + [(s, e) for s, e in near
                    if any(abs(s - me) <= NOTE_WINDOW or abs(ms - e) <= NOTE_WINDOW
                           for ms, me in found)]


NOTE_WINDOW = 200  # characters: an annotator's note names text in the same or next sentence


def cand_range(c, body):
    """(start, end) of a candidate in its post: its offsets (finder output), else its text
    found inside its sentence (drug_attribution.py output has no offsets); None if neither."""
    try:
        return int(c["start_char"]), int(c["end_char"])
    except (KeyError, TypeError, ValueError):
        pass
    body_n, sent = _norm(body), _norm(c.get("sentence", "") or "")
    text = _norm(c.get("symptom_text", ""))
    s0 = body_n.find(sent) if sent else -1
    j = body_n.find(text, max(s0, 0)) if text else -1
    return (j, j + len(text)) if j >= 0 else None


def matches_pos(cands, span, body):
    """Candidates whose place in the post overlaps where the gold span is written."""
    ranges = locate(body, span)
    out = []
    for c in cands:
        r = cand_range(c, body)
        if r and any(r[0] < e and s < r[1] for s, e in ranges):
            out.append(c)
    return out


# Gold labels written as terms MedDRA does not have, mapped to their nearest MedDRA PT.
GOLD_ALIASES = {
    "food noise decreased": "Decreased appetite",
    "food craving decreased": "Decreased appetite",
    "binge eating decreased": "Decreased appetite",
    "decreased appetite; food noise decreased": "Decreased appetite",
    "burning sensation of tongue": "Tongue discomfort",
}
# Clinically close PT pairs that sit in different MedDRA groups (accepted both ways).
RELATED_PTS = [
    ("Early satiety", "Decreased appetite"),
    ("Hunger", "Increased appetite"),
    ("Gastrointestinal hypomotility", "Gastrointestinal motility disorder"),
    ("Gastrointestinal hypomotility", "Constipation"),
    ("Faeces hard", "Constipation"),
    ("Alopecia", "Hypotrichosis"),
    ("Gastrointestinal disorder", "Gastroenteritis"),
    ("Malaise", "Feeling abnormal"),
    ("Hyperosmia", "Parosmia"),
]
_RELATED = {frozenset(p) for p in RELATED_PTS}
DIRECTION = {"decreased", "increased"}
_VOCAB = None


def _meddra():
    """{lower LLT name: coding} and {lower PT name: HLT name} from the local MedDRA export."""
    global _VOCAB
    if _VOCAB is None:
        from meddra_utils import load_meddra
        v = load_meddra("meddra_29_1")
        _VOCAB = (v, {x["pt_name"].lower(): x["hlt_name"] for x in v.values()})
    return _VOCAB


def gold_pt(label):
    """A gold label as a MedDRA PT (LLT labels map to their PT; made-up labels via aliases)."""
    v, _ = _meddra()
    label = GOLD_ALIASES.get(label.lower(), label)
    x = v.get(label.lower())
    return x["pt_name"] if x else label


def _whole_words(name):
    return {w for w in re.findall(r"[a-z]+", name.lower()) if len(w) > 2 and w not in STOP_WORDS}


def pt_agrees(pt, gold_label):
    """A candidate's PT is close enough to the gold label: the same PT; the same MedDRA HLT
    and the same direction ("decreased"/"increased"); a related pair (RELATED_PTS); or a
    shared whole word with the same direction."""
    _, hlt_of = _meddra()
    g = gold_pt(gold_label)
    if pt == g or frozenset((pt, g)) in _RELATED:
        return True
    a, b = _whole_words(pt), _whole_words(g)
    same_dir = (a & DIRECTION) == (b & DIRECTION)
    h1, h2 = hlt_of.get(pt.lower()), hlt_of.get(g.lower())
    if h1 and h1 == h2 and same_dir:
        return True
    return bool((a & b) - DIRECTION) and same_dir


def ablate(gold, allc, match, skip):
    """Mention-level scores of drug_attribution.py with each check off or alone. allc: kept
    and rejected rows with their reasons column ("check:reason|check:reason"); skip: checks
    the baseline leaves off."""
    allc = allc[allc["llt_code"].astype(str) != ""]
    recs = allc.to_dict("records")
    checks = [set(x.split(":", 1)[0] for x in str(r.get("reasons", "")).split("|") if x)
              for r in recs]
    names = sorted(set().union(*checks)) if checks else []
    by_row = {}
    for k, r in enumerate(recs):
        by_row.setdefault(r["row_id"], []).append(k)
    ments = []  # (kind, matching candidate indices)
    for i, row in gold.iterrows():
        cands = [recs[k] for k in by_row.get(i, [])]
        for kind, col in COLS.items():
            for span, _ in gold_items(row[col]):
                hit = {id(c) for c in match(cands, span, row["body"])}
                ments.append((kind, {k for k in by_row.get(i, []) if id(recs[k]) in hit}))
    gold_cands = set().union(*(m[1] for m in ments)) if ments else set()

    def score(on):
        keep = {k for k, c in enumerate(checks) if not c & on}
        side = sum(kind == "side" and bool(h & keep) for kind, h in ments)
        inte = sum(kind == "intended" and bool(h & keep) for kind, h in ments)
        return len(keep), side, inte, len(keep - gold_cands)
    n_side = sum(k == "side" for k, _ in ments)
    n_int = len(ments) - n_side
    base = set(names) - skip
    row = lambda label, sc: print(f"  {label:26} {sc[0]:5} {sc[1]:4}/{n_side} {sc[2]:4}/{n_int} "
                                  f"{sc[3]:6}")
    print(f"== Ablation (mention level; noise = kept candidates on no gold mention)")
    print(f"  {'':26} {'kept':>5} {'side':>7} {'int':>7} {'noise':>6}")
    row("no filter", score(set()))
    row("baseline" + (f" (skip {','.join(sorted(skip))})" if skip else ""), score(base))
    print("  -- baseline with one check switched off (+) or on (*)")
    for n in names:
        row(("+" if n in base else "*") + n, score(base - {n} if n in base else base | {n}))
    print("  -- each check alone")
    for n in names:
        row(n, score({n}))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kept", nargs="?")
    ap.add_argument("rejected", nargs="?")
    ap.add_argument("--gold", default=GOLD)
    ap.add_argument("--judged", help="earlier scored run with gold_no, symptom_text, judgement")
    ap.add_argument("--make-input", metavar="CSV", help="write the gold posts as pipeline input")
    ap.add_argument("--quiet", action="store_true", help="summary only")
    ap.add_argument("--pt-match", action="store_true",
                    help="also require the MedDRA PT to agree with the gold PT (pt_agrees); "
                         "default: shared words between the flagged text and the gold span")
    ap.add_argument("--positional", action="store_true",
                    help="a flagged mention matches a gold span only where it overlaps the "
                         "span's place in the post (quotes, case and '/', '...', '(note)' "
                         "shorthand handled); default: shared words anywhere in the post")
    ap.add_argument("--candidates", action="store_true",
                    help="score simple_symptom_finder.py candidates alone (no filters): every "
                         "MedDRA-coded candidate is treated as kept")
    ap.add_argument("--ablate", action="store_true",
                    help="drug_attribution.py output: from the reasons column, score the filter "
                         "with each check switched off (drop-one) or alone, at mention level")
    ap.add_argument("--skip", default="",
                    help="--ablate: more checks for the baseline to leave off (the run's own "
                         "--skip is read from the kept rows)")
    a = ap.parse_args()
    term_ok = pt_agrees if a.pt_match else (lambda pt, gold_label: True)
    rule = "PT agrees" if a.pt_match else ("position" if a.positional else "word overlap")

    def match(cands, span, body):
        return matches_pos(cands, span, body) if a.positional else matches(cands, span)
    gold = pd.read_csv(a.gold).fillna("")
    if a.make_input:
        sub = pd.read_csv(SUBSET)
        sub.loc[gold.row_id].reset_index(drop=True).to_csv(a.make_input, index=False)
        print(f"Wrote {a.make_input} ({len(gold)} posts)")
        return
    kept = pd.read_csv(a.kept)
    if a.candidates:  # simple_symptom_finder.py output: every MedDRA-coded candidate counts as kept
        kept = kept[kept["llt_code"].notna() & (kept["llt_code"].astype(str) != "")]
        if a.rejected:
            ap.error("--candidates takes one file (symptom_candidates.csv)")
    rej = pd.read_csv(a.rejected) if a.rejected else kept.iloc[0:0].assign(reason="")
    coded = pd.concat([kept.assign(reason="kept"), rej])
    coded = coded[coded.reason != "metamap_unmapped"]
    by_row = {i: g.to_dict("records") for i, g in coded.groupby("row_id")}
    kept_by_row = {i: g.to_dict("records") for i, g in kept.groupby("row_id")}
    judged = {}
    if a.judged:
        j = pd.read_csv(a.judged)
        judged = {(r.gold_no, r.symptom_text): r.judgement for r in j.itertuples()}

    if a.ablate:
        off = {x.split(":", 1)[0] for v in kept.get("reasons", pd.Series(dtype=str)).fillna("")
               for x in str(v).split("|") if x}  # checks the run had switched off
        ablate(gold, pd.concat([kept, rej]).fillna(""), match,
               off | {x.strip() for x in a.skip.split(",") if x.strip()})
        return

    print("== Candidate recall (flagged before the context checks)")
    for kind, col in COLS.items():
        tot = hit = good = 0
        missed, wrong = [], []
        for i, row in gold.iterrows():
            for span, pt in gold_items(row[col]):
                tot += 1
                m = match(by_row.get(i, []), span, row["body"])
                if m:
                    hit += 1
                if any(term_ok(c["pt_name"], pt) for c in m):
                    good += 1
                elif m:
                    wrong.append(f"[{i}] {span} -> {m[0]['pt_name']} (gold {pt})")
                else:
                    missed.append(f"[{i}] {span}")
        if a.pt_match:
            print(f"  {kind:9}: right term {good}/{tot} ({good / max(tot, 1):.0%}); "
                  f"any term {hit}/{tot} ({hit / max(tot, 1):.0%})")
        else:
            print(f"  {kind:9}: flagged ({rule}) {hit}/{tot} ({hit / max(tot, 1):.0%})")
        if not a.quiet:
            if wrong:
                print("     flagged with a wrong term:", "; ".join(wrong))
            if missed:
                print("     not flagged:", "; ".join(missed))

    print("== Final (kept)")
    used = set()
    found = {"side": 0, "intended": 0}
    lines = []
    for i, row in gold.iterrows():
        cands = kept_by_row.get(i, [])
        for kind, col in COLS.items():
            for span, pt in gold_items(row[col]):
                m = [c for c in match(cands, span, row["body"]) if term_ok(c["pt_name"], pt)]
                if m:
                    found[kind] += 1
                    for c in m:
                        used.add((i, c["symptom_text"]))
                        same = "" if c["pt_name"] == pt else f"  (PT {c['pt_name']} ~ gold {pt})"
                        lines.append(f"  {kind:8} [{i}] {c['symptom_text']!r} ~ {span!r}{same}")
    n_kept = len(kept)
    side_used = set()
    for (i, s) in used:
        for sp, gpt in gold_items(gold.iloc[i][COLS["side"]]):
            c = kept[(kept.row_id == i) & (kept.symptom_text == s)].iloc[0].to_dict()
            if match([c], sp, gold.iloc[i]["body"]) and term_ok(c["pt_name"], gpt):
                side_used.add((i, s))
    tp_side = len(side_used)
    tp_any = len(used)
    extra = [r for r in kept.itertuples() if (r.row_id, r.symptom_text) not in used]
    n_side = sum(len(gold_items(c)) for c in gold[COLS["side"]])
    n_int = sum(len(gold_items(c)) for c in gold[COLS["intended"]])
    print(f"  kept {n_kept} mentions in {kept.row_id.nunique()} posts")
    print(f"  side-effect precision {tp_side}/{n_kept} ({tp_side / max(n_kept, 1):.0%}), "
          f"incl. intended {tp_any}/{n_kept} ({tp_any / max(n_kept, 1):.0%})")
    print(f"  recall: side effects {found['side']}/{n_side} ({found['side'] / max(n_side, 1):.0%}), "
          f"intended {found['intended']}/{n_int} ({found['intended'] / max(n_int, 1):.0%})")
    if not a.quiet:
        print("  matched:")
        print("\n".join(lines))
        print("  not in gold (wrong unless a gold label was missed):")
        for r in extra:
            j = judged.get((r.row_id, r.symptom_text), "unjudged")
            print(f"    [{r.row_id}] {r.symptom_text!r} -> {r.pt_name} ({r.match_type}) {j} | "
                  f"{str(r.sentence)[:110]}")


if __name__ == "__main__":
    main()
