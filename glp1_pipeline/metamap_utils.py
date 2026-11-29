"""MetaMapLite support for stage 1: run MetaMapLite over posts and map UMLS CUIs to MedDRA LLTs.

MetaMapLite (Java, NLM) finds UMLS concepts in free text. The installed dataset (2022AA
Level 0+4+9 / "USAbase") does not contain MedDRA, so CUIs are linked to MedDRA through their
UMLS synonyms: every string of a CUI (SNOMED CT, MeSH, NCI, CHV, HPO, ...) is matched against
the current MedDRA LLT names from meddra_utils.load_meddra, and one LLT is chosen per CUI.

UMLS data is licensed (UTS): keep MetaMap/ local and do not share or publish it.

Usage:
  python metamap_utils.py --crosswalk           # build MetaMap/cui_to_meddra.tsv, print coverage
  python metamap_utils.py --text "I feel nauseous and dizzy"   # run MetaMapLite on one text
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
MML_DIR = os.path.join(HERE, "MetaMap", "public_mm_lite")
CACHE_DIR = os.path.join(HERE, "MetaMap", "cache")
CROSSWALK_PATH = os.path.join(HERE, "MetaMap", "cui_to_meddra.tsv")
MML_VERSION = "3.6.2rc8"
INDEX_SUBDIR = os.path.join("data", "ivf", "2022AA", "USAbase")

# Semantic types searched by MetaMapLite (symptoms, diseases, findings, injuries, ...).
SYMPTOM_STS = ["sosy", "dsyn", "fndg", "patf", "mobd", "inpo", "acab", "anab", "cgab",
               "neop", "emod"]
# Body functions ("digestion", "metabolism", "sleep"): searched too, so a change to one
# ("slowed digestion") is found. Kept out of SYMPTOM_STS, which also drives the crosswalk.
BODY_FUNCTION_STS = ["orgf", "phsf"]
MML_STS = SYMPTOM_STS + BODY_FUNCTION_STS
# When an entity has several candidate concepts, prefer these semantic types in this order.
ST_PRIORITY = {st: i for i, st in enumerate(["sosy", "dsyn", "mobd", "patf", "inpo", "fndg"])}

BATCH = 2000  # posts per JVM call


# --------------------------------------------------------------------------------------
# Running MetaMapLite
# --------------------------------------------------------------------------------------
def _sha(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _utf16_to_py(text):
    """Java offsets count UTF-16 code units; astral characters (emoji) take two. Return a
    list mapping each UTF-16 offset to the Python string index."""
    out = []
    for i, ch in enumerate(text):
        out.append(i)
        if ord(ch) > 0xFFFF:
            out.append(i)
    out.append(len(text))
    return out


def _java_cmd(mml_dir, filelist, sts, heap, postag=True):
    idx = os.path.join(mml_dir, INDEX_SUBDIR)
    if not os.path.isdir(idx):
        sys.exit(f"MetaMapLite index not found at {idx}")
    return ["java", f"-Xmx{heap}", "-Dfile.encoding=UTF-8",
            "-Dlog4j.configurationFile=" + os.path.join(mml_dir, "config", "log4j2.xml"),
            "-cp", os.path.join(mml_dir, "target", f"metamaplite-{MML_VERSION}-standalone.jar"),
            "gov.nih.nlm.nls.ner.MetaMapLite",
            "--indexdir=" + idx,
            "--modelsdir=" + os.path.join(mml_dir, "data", "models"),
            "--specialtermsfile=" + os.path.join(mml_dir, "data", "specialterms.txt"),
            "--outputformat=json", "--restrict_to_sts=" + ",".join(sts),
            "--enable_postagging=" + ("true" if postag else "false"),
            "--filelistfn=" + filelist]


def _parse(text, entities):
    """MetaMapLite JSON entities -> hits with Python character offsets."""
    u2p = _utf16_to_py(text)
    hits, dropped = [], 0
    for ent in entities:
        s16, n16 = ent["start"], ent["length"]
        if s16 + n16 >= len(u2p):
            dropped += 1
            continue
        start, end = u2p[s16], u2p[s16 + n16]
        want = ent["matchedtext"].lower()
        if text[start:end].lower() != want:  # realign if MetaMapLite shifted the offset
            lo = max(0, start - 5)
            k = text.lower().find(want, lo, end + 5 + len(want))
            if k < 0:
                dropped += 1
                continue
            start, end = k, k + len(want)
        concepts = {}
        for ev in ent.get("evlist", []):
            ci = ev["conceptinfo"]
            concepts.setdefault(ci["cui"], {
                "cui": ci["cui"], "preferred_name": ci.get("preferredname", ""),
                "concept_string": ci.get("conceptstring", ""),
                "semtypes": ci.get("semantictypes", []), "sources": ci.get("sources", [])})
        if concepts:
            hits.append({"start": start, "end": end, "text": text[start:end],
                         "concepts": list(concepts.values())})
    return hits, dropped


def run_metamaplite(texts, mml_dir=MML_DIR, cache_dir=CACHE_DIR, sts=MML_STS, heap="8g",
                    postag=False):
    """Run MetaMapLite over an iterable of texts. Return a list of hit lists, aligned with
    texts. Results are cached by text hash, so only new texts reach the JVM.

    postag=False (default) turns off MetaMapLite's part-of-speech tagging, which otherwise
    restricts lookups to noun phrases and skips adjectives and participles ("exhausted",
    "nauseated", "constipated"). The extra noise ("was" -> Wiskott-Aldrich syndrome) is
    dropped later by spaCy part of speech (SymptomFinder). Each setting has its own cache:
    mml/ (POS tagging on) and mml_nopos/ (off), with a suffix naming any semantic types
    beyond SYMPTOM_STS (mml_nopos+orgf+phsf/), so a different type list is never served
    from another list's cache."""
    texts = list(texts)
    extra = sorted(set(sts) - set(SYMPTOM_STS))
    work = os.path.join(cache_dir, ("mml" if postag else "mml_nopos")
                        + "".join("+" + s for s in extra))
    os.makedirs(work, exist_ok=True)
    shas = [_sha(t) for t in texts]
    todo = {}
    for t, h in zip(texts, shas):
        if t.strip() and not os.path.exists(os.path.join(work, h + ".json")):
            todo[h] = t
    todo = list(todo.items())
    if todo:
        print(f"MetaMapLite: {len(todo):,} new texts ({len(texts) - len(todo):,} cached)",
              file=sys.stderr)
    for b in range(0, len(todo), BATCH):
        chunk = todo[b:b + BATCH]
        paths = []
        for h, t in chunk:
            p = os.path.join(work, h + ".txt")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(t)
            paths.append(p)
        filelist = os.path.join(work, "filelist.txt")
        with open(filelist, "w") as fh:
            fh.write("\n".join(paths) + "\n")
        res = subprocess.run(_java_cmd(mml_dir, filelist, sts, heap, postag),
                             capture_output=True, text=True)
        if res.returncode != 0:
            sys.exit(f"MetaMapLite failed (exit {res.returncode}):\n{res.stderr[-3000:]}")
        for (h, _), p in zip(chunk, paths):
            out = p[:-4] + ".json"
            if not os.path.exists(out):  # no entities found -> no output file
                with open(out, "w") as fh:
                    fh.write("[]")
            os.remove(p)
        print(f"  MetaMapLite: {min(b + BATCH, len(todo)):,}/{len(todo):,}", file=sys.stderr)

    results, dropped = [], 0
    for t, h in zip(texts, shas):
        if not t.strip():
            results.append([])
            continue
        with open(os.path.join(work, h + ".json"), encoding="utf-8") as fh:
            raw = fh.read().strip() or "[]"
        hits, d = _parse(t, json.loads(raw))
        results.append(hits)
        dropped += d
    if dropped:
        print(f"[warn] MetaMapLite: {dropped} hits dropped (offsets did not match text)",
              file=sys.stderr)
    return results


# --------------------------------------------------------------------------------------
# CUI -> MedDRA crosswalk
# --------------------------------------------------------------------------------------
_SUFFIX_RE = re.compile(
    r"\s*\((finding|disorder|symptom|situation|morphologic abnormality|observable entity|"
    r"qualifier value|event)\)$"
    r"|,?\s+(nos|unspecified|\[ambiguous\])$", re.I)
_PREFIX_RE = re.compile(r"^[a-z]\s+-\s+", re.I)  # SNOMED "D - Diarrhoea"


def normalize(s):
    """Variants of a UMLS string that may equal a MedDRA LLT name (exact form excluded)."""
    s = s.lower().strip()
    out = set()
    t = _PREFIX_RE.sub("", s)
    prev = None
    while prev != t:
        prev, t = t, _SUFFIX_RE.sub("", t).strip()
    out.add(t)
    if t.count(",") == 1:  # "pain, abdominal" -> "abdominal pain"
        a, b = (x.strip() for x in t.split(","))
        if a and b:
            out.add(f"{b} {a}")
    out.discard(s)
    return out


def _postings(index_dir, table):
    pattern = os.path.join(index_dir, "indices", table, "*postings.txt")
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"No postings files for {table} under {index_dir}")
    for f in files:
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                yield line.rstrip("\n").split("|")


def _semtypes(index_dir):
    """{cui: set(semtypes)} for all CUIs; cuist/postings is one long 'CUI|st' run."""
    out = defaultdict(set)
    path = os.path.join(index_dir, "indices", "cuist", "postings")
    with open(path, encoding="ascii", errors="replace") as fh:
        data = fh.read()
    for m in re.finditer(r"(C\d{7})\|([a-z]{4})", data):
        out[m.group(1)].add(m.group(2))
    return out


MAX_WORDS = 8  # UMLS strings longer than this are skipped by the lemma pass
METHODS = {1: "synonym_pt", 2: "synonym", 3: "normalized_pt", 4: "normalized",
           5: "lemma_pt", 6: "lemma"}


def _lemma_nlp(model="en_core_web_lg"):
    """spaCy with just the tagger + lemmatizer (no parser/NER), for fast lemmas."""
    import spacy
    return spacy.load(model, exclude=["parser", "ner", "senter"])


def _lemmas(doc):
    return tuple(t.lemma_.lower() for t in doc if not t.is_punct and not t.is_space)


def build_crosswalk(vocab, index_dir=os.path.join(MML_DIR, INDEX_SUBDIR), out=CROSSWALK_PATH,
                    model="en_core_web_lg"):
    """Write {cui -> one MedDRA LLT} as TSV and return it (see load_crosswalk).

    Ranking among a CUI's matching strings (lower is better):
      0 = the CUI's preferred name equals an LLT name
      1/2 = an exact synonym equals an LLT that is / is not itself a PT
      3/4 = a normalized synonym ("Diarrhea (finding)" -> "diarrhea") equals a PT / non-PT LLT
      5/6 = lemma match, for symptom-type CUIs (SYMPTOM_STS) still unmapped: the spaCy lemmas
            of a string or a normalized variant equal an LLT's lemmas ("Septal Q waves" ->
            "Septal Q wave", "Previous Caesarean Sections" -> "Previous caesarean section")
    Ties go to the PT matched by most strings, then to the shortest LLT name.

    A vector-similarity pass was tried and dropped (2026-11-25): spaCy word vectors put
    antonyms close together (increased/decreased 0.94, hypertension/hypotension 0.90), so it
    produced wrong codings. The full fix is a MetaMapLite index built with the MDR source
    (see README)."""
    print(f"Building CUI -> MedDRA crosswalk from {index_dir} ...", file=sys.stderr)
    cands = defaultdict(dict)  # cui -> {llt_key: (rank, string, src)}

    def add(cui, key, rank, string, src):
        llt = vocab[key]
        rank += 0 if llt["llt_code"] == llt["pt_code"] else 1
        old = cands[cui].get(key)
        if old is None or rank < old[0]:
            cands[cui][key] = (rank, string, src)

    sts = _semtypes(index_dir)
    symptom_cuis = {c for c, s in sts.items() if s & set(SYMPTOM_STS)}
    sym_strings = defaultdict(dict)  # symptom cui -> {lower string: (string, src)}
    for r in _postings(index_dir, "cuisourceinfo"):
        if len(r) < 6:
            continue
        cui, string, src = r[0], r[3], r[4]
        low = string.lower()
        if low in vocab:
            add(cui, low, 1, string, src)
        else:
            for v in normalize(string):
                if v in vocab:
                    add(cui, v, 3, string, src)
        if cui in symptom_cuis and len(low.split()) <= MAX_WORDS:
            sym_strings[cui].setdefault(low, (string, src))

    # Lemma pass (quick fix for the string-only crosswalk)
    todo = {c: v for c, v in sym_strings.items() if c not in cands}
    if todo:
        nlp = _lemma_nlp(model)
        keys = list(vocab)
        llt_lem = {}
        for key, d in zip(keys, nlp.pipe(keys, batch_size=2000)):
            llt_lem.setdefault(_lemmas(d), key)
        texts, owners = [], []
        for cui, strs in todo.items():
            for low, (string, src) in strs.items():
                for t in {low} | normalize(low):
                    texts.append(t)
                    owners.append((cui, string, src))
        print(f"  lemma pass: {len(todo):,} unmapped symptom CUIs, {len(texts):,} strings",
              file=sys.stderr)
        for (cui, string, src), d in zip(owners, nlp.pipe(texts, batch_size=4000)):
            key = llt_lem.get(_lemmas(d))
            if key is not None:
                add(cui, key, 5, string, src)

    pref = {}
    for r in _postings(index_dir, "cuiconcept"):
        if len(r) >= 2 and r[0] in cands:
            pref[r[0]] = r[1]

    rows = {}
    for cui, opts in cands.items():
        p = pref.get(cui, "").lower()
        pt_votes = Counter(vocab[k]["pt_code"] for k in opts)

        def score(item):
            key, (rank, _, _) = item
            return (0 if key == p else rank, -pt_votes[vocab[key]["pt_code"]], len(key), key)
        key, (rank, string, src) = min(opts.items(), key=score)
        method = "preferred" if key == p else METHODS[rank]
        rows[cui] = {"cui": cui, "umls_name": pref.get(cui, ""), "llt_key": key,
                     "llt_name": vocab[key]["llt_name"], "pt_name": vocab[key]["pt_name"],
                     "map_method": method, "umls_string": string, "umls_src": src}

    os.makedirs(os.path.dirname(out), exist_ok=True)
    cols = ["cui", "umls_name", "llt_key", "llt_name", "pt_name", "map_method", "umls_string",
            "umls_src"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, delimiter="\t")
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda x: x["cui"]))

    mapped = symptom_cuis & set(rows)
    print(f"Crosswalk: {len(rows):,} CUIs -> MedDRA, written to {out}", file=sys.stderr)
    print(f"  symptom-type CUIs mapped: {len(mapped):,}/{len(symptom_cuis):,} "
          f"({len(mapped) / max(1, len(symptom_cuis)):.1%})", file=sys.stderr)
    print("  methods:", dict(Counter(r["map_method"] for r in rows.values())), file=sys.stderr)
    return rows


def load_crosswalk(vocab, path=CROSSWALK_PATH, rebuild=False):
    """Return {cui: crosswalk row}; build the TSV first if it is missing. Rows whose LLT is no
    longer in vocab (e.g. a different MedDRA version) are skipped."""
    if rebuild or not os.path.exists(path):
        return build_crosswalk(vocab, out=path)
    with open(path, encoding="utf-8") as fh:
        rows = {r["cui"]: r for r in csv.DictReader(fh, delimiter="\t")
                if r["llt_key"] in vocab}
    print(f"Loaded {len(rows):,} CUI -> MedDRA mappings from {path}", file=sys.stderr)
    return rows


LAY_PATH = os.path.join(HERE, "MetaMap", "lay_strings.tsv")
LAY_MAX_WORDS = 4
# Preference when one string belongs to several mapped CUIs: the best-mapped CUI wins.
_METHOD_RANK = {"preferred": 0, "synonym_pt": 1, "synonym": 2, "normalized_pt": 3,
                "normalized": 4, "lemma_pt": 5, "lemma": 6}


def load_lay_strings(crosswalk, index_dir=os.path.join(MML_DIR, INDEX_SUBDIR), path=LAY_PATH,
                     rebuild=False):
    """{lower UMLS string: {"cui", "src", "llt_key"}} for every string (up to LAY_MAX_WORDS
    words) of a CUI the crosswalk maps to MedDRA. SymptomFinder uses it for direction
    templates ("increased hunger" -> Increased appetite) and fuzzy lay terms. Cached as TSV;
    rebuild after rebuilding the crosswalk."""
    if os.path.exists(path) and not rebuild and \
            os.path.getmtime(path) >= os.path.getmtime(CROSSWALK_PATH):
        with open(path, encoding="utf-8") as fh:
            rows = {r["string"]: r for r in csv.DictReader(fh, delimiter="\t")}
        print(f"Loaded {len(rows):,} UMLS lay strings from {path}", file=sys.stderr)
        return rows
    rows = {}
    for r in _postings(index_dir, "cuisourceinfo"):
        if len(r) < 6 or r[0] not in crosswalk:
            continue
        low = r[3].lower().strip()
        if not low or len(low.split()) > LAY_MAX_WORDS:
            continue
        x = crosswalk[r[0]]
        new = {"string": low, "cui": r[0], "src": r[4], "llt_key": x["llt_key"]}
        old = rows.get(low)
        if old is None or _METHOD_RANK.get(x["map_method"], 9) < \
                _METHOD_RANK.get(crosswalk[old["cui"]]["map_method"], 9):
            rows[low] = new
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["string", "cui", "src", "llt_key"], delimiter="\t")
        w.writeheader()
        w.writerows(rows.values())
    print(f"Wrote {len(rows):,} UMLS lay strings to {path}", file=sys.stderr)
    return rows


OTHER_SENSE_STS = {"prog", "medd"}  # Professional or Occupational Group, Medical Device
OTHER_SENSE_PATH = os.path.join(CACHE_DIR, "other_sense_words.txt")


def load_other_sense_words(index_dir=os.path.join(MML_DIR, INDEX_SUBDIR),
                           path=OTHER_SENSE_PATH):
    """Lowercase one-word UMLS strings that also name a person/occupation or a medical device
    ("pcp" -> Primary care physician, "scale" -> weighing scale, "iud"). A one-word candidate
    written as one of these is read in that sense, not as the symptom. Cached as text; an
    empty set when the index is not on disk."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return {w.strip() for w in fh if w.strip()}
    if not os.path.isdir(os.path.join(index_dir, "indices")):
        print(f"No MetaMapLite index at {index_dir}: other-sense words off", file=sys.stderr)
        return set()
    sts = _semtypes(index_dir)
    words = {r[3].lower().strip() for r in _postings(index_dir, "cuisourceinfo")
             if len(r) > 3 and len(r[3].split()) == 1 and sts.get(r[0], set()) & OTHER_SENSE_STS}
    words.discard("")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(sorted(words)) + "\n")
    print(f"Wrote {len(words):,} other-sense words to {path}", file=sys.stderr)
    return words


ACRONYM_RE = re.compile(r"^[A-Z0-9$]{2,6}$")
COMMON_ZIPF = 3.5  # "plan", "hit", "let": common English words, not abbreviations


def acronym_collision(text, concept):
    """A common lowercase word matched to an all-caps UMLS abbreviation: "plan" -> PLAN
    (Infantile neuroaxonal dystrophy), "hit" -> HIT. Rare lowercase acronyms ("pcos", "pms")
    are kept."""
    if not ACRONYM_RE.match(concept.get("concept_string") or "") or text.isupper():
        return False
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return False
    return zipf_frequency(text.lower(), "en") >= COMMON_ZIPF


def _word_overlap(text, concept):
    t = set(re.findall(r"[a-z]+", text.lower()))
    c = set(re.findall(r"[a-z]+", f"{concept.get('concept_string', '')} "
                                  f"{concept.get('preferred_name', '')}".lower()))
    return len(t & c)


def choose_concept(concepts, crosswalk, text=None):
    """Pick one concept for an entity. With text: a concept that is not an acronym collision
    ("plan" -> PLAN) first; then a MedDRA-mapped one; then the one whose strings share most
    words with the matched text; then semantic-type priority. A hit left with only an acronym
    collision keeps it (drug_attribution.py rejects it as lowercase_acronym).
    Returns (concept, crosswalk_row or None)."""
    def st_rank(c):
        return min((ST_PRIORITY.get(s, len(ST_PRIORITY)) for s in c["semtypes"]),
                   default=len(ST_PRIORITY))
    t = text or ""
    ranked = sorted(concepts, key=lambda c: (bool(t) and acronym_collision(t, c),
                                             c["cui"] not in crosswalk,
                                             -_word_overlap(t, c), st_rank(c)))
    best = ranked[0]
    return best, crosswalk.get(best["cui"])


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crosswalk", action="store_true", help="(re)build the CUI -> MedDRA TSV")
    ap.add_argument("--text", help="run MetaMapLite on one text and show the MedDRA mapping")
    ap.add_argument("--meddra-dir", default=os.path.join(HERE, "meddra_29_1"))
    args = ap.parse_args()
    from meddra_utils import load_meddra
    vocab = load_meddra(args.meddra_dir)
    xw = load_crosswalk(vocab, rebuild=args.crosswalk)
    if args.text:
        for h in run_metamaplite([args.text])[0]:
            c, row = choose_concept(h["concepts"], xw)
            target = f"{row['llt_name']} (PT {row['pt_name']}, {row['map_method']})" if row \
                else "UNMAPPED"
            print(f"{h['text']!r:25} {c['cui']} {c['preferred_name']} {c['semtypes']} -> {target}")


if __name__ == "__main__":
    main()
