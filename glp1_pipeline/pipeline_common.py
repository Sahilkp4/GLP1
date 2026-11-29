"""Shared parsing for the GLP-1 symptom pipeline (simple_symptom_finder.py,
drug_attribution.py).

Both scripts parse posts through parse_posts(): drug names are tagged and merged into one
PROPN token before parsing, spaCy + coreferee parse the post, and medication names missing
from OTHER_DRUGS are tagged from the parse. Also here: the parse helpers both scripts use
(clause verb, negation, anaphors, person words), the word helpers the finder passes share
(derived_forms, mine_swaps, resolve_noun), and the candidate row format that
simple_symptom_finder.py writes and drug_attribution.py reads.
"""
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span, Token
from spacy.util import filter_spans


# MedDRA coding written for every symptom: LLT -> PT -> HLT -> HLGT -> SOC (primary SOC path).
MEDDRA_COLS = ["llt_code", "llt_name", "pt_code", "pt_name", "hlt_code", "hlt_name",
               "hlgt_code", "hlgt_name", "soc_code", "soc_name", "soc_abbrev"]
# UMLS fields, filled for MetaMapLite candidates only.
UMLS_COLS = ["cui", "umls_name", "semtypes", "map_method"]

try:
    from wordfreq import zipf_frequency
except ImportError:  # fall back to vector OOV check
    zipf_frequency = None

# --------------------------------------------------------------------------------------
# Vocabularies
# --------------------------------------------------------------------------------------
GLP1_DRUGS = [  # same list as make_subset.py
    "semaglutide", "ozempic", "wegovy", "rybelsus",
    "tirzepatide", "mounjaro", "zepbound",
    "liraglutide", "saxenda", "victoza",
    "dulaglutide", "trulicity",
    "exenatide", "byetta", "bydureon",
    "lixisenatide", "adlyxin",
    "retatrutide",
]
OTHER_DRUGS = [
    "metformin", "glucophage", "insulin", "lantus", "humalog", "novolog", "tresiba",
    "jardiance", "farxiga", "invokana", "januvia", "glipizide", "glimepiride",
    "phentermine", "topiramate", "topamax", "qsymia", "contrave", "naltrexone",
    "bupropion", "wellbutrin", "zofran", "ondansetron", "phenergan", "reglan",
    "miralax", "colace", "dulcolax", "imodium", "pepto", "tums", "omeprazole",
    "prilosec", "pantoprazole", "famotidine", "pepcid", "levothyroxine", "synthroid",
    "lisinopril", "losartan", "atorvastatin", "lipitor", "spironolactone",
    "birth control", "testosterone", "trt", "ibuprofen", "advil", "tylenol", "acetaminophen",
]

# Nouns that, with a determiner, refer back to the medication ("this medication").
DRUG_NOUNS = {"medication", "medicine", "med", "meds", "drug", "shot", "injection", "pen",
              "jab", "dose", "stuff", "pill", "glp-1", "glp1"}
ANAPHOR_DETS = {"this", "the", "that", "my", "these"}
ANAPHOR_PRONOUNS = {"it", "this", "that"}
ANAPHOR_DEPS = {"nsubj", "nsubjpass", "dobj", "pobj", "attr", "dative"}
PLEONASTIC_HEADS = {"be", "seem", "appear", "take", "happen", "look"}
TIME_WORDS = {"week", "day", "month", "year", "hour", "minute", "time", "while"}

NEG_DET_WORDS = {"no", "zero", "nor", "neither"}
DEGREE_NOUNS = {"level", "amount", "degree", "intensity", "kind", "type"}

Token.set_extension("drug_role", default=None, force=True)  # "target" | "other" | None
Doc.set_extension("target_drug", default=None, force=True)


def demo_vocab():
    """Tiny placeholder vocabulary for --selftest only (no official codes)."""
    names = {"Nausea": "Nausea", "Headache": "Headache", "Dizzy": "Dizziness",
             "Dizziness": "Dizziness", "Diarrhea": "Diarrhoea", "Vomiting": "Vomiting",
             "Fatigue": "Fatigue", "Constipation": "Constipation", "Heartburn": "Dyspepsia"}
    vocab = {n.lower(): {"llt_code": "DEMO", "llt_name": n, "pt_code": "DEMO", "pt_name": pt,
                         "soc_name": "DEMO"} for n, pt in names.items()}
    # Terms for the term-level filters, with their real MedDRA SOCs.
    for n, pt, soc in [("Weight", "Weight", "Investigations"),
                       ("Weight loss", "Weight decreased", "Investigations"),
                       ("Weight decreased", "Weight decreased", "Investigations"),
                       ("Weight increased", "Weight increased", "Investigations"),
                       ("Stools hard", "Faeces hard", "Gastrointestinal disorders"),
                       ("Exhaustion", "Fatigue", "General disorders"),
                       ("Hunger", "Hunger", "General disorders"),
                       ("Decreased appetite", "Decreased appetite", "Metabolism"),
                       ("Increased appetite", "Increased appetite", "Metabolism"),
                       ("Food craving", "Food craving", "Metabolism"),
                       ("Early satiety", "Early satiety", "General disorders"),
                       ("Scalp pain", "Pain of skin", "Skin disorders"),
                       ("Gallbladder disorder", "Gallbladder disorder", "Hepatobiliary disorders"),
                       ("Puffiness face", "Swelling face", "General disorders"),
                       ("Surgery", "Surgery", "Surgical and medical procedures"),
                       ("Diabetes", "Diabetes mellitus", "Metabolism and nutrition disorders"),
                       ("Eructation", "Eructation", "Gastrointestinal disorders"),
                       ("ADD", "Attention deficit hyperactivity disorder", "Psychiatric disorders")]:
        hlt = "Appetite disorders" if pt in {"Food craving", "Decreased appetite",
                                             "Increased appetite"} else soc
        vocab[n.lower()] = {"llt_code": "DEMO", "llt_name": n, "pt_code": "DEMO", "pt_name": pt,
                            "soc_name": soc, "hlt_name": hlt}
    return vocab


# --------------------------------------------------------------------------------------
# spaCy pipeline
# --------------------------------------------------------------------------------------
def _drug_regex(names):
    names = sorted(set(names), key=len, reverse=True)
    return re.compile(r"(?<![\w-])(" + "|".join(re.escape(n) for n in names) + r")(?![\w-])",
                      re.IGNORECASE)


ALL_DRUGS_RE = _drug_regex(GLP1_DRUGS + OTHER_DRUGS)
NOT_INSULIN_DRUG_RE = re.compile(r"\s+(resistan\w*|sensitiv\w*|levels?|spikes?|production|response)\b", re.I)


def tag_and_merge_drugs(doc):
    """Step 1 (runs on the tokenized doc, before parsing)."""
    target = (doc._.target_drug or "").lower()
    spans = []
    for m in ALL_DRUGS_RE.finditer(doc.text):
        if m.group(1).lower() == "insulin" and NOT_INSULIN_DRUG_RE.match(doc.text, m.end()):
            continue  # "insulin resistance", "insulin levels" are not the drug
        span = doc.char_span(m.start(), m.end(), alignment_mode="expand")
        if span is not None:
            spans.append((span, "target" if m.group(1).lower() == target else "other"))
    keep = {(s.start, s.end) for s in filter_spans([s for s, _ in spans])}
    spans = [(s, role) for s, role in spans if (s.start, s.end) in keep]
    with doc.retokenize() as retok:
        for span, _ in spans:
            if len(span) > 1:
                retok.merge(span, attrs={"POS": "PROPN", "TAG": "NNP"})
    # After merging, token indices changed; re-find by character offset.
    for span, role in spans:
        tok = doc.char_span(span.start_char, span.end_char, alignment_mode="expand")
        if tok is not None:
            for t in tok:
                t._.drug_role = role
                t.pos_, t.tag_ = "PROPN", "NNP"
    return doc


@Language.component("drug_attr_fix")
def drug_attr_fix(doc):
    """Re-assert PROPN/NNP + lemma after the tagger, and mark drugs as PRODUCT entities
    so coreferee treats them as non-person antecedents for "it"."""
    drug_spans = []
    for t in doc:
        if t._.drug_role:
            t.pos_, t.tag_, t.lemma_ = "PROPN", "NNP", t.lower_
            drug_spans.append(Span(doc, t.i, t.i + 1, label="PRODUCT"))
    if drug_spans:
        doc.ents = filter_spans(drug_spans + [e for e in doc.ents])
    return doc


def build_nlp(model="en_core_web_lg", use_coreferee=True):
    nlp = spacy.load(model)
    nlp.add_pipe("drug_attr_fix", last=True)
    coref_ok = False
    if use_coreferee:
        try:
            import coreferee  # noqa: F401
            nlp.add_pipe("coreferee")
            coref_ok = True
        except Exception as e:  # pragma: no cover
            print(f"[warn] coreferee unavailable ({e}); using dependency rules only",
                  file=sys.stderr)
    return nlp, coref_ok


# --------------------------------------------------------------------------------------
# Step 3: drug-linked sentences
# --------------------------------------------------------------------------------------
def _is_pleonastic_it(tok):
    if tok.lower_ != "it":
        return False
    head = tok.head
    if head.lemma_ not in PLEONASTIC_HEADS:
        return False
    for c in head.children:
        if c.dep_ in {"ccomp", "xcomp", "csubj"}:
            return True  # "it is hard to eat", "it takes time to adjust"
        if any(g.dep_ in {"xcomp", "ccomp"} for g in c.children):
            return True
        if c.dep_ in {"attr", "npadvmod", "dobj"} and c.lemma_ in TIME_WORDS:
            return True  # "it's been 3 weeks"
    return False


def _coref_other_tokens(doc):
    """Pronoun indices that coreferee resolves to something other than the target drug: their
    chain holds a non-pronoun mention ("hair", "baby", another drug) and no target mention.
    Coreferee's resolution takes priority over the rule-based pronoun check (is_anaphor).
    Chains of pronouns only say nothing, so the rule decides there. Cached on the doc."""
    if "coref_other" in doc.user_data:
        return doc.user_data["coref_other"]
    out = set()
    chains = doc._.coref_chains if doc.has_extension("coref_chains") else None
    for chain in chains or []:
        idx = [i for m in chain for i in m.token_indexes]
        if any(doc[i]._.drug_role == "target" for i in idx):
            continue
        if any(doc[i].pos_ != "PRON" for i in idx):
            out.update(i for i in idx if doc[i].pos_ == "PRON")
    doc.user_data["coref_other"] = out
    return out


def is_anaphor(tok):
    if tok.dep_ not in ANAPHOR_DEPS:
        return False
    if tok.pos_ == "PRON" and tok.lower_ in ANAPHOR_PRONOUNS and tok.tag_ != "WDT":
        if tok.i in _coref_other_tokens(tok.doc):
            return False  # coreferee links it to another noun ("my period ... it didn't come")
        return not _is_pleonastic_it(tok)
    if tok.pos_ in {"NOUN", "PROPN"} and tok.lemma_.lower() in DRUG_NOUNS | {tok.lower_}:
        if tok.lower_ in DRUG_NOUNS or tok.lemma_.lower() in DRUG_NOUNS:
            return any(c.dep_ in {"det", "poss"} and c.lower_ in ANAPHOR_DETS
                       for c in tok.children)
    return False


def _coord_head(tok):
    """First conjunct of a coordination ("no headache or nausea" -> headache)."""
    while tok.dep_ == "conj" and tok.head.i != tok.i:
        tok = tok.head
    return tok


def _has_neg_child(tok):
    return any(c.dep_ == "neg" for c in tok.children)


def _is_clause_verb(t):
    # Gerund symptoms ("without vomiting") are VERB/pcomp; keep climbing past them.
    return t.pos_ in {"VERB", "AUX"} and not (t.tag_ == "VBG" and t.dep_ in {"pcomp", "pobj"})


def clause_verb(tok):
    """The verb heading tok's clause (or the sentence root for verbless fragments)."""
    while not _is_clause_verb(tok) and tok.head.i != tok.i:
        tok = tok.head
    return tok


# Personal experience: who had the symptom?
PERSONAL_PRONOUNS = {"i", "me", "myself", "he", "him", "himself", "she", "her", "herself"}
GENERIC_PERSONS = {"you", "yourself", "ya", "u", "we", "us", "ourselves", "they", "them",
                   "themselves", "one", "anyone", "anybody", "everyone", "everybody",
                   "someone", "somebody", "nobody", "people", "patient", "user", "folk",
                   "man", "woman", "person", "ppl"}
PERSONAL_POSS = {"my", "his", "her"}
# Nouns that name a specific person when possessed ("my husband"; not "my entire life").
PERSON_NOUNS = {"husband", "wife", "partner", "spouse", "boyfriend", "girlfriend", "fiance",
                "fiancee", "mom", "mum", "mother", "dad", "father", "parent", "son",
                "daughter", "kid", "child", "baby", "sister", "brother", "sibling", "friend",
                "bf", "gf", "aunt", "uncle", "grandma", "grandmother", "grandpa",
                "grandfather", "cousin", "niece", "nephew", "coworker", "colleague",
                "roommate", "neighbor", "neighbour", "family", "cat", "dog"}
GENERIC_POSS = {"your", "their", "our", "ur"}


def _person_kind(tok):
    """'personal' | 'generic' | None for a candidate experiencer token."""
    if tok._.drug_role or is_anaphor(tok):
        return None
    w, lemma = tok.lower_, tok.lemma_.lower()
    if w in PERSONAL_PRONOUNS:
        return "personal"
    if w in GENERIC_PERSONS or lemma in GENERIC_PERSONS:
        return "generic"
    if tok.pos_ in {"NOUN", "PROPN"}:
        poss = {c.lower_ for c in tok.children if c.dep_ == "poss"}
        if poss & PERSONAL_POSS and lemma in PERSON_NOUNS:
            return "personal"  # "my husband"
        if poss & GENERIC_POSS:
            return "generic"
        if tok.ent_type_ == "PERSON":
            return "personal"  # a named person
    return None


def negation_reason(span):
    root = span.root
    # (a) determiner negation on the noun, on any token of a multiword span ("no" can attach
    # to a compound: "no sulfur burps"), or on the head of its coordination
    for tok in {*span, _coord_head(root)}:
        for c in tok.children:
            if c.lower_ in NEG_DET_WORDS and c.dep_ in {"det", "neg", "nummod", "amod",
                                                        "advmod", "preconj", "cc"}:
                if c.dep_ == "cc" and c.lower_ not in {"nor", "neither"}:
                    continue
                return "negated:det"
    # (b) climb to the clause verb; check "without"/"free of" along the way
    tok = root
    comparative = False
    while not _is_clause_verb(tok) and tok.head.i != tok.i:
        tok = tok.head
        if tok.lower_ == "without":
            return "negated:without"
        if tok.lower_ == "of" and tok.head.lower_ in {"free", "rid"}:
            return "negated:without"
        # "never experienced THIS LEVEL OF nausea" asserts the symptom (intensity
        # comparison), so the clause negation does not apply.
        if tok.lemma_.lower() in DEGREE_NOUNS and \
                any(c.dep_ in {"det", "amod"} and c.lower_ in {"this", "that", "such"}
                    for c in tok.children):
            comparative = True
    verb = tok
    if comparative:
        return None
    if _has_neg_child(verb) or any(_has_neg_child(c) for c in verb.children if c.dep_ in {"aux", "auxpass"}):
        return "negated:clause"
    for c in verb.children:  # "no longer have nausea", "no more nausea"
        if c.dep_ == "advmod" and c.lower_ in {"longer", "more"} and \
                any(g.lower_ == "no" for g in c.children):
            return "negated:no_longer"
    if _matrix_negated(verb):
        return "negated:matrix"
    return None


COMPLEMENT_MARKS = {"like", "as", "that"}  # "don't feel LIKE I've got nausea"
WH_TAGS = {"WRB", "WP", "WP$", "WDT"}


def _matrix_negated(verb, max_levels=2):
    """Negation on a verb that takes the symptom's clause as its complement: "I don't think
    I have nausea", "I didn't start to feel sick", "I don't feel like I've got any appetite
    suppression". Wh-complements ("don't know WHY I have nausea") and reason clauses
    ("didn't stop BECAUSE I had nausea") assert the symptom, so they are not climbed."""
    v = verb
    for _ in range(max_levels):
        if v.head.i == v.i:
            return False
        marks = {c.lower_ for c in v.children if c.dep_ == "mark"}
        if v.dep_ == "ccomp":
            if any(t.tag_ in WH_TAGS for t in v.subtree if t.i < v.i):
                return False
        elif v.dep_ == "advcl":
            if not marks & COMPLEMENT_MARKS:
                return False
        elif v.dep_ != "xcomp":
            return False
        v = clause_verb(v.head)
        if v.lemma_.lower() in STOP_VERBS | {"help", "keep"}:
            return False  # "I can't stop vomiting" asserts the vomiting
        if _has_neg_child(v) or any(_has_neg_child(c) for c in v.children
                                    if c.dep_ in {"aux", "auxpass"}):
            return True
    return False


# --------------------------------------------------------------------------------------
# Step 4b: did the person actually take the drug? (uptake)
# --------------------------------------------------------------------------------------
# Verbs whose object is the drug: "I started Saxenda", "took my shot", "never did Ozempic".
USE_VERBS = {"take", "start", "use", "inject", "try", "restart", "begin", "continue",
             "switch", "titrate", "prescribe", "put", "do", "stop", "quit", "discontinue",
             "pause", "skip", "miss", "dose", "be", "go", "stay", "get", "come"}
STOP_VERBS = {"stop", "quit", "discontinue", "pause"}
DOSE_NOUNS = {"shot", "dose", "injection", "pen", "jab", "med", "meds", "medication",
              "medicine", "pill", "tablet", "glp-1", "glp1"}
RESOLVE_VERBS = {"subside", "resolve", "disappear", "fade", "ease", "vanish", "lessen",
                 "diminish", "improve", "stop", "cease", "calm"}


# Verbs whose object is a medication someone takes or doses ("wean off LEXAPRO",
# "increasing LEVO"), for spotting drugs that are not in OTHER_DRUGS.
INFER_DRUG_VERBS = (USE_VERBS - {"be", "go", "stay", "get", "come", "do", "put", "miss",
                                 "skip", "try", "continue", "begin"}) | \
    {"increase", "raise", "lower", "reduce", "wean", "up", "taper", "prescribe"}
NOT_DRUG_ENTS = {"PERSON", "GPE", "LOC", "DATE", "TIME", "CARDINAL", "QUANTITY", "MONEY",
                 "PERCENT", "ORDINAL", "NORP"}


# A rare-word subject of these verbs, acting on the poster, is a medication: "good old
# adipex has helped me lose 20 pounds", "Lexapro made me gain".
INFER_EFFECT_VERBS = {"help", "make", "give", "cause"}


def _acts_on_poster(v):
    """The verb (or the clause below it) has "me"/"I" as object or subject."""
    kids = list(v.children) + [g for c in v.children if c.dep_ in {"ccomp", "xcomp"}
                               for g in c.children]
    return any(c.lower_ in {"me", "i"} and c.dep_ in {"dobj", "dative", "nsubj"} for c in kids)


def infer_other_drugs(doc, known_words=frozenset(), max_zipf=3.0):
    """Tag untagged medication names as drug_role="other" from the parse: the object of a
    use/dose verb, the object of "off", a modifier of a dose noun ("my levo dose"), or the
    subject of help/make/give/cause acting on the poster ("adipex has helped me lose").
    Only rare words count (wordfreq zipf < max_zipf), which separates "Lexapro"/"levo"
    from "take a WALK" or "take TIME". Returns the tagged tokens."""
    target = (doc._.target_drug or "").lower()
    out = []
    for t in doc:
        if t._.drug_role or t.pos_ not in {"NOUN", "PROPN"} or not t.is_alpha or len(t) < 3:
            continue
        w, lemma = t.lower_, t.lemma_.lower()
        if w == target or w in known_words or lemma in DOSE_NOUNS | DRUG_NOUNS | TIME_WORDS:
            continue
        if t.ent_type_ in NOT_DRUG_ENTS or _person_kind(t) is not None:
            continue
        h = t.head
        role = (t.dep_ == "dobj" and h.lemma_.lower() in INFER_DRUG_VERBS) or \
            (t.dep_ == "pobj" and h.lower_ == "off") or \
            (t.dep_ in {"compound", "nmod"} and h.lemma_.lower() in DOSE_NOUNS) or \
            (t.dep_ == "nsubj" and h.lemma_.lower() in INFER_EFFECT_VERBS and
             _acts_on_poster(h))
        if not role:
            continue
        rare = zipf_frequency(w, "en") < max_zipf if zipf_frequency is not None else t.is_oov
        if rare:
            t._.drug_role = "other"
            out.append(t)
    names = {t.lower_ for t in out}  # the same name elsewhere in the post: "on lexapro"
    for t in doc:
        if t.lower_ in names and not t._.drug_role:
            t._.drug_role = "other"
            out.append(t)
    return out
# PTs that say "a side effect happened" without naming one ("side effects" -> Adverse event).
GENERIC_PTS = {"Adverse event", "Adverse drug reaction"}


# --------------------------------------------------------------------------------------
# One parse path for both scripts
# --------------------------------------------------------------------------------------
def parse_posts(nlp, texts_drugs, llt_words=frozenset(), common_zipf=3.0, batch_size=32):
    """Yield parsed docs for (text, drug) pairs: tag and merge drug names, parse (with
    coreferee), then tag medications found from the parse (infer_other_drugs).
    simple_symptom_finder.py and drug_attribution.py both parse through here, so the same post
    gives the same tokens, and candidate character offsets line up between them.
    llt_words: words of MedDRA LLT names (never treated as a medication)."""
    def make_docs():
        for text, drug in texts_drugs:
            doc = nlp.make_doc(text)  # drug merging keeps doc.text, so offsets hold
            doc._.target_drug = drug
            yield tag_and_merge_drugs(doc)

    for doc in nlp.pipe(make_docs(), batch_size=batch_size):
        infer_other_drugs(doc, llt_words, common_zipf)
        yield doc


def llt_words_of(vocab):
    """All words of MedDRA LLT names (lowercase)."""
    return frozenset(w for n in vocab for w in n.split())


# --------------------------------------------------------------------------------------
# Candidate rows: the handoff from simple_symptom_finder.py to drug_attribution.py
# --------------------------------------------------------------------------------------
CAND_COLS = ["start_char", "end_char", "symptom_text", "match_type", "fuzzy_dist",
             "direction_of", "umls_string", "unmapped", *MEDDRA_COLS, *UMLS_COLS]


def cand_to_row(c):
    """A candidate dict -> a flat row (character offsets instead of a spaCy span)."""
    span = c["span"]
    row = {"start_char": span.start_char, "end_char": span.end_char,
           "symptom_text": span.text, "match_type": c["match_type"],
           "fuzzy_dist": int(c.get("fuzzy_dist", 0)),
           "direction_of": c.get("direction_of", ""), "umls_string": c.get("umls_string") or "",
           "unmapped": bool(c.get("unmapped", False))}
    row.update({f: c["llt"].get(f, "") for f in MEDDRA_COLS})
    row.update({f: c.get("umls", {}).get(f, "") for f in UMLS_COLS})
    return row


def _blank(v):
    return "" if v is None or (isinstance(v, float) and v != v) else v


def row_to_cand(doc, row):
    """A candidate row -> a candidate dict on this doc's tokens, or None if the offsets do
    not fall on the doc (different text or tokenizer)."""
    s, e = int(row["start_char"]), int(row["end_char"])
    span = doc.char_span(s, e) or doc.char_span(s, e, alignment_mode="expand")
    if span is None or span.text != _blank(row["symptom_text"]):
        return None
    c = {"span": span, "match_type": row["match_type"],
         "fuzzy_dist": int(float(_blank(row["fuzzy_dist"]) or 0)),
         "llt": {f: _blank(row.get(f, "")) for f in MEDDRA_COLS}}
    unmapped = str(_blank(row.get("unmapped", ""))).lower() in {"true", "1"}
    if unmapped:
        c["unmapped"] = True
    if _blank(row.get("direction_of", "")):
        c["direction_of"] = row["direction_of"]
    if _blank(row.get("umls_string", "")):
        c["umls_string"] = row["umls_string"]
    if _blank(row.get("cui", "")):
        c["umls"] = {f: _blank(row.get(f, "")) for f in UMLS_COLS}
    return c


# --------------------------------------------------------------------------------------
# Word helpers shared by the finder passes (simple_symptom_finder.py, reword_pass.py,
# bert_utils.py).
# --------------------------------------------------------------------------------------
from spacy.lang.en.stop_words import STOP_WORDS  # noqa: E402

# A term found by word similarity or swaps must describe a condition the drug could cause:
# these SOCs are tests, procedures, circumstances, product and medication errors
# ("prescription medication" -> "Prescription drug used without a prescription") and
# congenital conditions ("closed my eyes" -> Hypotelorism).
LOOKUP_EXCLUDED_SOCS = {"Investigations", "Surgical and medical procedures",
                        "Social circumstances", "Product issues",
                        "Injury, poisoning and procedural complications",
                        "Congenital, familial and genetic disorders"}
# Noun forms of adjectives/verbs: English suffix rules; MedDRA decides which forms count.
DERIVE_SUFFIXES = ("", "ion", "ing", "ness", "e")
# Word swaps mined from UMLS: two strings of one concept that differ in one word
# ("gallbladder problem" / "gallbladder disorder") make that word pair a swap. Pairs seen in
# fewer concepts than SWAP_MIN_COUNT are ignored; each word keeps its SWAP_TOP most frequent.
SWAP_MIN_COUNT, SWAP_TOP, SWAP_MAX_PER_CUI = 3, 8, 60
SWAP_TWO_STEP_MIN = 10  # both steps of "issue" -> "problem" -> "disorder" (sugar->glucose->cancer: no)
STEM_LEN = 5  # words sharing this many first letters are one family ("sensitivity"/"sensitive")


def derived_forms(word):
    """Candidate noun forms of an adjective/verb: exhausted -> exhaustion, bloated ->
    bloating, tired -> tiredness, drowsy -> drowsiness, fatigued -> fatigue."""
    w = word.lower()
    stems = {w}
    if w.endswith("ed"):
        stems |= {w[:-2], w[:-1]}
    if w.endswith("y"):
        stems |= {w[:-1], w[:-1] + "i"}
    if w.endswith("ing"):
        stems.add(w[:-3])
    out = []
    for s in stems:
        for suf in DERIVE_SUFFIXES:
            f = s + suf
            if f != w and len(f) > 3:
                out.append(f)
    return out


def content_bag(lemmas):
    """The order-free lookup key of a phrase: its content lemmas."""
    return frozenset(l for l in lemmas if l.isalpha() and l not in STOP_WORDS)


def mine_swaps(lemmas_by_cui):
    """{lemma: [(other lemma, n concepts)]} from UMLS strings of one concept that differ in
    exactly one word ("issue"/"problem", "late"/"delayed", "ache"/"pain")."""
    cnt = Counter()
    for strings in lemmas_by_cui.values():
        for a, b in combinations(sorted(strings)[:SWAP_MAX_PER_CUI], 2):
            if len(a) != len(b):
                continue
            diff = [(x, y) for x, y in zip(a, b) if x != y]
            if len(diff) == 1 and not (set(diff[0]) & STOP_WORDS):
                cnt[diff[0]] += 1
                cnt[diff[0][::-1]] += 1
    swaps = defaultdict(list)
    for (a, b), n in cnt.most_common():
        if n >= SWAP_MIN_COUNT and len(swaps[a]) < SWAP_TOP:
            swaps[a].append((b, n))
    return dict(swaps)


def resolve_noun(tok):
    """The noun a subject stands for: the token itself if it is a noun, the noun coreferee
    links a pronoun to ("It was heavier" -> period), else None."""
    if tok.pos_ != "PRON":
        return tok if tok.pos_ in {"NOUN", "PROPN"} else None
    doc = tok.doc
    if not doc.has_extension("coref_chains") or doc._.coref_chains is None:
        return None
    try:
        res = doc._.coref_chains.resolve(tok)
    except Exception:
        return None
    return next((r for r in res or [] if r.pos_ == "NOUN"), None)
