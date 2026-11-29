"""Script 2 of stage 1: remove the noise from simple_symptom_finder.py candidates.

The finder aims for recall: it flags any text that is, or describes, a MedDRA term. This
script keeps the candidates that are a symptom the poster (or a named person) had on the
post's drug, and drops everything else. It does not grade how sure the drug link is.

It reads the candidates and the same posts CSV, parses each post again
(pipeline_common.parse_posts, so candidates line up by character offset), and runs every
check on every candidate. A candidate is kept when no check that is switched on fails.
The rejected file gives the first failing check (reason) and all of them (reasons), so one
run supports ablation (score_gold.py --ablate). Checks, in order:
  term              MetaMapLite concept with no MedDRA code; excluded SOC (procedures,
                    social circumstances, product issues); test name with no change
                    ("Weight"); generic "Adverse event"; lowercase acronym ("add" -> ADD)
  word_sense        a one-word UMLS/BERT/fuzzy match used in another sense: a verb ("I cut
                    carbs" -> Wound) or an adjective on a non-symptom noun ("red meat")
  indication        a condition the drug is taken for (the "indication" PTs of the --vocab
                    file: diabetes, obesity), unless it reports a change
  background        a diagnosis or a group defined by a condition ("diagnosed with UC",
                    "teens with obesity"); parse only
  drug_link         the symptom depends on a mention of the post's drug in the parse tree
                    (name, pronoun, coreferee chain, dose or shot word), or its sentence
                    follows one (carryover); before the drug is mentioned it is not linked
  other_drug        another drug is closer to the symptom in the parse tree
  generic           a general claim ("can cause", "side effects such as")
  question          the sentence is a question (off by default, see DEFAULT_SKIP)
  experiencer       the experiencer is generic (you, people, they) or not a person
  negation          negated ("no nausea", "haven't lost any weight", "don't think I have")
  non_experience    idiom ("sick of"), indication ("for weight loss"), modifier only
                    ("weight loss journey", "pain meds")
  indication_clause the condition is why the drug was taken ("since I have diabetes")
  goal              a goal, future or hypothetical verb phrase ("need to lose 60 lbs",
                    "struggling to lose weight", "I would lose weight")
  uptake            the experiencer only plans to take the drug, or never took it
  pre_drug          the symptom predates the drug ("my whole life", "before I started it")
  speculation       a guessed diagnosis ("This could be colitis")
  imperative        an instruction to the reader ("Please get mad at the right people")
  other_person      a named other person when nothing says anyone but the poster takes it
  conditional       an if/unless clause ("if weight loss happened to be a by product")
  anticipation      fear of what hasn't happened ("afraid of the nausea", "scared I will")
  off_drug          without the drug or with another trigger ("without any medications",
                    "on my own", "when I do intense workouts")
Each check was kept because, on the 200-post gold set, it removes noise without losing
gold mentions (score_gold.py --ablate; Test Results/Symptom_Finder_Logic_and_Performance.md).

Usage:
  python drug_attribution.py --selftest
  python drug_attribution.py --input glp1_single_drug_5pct_subset.csv \\
      --candidates symptom_candidates.csv --debug \\
      --output symptoms_extracted.csv --rejected-output symptoms_rejected.csv
  python drug_attribution.py ... --skip pre_drug,goal   # switch checks off ("" = all on)
"""
import argparse
import os
import re
import sys
from collections import Counter

import pandas as pd

from meddra_utils import load_meddra
from pipeline_common import (DOSE_NOUNS, DRUG_NOUNS, GENERIC_POSS, GENERIC_PTS, MEDDRA_COLS,
                             PERSON_NOUNS, PERSONAL_POSS, STOP_VERBS, UMLS_COLS, USE_VERBS, _coord_head,
                             _has_neg_child, _is_clause_verb, _is_pleonastic_it, _person_kind,
                             build_nlp, cand_to_row, clause_verb, is_anaphor, llt_words_of,
                             negation_reason, parse_posts, row_to_cand)
from simple_symptom_finder import (DEFAULT_VOCAB, _fake_hit, find_candidates,
                                   load_effect_vocab, selftest_finder)


# --------------------------------------------------------------------------------------
# Drug link
# --------------------------------------------------------------------------------------
def coref_target_tokens(doc, coref_ok):
    """Token indices that coreferee puts in a chain with the target drug."""
    if not coref_ok or not doc.has_extension("coref_chains") or doc._.coref_chains is None:
        return set()
    out = set()
    for chain in doc._.coref_chains:
        mentions = [list(m.token_indexes) for m in chain]
        if any(doc[i]._.drug_role == "target" for m in mentions for i in m):
            out.update(i for m in mentions for i in m if not doc[i]._.drug_role)
    return out


DOSE_RE_TOKEN = re.compile(r"\d+(\.\d+)?(mg|mcg)", re.I)


def _is_dose_word(tok):
    """A dose or shot word: "my second injection", "on 5mg", "the 2.5 mg"."""
    if tok.lemma_.lower() in DOSE_NOUNS - {"med", "meds", "medication", "medicine"}:
        return True
    if DOSE_RE_TOKEN.fullmatch(tok.text):
        return True
    return tok.lower_ in {"mg", "mcg"} and tok.i > 0 and tok.nbor(-1).like_num


def link_sentences(doc, coref_ok, mode="both"):
    """Return a list of (sent, anchors, doses, methods, active) per sentence.

    anchors: the target drug's mentions in the sentence, i.e. the drug name ("explicit") or a
    word referring back to it ("coreferee" chain, or "dep_rule" for it/this/this medication).
    Before the drug's first mention a pronoun can point forward to it ("dep_rule_cataphora":
    "I think it's increasing my migraines. I didn't realize Ozempic was a shot.").
    doses: dose or shot words while the target is the most recent drug, or before any drug
    is named in a post whose first drug is the target ("Restless legs on 5mg.", "joint pain
    after my second injection"); they link a symptom but, unlike anchors, a sentence with
    only dose words still falls back to carryover.
    active: the target was the most recently mentioned drug when the sentence started.
    """
    coref_idx = coref_target_tokens(doc, coref_ok) if mode in {"both", "coreferee"} else set()
    use_rules = mode in {"both", "rules"}
    first_drug = next((t._.drug_role for t in doc if t._.drug_role), None)
    last_drug = None
    out = []
    for sent in doc.sents:
        last_at_start = last_drug
        anchors, doses, methods = [], [], set()
        for tok in sent:
            if tok._.drug_role == "target":
                anchors.append(tok)
                methods.add("explicit")
                last_drug = "target"
            elif tok._.drug_role == "other":
                last_drug = "other"
            elif last_drug == "target":  # link carries only while target is most recent
                if tok.i in coref_idx and tok.pos_ in {"PRON", "NOUN", "PROPN"}:
                    anchors.append(tok)
                    methods.add("coreferee")
                elif use_rules and is_anaphor(tok):
                    anchors.append(tok)
                    methods.add("dep_rule")
                elif _is_dose_word(tok):
                    doses.append(tok)
            elif last_drug is None and first_drug == "target":  # before the first mention
                if use_rules and tok.pos_ == "PRON" and is_anaphor(tok):
                    anchors.append(tok)  # a pronoun pointing forward to the drug
                    methods.add("dep_rule_cataphora")
                    last_drug = "target"  # the pronoun makes the drug active from here on
                elif _is_dose_word(tok):
                    doses.append(tok)  # a title: "Restless legs on 5mg"
        out.append((sent, anchors, doses, methods, last_at_start == "target"))
    return out


# --------------------------------------------------------------------------------------
# Parse-tree helpers
# --------------------------------------------------------------------------------------
def tree_distance(a, b):
    path_a = {}
    t, d = a, 0
    while True:
        path_a[t.i] = d
        if t.head.i == t.i:
            break
        t, d = t.head, d + 1
    t, d = b, 0
    while True:
        if t.i in path_a:
            return path_a[t.i] + d
        if t.head.i == t.i:
            return 99
        t, d = t.head, d + 1


# Arcs that join clauses describing the same situation: "took Ozempic AND woke up with
# nausea", "started TO FEEL sick", "it made me tired, fatigue IS real", "AFTER I took it".
# relcl is left out: a relative clause describes a noun, not the drug's effect.
CLAUSE_LINKS = {"conj", "xcomp", "ccomp", "advcl", "parataxis"}


def clause_group(verb):
    """Clause verbs reachable from verb through CLAUSE_LINKS arcs (up or down)."""
    group, todo = {verb.i}, [verb]
    while todo:
        v = todo.pop()
        nxt = [c for c in v.children if c.dep_ in CLAUSE_LINKS]
        if v.dep_ in CLAUSE_LINKS and v.head.i != v.i:
            nxt.append(v.head)
        for n in nxt:
            n = clause_verb(n)
            if n.i not in group:
                group.add(n.i)
                todo.append(n)
    return group


def drug_dependency(span, anchors):
    """Word-level link: is the matched symptom connected to a drug anchor in the parse tree?
    Returns (anchor, relation) for the closest connected anchor, or None.
      direct        - one is the other's ancestor ("nausea from Ozempic", "Ozempic nausea")
      same_clause   - same clause verb ("Ozempic gave me nausea", "On Wegovy my nausea is bad")
      linked_clause - clauses joined by CLAUSE_LINKS ("... and it is causing heartburn")"""
    root = span.root
    root_verb = clause_verb(root)
    group = None
    best = None
    for a in anchors:
        if a in root.ancestors or root in a.ancestors:
            rel = "direct"
        elif clause_verb(a) == root_verb:
            rel = "same_clause"
        else:
            group = group if group is not None else clause_group(root_verb)
            rel = "linked_clause" if clause_verb(a).i in group else None
        if rel:
            d = tree_distance(root, a)
            if best is None or d < best[0]:
                best = (d, a, rel)
    return (best[1], best[2]) if best else None
OBJECT_DEPS = ["dobj", "dative", "iobj", "obj"]
SUBJECT_DEPS = ["nsubj", "nsubjpass"]
EXPERIENCER_DEPS = OBJECT_DEPS + SUBJECT_DEPS  # objects first: "it made ME dizzy"
# Clauses that can share a subject: "he took Ozempic and [he] woke up with nausea".
INHERIT_DEPS = {"conj", "xcomp", "advcl", "ccomp", "parataxis"}
# Verbs that state the drug caused something. With the drug as subject they count as the
# poster's report only in definite form: "it caused / has caused / is causing / gave".
CAUSAL_VERBS = {"cause", "give", "make", "trigger", "bring", "leave", "induce", "worsen",
                "increase", "hit", "kick", "mess", "wreck", "destroy"}


THIRD_PERSON = {"he", "him", "his", "she", "her", "hers"}


def _generic_antecedent(tok):
    """he/she/his/her that coreferee resolves to a generic person: "SOMEONE posted his
    weight loss ... and HE continued to lose weight"."""
    doc = tok.doc
    if tok.lower_ not in THIRD_PERSON or not doc.has_extension("coref_chains") or \
            doc._.coref_chains is None:
        return False
    try:
        res = doc._.coref_chains.resolve(tok) or []
    except Exception:
        return False
    return any(r.i != tok.i and _person_kind(r) == "generic" for r in res)


def _possessor(tok):
    """'my stomach' -> ('personal', 'my'); 'your X' -> ('generic', 'your'); else None.
    The possessive word is returned so 'my' maps to the poster and 'his/her' to others."""
    for c in tok.children:
        if c.dep_ == "poss":
            if _generic_antecedent(c):
                return "generic", c.text
            if c.lower_ in PERSONAL_POSS:
                return "personal", c.text
            if c.lower_ in GENERIC_POSS:
                return "generic", c.text
    return None


WE_WORDS = {"we", "us"}


def _who(tok):
    """(kind, label) for a candidate experiencer token, or None. "we" is the poster and
    someone else (a doctor, a partner) in a past or progressive clause ("we're moving to a
    lower dose", "we decided"); in the present simple or with a modal it is generic ("we
    all get hungry", "we can lose weight")."""
    kind = _person_kind(tok)
    if kind == "personal" and _generic_antecedent(tok):
        return "generic", tok.text
    if kind == "generic" and tok.lower_ in WE_WORDS:
        v = tok.head
        aux = [c for c in v.children if c.dep_ in {"aux", "auxpass"}]
        if not any(c.tag_ == "MD" for c in aux) and (
                "Past" in v.morph.get("Tense") or v.tag_ == "VBG" and aux):
            return "personal", tok.text
    if kind:
        return kind, tok.text
    return _possessor(tok)


# Reddit weight-stat shorthand and units that the parser sometimes makes a subject
# ("sw: 205 cw: 160 Been on it since Dec 12").
STAT_ABBREV = {"sw", "cw", "gw", "hw", "h", "w", "lbs", "lb", "kg", "bmi", "a1c", "f", "m"}


def _real_subject(tok):
    return tok.pos_ not in {"NUM", "PUNCT", "SYM", "X", "SPACE"} and \
        tok.lower_ not in STAT_ABBREV and any(ch.isalpha() for ch in tok.text)


def _is_side_effect(tok):
    """'side effect(s)' noun: as a subject it is the narrator's drug experience."""
    return tok.lemma_.lower() == "effect" and any(c.lower_ in {"side", "side-"} for c in
                                                 tok.children) or \
        tok.lower_ in {"side-effect", "side-effects", "sideeffect", "sideeffects"}


def _definite_causal(v):
    """'caused', 'has caused', 'is causing', 'gave', 'helped' -> True; 'causes', 'can cause',
    'helps' -> False."""
    if v.lemma_.lower() not in CAUSAL_VERBS | {"help"}:
        return False
    aux = [c for c in v.children if c.dep_ in {"aux", "auxpass"}]
    if any(c.tag_ == "MD" for c in aux):
        return False
    if "Past" in v.morph.get("Tense") or any(c.lemma_ == "have" for c in aux):
        return True
    return v.tag_ == "VBG" and bool(aux)  # progressive: "is causing"


def _generic_drug_claim(v):
    """A present-tense claim with the drug as subject: "Ozempic causes headaches", "it leads
    to nausea" (not "it has an appetite curbing effect", "it helped", "it is causing")."""
    return v.lemma_.lower() in GENERIC_CLAIM_VERBS and v.tag_ in {"VBZ", "VBP"} and \
        not any(c.dep_ in {"aux", "auxpass"} for c in v.children)


def experiencer(span, drug_toks=frozenset(), cand_tokens=frozenset()):
    """Return (kind, text). drug_toks: token indices of the target drug's mentions (and words
    referring to it) in the sentence; cand_tokens: tokens of all symptom candidates. kind:
      personal  - the poster or a specific person ("I", "my", "he", "my husband")
      generic   - you/we/they/people/anyone ...
      nonperson - the clause has a subject that is not a person: a thing ("B12 injections
                  can cause acne", "Depression scores were assessed"), the drug ("Ozempic
                  causes ..."), or the symptom itself with no person anywhere ("The nausea
                  commonly associated with Ozempic ...")
      implicit  - no subject at all ("Nauseous all day on Ozempic.") -> treated as the poster
    A drug subject counts as the poster's report ("it is causing heartburn", "it has an
    appetite curbing effect", "it helped to reverse the weight gain"; implicit, "drug"),
    except in a present-tense claim ("Ozempic causes headaches"). A subject that is itself
    a symptom ("tongue feels burnt, constipation, ...") is passed over, not a non-person."""
    in_span = {t.i for t in span}
    # (a) a possessive on the symptom: "my nausea" / "your nausea"
    for tok in {*span, _coord_head(span.root)}:
        for c in tok.children:
            if c.dep_ == "poss":
                if _generic_antecedent(c):
                    return "generic", c.text
                if c.lower_ in PERSONAL_POSS:
                    return "personal", c.text
                if c.lower_ in GENERIC_POSS:
                    return "generic", c.text
    # (b) objects, then subjects, from the symptom up to its clause verb
    path, tok = [], span.root
    while True:
        path.append(tok)
        if _is_clause_verb(tok) or tok.head.i == tok.i:
            break
        tok = tok.head
    symptom_is_subject = False
    while True:
        on_path = {t.i for t in path} | in_span
        nonperson = None
        for node in path:
            for dep in EXPERIENCER_DEPS:
                for c in node.children:
                    if c.dep_ != dep or c.i in in_span:
                        continue
                    if dep in SUBJECT_DEPS and c.i in on_path:
                        if not _is_side_effect(c):  # "the side effects- the exhaustion- are"
                            symptom_is_subject = True  # "the level of nausea is ..."
                        continue
                    if dep in SUBJECT_DEPS and c.i in cand_tokens:
                        continue  # another symptom: "..., constipation, tongue feels burnt"
                    if dep in SUBJECT_DEPS and node.lemma_ == "be" and \
                            c.lower_ in {"this", "it", "that"} and \
                            any(x.dep_ in {"attr", "acomp"} and x.i in on_path
                                for x in node.children):
                        continue  # "Is this sudden weight gain ...?": "this" is the symptom
                    if _is_side_effect(c):
                        continue
                    who = _who(c)
                    if who:
                        return who
                    if dep not in SUBJECT_DEPS or not _real_subject(c):
                        continue
                    if c.pos_ not in {"NOUN", "PROPN", "PRON"}:
                        # mis-split contraction: "she’s had" -> "’s" heads "she"
                        inner = next((_who(g) for g in c.children
                                      if g.dep_ in SUBJECT_DEPS and _who(g)), None)
                        if inner:
                            return inner
                        continue
                    if nonperson is None and not (c.lower_ == "it" and _is_pleonastic_it(c)):
                        nonperson = (c, node)
        if nonperson is not None:
            subj, verb = nonperson
            if subj._.drug_role == "target" or subj.i in drug_toks or is_anaphor(subj):
                if _definite_causal(verb):
                    return "implicit", "drug-caused"
                if not _generic_drug_claim(verb) and \
                        verb.lemma_.lower() in CAUSAL_VERBS | EFFECT_VERBS | {"have"}:
                    return "implicit", "drug"  # not "Wegovy demonstrated ... weight loss"
            return "nonperson", subj.text
        # (c) no subject of its own: climb into a clause that can share its subject
        v = path[-1]
        if v.dep_ not in INHERIT_DEPS or v.head.i == v.i:
            break
        path = [clause_verb(v.head)]
    if symptom_is_subject:
        return "nonperson", "symptom-subject"
    return "implicit", ""


# Generic claims about a drug rather than a report of what happened.
GENERIC_MODALS = {"can", "could", "may", "might"}
GENERIC_CLAIM_VERBS = CAUSAL_VERBS | {"lead", "result", "associate", "link", "include",
                                      "experience", "develop", "get", "happen", "occur"}
GENERIC_PHRASE_RE = re.compile(
    r"\b(commonly |often |usually |frequently )?associated with\b"
    r"|\bside[- ]?effects? (such as|like|include|includes|including)\b"
    r"|\bknown (to cause|for causing)\b|\blinked (to|with)\b|\brisk of\b"
    r"|\bcommon side[- ]?effects?\b", re.I)


def generic_reason(span):
    """'question' | 'generic_claim' | None for the sentence a symptom is in."""
    sent = span.sent
    if sent.text.rstrip().endswith("?"):
        return "question"  # "Has anyone had headaches on Mounjaro?"
    doc = span.doc
    window = doc[max(sent.start, span.start - 8):min(sent.end, span.end + 6)].text
    if GENERIC_PHRASE_RE.search(window):
        return "generic_claim"  # "nausea commonly associated with", "side effects such as"
    v = clause_verb(span.root)  # "Semaglutide can cause ... fatigue"
    if v.lemma_.lower() in GENERIC_CLAIM_VERBS and any(
            c.dep_ == "aux" and c.lower_ in GENERIC_MODALS for c in v.children):
        return "generic_claim"
    return None
# Verbs with the drug as subject that imply someone took it: "It made me dizzy".
EFFECT_VERBS = {"give", "make", "cause", "increase", "trigger", "leave", "curb", "suppress",
                "reduce", "kill", "help", "hit"}
# Prepositions whose object is the drug and imply being on it: "on/since/after/from Ozempic".
ON_PREPS = {"on", "since", "after", "from"}
INTENT_VERBS = {"hope", "want", "plan", "wait", "consider", "wish", "need", "decide",
                "intend", "like", "love", "ask", "scare", "afraid", "nervous", "debate"}
FUTURE_AUX = {"will", "'ll", "wo", "shall", "would", "should", "might", "may", "gonna", "’ll", "gon"}
HYPOTHETICAL_MARKS = {"if", "unless"}       # always hypothetical
CONDITIONAL_MARKS = {"once", "when", "until"}  # hypothetical only in the present tense
TAKEN = ("current", "past", "stopped")
DOSE_RE = re.compile(r"\s*[(:-]?\s*\d+(\.\d+)?\s?(mg|mcg|ml)\b", re.I)


def _future_or_hypothetical(v):
    """True if clause verb v describes an intended/future/hypothetical event."""
    t = v
    while True:
        for c in t.children:
            if c.dep_ in {"aux", "auxpass"} and c.lower_ in FUTURE_AUX:
                return True  # "will start", "should I take"
            if c.dep_ == "advmod" and c.lower_ in {"soon", "tomorrow", "eventually"}:
                return True  # "Starting Ozempic soon"
            if c.dep_ == "npadvmod" and any(g.lower_ in {"next", "coming"} for g in c.children):
                return True  # "next week"
            if c.dep_ == "mark" and (c.lower_ in HYPOTHETICAL_MARKS or (
                    c.lower_ in CONDITIONAL_MARKS and "Pres" in t.morph.get("Tense")
                    and t.tag_ != "VBG")):
                return True  # "if I take it", "once I stop the meds"
        if t.dep_ in {"xcomp", "ccomp", "pcomp"} and t.head.i != t.i:
            h = t.head
            if t.dep_ == "pcomp":  # "thinking OF trying it", "scared ABOUT starting"
                if h.dep_ != "prep" or h.head.i == h.i:
                    return False
                h = h.head
            if h.lemma_.lower() == "decide" and "Past" in h.morph.get("Tense"):
                return False  # "we decided to start me on Mounjaro": it happened
            if h.lemma_.lower() in INTENT_VERBS or \
                    (h.lemma_ in {"go", "think"} and h.tag_ == "VBG"):
                return True  # "hoping to be put on", "going to start", "thinking of trying"
            t = h
            continue
        return False


def _is_negated_verb(v):
    return _has_neg_child(v) or any(_has_neg_child(c) for c in v.children
                                    if c.dep_ in {"aux", "auxpass"}) or \
        any(c.lower_ == "never" for c in v.children)


def _person_class(kind, who):
    """Map an experiencer to 'poster' | 'other' | None (generic)."""
    if kind in {"generic", "nonperson"}:
        return None
    if kind == "implicit" or who.lower() in {"i", "me", "my", "myself", "mine"} | WE_WORDS:
        return "poster"  # "we" (a past or progressive clause) includes the poster
    return "other"


def _effect_person(v):
    """Personal object of an effect verb, looking one clause down ("made [me dizzy]")."""
    cands = list(v.children)
    for c in v.children:
        if c.dep_ in {"ccomp", "xcomp", "oprd", "acomp"}:
            cands += list(c.children)
    for c in cands:
        if c.dep_ in OBJECT_DEPS + SUBJECT_DEPS:
            who = _who(c)
            if who and who[0] == "personal":
                return who
    return None


def uptake_mentions(doc, sent_info):
    """Find mentions showing someone took (or did not take) the target drug.
    Returns a list of dicts: {person: poster|other, status, evidence}.
    status: current | past | stopped (taken) or future | negated (not taken)."""
    anchors = [a for info in sent_info for a in info[1]]
    out = []
    for a in anchors:
        t = _coord_head(a)  # "on phentermine and mounjaro" -> phentermine's slot
        if t.dep_ in {"compound", "amod", "nmod"} and t.head.lemma_.lower() in DRUG_NOUNS:
            t = t.head      # "my Ozempic shot"
        kind, prep = None, None
        if t.dep_ in {"dobj", "obj"} and t.head.lemma_.lower() in USE_VERBS:
            v, kind = t.head, "use"
        elif t.dep_ == "pobj" and t.head.lower_ in ON_PREPS | {"off", "to", "with"}:
            prep = t.head
            v = clause_verb(prep)
            if prep.lower_ in ON_PREPS:
                kind = "on"
            elif prep.lower_ == "off":
                kind = "off"
            elif v.lemma_.lower() in USE_VERBS:  # "switched to", "started with"
                kind = "use"
        elif t.dep_ == "nsubj" and t.head.lemma_.lower() in EFFECT_VERBS:
            v, kind = t.head, "effect"
        else:  # subject-less title "Started Wegovy last month" parses "Started" as amod
            mod = next((c for c in a.children if c.dep_ in {"amod", "advmod"} and
                        c.i < a.i and c.lemma_.lower() in USE_VERBS and
                        c.tag_ in {"VBD", "VBN"}), None)
            if mod is not None:
                v, kind = mod, "use"
        poss = [c for c in (*a.children, *t.children) if c.dep_ == "poss"]
        if kind is None and any(c.lower_ in PERSONAL_POSS for c in poss):
            v, kind = clause_verb(t), "poss"  # "my ozempic arrived", "his dose"
        if kind is None and a._.drug_role == "target" and \
                DOSE_RE.match(doc.text, a.idx + len(a.text)):
            v, kind = clause_verb(a), "dose"  # "Ozempic 2mg - Weekly", "Mounjaro 5 mg"
        if kind is None:
            continue
        if kind == "effect":
            # "it made ME dizzy", "it's increasing MY migraines": needs a personal object;
            # "Ozempic causes emphysema..." is a claim, not evidence anyone took it
            obj = _effect_person(v)
            if obj is None:
                continue
            who_kind, who = obj
        else:
            who_kind, who = experiencer(doc[a.i:a.i + 1])
            if kind == "dose" and who_kind == "nonperson":
                who_kind, who = "implicit", ""  # medication lists: "Ozempic 2mg - Weekly"
        person = _person_class(who_kind, who)
        if person is None:
            continue  # "you can take it", "someone who is taking it"
        lemma = v.lemma_.lower()
        if kind == "on" and (prep.head != v or
                             lemma not in {"be", "go", "stay", "get", "start", "put"}):
            # "On Ozempic I never experienced...", "Week 3 on Ozempic: my headache isn't bad"
            # still mean the person is on it; only "I'm (not) on it" takes the verb's status
            status = "current"
        elif _future_or_hypothetical(v):
            status = "future"
        elif _is_negated_verb(v):
            status = "negated"  # "never did Ozempic", "I'm not on it"
        elif kind == "off" or lemma in STOP_VERBS:
            status = "stopped"
        elif "Past" in v.morph.get("Tense"):
            status = "past"
        else:
            status = "current"
        out.append({"person": person, "status": status, "token": a, "verb": v, "kind": kind,
                    "evidence": f"{status}: {v.text} {a.text} ({who or who_kind})"})
    return out


START_VERBS = {"take", "start", "inject", "begin", "restart", "switch", "try", "use", "dose",
               "increase", "bump", "up", "go", "move", "titrate", "resume"}
ONSET_VERBS = {"start", "begin", "develop", "get", "notice", "kick", "increase", "worsen",
               "return", "appear", "flare", "ramp", "come", "creep", "hit", "set"}
PRE_DRUG_RE = re.compile(
    r"\bused to\b|\b(my|his|her) (entire|whole) life\b|\ball my life\b|\blifelong\b"
    r"|\bfor (many |several |a few |\d+ |\w+ )?years\b|\bsince (i was|childhood|high school|"
    r"college|my teens|birth)\b|\bwhen i was\b|\bgrowing up\b|\bas a (kid|child|teen(ager)?)\b"
    r"|\balways (had|been|have|struggled)\b|\bchildhood\b|\bmy (previous|prior|old)\b", re.I)
PRE_AMODS = {"previous", "prior", "old", "former", "past", "preexisting", "pre-existing"}
COMPARE_PAST_RE = re.compile(r"\b(as|than)\s+(i|he|she|we|they)\s+(used to|did)\b", re.I)


def _drugish(t):
    """The target drug, a word referring back to it, or a dose/shot word."""
    if t._.drug_role == "other":
        return False
    return t._.drug_role == "target" or is_anaphor(t) or t.lemma_.lower() in DOSE_NOUNS or \
        bool(re.fullmatch(r"\d+(\.\d+)?(mg|mcg|ml)", t.lower_))


def _phrase_has_drug(tok):
    return any(_drugish(t) for t in tok.subtree)


# --------------------------------------------------------------------------------------
# Context checks
# --------------------------------------------------------------------------------------
def predrug_reason(span):
    """The cue that the symptom predates the drug ("before I started it", "my whole life",
    "previous", "history of"), else None."""
    sent, doc = span.sent, span.doc
    own = clause_verb(span.root)
    # "never had X before Ozempic" is an onset, not pre-drug history
    never_before = re.search(r"\bnever\b.*\bbefore\b", sent.text, re.I)
    for p in sent:
        if p.lower_ not in {"before", "prior"} or never_before:
            continue
        # only the symptom's own clause or a time clause on it ("before I started it I had
        # headaches"), not a conjoined one ("dropped 8lbs before starting and ... lost 6lbs")
        pv = clause_verb(p)
        if own.i not in {p.head.i, pv.i} and not (pv.dep_ == "advcl" and pv.head.i == own.i):
            continue
        obj = [c for c in p.children if c.dep_ in {"pobj", "pcomp"}] + \
              ([p.head] if p.dep_ == "mark" else [])
        if any(_phrase_has_drug(o) or o.lemma_.lower() in START_VERBS for o in obj):
            return f"{p.text} {obj[0].text}"
    for c in span.root.children:
        if c.dep_ == "amod" and c.lower_ in PRE_AMODS:
            return c.text
    if span.root.dep_ == "pobj" and span.root.head.lower_ in {"of", "with"} and \
            span.root.head.head.lemma_.lower() == "history":
        return f"history {span.root.head.lower_}"
    window = doc[max(sent.start, span.start - 8):min(sent.end, span.end + 6)].text
    # "can't eat as much as I used to", "less than I used to": a comparison with the past
    # that asserts a change, not pre-drug history
    window = COMPARE_PAST_RE.sub(" ", window)
    m = PRE_DRUG_RE.search(window)
    if m:
        return m.group(0)
    return None


MODIFIED_NOUNS = DRUG_NOUNS | {"killer", "reliever", "relief", "med", "medication"}
IDIOM_RE = re.compile(r"\b(sick|tired) (and (sick|tired) )?of\b|\bof being (sick and )?(sick|tired)\b")


# Head nouns that count a symptom's occurrences ("nausea episodes", "a panic attack"), so a
# symptom modifying them is still experienced. A small closed set, like DEGREE_NOUNS.
EPISODE_NOUNS = {"episode", "attack", "bout", "spell", "flare", "flareup", "flare-up",
                 "symptom", "issue", "problem", "day", "night", "wave", "sensation",
                 "feeling", "sense"}


def _is_modifier_only(root, cand_tokens):
    """The symptom only describes another noun: "weight loss JOURNEY", "weight loss CLINIC",
    "nausea MEDICATION". The head must be a noun that is not itself part of a symptom.
    Adjectival symptoms ("itchy skin", "nauseous feeling") are left alone: amod is excluded."""
    if root.dep_ not in {"compound", "nmod"} or root.head.i == root.i:
        return False
    h = root.head
    if h.pos_ not in {"NOUN", "PROPN"} or h._.drug_role:
        return False  # drug heads are handled by "modifier" (MODIFIED_NOUNS) / cause evidence
    if cand_tokens is not None and h.i in cand_tokens:
        return False  # "headache pain": the head is a symptom too
    if h.lemma_.lower() in EPISODE_NOUNS:
        return False
    clausal = any(c.dep_ in {"mark", "aux", "nsubj", "dobj", "prt", "advmod"} for c in h.children)
    if h.dep_ in {"ccomp", "advcl", "xcomp"} or clausal:
        return False  # the "noun" heads a clause: a mis-tagged verb ("if the scalp pain RAMPS
        # up"); a root noun with only modifiers is a fragment ("reduced greenhouse gas emissions")
    if h.dep_ in {"dobj", "attr"} and h.head.lemma_.lower() in EXPERIENCE_VERBS and \
            not any(c.dep_ in {"det", "nummod", "poss"} for c in h.children):
        return False  # bare object of an experience verb: "started to have hunger noise"
    return True


EXPERIENCE_VERBS = ONSET_VERBS | {"have", "experience", "feel", "suffer"}
REASON_MARKS = {"because", "since", "as", "cause", "cuz", "bc"}
RESULT_WORDS = {"so", "therefore", "thus", "hence"}
OFF_VERBS = {"come", "get", "go", "wean", "taper"}


def _is_stop_clause(v):
    """'stop/quit Ozempic', 'come/get/wean off it'."""
    lemma = v.lemma_.lower()
    if lemma in STOP_VERBS:
        return True
    return lemma in OFF_VERBS and any(c.lower_ == "off" and c.dep_ in {"prt", "prep", "advmod"}
                                      for c in v.children)


def _takes_drug(main, exclude, depth=2):
    """The main clause, or a clause below it (xcomp/conj/advcl, not the reason clause),
    is about taking the drug: a use verb ("try it", "they prescribed Ozempic", "put me on
    Mounjaro") with a drug word in its own clause."""
    todo, seen = [(main, 0)], set()
    while todo:
        v, d = todo.pop()
        if v.i in seen or v.i in exclude:
            continue
        seen.add(v.i)
        if v.lemma_.lower() in USE_VERBS and any(
                _drugish(t) and clause_verb(t) == v and t.i not in exclude for t in v.subtree):
            return True
        if d < depth:
            todo += [(clause_verb(c), d + 1) for c in v.children
                     if c.dep_ in {"xcomp", "conj", "advcl", "ccomp"}]
    return False


def indication_clause_reason(span):
    """The condition is the reason the drug was taken, not an effect of it:
      (a) the symptom is in a because/since/as clause, and the drug is in the main clause:
          "my doc wanted me to try it SINCE I have diabetes"
      (b) the symptom is in the main clause and the drug in a so/therefore clause:
          "I've had insulin resistance for years SO the Dr is putting me on Mounjaro"
    Not when the main clause stops the drug ("come off it because the hair loss is
    disturbing"): that is attribution."""
    doc = span.doc
    v = clause_verb(span.root)
    # (a) climb through advcl arcs to a reason clause
    c = v
    for _ in range(3):
        marks = {m.lower_ for m in c.children if m.dep_ == "mark"}
        if c.dep_ == "advcl" and marks & REASON_MARKS:
            reason_toks = {t.i for t in c.subtree}
            if any(_drugish(doc[i]) for i in reason_toks):
                return None  # "since I started Ozempic ..." is a time cue, not a reason
            main = clause_verb(c.head)
            group = [doc[i] for i in clause_group(main)]
            if any(_is_stop_clause(g) for g in group if g.i not in reason_toks):
                return None
            # The reason clause must explain the drug-taking itself, not another state:
            # "was miserable BECAUSE I was constantly nauseous" is not an indication.
            if _takes_drug(main, reason_toks):
                return f"{sorted(marks & REASON_MARKS)[0]} {span.text}"
            return None
        if c.dep_ not in {"advcl", "conj", "ccomp", "xcomp"} or c.head.i == c.i:
            break
        c = clause_verb(c.head)
    # (b) a result clause joined to the symptom's clause carries the drug
    for r in v.children:
        if r.dep_ not in {"conj", "advcl", "ccomp", "parataxis"}:
            continue
        r = clause_verb(r)
        cues = [x for x in list(r.children) + list(v.children)
                if x.lower_ in RESULT_WORDS and x.dep_ in {"cc", "advmod", "mark"}
                and (x.head == r or v.i < x.i < r.i)]
        if not cues or _is_stop_clause(r):
            continue
        sub = {t.i for t in r.subtree}
        if span.root.i not in sub and any(_drugish(doc[i]) for i in sub):
            return f"{span.text} {cues[0].text}"
    return None


VERB_ROOTED = {"weight", "eating", "composed"}
# Heads under which an infinitive reports a real change: "started to lose weight", "was able
# to lose 30 pounds". Under any other head it is a goal or a difficulty: "need to lose",
# "hard to lose weight", "prescribed Wegovy to lose the weight".
ACHIEVE_HEADS = ONSET_VERBS | {"able", "unable", "manage", "continue", "keep", "seem",
                               "appear", "happen", "tend", "begin", "help"}


def goal_reason(span):
    """A verb-rooted candidate (weight change, parse-built phrase) that is a goal,
    future or hypothetical rather than something that happened."""
    v = clause_verb(span.root)
    if _future_or_hypothetical(v):
        return "hypothetical"  # "I need to lose 60 lbs", "I might have gained weight"
    if v.dep_ in {"xcomp", "advcl", "acl"} and v.head.i != v.i and \
            any(c.dep_ == "aux" and c.lower_ == "to" for c in v.children) and \
            v.head.lemma_.lower() not in ACHIEVE_HEADS:
        return "goal"
    return None


def non_experience_reason(span, cand_tokens=None):
    """Mentions that are not symptoms the poster experienced."""
    root = span.root
    # "sick and tired of being sick and tired", "tired of dieting" -> fed up, not fatigue
    doc = span.doc
    window = doc[max(0, span.start - 4):min(len(doc), span.end + 3)].text.lower()
    if span.text.lower() in {"tired", "sick"} and IDIOM_RE.search(window):
        return "idiom"
    # "on Ozempic for weight loss", "medication for weight loss" -> indication / goal
    if root.head.lower_ == "for" and root.dep_ in {"pobj", "pcomp"}:
        return "indication"
    # "pain meds", "nausea medication" -> the term only modifies another noun
    if root.dep_ in {"compound", "amod", "nmod"} and root.head.lemma_.lower() in MODIFIED_NOUNS:
        return "modifier"
    # "weight loss journey/clinic/successes" -> the term only describes another noun
    if _is_modifier_only(root, cand_tokens):
        return "modifier"
    return None


# Term-level filters: MedDRA covers far more than adverse events (tests, procedures, social
# circumstances...), so these drop LLTs that cannot be a side effect, whatever the context.
EXCLUDED_SOCS = {"Surgical and medical procedures", "Social circumstances", "Product issues"}
# An Investigations PT only describes a side effect when it reports a change ("Weight
# decreased"), not a bare test name ("Weight", "Blood glucose") or a result ("... positive").
INVESTIGATION_CHANGE_RE = re.compile(
    r"\b(increased|decreased|abnormal|fluctuation|irregular|prolonged|shortened)\b", re.I)
MAX_ACRONYM_LETTERS = 5


def _letters(s):
    return "".join(ch for ch in s if ch.isalpha())


def _is_acronym(term):
    term = _letters(term)
    return term.isupper() and len(term) <= MAX_ACRONYM_LETTERS


def term_reason(span, llt, umls_string=None):
    """Reject an LLT match because of the term itself (not its context). umls_string is the
    UMLS synonym MetaMapLite matched, for MetaMapLite candidates."""
    if llt.get("soc_name") in EXCLUDED_SOCS:
        return "excluded_soc"
    if llt.get("soc_name") == "Investigations" and \
            not INVESTIGATION_CHANGE_RE.search(llt.get("pt_name", "")):
        return "investigation_no_change"
    if llt.get("pt_name") in GENERIC_PTS | {"Adverse reaction"}:
        return "generic_term"  # "side effects", "an adverse reaction": no symptom named
    # Short all-caps terms ("ADD", "PSA", "AIDS"; MetaMapLite's "PLAN", "CMPD") only count
    # when written in capitals, so "add"/"aids"/"plan" are not read as diagnoses.
    if (_is_acronym(llt.get("llt_name", "")) or (umls_string and _is_acronym(umls_string))) \
            and not _letters(span.text).isupper():
        return "lowercase_acronym"
    return None


def attribute_to_target(span, anchors, sent):
    """If another drug is in the same sentence, keep the symptom only if it is at least as
    close (in the dependency tree) to a target anchor as to the other drug."""
    others = [t for t in sent if t._.drug_role == "other"]
    if not others:
        return True
    if not anchors:
        return False
    d_target = min(tree_distance(span.root, a) for a in anchors)
    d_other = min(tree_distance(span.root, o) for o in others)
    if d_target <= d_other:
        return True
    # a list of results after the target: "Metformin never worked ..., but got better with
    # Ozempic, lost weight and all her cravings": the last drug named before the symptom is
    # the target and no other drug is in the symptom's own clause
    before = [t for t in sent if t.i < span.start and t._.drug_role]
    own = clause_verb(span.root)
    return bool(before) and before[-1]._.drug_role == "target" and \
        not any(clause_verb(o) == own for o in others)


# Words that take a symptom out of a negation's scope: "no side effects EXCEPT vivid dreams",
# "don't feel different ASIDE from appetite suppression", "OTHER than nausea". Closed class.
EXCEPT_WORDS = {"except", "besides", "aside", "apart", "excluding", "other", "but"}
NEG_WORDS = {"no", "not", "n't", "never", "without", "zero"}
# With these verbs a negated clause denies its subject ("the nausea hasn't been bad", "no
# headaches have happened"); with any other verb only the predicate is negated ("appetite
# suppression, don't think about food", "the nausea didn't stop").
EXIST_VERBS = {"be", "happen", "occur", "appear", "exist", "come", "show", "start", "begin",
               "return", "develop", "kick", "bother", "affect", "get"}


NEAR_NEG_WORDS = {"hardly", "barely", "scarcely"}


def _weak_negation(span):
    """Negations negation_reason does not see: "hardly / barely any appetite suppression"
    (an adverb on the noun or its determiner), and a "no" on a word between the symptom
    and its clause verb ("no out of the ordinary GI issues")."""
    root = _coord_head(span.root)
    v = clause_verb(root)
    for t in (root, *[c for c in root.children if c.dep_ in {"det", "nummod"}],
              *([v] if root.dep_ in {"dobj", "attr"} and root.head == v else [])):
        if any(c.lower_ in NEAR_NEG_WORDS and c.dep_ == "advmod" for c in t.children):
            return "negated:hardly"  # "hardly any nausea", "I barely have nausea"
    tok = root
    while not _is_clause_verb(tok) and tok.head.i != tok.i:
        tok = tok.head
        if tok.pos_ == "ADP" and any(c.lower_ == "no" and c.dep_ in {"neg", "det"}
                                     for c in tok.children):
            return "negated:det"
    return None


def negation(span, cand, llt_names=frozenset()):
    """negation_reason, unless the finder already coded the negated phrase as the term
    ("no appetite" -> Anorexia; a direction or eating candidate), the negated word is a
    normal body function the finder coded to a disorder ("haven't gotten my period" ->
    Menstrual disorder: a one-word noun that is not itself a MedDRA term), or an exception
    word sits between the symptom and its clause verb."""
    if cand["match_type"] in {"direction", "eating"} or \
            any(t.lower_ in NEG_WORDS for t in span):
        return None
    if llt_names and len(span) == 1 and span.root.pos_ == "NOUN" and \
            cand["match_type"] not in {"exact", "lemma"} and \
            not {span.root.lower_, span.root.lemma_.lower()} & llt_names and \
            not _word_in_term(span.root, cand["llt"]):
        return None
    neg = negation_reason(span) or _weak_negation(span)
    if neg is None:
        return None
    root = _coord_head(span.root)
    if neg == "negated:clause" and root.dep_ in {"nsubj", "nsubjpass"} and \
            root.head.lemma_.lower() not in EXIST_VERBS:
        return None  # the predicate is negated, not the symptom
    tok = span.root
    while not _is_clause_verb(tok) and tok.head.i != tok.i:
        if tok.lower_ in EXCEPT_WORDS and tok.dep_ in {"prep", "advmod", "amod", "cc"} or \
                tok.lower_ == "from" and tok.head.lower_ in EXCEPT_WORDS:
            return None
        tok = tok.head
    return neg


def uptake_reason(kind, who, mentions):
    """'no_uptake:future' | 'no_uptake:negated' | None. Rejects only when the experiencer's
    mentions of the drug are all plans or denials ("Starting Ozempic soon", "I never did
    Ozempic"); a post with no uptake mention at all passes (the drug link already holds)."""
    person = _person_class(kind, who)
    pool = [m for m in mentions if kind == "implicit" or m["person"] == person]
    if not pool or any(m["status"] in TAKEN for m in pool):
        return None
    return "no_uptake:" + pool[0]["status"]


def indication_reason(cand, ctx):
    """The condition the drug is prescribed for (the --vocab "indication" PTs), unless the
    candidate reports a change in it (weight / eating / direction pass, "increased" etc.)."""
    llt = cand["llt"]
    if llt.get("pt_name", "").lower() not in ctx["indication_pts"]:
        return None
    if cand["match_type"] in {"weight", "eating", "direction"} or \
            INVESTIGATION_CHANGE_RE.search(llt.get("llt_name", "")):
        return None
    return "indication_pt"


# Passes that code a single word through UMLS strings or a model, so the word can be a
# different sense of the term's word ("I cut carbs" -> Wound, "red meat" -> Erythema).
LOOSE_PASSES = {"metamap", "lay", "bert_ner", "sapbert", "fuzzy"}


def _word_in_term(t, llt):
    """The word (first 5 letters) is in the term's LLT or PT name: "binging" ~ Binge eating,
    "guilt" ~ Feeling guilty; "period" is not in Menstrual disorder."""
    names = re.findall(r"[a-z]+", f"{llt.get('llt_name', '')} {llt.get('pt_name', '')}".lower())
    return any(w[:5] == t.lemma_.lower()[:5] or w[:5] == t.lower_[:5] for w in names)


_OTHER_SENSE = None


def _other_sense_words():
    global _OTHER_SENSE
    if _OTHER_SENSE is None:
        from metamap_utils import load_other_sense_words
        _OTHER_SENSE = load_other_sense_words()
    return _OTHER_SENSE


def word_sense_reason(span, cand, cand_tokens):
    """A one-word candidate from a loose pass, in a use that is not a symptom: a verb ("I
    cut carbs", "the weight started to fall off", "permanently grazing") or an adjective on
    a noun that is not a symptom itself ("red meat", "a shocking 1600 calorie day"). Kept
    when the word is in the term's own name ("binging" -> Binge eating) or modifies a
    symptom ("painful RLS")."""
    if len(span) != 1:
        return None
    t, llt = span[0], cand["llt"]
    if _person_kind(t) is not None:
        return "person_word"  # "help the person who ..." -> Decreased vibratory sense
    if t.lower_ in _other_sense_words():
        return "person_or_device"  # UMLS: "my PCP" (physician), "the scale" (device)
    if t.pos_ == "VERB" and any(c.dep_ == "prt" for c in t.children) and \
            not any(c.dep_ == "prt" and c.lower_ in llt.get("llt_name", "").lower().split()
                    for c in t.children):
        return "phrasal_verb"  # "the weight started to fall off" -> Fall
    if cand["match_type"] not in LOOSE_PASSES:
        return None
    if _word_in_term(t, llt):
        return None
    if t.pos_ == "VERB":
        return "verb_sense"
    if t.dep_ in {"amod", "compound"} and t.head.pos_ in {"NOUN", "PROPN"} and \
            t.head.i not in cand_tokens and t.head.lemma_.lower() not in EPISODE_NOUNS:
        return "modifier_sense"  # "non drowsey gravol" -> Drowsiness
    return None


# --------------------------------------------------------------------------------------
# Checks added in the second pass over the kept noise (2026-11-28)
# --------------------------------------------------------------------------------------
FUTURE_MODALS = {"will", "'ll", "’ll", "would", "might", "gonna", "shall"}
EMOTION_SOC = "Psychiatric disorders"


def _future_clause(v):
    """A clause verb with a future/conditional modal or an if/unless mark ("I will gain",
    "that I would have to start over")."""
    return any(c.dep_ in {"aux", "mark"} and (c.lower_ in FUTURE_MODALS or
                                               c.lower_ in HYPOTHETICAL_MARKS)
               for c in v.children)


def anticipation_reason(span, cand, ctx):
    """Fear or worry about something that has not happened: "I'm afraid of the nausea",
    "I'm scared when I get off of it I will gain all my weight back", "I was getting worried
    that I would have to start all over". (a) the symptom is the object of "of"/"about" on
    an emotion word (a candidate coded to a Psychiatric disorders term, or an intent word);
    (b) an emotion candidate whose complement clause is future or conditional."""
    root = _coord_head(span.root)
    h = root.head
    if root.dep_ == "pobj" and h.lower_ in {"of", "about"}:
        g = h.head
        other = ctx["cand_by_tok"].get(g.i)
        if g.lemma_.lower() in INTENT_VERBS or \
                other is not None and other["llt"].get("soc_name") == EMOTION_SOC:
            return f"anticipation: {g.text} {h.text}"
    if cand["llt"].get("soc_name") == EMOTION_SOC:
        heads = [root] + ([root.head] if root.dep_ in {"acomp", "oprd"} else [])
        for c in (c for h in heads for c in h.children if c.i != root.i):
            if c.dep_ in {"ccomp", "advcl", "xcomp"} and _future_clause(clause_verb(c)):
                return f"anticipation: {root.text} ... {c.text}"
    return None


def conditional_reason(span):
    """The symptom's own clause is an if/unless clause: "if weight loss happened to be a by
    product", "if I get nausea". (A modal is not enough: "her gallbladder issues ... might
    just be another excuse" is still a report.)"""
    v = clause_verb(span.root)
    if any(c.dep_ == "mark" and c.lower_ in HYPOTHETICAL_MARKS for c in v.children):
        return "conditional"
    return None


def speculation_reason(span):
    """A guess at a diagnosis: the symptom is the complement of a modal "be" ("This could
    be colitis", "it might be gastroparesis")."""
    root = _coord_head(span.root)
    v = root.head
    if root.dep_ in {"attr", "acomp"} and v.lemma_ == "be" and \
            any(c.dep_ == "aux" and c.lower_ in GENERIC_MODALS - {"can"} for c in v.children):
        # not "can": "So I can be miserable at home" is ability, not a guess
        return "speculation"
    return None


def imperative_reason(span):
    """An instruction to the reader: a subjectless base-form verb that opens its sentence
    ("Please get mad at the right people", "Try to lose weight slowly")."""
    v = clause_verb(span.root)
    while v.dep_ in {"xcomp", "conj"} and v.head.i != v.i:
        v = clause_verb(v.head)
    if v.tag_ != "VB" or any(c.dep_ in {"nsubj", "nsubjpass", "aux", "expl"}
                             for c in v.children):
        return None
    before = [t for t in v.sent if t.i < v.i and not t.is_punct and not t.is_space]
    if all(t.dep_ in {"intj", "advmod"} for t in before):
        return "imperative"
    return None


def off_drug_reason(span):
    """The symptom is stated as happening without the drug: "explosively angry WITHOUT ANY
    MEDICATIONS", "able to lose another 30 pounds ON MY OWN"."""
    tok = span.root
    path = [tok]
    while not _is_clause_verb(tok) and tok.head.i != tok.i:
        tok = tok.head
        path.append(tok)
    for node in path:
        for c in node.children:
            if c.dep_ != "prep":
                continue
            objs = [g for g in c.children if g.dep_ == "pobj"]
            if c.lower_ == "without" and any(g.lemma_.lower() in DOSE_NOUNS | DRUG_NOUNS
                                             for g in objs):
                return "without medication"
            if c.lower_ == "on" and any(g.lower_ == "own" and any(
                    p.dep_ == "poss" for p in g.children) for g in objs):
                return "on my own"
    return None


def _other_person_near(anchor):
    """A mention of the drug attached to someone other than the poster: under a person noun
    ("a best friend on ozempic") or in a clause whose subject is another person or theirs
    ("her gallbladder issues flaring up on ozempic", "he stopped taking ozempic")."""
    v = clause_verb(anchor)
    for t in anchor.ancestors:
        if t.pos_ in {"NOUN", "PROPN"} and t.lemma_.lower() in PERSON_NOUNS or \
                _who(t) and _person_class(*_who(t)) == "other":
            return True
        if t == v:
            break
    for c in v.children:
        if c.dep_ in {"nsubj", "nsubjpass"}:
            w = _who(c)
            if w and _person_class(*w) == "other":
                return True
    return False


TRIGGER_MARKS = {"when", "whenever"}
# Eating/drinking triggers stay with the drug (GLP-1 symptoms follow meals): spaCy vector
# similarity of the trigger verb or its object to these words.
INGEST_SEEDS = ("eat", "drink", "food", "meal")
INGEST_SIM = 0.6


def _vec_sim(vocab, a, b):
    va, vb = vocab[a], vocab[b]
    if not (va.has_vector and vb.has_vector):
        return 0.0
    return float(va.similarity(vb))


def when_trigger_reason(span):
    """A when/whenever clause in the symptom's own clause names a non-drug activity:
    "when I do intense workouts, my body swells". Only activities with an object count, so
    bodily states ("when I wake up", "when I stand up") stay with the drug. Eating triggers
    are kept (spaCy vector similarity of the verb or its object to eat/drink/food/meal),
    since GLP-1 drugs cause symptoms after meals."""
    v = clause_verb(span.root)
    vocab = span.doc.vocab
    span_idx = {x.i for x in span}
    for c in v.children:
        if c.dep_ != "advcl" or not any(m.dep_ in {"mark", "advmod"} and
                                        m.lower_ in TRIGGER_MARKS for m in c.children):
            continue
        cv = clause_verb(c)
        sub = list(cv.subtree)
        if any(t.i in span_idx for t in sub):
            continue
        if any(_drugish(t) or t._.drug_role == "other" for t in sub):
            continue  # "when I took my shot" is a time cue for the drug
        objs = [o for o in cv.children if o.dep_ in {"dobj", "attr"} and o.pos_ == "NOUN"]
        if not objs or cv.lemma_.lower() in START_VERBS:
            continue
        words = [cv.lemma_.lower()] + [o.lemma_.lower() for o in objs]
        if max(_vec_sim(vocab, w, s) for w in words for s in INGEST_SEEDS) >= INGEST_SIM:
            continue
        return f"when {cv.text} {objs[0].text}"
    return None


def other_person_reason(kind, who, ctx):
    """A named other person ("my son", "he", "my brothers") with no sign in the post that
    anyone other than the poster takes the drug. The poster needs no such sign: the drug
    link already holds."""
    if _person_class(kind, who) != "other":
        return None
    if any(m["person"] == "other" and m["status"] in TAKEN for m in ctx["mentions"]):
        return None
    if any(_other_person_near(a) for info in ctx["sent_info"] for a in info[1]):
        return None
    return "other_person_not_on_drug"


DIAGNOSE_VERBS = {"diagnose", "dx"}


def background_reason(span):
    """A diagnosis or a group of people defined by a condition, not a new effect:
    "I was diagnosed with UC and diverticulosis", "teens with obesity", "people with
    diabetes". Parse only, no condition list."""
    root = _coord_head(span.root)
    h = root.head
    if root.dep_ in {"dobj", "nsubjpass"} and h.lemma_.lower() in DIAGNOSE_VERBS:
        return "diagnosis"
    if root.lemma_.lower() == "disorder" and root.dep_ == "dobj" and h.lemma_ == "have" \
            and "Past" not in h.morph.get("Tense"):
        return "disorder"  # "I have binge eating disorder", "I have a few mood disorders"
    r = span.root  # not the coordination head: "on Ozempic and the weight drop"
    if r.dep_ == "pobj" and r.head.lower_ == "on" and \
            r.head.head.lemma_ in {"be", "go", "put", "start", "stay"}:
        return "on_medication"  # "I'm on an appetite suppressant right now"
    if root.dep_ == "pobj" and h.lower_ == "with":
        g = h.head
        if g.lemma_.lower() in DIAGNOSE_VERBS:
            return "diagnosis"
        if g.pos_ in {"NOUN", "PROPN", "PRON"} and (_person_kind(g) or g.ent_type_ == "PERSON"):
            return "person_with"
    return None


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
CHECKS = ["term", "word_sense", "indication", "background", "drug_link", "other_drug", "generic",
          "question", "speculation", "imperative", "experiencer", "other_person", "negation",
          "non_experience", "indication_clause", "goal", "conditional", "anticipation",
          "uptake", "pre_drug", "off_drug"]

# Off by default: on the gold set a question costs a true mention ("tips on how to ... keep
# the weight loss?") for 2 noise candidates. Still computed, so it shows in reasons.
DEFAULT_SKIP = ["question"]


def run_checks(c, ctx):
    """{check: reason} for every check that fails on candidate c, and the record fields
    (drug anchor, experiencer, uptake) for the output."""
    span = c["span"]
    fails, info = {}, {}
    if c.get("unmapped"):  # MetaMapLite concept with no MedDRA equivalent
        return {"term": "metamap_unmapped"}, info
    term = term_reason(span, c["llt"], c.get("umls_string"))
    if term:
        fails["term"] = term
    ind = indication_reason(c, ctx)
    if ind:
        fails["indication"] = ind
    ws = word_sense_reason(span, c, ctx["cand_tokens"])
    if ws:
        fails["word_sense"] = ws
    bg = background_reason(span)
    if bg:
        fails["background"] = bg
    sent, anchors, doses, methods, active = ctx["sent_info"][ctx["sent_of"][span.start]]
    dep = drug_dependency(span, anchors) if anchors else None
    dose = drug_dependency(span, doses) if doses and dep is None else None
    if dep is not None:
        info.update(link_method="+".join(sorted(methods)), drug_anchor=dep[0].text,
                    dep_relation=dep[1])
    elif dose is not None:
        info.update(link_method="dose", drug_anchor=dose[0].text, dep_relation=dose[1])
    elif active and not anchors:
        info.update(link_method="carryover", drug_anchor="", dep_relation="carryover")
    else:
        fails["drug_link"] = "not_drug_dependent" if anchors else "not_drug_linked"
    if not attribute_to_target(span, anchors, sent):
        fails["other_drug"] = "attributed_to_other_drug"
    gen = generic_reason(span)
    if gen:
        fails["question" if gen == "question" else "generic"] = gen
    kind, who = experiencer(span, {a.i for a in anchors}, ctx["cand_tokens"])
    info["experiencer"] = who or kind
    if kind in {"generic", "nonperson"}:
        fails["experiencer"] = f"not_personal:{kind}"
    neg = negation(span, c, ctx["llt_names"])
    if neg:
        fails["negation"] = neg
    nonexp = non_experience_reason(span, ctx["cand_tokens"])
    if nonexp:
        fails["non_experience"] = nonexp
    if indication_clause_reason(span):
        fails["indication_clause"] = "indication_clause"
    goal = goal_reason(span) if c["match_type"] in VERB_ROOTED or \
        span.root.pos_ == "VERB" else None
    if goal:
        fails["goal"] = goal
    up = uptake_reason(kind, who, ctx["mentions"])
    if up:
        fails["uptake"] = up
    pre = predrug_reason(span)
    if pre:
        fails["pre_drug"] = f"pre_drug: {pre}"
    for name, reason in (("speculation", speculation_reason(span)),
                         ("imperative", imperative_reason(span)),
                         ("other_person", other_person_reason(kind, who, ctx)),
                         ("conditional", conditional_reason(span)),
                         ("anticipation", anticipation_reason(span, c, ctx)),
                         ("off_drug", off_drug_reason(span) or when_trigger_reason(span))):
        # off_drug also covers a non-drug trigger: "when I do intense workouts, my body swells"
        if reason:
            fails[name] = reason
    return fails, info


def process_doc(doc, cands, coref_ok, mode="both", skip=frozenset(), indication_pts=frozenset(),
                llt_names=frozenset()):
    """Run every check on one post's candidates (from simple_symptom_finder.py). doc: the
    post parsed by pipeline_common.parse_posts; cands: candidate dicts {span, llt,
    match_type, ...}; skip: checks switched off. Returns (kept, rejected) record lists;
    rejected records carry reason (the first failing check) and reasons (all of them)."""
    sent_info = link_sentences(doc, coref_ok, mode)
    sent_of = {t.i: k for k, info in enumerate(sent_info) for t in info[0]}
    ctx = {"sent_info": sent_info, "sent_of": sent_of,
           "mentions": uptake_mentions(doc, sent_info),
           "cand_tokens": {t.i for c in cands if not c.get("unmapped") for t in c["span"]},
           "cand_by_tok": {t.i: c for c in cands if not c.get("unmapped") for t in c["span"]},
           "indication_pts": {p.lower() for p in indication_pts}, "llt_names": llt_names}
    kept, rejected = [], []
    for c in cands:
        span = c["span"]
        fails, info = run_checks(c, ctx)
        rec = {"sentence": span.sent.text.strip(), "symptom_text": span.text,
               "start_char": span.start_char, "end_char": span.end_char,
               "match_type": c["match_type"], "fuzzy_dist": c.get("fuzzy_dist", 0),
               **info, **c["llt"], **c.get("umls", {}),
               "reasons": "|".join(f"{k}:{v}" for k, v in fails.items())}
        on = [k for k in CHECKS if k in fails and k not in skip]
        if on:
            rejected.append({**rec, "reason": fails[on[0]]})
        else:
            kept.append(rec)
    return kept, rejected


def verify(posts, cand_df, nlp, coref_ok, mode="both", skip=frozenset(),
           indication_pts=frozenset(), vocab=None, stats=None):
    """Yield (row_id, doc, kept, rejected) per post. posts: DataFrame with body and drug_name,
    indexed by row_id. cand_df: simple_symptom_finder.py candidates.
    Each post is parsed again and each candidate put back on its tokens by character offsets;
    stats["unaligned"] counts candidates that did not fit (another posts file or model)."""
    by_row = {k: g.to_dict("records") for k, g in cand_df.groupby("row_id")}
    vocab = vocab or {}
    docs = parse_posts(nlp, zip(posts["body"], posts["drug_name"]), llt_words_of(vocab))
    for row_id, doc in zip(posts.index, docs):
        cands = []
        for r in by_row.get(row_id, []):
            c = row_to_cand(doc, r)
            if c is None:
                if stats is not None:
                    stats["unaligned"] = stats.get("unaligned", 0) + 1
                continue
            cands.append(c)
        kept, rej = process_doc(doc, cands, coref_ok, mode, skip, indication_pts, set(vocab))
        yield row_id, doc, kept, rej


OUT_COLS = ["row_id", "id", "drug_name", "start_char", "end_char", "symptom_text",
            "match_type", "fuzzy_dist", "link_method", "drug_anchor", "dep_relation",
            "experiencer", *MEDDRA_COLS, *UMLS_COLS, "sentence", "body"]


# --------------------------------------------------------------------------------------
# Selftest
# --------------------------------------------------------------------------------------
SELFTEST_INDICATIONS = {"Diabetes mellitus", "Obesity"}


def _selftest_run(texts_drugs, nlp, finder, coref_ok, mode="both", mml_hits=None):
    """Symptom finder -> candidate rows (the CSV handoff) -> checks."""
    for doc, cands in find_candidates(texts_drugs, nlp, finder, mml_hits):
        back = [row_to_cand(doc, cand_to_row(c)) for c in cands]
        assert all(b is not None for b in back), "candidate row did not map back"
        yield doc, process_doc(doc, back, coref_ok, mode, indication_pts=SELFTEST_INDICATIONS,
                               llt_names=set(finder.vocab))


def selftest(nlp, coref_ok, mode="both"):
    """Each case: (text, drug, LLT names kept, [reasons that must be among the rejected])."""
    finder = selftest_finder(nlp)
    cases = [
        # drug link
        ("Week 3 on Ozempic: my headache isnt bad but the nausua is awful.", "ozempic",
         {"Nausea"}, ["negated:clause"]),
        ("On Wegovy my nausea is bad and it is causing heartburn too.", "wegovy",
         {"Nausea", "Heartburn"}),
        ("I'm on Mounjaro now. It made me dizzy.", "mounjaro", {"Dizzy"}),
        ("I started Ozempic last month. Now I have nausea every morning.", "ozempic",
         {"Nausea"}),                                         # carryover: drug is active
        ("He took the Ozempic at night and woke up with nausea.", "ozempic", {"Nausea"}),
        ("I had a headache yesterday. I'm hoping to start Ozempic.", "ozempic", set(),
         ["not_drug_linked"]),                                # before the drug is named
        ("The doctor who prescribed Ozempic gave me a headache.", "ozempic", set(),
         ["not_drug_dependent"]),                             # drug only in a relative clause
        ("I think it's increasing my headaches. I didn't realize Ozempic was a shot.",
         "ozempic", {"Headache"}),                            # pronoun before the name
        ("My headache is bad and it won't go away. I started Ozempic last week.",
         "ozempic", set(), ["not_drug_linked"]),              # "it" = headache, not the drug
        ("Saxenda is great. This medication made me so tired, fatigue is real.",
         "saxenda", {"Fatigue"}),
        ("Nausea on 5mg. I started Ozempic in May.", "ozempic", {"Nausea"}),  # dose word
        # other drug
        ("Took Wegovy for a month. Then I switched to metformin. It gave me diarrhea.",
         "wegovy", set()),
        ("Ozempic is fine. Phentermine gave me a headache.", "ozempic", set()),
        ("I'm on Mounjaro. I want to wean off lexapro because it's making me dizzy.",
         "mounjaro", set(), ["attributed_to_other_drug"]),
        # term
        ("On Ozempic my weight is stable but I had weight loss of 10 lbs.", "ozempic",
         {"Weight loss"}),                                    # bare "weight" dropped
        ("Mounjaro worked fine until my surgery.", "mounjaro", set()),  # excluded SOC
        ("Since Wegovy I added walking and my ADD is worse.", "wegovy", {"ADD"}),
        ("I'm on Ozempic for my diabetes and the nausea is bad.", "ozempic", {"Nausea"},
         ["indication_pt"]),
        # generic claims, questions, experiencer
        ("On Ozempic you will get nausea.", "ozempic", set(), ["not_personal:generic"]),
        ("My husband is on Ozempic and he has nausea.", "ozempic", {"Nausea"}),
        ("People on Wegovy get headaches.", "wegovy", set(), ["not_personal:generic"]),
        ("I'm on Ozempic. Nausea scores were assessed weekly.", "ozempic", set(),
         ["not_personal:nonperson"]),
        ("I'm on Ozempic. Ozempic causes headaches.", "ozempic", set(),
         ["not_personal:nonperson"]),                         # drug subject, general claim
        ("I started Ozempic and it caused diarrhea.", "ozempic", {"Diarrhea"}),
        ("I'm on Wegovy. It can cause fatigue.", "wegovy", set(), ["generic_claim"]),
        ("I'm on Ozempic. The nausea commonly associated with Ozempic is bad.", "ozempic",
         set(), ["generic_claim"]),
        ("I'm on Wegovy. Common side effects such as nausea are mild.", "wegovy", set(),
         ["generic_claim"]),
        ("Has anyone had headaches on Mounjaro?", "mounjaro", set(), ["question"]),
        ("I'm on Ozempic. It has an appetite curbing effect.", "ozempic",
         {"Decreased appetite"}),                             # drug subject: a report
        ("I'm on Ozempic. I have side effects, like nausea, constipation, tongue feels burnt.",
         "ozempic", {"Nausea", "Constipation"}),              # list subject is a symptom
        ("On Wegovy we're moving to a lower dose because the nausea is bad.", "wegovy",
         {"Nausea"}),                                         # "we" in a progressive clause
        ("I started Wegovy. The side effects, especially the nausea, are rough.",
         "wegovy", {"Nausea"}),
        # negation
        ("Ozempic gave me no headache or nausea.", "ozempic", set()),
        ("Week two on Ozempic without vomiting so far.", "ozempic", set()),
        ("I don't have any constipation on Trulicity.", "trulicity", set()),
        ("On Ozempic I have no nausea.", "ozempic", set(), ["negated:det"]),
        ("On Mounjaro I have no appetite.", "mounjaro", {"Decreased appetite"}),
        ("I'm on Ozempic and I haven't lost any weight.", "ozempic", set(),
         ["negated:clause"]),
        ("Low calorie diets made me hungry. On Ozempic I never experienced this level of "
         "nausea.", "ozempic", {"Nausea"}),
        ("I'm on Ozempic. I don't feel like I've got any nausea.", "ozempic", set(),
         ["negated:matrix"]),
        ("I'm on Ozempic. I don't know why I have nausea every morning.", "ozempic",
         {"Nausea"}),                                         # wh-complement asserts it
        ("I'm on Ozempic and I can't stop vomiting.", "ozempic", {"Vomiting"}),
        ("I haven't had any side effects on Ozempic except nausea.", "ozempic", {"Nausea"}),
        ("On Wegovy I don't feel different aside from the fatigue.", "wegovy", {"Fatigue"}),
        ("On Ozempic the nausea doesn't stop.", "ozempic", {"Nausea"}),  # predicate negated
        # non-experience, indication clause
        ("Started Ozempic. Feeling sick and tired of being sick and tired.", "ozempic", set()),
        ("Mounjaro plus my pain meds.", "mounjaro", set()),
        ("I'm on Ozempic and I was diagnosed with diabetes.", "ozempic", set(),
         ["diagnosis"]),
        ("I've been on Ozempic for weight loss and the headaches are constant.", "ozempic",
         {"Headache"}),
        ("I'm on Ozempic and my weight loss journey started in May.", "ozempic", set(),
         ["modifier"]),
        ("I'm on Ozempic and my nausea episodes are awful.", "ozempic", {"Nausea"}),
        ("My doc wanted me to try Ozempic since I have a headache every day.", "ozempic",
         set(), ["indication_clause"]),
        ("I've had headaches for years so my doctor put me on Wegovy.", "wegovy", set(),
         ["indication_clause"]),
        ("I'm on Mounjaro and I want to come off it because the nausea is awful.",
         "mounjaro", {"Nausea"}),                             # stopping is not an indication
        # goal, uptake, pre-drug
        ("I'm on Ozempic and I need to lose 60 lbs.", "ozempic", set(), ["hypothetical"]),
        ("I'm on Ozempic but I'm struggling to lose 20 pounds.", "ozempic", set(), ["goal"]),
        ("Metformin never worked, but I got better with Ozempic and lost 20 pounds.",
         "ozempic", {"Weight decreased"}),                                    # last drug named is the target
        ("Starting Ozempic soon and I'm so nervous about the nausea.", "ozempic", set(),
         ["no_uptake:future"]),
        ("I never did Ozempic but I have nausea every day.", "ozempic", set(),
         ["no_uptake:negated"]),
        ("I stopped Wegovy last month and now I have headaches.", "wegovy", {"Headache"}),
        ("Ozempic is approved for diabetes. I have a headache.", "ozempic", {"Headache"}),
        ("I'm on Mounjaro. I've had headaches my whole life.", "mounjaro", set(),
         ["pre_drug: my whole life"]),
        ("I'm on Mounjaro. Before I started Mounjaro I had headaches.", "mounjaro", set()),
        # second pass over the kept noise (2026-11-28)
        ("I'm on Ozempic and I'm afraid of the nausea.", "ozempic", set(),
         ["anticipation: afraid of"]),
        ("I'm on Ozempic and I'm scared that I will gain all the weight back.", "ozempic",
         set()),
        ("I'm on Ozempic. If I get nausea I will stop.", "ozempic", set(), ["conditional"]),
        ("I'm on Saxenda. This could be constipation.", "saxenda", set(), ["speculation"]),
        ("I'm on Ozempic. Please expect nausea at first.", "ozempic", set(), ["imperative"]),
        ("I'm on Ozempic and I get headaches without any medication.", "ozempic", set(),
         ["without medication"]),
        ("I quit Mounjaro and lost 30 pounds on my own.", "mounjaro", set(), ["on my own"]),
        ("I'm on Ozempic. My son lost 30 pounds.", "ozempic", set(),
         ["other_person_not_on_drug"]),
        ("My sister is on Ozempic and she lost 30 pounds.", "ozempic", {"Weight decreased"}),
        ("I've been thinking of trying Ozempic but I have nausea every day.", "ozempic", set(),
         ["no_uptake:future"]),
        ("I'm on Ozempic and I have hardly any nausea.", "ozempic", set(),
         ["negated:hardly"]),
        ("I'm on Ozempic. I have a long history with headaches.", "ozempic", set(),
         ["pre_drug: history with"]),
        ("I'm on Ozempic. When I do intense workouts, I get a headache.", "ozempic", set(),
         ["when do workouts"]),
        ("I'm on Ozempic and when I eat greasy food, I get nausea.", "ozempic", {"Nausea"}),
        # weight, eating, direction, composed candidates pass
        ("I've lost 40 pounds since starting Ozempic.", "ozempic", {"Weight decreased"}),
        ("I'm on Wegovy and I'm down 30 lbs.", "wegovy", {"Weight decreased"}),
        ("I started Mounjaro and went from 266 to 252.", "mounjaro", {"Weight decreased"}),
        ("Since starting Ozempic my stools are harder.", "ozempic", {"Stools hard"}),
        ("I'm on Ozempic and I'm exhausted.", "ozempic", {"Exhaustion"}),
        ("I'm on Ozempic and the weight drop is great.", "ozempic", {"Weight decreased"}),
        ("I'm on Ozempic and it helped to reverse the weight gain.", "ozempic",
         {"Weight decreased"}),
        ("I'm on Ozempic and I cannot eat as much as I used to.", "ozempic",
         {"Decreased appetite"}),
        ("I'm on Mounjaro and I am getting fuller more quickly.", "mounjaro",
         {"Early satiety"}),
        ("I'm on Ozempic and I don't have many cravings.", "ozempic", {"Decreased appetite"}),
        ("I get headaches from the Ozempic.", "ozempic", {"Headache"}),
    ]
    ok = True
    for case, (doc, (kept, rej)) in zip(
            cases, _selftest_run([(c[0], c[1]) for c in cases], nlp, finder, coref_ok, mode)):
        text, drug, expected = case[:3]
        reasons = case[3] if len(case) > 3 else []
        got = {r["llt_name"] for r in kept}
        got_reasons = [x.split(":", 1)[1] for r in rej for x in r["reasons"].split("|") if x]
        good = got == expected and all(x in got_reasons for x in reasons)
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {text}\n        kept={sorted(got)} "
              f"expected={sorted(expected)} "
              f"rejected={[(r['symptom_text'], r['reasons']) for r in rej]}")

    print("-- MetaMapLite merge (synthetic hits)")
    mml_cases = [  # (text, drug, kept (llt_name, match_type), hit, reasons)
        ("On Ozempic I get really bad sulfur burps.", "ozempic",
         [("Eructation", "metamap")], ("sulfur burps", "C9000001", "Eructation"), []),
        ("Mounjaro and no sulfur burps at all.", "mounjaro",
         [], ("sulfur burps", "C9000001", "Eructation"), ["negated:det"]),
        ("Since starting Wegovy I am hungrier than ever.", "wegovy",
         [("Increased appetite", "direction")], ("hungrier", "C0020175", "Hunger"), []),
        ("Since starting Wegovy I'm not as hungry.", "wegovy",
         [("Decreased appetite", "direction")], ("hungry", "C0020175", "Hunger"), []),
    ]
    hits = [[_fake_hit(t, *h)] for t, _, _, h, _ in mml_cases]
    for (text, drug, expected, _, reasons), (doc, (kept, rej)) in zip(
            mml_cases, _selftest_run([(t, d) for t, d, *_ in mml_cases], nlp, finder,
                                     coref_ok, mode, mml_hits=hits)):
        got = sorted((r["llt_name"], r["match_type"]) for r in kept)
        got_reasons = [r["reason"] for r in rej]
        good = got == sorted(expected) and all(x in got_reasons for x in reasons)
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {text}\n        kept={got} expected={expected} "
              f"rejected={[(r['symptom_text'], r['reasons']) for r in rej]}")
    print("selftest", "passed" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="glp1_single_drug_5pct_subset.csv",
                    help="the posts CSV given to simple_symptom_finder.py")
    ap.add_argument("--candidates", default="symptom_candidates.csv",
                    help="simple_symptom_finder.py output")
    ap.add_argument("--meddra-dir", default="meddra_29_1",
                    help="MedAscii folder (its LLT words are never read as medication names)")
    ap.add_argument("--vocab", default=DEFAULT_VOCAB,
                    help="drug-specific vocabulary (JSON); its \"indication\" section lists the "
                         "PTs the drug is taken for; \"\" turns the indication check off")
    ap.add_argument("--nrows", type=int)
    ap.add_argument("--output", default="symptoms_extracted.csv")
    ap.add_argument("--rejected-output", default="symptoms_rejected.csv")
    ap.add_argument("--skip", default=",".join(DEFAULT_SKIP),
                    help=f"checks to switch off, comma list of: {', '.join(CHECKS)} "
                         "(default: %(default)s; \"\" runs them all)")
    ap.add_argument("--coref", choices=["both", "rules", "coreferee"], default="both")
    ap.add_argument("--model", default="en_core_web_lg")
    ap.add_argument("--min-llt-len", type=int, default=3)
    ap.add_argument("--debug", action="store_true", help="also write rejected candidates")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        nlp, coref_ok = build_nlp(args.model, use_coreferee=args.coref != "rules")
        sys.exit(0 if selftest(nlp, coref_ok, args.coref) else 1)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    if skip - set(CHECKS):
        ap.error(f"unknown --skip {sorted(skip - set(CHECKS))}; choose from {CHECKS}")
    if not os.path.isdir(args.meddra_dir):
        ap.error(f"MedDRA folder {args.meddra_dir!r} not found (see README)")
    ev = load_effect_vocab(args.vocab) or {}
    indication_pts = set(ev.get("indication", {}).get("pts", []))

    vocab = load_meddra(args.meddra_dir, args.min_llt_len)
    df = pd.read_csv(args.input, nrows=args.nrows)
    df["body"] = df["body"].fillna("").astype(str)
    cand_df = pd.read_csv(args.candidates, dtype=str, keep_default_na=False)
    cand_df["row_id"] = cand_df["row_id"].astype(int)
    cand_df = cand_df[cand_df["row_id"].isin(df.index)]
    print(f"Loaded {len(cand_df):,} candidates for {len(df):,} posts", file=sys.stderr)

    nlp, coref_ok = build_nlp(args.model, use_coreferee=args.coref != "rules")
    stats = {}
    kept_rows, rej_rows = [], []
    for row_id, doc, kept, rej in verify(df, cand_df, nlp, coref_ok, args.coref, skip,
                                         indication_pts, vocab, stats):
        row = df.loc[row_id]
        meta = {"row_id": row_id, "id": row.get("id"), "drug_name": row["drug_name"],
                "body": row["body"]}
        kept_rows += [{**meta, **r} for r in kept]
        rej_rows += [{**meta, **r} for r in rej]
    if stats.get("unaligned"):
        print(f"[warn] {stats['unaligned']} candidates did not line up with the re-parsed posts "
              "(use the same --input and --model as simple_symptom_finder.py)", file=sys.stderr)

    pd.DataFrame(kept_rows, columns=OUT_COLS + ["reasons"]).to_csv(args.output, index=False)
    if args.debug:
        pd.DataFrame(rej_rows, columns=OUT_COLS + ["reason", "reasons"]).to_csv(
            args.rejected_output, index=False)

    print(f"\nRows processed: {len(df)}")
    print(f"Posts with >=1 kept symptom: {len({r['row_id'] for r in kept_rows})}")
    print(f"Symptoms kept: {len(kept_rows)}  |  candidates rejected: {len(rej_rows)}")
    print("Rejection reasons:", dict(Counter(r["reason"] for r in rej_rows).most_common()))
    print("Match types (kept):", dict(Counter(r["match_type"] for r in kept_rows)))
    print("Top PTs:", Counter(r["pt_name"] for r in kept_rows).most_common(15))
    print(f"Wrote {args.output}" + (f" and {args.rejected_output}" if args.debug else ""))


if __name__ == "__main__":
    main()
