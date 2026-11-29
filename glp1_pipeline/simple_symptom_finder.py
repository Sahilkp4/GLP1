"""Symptom finder (script 1 of stage 1): find text that is, or describes, a MedDRA term.

Passes, in order; each later pass only fills text no earlier pass covered, except composed,
which may replace shorter exact/lemma matches inside its phrase (match_type in the output).
Every pass is on by default; MetaMapLite (needs Java) and BERT (needs torch + transformers)
can be turned off with --no-metamap / --no-bert:
  weight   weight change in numbers ("lost 40 pounds", "266 to 252"), from the parse plus the
           drug-specific words in the --vocab file (default effect_vocab_glp1.json)
  eating   eating amount and fullness ("can't eat as much" -> Decreased appetite, "full so
           quickly" -> Early satiety); words from the --vocab file
  exact    MedDRA LLT names, case-insensitive (spaCy PhraseMatcher on LOWER)
  lemma    LLT names after lemmatising ("headaches" -> Headache)
  composed subject + verb / predicate and verb + object pairs from the parse, looked up by
           lemmas in MedDRA names ("tongue feels burnt" -> Burning tongue, "it [blood
           pressure] has dropped" -> Blood pressure dropped); --no-composed turns it off
  metamap  MetaMapLite UMLS concepts, coded to MedDRA through MetaMap/cui_to_meddra.tsv
           (concepts with no MedDRA LLT are dropped, or re-coded by sapbert)
  lay      UMLS strings of MedDRA-mapped concepts ("acid reflux", "feeling tired"), by
           lowercase and lemma
  reworded text with a keyword of a MedDRA symptom term that is not a direct match, coded to
           the most similar term ("scalp hurts" -> Scalp pain, "It was heavier" [period] ->
           Heavy periods); see reword_pass.py
  fuzzy    misspellings of one-word LLT names / lay strings ("nausous" -> Nausea); an
           all-caps word of up to 5 letters is an abbreviation, not a typo ("RLS")
  direction a change in a normal function: re-codes candidates ("not as hungry": Hunger ->
           Decreased appetite) and codes uncovered words ("no appetite", "hungrier" ->
           Increased appetite); direction words from the --vocab file
  BERT     pretrained models, run locally (bert_utils.py), last:
  sapbert  MetaMapLite concepts with no MedDRA LLT, of 2+ content words, coded to the nearest
           MedDRA LLT / UMLS lay string by SapBERT cosine >= --bert-threshold
  bert_ner symptom spans from biomedical NER models (--bert-ner) on text no earlier pass
           covered, coded the same way ("harder than normal stools" -> Stools hard)

Drug-specific words (weight, eating, direction) come from the --vocab file (default
effect_vocab_glp1.json); the code holds only the parse rules.

The output (default symptom_candidates.csv) is the --candidates input to drug_attribution.py
and score_gold.py. Nothing is filtered for negation or drug attribution.

Usage:
  python simple_symptom_finder.py --selftest
  python simple_symptom_finder.py --text "I've been nausous and had headaches"
  python simple_symptom_finder.py --input glp1_single_drug_5pct_subset.csv \
      --output symptom_candidates.csv
  python simple_symptom_finder.py --no-metamap --no-bert ...         # spaCy + MedDRA only
  python simple_symptom_finder.py --vocab other_drug_vocab.json ...   # another drug's words
  python simple_symptom_finder.py --vocab "" ...                      # no weight/eating/direction
"""
import argparse
import json
import os
import re
import sys

import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import DamerauLevenshtein
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans

from meddra_utils import load_meddra
from pipeline_common import (CAND_COLS, GENERIC_PTS, RESOLVE_VERBS, _coord_head,
                             _has_neg_child, _person_kind, build_nlp, cand_to_row, clause_verb,
                             demo_vocab, derived_forms, llt_words_of, negation_reason,
                             parse_posts, resolve_noun, zipf_frequency)

# Parts of speech that cannot carry a symptom on their own ("was", "it", "and").
FUNCTION_POS = {"DET", "PRON", "ADP", "AUX", "CCONJ", "SCONJ", "PART", "PUNCT", "NUM", "SPACE"}
FUZZY_MIN_LEN = 5
# All-caps words this short are abbreviations (RLS, IBS, PCOS), never sent to the fuzzy pass
# ("painful RLS" is not "painful rash"); same limit as drug_attribution.MAX_ACRONYM_LETTERS.
MAX_ACRONYM_LEN = 5
COMMON_ZIPF = 3.0  # words at least this frequent in English are real words, not misspellings
# Coarse part-of-speech classes: a one-word lemma match must keep its class, so "faster"
# (ADV, lemma "fast") does not match Fasting (VERB) while "headaches" matches Headache.
POS_CLASS = {"NOUN": "N", "PROPN": "N", "VERB": "N", "ADJ": "A", "ADV": "A"}


def is_content(span):
    """False when no token is an alphabetic word other than a stop word or function word."""
    return any(t.is_alpha and not t.is_stop and t.pos_ not in FUNCTION_POS for t in span)


def lay_acronyms(lay):
    """One-word lay strings that are abbreviations colliding with a common English word: every
    UMLS form of the string for its concept is all-caps ("ATE" = ataxia telangiectasia, "GOT"
    = aspartate aminotransferase) and the word is common (the acronym_collision rule in
    metamap_utils). Rare acronyms ("PCOS", "IBS") are kept. Cached next to lay_strings.tsv."""
    from metamap_utils import (ACRONYM_RE, COMMON_ZIPF as ACR_ZIPF, INDEX_SUBDIR, LAY_PATH,
                               MML_DIR, _postings)
    path = os.path.join(os.path.dirname(LAY_PATH), "lay_acronyms.txt")
    if os.path.exists(path) and os.path.getmtime(path) >= os.path.getmtime(LAY_PATH):
        with open(path, encoding="utf-8") as fh:
            return {line.strip() for line in fh if line.strip()}
    print("Finding abbreviation lay strings (one-time)...", file=sys.stderr)
    forms = {}
    for r in _postings(os.path.join(MML_DIR, INDEX_SUBDIR), "cuisourceinfo"):
        if len(r) < 6 or " " in r[3]:
            continue
        info = lay.get(r[3].lower())
        if info and info["cui"] == r[0]:
            forms.setdefault(r[3].lower(), set()).add(r[3])
    out = {w for w, fs in forms.items() if all(ACRONYM_RE.match(f) for f in fs)
           and zipf_frequency is not None and zipf_frequency(w, "en") >= ACR_ZIPF}
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(sorted(out)) + "\n")
    print(f"Wrote {len(out):,} abbreviation lay strings to {path}", file=sys.stderr)
    return out


class WeightRules:
    """Weight change in numbers, using the "weight" section of the vocabulary file. The parse
    patterns (dependency relations, number checks) are fixed; every word they look for comes
    from the file, including connectives ("of", "in", "to") and number signs ("+", "-")."""

    def __init__(self, cfg, vocab):
        sets = {k: {w.lower() for w in v} for k, v in cfg.items()
                if isinstance(v, list) and all(isinstance(w, str) for w in v)
                and not k.startswith("_")}
        self.units, self.loss_verbs, self.gain_verbs = (sets["units"], sets["loss_verbs"],
                                                        sets["gain_verbs"])
        self.nouns = self.units | sets.get("nouns", set())
        self.amount_nouns = sets.get("amount_nouns", set())
        self.reversal_verbs = sets.get("reversal_verbs", set())
        self.down, self.up = sets.get("down_words", set()), sets.get("up_words", set())
        self.cues = sets.get("from_to_cues", set())
        self.of_words, self.in_words = sets.get("of_words", set()), sets.get("in_words", set())
        self.to_words, self.signs = sets.get("to_words", set()), sets.get("number_signs", set())
        self.particles = cfg.get("particles", {})
        self.change_nouns = {k: v == "loss" for k, v in cfg.get("change_nouns", {}).items()}
        self.range = tuple(cfg.get("from_to_range", (0, float("inf"))))
        self.llt = {True: vocab.get(cfg["llt_loss"].lower()),
                    False: vocab.get(cfg["llt_gain"].lower())}
        if None in self.llt.values():
            sys.exit(f"Weight LLTs {cfg['llt_loss']!r}/{cfg['llt_gain']!r} not in MedDRA")
        units = "|".join(sorted((re.escape(u) for u in self.units), key=len, reverse=True))
        self.fused = re.compile(rf"^\d+(\.\d+)?(-\d+(\.\d+)?)?\+?({units})\.?$", re.I)

    def is_qty(self, t):
        """A weight unit with a number ("40 pounds", "11lbs")."""
        if self.fused.match(t.text):
            return True
        if t.lower_ in self.units or t.lemma_.lower() in self.units:
            return any(c.like_num for c in t.children) or \
                (t.i > 0 and (t.nbor(-1).like_num or t.nbor(-1).text in self.signs))
        return False

    def find(self, doc):
        """[(span, loss: bool)]"""
        out = []
        for v in doc:  # "lost 40 pounds", "put on a lot of weight"
            lemma = v.lemma_.lower()
            loss = lemma in self.loss_verbs
            if v.pos_ != "VERB" or not (loss or lemma in self.gain_verbs):
                continue
            need = self.particles.get(lemma)
            if need and not any(c.lower_ == need for c in v.children):
                continue
            for o in v.children:
                if o.dep_ not in {"dobj", "npadvmod", "attr", "nsubjpass"}:
                    continue
                obj = o
                if o.lemma_.lower() in self.amount_nouns:
                    obj = next((g for p in o.children if p.lower_ in self.of_words
                                for g in p.children if g.dep_ == "pobj"), o)
                obj = next((x for x in obj.subtree if x.lower_ in self.nouns
                            or x.lemma_.lower() in self.nouns or self.is_qty(x)), None)
                if obj is not None:
                    if obj.lower_ in self.nouns and obj.i == v.i + 1 and not self.is_qty(obj):
                        break  # "lost weight" is a MedDRA term already
                    s, e = min(v.i, obj.i), max(v.i, obj.i) + 1
                    if e - s <= 8:
                        out.append((doc[s:e], loss))
                    break
        for t in doc:  # "down 40 pounds", "40 lbs down", "up 5 lbs"
            if t.lower_ not in self.down | self.up:
                continue
            near = sorted(range(max(0, t.i - 3), min(len(doc), t.i + 4)),
                          key=lambda j: (abs(j - t.i), j < t.i))  # nearest, after first
            for j in near:
                if j != t.i and self.is_qty(doc[j]):
                    out.append((doc[min(t.i, j):max(t.i, j) + 1], t.lower_ in self.down))
                    break
        for t in doc:  # "went from 266 to 252", "235 down to 205lbs"
            if t.lower_ not in self.to_words or t.i == 0 or t.i + 1 >= len(doc):
                continue
            a = t.nbor(-1) if t.nbor(-1).like_num else (
                t.nbor(-2) if t.i > 1 and t.nbor(-1).lower_ in self.down | self.up | self.units
                and t.nbor(-2).like_num else None)
            b = t.nbor(1)
            num_b = re.match(r"^(\d+(\.\d+)?)", b.text)
            if a is None or not num_b:
                continue
            try:
                na, nb = float(a.text.replace(",", "")), float(num_b.group(1))
            except ValueError:
                continue
            lo, hi = self.range
            if not (lo <= na <= hi and lo <= nb <= hi) or na == nb:
                continue
            window = doc[max(t.sent.start, a.i - 4):min(t.sent.end, b.i + 3)]
            if any(x.lower_ in self.nouns or self.fused.match(x.text) or x.lower_ in self.cues
                   for x in window):
                out.append((doc[a.i:b.i + 1], na > nb))
        for t in doc:  # "weight drop", "drop in weight"
            if t.lower_ not in self.nouns - self.units:
                continue
            h = t.head
            noun = h if t.dep_ in {"compound", "nmod"} and h.lemma_.lower() in self.change_nouns \
                else (h.head if t.dep_ == "pobj" and h.lower_ in self.in_words
                      and h.head.lemma_.lower() in self.change_nouns else None)
            if noun is not None:
                out.append((doc[min(t.i, noun.i):max(t.i, noun.i) + 1],
                            self.change_nouns[noun.lemma_.lower()]))
        for v in doc:  # "helped to reverse the weight gain"
            if v.lemma_.lower() not in self.reversal_verbs:
                continue
            gain = next((o for o in v.children if o.dep_ == "dobj"
                         and o.lemma_.lower() in self.gain_verbs
                         and any(c.lower_ in self.nouns for c in o.children)), None)
            if gain is not None:
                out.append((doc[v.i:gain.i + 1], True))
        return out


def _words(cfg, key):
    return {w.lower() for w in cfg.get(key, [])}


class EatingRules:
    """How much the poster eats and how fast they get full, from the "eating" section of the
    vocabulary file: "can't eat as much", "eating even less" -> Decreased appetite; "eat
    more" -> Increased appetite; "getting fuller more quickly", "fill up fast" -> Early
    satiety. The amount word must hang on the eat verb, so "eat less sugar" (a diet) is out."""

    def __init__(self, cfg, vocab):
        self.eat, self.less, self.more = (_words(cfg, "eat_verbs"), _words(cfg, "less_words"),
                                          _words(cfg, "more_words"))
        self.amount = self.less | self.more | _words(cfg, "amount_words")
        self.unable, self.full = _words(cfg, "unable_words"), _words(cfg, "full_words")
        self.speed = _words(cfg, "speed_words")
        self.fill = {k.lower(): v.lower() for k, v in cfg.get("fill_verbs", {}).items()}
        self.llt = {k: vocab.get(cfg[k].lower()) for k in ("llt_less", "llt_more", "llt_full")}
        if None in self.llt.values():
            sys.exit(f"Eating LLTs {[cfg[k] for k in self.llt]} not all in MedDRA")

    def find(self, doc):
        """[(span, llt)]"""
        out = []
        for v in doc:
            if v.lemma_.lower() not in self.eat or v.pos_ != "VERB":
                continue
            amount = [c for c in v.children if c.dep_ in {"advmod", "dobj", "npadvmod", "acomp"}
                      and c.lemma_.lower() in self.amount]
            for o in v.children:  # "more than 1/3 (of a meal)": an amount on a number
                if o.dep_ == "dobj" and o.like_num:
                    amount += [c for c in o.children if c.lemma_.lower() in self.amount]
            if not amount:
                continue
            words = {a.lemma_.lower() for a in amount} | \
                {g.lemma_.lower() for a in amount for g in a.children}
            unable = v.head.lemma_.lower() in self.unable and v.dep_ == "xcomp"
            if words & self.less or negation_reason(doc[v.i:v.i + 1]) or unable:
                llt = self.llt["llt_less"]
            elif words & self.more:
                llt = self.llt["llt_more"]
            else:
                continue
            ids = [v.i] + [a.i for a in amount] + ([v.head.i] if unable else []) + \
                [o.i for o in v.children if o.dep_ == "dobj" and o.like_num]
            s, e = min(ids), max(ids) + 1
            if e - s <= 8:
                out.append((doc[s:e], llt))
        for t in doc:  # "full faster", "get full quickly", "fill up fast", "fuller"
            lemma = t.lemma_.lower()
            full = lemma in self.full and t.pos_ == "ADJ" and \
                t.dep_ in {"acomp", "oprd", "xcomp", "ROOT", "conj", "advcl"}
            fill = lemma in self.fill and any(c.lower_ == self.fill[lemma] for c in t.children)
            if not (full or fill) or negation_reason(doc[t.i:t.i + 1]):
                continue
            heads = [t, t.head] if full else [t]
            speed = [c for h in heads for c in h.children
                     if c.dep_ == "advmod" and c.lemma_.lower() in self.speed]
            if not speed and not (full and "Cmp" in t.morph.get("Degree")):
                continue
            ids = [t.i] + [x.i for x in speed]
            s, e = min(ids), max(ids) + 1
            if e - s <= 6:
                out.append((doc[s:e], self.llt["llt_full"]))
        return out


class DirectionRules:
    """A change in a normal function, from the "direction" section of the vocabulary file:
    "no appetite" -> Decreased appetite, "hungrier" -> Increased appetite. The direction comes
    from the parse (direction_cue); the MedDRA term from direction words put before or after
    the symptom word and looked up in MedDRA names and UMLS lay strings (direction_llt)."""

    def __init__(self, cfg, vocab, lay, llt_words):
        self.vocab, self.lay, self.llt_words = vocab, lay, llt_words
        self.dec, self.inc = tuple(cfg.get("dec_words", [])), tuple(cfg.get("inc_words", []))
        self.swap = cfg.get("swap", {})
        self.less, self.as_words = _words(cfg, "less_words"), _words(cfg, "as_words")
        self.more, self.reducing = _words(cfg, "more_words"), _words(cfg, "reducing_verbs")
        self.term_words = self.dec + self.inc + tuple(cfg.get("term_words", []))
        self._hlt_dirs, self._head_hlt = None, None

    def lookup_phrase(self, text):
        if text in self.vocab:
            return self.vocab[text]
        r = self.lay.get(text)
        return self.vocab.get(r["llt_key"]) if r else None

    def names_direction(self, name):
        n = f" {name.lower()} "
        return any(f" {w} " in n for w in self.term_words)

    def cue(self, span):
        """'dec' | 'inc' | None: negation, a less word, "not as ...", a reducing or resolving
        verb ("curb my appetite", "cravings subsided"); a comparative ("hungrier") or "more"."""
        root = span.root
        neg = negation_reason(span)
        if neg and neg != "negated:matrix":  # a negated "feel like/think" says nothing
            return "dec"
        kids = list(root.children)
        if any(c.lemma_.lower() in self.less and c.dep_ in {"advmod", "amod"} for c in kids):
            return "dec"
        if any(c.lower_ in self.as_words and c.dep_ == "advmod" for c in kids) and \
                _has_neg_child(clause_verb(root)):
            return "dec"  # "not as hungry"
        for r in dict.fromkeys([root, _coord_head(root)]):  # "lost weight and all her cravings"
            h = r.head
            if r.dep_ in {"dobj", "nsubj", "nsubjpass", "compound", "poss", "ROOT"} and (
                    h.lemma_.lower() in self.reducing | RESOLVE_VERBS or
                    any(c.dep_ in {"amod", "acl"} and c.lemma_.lower() in self.reducing
                        for c in r.children)):
                return "dec"
        if "Cmp" in root.morph.get("Degree") and root.lower_ not in self.less | self.more:
            return "inc"
        if any(c.lower_ in self.more and c.dep_ in {"advmod", "amod"} for c in kids):
            return "inc"
        return None

    def _hlt_direction(self, hlt, cue):
        """A MedDRA group (HLT) holding both an increased and a decreased term (a function
        with a normal level, like appetite or libido): its PT for the cue's direction."""
        if self._hlt_dirs is None:
            self._hlt_dirs = {}
            for x in self.vocab.values():
                pt = x["pt_name"].lower()
                for d in ("increased", "decreased"):
                    if pt.startswith(d + " ") or pt.endswith(" " + d):
                        self._hlt_dirs.setdefault(x.get("hlt_name"), {}).setdefault(d, set()).add(pt)
        dirs = self._hlt_dirs.get(hlt, {})
        want = dirs.get("decreased" if cue == "dec" else "increased", set())
        return self.vocab.get(next(iter(want))) if len(dirs) == 2 and len(want) == 1 else None

    def _hlts_for_word(self, lemma):
        """The one MedDRA group with an increased/decreased pair whose terms end in this word
        ("craving" -> Food craving -> Appetite disorders), else ()."""
        if self._head_hlt is None:
            self._head_hlt = {}
            for name, x in self.vocab.items():
                self._head_hlt.setdefault(name.split()[-1], set()).add(x.get("hlt_name"))
            self._hlt_direction(None, "dec")  # build the group index
        hl = [h for h in self._head_hlt.get(lemma, set()) if len(self._hlt_dirs.get(h, {})) == 2]
        return tuple(hl) if len(hl) == 1 else ()

    def llt(self, words, cue, base_hlts=()):
        """The MedDRA term for a direction applied to a word: direction words before/after it
        ("no appetite", "increased hunger"), else the other direction's term turned around
        ("Increased appetite" -> "Decreased appetite"), else the word's MedDRA group."""
        mine, other = (self.dec, self.inc) if cue == "dec" else (self.inc, self.dec)

        def templates(dirs):
            for x in words:
                for d in dirs:
                    yield f"{d} {x}"
                    yield f"{x} {d}"

        def usable(llt):  # "No pain" is a finding; weight change is the weight pass's job
            return llt is not None and not llt["llt_name"].lower().startswith("no ") and \
                llt.get("pt_name") not in GENERIC_PTS and llt.get("soc_name") != "Investigations"
        for t in templates(mine):
            llt = self.lookup_phrase(t)
            if usable(llt):
                return llt
        for t in templates(other):
            llt = self.lookup_phrase(t)
            if llt is None:
                continue
            for name in (llt["llt_name"].lower(), llt["pt_name"].lower()):
                for a, b in self.swap.items():
                    if a in name and b in mine:  # turn toward the cue's direction only
                        swapped = self.vocab.get(name.replace(a, b))
                        if usable(swapped):
                            return swapped
        for hlt in base_hlts:  # "fewer cravings": Food craving's group -> Decreased appetite
            llt = self._hlt_direction(hlt, cue)
            if usable(llt):
                return llt
        return None

    def apply(self, doc, cands, covered):
        """Re-code candidates whose parse shows a direction ("not as hungry": Hunger ->
        Decreased appetite), then code uncovered MedDRA words that carry one ("no appetite").
        Weight, eating and parse-built (reworded, composed) candidates are left alone."""
        out = []
        for c in cands:
            llt = c["llt"]
            if c["match_type"] in {"weight", "eating", "reworded", "composed"} or \
                    llt.get("pt_name") in GENERIC_PTS or llt.get("soc_name") == "Investigations" \
                    or self.names_direction(llt.get("llt_name", "")):
                out.append(c)
                continue
            cue = self.cue(c["span"])
            new = None
            if cue:
                words = [c["span"].root.lemma_.lower(), c["span"].text.lower(),
                         llt.get("llt_name", "").lower(), llt.get("pt_name", "").lower()]
                new = self.llt([w for w in dict.fromkeys(words) if w], cue)
            if new is None or new.get("pt_name") == llt.get("pt_name"):
                out.append(c)  # "no nausea": no direction term, stays a (negated) Nausea
            else:
                out.append({**c, "llt": new, "match_type": "direction",
                            "direction_of": llt.get("llt_name", "")})
        for t in doc:  # words that are not terms themselves: "no appetite"
            if t.i in covered or t._.drug_role or t.pos_ not in {"NOUN", "ADJ"} or t.is_stop \
                    or not t.is_alpha or len(t) < 4 or \
                    not ({t.lower_, t.lemma_.lower()} & self.llt_words):
                continue
            cue = self.cue(doc[t.i:t.i + 1])
            if cue is None:
                continue
            words = list(dict.fromkeys([t.lemma_.lower(), t.lower_] + derived_forms(t.lemma_)))
            llt = self.llt(words, cue, self._hlts_for_word(t.lemma_.lower()))
            if llt is not None:
                out.append({"span": doc[t.i:t.i + 1], "match_type": "direction", "llt": llt,
                            "fuzzy_dist": 0, "direction_of": t.text})
                covered.add(t.i)
        return out


class SimpleFinder:
    def __init__(self, nlp, vocab, crosswalk=None, lay=None, fuzzy=True, effect_vocab=None,
                 reworded=True, linker=None, bert_threshold=0.85, composed=True):
        self.vocab, self.crosswalk = vocab, crosswalk or {}
        self.linker, self.bert_threshold = linker, bert_threshold  # bert_utils.Linker (--bert)
        self.composed = composed
        ev = effect_vocab or {}
        self.weight = WeightRules(ev["weight"], vocab) if "weight" in ev else None
        self.eating = EatingRules(ev["eating"], vocab) if "eating" in ev else None
        self.lay = lay or {}
        if self.lay:  # drop "ate", "got", "mg": abbreviations that are also common words
            drop = lay_acronyms(self.lay)
            self.lay = {k: v for k, v in self.lay.items() if k not in drop}
        self.fuzzy = fuzzy
        self.llt_words = llt_words_of(vocab)
        self.direction = DirectionRules(ev["direction"], vocab, self.lay, self.llt_words) \
            if "direction" in ev else None
        # Patterns are lemmatised with the tagger only: the parser and NER are not needed.
        self.lemma_pipe = [p for p in nlp.pipe_names
                           if p not in ("tok2vec", "tagger", "attribute_ruler", "lemmatizer")]
        print("Building MedDRA matchers...", file=sys.stderr)
        self.keys = {}  # matcher id hash -> term name
        self.pattern_pos = {}  # one-word term name -> coarse POS of its lemma pattern
        self.term_lemmas = {"M": {}, "L": {}}  # term name -> its lemmas (for reword_pass)
        from metamap_utils import ACRONYM_RE
        self.meddra_lower, _ = self._matchers(nlp, list(vocab), "M", lemma=False)
        # Acronym LLTs (AIDS, ADD) match only as written: their lemmas are words ("aid", "add").
        _, self.meddra_lemma = self._matchers(
            nlp, [n for n in vocab if not ACRONYM_RE.match(vocab[n]["llt_name"])], "M",
            lower=False)
        if self.lay:
            print(f"Building matchers for {len(self.lay):,} UMLS lay strings...", file=sys.stderr)
            # Lemmas only for multi-word strings: one-word lemma matches are mostly
            # collisions ("eat" ~ "ate", "pens" ~ "pent").
            self.lay_lower, _ = self._matchers(nlp, list(self.lay), "L", lemma=False)
            _, self.lay_lemma = self._matchers(
                nlp, [k for k in self.lay if " " in k], "L", lower=False)
        one_word = [n for n in vocab if " " not in n and len(n) >= FUZZY_MIN_LEN]
        one_word += [s for s in self.lay if " " not in s and len(s) >= FUZZY_MIN_LEN
                     and s not in vocab]
        self.fuzzy_choices = one_word
        self.llt_by_lemmas = {}  # LLT lemmas -> name, for parse-built phrases (composed)
        for name, lem in self.term_lemmas["M"].items():
            self.llt_by_lemmas.setdefault(tuple(lem), name)
        self.reword = None
        if reworded:
            from reword_pass import RewordPass
            print("Building reworded-term index...", file=sys.stderr)
            self.reword = RewordPass(nlp, vocab, self.term_lemmas["M"], self.lay,
                                     self.term_lemmas["L"])

    def _matchers(self, nlp, names, prefix, lower=True, lemma=True):
        """PhraseMatchers on LOWER and LEMMA over names; self.keys maps match ids back."""
        m_lower = PhraseMatcher(nlp.vocab, attr="LOWER")
        m_lemma = PhraseMatcher(nlp.vocab, attr="LEMMA")
        for name in names:
            key = f"{prefix}:{name}"
            self.keys[nlp.vocab.strings.add(key)] = name
            if lower:
                m_lower.add(key, [nlp.make_doc(name)])
        if lemma:
            for name, doc in zip(names, nlp.pipe(names, disable=self.lemma_pipe,
                                                 batch_size=2000)):
                m_lemma.add(f"{prefix}:{name}", [doc])
                self.term_lemmas[prefix][name] = [t.lemma_.lower() for t in doc if t.is_alpha]
                if len(doc) == 1:
                    self.pattern_pos[name] = POS_CLASS.get(doc[0].pos_)
        return m_lower, m_lemma

    # ----------------------------------------------------------------------------------
    def _phrase_matches(self, doc, matchers, covered):
        """Longest non-overlapping matches of (match_type, matcher) pairs, skipping covered
        tokens and spans of function words only. Returns [(span, name, match_type)]."""
        found = []
        for mtype, matcher in matchers:
            for mid, s, e in matcher(doc):
                span, name = doc[s:e], self.keys[mid]
                if mtype.endswith("lemma") and len(span) == 1 and \
                        POS_CLASS.get(span[0].pos_) != self.pattern_pos.get(name):
                    continue
                found.append((span, name, mtype))
        best = {}
        for span, name, mtype in found:  # lower wins over lemma for the same span
            if any(i in covered for i in range(span.start, span.end)) or not is_content(span):
                continue
            best.setdefault((span.start, span.end), (span, name, mtype))
        return [best[(sp.start, sp.end)]
                for sp in filter_spans([sp for sp, _, _ in best.values()])]

    # ----------------------------------------------------------------------------------
    def _composed(self, doc):
        """Subject + verb / predicate adjective and verb + object pairs from the parse
        (a pronoun subject resolved by coreferee), looked up by lemmas, in either order, in
        MedDRA names: "tongue feels burnt" -> Burning tongue, "it [blood pressure] has
        dropped" -> Blood pressure dropped, "gaining weight" -> Weight gain."""
        out = []
        for t in doc:
            if t.pos_ not in {"VERB", "AUX"}:
                continue
            subjects = [c for c in t.children if c.dep_ in {"nsubj", "nsubjpass"}]
            preds = ([t] if t.pos_ == "VERB" else []) + \
                [c for c in t.children if c.dep_ in {"acomp", "attr", "oprd"}
                 and c.pos_ in {"ADJ", "VERB"}]
            pairs = [(n, p, s) for s in subjects for n in [resolve_noun(s)]
                     if n is not None for p in preds]
            if t.pos_ == "VERB":
                pairs += [(o, t, o) for o in t.children
                          if o.dep_ == "dobj" and o.pos_ in {"NOUN", "PROPN"}]
            for noun, pred, anchor in pairs:
                if noun._.drug_role or pred._.drug_role or pred.is_stop or noun.is_stop or \
                        _person_kind(noun) is not None:
                    continue
                mods = [c for c in noun.lefts if c.dep_ in {"compound", "amod"} and not c.is_stop]
                noun_lem = [c.lemma_.lower() for c in mods] + [noun.lemma_.lower()]
                ids = [anchor.i, pred.i] + ([c.i for c in mods] if anchor is noun else [])
                s, e = min(ids), max(ids) + 1
                name = self.llt_by_lemmas.get(tuple(noun_lem + [pred.lemma_.lower()])) or \
                    self.llt_by_lemmas.get(tuple([pred.lemma_.lower()] + noun_lem))
                if name and e - s <= 6:
                    out.append({"span": doc[s:e], "match_type": "composed",
                                "llt": self.vocab[name]})
        return out

    @staticmethod
    def _longest(fixed, cands, extra):
        """Merge extra into cands where spans overlap: the longest span wins (ties: the
        earlier candidate); extra must not touch the fixed (weight, eating) candidates."""
        fixed_tok = {i for c in fixed for i in range(c["span"].start, c["span"].end)}
        extra = [c for c in extra if not any(i in fixed_tok
                                             for i in range(c["span"].start, c["span"].end))]
        allc = cands + extra
        keep = {(s.start, s.end) for s in filter_spans([c["span"] for c in allc])}
        out, seen = [], set()
        for c in allc:
            k = (c["span"].start, c["span"].end)
            if k in keep and k not in seen:
                out.append(c)
                seen.add(k)
        return out

    def find(self, doc, mml_hits=None, bert_hits=None):
        cands, covered = [], set()
        unmapped = []  # MetaMapLite hits with no MedDRA LLT: SapBERT may code them (--bert)

        def add(c):
            cands.append(c)
            covered.update(range(c["span"].start, c["span"].end))

        # 0. Weight change in numbers (drug-specific words from the vocabulary file)
        if self.weight:
            for sp, loss in self.weight.find(doc):  # verb phrases first, then the rest
                if not any(i in covered for i in range(sp.start, sp.end)):
                    add({"span": sp, "match_type": "weight", "llt": self.weight.llt[loss]})

        # 0b. Eating amount and fullness (words from the vocabulary file)
        if self.eating:
            for sp, llt in self.eating.find(doc):
                if not any(i in covered for i in range(sp.start, sp.end)):
                    add({"span": sp, "match_type": "eating", "llt": llt})
        fixed = list(cands)  # weight and eating: never replaced by a longer phrase

        # 1-2. MedDRA names
        for sp, name, mtype in self._phrase_matches(
                doc, [("exact", self.meddra_lower), ("lemma", self.meddra_lemma)], covered):
            add({"span": sp, "match_type": mtype, "llt": self.vocab[name]})
        # 2b. Parse-built phrases: a longer composed match replaces the MedDRA matches inside
        # it ("burnt" -> Burn gives way to "tongue feels burnt" -> Burning tongue)
        if self.composed:
            cands = fixed + self._longest(fixed, cands[len(fixed):], self._composed(doc))
            covered = {i for c in cands for i in range(c["span"].start, c["span"].end)}

        # 3. MetaMapLite concepts that map to MedDRA
        if mml_hits:
            from metamap_utils import acronym_collision, choose_concept
            for h in sorted(mml_hits, key=lambda h: h["start"] - h["end"]):  # longest first
                concept, row = choose_concept(h["concepts"], self.crosswalk, h["text"])
                if acronym_collision(h["text"], concept):  # "plan" -> PLAN
                    continue
                if row is None or row["llt_key"] not in self.vocab:
                    unmapped.append((h, concept))
                    continue
                sp = doc.char_span(h["start"], h["end"], alignment_mode="expand")
                if sp is None or any(i in covered for i in range(sp.start, sp.end)) \
                        or not is_content(sp):
                    continue
                add({"span": sp, "match_type": "metamap", "llt": self.vocab[row["llt_key"]],
                     "umls": {"cui": concept["cui"], "umls_name": concept["preferred_name"],
                              "semtypes": ",".join(concept["semtypes"]),
                              "map_method": row["map_method"]}})

        # 4. UMLS lay strings of MedDRA-mapped concepts
        if self.lay:
            for sp, string, _ in self._phrase_matches(
                    doc, [("lay", self.lay_lower), ("lay_lemma", self.lay_lemma)], covered):
                info = self.lay[string]
                if info["llt_key"] not in self.vocab:
                    continue
                add({"span": sp, "match_type": "lay", "llt": self.vocab[info["llt_key"]],
                     "umls_string": string,
                     "umls": {"cui": info["cui"], "umls_name": "", "semtypes": "",
                              "map_method": f"lay:{info['src']}"}})

        # 4b. Rewordings of a symptom term ("scalp hurts" -> Scalp pain)
        if self.reword:
            for c in self.reword.find(doc, covered):
                cands.append(c)

        # 5. Misspellings of one-word terms
        if self.fuzzy:
            for tok in doc:
                if tok.i in covered or not self._misspelling_candidate(tok):
                    continue
                w = tok.lower_
                max_d = 1 if len(w) < 8 else 2
                hit = process.extractOne(w, self.fuzzy_choices, scorer=DamerauLevenshtein.distance,
                                         score_cutoff=max_d)
                if not hit:
                    continue
                name, dist = hit[0], hit[1]
                key = name if name in self.vocab else self.lay[name]["llt_key"]
                if key not in self.vocab:
                    continue
                c = {"span": doc[tok.i:tok.i + 1], "match_type": "fuzzy", "llt": self.vocab[key],
                     "fuzzy_dist": dist}
                if name not in self.vocab:
                    c["umls_string"] = name
                add(c)

        # 5b. Direction of a normal function ("no appetite" -> Decreased appetite)
        if self.direction:
            cands = self.direction.apply(doc, cands, covered)

        # 6. Pretrained BERT (on unless --no-bert): last, so every rule-based code goes first
        if self.linker is not None:
            from bert_utils import link_spans
            mml = []  # unmapped concepts of 2+ content words ("brain fog"); a bare word
            for h, concept in unmapped:  # links to a disorder ("seeing" -> visual hallucination)
                sp = doc.char_span(h["start"], h["end"], alignment_mode="expand")
                if sp is not None and sum(t.is_alpha and not t.is_stop for t in sp) >= 2:
                    mml.append((sp, {"cui": concept["cui"], "umls_name": concept["preferred_name"],
                                     "semtypes": ",".join(concept["semtypes"])}))
            cands += link_spans(doc, mml, covered, self.linker, self.vocab, self.bert_threshold,
                                "sapbert")
            ner = []
            for h in bert_hits or []:
                sp = doc.char_span(h["start"], h["end"], alignment_mode="expand")
                if sp is not None:
                    ner.append((sp, {"cui": "", "umls_name": "", "semtypes": h["label"]}))
            cands += link_spans(doc, ner, covered, self.linker, self.vocab, self.bert_threshold,
                                "bert_ner")

        return sorted(cands, key=lambda c: c["span"].start)

    def _misspelling_candidate(self, tok):
        """An alphabetic word that is not a known English word or a MedDRA word."""
        w = tok.lower_
        if not tok.is_alpha or len(w) < FUZZY_MIN_LEN or tok.pos_ in FUNCTION_POS \
                or w in self.llt_words or tok.ent_type_ == "DRUG" or tok._.drug_role:
            return False
        if tok.text.isupper() and len(tok) <= MAX_ACRONYM_LEN:
            return False  # an abbreviation, not a typo
        # No word vector in the lg model: real rare words ("ramping", "snacking") have one.
        if not tok.is_oov:
            return False
        return zipf_frequency is None or zipf_frequency(w, "en") < COMMON_ZIPF


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
DEFAULT_VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "effect_vocab_glp1.json")


def load_effect_vocab(path):
    """The drug-specific word file (weight, eating, direction sections), or None for ""."""
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def find_candidates(texts_drugs, nlp, finder, mml_hits=None, bert_hits=None):
    """Yield (doc, candidates) per post. texts_drugs: (text, drug) pairs; mml_hits / bert_hits:
    optional MetaMapLite / NER hit lists aligned with them."""
    mml = iter(mml_hits) if mml_hits is not None else None
    bert = iter(bert_hits) if bert_hits is not None else None
    for doc in parse_posts(nlp, texts_drugs, finder.llt_words):
        yield doc, finder.find(doc, next(mml) if mml is not None else None,
                               next(bert) if bert is not None else None)


# Selftest fixtures (also used by drug_attribution.py --selftest): the demo MedDRA vocabulary
# (pipeline_common.demo_vocab), a fake crosswalk and fake UMLS lay strings; no Java, no models.
SELFTEST_XW = {"C9000001": {"llt_key": "eructation", "map_method": "preferred"},
               "C0027497": {"llt_key": "nausea", "map_method": "preferred"},
               "C9000003": {"llt_key": "headache", "map_method": "synonym"},
               "C0020175": {"llt_key": "hunger", "map_method": "preferred"},
               "C9000004": {"llt_key": "scalp pain", "map_method": "preferred"}}
SELFTEST_LAY = {"increased hunger": {"cui": "C0232461", "src": "CHV",
                                     "llt_key": "increased appetite"},
                "exhausted": {"cui": "C0392674", "src": "SNMI",  # real UMLS string
                              "llt_key": "exhaustion"}}


def _fake_hit(text, phrase, cui, name, st="sosy", string=None):
    """A synthetic MetaMapLite hit for selftests (no Java needed)."""
    i = text.index(phrase)
    return {"start": i, "end": i + len(phrase), "text": phrase,
            "concepts": [{"cui": cui, "preferred_name": name, "concept_string": string or name,
                          "semtypes": st if isinstance(st, list) else [st], "sources": []}]}


class FakeLinker:
    """Stands in for bert_utils.Linker in selftests: phrase -> (llt_key, string, cosine)."""
    table = {"scalp hurts": ("scalp pain", "scalp pain", 0.86),
             "brain fog": ("fatigue", "mental fatigue", 0.88),
             "wiped": ("exhaustion", "wiped out", 0.60)}

    def link(self, texts, k=1):
        return [[self.table.get(t.lower(), ("headache", "headache", 0.10))] for t in texts]


def selftest_finder(nlp, linker=None):
    return SimpleFinder(nlp, demo_vocab(), crosswalk=SELFTEST_XW, lay=SELFTEST_LAY,
                        effect_vocab=load_effect_vocab(DEFAULT_VOCAB), linker=linker)


def selftest(nlp):
    """Each case: the candidates must include these (LLT name, match_type) pairs. No filters
    run here, so negated, generic or off-drug mentions are still candidates."""
    finder = selftest_finder(nlp)
    cases = [
        ("Week 3 on Ozempic: my headache isnt bad but the nausua is awful.",
         [("Headache", "exact"), ("Nausea", "fuzzy")]),
        ("On Ozempic the NAUSUA is awful.", [("Nausea", "fuzzy")]),  # shouted typo: 6 letters
        ("Ozempic gave me no headache or nausea.", [("Headache", "exact"), ("Nausea", "exact")]),
        ("I get headaches from the Ozempic.", [("Headache", "lemma")]),
        ("I've lost 40 pounds since starting Ozempic.", [("Weight decreased", "weight")]),
        ("I'm on Wegovy and I'm down 30 lbs.", [("Weight decreased", "weight")]),
        ("I started Mounjaro and went from 266 to 252.", [("Weight decreased", "weight")]),
        ("I need to lose 60 lbs.", [("Weight decreased", "weight")]),   # a goal: still found
        ("I'm on Ozempic and the weight drop is great.", [("Weight decreased", "weight")]),
        ("I'm on Ozempic and it helped to reverse the weight gain.",
         [("Weight decreased", "weight")]),
        ("I'm on Ozempic and I cannot eat as much as I used to.",
         [("Decreased appetite", "eating")]),
        ("I'm on Wegovy and I'm eating even less than before.",
         [("Decreased appetite", "eating")]),
        ("I'm on Mounjaro and I am getting fuller more quickly.", [("Early satiety", "eating")]),
        ("Since starting Ozempic my stools are harder.", [("Stools hard", "composed")]),
        ("On Mounjaro I have no appetite.", [("Decreased appetite", "direction")]),
        ("I'm on Ozempic and I don't have many cravings.", [("Decreased appetite", "direction")]),
        ("Since Wegovy I added walking and my ADD is worse.", [("ADD", "exact")]),
    ]
    absent = [  # (text, LLT name that must NOT be a candidate)
        ("I'm on Wegovy and I eat less sugar now.", "Decreased appetite"),  # a diet
        ("Mounjaro plus my Ozempic.", "Nausea"),                             # drug names only
        ("On Ozempic my NAUSA is back.", "Nausea"),  # all caps, <= 5 letters: an abbreviation
    ]
    ok = True
    texts = [(t, "ozempic") for t, _ in cases] + [(t, "ozempic") for t, _ in absent]
    results = list(find_candidates(texts, nlp, finder))
    for (text, want), (doc, cands) in zip(cases, results):
        got = {(c["llt"]["llt_name"], c["match_type"]) for c in cands}
        good = set(want) <= got
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {text}\n        want={sorted(want)} got={sorted(got)}")
    for (text, name), (doc, cands) in zip(absent, results[len(cases):]):
        got = {c["llt"]["llt_name"] for c in cands}
        good = name not in got
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {text}\n        must not find {name!r}; got={sorted(got)}")

    print("-- MetaMapLite (synthetic hits)")
    mml = [  # (text, hit, expected (LLT, match_type), or None: nothing coded on the hit)
        ("On Ozempic I get really bad sulfur burps.", ("sulfur burps", "C9000001", "Eructation"),
         ("Eructation", "metamap")),
        ("Ozempic gave me nausea.", ("nausea", "C0027497", "Nausea"),
         ("Nausea", "exact")),                                   # exact MedDRA wins the overlap
        ("Wegovy left me with brain fog.", ("brain fog", "C9000002", "Brain fog"), None),
        ("Since starting Wegovy I am hungrier than ever.", ("hungrier", "C0020175", "Hunger"),
         ("Increased appetite", "direction")),                   # UMLS lay-string template
        ("Since starting Wegovy I'm not as hungry.", ("hungry", "C0020175", "Hunger"),
         ("Decreased appetite", "direction")),                   # swapped direction word
    ]
    for (text, h, want), (doc, cands) in zip(mml, find_candidates(
            [(t, "ozempic") for t, _, _ in mml], nlp, finder,
            mml_hits=[[_fake_hit(t, *h)] for t, h, _ in mml])):
        got = {(c["llt"]["llt_name"], c["match_type"]) for c in cands}
        good = want in got if want else not any(h[0] in c["span"].text for c in cands)
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {text}\n        want={want or 'nothing'} "
              f"got={sorted(got)}")

    print("-- BERT NER + SapBERT linking (fake NER hits and fake linker)")
    bert_finder = selftest_finder(nlp, linker=FakeLinker())

    def ner(text, phrase):
        i = text.index(phrase)
        return {"start": i, "end": i + len(phrase), "text": phrase, "label": "sign_symptom",
                "score": 0.9}
    bc = [  # (text, NER phrases, MetaMapLite hits, want (LLT, match_type) or None, phrase)
        ("Since Ozempic my scalp hurts badly.", ["scalp hurts"], [],
         ("Scalp pain", "bert_ner"), "scalp hurts"),
        ("On Wegovy I was wiped all week.", ["wiped"], [], None, "wiped"),  # below threshold
        ("Ozempic gave me nausea.", ["nausea"], [], ("Nausea", "exact"), "nausea"),  # no double
        ("Wegovy left me with brain fog.", [], [("brain fog", "C9000002", "Brain fog")],
         ("Fatigue", "sapbert"), "brain fog"),                  # unmapped concept re-coded
    ]
    for text, nh, mh, want, phrase in bc:
        (doc, cands), = find_candidates(
            [(text, "ozempic")], nlp, bert_finder,
            mml_hits=[[_fake_hit(text, *h) for h in mh]], bert_hits=[[ner(text, p) for p in nh]])
        got = sorted((c["llt"]["llt_name"], c["match_type"]) for c in cands)
        on = [c for c in cands if phrase in c["span"].text]
        good = (want in got and len(on) == 1) if want else not on
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {text}\n        want={want or 'nothing coded'} "
              f"got={got}")

    print("-- candidate row round trip")
    from pipeline_common import row_to_cand
    bad = 0
    for doc, cands in results:
        for c in cands:
            back = row_to_cand(doc, cand_to_row(c))
            bad += back is None or back["span"].text != c["span"].text
    ok &= bad == 0
    print(f"[{'PASS' if bad == 0 else 'FAIL'}] every candidate maps back to its tokens")
    print("selftest", "passed" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="glp1_single_drug_5pct_subset.csv")
    ap.add_argument("--output", default="symptom_candidates.csv")
    ap.add_argument("--meddra-dir", default="meddra_29_1")
    ap.add_argument("--nrows", type=int)
    ap.add_argument("--model", default="en_core_web_lg")
    ap.add_argument("--text", help="print the candidates for one text and exit")
    ap.add_argument("--selftest", action="store_true",
                    help="run the built-in tests (demo vocabulary; no Java, no models)")
    ap.add_argument("--vocab", default=DEFAULT_VOCAB,
                    help="drug-specific effect vocabulary (JSON); \"\" turns the weight, eating "
                         "and direction passes off")
    ap.add_argument("--no-metamap", action="store_true",
                    help="no MetaMapLite concepts or UMLS lay strings (no Java needed)")
    ap.add_argument("--no-bert", action="store_true",
                    help="no BERT NER / SapBERT linking (no torch/transformers needed)")
    ap.add_argument("--bert-ner", default="d4data,ade",
                    help="NER models (bert_utils.NER_MODELS keys), comma list (default: %(default)s)")
    ap.add_argument("--bert-threshold", type=float, default=0.85,
                    help="minimum SapBERT cosine to code a span (default %(default)s; chosen on "
                         "the gold set, checked on sample100)")
    ap.add_argument("--no-composed", action="store_true",
                    help="turn off parse-built phrases (\"tongue feels burnt\" -> Burning tongue)")
    ap.add_argument("--no-reworded", action="store_true", help="turn off the reworded pass")
    ap.add_argument("--no-fuzzy", action="store_true", help="turn off misspelling matches")
    ap.add_argument("--no-coref", action="store_true",
                    help="no coreferee (faster; pronouns such as \"it\" are then not resolved)")
    args = ap.parse_args()

    if args.selftest:
        nlp, _ = build_nlp(args.model, use_coreferee=not args.no_coref)
        sys.exit(0 if selftest(nlp) else 1)
    if not os.path.isdir(args.meddra_dir):
        ap.error(f"MedDRA folder {args.meddra_dir!r} not found (see README: mdb_export.py)")
    vocab = load_meddra(args.meddra_dir)
    print(f"Loaded {len(vocab):,} current MedDRA LLTs", file=sys.stderr)
    effect_vocab = load_effect_vocab(args.vocab)
    if effect_vocab:
        print(f"Loaded effect vocabulary {args.vocab} "
              f"({', '.join(k for k in effect_vocab if not k.startswith('_'))})", file=sys.stderr)

    if args.text:
        df = pd.DataFrame({"body": [args.text], "drug_name": [""], "id": [""]})
    else:
        df = pd.read_csv(args.input, nrows=args.nrows)
        df["body"] = df["body"].fillna("").astype(str)

    # MetaMapLite (its own JVM) and BERT NER run before spaCy loads, so they don't share memory.
    crosswalk, lay, mml_hits = None, None, None
    if not args.no_metamap or not args.no_bert:  # both use the UMLS lay strings
        from metamap_utils import load_crosswalk, load_lay_strings
        crosswalk = load_crosswalk(vocab)
        lay = load_lay_strings(crosswalk)
    if not args.no_metamap:
        from metamap_utils import run_metamaplite
        mml_hits = run_metamaplite(df["body"])
    # without MetaMapLite the finder uses no UMLS data; the lay strings then serve BERT only
    finder_xw, finder_lay = (crosswalk, lay) if not args.no_metamap else (None, None)
    bert_hits, linker = None, None
    if not args.no_bert:  # the linker stays loaded for coding spans
        from bert_utils import NER_MODELS, Linker, run_ner
        models = [m.strip() for m in args.bert_ner.split(",") if m.strip()]
        unknown = set(models) - set(NER_MODELS)
        if unknown:
            ap.error(f"unknown --bert-ner {sorted(unknown)}; choose from {sorted(NER_MODELS)}")
        per_model = [run_ner(df["body"], m) for m in models]
        bert_hits = [[h for hs in post for h in hs] for post in zip(*per_model)] \
            if models else [[] for _ in range(len(df))]
        linker = Linker(vocab, lay)

    nlp, _ = build_nlp(args.model, use_coreferee=not args.no_coref)
    finder = SimpleFinder(nlp, vocab, finder_xw, finder_lay, fuzzy=not args.no_fuzzy,
                          effect_vocab=effect_vocab, reworded=not args.no_reworded,
                          linker=linker, bert_threshold=args.bert_threshold,
                          composed=not args.no_composed)
    rows = []
    for (idx, row), (doc, cands) in zip(df.iterrows(), find_candidates(
            zip(df["body"], df["drug_name"]), nlp, finder, mml_hits, bert_hits)):
        meta = {"row_id": idx, "id": row.get("id"), "drug_name": row["drug_name"]}
        for c in cands:
            rows.append({**meta, **cand_to_row(c), "sentence": c["span"].sent.text.strip()})
    out = pd.DataFrame(rows, columns=["row_id", "id", "drug_name", *CAND_COLS, "sentence"])

    if args.text:
        for r in out.itertuples():
            print(f"{r.symptom_text!r:28} {r.match_type:9} -> {r.llt_name} (PT {r.pt_name}; "
                  f"{r.soc_name})")
        return
    out.to_csv(args.output, index=False)
    print(f"\nRows processed: {len(df)}")
    print(f"Posts with >=1 candidate: {out['row_id'].nunique()}")
    print(f"Candidates: {len(out)}")
    print("Match types:", out["match_type"].value_counts().to_dict())
    print("Top PTs:", list(out["pt_name"].value_counts().head(15).items()))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
