"""Reworded-term pass for simple_symptom_finder.py: text that contains a keyword of a real
MedDRA symptom term but is not a direct match ("scalp hurts", "harder than normal stools",
"averted to food", "It was also heavier" [period]) is matched to the most similar term.

1. Keywords: content lemmas of MedDRA symptom LLT names (outside the test, procedure,
   circumstance, product, injury and congenital SOCs; drug nouns excluded). Candidate terms
   are those LLT names plus UMLS lay strings mapped to an LLT. A noun in the post whose lemma
   is a keyword is an anchor; a pronoun subject that coreferee
   resolves to such a noun is an anchor too ("It was heavier" -> period).
2. Context: content words within 2 dependency hops of the anchor, in the same sentence.
3. Similarity: every other word of a candidate term (a term containing the anchor lemma) must
   be matched by a context word; strength is the best of: same lemma 1.0, word form / shared
   stem / shared prefix 0.9, word relation mined from UMLS 0.8 (two steps 0.7), spelling
   similarity 0.7 (words of 6+ letters), spaCy vector similarity (capped at 0.65, and never
   the only evidence: a term needs at least one non-anchor word matched by the other rules). The term with the highest mean strength wins.

Word relations come only from MedDRA/UMLS data: pipeline_common.mine_swaps (strings of one
concept that differ in one word: late/delayed) and a lay -> MedDRA alignment (a lay string
and its LLT name that differ in exactly one content word each: "part hurts" -> Pain gives
hurt/pain; kept from a single example because one-to-one alignments are specific).
"""
from collections import Counter, defaultdict

from rapidfuzz import fuzz

from pipeline_common import (DRUG_NOUNS, GENERIC_PTS, LOOKUP_EXCLUDED_SOCS, STEM_LEN,
                             SWAP_TWO_STEP_MIN, content_bag as _content, derived_forms,
                             mine_swaps, resolve_noun)

FUNCTION_POS = {"DET", "PRON", "ADP", "AUX", "CCONJ", "SCONJ", "PART", "PUNCT", "NUM", "SPACE"}
MAX_HOPS = 2          # dependency distance from the anchor for context words
MAX_SPAN = 6          # tokens in a reworded candidate
MAX_TERM_WORDS = 5    # longer terms are too specific to be reworded
VEC_MIN = 0.45        # spaCy vector similarity counted from here...
VEC_CAP = 0.65        # ...but never stronger than a lexical match
FUZZ_MIN_LEN = 6      # spelling similarity only between words this long (not well ~ swell)
FUZZ_MIN = 85         # rapidfuzz ratio for spelling variants (averted ~ aversion)
W_SAME, W_FORM, W_REL, W_REL2, W_FUZZ = 1.0, 0.9, 0.8, 0.7, 0.7
PREFIX_MIN = 4        # "avert"/"aversion": same word family when they share this many letters


def _same_family(a, b):
    """Shared prefix of at least PREFIX_MIN letters covering all but the last letter of the
    shorter word: avert/aversion, nausea/nauseous; not pain/paint-style one-letter words."""
    short = min(len(a), len(b))
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), short)
    return n >= PREFIX_MIN and n >= short - 1


class RewordPass:
    def __init__(self, nlp, vocab, meddra_lemmas, lay=None, lay_lemmas=None):
        """meddra_lemmas: {llt key: [lemma]}; lay: {string: {cui, llt_key, ...}};
        lay_lemmas: {string: [lemma]} for multi-word lay strings."""
        self.nlp, self.vocab = nlp, vocab
        lay, lay_lemmas = lay or {}, lay_lemmas or {}

        def usable(key):
            llt = vocab.get(key)
            return llt is not None and llt.get("soc_name") not in LOOKUP_EXCLUDED_SOCS \
                and llt.get("pt_name") not in GENERIC_PTS

        # Symptom terms: (string, llt key, source, content-lemma bag)
        self.terms = []
        for key, lems in meddra_lemmas.items():
            bag = _content(lems)
            if usable(key) and 2 <= len(bag) <= MAX_TERM_WORDS:
                self.terms.append((vocab[key]["llt_name"], key, "meddra", bag))
        for s, lems in lay_lemmas.items():
            bag, key = _content(lems), lay[s]["llt_key"]
            if usable(key) and 2 <= len(bag) <= MAX_TERM_WORDS:
                self.terms.append((s, key, "lay", bag))
        # Keywords: words of real MedDRA symptom LLT names (not words found only in lay strings)
        self.keywords = {w for _, _, src, bag in self.terms if src == "meddra" for w in bag} \
            - DRUG_NOUNS
        self.by_word = defaultdict(list)  # keyword lemma -> term indices
        for i, (_, _, _, bag) in enumerate(self.terms):
            for w in bag:
                self.by_word[w].append(i)

        # Word relations from UMLS: one-word swaps within a concept, and lay -> LLT alignment.
        by_cui = defaultdict(set)
        for s, lems in lay_lemmas.items():
            by_cui[lay[s]["cui"]].add(tuple(lems))
        self.rel = defaultdict(set)
        self.swaps = mine_swaps(by_cui)  # {lemma: [(other, n concepts)]}, strongest first
        for a, alts in self.swaps.items():
            self.rel[a].update(b for b, _ in alts)
        # Two-step swaps ("issue" -> "problem" -> "disorder"):
        # the top 3 swaps of each step, both seen in >= SWAP_TWO_STEP_MIN concepts.
        self.rel2 = defaultdict(set)
        for a, alts in self.swaps.items():
            for m, n in alts[:3]:
                if n >= SWAP_TWO_STEP_MIN:
                    self.rel2[a].update(b for b, k in self.swaps.get(m, [])[:3]
                                        if k >= SWAP_TWO_STEP_MIN and b != a)
        align = Counter()
        for s, info in lay.items():
            key = info["llt_key"]
            if key not in meddra_lemmas:
                continue
            lay_bag = _content(lay_lemmas.get(s) or s.split())
            llt_bag = _content(meddra_lemmas[key])
            a, b = lay_bag - llt_bag, llt_bag - lay_bag
            if len(a) == 1 and len(b) == 1:
                pair = (next(iter(a)), next(iter(b)))
                align[pair] += 1
        for (a, b), n in align.items():  # one-to-one alignments are kept from one example
            self.rel[a].add(b)
            self.rel[b].add(a)
        self._sim = {}

    # ----------------------------------------------------------------------------------
    def _strength(self, ctx, word):
        """(strength, how) of context lemma ctx standing for term word word."""
        if ctx == word:
            return W_SAME, "="
        if word in derived_forms(ctx) or ctx in derived_forms(word) or \
                (len(ctx) >= STEM_LEN and ctx[:STEM_LEN] == word[:STEM_LEN]) or \
                _same_family(ctx, word):
            return W_FORM, "form"
        if word in self.rel.get(ctx, ()):
            return W_REL, "umls"
        if word in self.rel2.get(ctx, ()) or ctx in self.rel2.get(word, ()):
            return W_REL2, "umls2"
        if min(len(ctx), len(word)) >= FUZZ_MIN_LEN and fuzz.ratio(ctx, word) >= FUZZ_MIN:
            return W_FUZZ, "spell"
        k = (ctx, word)
        if k not in self._sim:
            a, b = self.nlp.vocab[ctx], self.nlp.vocab[word]
            self._sim[k] = float(a.similarity(b)) if a.has_vector and b.has_vector else 0.0
        v = self._sim[k]
        return (min(v, VEC_CAP), f"vec{v:.2f}") if v >= VEC_MIN else (0.0, "")

    @staticmethod
    def _context(anchor, covered):
        """Content tokens within MAX_HOPS dependency hops of anchor, same sentence."""
        sent, seen, frontier = anchor.sent, {anchor.i}, [anchor]
        for _ in range(MAX_HOPS):
            nxt = []
            for t in frontier:
                for n in [t.head, *t.children]:
                    if n.i not in seen and sent.start <= n.i < sent.end:
                        seen.add(n.i)
                        nxt.append(n)
            frontier = nxt
        doc = anchor.doc
        return [doc[i] for i in sorted(seen - {anchor.i})
                if doc[i].is_alpha and not doc[i].is_stop and doc[i].pos_ not in FUNCTION_POS
                and not doc[i]._.drug_role and i not in covered]

    def _anchors(self, doc, covered):
        """(anchor token, keyword lemma) pairs: keyword nouns, and pronoun subjects that
        coreferee resolves to a keyword noun. No context filters here (whose symptom it is,
        negation, ...): drug_attribution.py decides those."""
        for t in doc:
            if t.i in covered or t._.drug_role:
                continue
            if t.pos_ in {"NOUN", "PROPN"} and t.is_alpha and not t.is_stop and \
                    t.lemma_.lower() in self.keywords:
                yield t, t.lemma_.lower()
            elif t.pos_ == "PRON" and t.dep_ in {"nsubj", "nsubjpass"}:
                n = resolve_noun(t)
                if n is not None and n.lemma_.lower() in self.keywords:
                    yield t, n.lemma_.lower()

    def find(self, doc, covered):
        """Reworded candidates on tokens not in covered (a set of token indices; updated)."""
        out = []
        for anchor, kw in self._anchors(doc, covered):
            if anchor.i in covered:
                continue
            ctx = self._context(anchor, covered)
            if not ctx:
                continue
            ctx_lem = [(c, c.lemma_.lower()) for c in ctx]
            best = None
            for ti in self.by_word[kw]:
                string, key, src, bag = self.terms[ti]
                rest = bag - {kw}
                if len(rest) > len(ctx):
                    continue
                matches, ok = [], True
                for w in rest:
                    m = max(((self._strength(cl, w), c) for c, cl in ctx_lem),
                            key=lambda x: x[0][0])
                    if m[0][0] <= 0:
                        ok = False
                        break
                    matches.append((w, m[1], *m[0]))
                if not ok:
                    continue
                if all(how.startswith("vec") for _, _, _, how in matches):
                    continue  # vectors only support a term another word already matches
                score = sum(s for _, _, s, _ in matches) / len(matches)
                rank = (score, -len(bag), src == "meddra",
                        self.vocab[key]["pt_name"] == self.vocab[key]["llt_name"])
                if best is None or rank > best[0]:
                    best = (rank, string, key, src, matches)
            if best is None:
                continue
            _, string, key, src, matches = best
            idx = [anchor.i] + [c.i for _, c, _, _ in matches]
            s, e = min(idx), max(idx) + 1
            if e - s > MAX_SPAN or any(i in covered or doc[i]._.drug_role for i in range(s, e)):
                continue  # too long, overlaps another candidate, or spans a drug name
            how = ";".join([f"{kw}={kw}"] + [f"{c.lemma_.lower()}~{w}:{h}"
                                             for w, c, _, h in matches])
            out.append({"span": doc[s:e], "match_type": "reworded", "llt": self.vocab[key],
                        "umls_string": string,
                        "umls": {"cui": "", "umls_name": "", "semtypes": "",
                                 "map_method": f"{src}:{how}"}})
            covered.update(range(s, e))
        return out
