"""Pretrained BERT models for stage 1: symptom NER and MedDRA linking. Nothing is trained here.

  NER      a pretrained biomedical token classifier finds symptom / disease / adverse-reaction
           spans (char offsets, cached per text like MetaMapLite hits)
  linking  SapBERT (an encoder trained on UMLS synonyms for entity linking) embeds MedDRA LLT
           names and UMLS lay strings of MedDRA-mapped concepts; a span is coded to its nearest
           one by cosine similarity, when that similarity reaches a threshold

Models are downloaded once from Hugging Face into ~/.cache/huggingface (weights only); post text
is processed locally and never sent anywhere. The term index is derived from licensed
MedDRA/UMLS data, so it is cached under MetaMap/cache/bert/ and kept local like MetaMap/.

Usage:
  python bert_utils.py --text "my digestion slowed way down and I feel wiped out"
"""
import argparse
import json
import os
import sys

import numpy as np

from metamap_utils import CACHE_DIR, _sha

NER_MODELS = {
    "d4data": "d4data/biomedical-ner-all",
    "medner": "blaze999/Medical-NER",
    "bsc": "BSC-NLP4BIA/multiclinner-en-symptom-BiomedBERT",
    "ade": "abhibisht89/spanbert-large-cased-finetuned-ade_corpus_v2",
}
# Labels kept from each NER model (everything else: anatomy, dates, drugs, ... is dropped).
NER_LABELS = {"sign_symptom", "disease_disorder", "symptom", "adr"}
LINKERS = {
    "sapbert": ("cambridgeltl/SapBERT-from-PubMedBERT-fulltext", "cls"),
    "coder": ("GanjinZero/coder_eng", "cls"),
    "clinicalbert": ("emilyalsentzer/Bio_ClinicalBERT", "mean"),  # baseline: not a linker
}
DEFAULT_NER, DEFAULT_LINKER = "d4data", "sapbert"
BERT_CACHE = os.path.join(CACHE_DIR, "bert")


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


# --------------------------------------------------------------------------------------
# NER
# --------------------------------------------------------------------------------------
_PIPES = {}


def _ner_pipe(name):
    if name not in _PIPES:
        from transformers import AutoTokenizer, pipeline
        # Some tokenizers declare no maximum length: set it, so long posts are split in
        # overlapping windows (stride) instead of overflowing the 512 positions.
        tok = AutoTokenizer.from_pretrained(NER_MODELS[name], model_max_length=512)
        # "max": one label per whole word, so a word is never cut ("nauso" + "us")
        _PIPES[name] = pipeline("token-classification", model=NER_MODELS[name], tokenizer=tok,
                                aggregation_strategy="max", stride=64, device=device())
    return _PIPES[name]


def _merge_adjacent(text, ents):
    """Join pieces of one entity split by the tokenizer ("na" + "useous") or by a space
    inside one label run ("hair" + "loss")."""
    out = []
    for e in sorted(ents, key=lambda e: e["start"]):
        if out and out[-1]["label"] == e["label"] and \
                (text[out[-1]["end"]:e["start"]].strip() == ""):
            p = out[-1]
            p["end"], p["score"] = e["end"], min(p["score"], e["score"])
            p["text"] = text[p["start"]:p["end"]]
        else:
            out.append(dict(e))
    return out


def run_ner(texts, name=DEFAULT_NER, cache_dir=BERT_CACHE, batch=16):
    """Symptom spans per text: [{start, end, text, label, score}], aligned with texts.
    Results are cached per text hash under <cache_dir>/ner/<name>/."""
    texts = list(texts)
    work = os.path.join(cache_dir, "ner", name)
    os.makedirs(work, exist_ok=True)
    paths = [os.path.join(work, _sha(t) + ".json") for t in texts]
    todo = [(t, p) for t, p in dict(zip(texts, paths)).items()
            if t.strip() and not os.path.exists(p)]
    if todo:
        print(f"BERT NER ({name}): {len(todo):,} new texts", file=sys.stderr)
        pipe = _ner_pipe(name)
        for b in range(0, len(todo), batch):
            chunk = todo[b:b + batch]
            for (t, p), ents in zip(chunk, pipe([t for t, _ in chunk])):
                keep = [{"start": int(e["start"]), "end": int(e["end"]),
                         "label": e["entity_group"].lower(), "score": float(e["score"])}
                        for e in ents if e["entity_group"].lower() in NER_LABELS]
                for e in keep:  # SentencePiece offsets include the leading space
                    while e["start"] < e["end"] and t[e["start"]].isspace():
                        e["start"] += 1
                    e["text"] = t[e["start"]:e["end"]]
                keep = [e for e in keep if e["text"].strip()]
                with open(p, "w", encoding="utf-8") as fh:
                    json.dump(_merge_adjacent(t, keep), fh)
    out = []
    for t, p in zip(texts, paths):
        if not t.strip():
            out.append([])
            continue
        with open(p, encoding="utf-8") as fh:
            out.append(json.load(fh))
    return out


# --------------------------------------------------------------------------------------
# Linking
# --------------------------------------------------------------------------------------
class Encoder:
    def __init__(self, name=DEFAULT_LINKER):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        model_id, self.pool = LINKERS[name]
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device()).eval()

    def encode(self, texts, batch=256, max_length=32):
        out = []
        with self.torch.no_grad():
            for b in range(0, len(texts), batch):
                enc = self.tok(texts[b:b + batch], padding=True, truncation=True,
                               max_length=max_length, return_tensors="pt").to(self.model.device)
                h = self.model(**enc).last_hidden_state
                if self.pool == "cls":
                    v = h[:, 0]
                else:
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    v = (h * m).sum(1) / m.sum(1)
                v = self.torch.nn.functional.normalize(v, dim=-1)
                out.append(v.float().cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, 768), dtype=np.float32)


def index_terms(vocab, lay=None):
    """(strings, llt_keys) for the link index: MedDRA LLT names that can be a side effect
    (not in the lookup-excluded SOCs, not generic "Adverse event"), plus UMLS lay strings of
    MedDRA-mapped concepts (minus the common-word acronyms in lay_acronyms.txt)."""
    from pipeline_common import GENERIC_PTS
    from pipeline_common import LOOKUP_EXCLUDED_SOCS

    def ok(key):
        x = vocab.get(key)
        return x is not None and x.get("soc_name") not in LOOKUP_EXCLUDED_SOCS and \
            x.get("pt_name") not in GENERIC_PTS
    strings = [k for k in vocab if ok(k)]
    keys = list(strings)
    if lay:
        from metamap_utils import LAY_PATH
        acr_path = os.path.join(os.path.dirname(LAY_PATH), "lay_acronyms.txt")
        drop = set()
        if os.path.exists(acr_path):
            with open(acr_path, encoding="utf-8") as fh:
                drop = {line.strip() for line in fh if line.strip()}
        seen = set(strings)
        for s, r in lay.items():
            if s not in seen and s not in drop and ok(r["llt_key"]):
                strings.append(s)
                keys.append(r["llt_key"])
                seen.add(s)
    return strings, keys


class Linker:
    """Nearest MedDRA LLT (or UMLS lay string of one) for a phrase, by encoder cosine."""

    def __init__(self, vocab, lay=None, name=DEFAULT_LINKER, cache_dir=BERT_CACHE):
        self.vocab, self.name = vocab, name
        self.strings, self.keys = index_terms(vocab, lay)
        tag = _sha(name + "\n" + "\n".join(self.strings))[:12]
        path = os.path.join(cache_dir, f"index_{name}_{tag}.npy")
        self.enc = Encoder(name)
        if os.path.exists(path):
            self.M = np.load(path)
        else:
            print(f"Embedding {len(self.strings):,} MedDRA/UMLS strings with {name} "
                  "(one-time)...", file=sys.stderr)
            self.M = self.enc.encode(self.strings)
            os.makedirs(cache_dir, exist_ok=True)
            np.save(path, self.M)

    def link(self, texts, k=1):
        """Per text: [(llt_key, matched string, cosine)] best first."""
        if not texts:
            return []
        Q = self.enc.encode(list(texts))
        S = Q @ self.M.T
        idx = np.argsort(-S, axis=1)[:, :k]
        return [[(self.keys[j], self.strings[j], float(S[i, j])) for j in row]
                for i, row in enumerate(idx)]


def link_spans(doc, spans, covered, linker, vocab, threshold, match_type):
    """Code spaCy spans to MedDRA with the linker: [(span, extra fields)] -> candidate dicts
    for spans with SapBERT cosine >= threshold that touch no covered token, no drug name and
    no earlier (longer) span of this call; covered is updated. Spans of stop words or
    punctuation only are skipped. Used by simple_symptom_finder.py."""
    keep, seen = [], set()
    for span, extra in sorted(spans, key=lambda x: x[0].start - x[0].end):  # longest first
        if (span.start, span.end) in seen or any(t.i in covered or t._.drug_role for t in span) \
                or all(t.is_stop or not t.is_alpha for t in span):
            continue
        seen.add((span.start, span.end))
        keep.append((span, extra))
    out = []
    for (span, extra), best in zip(keep, linker.link([s.text for s, _ in keep])):
        key, string, cos = best[0]
        if cos < threshold or key not in vocab or any(t.i in covered for t in span):
            continue
        out.append({"span": span, "match_type": match_type, "llt": vocab[key], "fuzzy_dist": 0,
                    "umls_string": string,
                    "umls": {**extra, "map_method": f"sapbert:{string}:{cos:.2f}"}})
        covered.update(t.i for t in span)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", required=True)
    ap.add_argument("--ner", default=DEFAULT_NER, choices=sorted(NER_MODELS))
    ap.add_argument("--linker", default=DEFAULT_LINKER, choices=sorted(LINKERS))
    ap.add_argument("--meddra-dir", default="meddra_29_1")
    args = ap.parse_args()
    from meddra_utils import load_meddra
    from metamap_utils import load_crosswalk, load_lay_strings
    vocab = load_meddra(args.meddra_dir)
    lay = load_lay_strings(load_crosswalk(vocab))
    hits = run_ner([args.text], args.ner, cache_dir=os.path.join(BERT_CACHE, "cli"))[0]
    linker = Linker(vocab, lay, args.linker)
    for h, best in zip(hits, linker.link([h["text"] for h in hits], k=3)):
        print(f"{h['text']!r:28} {h['label']:16} {h['score']:.2f} -> " +
              "; ".join(f"{vocab[key]['llt_name']} ({s!r}, {c:.2f})" for key, s, c in best))


if __name__ == "__main__":
    main()
