"""Run the full stage-1 pipeline (simple_symptom_finder.py -> drug_attribution.py) on every
single-drug row of glp1_db_20231019_edited.pickle, in resumable chunks.

  python run_full.py [--pickle glp1_db_20231019_edited.pickle] [--chunk 5000] [--limit N]

Rows: those whose text names exactly one drug (the DRUG_NAMES rule of make_subset.py),
without the 5% sampling. row_id in the output is the row's position in the pickle
(pd.read_pickle(...).reset_index(drop=True); the pickle's own index has duplicates).
Per chunk: <chunks>/input_NNNN.csv -> candidates_NNNN.csv -> kept_NNNN.csv (default
full_run/chunks).
drug_attribution.py runs without --debug, so no rejected file is written. A chunk whose
kept file exists is skipped, so the run can be restarted after a stop. When all chunks are
done, the kept files are joined into --output (default symptoms_extracted_full.csv). Paths
are relative to the working directory; the scripts run with the same Python as this one.
"""
import argparse
import os
import subprocess
import sys
import time

import pandas as pd

from make_subset import DRUG_NAMES

CODE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def single_drug_rows(src):
    df = pd.read_pickle(src).reset_index(drop=True)  # its own index has duplicate labels
    text = df["body"].fillna("").astype(str).str.lower()
    hits = pd.DataFrame({n: text.str.contains(n, regex=False) for n in DRUG_NAMES})
    df["n_drug_names"] = hits.sum(axis=1)
    single = df[df["n_drug_names"] == 1].copy()
    single["drug_name"] = hits.loc[single.index].idxmax(axis=1)
    single["orig_row"] = single.index
    return single, len(df)


def run(cmd, log):
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        r = subprocess.run(cmd, cwd=CODE, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"failed ({r.returncode}): {' '.join(cmd)} -- see {log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pickle", default="glp1_db_20231019_edited.pickle", help="source posts")
    ap.add_argument("--chunks", default=os.path.join("full_run", "chunks"),
                    help="folder for the per-chunk files")
    ap.add_argument("--output", default="symptoms_extracted_full.csv")
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--limit", type=int, help="only the first N rows (timing test)")
    ap.add_argument("--tag", default="", help="suffix for chunk files (timing test)")
    a = ap.parse_args()
    chunks, out_path = os.path.abspath(a.chunks), os.path.abspath(a.output)  # scripts run in CODE
    os.makedirs(chunks, exist_ok=True)
    single, n_all = single_drug_rows(a.pickle)
    if a.limit:
        single = single.iloc[:a.limit]
    n = len(single)
    k = (n + a.chunk - 1) // a.chunk
    print(f"{n_all:,} rows in the pickle; {n:,} name exactly one drug; {k} chunks", flush=True)
    t0 = time.time()
    for c in range(k):
        stem = f"{c:04d}{a.tag}"
        inp, cand, kept = (os.path.join(chunks, f"{p}_{stem}.csv")
                           for p in ("input", "candidates", "kept"))
        log = os.path.join(chunks, f"log_{stem}.txt")
        if os.path.exists(kept):
            continue
        part = single.iloc[c * a.chunk:(c + 1) * a.chunk].reset_index(drop=True)
        part.to_csv(inp, index=False)
        t = time.time()
        if not os.path.exists(cand):
            run([PY, "simple_symptom_finder.py", "--input", inp, "--output", cand + ".tmp"], log)
            os.replace(cand + ".tmp", cand)
        run([PY, "drug_attribution.py", "--input", inp, "--candidates", cand,
             "--output", kept + ".tmp"], log)
        out = pd.read_csv(kept + ".tmp", dtype=str, keep_default_na=False)
        if len(out):  # chunk-local row_id -> row index in the pickle
            out["row_id"] = out["row_id"].astype(int).map(part["orig_row"]).astype(int)
        out.to_csv(kept, index=False)
        os.remove(kept + ".tmp")
        done = c + 1
        el = time.time() - t0
        print(f"chunk {done}/{k}: {len(part):,} posts, {len(out):,} kept, "
              f"{time.time() - t:.0f}s; elapsed {el / 3600:.1f}h", flush=True)
    if a.limit:
        return
    parts = [pd.read_csv(os.path.join(chunks, f"kept_{c:04d}.csv"), dtype=str,
                         keep_default_na=False) for c in range(k)]
    full = pd.concat(parts, ignore_index=True)
    full.to_csv(out_path, index=False)
    print(f"Wrote {out_path}: {len(full):,} symptoms in {full['row_id'].nunique():,} posts", flush=True)


if __name__ == "__main__":
    main()
