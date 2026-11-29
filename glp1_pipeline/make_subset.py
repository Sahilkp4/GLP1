"""Build a 5% random subset of GLP-1 Reddit rows that name exactly one drug.

Usage: python make_subset.py <input.pickle> <output.pickle> [seed]
"""
import sys

import pandas as pd

DRUG_NAMES = [
    "semaglutide", "ozempic", "wegovy", "rybelsus",
    "tirzepatide", "mounjaro",
    "liraglutide", "saxenda",
    "dulaglutide", "trulicity",
    "exenatide", "byetta", "bydureon",
    "lixisenatide", "adlyxin",
    "retatrutide",
]
FRACTION = 0.05


def main(src, dst, seed=42):
    original = pd.read_pickle(src)
    df = original.copy()

    # 1. Scramble row order (reproducible with the seed).
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # 2. Keep posts and comments whose text contains exactly one distinct drug name.
    text = df["body"].str.lower()
    hits = pd.DataFrame({name: text.str.contains(name, regex=False) for name in DRUG_NAMES})
    df["n_drug_names"] = hits.sum(axis=1)
    single = df[df["n_drug_names"] == 1].copy()
    single["drug_name"] = hits.loc[single.index].idxmax(axis=1)

    # 3. Take a 5% random sample of the filtered rows.
    subset = single.sample(frac=FRACTION, random_state=seed).reset_index(drop=True)

    subset.to_pickle(dst)
    subset.to_csv(dst.rsplit(".", 1)[0] + ".csv", index=False)

    print(f"original rows:          {len(original):,}")
    print(f"exactly one drug name:  {len(single):,} ({len(single) / len(original):.1%})")
    print(f"5% subset saved:        {len(subset):,} rows -> {dst}")
    print(subset["type"].value_counts().to_string())
    print(subset["drug_name"].value_counts().to_string())
    print("label matches drug_name:", f"{(subset['drug_name'] == subset['search_string']).mean():.1%}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 42)
