"""Keyword (silver) labels for the severity model.

These are NOT ground truth. They exist so the training code can run end to end before the
rubric annotations are in, and optionally to warm-start the model on many unlabeled rows
(``train.py --data silver.csv`` then ``train.py --data gold.csv --init-from runs/silver``).
Metrics measured against silver labels only show how well the model copies these rules.

Outcome columns follow the FDA FAERS serious-outcome categories, adapted to Reddit wording,
plus two non-serious "action taken" outcomes (stopped the drug, lowered the dose):

    outcome_er                 ER / urgent care visit
    outcome_hospitalized       admitted / hospital stay / ICU
    outcome_intervention       surgery, IV fluids, procedure, ambulance
    outcome_disability         couldn't work / function, bedridden
    outcome_life_threatening   life-threatening, nearly died
    outcome_discontinued       stopped / came off the drug
    outcome_dose_reduced       went back down a dose
    severe                     any of the first five

rubric_score (1-5, CTCAE-like): 1 mild / mentioned, 2 moderate or led to a dose change or
stopping, 3 severe or disabling, 4 needed emergency / hospital care or an intervention,
5 life-threatening.

    python weak_labels.py ../symptoms_extracted.csv data/silver_labels.csv
"""
from __future__ import annotations

import argparse
import re

import pandas as pd

from data import locate, prepare_frame

I = re.I
OUTCOMES = {
    "outcome_er": [re.compile(r"\bE\.?R\.?\b|\bA&E\b"),
                   re.compile(r"\b(emergency (room|department|dept)|urgent care)\b", I)],
    "outcome_hospitalized": [re.compile(
        r"\b(hospitali[sz](ed|ation)|admitted|(in|to|into|from) (the )?hospital|hospital (stay|bed)"
        r"|icu|intensive care)\b", I)],
    "outcome_intervention": [re.compile(
        r"\b((had|have|need(ed)?|emergency|get|got) (an? )?(surgery|operation)"
        r"|(gallbladder|gall bladder|appendix) (removed|out|taken out)|cholecystectomy"
        r"|iv fluids?|(an|on|hooked up to an?) iv\b|endoscopy|ambulance|paramedics"
        r"|stomach pumped|ng tube|nasogastric)\b", I)],
    "outcome_disability": [re.compile(
        r"\b(bed ?ridden|stuck in bed|(could ?n.?t|can.?t|unable to) (get out of bed|work|function"
        r"|move|walk|stand|keep anything down)|miss(ed|ing)? (work|school|\w+ days)"
        r"|call(ed)? (in )?sick)\b", I)],
    "outcome_life_threatening": [re.compile(
        r"\b(life[- ]threatening|(almost|nearly|could have|could've) died"
        r"|thought i (was going to|would|was gonna) die|near death)\b", I)],
    "outcome_discontinued": [re.compile(
        r"\b((stopped|stop|quit) (taking|using|the (med|medication|shots?|drug))"
        r"|had to (stop|quit|come off|get off)|came off|come off|went off|get off (of )?(it|the)"
        r"|discontinu\w+|gave up on (it|the))\b", I)],
    "outcome_dose_reduced": [re.compile(
        r"\b(lower(ed)? (my |the )?dose|reduc\w+ (my |the )?dose|(went|go|going|stepped|step|dropped)"
        r" (back )?down (to|a dose|in dose)|back (down )?to (the )?\d)", I)],
}
EXCLUDE = re.compile(r"\b(weight loss surgery|bariatric|gastric (sleeve|bypass)|lap band|"
                     r"to get pregnant|(when|if|before) i (stop|quit))\b", I)
SERIOUS = ["outcome_er", "outcome_hospitalized", "outcome_intervention",
           "outcome_disability", "outcome_life_threatening"]

MILD = re.compile(r"\b(mild(ly)?|slight(ly)?|a (little|bit|tad)|minor|barely|manageable|tolerable"
                  r"|not (too|that|so) bad)\b", I)
MODERATE = re.compile(r"\b(moderate|pretty bad|really bad|very bad|bad|constant(ly)?|all day|every day"
                      r"|daily|annoying|uncomfortable|a lot|lots of)\b", I)
SEVERE = re.compile(r"\b(severe(ly)?|terrible|horrible|awful|unbearable|excruciating|debilitating"
                    r"|intense|extreme(ly)?|worst|so bad|crippling|agony|agoni[sz]ing|insane)\b", I)


def label_row(body: str, sentence: str, symptom: str, start=None, end=None) -> dict:
    m0, m1, s0, s1, _ = locate(body, sentence, symptom, start, end)
    near = body[max(s0, m0 - 80): min(s1, m1 + 80)]          # intensity words near the mention
    ctx = body[s0: min(len(body), s1 + 250)]                   # outcomes: sentence + what follows
    out = {}
    for name, pats in OUTCOMES.items():
        hit = any(p.search(ctx) for p in pats)
        if hit and EXCLUDE.search(ctx) and name in ("outcome_intervention", "outcome_discontinued"):
            hit = False
        out[name] = int(hit)
    out["severe"] = int(any(out[k] for k in SERIOUS))

    score = 1
    if MODERATE.search(near):
        score = 2
    if SEVERE.search(near):
        score = 3
    if MILD.search(near) and not SEVERE.search(near):
        score = 1
    if out["outcome_discontinued"] or out["outcome_dose_reduced"]:
        score = max(score, 2)
    if out["outcome_disability"]:
        score = max(score, 3)
    if out["outcome_er"] or out["outcome_hospitalized"] or out["outcome_intervention"]:
        score = max(score, 4)
    if out["outcome_life_threatening"]:
        score = 5
    out["rubric_score"] = score
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    a = ap.parse_args()
    df = prepare_frame(pd.read_csv(a.input))
    has_off = "start_char" in df and "end_char" in df
    labels = [label_row(r.body, r.sentence, r.symptom_text,
                        getattr(r, "start_char", None) if has_off else None,
                        getattr(r, "end_char", None) if has_off else None)
              for r in df.itertuples(index=False)]
    lab = pd.DataFrame(labels, index=df.index)
    df = df.drop(columns=[c for c in lab.columns if c in df]).join(lab)
    df.to_csv(a.output, index=False)
    print(f"wrote {len(df)} rows -> {a.output}")
    print("rubric_score:", df.rubric_score.value_counts().sort_index().to_dict())
    print("outcome prevalence:", {c: int(df[c].sum()) for c in lab.columns if c != "rubric_score"})


if __name__ == "__main__":
    main()
