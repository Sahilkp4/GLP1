# Severity model: CORN rubric score + severe-outcome head

Scores each symptom mention found by the extraction pipeline (`../glp1_pipeline`, or the older
`../symptoms_extracted.csv`) on two things:

1. **Outcome**: what happened because of the symptom. This is a multi-label head over
   FAERS-style outcomes (ER visit, hospitalised, intervention, disability, life-threatening,
   stopped the drug, lowered the dose) plus `severe` = any serious outcome.
2. **Rubric score**: an ordinal severity grade from a **CORN** head (Conditional Ordinal
   Regression for Neural networks, Shi, Cao & Raschka 2021).

The CORN head also receives the outcome probabilities ("cascade"), so a predicted
ER visit can push the grade up. `--no-cascade` turns this off.

## Architecture (`model.py`)

```
post body with  "... the [SYM] nausea [/SYM] got so bad I ended up in the ER ..."
        │   (token window of --max-len centred on the mention)
        ▼
 encoder ── --backbone hf      : pretrained transformer (default roberta-base), fine-tuned
         └─ --backbone scratch : token embedding + sinusoidal positional encoding
                                 + N pre-LN self-attention layers, trained from zero
        ▼
 mention-relative positional encoding  (sinusoid of each token's signed distance to the symptom)
   + segment embedding                  (other context / symptom's sentence / symptom span)
        ▼
 1 mention-aware self-attention layer
        ▼
 attention pooling, query = symptom span  ──► weights saved as `top_tokens` in predictions
        ▼
 [CLS ; symptom span ; attended context ; embeddings of SOC, HLGT, PT, match_type,
  link_method, dep_relation, experiencer group, drug]          (--no-struct drops these)
        ▼
 shared FFN trunk ──► outcome head   (M sigmoid logits)  ─┐
                  └─► CORN FFN head  (K-1 logits) ◄───────┘ outcome probabilities
```

For CORN, a K-level grade is learned as K-1 binary tasks "is y > k?". Task k trains only on
rows with y > k-1, and P(y > k) is the running product of the task sigmoids, so predictions
are always rank-consistent (`corn.py`; `python corn.py` runs a self-check).

## Labels

**No rubric annotations exist yet.** `../symptoms_subset_500.csv` (500 random mentions) was
sampled for annotation. To train on it, add these columns to that CSV (other names work via
flags):

| column | values |
|---|---|
| `rubric_score` | integers, e.g. 1-5 (`--score-col`; levels inferred, or set `--score-min` / `--num-classes`) |
| `outcome_*` | 0 / 1 per outcome; blank = not annotated (masked out of the loss) |
| `severe` | optional 0 / 1; derived from `--serious-cols` when absent |

Every other column is the pipeline's own (`body`, `sentence`, `symptom_text`, `pt_name`,
`soc_abbrev`, …). `start_char` / `end_char` are used when present (new pipeline output);
otherwise the mention is found by text in its sentence.

**Silver labels (`weak_labels.py`).** Keyword rules that produce `rubric_score` (1-5,
CTCAE-like) and the `outcome_*` columns. Use them to test the code, or to warm-start before
the gold labels arrive. They are noisy ("almost had to go to the ER" counts as ER; a
"potentially life-threatening" drug-label quote counts as life-threatening). Metrics against
them only show how well the model copies the rules.

## Running (from this folder, on the GPU)

```bash
pip install -r requirements.txt            # torch with CUDA must already be installed

python weak_labels.py ../symptoms_extracted.csv data/silver_labels.csv
python train.py --data data/silver_labels.csv --out runs/silver_roberta          # ~2.5 min/epoch on an RTX 3060

# gold annotations: 5-fold CV grouped by post, warm-started from the silver run
python train.py --data annotated_500.csv --init-from runs/silver_roberta --folds 5 --out runs/gold_cv
# final model on all gold rows (pick --epochs from the CV logs)
python train.py --data annotated_500.csv --init-from runs/silver_roberta --val-frac 0 --epochs 6 --out runs/gold

python predict.py --checkpoint runs/gold --input ../symptoms_extracted.csv --output runs/gold/predictions.csv
```

Useful flags: `--backbone scratch --lr 5e-4` (no pretrained weights), `--pretrained
emilyalsentzer/Bio_ClinicalBERT` (or any BERT/RoBERTa-style encoder), `--max-len 384`,
`--grad-ckpt` / `--batch-size 8` if GPU memory runs out, `--select loss|qwk|severe_auprc`
(early-stopping target; default `combo` = mean of QWK and severe AUPRC, because validation loss
rises while both still improve), `--pos-weight-max` (weight on rare positive outcomes).

Learning rates: encoder `--lr 2e-5`, everything above it `--head-lr 1e-4`. With `--head-lr
1e-3` the roberta-base run diverged (train loss rose and it predicted only the majority grade).

Splits are grouped by post `id` and stratified by score, so one post's mentions never sit in
both train and validation.

## Baselines (`baselines.py`)

The baselines are elastic-net logistic regression, random forest and XGBoost, plus a
majority / prevalence floor. They run on the same rows, the same split and the same targets
as a `train.py` run:

- **Split:** rebuilt with the same `--val-frac` / `--folds` / `--seed`. The script stops if the
  transformer run's validation posts differ.
- **Rubric score:** the same CORN decomposition (K-1 conditional binary models, multiplied
  together), so only the learner differs.
- **Outcomes:** one binary model per outcome, with the same capped `pos_weight`.
- **Features:** TF-IDF word 1-2 grams of the mention's sentence and of a local window (the
  sentence ± 250 chars), TF-IDF words of the whole post, and one-hot SOC / HLGT / PT / match
  type / link / experiencer / drug. Without the local window the trees can't tell which
  mention a cue is near: on the silver labels, random forest severe AUPRC went from 0.28 to 0.44
  with it.
- **Hyperparameters:** fixed defaults, not tuned. The elastic net is `LogisticRegression(solver="saga",
  l1_ratio=0.5, C=1, tol=1e-2)`; it takes ~11 min on 6,448 rows because the weighted
  rare-outcome fits hit `max_iter`. Random forest takes ~10 s; XGBoost (GPU) ~70 s.

```bash
python baselines.py --data data/silver_labels.csv --transformer-run runs/silver_roberta --out runs/baselines_silver
# gold labels: give both scripts the same --folds 5
python baselines.py --data annotated_500.csv --transformer-run runs/gold_cv --folds 5 --out runs/baselines_gold
```

Writes `comparison.md` / `comparison.json` with metrics, 95% CIs (1,000 bootstrap resamples
of posts) and paired transformer-minus-baseline differences, plus
`val_predictions_<model>.csv`.

**Read silver-label comparisons with care.** The silver labels are keyword rules over the
mention's sentence and the text after it, which is exactly what a TF-IDF model sees. That
gives bag-of-words baselines a built-in advantage. Only the gold-label comparison says which
model reads severity better.

## Outputs (`--out`)

- `model.pt`, `config.json`, `tokenizer/`: the checkpoint (`predict.py --checkpoint`).
- `metrics.json`: per-metric validation results.
  - Rubric score: MAE, accuracy, ±1 accuracy, quadratic-weighted kappa, Spearman, confusion matrix.
  - Each outcome: positives, AUROC, AUPRC, F1@0.5, plus macro averages.
- `val_predictions.csv`: true vs predicted values for each validation mention. `top_tokens`
  lists the context words the mention attention weighted most.
- `train_log.csv`; `cv_summary.json` (mean ± sd across folds) when run with `--folds`.

## Files

| file | what |
|---|---|
| `corn.py` | CORN loss, rank / class-probability / expected-score decoding |
| `model.py` | sinusoidal PE, scratch encoder, HF encoder wrapper, mention pooler, heads |
| `data.py` | mention location, `[SYM]` marking, token windowing, structured features, dataset |
| `engine.py` | build / save / load, loss, inference, metrics |
| `train.py`, `predict.py` | CLIs |
| `weak_labels.py` | silver labels |
