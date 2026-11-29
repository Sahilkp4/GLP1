# GLP-1 Reddit symptom pipeline

Finds symptoms in GLP-1 Reddit posts and codes them to MedDRA 29.1. What every output column
means: [RESULTS_GUIDE.md](RESULTS_GUIDE.md).

## Replicating the results

**1. Software.** Python 3.9 and Java 8+ (for MetaMapLite).
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_lg
python -m coreferee install en
```
The BERT models (`d4data/biomedical-ner-all`, `abhibisht89/spanbert-large-cased-finetuned-ade_corpus_v2`,
`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`) download from Hugging Face on first use.

**2. Licensed data (not in this repository).** Put these in this folder:
| Path | What | Where to get it |
|---|---|---|
| `meddra_29_1/` | MedDRA 29.1 English, exported with `python mdb_export.py "MDB568English291/MedDRA 29.1 - English.dat" meddra_29_1` | MedDRA Desktop Browser data file (MSSO subscription) |
| `MetaMap/public_mm_lite/` | MetaMapLite 3.6.2rc8 with the UMLS 2022AA USAbase index (`data/ivf/2022AA/USAbase`) | NLM MetaMapLite downloads (UMLS licence): https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/NLP/MetaMapLite.html |

Everything else in `MetaMap/` (`cui_to_meddra.tsv`, `lay_strings.tsv`, `lay_acronyms.txt`,
`cache/`) is built automatically on the first run (the crosswalk takes about 6 minutes).

**3. Posts.** `glp1_db_20231019_edited.pickle` (Reddit posts with `body`, `id`, `type`,
`search_string`, `created_utc` …) in this folder.

**4. Run** (from this folder):
```bash
python run_full.py                   # every single-drug post -> symptoms_extracted_full.csv (~18 h on a laptop; resumable)
python make_subset.py glp1_db_20231019_edited.pickle glp1_single_drug_5pct_subset.pickle   # 5% development subset (seed 42)
python simple_symptom_finder.py --selftest && python drug_attribution.py --selftest
```
**5. Gold-set score** (`gold/gold_set_200.csv`: 200 hand-labelled posts from the 5% subset):
```bash
python score_gold.py --make-input gold_input.csv
python simple_symptom_finder.py --input gold_input.csv --output gold_cand.csv
python drug_attribution.py --input gold_input.csv --candidates gold_cand.csv --debug \
    --output gold_kept.csv --rejected-output gold_rejected.csv
python score_gold.py gold_kept.csv gold_rejected.csv --positional    # expect: kept 135, side 29/35, intended 41/57
```
Run every command from this folder: `meddra_29_1` and the gold set are found relative to it.

## Files

| Stage | Script | Input → output |
|---|---|---|
| — | `run_full.py` | the full pickle → `symptoms_extracted_full.csv`, by running stages 1a and 1b on chunks of 5,000 posts |
| 0 | `make_subset.py` | full Reddit pickle → `glp1_single_drug_5pct_subset.csv` |
| 1a | `simple_symptom_finder.py` | subset → `symptom_candidates.csv`: every piece of text that may be a symptom, coded to MedDRA. No filters (goal: recall). |
| 1b | `drug_attribution.py` | subset + candidates → `symptoms_extracted.csv` (and `symptoms_rejected.csv` with `--debug`): the noise filter. Keeps the symptoms the poster (or a named person) had on the post's drug (goal: keep true symptoms) |

Supporting modules:
- `pipeline_common.py`: what both scripts share (drug tagging, the spaCy + coreferee parse `parse_posts`, parse helpers, the candidate row format) and the finder's word helpers (`derived_forms`, `mine_swaps`, `resolve_noun`, `LOOKUP_EXCLUDED_SOCS`).
- `reword_pass.py`: the finder's reworded pass.
- `metamap_utils.py`: MetaMapLite runner, UMLS → MedDRA crosswalk, UMLS lay strings.
- `bert_utils.py`: pretrained NER models and SapBERT linking.
- `meddra_utils.py`: reads the exported MedDRA files.
- `effect_vocab_glp1.json`: the only hand-written word lists (weight, eating, direction for the finder; the drug's indication PTs for the filter). For another drug, copy it, edit the words and pass it with `--vocab` to both scripts.
- `score_gold.py`: scores a run against `gold/gold_set_200.csv`.
- `mdb_export.py`: exports MedDRA from the MedDRA Desktop Browser data file.

## Running stage 1
```bash
python simple_symptom_finder.py --input glp1_single_drug_5pct_subset.csv \
    --output symptom_candidates.csv
python drug_attribution.py --input glp1_single_drug_5pct_subset.csv \
    --candidates symptom_candidates.csv --debug \
    --output symptoms_extracted.csv --rejected-output symptoms_rejected.csv
python simple_symptom_finder.py --selftest && python drug_attribution.py --selftest
```
- **Script 1 (`simple_symptom_finder.py`)** writes one row per candidate: character offsets, the matched text, `match_type`, the MedDRA coding LLT → PT → HLT → HLGT → SOC, and the UMLS fields. Every pass is on by default, including MetaMapLite (needs Java) and BERT (needs torch + transformers); `--no-metamap` / `--no-bert` turn them off. Nothing is filtered: negated, hypothetical, off-drug and non-symptom terms are all written out.
- **Script 2 (`drug_attribution.py`)** parses each post again and puts each candidate back on its tokens by character offset. It runs every check on every candidate (see "Noise filter" below). Only script 1 needs Java/MetaMapLite and the BERT models.
- Give both scripts the same `--input` and `--model`. Otherwise the parses differ, and script 2 warns that candidates did not line up.

## Symptom finder passes (`simple_symptom_finder.py`)
Passes run in this order. Each later pass only fills text no earlier pass coded, except `composed`, which may replace shorter exact/lemma matches inside its phrase. `match_type` in the output names the pass.

| `match_type` | What it catches | How |
|---|---|---|
| `weight` | "lost 40 pounds", "down 30 lbs", "went from 266 to 252", "weight drop", "helped to reverse the weight gain" → *Weight decreased* / *Weight increased* | parse patterns; every word comes from the `weight` section of the vocab file |
| `eating` | "can't eat as much", "eating even less", "unable to eat more than 1/3" → *Decreased appetite*; "eat more" → *Increased appetite*; "getting fuller more quickly", "fill up fast" → *Early satiety* | the amount word must hang on the eat verb, so "eat less sugar" (a diet) is out; words from the `eating` section |
| `exact`, `lemma` | MedDRA LLT names, inflected forms ("headaches" → *Headache*) | spaCy PhraseMatcher on lowercase and lemma; one-word lemma matches keep their part of speech; acronym LLTs (ADD, AIDS) only as written |
| `composed` | "tongue feels burnt" → *Burning tongue*, "it [blood pressure] has dropped" → *Blood pressure dropped*, "stools were harder" → *Stools hard*, "gaining weight" → *Weight gain* | subject + verb/predicate and verb + object pairs from the parse (coreferee resolves "it"), looked up by lemmas in either order; the longer phrase replaces the matches inside it. `--no-composed` |
| `metamap` | MetaMapLite UMLS concepts with a MedDRA code | coded through `MetaMap/cui_to_meddra.tsv`; abbreviation collisions ("plan" → PLAN) and pure function-word hits are dropped |
| `lay` | UMLS wordings of MedDRA-mapped concepts ("acid reflux", "feeling tired", "exhausted") | lowercase and lemma (lemma only for multi-word strings); all-caps abbreviations that are also common words ("ATE", "GOT") are removed (`MetaMap/lay_acronyms.txt`) |
| `reworded` | "scalp hurts" → *Scalp pain*, "averted to food" → *Food aversion*, "It was heavier" [period] → *Heavy periods* | `reword_pass.py`: a symptom keyword noun plus words within 2 dependency hops, matched to a term's other words by lemma, word form, UMLS-mined word relations or spelling; spaCy vectors may support but never decide a match. `--no-reworded` |
| `fuzzy` | misspellings of one-word LLT names / lay strings ("nausous" → *Nausea*) | words of 5+ letters with no word vector and rare in English, within 1–2 edits; an all-caps word of up to 5 letters is an abbreviation, not a typo ("painful RLS" is not "painful rash"). `--no-fuzzy` |
| `direction` | "no appetite", "not as hungry", "don't have many cravings" → *Decreased appetite*; "hungrier" → *Increased appetite* | the direction comes from the parse (negation, less words, "not as", reducing/resolving verbs, comparatives); the term from direction words before/after the symptom word looked up in MedDRA and UMLS strings, the other direction's term turned around, or the word's MedDRA group (*Food craving* → *Appetite disorders* → *Decreased appetite*); words from the `direction` section. Re-codes earlier candidates and codes uncovered words |
| `sapbert` | MetaMapLite concepts with no MedDRA code, of 2+ words ("brain fog") | SapBERT nearest term, cosine ≥ 0.85 (see BERT below); bare words stay dropped ("seeing" would become *Hallucination, visual*) |
| `bert_ner` | "harder than normal stools" → *Stools hard*, "slowed digestion" → *Digestion impaired* | biomedical NER spans on uncovered text, coded by SapBERT at cosine ≥ 0.85 |

Weight change and parse-built phrases are verb-rooted candidates. A goal or hypothetical ("I need to lose 60 lbs", "hard to lose weight") is still a candidate, and `drug_attribution.py` rejects it as `hypothetical` or `goal`.

Left out of the retired finder because they changed nothing on the gold set (2026-11-28 comparison): `derived`, two-word and UMLS-lay fuzzy matching, `lay_swap`, `composed_mml` (phrases sent to MetaMapLite), `body_function`, `mml_recode` (one gold code), and writing unmapped MetaMapLite concepts as rows. A "longest wins" variant of `reworded` was tested against `composed` and rejected: it changed 60 codes, many to the opposite term ("continued to lose weight" → *Inability to lose weight*, "sensitivity to smells" → *Anosmia*).

## MedDRA term list
The finder matches text against all current MedDRA 29.1 LLTs, read from `meddra_29_1/`. That folder is exported from the MedDRA Desktop Browser's data file. Export it once with:
```bash
python mdb_export.py "MDB568English291/MedDRA 29.1 - English.dat" meddra_29_1
```
MedDRA is licensed data, so keep `meddra_29_1/` and the browser folder local and never share or publish them. `meddra_utils.py` reads the exported files.

## MetaMapLite (on by default; `--no-metamap` turns it off)
The symptom finder runs NLM MetaMapLite 3.6.2rc8 (UMLS 2022AA Level 0+4+9 index) over each post. Its hits are added only on text the MedDRA matchers didn't already cover.
- Everything MetaMap-related lives in `MetaMap/`: the program and index in `MetaMap/public_mm_lite/`, the original zips, and the docs link. Java 8+ is required.
- Semantic types searched: symptoms, diseases, findings and other disorder types (`SYMPTOM_STS`), plus body functions (`orgf`, `phsf`: "digestion", "metabolism"). Body functions have no MedDRA code of their own; they reach MedDRA only through `sapbert` when 2+ words long. Each list of types has its own cache folder (`MetaMap/cache/mml_nopos+orgf+phsf/`).
- The UMLS index has no MedDRA source, so `metamap_utils.py` links each UMLS concept (CUI) to a MedDRA LLT by matching the CUI's UMLS synonyms against the current MedDRA LLT names: exactly, after normalisation, or (for symptom-type CUIs) by spaCy lemmas ("Septal Q waves" → *Septal Q wave*). The result is cached in `MetaMap/cui_to_meddra.tsv`. Rebuild it after a MedDRA update with `python metamap_utils.py --crosswalk` or `--rebuild-crosswalk`. The rebuild takes about 6 minutes because of the lemma pass. MetaMapLite documentation: https://lhncbc.nlm.nih.gov/assets/files/metamaplite/README_MetaMapLite_3.6.2rc5.html
- **Known gap:** the crosswalk only maps CUIs whose strings match an LLT, about 6.6% of symptom-type CUIs. "Missed period", "Gallbladder problem" and "Feeling tired" stay unmapped. A word-vector pass was tried and dropped, because spaCy vectors put antonyms close together (increased/decreased 0.94).
- **Full fix (needs a download):** build a MetaMapLite index that includes the MDR (MedDRA) source, so every CUI carries its MedDRA code directly.
  1. Download the UMLS Metathesaurus full release (MRCONSO.RRF, MRSTY.RRF) from UTS with your licence, choosing a release that includes MDR. In MetamorphoSys, keep MDR in the subset.
  2. Build the index with MetaMapLite's builder in `MetaMap/public_mm_lite/src/main/java/gov/nih/nlm/nls/metamap/dfbuilder/` (see the MetaMapLite docs: "Creating indexes from a UMLS release").
  3. Read the MDR codes from the index's `cuisourceinfo` table in place of `cui_to_meddra.tsv`.

  Keep the result local, since it contains both UMLS and MedDRA data.
- MetaMapLite output is cached per post in `MetaMap/cache/`, so reruns skip the JVM.
- Concepts with no MedDRA equivalent are not written (2+ word ones may be coded by `sapbert`).
- Quick check: `python metamap_utils.py --text "I feel lightheaded and have acid reflux"`.

UMLS data is licensed (UTS) like MedDRA, so keep `MetaMap/` local too.

## BERT (on by default; `--no-bert` turns it off)
Pretrained models only; nothing is trained (`bert_utils.py`). Everything runs locally: only model weights are downloaded (once, into `~/.cache/huggingface`); post text never leaves the machine.
- **Install** (Python 3.9 venv): `pip install torch==2.5.1 transformers==4.46.3 sentencepiece protobuf`. Uses the Apple GPU (MPS) when present.
- **NER models** (`--bert-ner`, default `d4data,ade`): `d4data/biomedical-ner-all` (Sign_symptom / Disease_disorder) and `abhibisht89/spanbert-large-cased-finetuned-ade_corpus_v2` (ADR). Also available: `medner` (`blaze999/Medical-NER`), `bsc` (`BSC-NLP4BIA/multiclinner-en-symptom-BiomedBERT`).
- **Linking:** SapBERT (`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`) embeds MedDRA LLT names (minus the lookup-excluded SOCs and generic PTs) and UMLS lay strings of MedDRA-mapped concepts; a span is coded to the nearest one when cosine ≥ `--bert-threshold` (default 0.85). The index is cached in `MetaMap/cache/bert/` (derived from licensed data: keep it local); NER hits are cached per text in `MetaMap/cache/bert/ner/<model>/`.
- The BERT passes run last, so every rule-based code goes first; NER spans below the threshold are dropped.
- **Evaluation (2026-11-28):**
  - Linking the gold span texts themselves (top-1 PT agrees with gold): SapBERT + lay strings 39/92, SapBERT 36/92, CODER 28/92, Bio_ClinicalBERT 27/92 (a base encoder, not a linker). spaCy word vectors coded 1 of the finder's unmapped candidates correctly at their best threshold.
  - Threshold: picked as 0.85 from the gold-set curve (a 2-fold split had too few missed spans to choose); on the separate sample100 posts, judged by hand, 0.85–0.87 also gave the best precision (39–40%), but NER + SapBERT added slightly more bad codes than good there (9 good, 14 bad), mostly NER tagging ordinary words.
  - Passing whole sentences to SapBERT recovered 1 of 15 missed gold spans: it is a term matcher, not a reader.

## Noise filter (`drug_attribution.py`, refactored 2026-11-28)
The filter removes the finder's noise and keeps the real symptom text. It does **not** grade how sure the drug link is: the causality grading (time cues, onset verbs, cause words, dechallenge, dates; `--min-attribution`) and the "took the drug" uptake gate were removed. On the gold set they rejected 15 of 36 gold side-effect candidates and 30 of 50 intended ones. `--link-scope post/sentence`, `--no-uptake`, `--no-attribution` and `--attribution-types` went with them.

Every check runs on every candidate. A candidate is kept when no check that is switched on fails. The rejected file gives `reason` (the first failing check) and `reasons` (all of them, `check:reason|…`; the kept file has `reasons` too, for checks that were off). `--skip a,b` switches checks off; `question` is off by default (`--skip ""` runs all).

| Check | Rejects | Notes |
|---|---|---|
| `term` | MetaMapLite concept with no MedDRA code; excluded SOC (procedures, social circumstances, product issues); Investigations PT with no change ("Weight"); *Adverse event* / *Adverse reaction*; lowercase acronym ("add" → ADD) | |
| `word_sense` | a one-word metamap/lay/BERT/fuzzy match used as a verb ("I cut carbs" → *Wound*) or as a modifier of a non-symptom noun ("red meat" → *Erythema*, "non drowsey gravol"); any one-word candidate that is a phrasal verb ("the weight started to **fall off**" → *Fall*), a person word ("the **person**"), or a word UMLS also uses for a person/occupation or medical device (semtypes `prog`, `medd`: "my **PCP**" → *Pneumocystis jirovecii pneumonia*, "the **scale**" → *Skin exfoliation*, "syringes", "IUD"; list built from the MetaMapLite index into `MetaMap/cache/other_sense_words.txt`) | kept when the word is in the term's name ("binging" → *Binge eating*) or modifies a symptom ("painful RLS") |
| `indication` | the drug's indication PTs (`"indication"` in the vocab file: diabetes, obesity, insulin resistance, PCOS …) | unless the candidate reports a change (weight/eating/direction pass, increased/decreased term) |
| `background` | a diagnosis, a group defined by a condition, a disorder the poster has, or a medication the poster is on ("diagnosed with UC", "teens with obesity", "I have binge eating **disorder**", "I'm **on an appetite suppressant**") | parse only |
| `drug_link` | `not_drug_linked`: the sentence comes before the drug is named, or after another drug; `not_drug_dependent`: the sentence names the drug but the symptom isn't connected to it in the parse (direct, same clause, or clauses joined by and/xcomp/advcl/ccomp/parataxis) | anchors: the drug name, "it"/"this med", coreferee chains. Dose and shot words ("on 5mg", "after my second injection") also link, before the first mention too, but never block `carryover` |
| `other_drug` | another drug is closer in the parse tree | kept when the last drug named before the symptom is the target and no other drug is in its clause ("Metformin never worked … got better with Ozempic, lost weight") |
| `generic` | "can cause", "side effects such as", "associated with" | |
| `question` | the sentence ends in "?" | off by default |
| `experiencer` | generic you/they/people (also he/she that coreferee resolves to "someone"), or a non-person subject ("B12 injections can cause acne", "Wegovy **demonstrated** … weight loss in a study") | a drug subject with an effect verb (have, help, give, make, cause…) is the poster's report ("it has an appetite curbing effect") except in a present-tense claim ("Ozempic causes headaches"); a subject that is itself a symptom is passed over ("…, constipation, tongue feels burnt"), as is "this/it" in "Is this sudden weight gain…"; "we" in a past or progressive clause is the poster |
| `negation` | determiner, clause, "without", "no longer", negated "feel like / think", "hardly/barely any", a "no" above the symptom ("no out of the ordinary GI issues") | not when the negation is inside the coded phrase ("no appetite" → *Anorexia*), when an exception word intervenes ("except vivid dreams", "aside from appetite suppression"), when only the predicate of a subject symptom is negated ("appetite suppression, don't think about food"), or when a one-word body function coded to a disorder is negated ("haven't gotten my period") |
| `non_experience` | idiom ("sick of"), "for weight loss", modifier only ("weight loss journey", "pain meds") | episode nouns, mis-tagged verbs and bare objects of experience verbs are exceptions |
| `indication_clause` | the condition is why the drug was taken ("try it since I have diabetes", "insulin resistance so the Dr put me on Mounjaro") | not when the main clause stops the drug |
| `goal` | a verb-rooted candidate that is a goal, future or hypothetical ("need to lose 60 lbs", "struggling to lose weight", "would lose weight") | "started to / able to / helped" are real changes |
| `uptake` | every mention of the drug by the experiencer is a plan or a denial ("Starting Ozempic soon", "thinking **of trying** ozempic", "never did Ozempic") | no mention at all passes; "we decided to start me on" is realised |
| `pre_drug` | "before I started it" in the symptom's own clause or a time clause on it; "my whole life", "for years", "used to", "previous", "history of/with" next to the symptom | not "before starting and … lost another 6lbs" (another clause), not "never had X before" |
| `speculation` | a guess at a diagnosis: "This **could be** colitis" | could/might/may, not "can" ("I can be miserable") |
| `imperative` | an instruction to the reader: "**Please get** mad at the right people", "Try to lose weight slowly" | a subjectless base verb opening its sentence |
| `other_person` | a named other person ("my son", "he", "my brothers") when nothing in the post says anyone but the poster takes the drug | a drug mention under a person noun ("a best friend on ozempic") or in another person's clause ("her gallbladder issues flaring up on ozempic") counts |
| `conditional` | the symptom's own clause is an if/unless clause: "**if** weight loss happened to be a by product" | modals alone don't count |
| `anticipation` | fear or worry about something not yet happened: "I'm **afraid of** the nausea", "scared … I **will** gain", "worried that I **would** have to start over" | emotion = a candidate coded to a Psychiatric disorders term |
| `off_drug` | stated as happening without the drug, or with a non-drug trigger: "angry **without any medications**", "lost 30 pounds **on my own**", "**when I do intense workouts**, my body swells" | eating triggers stay with the drug (vector similarity to eat/drink/food/meal) |

Each check was kept only if it removed noise without losing gold mentions (at most 1 mention for 15+ noise candidates). `python score_gold.py kept.csv rejected.csv --positional --ablate` prints the table that decides this. Results: `Test Results/Symptom_Finder_Logic_and_Performance.md` §4.3 (project notes, outside this folder).

**Other drugs from the parse:** a rare word (wordfreq zipf < 3) used as a medication becomes an "other" drug: the object of a use or dose verb, the object of "off", a modifier of a dose noun ("wean off **lexapro**", "my **levo** dose"), or the subject of help/make/give/cause acting on the poster ("good old **adipex** has helped me lose"). Every later occurrence of the same word in the post is tagged too ("I gained 20lbs on **lexapro**"). **Coreferee wins over the pronoun rule:** a pronoun that coreferee chains to a non-drug noun ("My period … it didn't come") is never a drug anchor.

## Gold-set scoring
**Matching (default, from 2026-11-26):** a flagged mention counts as correct when its text shares a content word with the gold span. The MedDRA term is not checked. `--pt-match` restores the term check below.

Gold set: `gold/gold_set_200.csv`. **`--positional` (2026-11-28):** a flagged mention counts only where it overlaps the gold span's place in the post, so a shared word in another sentence no longer counts. Quotes (curly vs straight), case and the annotators' shorthand are handled: `a / b` (two places), `a ... b` (words left out), `a (note)` (their own note; its words count within 200 characters of the main text). All 92 gold mentions are found in their posts, each in exactly one place.

**MedDRA accuracy** is judged by hand (the bracket labels in `gold_set_200.csv` are not trusted); the per-code judgements are kept with the project's test results, not in this folder.

**`--pt-match` term check:** close MedDRA terms count as correct: the same PT; the same HLT with the same direction; a shared whole word with the same direction; or a pair in `RELATED_PTS` (e.g. *Early satiety* ≈ *Decreased appetite*). Gold labels that aren't MedDRA terms (*Food noise decreased*, *Food craving decreased*, *Binge eating decreased*, *Burning sensation of tongue*) are mapped through `GOLD_ALIASES` first. Both lists are in `score_gold.py`.

**Commands:**
- `python score_gold.py --make-input gold_input.csv` writes the pipeline input (the gold posts, in gold order).
- `python score_gold.py symptom_candidates.csv --candidates [--positional]` scores script 1 alone, with no filters: every MedDRA-coded candidate counts as kept.
- `python score_gold.py kept.csv rejected.csv` scores the full pipeline. It reports candidate recall, then final precision and recall against `gold/gold_set_200.csv`.
- `python score_gold.py kept.csv rejected.csv --positional --ablate` scores the filter with each check switched off or alone (mention level), from the `reasons` column.

