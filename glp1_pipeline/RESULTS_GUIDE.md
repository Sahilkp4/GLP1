# GLP-1 Reddit symptom extraction: what the code does and what the results mean

This guide covers `symptoms_extracted_full.csv` (and `symptoms_removed_person_or_device.csv`),
produced on 2026-11-29 from `glp1_db_20231019_edited.pickle`.

**At a glance**

| | |
|---|---|
| Posts in the source pickle | 391,461 |
| Posts that name exactly one GLP-1 drug (processed) | 323,524 |
| Posts with at least one kept symptom | 103,723 |
| Symptom rows (one per mention) | 224,574 |
| Distinct MedDRA Preferred Terms | 2,981 |

---

## 1. What the code does

The pipeline turns free-text Reddit posts into a table of symptom mentions coded to
**MedDRA 29.1**. It runs entirely on the local machine; no post text is sent to an outside
service. It has two scripts that always run in this order:

```
posts ──► simple_symptom_finder.py ──► candidates ──► drug_attribution.py ──► kept symptoms
          (find anything that could       (high recall,       (remove noise:         (this file)
           be a symptom, code it)          lots of noise)      context checks)
```

### 1.1 Selecting posts (`run_full.py`)
1. Loads the pickle and numbers its rows 0…391,460 (`reset_index(drop=True)`; the pickle's own
   index has duplicates). This number becomes `row_id`.
2. Keeps a post only if its text (lowercased) contains **exactly one** of these drug names:
   semaglutide, ozempic, wegovy, rybelsus, tirzepatide, mounjaro, liraglutide, saxenda,
   dulaglutide, trulicity, exenatide, byetta, bydureon, lixisenatide, adlyxin, retatrutide.
   Posts naming two or more GLP-1 drugs are left out, so every symptom can be tied to one drug.
3. Splits the 323,524 posts into 65 chunks of 5,000, runs both scripts on each chunk, and joins
   the results.

### 1.2 Script 1: the symptom finder (`simple_symptom_finder.py`)
Goal: **recall**. It flags every piece of text that is, or describes, a MedDRA term, and does
no filtering by context (negation, who, which drug); that is script 2's job.

Each post is parsed with spaCy (`en_core_web_lg`) plus coreferee (pronoun resolution). Then a
series of passes runs in a fixed order. A later pass only codes text that no earlier pass has
coded (except `composed`, which may replace shorter matches inside its phrase). The pass that
found a mention is recorded in `match_type`.

| Pass (`match_type`) | What it finds | Example |
|---|---|---|
| `weight` | Weight change stated as a change or a number | "lost 40 pounds", "down 30 lbs", "went from 266 to 252" → *Weight decreased* |
| `eating` | How much the poster eats / how fast they fill up | "can't eat as much" → *Decreased appetite*; "fill up fast" → *Early satiety* |
| `exact` | A MedDRA term name written as-is | "nausea" → *Nausea* |
| `lemma` | An inflected form of a MedDRA term name | "headaches" → *Headache* |
| `composed` | A term built from subject + verb / verb + object in the parse | "tongue feels burnt" → *Burning tongue*; "stools were harder" → *Stools hard* |
| `metamap` | A UMLS concept found by NLM MetaMapLite, mapped to MedDRA | "worried" → *Anxiety* |
| `lay` | An everyday UMLS wording of a MedDRA-mapped concept | "acid reflux", "feeling tired" |
| `reworded` | A symptom noun plus nearby words matched to a term's other words | "scalp hurts" → *Scalp pain* |
| `fuzzy` | A misspelling (1–2 letters off) of a one-word term | "nausous" → *Nausea* |
| `direction` | An up/down change in a normal function | "no appetite", "not as hungry" → *Decreased appetite*; "hungrier" → *Increased appetite* |
| `sapbert` | A 2+ word MetaMapLite concept with no MedDRA code, coded by the SapBERT model to the nearest MedDRA term (similarity ≥ 0.85) | "brain fog" |
| `bert_ner` | A span tagged as a symptom by pretrained biomedical NER models, coded by SapBERT (≥ 0.85) | "slowed digestion" → *Digestion impaired* |

The only hand-written word lists are in `effect_vocab_glp1.json` (weight, eating and direction
words, and the drug's indication terms).

**How UMLS concepts reach MedDRA.** The MetaMapLite index (UMLS 2022AA) has no MedDRA source,
so each UMLS concept is linked to a MedDRA term by matching its UMLS names to MedDRA term names
(exactly, after normalisation, or by lemmas). This crosswalk covers only part of UMLS; concepts
without a MedDRA match are dropped (or sent to SapBERT if 2+ words long).

### 1.3 Script 2: the noise filter (`drug_attribution.py`)
Goal: remove noise while keeping true symptoms (recall first). It parses each post again, puts
each candidate back on its words by character offset, and runs **every check on every
candidate**. A candidate is kept only if **no** check fails. It does **not** grade how certain
it is that the drug caused the symptom.

| Check | Removes a candidate when… | Example removed |
|---|---|---|
| `term` | the MedDRA term itself is not a symptom: a UMLS concept with no MedDRA code; a SOC of procedures, social circumstances or product issues; an Investigations term with no change ("Weight"); "Adverse event"; a lowercase word matched to an all-caps acronym | "add" → ADD |
| `word_sense` | a one-word match is used in another sense: as a verb, as a modifier of a non-symptom noun, as a phrasal verb, as a person word, or a word UMLS also uses for a person/occupation or a medical device | "I cut carbs" → *Wound*; "red meat" → *Erythema*; "my PCP"; "the scale" |
| `indication` | it is a condition the drug is taken for (diabetes, obesity, PCOS…), unless a change is reported | "my diabetes" |
| `background` | it is a diagnosis, a group defined by a condition, a disorder the poster has, or a medication they're on | "diagnosed with UC", "teens with obesity" |
| `drug_link` | the sentence comes before the drug is mentioned, or after another drug; or the sentence names the drug but the symptom isn't connected to it in the parse | |
| `other_drug` | another drug is closer to the symptom in the parse tree | "Metformin gave me diarrhoea" |
| `generic` | a general claim, not an experience | "can cause", "side effects such as" |
| `experiencer` | the person is generic (you, people, they) or the subject is not a person | "People on Wegovy get headaches" |
| `negation` | the symptom is negated | "no nausea", "haven't lost any weight" |
| `non_experience` | an idiom, a purpose, or a modifier only | "sick of", "for weight loss", "weight loss journey" |
| `indication_clause` | the condition is why the drug was taken | "insulin resistance so the Dr put me on Mounjaro" |
| `goal` | a goal, future or hypothetical | "need to lose 60 lbs", "would lose weight" |
| `uptake` | every mention of the drug by that person is a plan or a denial | "thinking of trying Ozempic" |
| `pre_drug` | it happened before the drug | "before I started it", "my whole life", "used to" |
| `speculation` | a guess at a diagnosis | "This could be colitis" |
| `imperative` | an instruction to the reader | "Try to lose weight slowly" |
| `other_person` | a named other person, when nothing says anyone but the poster takes the drug | "my son has ADHD" |
| `conditional` | the symptom's clause is an if/unless clause | "if weight loss happened…" |
| `anticipation` | fear or worry about something that hasn't happened | "I'm afraid of the nausea" |
| `off_drug` | stated as happening without the drug or with a non-drug trigger | "lost 30 pounds on my own" |
| `question` | the sentence ends in "?" — **switched off** in this run (rows are kept and marked in `reasons`) | |

Each check was kept only if, on a hand-labelled 200-post gold set, it removed noise without
losing real symptom mentions. On that gold set the full pipeline finds 29 of 35 side-effect
mentions and 41 of 57 intended-effect mentions (weight loss, appetite), with about 25% of kept
mentions being side effects, 57% side or intended effects, and the rest noise.

### 1.4 Post-run correction (2026-11-29)
After the run, the `word_sense` check gained the person/device rule (one-word candidates that
UMLS also uses for a profession or medical device). It was applied to the finished file, which
removed 3,992 rows — mainly "PCP" → *Pneumocystis jirovecii pneumonia* (1,884), "scale(s)" →
*Skin exfoliation* (1,720), "syringes" → *Syringomyelia* (179) and "IUD" → *Foetal death*
(152). About 15 of the removed rows were real symptoms ("couldn't keep my balance", "flashes
of nausea"). The removed rows are in `symptoms_removed_person_or_device.csv` (same columns).

---

## 2. Columns

One row = one symptom mention in one post. A post can have many rows; post-level columns
(`row_id`, `id`, `drug_name`, `body`) repeat on each.

### 2.1 Which post

| Column | Meaning | Possible values |
|---|---|---|
| `row_id` | Row number of the post in `glp1_db_20231019_edited.pickle` after `reset_index(drop=True)`. Use it to join back `subreddit`, `author`, `created_utc`. | integer 0–391,460 |
| `id` | Reddit post or comment ID. | e.g. `17j77vv` |
| `drug_name` | The single GLP-1 drug name found in the post (lowercase, as matched). Brand and generic names are kept separate (`ozempic` ≠ `semaglutide`). | `ozempic`, `mounjaro`, `wegovy`, `semaglutide`, `saxenda`, `trulicity`, `rybelsus`, `tirzepatide`, `liraglutide`, `byetta`, `bydureon`, `retatrutide`, `exenatide`, `dulaglutide`, `lixisenatide`, `adlyxin` |

### 2.2 The symptom text

| Column | Meaning | Possible values |
|---|---|---|
| `symptom_text` | The words in the post that were coded. | e.g. `lost 25 lbs`, `nauseous` |
| `start_char`, `end_char` | Character positions of `symptom_text` in `body` (`body[start_char:end_char]`). | integers |
| `match_type` | Which finder pass found it (see §1.2). | `exact`, `lemma`, `weight`, `eating`, `composed`, `metamap`, `lay`, `reworded`, `fuzzy`, `direction`, `sapbert`, `bert_ner` |
| `fuzzy_dist` | For `fuzzy` matches, the number of letter edits to the MedDRA term. | `0` (not a fuzzy match), `1`, `2` |

### 2.3 How the symptom is linked to the drug

| Column | Meaning | Possible values |
|---|---|---|
| `link_method` | Why the symptom counts as being about the post's drug. Several reasons are joined with `+` (e.g. `coreferee+explicit`). | `explicit` – the drug is named in the sentence<br>`coreferee` – a pronoun the coreferee model resolves to the drug<br>`dep_rule` – "it" / "this" / "this med" taken to mean the drug by parse rules<br>`dep_rule_cataphora` – a pronoun pointing forward to a drug named later in the sentence<br>`dose` – a dose or shot word ("on 5mg", "my second injection")<br>`carryover` – the sentence doesn't mention the drug, but comes after the drug was mentioned with no other drug in between (57% of rows; the weakest link) |
| `drug_anchor` | The word that made the link. | the drug name as written (`Ozempic`), `it`, `this`, `that`, a dose word…; empty for `carryover` |
| `dep_relation` | How closely the symptom and anchor are connected in the parse tree. | `direct` – one attaches straight to the other<br>`same_clause` – same clause<br>`linked_clause` – clauses joined by and / a subordinate or complement clause<br>`carryover` – no anchor in the sentence |

### 2.4 Who had it

| Column | Meaning | Possible values |
|---|---|---|
| `experiencer` | The subject of the symptom's clause, as written (case kept). | **The poster:** `I`, `my`, `me`, `myself`, `we`, `us` (and capitalised forms)<br>**Another person:** `she`, `her`, `he`, `his`, `him`, a person noun (`husband`, `mom`, `friend`…) or a name (~7,000 rows)<br>`implicit` – no person subject in the clause ("Nausea all day"); the poster is assumed<br>`drug` – the drug is the subject of an effect verb ("it gave me headaches", "it helps")<br>`drug-caused` – the drug is the subject of a past or ongoing causal verb ("it caused", "has made", "is causing")<br>Occasionally another word the parser took as a person (e.g. a drug nickname) |

### 2.5 MedDRA coding (MedDRA 29.1)
MedDRA is a five-level hierarchy. **Count symptoms by `pt_name`.**

| Column | Meaning | Possible values |
|---|---|---|
| `llt_code`, `llt_name` | Lowest Level Term: the MedDRA wording closest to the post. | 8-digit code; 5,170 distinct names, e.g. `Feeling sick` |
| `pt_code`, `pt_name` | Preferred Term: the standard concept. Several LLTs share one PT. | 8-digit code; 2,981 distinct, e.g. `Nausea` |
| `hlt_code`, `hlt_name` | High Level Term: a group of related PTs. | 8-digit code |
| `hlgt_code`, `hlgt_name` | High Level Group Term: a group of HLTs. | 8-digit code |
| `soc_code`, `soc_name`, `soc_abbrev` | System Organ Class: the body system (the PT's primary SOC). | 24 values; see table below |

| `soc_abbrev` | `soc_name` | `soc_abbrev` | `soc_name` |
|---|---|---|---|
| Blood | Blood and lymphatic system disorders | Inv | Investigations (here: weight change) |
| Card | Cardiac disorders | Metab | Metabolism and nutrition disorders (appetite) |
| Cong | Congenital, familial and genetic disorders | Musc | Musculoskeletal and connective tissue disorders |
| Ear | Ear and labyrinth disorders | Neopl | Neoplasms benign, malignant and unspecified |
| Endo | Endocrine disorders | Nerv | Nervous system disorders |
| Eye | Eye disorders | Preg | Pregnancy, puerperium and perinatal conditions |
| Gastr | Gastrointestinal disorders | Psych | Psychiatric disorders |
| Genrl | General disorders and administration site conditions | Renal | Renal and urinary disorders |
| Hepat | Hepatobiliary disorders | Repro | Reproductive system and breast disorders |
| Immun | Immune system disorders | Resp | Respiratory, thoracic and mediastinal disorders |
| Infec | Infections and infestations | Skin | Skin and subcutaneous tissue disorders |
| Inj&P | Injury, poisoning and procedural complications | Vasc | Vascular disorders |

### 2.6 UMLS fields
Filled only when the UMLS concept was involved (`metamap`, `lay`, `sapbert` and some
`direction` rows; empty on about 80% of rows).

| Column | Meaning | Possible values |
|---|---|---|
| `cui` | UMLS Concept Unique Identifier. | `C` + 7 digits, e.g. `C0027497` |
| `umls_name` | The concept's UMLS preferred name. | text |
| `semtypes` | UMLS semantic type(s) of the concept, comma-separated. | `sosy` sign or symptom · `fndg` finding · `dsyn` disease or syndrome · `mobd` mental or behavioural dysfunction · `patf` pathologic function · `orgf` organism function · `phsf` physiologic function · `inpo` injury or poisoning · `neop` neoplastic process · `cgab` congenital abnormality · `anab` anatomical abnormality · `acab` acquired abnormality · `emod` experimental model of disease |
| `map_method` | How the concept was matched to the MedDRA term. | `preferred` – the concept's preferred name equals the MedDRA LLT<br>`synonym` – a UMLS synonym equals the LLT<br>`normalized` – equal after removing qualifiers like "NOS" or reordering "pain, abdominal"<br>`lemma` – equal after lemmatising<br>`…_pt` (e.g. `synonym_pt`) – the same, matched to a PT name<br>`lay:SOURCE` – matched via an everyday wording from that UMLS source vocabulary (e.g. `lay:CHV` consumer health vocabulary, `lay:SNOMEDCT_US`, `lay:NCI`, `lay:LNC`, `lay:MEDLINEPLUS`)<br>`sapbert:STRING:SCORE` – coded by SapBERT: the MedDRA/UMLS string it matched and the cosine similarity (0.85–1.00) |

### 2.7 Context and filter notes

| Column | Meaning | Possible values |
|---|---|---|
| `sentence` | The sentence containing the symptom. | text |
| `body` | The full post text (repeated on every row of the post). | text |
| `reasons` | Checks that were switched off but would have rejected the row, as `check:reason` joined by `|`. | empty (most rows) · `question:question` – the sentence is a question (6,138 rows) · in the removed file: `word_sense:person_or_device` |

---

## 3. Reading the results sensibly
- **Intended effects are included.** *Weight decreased* (45k rows) and *Decreased appetite* (13k)
  are mostly the drug's intended effect, not adverse events.
- **Stricter subsets:** drop `link_method == "carryover"` for a closer drug link, drop
  third-person `experiencer` values for the poster only, drop `reasons == "question:question"`
  for statements only.
- **Known remaining noise:** some one-word codes are still wrong — "endo" (endocrinologist) →
  *Endometriosis*, "term" ("long term") → *Term birth*, "cravings" → *Drug dependence*,
  "bites" (of food) → *Bite*, "cold" → *Nasopharyngitis*, "sick of" → *Illness*. A few long
  medical-history posts contribute many rows each (81 posts have more than 20).
- **Not a causality judgement.** A kept row means the poster reported the symptom in
  connection with the drug, not that the drug caused it.

## 4. Licensing and privacy
- MedDRA codes and terms are licensed (MSSO); UMLS data are licensed (NLM UTS). Check your
  licence terms before sharing this file publicly.
- `body` and `sentence` contain Reddit users' own health descriptions, and `id` links to the
  original post.
