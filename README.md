# Business Entity Resolution Across Three Noisy Sources

An end-to-end entity-resolution pipeline built around the Amazon ML Challenge 2026 *Business Entity Resolution* problem statement. Given business records from three independent sources with no shared identifier, it finds which Source 2 and Source 3 records describe the same real-world business as each Source 1 record.

This is an independent project, not a competition submission. The notebook trains and evaluates on the labelled training data; there is no hidden test set.

**Final held-out result (records never used for training or threshold selection):**

| Source | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|
| Source 2 | 94.1% | 86.6% | **0.902** | 0.40 |
| Source 3 | 95.4% | 86.8% | **0.909** | 0.45 |

The first stage (blocking) can only pass along about 93% of true pairs, so that is the ceiling for these recall figures.

---

## Table of contents

1. [Problem](#problem)
2. [Data](#data)
3. [Results](#results)
4. [Pipeline overview](#pipeline-overview)
5. [Methodology](#methodology)
6. [Problems we hit and how we handled them](#problems-we-hit-and-how-we-handled-them)
7. [Repository layout](#repository-layout)
8. [Setup and how to run](#setup-and-how-to-run)
9. [Limitations](#limitations)
10. [Future work](#future-work)
11. [Environment](#environment)

---

## Problem

Business identity data arrives from several independent sources, each holding partial, noisy versions of the same entities. Source 1 is a deduplicated reference. For every Source 1 entity, find all matching records in Source 2 and Source 3. An entity may have zero, one or many matches in each source.

## Data

| Table | Rows | Columns |
|---|---|---|
| Source 1 (reference) | 2,206,821 | `entity_id`, `business_name`, `business_address`, `country` |
| Source 2 (noisy) | 5,034,616 | same |
| Source 3 (noisy) | 5,285,603 | same |
| Ground truth | 2,206,821 | `source1_entity_id`, `matched_entity_ids` (comma-separated S2/S3 IDs) |

The ground truth expands to **7,638,365 true pairs** (3,693,619 for S2, 3,944,746 for S3). Every S2/S3 record that appears in the ground truth matches exactly one S1 entity (verified in the notebook). Only about 73% of S2 and 75% of S3 records appear in any true pair (3.69M of 5.03M and 3.94M of 5.29M), so the model also has to learn to answer "no match".

Noise we identified and designed for:

- swapped word order (`private limited` / `limited private`)
- case differences
- mixed dialects inside one address, and name and address in different dialects (nine Indic scripts: Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam)
- short forms of places (`Telangana` / `TG`)
- house-number prefix variants (`#`, `H-NO`, `NO`)
- missing words in names and addresses
- digit errors in addresses (`4314` written as `314` or `413`)
- missing addresses
- country mostly correct

## Results

How candidate recall (Stage 1) and matching quality (Stage 2 and 3) evolved:

| Milestone | Candidate recall | Candidate volume | Comment |
|---|---|---|---|
| First pipeline (capped join, original cleaning) | 81% | n/a | `B_MAX` = 1000, pair cap = 200,000 |
| Cleaning fixes + compound keys + pair cap 1M (20,000-pair sample) | 97.85% | about 4.4 billion pairs per source | Not usable, too many pairs |
| **Final Stage 1** (all keys, rarity-ranked top-30, `LIM` = 100, full data) | **92.83% (S2), 92.98% (S3)** | 132.8M + 140.3M = **273M pairs** | About 26 candidates per record |

| Matching model | S2 F1 | S3 F1 | Where measured |
|---|---|---|---|
| 19 features | 0.904 | 0.910 | validation chunk 4 |
| **14 features (final)** | 0.903 | 0.909 | validation chunk 4 |
| 14 features, held-out | **0.902** | **0.909** | chunks 5-99 (3.5M S2 and 3.7M S3 true pairs) |

Throughput: the feature query went from 239-246 s per chunk to 45 s per chunk, so inference over all 200 chunks takes about 2.5 hours instead of about 13 (see problem 14).

## Pipeline overview

```
raw TSVs
  |
  v
Stage 0  transliterate 9 Indic scripts -> normalise -> expand abbreviations (country-aware)
  |
  v
Stage 1  blocking keys (word, trigram, sound skeleton, 4 compound types)
         -> S1 key index (keys shared by <= 100 entities)
         -> per S2/S3 record: score S1 candidates by summed key rarity, keep top 30
         (100 hash chunks per source, Parquet output, ~273M pairs)
  |
  v
Stage 2  14 similarity features per pair, computed in SQL (DuckDB)
  |
  v
Stage 3  LightGBM classifier -> best S1 candidate per record -> accept above threshold
  |
  v
final matches (one S1 entity per S2/S3 record, or none)
```

## Methodology

### Stage 0: cleaning

1. **Transliteration.** Nine Indic scripts are converted to Latin with `indic-transliteration`, plus fixes for characters the library does not know (candra vowels, Malayalam chillu letters, native digits, zero-width characters) and a rule for the word-final inherent "a" (dropped for North-Indian scripts, kept for Dravidian ones).
2. **Normalisation.** Unicode/ASCII folding, lowercasing, removal of `H.No / Door No / No` only when a digit follows, punctuation stripping, whitespace collapse.
3. **Curated rules.** Abbreviation expansion in names and addresses (`pvt ltd`, `ltd`, `inc`, `st`/`saint`, `rd`, `ave`, ...). State handling is country-aware: Indian short forms (TG, AP, TN, ...) are expanded only for India rows, and US state names are mapped to 2-letter codes only for US rows. Repeated words are collapsed.

### Stage 1: blocking

Five key types are generated per record, every key prefixed with the country:

| Key type | Purpose |
|---|---|
| word | exact shared tokens |
| trigram | typos and missing letters |
| sound skeleton | fold similar sounds, drop vowels and `h`, so `electronics` and `ilektroniks` meet |
| compound (4 kinds) | two sorted name words; two sorted name skeletons; house number + address skeleton; name word + house number. Individually common words become rare in combination, and sorting removes word-order noise |

Candidates are then **ranked by rarity**: each S1 entity sharing keys with an S2/S3 record gets a score equal to the sum of `ln(N1 / n1)` over the shared keys (`n1` = number of S1 entities with that key). Only the top `K` = 30 are kept. Keys shared by more than `LIM` = 100 S1 entities are ignored, because their rarity weight is tiny and they make the join about 9 times more expensive. The work is split into 100 hash-based chunks per source, so memory stays low and the run is resumable.

### Stage 2: features

Fourteen features per candidate pair, computed entirely in DuckDB SQL:

- Stage 1 evidence: `score`, `rnk`, and within-record context `score_rel`, `score_gap`, `n_cand`
- name similarity: `name_jw`, `name_sk_jw` (Jaro-Winkler on sound skeletons of sorted words), `name_jacc`, `name_len_ratio`
- address similarity: `addr_jw` (on sorted words), `addr_jacc`
- digits: `num_first_dl` (Damerau-Levenshtein on the first number, so `4314` vs `314` is distance 1), `num_overlap`
- `src_is_s3`

Missing addresses or numbers are left as nulls, which LightGBM handles natively.

### Stage 3: model and decision rule

A LightGBM binary classifier scores each pair. Because every record matches at most one S1 entity, the decision rule is: take the highest-probability candidate per record and accept it if its probability clears a per-source threshold chosen on a validation chunk. Training used chunks 0-2 (8.2M pairs, 2.6% positive), validation and thresholds chunk 4, and the final report uses chunks 5-99. Chunks are split by record and the model has no ID features.

---

## Problems we hit and how we handled them

Each entry lists what went wrong, how it was found, what we did and whether it improved the pipeline. Verdicts: **Improved**, **No effect**, **Made it worse**, **Rejected**, **Diagnostic** (changed our understanding, not the pipeline).

### Summary

| # | Problem | Verdict |
|---|---|---|
| 1 | Names in nine Indic scripts would be erased by ASCII cleaning | Improved |
| 2 | Case, punctuation and house-number prefix noise | Improved (not isolated) |
| 3 | Short forms and ambiguous state codes | Improved (with bugs, see 6) |
| 4 | Blocking recall stuck at 81% | Diagnostic |
| 5 | Which cap was responsible? | Diagnostic |
| 6 | Cleaning bugs found while reading samples | Improved (not isolated) |
| 7 | Compound keys to rescue pairs sharing only common words | Improved recall, created problem 8 |
| 8 | 4.4 billion candidate pairs | Improved after 9 and 10 |
| 9 | Dropping key types to cut volume | Rejected |
| 10 | Rarity-ranked top-K candidates | Improved |
| 11 | Join cost and the key-frequency limit | Improved |
| 12 | Disk space: 38.8 GB database file | Improved |
| 13 | Judging a model by AUC | Diagnostic |
| 14 | Feature generation took 239-246 s per chunk (about 13 h) | Improved after several failed attempts |
| 15 | Could `addr_jw` be dropped too? | Rejected |
| 16 | Is "best candidate per record" a valid rule? | Diagnostic |
| 17 | Notebook hygiene | Improved |

### 1. Names in nine Indic scripts

- **Problem:** Sources 2 and 3 contain text in Devanagari, Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Gurmukhi and Oriya. A plain ASCII-only cleaning step deletes these characters.
- **How found:** a script audit of the raw data, then a ground-truth audit: of 7,638,365 true pairs, ASCII cleaning would leave an **empty name for 6.69%** (510,892 pairs).
- **What we did:** transliterate every Indic run to Latin before any other cleaning, with fixes for characters the library misses.
- **Effect:** **Improved.** No foreign-script characters remain. Later diagnostics showed only about 0.02% of missed pairs shared no blocking key at all, so cleaning was not what limited recall. We never ran the pipeline without transliteration, so the size of the gain is not measured.

### 2. Case, punctuation, house-number prefixes

- **Problem:** `#12`, `H-NO 12`, `No. 12`, mixed case, stray punctuation.
- **What we did:** lowercasing, punctuation stripping and prefix removal in Stage 0.
- **Effect:** **Improved**, as part of the base pipeline. Not measured in isolation.

### 3. Short forms and ambiguous state codes

- **Problem:** `TG` for Telangana, `St`/`Rd`/`Ave`, `Pvt Ltd`, and codes that mean different things in different countries (`TN` is Tamil Nadu in India and Tennessee in the US).
- **What we did:** a curated dictionary, with state handling made country-aware.
- **Effect:** **Improved**, but the first version had bugs (problem 6).

### 4. Blocking recall stuck at 81%

- **Problem:** the first pipeline joined S1 to S2/S3 on shared keys and dropped keys that were too common (`B_MAX` = 1000 entities per key, 200,000 pairs per key). Recall was 81%.
- **How found:** sample 20,000 *missed* true pairs per source, regenerate keys for just those records, and classify why each was missed.
- **Finding:** only **0.02%** of the missed pairs shared no key at all, so normalisation was fine. The rest were discarded by the caps: 38.6% / 61.4% labelled `B_MAX` / pair cap for S2, 40.5% / 59.4% for S3. The median best block was about 480k pairs for the pair-cap group.
- **Effect:** **Diagnostic.** It redirected the work from cleaning to blocking.

### 5. Which cap was responsible?

- **Problem:** the diagnostic above labelled a miss "`B_MAX`" whenever `B_MAX` was tested first, even if the pair cap would also have killed it.
- **What we did:** swept the cap and a `B_MAX` x cap grid on the same missed pairs. Raising the cap to 300k / 500k / 1M / 2M would rescue 11.7% / 30.2% / 46.6% / 57.5% of the misses. Raising `B_MAX` alone, at the old 200k cap, rescued nothing. `B_MAX` only mattered once the cap exceeded about 2.4M, which means blocks of millions of pairs.
- **Effect:** **Diagnostic.** The pair cap, not `B_MAX`, was the binding constraint. A 1M cap alone was predicted to lift recall by about 9 points (46.6% of the 19% missed).

### 6. Cleaning bugs found while reading samples

- **Problems:**
  - rule order produced `private limited limited` (`ltd` was expanded before `pvt ltd`)
  - `TN`, `ME`, `MP` were read as Indian states on US rows
  - Source 3 writes US state names in full while S1/S2 use codes
  - Source 3 writes `Saint` where others write `St`
  - the `no` removal deleted the word "no" anywhere and left a stray `h` for `H.No`
  - repeated words
- **What we did:** reordered rules, made state handling country-aware, mapped US state names to codes, mapped `saint` to `street`, limited prefix removal to cases followed by a digit, collapsed repeated words.
- **Effect:** **Improved**, together with problems 7 and 5. The 81% to 97.85% jump came from the cap change, these fixes and the compound keys at once, and we did not isolate each contribution.

### 7. Pairs that share only common words

- **Problem:** many missed pairs shared words like `elite` or `pacific`, each too common to survive the caps, so no single key was usable.
- **What we did:** added compound keys (sorted name-word pairs, sorted skeleton pairs, house number + address skeleton, name word + number). A pair of common words is rare in combination, and sorting removes word-order noise.
- **Effect:** **Improved recall.** With cleaning fixes and a 1M cap, a 20,000-pair sample showed **97.85%** recall (S2 97.86%, S3 97.84%), with only 0.01% of pairs sharing no key. It also caused problem 8.

### 8. 4.4 billion candidate pairs

- **Problem:** the 97.85% setting produced about 880 candidates per S2 record, roughly 4.4 billion pairs per source (about 585 per record and 2.9 billion at a 500k cap). Impossible to store or score.
- **Effect:** forced the redesign in problems 9 to 11.

### 9. Dropping key types to cut volume

- **Tried:** removing trigrams, or using only compound keys, or compound plus skeleton keys.
- **Result:** no trigrams: recall 98.5% / 97.4% but still about 625-675 candidates per record; compound only: about 160 candidates but recall 90.3%; compound + skeleton: 96.0% / 95.0% at about 380-420 candidates.
- **Effect:** **Rejected.** No key subset gave a good volume-versus-recall trade-off.

### 10. Rarity-ranked top-K

- **What we did:** keep all key types but rank each record's candidates by summed key rarity and keep only the top K.
- **Result:** on the sample, top-20 with all keys kept about 95% recall (S2 95.2%, S3 94.6%) at 20 candidates per record instead of about 840.
- **Effect:** **Improved.** This is what made the volume manageable.

### 11. Join cost and the key-frequency limit

- **Problem:** top-K does not make the work cheaper by itself, because every candidate has to be scored first. Very common keys add a lot of join rows and little ranking value.
- **What we did:** tested `LIM`, the maximum number of S1 entities a key may have. Join rows per record fell from about 1,130 (`LIM` = 1000) to about 125 (`LIM` = 100), costing roughly 2-2.5 points of recall; `LIM` = 30 fell below 90%.
- **Effect:** **Improved.** We chose `LIM` = 100 and K = 30. On the 2,000-pair test sample, `LIM` = 300 would have given about +0.6 (S2) and +1.0 (S3) points of top-30 recall at about 3 times the join cost; we did not run it.
- **Full-data result:** recall@30 of **92.83% (S2) and 92.98% (S3)**, 273M pairs, in about 2.2 hours. For comparison, keeping only the top-1 gives about 84-85%.

### 12. Disk space: a 38.8 GB database file

- **Problem:** the first pipeline stored its key and candidate tables inside DuckDB, and dropping tables never shrinks a DuckDB file.
- **What we did:** diagnostics became streamed or TEMP-table queries; final candidates are written to compressed Parquet chunks (0.87 GB for S2, 0.92 GB for S3); the old database file was deleted and replaced by a tiny one holding only views.
- **Effect:** **Improved.** About 38 GB freed.

### 13. Judging the model by AUC

- **Problem:** AUC was 0.9995 from the first model, which sounds perfect.
- **Why it misleads:** 97% of candidate pairs are obvious non-matches, so AUC is dominated by easy negatives.
- **What we did:** evaluated the real task instead: pick the best candidate per record, accept above a threshold, and score precision, recall and F1 against *all* ground-truth pairs (including those Stage 1 missed).
- **Effect:** **Diagnostic.** F1 was 0.904 / 0.910 against a Stage 1 ceiling of 93.0%.

### 14. Feature generation: 239-246 s per chunk

At that speed, scoring all 200 chunks would take about 13 hours. Everything we tried, in order:

| Attempt | Result | Verdict |
|---|---|---|
| Drop five low-importance features (`addr_sk_jw`, `name_jw_sorted`, `addr_missing`, `addr_lev`, `name_lev`) | F1 unchanged (0.903 / 0.909), but one chunk took 246 s against 239 s | No effect on speed. Kept the smaller 14-feature model anyway |
| More DuckDB threads (2 to 20) | no speed-up. The first benchmark file probably had only about 2 Parquet row groups, so it was unreliable; a corrected benchmark with 15 row groups also showed no scaling | No effect |
| Process several chunks in parallel | memory use hit 94% on a 16 GB machine; 7 chunks took about 75 min against an estimated 28 min serially | Made it worse |
| Profile the real query | per-feature costs measured (address Jaro-Winkler about 38 s, name-skeleton Jaro-Winkler about 12 s, address Jaccard about 13 s, numbers cheap); but the parts did not add up to the whole | Diagnostic |
| Ablation of the real query | per-pair features only 45 s; adding window functions 97 s (+52 s); label join +4 s; both 126 s | **Found the cause** |

- **Cause:** the window features (`score_rel`, `score_gap`, `n_cand`) were computed with `PARTITION BY` over a table about 20 columns wide, so DuckDB carried all the string columns through a sort. On a narrow table the same windows took 0.2 s.
- **Fix:** compute per-pair features in SQL without windows or labels (the label is not needed at inference), then compute the three window features afterwards in Polars.
- **Verification:** on S2 chunk 4, the new pipeline matched 1,335,789 of 1,335,789 rows with a maximum absolute difference of **0** for every feature.
- **Effect:** **Improved.** 45 s per chunk, so all 200 chunks run in about 2.5 hours, roughly 5 times faster.

### 15. Could `addr_jw` be dropped too?

- **Why we tried:** it is the most expensive single feature, with under 1% of the model's importance gain.
- **Result:** F1 fell to 0.900 / 0.905 (from 0.903 / 0.909). S3 dropped by 0.004, beyond the 0.003 tolerance we set.
- **Effect:** **Rejected.** `addr_jw` stays.

### 16. Is "best candidate per record" a valid rule?

- **Question:** could an S2/S3 record legitimately match several S1 entities, which would cap recall under a top-1 rule?
- **Check:** counted distinct S1 entities per S2/S3 record in the ground truth. The maximum is 1 for both sources.
- **Effect:** **Diagnostic.** The rule is valid. The recall lost at the 0.40-0.45 thresholds is the precision-recall trade-off, not a rule limitation.

### 17. Notebook hygiene

- Kernel restarts left cells that failed with `NameError` and several print-only state checks; these were removed.
- `lite_f1`, used by the `addr_jw` experiment, had never been saved in the notebook; its definition was restored.
- The first diagnostic cell ends in an `AttributeError` (DuckDB results have no `.pl()`); it is kept as a record and the next cell completes the classification.

---

## Repository layout

```
amazon_challenge_clean.ipynb   the full pipeline, with markdown above every cell
README.md                      this file
```

Files the notebook produces (default location `E:\amazon ML challenge\work\`):

```
s1.parquet  s2.parquet  s3.parquet  gt.parquet     cleaned data and ground truth
s1_index.parquet                                    S1 key index (keys shared by <= 100 entities)
candidates\    s2_c000..099.parquet, s3_c000..099.parquet   top-30 candidates per record
stage2\        feat_*.parquet     training/validation features
               pred2_*.parquet    best candidate and probability per record, one file per chunk
               final_model.txt    trained LightGBM model (14 features)
               final_config.json  feature list, thresholds, LIM, K
blocking_database.duckdb                            views over the Parquet files only
```

## Setup and how to run

**Requirements:** Python 3.13, `polars`, `duckdb`, `lightgbm`, `numpy`, `indic-transliteration` (the notebook installs them with `%pip`).

1. Put the four TSV files (`train_source1.tsv`, `train_source2.tsv`, `train_source3.tsv`, `train_ground_truth.tsv`) in a folder and set `DATA_DIR` in the load cell.
2. Set `WORK` in the Stage 1 setup cell to a folder with enough space (the Parquet outputs are a few GB).
3. Run the notebook top to bottom. Sections 1b onwards can be run in order. Section 1a (diagnostics) depends on tables of the first pipeline that no longer exist; it is kept for its outputs and is not meant to be re-run.
4. Long steps are resumable: the chunked Stage 1 run and the inference loop skip chunks that already exist on disk.

Approximate times on the machine described below:

| Step | Time |
|---|---|
| S1 key index (first time) | about 10 min |
| Stage 1 chunked candidate generation (200 chunks) | about 2.2 h |
| Training and validation features (7 chunks) | about 4 min per chunk when run serially |
| Inference over all 200 chunks | about 45 s per chunk, about 2.5 h |

To apply the model to new data, run the same cleaning and Stage 1 on it, compute features with the final feature query, then load `final_model.txt` and apply the thresholds in `final_config.json`.

## Limitations

- **Stage 1 ceiling.** About 7% of true pairs never reach the model (recall@30 is about 93%), so recall cannot exceed that.
- **Metric.** F1 is our own choice; no external metric or hidden test set was used. All results come from the provided labelled data, split by record. S1 entities appear on both sides of the split, but the model has no ID features and the ranking score uses no label information.
- **Sample estimates.** Design decisions used samples (about +/-0.3 points for 20,000 pairs, about +/-1 point for 2,000). The final numbers are on full data.
- **Hand-written rules.** The abbreviation and state rules are written for India and US data and are not exhaustive.
- **Transliteration is approximate.** It is phonetic, and the sound-skeleton keys exist to bridge the differences.
- **`LIM` is an absolute count.** Its effect depends on the size of Source 1; a much smaller or larger reference set would shift recall and cost.
- **Thresholds** were chosen per source on a single validation chunk. F1 is flat between roughly 0.30 and 0.50, so this is not delicate.
- **Hash-based chunks.** Chunk assignment uses DuckDB's `hash`; a different DuckDB version could assign records to different chunks, which would change the train/validation split (not correctness).

## Future work

- Recover part of the missing 7% with `LIM` = 300 (about +0.6 to +1.0 points on the test sample, about 3 times the cost) or a cross-script nearest-neighbour blocker (character n-gram TF-IDF or multilingual embeddings).
- Error analysis: read 50 wrong or missed validation records side by side to pick the next features.
- A second-level feature using the model's own probabilities (how far the best candidate is ahead of the second best).
- Train on more than 3 of the 100 chunks per source and tune the LightGBM hyperparameters (defaults were used).
- Compute the string preparation (sorting, skeletons) once per record instead of once per pair.

## Environment

- Windows, 16 GB DDR5 RAM, 20 logical CPU cores, NVMe SSD
- Python 3.13.7, Polars 2.2.0, DuckDB 2.0.1, LightGBM 4.7.0, NumPy 2.3.3

## Author

Suhani Rajangaonkar
