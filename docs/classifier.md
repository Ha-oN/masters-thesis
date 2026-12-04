# Norwegian News Outlet Classifier — Pipeline & Methodology Reference

**Purpose:** This document serves as both a **quick-start operational guide (Part I)** and a **comprehensive technical reference (Part II)** for the 10-class Norwegian news outlet attribution benchmark built on *Norsk Aviskorpus* (`NAK`, 2012–2019). It documents every dataset choice, preprocessing justification, script entry point, and experimental baseline.

---

# Part I: Executive Overview & Script-by-Script Quickstart

## 1. End-to-End Pipeline Architecture

The codebase separates **deterministic data preparation & modeling** (Python modules in `src/masters_thesis/` + CLI scripts in `scripts/classifier/`) from **read-only analysis & visualization** (`notebooks/`).

```text
Hugging Face Hub (articles.zip)
        │
        ▼  1. scripts/classifier/download_classifier_dataset.py
data/raw/classifier_dataset.zip
        │
        ▼  2. scripts/classifier/preprocess_classifier_dataset.py
        │     ├─ nak_parser.py       → Parse XML archives into Parquet (1,782,207 rows)
        │     └─ prepare_dataset.py  → Filter, deduplicate, temporal split & NER-mask
        ▼
data/processed/splits_temporal/
  ├── train.parquet  (2012–2017 | 250,000 rows | 10 outlets)
  ├── val.parquet    (2018      |  23,914 rows | 10 outlets)
  └── test.parquet   (2019      |  24,091 rows | 10 outlets)
        │
        ▼  3. scripts/classifier/clean.py (reclaims disk space safely)
        │
        ▼  4. scripts/classifier/run_baselines.py (Experiment 1: TF-IDF + NB / LogReg / SVM)
results/classifier/exp1_tfidf_baselines/
```

---

## 2. Script-by-Script Command Reference

All commands use `uv run` so dependencies and `.venv` are resolved automatically from the repository root.

### A. Master Data Orchestrator (`scripts/classifier/classifier.py`)
Runs the full data preparation pipeline (`download_data` $\rightarrow$ `preprocess` $\rightarrow$ `clean`) sequentially and forwards CLI flags to each stage:

```bash
# 1. Standard full run (skips completed steps; cleans raw zip/temp files while preserving classifier_dataset.parquet for the EDA notebook)
uv run python scripts/classifier/classifier.py

# 2. Force redownload from Hugging Face and rebuild all splits & NER masks from scratch
uv run python scripts/classifier/classifier.py --force

# 3. Run download and preprocessing without deleting any intermediate files afterward
uv run python scripts/classifier/classifier.py --no-clean

# 4. Run full pipeline and delete ALL raw/intermediate files afterward (including classifier_dataset.parquet, keeping only splits_temporal/)
uv run python scripts/classifier/classifier.py --clean-all

# 5. Preview cleanup deletions without removing any files
uv run python scripts/classifier/classifier.py --dry-run

# 6. Run only a single pipeline stage
uv run python scripts/classifier/classifier.py preprocess --force
```

### B. Individual Data Scripts
| Script / Module | Responsibility | Direct CLI Usage |
| :--- | :--- | :--- |
| `scripts/classifier/download_classifier_dataset.py` | Downloads the raw `NAK` archive from Hugging Face Hub via `hf_storage.download_from_hub` (strips read-only `0444` cache permissions; skips if archive or processed splits already exist). | `uv run python scripts/classifier/download_classifier_dataset.py [--force]` |
| `scripts/classifier/preprocess_classifier_dataset.py` | Invokes `nak_parser.build_nak_parquet` (XML $\rightarrow$ Parquet) and `prepare_dataset.main` (filtering, temporal splitting, CMS boilerplate removal, and NB-BERT NER de-lexicalization). | `uv run python scripts/classifier/preprocess_classifier_dataset.py [--force]` |
| `scripts/classifier/clean.py` | Verifies that `train.parquet`, `val.parquet`, and `test.parquet` exist, are non-empty, and contain `text_masked`, then calls `fs_utils.delete_file` to reclaim disk space. | `uv run python scripts/classifier/clean.py [--dry-run] [--keep-notebook \| --all]` |

### C. Modeling & Evaluation Scripts
| Script / Module | Responsibility | Direct CLI Usage |
| :--- | :--- | :--- |
| `scripts/classifier/run_baselines.py` | **Experiment 1:** Trains TF-IDF (1–2 n-grams, 100k features) + Multinomial Naive Bayes, Logistic Regression, and Linear SVM on the 512-token window; saves metrics, confusion matrices, top 15 n-grams/outlet, and predictions to `results/classifier/`. | `uv run python scripts/classifier/run_baselines.py [--text-col text_masked\|text] [--representation full_512] [--target-outlet VG]` |
| `notebooks/01_eda_and_preprocessing_justification.ipynb` | Read-only audit notebook documenting corpus distributions, anomalies, and preprocessing decisions (no file writes). | `uv run jupyter lab` |

---
---

# Part II: Detailed Technical & Methodological Reference

## 3. Dataset Selection & Raw Corpus Structure

### Candidate Datasets Evaluated
1. **SmartMedia News Dataset** (`reclab.idi.ntnu.no`): Rejected for multi-outlet classification because all articles originate exclusively from *Adresseavisen* (`AA`).
2. **Norsk Aviskorpus (`NAK`, National Library of Norway / Språkbanken)** (`oai-nb-no-sbr-4`): Selected. Contains **1,782,207 articles** spanning **2012–2019** across **11 Norwegian newspapers**, stored on Hugging Face Hub (`articles.zip`, with a 4-archive sample in `data/sample/articles/articles_sample.zip`).

### Outlet Inventory (11 Raw Outlets $\rightarrow$ 10 Benchmark Outlets)
| Acronym | Newspaper | Editorial Profile | Raw Count | Share (%) | Kept in Benchmark? |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **AP** | *Aftenposten* | National broadsheet (Oslo) | 266,991 | 14.98% | Yes |
| **DB** | *Dagbladet* | National tabloid | 235,605 | 13.22% | Yes |
| **AA** | *Adresseavisen* | Regional daily (Trøndelag / Trondheim) | 215,044 | 12.07% | Yes |
| **SA** | *Stavanger Aftenblad* | Regional daily (Rogaland / Stavanger) | 209,483 | 11.75% | Yes |
| **VG** | *Verdens Gang (VG)* | National tabloid | 195,943 | 10.99% | Yes |
| **DN** | *Dagens Næringsliv* | National business & financial daily | 163,911 | 9.20% | Yes |
| **BT** | *Bergens Tidende* | Regional daily (Vestland / Bergen) | 155,194 | 8.71% | Yes |
| **FV** | *Fædrelandsvennen* | Regional daily (Agder / Kristiansand) | 129,861 | 7.29% | Yes |
| **NL** | *Nordlys* | Regional daily (Troms / Tromsø) | 121,716 | 6.83% | Yes |
| **DA** | *Dagsavisen* | National daily (Oslo) | 82,953 | 4.65% | Yes |
| **MB** | *Morgenbladet* | Weekly cultural/intellectual paper | 5,506 | 0.31% | **Excluded** (ends in 2017) |

### Archive & XML Schema (`nak_parser.py`)
The raw zip archive follows the hierarchy:
`articles.zip` $\rightarrow$ `nak_<year>/` $\rightarrow$ `<xx>-<year>-<lll>.tar.gz` (lowercase outlet code `xx`, year, ISO 639-3 language `nob` or `nno`) $\rightarrow$ `<XX>-<YYYYMMDD>-<article-id>.xml`.

| Section | XML Element / Attribute | Example Value(s) | Presence & Parsing Behavior |
| :--- | :--- | :--- | :--- |
| **Header** | `attribute[name="file"]` | `AA-20120104-218289.xml` | Always present; matches XML filename. |
| **Header** | `attribute[name="url"]` | `http://fotball.adressa.no/...` | Always present; contains extra `frk` attribute. |
| **Header** | `attribute[name="source"]` | `AA` | Always present; target class label (`source`). |
| **Header** | `attribute[name="date"]` | `2012-01-04 14:23` or `2012-01-14` | Always present (`HH:MM` omitted on travel/gallery pieces). |
| **Header** | `attribute[name="author"]` | `Eirik Nesset Hjelvik` or `""` | Always present as tag; empty in 17.39% of articles. |
| **Header** | `attribute[name="gender"]` | `M`, `F`, `U` | Always present (`U` when author is uncredited). |
| **Header** | `attribute[name="class1"]` | `fotball,incoming`, `sport,langrenn` | Comma-separated URL path/topic tags (used for stratification). |
| **Header** | `attribute[name="class2"]` | `""` | Secondary topic tag (empty in 50.84% of rows). |
| **Header** | `attribute[name="language"]` | `nob` / `nno` | XML header language code (cross-checked against `archive_lang`). |
| **Body** | `div[type="title"][level="1"]` | `Ungt Hareid-talent blir Hødd-spelar` | Main article headline (`title`). |
| **Body** | `div[type="ingress"]` | `Etter to sesongar på Hareid...` | Lead paragraph / summary deck (`ingress`). |
| **Body** | `div[type="author"]` | `Jørn-Arne Tomasgard` | In-body byline (`body_author`). |
| **Body** | `div[type="date"]` | `Publisert: 04.01.2012 kl. 14:23` | Raw scraped webpage timestamp (`body_date`). |
| **Body** | `div[type="caption"]` | `<p>BRONSE: Sjur Røthe...</p>` | Image captions and photo credits (`caption`). |
| **Body** | `div[type="text"]` | `<p>Hareid-talentet...</p>` | Main article body (`body_text`); **omitted completely** in photo galleries (`kortreist`), yielding empty `body_text`. |
| **Body** | `div[type="title"][level="3"]` | `Erfaren spelar` | Optional in-article subheadings. |

The combined `text` field is constructed as `title + "\n\n" + ingress + "\n\n" + body_text` (excluding `caption`, `body_author`, and `body_date` to avoid photographer credits and date stamps).

---

## 4. Preprocessing Decisions & Empirical Justifications (`prepare_dataset.py`)

Every filtering and transformation step addresses a specific structural anomaly identified during exploratory data analysis (`1,782,207` $\rightarrow$ `1,281,527` clean rows):

### Step 1: Language Control (`archive_lang == "nob"`) & Excluding `MB`
* **Bokmål-only (`-15,353` rows):** Nynorsk (`nno`) accounts for only **0.86%** of the corpus, concentrated heavily in *Bergens Tidende* (`BT`, 3.8%) and *Stavanger Aftenblad* (`SA`, 2.8%) vs. `0.1%` in `AA`, `DN`, and `VG`. Filtering to `nob` prevents classifiers from identifying `BT` and `SA` via Nynorsk orthography rather than journalistic style. (It also resolves 3,900 header/archive language label mismatches.)
* **Excluding *Morgenbladet* (`MB`, `-5,272` clean rows):** `MB` is a weekly cultural newspaper (0.31% of raw corpus) whose `NAK` coverage terminates in **2017** (`0` articles in 2018 and 2019), making it incompatible with temporal validation and testing.

### Step 2: Paywall Stub, Short-Article & Watermark Removal (`-209,238` rows)
* **Empirical finding:** **11.33%** of raw articles have an empty `body_text` (`185,969` title/ingress-only stubs), fewer than 25 words (`8,204`), explicit subscription prompts (`6,244`, e.g., *"For abonnenter"*, *"Logg inn for å lese"*), or trailing ellipses (`1,597`). Because paywall rollouts jumped from **0.6–0.8% (2012–2014)** to **25–27% (2017–2019)** and affect outlets unevenly (`SA` 30.7%, `DN` 21.4%, `FV` 20.6% vs. `AA` 1.1%), keeping stubs allows classifiers to exploit article length and subscription boilerplate as shortcuts.
* **Rule:** Retain only articles with `body_words >= 35`, `has_watermark == False`, no paywall teaser regex matches, and no trailing ellipsis (`...`, `…`, `[...]`).

### Step 3: Cross-Outlet Syndicated Wire Removal (NTB) & Within-Outlet Deduplication (`-270,817` rows)
* **Empirical finding:** **9.93%** of normalized articles are duplicates across the raw corpus. In Norwegian journalism, *Norsk Telegrambyrå* (`NTB`) distributes identical wire copy to multiple subscribing outlets (`VG`, `DB`, `BT`, `AP`, `SA`, `AA`).
* **Rule:**
  1. **Cross-outlet removal (`-237,152` rows):** Any whitespace-normalized `body_text` appearing under `> 1` unique `source` is dropped completely, eliminating contradictory labels ($X \rightarrow \text{VG}$ and $X \rightarrow \text{BT}$) and cross-split leakage.
  2. **Within-outlet deduplication (`-33,665` rows):** Keep only the first occurrence per `(source, norm_body)` and `(source, title)` to prevent memorization of updated/re-published articles.

### Step 4: Temporal & Topic-Stratified Splitting (`splits_temporal/`)
To evaluate generalization to future journalism rather than memorization of contemporaneous news events, the `1,281,527` clean articles are split strictly by publication year and stratified by primary topic (`class1` first tag, grouping topics with `< 500` articles into `"other"`):
* **`train.parquet` (2012–2017):** `250,000` articles (`25,000` per outlet, stratified by `archive_year` and primary topic).
* **`val.parquet` (2018):** `23,914` articles (capped at `2,500` per outlet; `FV` has `1,414` available).
* **`test.parquet` (2019):** `24,091` articles (capped at `2,500` per outlet; `FV` has `1,591` available).

### Step 5: CMS Boilerplate Removal & De-lexicalization (`text_masked`)
To force models to rely on **stylistic, syntactic, and framing cues** rather than regional geography (`Trondheim` $\rightarrow$ `AA`, `Bergen` $\rightarrow$ `BT`), named individuals, dates, or outlet self-references, `prepare_dataset.py` constructs `text_masked` over the **512-subword encoder window** (`NbAiLab/nb-bert-base` tokenizer boundary) while keeping raw `text` intact for ablation studies:
1. **CMS Link Widget Removal (Pre-NER):** Strips standalone `Les også` / `Se også` lines (`(?im)^\s*(?:les|se)\s+også\b.*(?:\n+|$)`), which otherwise appeared in **11.42% of `VG`** and **10.69% of `DA`** opening windows vs. `< 0.3%` for most other outlets (reduced to `< 0.04%` across all splits).
2. **Neural NER Masking (`NbAiLab/nb-bert-base-ner`):** Masks `PER` $\rightarrow$ `[PER]`, `LOC` / `GPE_LOC` $\rightarrow$ `[LOC]`, and `ORG` / `GPE_ORG` $\rightarrow$ `[ORG]` (confidence $\ge 0.80$, fp16 length-sorted batching with 25k-row chunked checkpoints).
3. **Regex Masking (Post-NER):** Replaces explicit outlet names/domains (`Aftenposten`, `VG`, `DN.no`, `Adressa`, etc.) with `[OUTLET]` and dates, years, and weekdays with `[DATE]`. Running regex *after* NER avoids nested brackets (`[[ORG]]`).
4. **Tag Cleanup (`clean_masked_series`):** Absorbs trailing subword fragments attached to entity spans (`[LOC]negro` $\rightarrow$ `[LOC]`) and collapses adjacent duplicate tags (`[LOC][LOC]` $\rightarrow$ `[LOC]`).

### Justification for the 512-Token Window
* Standard BERT encoders (`NB-BERT`, `NorBERT3`, `mBERT`) have a hard 512-subword positional limit, and `text_masked` is de-lexicalized across the exact 512-token prefix (ensuring zero unmasked tail leakage).
* Journalistic *inverted pyramid* structure front-loads headline, lead (`ingress`), and editorial framing into the opening paragraphs; in our corpus, median length is **548–637 tokens** (`47.3%` of `train` articles fit 100% inside 512 tokens).

---

## 5. Experimental Design & Baseline Results

### Experiment 1: Traditional Machine Learning Baselines (`exp1_tfidf_baselines`)
Evaluated on `text_masked` (`full_512` representation, TF-IDF `ngram_range=(1, 2)`, `max_features=100,000`, `sublinear_tf=True`) across all 10 daily outlets (random baseline = `0.1000` Macro-F1):

| Model | Val Macro-F1 (2018) | Val Accuracy | Test Macro-F1 (2019) | Test Accuracy | Fit Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **TF-IDF + Multinomial Naive Bayes** (`alpha=0.1`) | 0.2747 | 0.2857 | 0.2462 | 0.2609 | 0.48s |
| **TF-IDF + Logistic Regression** (`C=1.0`) | 0.4157 | 0.4192 | 0.3758 | 0.3936 | 90.24s |
| **TF-IDF + Linear SVM** (`LinearSVC`, `C=0.5`) | **0.4187** | **0.4203** | **0.3793** | **0.3928** | 129.70s |

### Planned Subsequent Experiments
* **Experiment 2 — Contextual Pretrained Encoders (10-Class `full_512` on `text_masked`):**
  * Norwegian encoders: `NbAiLab/nb-bert-base` (`NB-BERT`) and `ltg/norbert3-base` (`NorBERT3`).
  * Multilingual baseline: `bert-base-multilingual-cased` (`mBERT`).
* **Experiment 3 — Input Representation Ablation (All De-lexicalized within 512 Tokens):**
  * `headline_only` (de-lexicalized headline alone)
  * `first_100_words` (headline + opening lead proxy)
  * `first_200_words` (short-window prose)
  * `full_512` (full 512-token headline + lead + opening body)
* **Experiment 4 — One-vs-Rest Binary Outlet Detection (`--target-outlet <XX>`):**
  * Reuses `splits_temporal/` with balanced binary targets (`y = 1` for target outlet, `0` otherwise) and evaluates Binary F1, Precision, Recall, ROC-AUC, and PR-AUC on selected outlets informed by Experiment 2's confusion matrix.