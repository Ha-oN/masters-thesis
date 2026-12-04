"""
Reproducible data cleaning, temporal splitting, and NER de-lexicalization pipeline
for the Norsk Aviskorpus (NAK 2012–2019) 10-class outlet classification benchmark.

Usage:
    uv run python -m masters_thesis.prepare_dataset
    uv run python -m masters_thesis.prepare_dataset --force
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

from masters_thesis.config import settings

# --- Regex Patterns ---

PAYWALL_REGEX = re.compile(
    r"(?:for abonnenter|allereie abonnent|allerede abonnent|bli abonnent|"
    r"kjøp tilgang|logg inn for å lese|les hele saken|du må være abonnent|"
    r"denne saken er forbeholdt|tegne abonnement|prøv i \d+ (?:kr|kroner|dager|måneder))",
    flags=re.IGNORECASE,
)

# Standalone CMS "Read also" / "See also" widget lines (e.g. "LES OGSÅ: ...", "Les også om ...")
CMS_WIDGET_REGEX = re.compile(r"(?im)^\s*(?:les|se)\s+også\b.*(?:\n+|$)")

DATE_REGEX = re.compile(
    r"\b(?:"
    r"\d{1,2}\.\s*(?:januar|februar|mars|april|mai|juni|juli|august|september|oktober|november|desember)(?:\s+\d{4})?"
    r"|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
    r"|(?:19|20)\d{2}"
    r"|(?:mandag|tirsdag|onsdag|torsdag|fredag|lørdag|søndag)"
    r")\b",
    flags=re.IGNORECASE,
)

OUTLET_REGEX = re.compile(
    r"\b(?:aftenposten|a-magasinet|dagbladet|adresseavisen|adressa|"
    r"stavanger aftenblad|aftenbladet|vg|verdens gang|vg\+|"
    r"dagens næringsliv|dn\.no|bergens tidende|bt\.no|"
    r"fædrelandsvennen|fvn\.no|nordlys|nord24|dagsavisen)\b",
    flags=re.IGNORECASE,
)

DOUBLE_BRACKET_RE = re.compile(r"\[\[(?:PER|LOC|ORG|DATE|OUTLET)\]\]")
TRAILING_FRAGMENT_RE = re.compile(r"(\[(?:PER|LOC|ORG|DATE|OUTLET)\])[A-Za-zÆØÅæøå]+")
ADJACENT_DUP_RE = re.compile(r"(\[(?:PER|LOC|ORG|DATE|OUTLET)\])(?:\s*\1)+")

ENTITY_MAP = {
    "PER": "[PER]",
    "LOC": "[LOC]",
    "GPE_LOC": "[LOC]",
    "GPE_ORG": "[ORG]",
    "ORG": "[ORG]",
}


# --- Step 1: Filtering & Deduplication ---


def clean_corpus(raw_path: Path, output_path: Path) -> pd.DataFrame:
    """Filter raw NAK parquet to a clean 10-outlet Bokmål corpus without NTB duplicates."""
    df = pq.read_table(raw_path).to_pandas()
    n_start = len(df)
    print(f"[1/3] Loaded raw dataset: {n_start:,} rows")

    # 1. Keep Bokmål only & exclude Morgenbladet (no 2018–2019 coverage, weekly format)
    df = df[(df["archive_lang"] == "nob") & (df["source"] != "MB")].copy()
    print(f"  After Bokmål-only & excluding MB:      {len(df):,}")

    # 2. Drop empty bodies, short stubs (< 35 body words), watermarks, and paywall teasers
    body_clean = df["body_text"].fillna("").str.strip()
    body_words = body_clean.str.split().str.len()
    has_paywall = df["text"].fillna("").str.contains(PAYWALL_REGEX, regex=True)
    ends_ellipsis = body_clean.str.endswith(("...", "…", "[...]"))

    df = df[
        (body_words >= 35)
        & (~df["has_watermark"])
        & (~has_paywall)
        & (~ends_ellipsis)
    ].copy()
    print(f"  After dropping stubs & paywalls:     {len(df):,}")

    # 3. Drop cross-outlet syndicated duplicates (e.g., NTB wire stories)
    df["_norm_body"] = (
        df["body_text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    )
    sources_per_body = df.groupby("_norm_body")["source"].transform("nunique")
    df = df[sources_per_body == 1].copy()
    print(f"  After dropping cross-outlet NTB:     {len(df):,}")

    # 4. Deduplicate within each outlet
    df = df.drop_duplicates(subset=["source", "_norm_body"], keep="first")
    df = df.drop_duplicates(subset=["source", "title"], keep="first")
    df = df.drop(columns=["_norm_body"]).reset_index(drop=True)
    print(f"  After within-outlet deduplication:   {len(df):,} ({len(df)/n_start:.1%} retained)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, engine="pyarrow", compression="snappy", index=False)
    print(f"  Saved clean corpus -> {output_path}")
    return df


# --- Step 2: Temporal & Stratified Splitting ---


def _stratified_cap(
    sub_df: pd.DataFrame, max_n: int, strat_cols: list[str], seed: int = 42
) -> pd.DataFrame:
    """Downsample sub_df to max_n rows while preserving proportions across strat_cols."""
    if len(sub_df) <= max_n:
        return sub_df

    strat_key = sub_df[strat_cols].astype(str).agg("_".join, axis=1)
    counts = strat_key.value_counts()

    strat_key = strat_key.where(strat_key.map(counts) >= 2, "rare_stratum")
    counts = strat_key.value_counts()

    if counts.get("rare_stratum", 0) == 1 and len(counts) > 1:
        largest_stratum = counts.drop("rare_stratum").idxmax()
        strat_key = strat_key.replace("rare_stratum", largest_stratum)
        counts = strat_key.value_counts()

    if len(counts) < 2 or max_n < len(counts):
        return sub_df.sample(n=max_n, random_state=seed)

    sampled, _ = train_test_split(
        sub_df, train_size=max_n, stratify=strat_key, random_state=seed
    )
    return sampled


def create_temporal_splits(
    clean_path: Path,
    split_dir: Path,
    train_cap: int = 25_000,
    eval_cap: int = 2_500,
    seed: int = 42,
) -> None:
    """Create temporal train (2012–2017), val (2018), and test (2019) splits."""
    print("\n[2/3] Creating temporal splits...")
    df = pd.read_parquet(clean_path)
    df["year_int"] = df["archive_year"].astype(int)

    df["_topic"] = df["class1"].fillna("").str.split(",").str[0].str.strip()
    topic_counts = df["_topic"].value_counts()
    rare_topics = topic_counts[topic_counts < 500].index
    df.loc[df["_topic"].isin(rare_topics), "_topic"] = "other"

    train_parts, val_parts, test_parts = [], [], []
    for _, group in df.groupby("source"):
        train_parts.append(
            _stratified_cap(group[group["year_int"] <= 2017], train_cap, ["archive_year", "_topic"], seed)
        )
        val_parts.append(
            _stratified_cap(group[group["year_int"] == 2018], eval_cap, ["_topic"], seed)
        )
        test_parts.append(
            _stratified_cap(group[group["year_int"] == 2019], eval_cap, ["_topic"], seed)
        )

    splits = {
        "train": pd.concat(train_parts),
        "val": pd.concat(val_parts),
        "test": pd.concat(test_parts),
    }

    split_dir.mkdir(parents=True, exist_ok=True)
    for name, part_df in splits.items():
        out_df = (
            part_df.drop(columns=["year_int", "_topic"])
            .sample(frac=1, random_state=seed)
            .reset_index(drop=True)
        )
        out_path = split_dir / f"{name}.parquet"
        out_df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
        print(f"  Saved {name:<5} ({len(out_df):>7,} rows) -> {out_path}")


# --- Step 3: CMS Boilerplate Removal & NER De-lexicalization ---


def build_ner_pipeline():
    """Initialize Norwegian NB-BERT NER pipeline on CUDA/MPS if available."""
    device = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else -1)
    model_name = "NbAiLab/nb-bert-base-ner"
    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=512)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        dtype=torch.float16 if device != -1 else torch.float32,
    )
    ner_pipe = pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=device,
    )
    return tokenizer, ner_pipe


def _truncate_to_512_tokens(texts: list[str], tokenizer) -> list[str]:
    """Slice each string at the exact character boundary of its 510th subword token."""
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=512,
        return_offsets_mapping=True,
        add_special_tokens=True,
    )
    truncated = []
    for text, offsets in zip(texts, enc["offset_mapping"]):
        end_char = max((end for _, end in offsets if end > 0), default=0)
        truncated.append(text[:end_char])
    return truncated


def clean_masked_series(s: pd.Series) -> pd.Series:
    """Normalize nested brackets, trailing subword fragments, and adjacent duplicate tags."""
    s = s.str.replace(DOUBLE_BRACKET_RE, "[DATE]", regex=True)
    s = s.str.replace(TRAILING_FRAGMENT_RE, r"\1", regex=True)
    s = s.str.replace(ADJACENT_DUP_RE, r"\1", regex=True)
    return s


def anonymize_texts(texts: list[str], tokenizer, ner_pipe, batch_size: int = 128) -> list[str]:
    """Strip CMS widget lines, run NB-BERT NER first, then mask dates/outlets and clean tags."""
    # Strip standalone "Les også" / "Se også" widget lines before NER
    cleaned_inputs = [CMS_WIDGET_REGEX.sub("", t).strip() for t in texts]

    # Length-sort for efficient batching on GPU/MPS
    order = sorted(range(len(cleaned_inputs)), key=lambda idx: len(cleaned_inputs[idx]))
    sorted_texts = [cleaned_inputs[idx] for idx in order]

    sorted_results = []
    for i in tqdm(range(0, len(sorted_texts), batch_size), desc="NER masking"):
        batch = _truncate_to_512_tokens(sorted_texts[i : i + batch_size], tokenizer)
        outputs = ner_pipe(batch, batch_size=batch_size)

        for text, entities in zip(batch, outputs):
            chars = list(text)
            for ent in sorted(entities, key=lambda e: e["start"], reverse=True):
                tag = ENTITY_MAP.get(ent["entity_group"])
                if tag and ent["score"] >= 0.80:
                    chars[ent["start"] : ent["end"]] = list(tag)
            ner_masked = "".join(chars)

            # Mask explicit outlet names & dates AFTER NER so tags are never nested
            full_masked = DATE_REGEX.sub("[DATE]", OUTLET_REGEX.sub("[OUTLET]", ner_masked))
            sorted_results.append(full_masked)

    restored = [""] * len(texts)
    for orig_idx, masked_str in zip(order, sorted_results):
        restored[orig_idx] = masked_str

    return clean_masked_series(pd.Series(restored)).tolist()


def anonymize_splits(split_dir: Path, force: bool = False, chunk_size: int = 25_000) -> None:
    """Add 'text_masked' column to val, test, and train splits with chunked checkpointing."""
    print("\n[3/3] De-lexicalizing temporal splits...")
    tokenizer, ner_pipe = build_ner_pipeline()

    for split_name in ["val", "test", "train"]:
        path = split_dir / f"{split_name}.parquet"
        if not force and "text_masked" in pq.read_schema(path).names:
            print(f"  Skipping {split_name} (already has 'text_masked')")
            continue

        df_split = pd.read_parquet(path)
        print(f"  Anonymizing {split_name} ({len(df_split):,} rows)...")

        ckpt_path = split_dir / f".{split_name}_ckpt.parquet"
        done_rows = 0
        masked_all: list[str] = []

        if not force and ckpt_path.exists():
            ckpt_df = pd.read_parquet(ckpt_path)
            done_rows = len(ckpt_df)
            masked_all = ckpt_df["text_masked"].tolist()
            print(f"    Resuming from row {done_rows:,}...")

        texts = df_split["text"].fillna("").tolist()
        for start in range(done_rows, len(texts), chunk_size):
            end = min(start + chunk_size, len(texts))
            print(f"    Chunk {start:,} -> {end:,} / {len(texts):,}")
            masked_chunk = anonymize_texts(texts[start:end], tokenizer, ner_pipe)
            masked_all.extend(masked_chunk)
            pd.DataFrame({"text_masked": masked_all}).to_parquet(ckpt_path, index=False)

        df_split["text_masked"] = masked_all
        df_split.to_parquet(path, engine="pyarrow", compression="snappy", index=False)
        ckpt_path.unlink(missing_ok=True)
        print(f"  Finished {split_name} -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare NAK 10-outlet temporal dataset.")
    parser.add_argument("--force", action="store_true", help="Re-run all stages from scratch.")
    args = parser.parse_args()

    raw_path = settings.paths.classifier_dataset_parquet
    clean_path = settings.paths.processed / f"{raw_path.stem}_clean.parquet"
    split_dir = settings.paths.processed / "splits_temporal"

    if args.force or not clean_path.exists():
        clean_corpus(raw_path, clean_path)
    else:
        print(f"[1/3] Skipping clean_corpus (exists: {clean_path})")

    if args.force or not (split_dir / "train.parquet").exists():
        create_temporal_splits(clean_path, split_dir)
    else:
        print(f"[2/3] Skipping create_temporal_splits (exists: {split_dir})")

    anonymize_splits(split_dir, force=args.force)
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()