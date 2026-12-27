"""Automated Hugging Face dataset discovery, acquisition, cleaning, and split pipeline for MailZen.

Constructs a leakage-free, unified training/validation/test corpus combining:
1. Real single-email phishing & legitimate corpora (kudzaiprichard/aura-phishing-email-corpus, CC-BY-4.0)
2. Modern template-disjoint phishing & BEC corpora (DaveyD347/synthetic-phishing-emails, Apache-2.0)
3. Modern spear-phishing vs benign transactional emails (Tamarillo/agent-phishing-scam-2026, Apache-2.0)
4. Real multi-turn Enron conversation threads (sidhq/email-thread-summary)
5. Modern multi-turn persona email conversations (argilla/FinePersonas-Synthetic-Email-Conversations, Llama 3.1)

Note on contextual phishing pairs:
No public Hugging Face dataset currently provides naturally captured, labelled
thread-hijacked phishing conversations. Accordingly, positive conversation-context
examples (`constructed_hijack_pair`) are explicitly constructed within each split by
pairing held-split benign previous turns with held-split BEC/phishing current emails,
and are tracked transparently via `context_type` for separate evaluation and honest
gap reporting.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from sklearn.model_selection import StratifiedShuffleSplit

from ml.preprocessing import (
    clean_email_text,
    format_email_record,
    normalize_sender,
    normalize_subject,
)

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

DATASET_PROVENANCE: list[dict[str, str]] = [
    {
        "dataset_id": "kudzaiprichard/aura-phishing-email-corpus",
        "license": "CC-BY-4.0",
        "provenance": "Zenodo 8339691 mirror (CEAS_08, Nazario_5, Nigerian_5, SpamAssasin)",
        "role": "Real-world historical phishing/spam and legitimate single emails",
    },
    {
        "dataset_id": "DaveyD347/synthetic-phishing-emails",
        "license": "Apache-2.0",
        "provenance": "Template-disjoint synthetic phishing & BEC + 40 hand-written challenge emails",
        "role": "Modern BEC, credential harvest, and workplace single emails + challenge benchmark",
    },
    {
        "dataset_id": "Tamarillo/agent-phishing-scam-2026",
        "license": "Apache-2.0",
        "provenance": "English email subset of multi-modal spear-phishing/scam benchmark",
        "role": "Modern corporate spear-phishing vs benign IT/transactional notifications",
    },
    {
        "dataset_id": "sidhq/email-thread-summary",
        "license": "Unspecified on HF card (Enron public corpus derivative)",
        "provenance": "Enron corporate email threads (3,750 train / 417 test multi-turn threads)",
        "role": "Real multi-turn corporate conversation pairs (legitimate continuations & topic changes)",
    },
    {
        "dataset_id": "argilla/FinePersonas-Synthetic-Email-Conversations",
        "license": "Llama 3.1 Community License",
        "provenance": "Hermes-3-Llama-3.1-70B generated multi-turn persona email threads",
        "role": "Modern multi-turn conversational context pairs (legitimate continuations)",
    },
]

def compute_text_hash(subject: str, body: str) -> str:
    """Compute canonical SHA-256 hash for cross-source deduplication and leakage checks."""
    norm = re.sub(r"\s+", " ", f"{subject} {body}".lower()).strip()
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def _parse_raw_header_text(raw: str) -> tuple[str, str, str]:
    """Extract sender, subject, body from raw header-prefixed emails (e.g. Tamarillo)."""
    sender = "unknown"
    subject = "(no subject)"
    lines = raw.splitlines()
    body_start = 0
    for idx, line in enumerate(lines[:8]):
        low = line.lower()
        if low.startswith("from:"):
            sender = line.split(":", 1)[1].strip()
            body_start = idx + 1
        elif low.startswith("subject:"):
            subject = line.split(":", 1)[1].strip()
            body_start = idx + 1
        elif line.strip() == "" and idx > 0:
            body_start = idx + 1
            break
    body = "\n".join(lines[body_start:]).strip() or raw.strip()
    return sender, subject, body


def load_aura_single_emails(max_per_source: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Download and clean real-world emails from kudzaiprichard/aura-phishing-email-corpus."""
    files = ["CEAS_08.csv", "Nazario_5.csv", "Nigerian_5.csv", "SpamAssasin.csv"]
    frames: list[pd.DataFrame] = []
    for fname in files:
        fp = hf_hub_download("kudzaiprichard/aura-phishing-email-corpus", fname, repo_type="dataset")
        df = pd.read_csv(fp, low_memory=False)
        df = df.dropna(subset=["body", "label"]).copy()
        df["label"] = pd.to_numeric(df["label"], errors="coerce")
        df = df[df["label"].isin([0, 1])].copy()
        df["label"] = df["label"].astype(int)

        # Balanced stratified sample per source so CEAS_08 does not overwhelm smaller real corpora
        if len(df) > max_per_source:
            half = max_per_source // 2
            pos = df[df["label"] == 1]
            neg = df[df["label"] == 0]
            pos_s = pos.sample(n=min(len(pos), half), random_state=seed)
            neg_s = neg.sample(n=min(len(neg), max_per_source - len(pos_s)), random_state=seed)
            df = pd.concat([pos_s, neg_s], ignore_index=True)

        source_tag = f"aura_{fname.replace('.csv', '').lower()}"
        out = pd.DataFrame({
            "sender": df["sender"].map(normalize_sender),
            "subject": df["subject"].map(normalize_subject),
            "body": df["body"].map(lambda x: clean_email_text(x, strip_quoted_replies=False)),
            "timestamp": df["date"].fillna("").astype(str),
            "label": df["label"],
            "source": source_tag,
            "family": "real_email",
            "split_hint": "auto",
            "thread_id": "",
        })
        frames.append(out)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined["body"].str.len() >= 25].reset_index(drop=True)
    return combined


def load_davey_emails() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download DaveyD347/synthetic-phishing-emails (preserving template-disjoint splits + challenge)."""
    ds = load_dataset("DaveyD347/synthetic-phishing-emails")
    split_frames: list[pd.DataFrame] = []
    for sp_name, hint in [("train", "train"), ("validation", "validation"), ("test", "test")]:
        df = ds[sp_name].to_pandas()
        out = pd.DataFrame({
            "sender": df["sender"].map(normalize_sender),
            "subject": df["subject"].map(normalize_subject),
            "body": df["body"].map(lambda x: clean_email_text(x, strip_quoted_replies=False)),
            "timestamp": "",
            "label": df["label"].astype(int),
            "source": "daveyd347_synthetic",
            "family": df["family"].fillna("unknown").astype(str),
            "split_hint": hint,
            "thread_id": "",
        })
        split_frames.append(out)
    main_df = pd.concat(split_frames, ignore_index=True)

    ch = load_dataset("DaveyD347/synthetic-phishing-emails", "challenge")["test"].to_pandas()
    ch_records = []
    for _, row in ch.iterrows():
        s, subj, body = _parse_raw_header_text(str(row["text"]))
        ch_records.append({
            "sender": normalize_sender(s),
            "subject": normalize_subject(subj),
            "body": clean_email_text(body),
            "timestamp": "",
            "label": int(row["label"]),
            "source": "daveyd347_challenge",
            "family": str(row.get("family", "challenge")),
            "split_hint": "challenge",
            "thread_id": "",
            "prev_sender": "",
            "prev_subject": "",
            "prev_body": "",
            "prev_timestamp": "",
            "context_type": "single_email",
        })
    challenge_df = pd.DataFrame(ch_records)
    return main_df, challenge_df


def load_tamarillo_emails() -> pd.DataFrame:
    """Download English email records from Tamarillo/agent-phishing-scam-2026."""
    ds = load_dataset("Tamarillo/agent-phishing-scam-2026")
    records = []
    for sp_name, hint in [("train", "train"), ("validation", "validation")]:
        df = ds[sp_name].to_pandas()
        sub = df[(df["language"] == "en") & (df["modality"] == "email")]
        for _, row in sub.iterrows():
            s, subj, body = _parse_raw_header_text(str(row["text"]))
            records.append({
                "sender": normalize_sender(s),
                "subject": normalize_subject(subj),
                "body": clean_email_text(body),
                "timestamp": "",
                "label": int(row["label"]),
                "source": "tamarillo_en_email",
                "family": str(row.get("stratum", "email")),
                "split_hint": hint,
                "thread_id": "",
            })
    return pd.DataFrame(records)


def load_thread_conversations(max_argilla_threads: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Extract consecutive multi-turn (previous, current) pairs from sidhq + argilla threads."""
    rng = random.Random(seed)
    pair_rows: list[dict[str, Any]] = []

    # 1. Real Enron threads (sidhq/email-thread-summary)
    ds_s = load_dataset("sidhq/email-thread-summary")
    for sp_name, hint in [("train", "train"), ("test", "test")]:
        for t_idx, ex in enumerate(ds_s[sp_name]):
            th = ex["thread"]
            subj = normalize_subject(th.get("subject"))
            msgs = th.get("messages") or []
            if len(msgs) < 2:
                continue
            tid = f"sidhq_{sp_name}_{t_idx}"
            # Keep up to 2 consecutive transitions per thread so no single long thread dominates
            indices = list(range(1, len(msgs)))
            if len(indices) > 2:
                indices = rng.sample(indices, 2)
            for idx in sorted(indices):
                prev_m = msgs[idx - 1]
                curr_m = msgs[idx]
                prev_body = clean_email_text(prev_m.get("body"), strip_quoted_replies=True)
                curr_body = clean_email_text(curr_m.get("body"), strip_quoted_replies=True)
                if len(prev_body) < 25 or len(curr_body) < 25:
                    continue
                pair_rows.append({
                    "sender": normalize_sender(curr_m.get("from")),
                    "subject": subj if subj.lower().startswith(("re:", "fw:", "fwd:")) else f"Re: {subj}",
                    "body": curr_body,
                    "timestamp": str(curr_m.get("timestamp") or ""),
                    "prev_sender": normalize_sender(prev_m.get("from")),
                    "prev_subject": subj,
                    "prev_body": prev_body,
                    "prev_timestamp": str(prev_m.get("timestamp") or ""),
                    "label": 0,
                    "source": "sidhq_enron_threads",
                    "family": "benign_thread_continuation",
                    "split_hint": hint,
                    "thread_id": tid,
                    "context_type": "real_thread_continuation",
                })

    # 2. Modern multi-turn threads (argilla/FinePersonas-Synthetic-Email-Conversations)
    ds_a = load_dataset("argilla/FinePersonas-Synthetic-Email-Conversations", split="train", streaming=True)
    argilla_count = 0
    for a_idx, row in enumerate(ds_a):
        if argilla_count >= max_argilla_threads:
            break
        fe = row.get("formatted_emails") or []
        if len(fe) < 2:
            continue
        argilla_count += 1
        tid = f"argilla_{a_idx}"
        # Deterministic thread-level split (80/10/10)
        mod = argilla_count % 10
        hint = "test" if mod == 0 else ("validation" if mod == 1 else "train")
        idx = rng.randint(1, len(fe) - 1)
        prev_m = fe[idx - 1]
        curr_m = fe[idx]
        prev_body = clean_email_text(prev_m.get("body"), strip_quoted_replies=True)
        curr_body = clean_email_text(curr_m.get("body"), strip_quoted_replies=True)
        if len(prev_body) < 25 or len(curr_body) < 25:
            continue
        pair_rows.append({
            "sender": normalize_sender(curr_m.get("from")),
            "subject": normalize_subject(curr_m.get("subject")),
            "body": curr_body,
            "timestamp": "",
            "prev_sender": normalize_sender(prev_m.get("from")),
            "prev_subject": normalize_subject(prev_m.get("subject")),
            "prev_body": prev_body,
            "prev_timestamp": "",
            "label": 0,
            "source": "argilla_email_conversations",
            "family": "benign_thread_continuation",
            "split_hint": hint,
            "thread_id": tid,
            "context_type": "modern_thread_continuation",
        })

    return pd.DataFrame(pair_rows)


def _split_single_emails(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deduplicate single emails and create leakage-free stratified train/val/test splits."""
    df = df.copy()
    df["text_hash"] = [compute_text_hash(s, b) for s, b in zip(df["subject"], df["body"])]
    df = df.drop_duplicates(subset=["text_hash"]).reset_index(drop=True)

    # Preserve pre-defined template-disjoint / validation splits first
    fixed_train = df[df["split_hint"] == "train"].copy()
    fixed_val = df[df["split_hint"] == "validation"].copy()
    fixed_test = df[df["split_hint"] == "test"].copy()
    auto_df = df[df["split_hint"] == "auto"].copy().reset_index(drop=True)

    # Stratified split on auto_df (80% train / 10% val / 10% test) by (source, label)
    strata = auto_df["source"].astype(str) + "_" + auto_df["label"].astype(str)
    # Fallback to label if any stratum has < 5 rows
    vc = strata.value_counts()
    valid_strata = strata.where(strata.isin(vc[vc >= 5].index), auto_df["label"].astype(str))

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tr_idx, tmp_idx = next(sss1.split(auto_df, valid_strata))
    auto_train = auto_df.iloc[tr_idx].copy()
    auto_tmp = auto_df.iloc[tmp_idx].copy().reset_index(drop=True)
    tmp_strata = valid_strata.iloc[tmp_idx].reset_index(drop=True)
    vc2 = tmp_strata.value_counts()
    tmp_strata = tmp_strata.where(tmp_strata.isin(vc2[vc2 >= 2].index), auto_tmp["label"].astype(str))

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va_idx, te_idx = next(sss2.split(auto_tmp, tmp_strata))
    auto_val = auto_tmp.iloc[va_idx].copy()
    auto_test = auto_tmp.iloc[te_idx].copy()

    train_df = pd.concat([fixed_train, auto_train], ignore_index=True)
    val_df = pd.concat([fixed_val, auto_val], ignore_index=True)
    test_df = pd.concat([fixed_test, auto_test], ignore_index=True)

    # Strict cross-split deduplication guard
    train_hashes = set(train_df["text_hash"])
    val_df = val_df[~val_df["text_hash"].isin(train_hashes)].copy()
    train_val_hashes = train_hashes | set(val_df["text_hash"])
    test_df = test_df[~test_df["text_hash"].isin(train_val_hashes)].copy()

    for d in (train_df, val_df, test_df):
        d["prev_sender"] = ""
        d["prev_subject"] = ""
        d["prev_body"] = ""
        d["prev_timestamp"] = ""
        d["context_type"] = "single_email"

    return train_df, val_df, test_df


def _split_threads_without_leakage(thread_df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split thread pairs strictly by thread_id so no conversation appears in multiple splits."""
    thread_df = thread_df.copy()
    thread_df["text_hash"] = [compute_text_hash(s, b) for s, b in zip(thread_df["subject"], thread_df["body"])]
    thread_df = thread_df.drop_duplicates(subset=["text_hash"]).reset_index(drop=True)

    # sidhq train -> split 88% train / 12% validation by thread_id; sidhq test -> test
    sidhq_train_all = thread_df[(thread_df["source"] == "sidhq_enron_threads") & (thread_df["split_hint"] == "train")]
    sidhq_tids = sorted(sidhq_train_all["thread_id"].unique())
    rng = random.Random(seed)
    rng.shuffle(sidhq_tids)
    n_val = max(1, int(0.12 * len(sidhq_tids)))
    val_tids = set(sidhq_tids[:n_val])

    s_val = sidhq_train_all[sidhq_train_all["thread_id"].isin(val_tids)].copy()
    s_train = sidhq_train_all[~sidhq_train_all["thread_id"].isin(val_tids)].copy()
    s_test = thread_df[(thread_df["source"] == "sidhq_enron_threads") & (thread_df["split_hint"] == "test")].copy()

    a_train = thread_df[(thread_df["source"] == "argilla_email_conversations") & (thread_df["split_hint"] == "train")].copy()
    a_val = thread_df[(thread_df["source"] == "argilla_email_conversations") & (thread_df["split_hint"] == "validation")].copy()
    a_test = thread_df[(thread_df["source"] == "argilla_email_conversations") & (thread_df["split_hint"] == "test")].copy()

    return (
        pd.concat([s_train, a_train], ignore_index=True),
        pd.concat([s_val, a_val], ignore_index=True),
        pd.concat([s_test, a_test], ignore_index=True),
    )


def _construct_hijack_pairs(
    benign_threads_split: pd.DataFrame,
    single_split: pd.DataFrame,
    target_count: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Construct split-isolated positive conversation pairs (benign prev -> BEC/phishing curr).

    Strictly draws both `prev` turns and `curr` phishing emails from the SAME split
    (train/val/test) to prevent any cross-split leakage, prioritizing modern BEC and
    credential-harvesting messages and preserving reply-subject continuity where absent.
    """
    if benign_threads_split.empty or target_count <= 0:
        return pd.DataFrame()

    phish = single_split[single_split["label"] == 1].copy()
    if phish.empty:
        return pd.DataFrame()

    # Prioritize BEC / credential_harvest / modern phishing for realistic hijacks
    bec_phish = phish[phish["family"].isin(["bec", "credential_harvest", "email_spear_phish", "malware"])]
    other_phish = phish[~phish.index.isin(bec_phish.index)]
    ordered_phish = pd.concat([
        bec_phish.sample(frac=1.0, random_state=seed),
        other_phish.sample(frac=1.0, random_state=seed),
    ], ignore_index=True)

    prev_pool = benign_threads_split.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = min(target_count, len(ordered_phish), len(prev_pool))
    rows = []
    for i in range(n):
        p_row = prev_pool.iloc[i]
        c_row = ordered_phish.iloc[i]
        curr_subj = str(c_row["subject"])
        if not curr_subj.lower().startswith(("re:", "fw:", "fwd:")) and i % 2 == 0:
            base_prev_subj = re.sub(r"(?i)^(?:re|fwd?):\s*", "", str(p_row["prev_subject"])).strip()
            curr_subj = f"Re: {base_prev_subj}" if base_prev_subj else curr_subj
        rows.append({
            "sender": c_row["sender"],
            "subject": curr_subj,
            "body": c_row["body"],
            "timestamp": c_row["timestamp"],
            "prev_sender": p_row["prev_sender"],
            "prev_subject": p_row["prev_subject"],
            "prev_body": p_row["prev_body"],
            "prev_timestamp": p_row["prev_timestamp"],
            "label": 1,
            "source": f"{c_row['source']}+thread_hijack",
            "family": f"hijack_{c_row['family']}",
            "split_hint": p_row["split_hint"],
            "thread_id": f"hijack_{p_row['thread_id']}_{i}",
            "context_type": "constructed_hijack_pair",
            "text_hash": c_row["text_hash"],
        })
    return pd.DataFrame(rows)


def build_and_save_datasets(output_dir: Path | str | None = None, seed: int = 42) -> dict[str, Any]:
    """Run full Hugging Face acquisition, cleaning, deduplication, splitting, and manifest export."""
    out_dir = Path(output_dir) if output_dir else PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/5 Downloading real-world emails (aura-phishing-email-corpus)...")
    aura_df = load_aura_single_emails(max_per_source=5000, seed=seed)
    print(f"    Loaded {len(aura_df)} real emails.")

    print("2/5 Downloading modern phishing/BEC & challenge emails (DaveyD347)...")
    davey_df, challenge_df = load_davey_emails()
    print(f"    Loaded {len(davey_df)} main + {len(challenge_df)} challenge emails.")

    print("3/5 Downloading spear-phishing emails (Tamarillo EN)...")
    tamarillo_df = load_tamarillo_emails()
    print(f"    Loaded {len(tamarillo_df)} Tamarillo EN emails.")

    print("4/5 Downloading multi-turn conversation threads (sidhq + argilla)...")
    thread_df = load_thread_conversations(max_argilla_threads=4000, seed=seed)
    print(f"    Extracted {len(thread_df)} genuine conversation turn pairs.")

    raw_single = pd.concat([aura_df, davey_df, tamarillo_df], ignore_index=True)
    raw_single_count = len(raw_single)

    s_train, s_val, s_test = _split_single_emails(raw_single, seed=seed)
    t_train, t_val, t_test = _split_threads_without_leakage(thread_df, seed=seed)

    # Remove any thread current message whose hash appears in single emails
    single_hashes = set(s_train["text_hash"]) | set(s_val["text_hash"]) | set(s_test["text_hash"])
    t_train = t_train[~t_train["text_hash"].isin(single_hashes)].copy()
    t_val = t_val[~t_val["text_hash"].isin(single_hashes)].copy()
    t_test = t_test[~t_test["text_hash"].isin(single_hashes)].copy()

    # Construct split-isolated positive hijack pairs balanced against benign thread pairs
    h_train = _construct_hijack_pairs(t_train, s_train, target_count=len(t_train), seed=seed)
    h_val = _construct_hijack_pairs(t_val, s_val, target_count=len(t_val), seed=seed + 1)
    h_test = _construct_hijack_pairs(t_test, s_test, target_count=len(t_test), seed=seed + 2)

    # Assemble final splits
    train_full = pd.concat([s_train, t_train, h_train], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_full = pd.concat([s_val, t_val, h_val], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_full = pd.concat([s_test, t_test, h_test], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    challenge_df["text_hash"] = [compute_text_hash(s, b) for s, b in zip(challenge_df["subject"], challenge_df["body"])]

    # Add unified formatted text fields for model ingestion
    for df in (train_full, val_full, test_full, challenge_df):
        df["current_text"] = [
            format_email_record(s, subj, b, ts)
            for s, subj, b, ts in zip(df["sender"], df["subject"], df["body"], df["timestamp"])
        ]
        df["previous_text"] = [
            format_email_record(ps, psubj, pb, pts) if str(pb).strip() else ""
            for ps, psubj, pb, pts in zip(df["prev_sender"], df["prev_subject"], df["prev_body"], df["prev_timestamp"])
        ]
        df["has_context"] = df["previous_text"].str.len() > 0

    # Leakage verification assertions
    single_tr_h = set(s_train["text_hash"])
    single_va_h = set(s_val["text_hash"])
    single_te_h = set(s_test["text_hash"])
    assert len(single_tr_h & single_va_h) == 0, "Leakage detected between single train and val!"
    assert len(single_tr_h & single_te_h) == 0, "Leakage detected between single train and test!"
    assert len(single_va_h & single_te_h) == 0, "Leakage detected between single val and test!"

    tr_tids = set(t_train["thread_id"])
    va_tids = set(t_val["thread_id"])
    te_tids = set(t_test["thread_id"])
    assert len(tr_tids & va_tids) == 0, "Thread leakage between train and val!"
    assert len(tr_tids & te_tids) == 0, "Thread leakage between train and test!"
    assert len(va_tids & te_tids) == 0, "Thread leakage between val and test!"

    print("5/5 Writing processed parquet splits & dataset manifest...")
    train_full.to_parquet(out_dir / "train.parquet", index=False)
    val_full.to_parquet(out_dir / "validation.parquet", index=False)
    test_full.to_parquet(out_dir / "test.parquet", index=False)
    challenge_df.to_parquet(out_dir / "challenge_test.parquet", index=False)

    def _split_stats(d: pd.DataFrame) -> dict[str, Any]:
        return {
            "total": int(len(d)),
            "legitimate": int((d["label"] == 0).sum()),
            "phishing": int((d["label"] == 1).sum()),
            "single_email_count": int((~d["has_context"]).sum()),
            "conversation_context_count": int(d["has_context"].sum()),
            "by_context_type": {str(k): int(v) for k, v in d["context_type"].value_counts().items()},
            "by_source": {str(k): int(v) for k, v in d["source"].value_counts().items()},
        }

    manifest = {
        "provenance": DATASET_PROVENANCE,
        "raw_single_emails_before_dedup": int(raw_single_count),
        "deduplicated_single_emails": int(len(s_train) + len(s_val) + len(s_test)),
        "genuine_thread_pairs_extracted": int(len(t_train) + len(t_val) + len(t_test)),
        "leakage_checks": {
            "single_train_val_hash_overlap": len(single_tr_h & single_va_h),
            "single_train_test_hash_overlap": len(single_tr_h & single_te_h),
            "single_val_test_hash_overlap": len(single_va_h & single_te_h),
            "thread_train_val_id_overlap": len(tr_tids & va_tids),
            "thread_train_test_id_overlap": len(tr_tids & te_tids),
            "thread_val_test_id_overlap": len(va_tids & te_tids),
        },
        "splits": {
            "train": _split_stats(train_full),
            "validation": _split_stats(val_full),
            "test": _split_stats(test_full),
            "challenge_test": _split_stats(challenge_df),
        },
        "known_data_gap": (
            "No publicly available Hugging Face dataset contains naturally captured, labelled "
            "multi-turn thread-hijacked phishing emails. While legitimate multi-turn conversations "
            "(sidhq/email-thread-summary, argilla/FinePersonas-Synthetic-Email-Conversations) and "
            "real/synthetic single-turn phishing & BEC emails are authentic to their source datasets, "
            "positive contextual-shift examples (`constructed_hijack_pair`) were constructed by "
            "pairing held-split benign prior turns with held-split BEC/phishing current emails."
        ),
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Dataset pipeline completed successfully.")
    return manifest


if __name__ == "__main__":
    build_and_save_datasets()
