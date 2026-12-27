"""Multi-turn conversation thread loading and deterministic context-change inspection.

Note: This module does NOT run a separate AI/ML intent or intent-shift classifier.
All classification is performed solely by the single unified DistilBERT model in
`ml/engine.py`. Functions here load thread corpora and compute transparent,
rule-based structural comparisons for human-readable explanation only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from ml.preprocessing import extract_domain

ROOT = Path(__file__).resolve().parent.parent

_URGENCY_RE = re.compile(
    r"\b(urgent|urgently|immediately|asap|within 24 hours|within 48 hours|action required|before 3\s*pm|deadline|expire)\b",
    re.IGNORECASE,
)
_FINANCIAL_RE = re.compile(
    r"\b(wire\s+transfer|transfer\s+funds|bank\s+account|routing\s+number|beneficiary|invoice\s+payment|disbursement|gift\s+card)\b",
    re.IGNORECASE,
)
_CREDENTIAL_RE = re.compile(
    r"\b(password|credentials|verify\s+your\s+account|sign\s+in|login|otp|passcode|authenticate|suspended)\b",
    re.IGNORECASE,
)
_SECRECY_RE = re.compile(
    r"\b(strictly\s+between\s+us|keep\s+this\s+between\s+us|discreetly|do\s+not\s+call|confidential\s+disbursement)\b",
    re.IGNORECASE,
)
_BENIGN_COLLAB_RE = re.compile(
    r"\b(meeting|agenda|schedule|sync|notes|feedback|roadmap|review|lunch|slides|calendar)\b",
    re.IGNORECASE,
)


@dataclass
class ConversationMessage:
    turn_index: int
    thread_id: int | str
    timestamp: str
    sender: str
    recipient: str
    subject: str
    body: str
    cleaned_body: str


@dataclass
class ConversationThread:
    thread_id: int | str
    subject: str
    messages: list[ConversationMessage] = field(default_factory=list)

    @property
    def turn_count(self) -> int:
        return len(self.messages)


def clean_body_text(raw_text: str) -> str:
    """Clean quoted-printable artifacts and reply block quotes from raw email body."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ""
    text = raw_text.replace("=20", " ").replace("=09", " ").replace("=\n", "")
    text = re.sub(r"=([0-9A-Fa-f]{2})", " ", text)
    text = re.sub(
        r"-+\s*(?:Original Message|Forwarded by|Forwarded Message)\s*-+[\s\S]*?(?:Subject:|Date:|To:|From:)[^\n]*\n",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^\s*>.*$", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()


def calculate_text_similarity(text1: str, text2: str) -> float:
    """Calculate lexical TF-IDF cosine similarity between two consecutive turns."""
    if not text1.strip() or not text2.strip():
        return 0.0
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    try:
        tfidf = vec.fit_transform([text1, text2])
        sim = (tfidf[0] @ tfidf[1].T).toarray()[0, 0]
        return float(np.clip(sim, 0.0, 1.0))
    except Exception:
        return 0.0


def load_sample_threads(
    csv_path: Path | str | None = None,
    max_threads: int = 30,
    min_turns: int = 2,
    max_rows: int = 10000,
) -> dict[str, ConversationThread]:
    """Load real multi-turn conversation threads from email_thread_details.csv."""
    path = Path(csv_path) if csv_path else (ROOT / "data/raw/email_thread_details.csv")
    if not path.exists():
        return {}

    chunks = pd.read_csv(
        path,
        nrows=max_rows,
        usecols=["thread_id", "subject", "timestamp", "from", "to", "body"],
        dtype={"thread_id": str, "subject": str, "timestamp": str, "from": str, "to": str, "body": str},
    )

    chunks["timestamp"] = pd.to_datetime(chunks["timestamp"], errors="coerce")
    chunks = chunks.sort_values(by=["thread_id", "timestamp"]).reset_index(drop=True)

    threads: dict[str, ConversationThread] = {}
    for thread_id, group in chunks.groupby("thread_id", sort=False):
        if len(group) < min_turns:
            continue
        first_subject = str(group["subject"].dropna().iloc[0]) if not group["subject"].dropna().empty else "No Subject"
        conv = ConversationThread(thread_id=str(thread_id), subject=first_subject)

        for turn_idx, (_, row) in enumerate(group.iterrows()):
            raw_b = str(row["body"]) if pd.notna(row["body"]) else ""
            cleaned_b = clean_body_text(raw_b) or raw_b[:200]
            msg = ConversationMessage(
                turn_index=turn_idx,
                thread_id=str(thread_id),
                timestamp=str(row["timestamp"]) if pd.notna(row["timestamp"]) else "",
                sender=str(row["from"]) if pd.notna(row["from"]) else "Unknown",
                recipient=str(row["to"]) if pd.notna(row["to"]) else "Unknown",
                subject=str(row["subject"]) if pd.notna(row["subject"]) else "",
                body=raw_b,
                cleaned_body=cleaned_b,
            )
            conv.messages.append(msg)

        threads[str(thread_id)] = conv
        if len(threads) >= max_threads:
            break

    return threads


def inspect_context_heuristics(
    previous_text: str,
    current_text: str,
    previous_sender: str = "",
    current_sender: str = "",
) -> dict[str, Any]:
    """Perform deterministic, rule-based comparison between previous and current turns.

    Returns structural observations solely for human-readable explanation; never used as
    an independent AI prediction.
    """
    prev = previous_text or ""
    curr = current_text or ""
    similarity = calculate_text_similarity(prev, curr)

    prev_has_collab = bool(_BENIGN_COLLAB_RE.search(prev))
    prev_has_sensitive = bool(_FINANCIAL_RE.search(prev) or _CREDENTIAL_RE.search(prev))
    curr_has_financial = bool(_FINANCIAL_RE.search(curr))
    curr_has_credential = bool(_CREDENTIAL_RE.search(curr))
    curr_has_urgency = bool(_URGENCY_RE.search(curr))
    curr_has_secrecy = bool(_SECRECY_RE.search(curr))

    prev_domain = extract_domain(previous_sender)
    curr_domain = extract_domain(current_sender)
    domain_changed = (
        prev_domain != "unknown"
        and curr_domain != "unknown"
        and prev_domain != curr_domain
    )

    cues: list[str] = []
    if domain_changed:
        cues.append(f"Sender domain shifted from '{prev_domain}' to '{curr_domain}' mid-thread.")
    if (not prev_has_sensitive) and (curr_has_financial or curr_has_credential):
        req_type = "financial/payment action" if curr_has_financial else "credential/account verification"
        if prev_has_collab:
            cues.append(f"Topic shifted from routine collaboration in the prior turn to {req_type}.")
        else:
            cues.append(f"Current message introduces a sensitive {req_type} not present in the prior turn.")
    if curr_has_urgency:
        cues.append("Urgency or short-deadline pressure detected in the reply.")
    if curr_has_secrecy:
        cues.append("Secrecy/isolation phrasing detected (common in Business Email Compromise).")
    if similarity < 0.08 and prev.strip() and curr.strip():
        cues.append(f"Low lexical continuity with prior message ({similarity:.1%} overlap).")

    return {
        "is_deterministic_rule_check": True,
        "continuity_similarity": round(similarity, 3),
        "sender_domain_changed": domain_changed,
        "previous_domain": prev_domain,
        "current_domain": curr_domain,
        "introduced_financial_request": curr_has_financial and not bool(_FINANCIAL_RE.search(prev)),
        "introduced_credential_request": curr_has_credential and not bool(_CREDENTIAL_RE.search(prev)),
        "urgency_in_reply": curr_has_urgency,
        "secrecy_framing": curr_has_secrecy,
        "structural_cues": cues,
    }
