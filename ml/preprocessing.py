"""Shared preprocessing and unified DistilBERT tokenization for MailZen.

Used identically during offline training/evaluation and real-time inference so
there is zero training-serving skew, with zero dependency on training-only libraries.
"""

from __future__ import annotations

import math
import re
from typing import Any

MAX_CURR_TOKENS_WITH_CONTEXT = 300
MAX_PREV_TOKENS_WITH_CONTEXT = 209
MAX_CURR_TOKENS_SINGLE = 384
MAX_SEQ_LENGTH = 512

_REPLY_SPLIT_RE = re.compile(
    r"(?im)^(?:-+\s*(?:Original Message|Forwarded by|Forwarded Message)\s*-+|On .{5,120}?wrote:\s*$|From:\s+.+?\n(?:Sent|Date):)",
)


def _is_nan(val: Any) -> bool:
    return isinstance(val, float) and math.isnan(val)


def clean_email_text(text: Any, strip_quoted_replies: bool = False) -> str:
    """Normalize whitespace, quoted-printable artifacts, and optional reply quotes."""
    if text is None or _is_nan(text):
        return ""
    s = str(text)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("=20", " ").replace("=09", " ").replace("=\n", "")
    s = re.sub(r"=([0-9A-Fa-f]{2})", " ", s)
    if strip_quoted_replies:
        m = _REPLY_SPLIT_RE.search(s)
        if m and m.start() > 30:
            s = s[: m.start()]
        s = re.sub(r"^\s*>.*$", "", s, flags=re.MULTILINE)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def normalize_subject(subject: Any) -> str:
    """Normalize subject text while preserving Re:/Fwd: prefixes when present."""
    if subject is None or _is_nan(subject):
        return "(no subject)"
    s = re.sub(r"\s+", " ", str(subject)).strip()
    return s if s else "(no subject)"


def normalize_sender(sender: Any) -> str:
    """Normalize sender string safely."""
    if sender is None or _is_nan(sender):
        return "unknown"
    s = re.sub(r"\s+", " ", str(sender)).strip()
    return s if s else "unknown"


def format_email_record(sender: str, subject: str, body: str, timestamp: str = "") -> str:
    """Format an email into unified plain-text representation for DistilBERT."""
    parts = [f"Sender: {normalize_sender(sender)}"]
    if timestamp:
        parts.append(f"Date: {timestamp}")
    parts.append(f"Subject: {normalize_subject(subject)}")
    parts.append(f"Body: {clean_email_text(body)}")
    return "\n".join(parts)


def build_model_inputs(
    subject: str,
    body: str,
    sender: str = "",
    timestamp: str = "",
    previous_email_text: str | None = None,
    previous_sender: str = "",
    previous_subject: str = "",
    previous_timestamp: str = "",
) -> tuple[str, str | None]:
    """Build normalized (current_text, previous_text) pair for the single DistilBERT model."""
    curr_text = format_email_record(
        sender=normalize_sender(sender),
        subject=normalize_subject(subject),
        body=clean_email_text(body, strip_quoted_replies=False),
        timestamp=timestamp,
    )

    if not previous_email_text or not str(previous_email_text).strip():
        return curr_text, None

    prev_raw = str(previous_email_text).strip()
    if prev_raw.startswith("Sender:") and "\nSubject:" in prev_raw and "\nBody:" in prev_raw:
        prev_text = prev_raw
    else:
        prev_text = format_email_record(
            sender=normalize_sender(previous_sender) if previous_sender else "unknown",
            subject=normalize_subject(previous_subject) if previous_subject else "(prior message)",
            body=clean_email_text(prev_raw, strip_quoted_replies=True) or clean_email_text(prev_raw),
            timestamp=previous_timestamp,
        )
    return curr_text, prev_text


def encode_pair_for_distilbert(
    tokenizer: Any,
    current_text: str,
    previous_text: str | None = None,
) -> dict[str, list[int]]:
    """Tokenize (current_text, optional previous_text) cleanly within DistilBERT's 512-token limit.

    Guarantees that when previous_text is present, neither current_text nor previous_text
    can starve the other out of the 512-token window:
        [CLS] + current_ids[:300] + [SEP] + previous_ids[:209] + [SEP]
    """
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    if previous_text and previous_text.strip():
        curr_ids = tokenizer.encode(
            current_text,
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_CURR_TOKENS_WITH_CONTEXT,
        )
        prev_ids = tokenizer.encode(
            previous_text,
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_PREV_TOKENS_WITH_CONTEXT,
        )
        input_ids = [cls_id] + curr_ids + [sep_id] + prev_ids + [sep_id]
    else:
        curr_ids = tokenizer.encode(
            current_text,
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_CURR_TOKENS_SINGLE,
        )
        input_ids = [cls_id] + curr_ids + [sep_id]

    attention_mask = [1] * len(input_ids)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def extract_domain(sender_str: str) -> str:
    """Extract lowercase email domain from a sender string."""
    if not sender_str:
        return "unknown"
    m = re.search(r"[a-zA-Z0-9_.+-]+@([a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)", sender_str)
    if m:
        return m.group(1).lower()
    if "@" in sender_str:
        return sender_str.split("@")[-1].strip().lower()
    return "unknown"
