from pathlib import Path

import pandas as pd

from ml.threads import (
    clean_body_text,
    inspect_context_heuristics,
    load_sample_threads,
)


def test_clean_body_text() -> None:
    raw = "Here is the plan =20 for tomorrow.\n -----Original Message-----\n From: boss@corp.com\n Sent: yesterday\n Old notes"
    cleaned = clean_body_text(raw)
    assert "=20" not in cleaned
    assert "Original Message" not in cleaned
    assert "Here is the plan for tomorrow" in cleaned


def test_load_sample_threads(tmp_path: Path) -> None:
    sample_csv = tmp_path / "email_thread_details.csv"
    data = [
        {"thread_id": "101", "subject": "Review Request", "timestamp": "2026-01-01 10:00:00", "from": "alice@corp.com", "to": "bob@corp.com", "body": "Please review the attached notes."},
        {"thread_id": "101", "subject": "Re: Review Request", "timestamp": "2026-01-01 11:00:00", "from": "bob@corp.com", "to": "alice@corp.com", "body": "Looks good to me."},
        {"thread_id": "102", "subject": "One-off", "timestamp": "2026-01-01 12:00:00", "from": "charlie@corp.com", "to": "david@corp.com", "body": "Single message."},
    ]
    pd.DataFrame(data).to_csv(sample_csv, index=False)

    threads = load_sample_threads(sample_csv, min_turns=2)
    assert len(threads) == 1
    assert "101" in threads
    assert threads["101"].turn_count == 2


def test_inspect_context_heuristics_suspicious() -> None:
    prev = "Can we schedule a planning meeting next week to go over the roadmap?"
    curr = "Also, urgently transfer funds via wire transfer before 3pm today."
    res = inspect_context_heuristics(
        previous_text=prev,
        current_text=curr,
        previous_sender="alex@company.com",
        current_sender="finance@external-pay.com",
    )

    assert res["is_deterministic_rule_check"] is True
    assert res["sender_domain_changed"] is True
    assert res["introduced_financial_request"] is True
    assert res["urgency_in_reply"] is True
    assert len(res["structural_cues"]) >= 2


def test_inspect_context_heuristics_safe_continuation() -> None:
    prev = "Can we schedule a planning meeting next week?"
    curr = "Please find a time that works for everyone for the planning session."
    res = inspect_context_heuristics(
        previous_text=prev,
        current_text=curr,
        previous_sender="alex@company.com",
        current_sender="sarah@company.com",
    )

    assert res["sender_domain_changed"] is False
    assert res["introduced_financial_request"] is False
    assert res["introduced_credential_request"] is False
