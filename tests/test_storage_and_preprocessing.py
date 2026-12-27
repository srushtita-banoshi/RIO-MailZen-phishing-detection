from pathlib import Path

from ml.preprocessing import build_model_inputs, encode_pair_for_distilbert
from ml.storage import EmailRecordStore


def test_build_model_inputs_single_and_paired() -> None:
    curr_only, prev_none = build_model_inputs(
        subject="Weekly Update",
        body="Here is the weekly status report.",
        sender="alice@corp.com",
    )
    assert "Sender: alice@corp.com" in curr_only
    assert "Subject: Weekly Update" in curr_only
    assert prev_none is None

    curr_p, prev_p = build_model_inputs(
        subject="Re: Weekly Update",
        body="Please confirm receipt.",
        sender="bob@corp.com",
        previous_email_text="Here is the weekly status report.",
        previous_sender="alice@corp.com",
    )
    assert prev_p is not None
    assert "Sender: alice@corp.com" in prev_p
    assert "Re: Weekly Update" in curr_p


def test_encode_pair_truncates_safely() -> None:
    class DummyTok:
        cls_token_id = 101
        sep_token_id = 102

        def encode(self, text: str, add_special_tokens: bool = False, truncation: bool = True, max_length: int = 512) -> list[int]:
            ids = list(range(1000, 1000 + len(text.split())))
            return ids[:max_length] if truncation else ids

    tok = DummyTok()
    long_curr = " ".join(["curr"] * 450)
    long_prev = " ".join(["prev"] * 450)
    enc = encode_pair_for_distilbert(tok, long_curr, long_prev)
    assert len(enc["input_ids"]) == 512
    assert enc["input_ids"][0] == 101
    assert enc["input_ids"][301] == 102
    assert enc["input_ids"][-1] == 102


def test_email_record_store_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "records.db"
    store = EmailRecordStore(db)
    res = {
        "verdict": "Legitimate",
        "confidence": 0.96,
        "probabilities": {"legitimate": 0.96, "phishing": 0.04},
        "latency_ms": 12.3,
        "context_indicators": [],
    }
    row_id = store.log_analysis(
        sender="alice@company.com",
        subject="Q4 Planning",
        body="Let us meet Tuesday at 10am.",
        result=res,
    )
    assert row_id == 1

    matched = store.get_latest_by_thread_key("Re: Q4 Planning")
    assert matched is not None
    assert matched["sender"] == "alice@company.com"
    assert matched["verdict"] == "Legitimate"
