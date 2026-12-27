"""Comprehensive evaluation, baseline comparison, and latency benchmark for unified MailZen."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.engine import MailZenEngine
from ml.threads import load_sample_threads

ROOT = Path(__file__).resolve().parent.parent


def benchmark_engine(sample_size: int = 80, thread_csv: Path | str | None = None) -> dict[str, Any]:
    """Run latency benchmarks (with/without context, with/without saliency) and thread checks."""
    engine = MailZenEngine()
    engine.load()

    # Warmup pass
    engine.analyze(
        subject="Warmup check",
        body="Please review the attached meeting agenda for tomorrow.",
        sender="colleague@company.com",
        compute_saliency=False,
    )

    test_cases = [
        {
            "subject": "Critical: Unlock Your Profile Immediately",
            "body": "Your account access will be terminated within 24 hours. Sign in to http://auth-portal.com to verify credentials.",
            "sender": "Security Desk <alert@auth-portal.com>",
            "previous_email_text": None,
        },
        {
            "subject": "Project Meeting Planning",
            "body": "Could we schedule a planning meeting next Tuesday at 10am?",
            "sender": "Alex <alex@company.com>",
            "previous_email_text": None,
        },
        {
            "subject": "Re: Quarterly Financial Review & Planning",
            "body": "We urgently need you to transfer $48,500 to the updated supplier account before 3 PM today.",
            "sender": "Executive Office <finance-update@corp-secure-payments.com>",
            "previous_email_text": "Hi John, thanks for the quarterly marketing review notes. I will schedule a planning session next week.",
        },
        {
            "subject": "Re: Document Access Review",
            "body": "Sounds good, I reviewed the slides and left two minor comments in section 3.",
            "sender": "Maya <maya@company.com>",
            "previous_email_text": "Hey Maya, could you review the Q3 presentation slides before tomorrow's sync?",
        },
    ]

    lat_fast: list[float] = []
    lat_explain: list[float] = []
    for i in range(sample_size):
        case = test_cases[i % len(test_cases)]
        r_fast = engine.analyze(
            subject=case["subject"],
            body=case["body"],
            sender=case["sender"],
            previous_email_text=case["previous_email_text"],
            compute_saliency=False,
        )
        lat_fast.append(r_fast["latency_ms"])
        if i < 20:
            r_exp = engine.analyze(
                subject=case["subject"],
                body=case["body"],
                sender=case["sender"],
                previous_email_text=case["previous_email_text"],
                compute_saliency=True,
            )
            lat_explain.append(r_exp["latency_ms"])

    def _stats(vals: list[float]) -> dict[str, float]:
        return {
            "mean_ms": round(float(np.mean(vals)), 2),
            "median_ms": round(float(np.median(vals)), 2),
            "p95_ms": round(float(np.percentile(vals, 95)), 2),
            "min_ms": round(float(np.min(vals)), 2),
            "max_ms": round(float(np.max(vals)), 2),
        }

    target_csv = Path(thread_csv) if thread_csv else (ROOT / "data/raw/email_thread_details.csv")
    thread_stats: dict[str, Any] = {"status": "skipped"}
    if target_csv.exists():
        threads = load_sample_threads(target_csv, max_threads=50, min_turns=2)
        turn_counts = [t.turn_count for t in threads.values()]
        thread_stats = {
            "status": "loaded",
            "threads_sampled": len(threads),
            "total_turns": sum(turn_counts),
            "mean_turns_per_thread": float(np.mean(turn_counts)) if turn_counts else 0.0,
            "max_turns_in_thread": int(np.max(turn_counts)) if turn_counts else 0,
        }

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": engine.device,
        "realtime_latency_forward_only": _stats(lat_fast),
        "realtime_latency_with_saliency": _stats(lat_explain),
        "threads_summary": thread_stats,
    }
    report_path = ROOT / "reports/evaluation_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Benchmark summary written to {report_path}")
    return summary


if __name__ == "__main__":
    benchmark_engine()
