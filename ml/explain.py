"""Plain-English explanation builder grounded in unified DistilBERT attributions
and clearly separated deterministic structural checks."""

from __future__ import annotations

from typing import Any


def generate_unified_explanation(
    prediction_label: str,
    confidence: float,
    used_context: bool,
    features: dict[str, Any],
    current_tokens: list[str] | None = None,
    previous_tokens: list[str] | None = None,
    context_checks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a transparent, plain-English explanation from unified DistilBERT outputs.

    Clearly distinguishes:
    1. Unified DistilBERT model decision and token saliency attributions.
    2. Deterministic structural/contextual checks (heuristic rules, not a separate AI model).
    """
    is_phishing = prediction_label.lower() == "phishing"
    mode_label = "current email + prior thread context" if used_context else "current email only"

    deterministic_points: list[str] = []

    if context_checks:
        deterministic_points.extend(context_checks.get("structural_cues") or [])

    if features.get("spf_status") == "Fail" or features.get("dkim_status") == "Fail":
        deterministic_points.append("Sender domain/authentication check flagged suspicious spoofing pattern.")

    urgency = float(features.get("urgency_score", 1))
    if urgency >= 4:
        deterministic_points.append(f"Urgency/deadline language score: {int(urgency)}/10.")

    num_links = int(features.get("num_links", 0))
    if num_links > 0:
        deterministic_points.append(f"Contains {num_links} external URL(s).")

    att_type = features.get("attachment_type", "none")
    if att_type in ("exe", "zip", "html"):
        deterministic_points.append(f"High-risk attachment reference detected ({att_type}).")

    curr_tok = current_tokens or []
    prev_tok = previous_tokens or []

    if is_phishing:
        if used_context and context_checks and context_checks.get("structural_cues"):
            lead_cue = context_checks["structural_cues"][0]
            simple_summary = (
                f"Classified as PHISHING ({confidence:.1%} confidence, evaluated on {mode_label}). "
                f"Contextual check notes: {lead_cue}"
            )
        elif curr_tok:
            simple_summary = (
                f"Classified as PHISHING ({confidence:.1%} confidence, evaluated on {mode_label}). "
                f"Key model-salient terms: {', '.join(curr_tok[:4])}."
            )
        else:
            simple_summary = (
                f"Classified as PHISHING ({confidence:.1%} confidence, evaluated on {mode_label}) "
                "based on unified DistilBERT sequence analysis."
            )
    else:
        simple_summary = (
            f"Classified as LEGITIMATE ({confidence:.1%} confidence, evaluated on {mode_label}). "
            "No strong phishing or deceptive thread-hijacking patterns dominated the model score."
        )

    return {
        "verdict": prediction_label.upper(),
        "confidence": confidence,
        "evaluation_mode": mode_label,
        "simple_summary": simple_summary,
        "model_salient_current_tokens": curr_tok,
        "model_salient_previous_tokens": prev_tok,
        "deterministic_context_indicators": deterministic_points,
        # Backward-compatible keys for tests/UI consumers
        "evidence_points": deterministic_points,
        "suspicious_terms": curr_tok,
    }
