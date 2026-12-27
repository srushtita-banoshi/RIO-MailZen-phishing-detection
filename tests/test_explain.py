from ml.explain import generate_unified_explanation


def test_generate_unified_explanation_phishing_with_context() -> None:
    features = {
        "spf_status": "Fail",
        "dkim_status": "Fail",
        "urgency_score": 7,
        "suspicious_keyword_count": 3,
        "num_links": 1,
        "attachment_type": "none",
    }
    ctx_checks = {
        "is_deterministic_rule_check": True,
        "structural_cues": ["Sender domain shifted from 'company.com' to 'corp-secure-payments.com' mid-thread."],
    }
    exp = generate_unified_explanation(
        prediction_label="Phishing",
        confidence=0.97,
        used_context=True,
        features=features,
        current_tokens=["wire", "urgent", "account"],
        previous_tokens=["marketing", "meeting"],
        context_checks=ctx_checks,
    )

    assert exp["verdict"] == "PHISHING"
    assert exp["confidence"] == 0.97
    assert "current email + prior thread context" in exp["evaluation_mode"]
    assert "Sender domain shifted" in exp["simple_summary"]
    assert "wire" in exp["model_salient_current_tokens"]
    assert "marketing" in exp["model_salient_previous_tokens"]


def test_generate_unified_explanation_legitimate() -> None:
    features = {
        "spf_status": "Pass",
        "dkim_status": "Pass",
        "urgency_score": 1,
        "suspicious_keyword_count": 0,
        "num_links": 0,
        "attachment_type": "none",
    }
    exp = generate_unified_explanation(
        prediction_label="Legitimate",
        confidence=0.99,
        used_context=False,
        features=features,
    )

    assert exp["verdict"] == "LEGITIMATE"
    assert "current email only" in exp["evaluation_mode"]
    assert "LEGITIMATE" in exp["simple_summary"]
