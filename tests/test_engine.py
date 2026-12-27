from ml.engine import MailZenEngine


def test_mailzen_engine_single_email_phishing_and_legitimate() -> None:
    engine = MailZenEngine()

    phish_res = engine.analyze(
        subject="Critical Security Alert: Immediate verification needed",
        body="Please sign in to http://login-portal.example.com to verify your employee credentials immediately within 24 hours.",
        sender="Security Desk <security@login-portal.example.com>",
    )
    assert phish_res["verdict"] == "Phishing"
    assert phish_res["is_phishing"] is True
    assert phish_res["used_conversation_context"] is False
    assert 0.5 <= phish_res["confidence"] <= 1.0
    assert phish_res["latency_ms"] > 0
    assert "PHISHING" in phish_res["explanation"]["simple_summary"]

    legit_res = engine.analyze(
        subject="Agenda and materials for tomorrow's project sync",
        body="Hi team, I have finalized the agenda for our project sync meeting tomorrow at 10:00 AM UTC. Please review the attached plan.",
        sender="Sarah <sarah@company.com>",
    )
    assert legit_res["verdict"] == "Legitimate"
    assert legit_res["is_phishing"] is False
    assert legit_res["used_conversation_context"] is False
    assert "LEGITIMATE" in legit_res["explanation"]["simple_summary"]


def test_mailzen_engine_with_conversation_context() -> None:
    engine = MailZenEngine()

    hijack_res = engine.analyze(
        subject="Re: Quarterly Financial Review & Planning",
        body=(
            "Also John, regarding our discussion below, we urgently need you to transfer the approved funds "
            "of $48,500 to the new supplier account before 3 PM today. Please confirm the wire transfer immediately."
        ),
        sender="Executive Office <finance-update@corp-secure-payments.com>",
        previous_email_text="Hi John, thanks for sending over the quarterly marketing review notes. I will schedule a planning session next week.",
        previous_sender="Alex Rivera <a.rivera@company.com>",
    )
    assert hijack_res["verdict"] == "Phishing"
    assert hijack_res["is_phishing"] is True
    assert hijack_res["used_conversation_context"] is True
    assert hijack_res["context_checks"] is not None
    assert hijack_res["context_checks"]["is_deterministic_rule_check"] is True
    assert hijack_res["context_checks"]["sender_domain_changed"] is True
    assert len(hijack_res["context_indicators"]) >= 1

    safe_reply_res = engine.analyze(
        subject="Re: Virtual Field Trip Collaboration",
        body="Sounds great! Let us meet Thursday at 2pm to finalize the student worksheet and slide deck.",
        sender="Michael Chen <michael.chen@oakvilleschools.ca>",
        previous_email_text="Hey Michael, what if we created a virtual field trip exploring urban sustainability? Let me know what you think!",
        previous_sender="Sarah Thompson <sarah.thompson@ridgemontschools.org>",
    )
    assert safe_reply_res["verdict"] == "Legitimate"
    assert safe_reply_res["is_phishing"] is False
    assert safe_reply_res["used_conversation_context"] is True
