"""Unified single-model DistilBERT inference engine for MailZen.

Architecture:
- ONE fine-tuned DistilBERT binary phishing classifier (`Legitimate` vs `Phishing`).
- Supports both current-email-only inference and joint (current + previous thread)
  contextual inference inside the same single transformer model.
- Zero separate intent or intent-shift models.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.explain import generate_unified_explanation
from ml.extractor import extract_email_features
from ml.preprocessing import build_model_inputs, encode_pair_for_distilbert
from ml.threads import inspect_context_heuristics

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_UNIFIED_MODEL_DIR = ROOT / "models" / "mailzen_distilbert"

_SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]", "[UNK]"}
_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "you", "your", "are", "from",
    "sender", "subject", "body", "date", "unknown", "have", "will", "not", "all",
    "can", "was", "has", "been", "our", "but", "into", "about", "please",
}


def _merge_wordpiece_scores(tokens: list[str], scores: list[float], top_k: int = 6) -> list[str]:
    """Merge WordPiece subword tokens and return top-k salient alphabetical words."""
    merged: list[tuple[str, float]] = []
    for tok, sc in zip(tokens, scores):
        if tok in _SPECIAL_TOKENS:
            continue
        if tok.startswith("##") and merged:
            prev_w, prev_s = merged[-1]
            merged[-1] = (prev_w + tok[2:], max(prev_s, sc))
        else:
            merged.append((tok, sc))

    best_by_word: dict[str, float] = {}
    for w, s in merged:
        w_clean = w.strip(".,:;!?()[]{}\"'`")
        if len(w_clean) < 3 or not any(ch.isalpha() for ch in w_clean):
            continue
        if w_clean.lower() in _STOP_WORDS:
            continue
        if w_clean not in best_by_word or s > best_by_word[w_clean]:
            best_by_word[w_clean] = s

    ranked = sorted(best_by_word.items(), key=lambda x: x[1], reverse=True)
    return [w for w, _ in ranked[:top_k]]


class MailZenEngine:
    """Unified single-model DistilBERT engine for phishing and contextual-hijack detection."""

    def __init__(self, model_dir: Path | str | None = None, device: str | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_UNIFIED_MODEL_DIR
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer: Any = None
        self._model: Any = None

    def load(self) -> None:
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Unified DistilBERT model not found at {self.model_dir}. "
                "Please run: python -m ml.train_unified"
            )
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        target_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            use_kernels=False,
            dtype=target_dtype,
        )
        if hasattr(self._model, "set_use_kernels"):
            self._model.set_use_kernels(False)
        self._model.to(device=self.device, dtype=target_dtype)
        self._model.eval()

    @property
    def model(self) -> Any:
        if self._model is None:
            self.load()
        return self._model

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            self.load()
        return self._tokenizer

    def _predict_with_optional_saliency(
        self,
        input_ids: list[int],
        attention_mask: list[int],
        compute_saliency: bool = True,
    ) -> tuple[int, list[float], list[str], list[str]]:
        """Run unified DistilBERT forward pass (+ optional gradient saliency per segment)."""
        ids_t = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        mask_t = torch.tensor([attention_mask], dtype=torch.long, device=self.device)

        sep_id = self.tokenizer.sep_token_id
        sep_positions = [i for i, tid in enumerate(input_ids) if tid == sep_id]
        first_sep = sep_positions[0] if sep_positions else len(input_ids) - 1
        second_sep = sep_positions[1] if len(sep_positions) > 1 else None

        if not compute_saliency:
            with torch.no_grad():
                logits = self.model(input_ids=ids_t, attention_mask=mask_t).logits
                probs = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()
                pred = int(probs[1] >= probs[0])
            return pred, probs, [], []

        # Single forward+backward pass on input embeddings to attribute predicted class
        emb_layer = self.model.get_input_embeddings()
        embeds = emb_layer(ids_t).detach().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(inputs_embeds=embeds, attention_mask=mask_t).logits
        probs_t = torch.softmax(logits, dim=-1)[0]
        probs = probs_t.detach().cpu().tolist()
        pred = int(probs[1] >= probs[0])

        logits[0, pred].backward()
        grad = embeds.grad[0].detach()
        token_scores = (grad * embeds[0].detach()).sum(dim=-1).abs().cpu().tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)

        curr_tokens = _merge_wordpiece_scores(tokens[1:first_sep], token_scores[1:first_sep], top_k=6)
        prev_tokens: list[str] = []
        if second_sep is not None and second_sep > first_sep + 1:
            prev_tokens = _merge_wordpiece_scores(
                tokens[first_sep + 1 : second_sep],
                token_scores[first_sep + 1 : second_sep],
                top_k=5,
            )

        return pred, probs, curr_tokens, prev_tokens

    def analyze(
        self,
        subject: str,
        body: str,
        sender: str = "",
        headers: dict[str, str] | None = None,
        attachment_filename: str | None = None,
        spf_override: str | None = None,
        dkim_override: str | None = None,
        previous_email_text: str | None = None,
        previous_sender: str = "",
        previous_subject: str = "",
        compute_saliency: bool = True,
    ) -> dict[str, Any]:
        """Classify email (with optional prior thread context) using the single unified DistilBERT model."""
        start_t = time.perf_counter()

        # 1. Deterministic structural/telemetry feature inspection (display & heuristic notes only)
        extracted = extract_email_features(
            subject=subject,
            body=body,
            sender=sender,
            headers=headers,
            attachment_filename=attachment_filename,
            spf_override=spf_override,
            dkim_override=dkim_override,
        )

        # 2. Unified preprocessing + single DistilBERT sequence/pair inference
        curr_text, prev_text = build_model_inputs(
            subject=subject,
            body=body,
            sender=sender,
            previous_email_text=previous_email_text,
            previous_sender=previous_sender,
            previous_subject=previous_subject,
        )
        used_context = prev_text is not None
        encoded = encode_pair_for_distilbert(self.tokenizer, curr_text, prev_text)

        pred, probs, curr_salient, prev_salient = self._predict_with_optional_saliency(
            encoded["input_ids"],
            encoded["attention_mask"],
            compute_saliency=compute_saliency,
        )

        label = "Phishing" if pred == 1 else "Legitimate"
        confidence = float(probs[pred])

        # 3. Deterministic structural context comparison (NOT an AI model)
        context_checks: dict[str, Any] | None = None
        if used_context and previous_email_text:
            context_checks = inspect_context_heuristics(
                previous_text=previous_email_text,
                current_text=f"{subject}\n{body}",
                previous_sender=previous_sender,
                current_sender=sender,
            )

        # 4. Plain-English explanation separating AI decision from deterministic cues
        explanation = generate_unified_explanation(
            prediction_label=label,
            confidence=confidence,
            used_context=used_context,
            features=extracted,
            current_tokens=curr_salient,
            previous_tokens=prev_salient,
            context_checks=context_checks,
        )

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        return {
            "verdict": label,
            "is_phishing": pred == 1,
            "confidence": confidence,
            "used_conversation_context": used_context,
            "probabilities": {
                "legitimate": float(probs[0]),
                "phishing": float(probs[1]),
            },
            "context_checks": context_checks,
            "context_indicators": (context_checks or {}).get("structural_cues", []),
            "explanation": explanation,
            "features": extracted,
            "latency_ms": round(elapsed_ms, 2),
        }


# Backward-compatible alias
RIOEngine = MailZenEngine
