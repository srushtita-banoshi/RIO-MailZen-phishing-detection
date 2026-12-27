# MailZen — Unified DistilBERT Phishing & Contextual-Threat Detection Platform

MailZen is a real-time email security system powered by a **ONE-MODEL architecture**: a single fine-tuned `distilbert-base-uncased` binary classifier (`Legitimate` vs. `Phishing`) that jointly accepts **current-email-only** inputs and **previous/current conversation-context** sequence pairs, backed by persistent SQLite email record logging and deterministic structural explanations.

---

## 1. Architecture Overview (Strict One-Model Design)

- **Single Model:** `models/mailzen_distilbert/` (`DistilBertForSequenceClassification`, `num_labels=2`: `Legitimate` / `Phishing` + softmax confidence).
- **No Separate Intent or Shift Models:** Previously separate `intent_model.joblib` and secondary classification heads are retired.
- **Unified Sequence-Pair Input (`ml/preprocessing.py`):**
  - **Without prior context:** `[CLS] Sender + Subject + Body (<=384 tokens) [SEP]`
  - **With prior context:** `[CLS] Current Email (<=300 tokens) [SEP] Previous Email (<=209 tokens) [SEP]` (<=512 tokens total, guaranteeing both current and prior turns are preserved).
- **Transparent Explanations (`ml/explain.py` & `ml/threads.py`):**
  - **Model-Intrinsic Attribution:** Input-gradient saliency on the unified DistilBERT model extracts top influential tokens from the current email and (when present) the prior thread context.
  - **Deterministic Structural Checks (Explicitly Non-AI):** Rule-based inspection of sender-domain continuity, lexical overlap, urgency cues, and URLs—clearly labeled in the UI and API outputs as deterministic heuristics rather than separate AI predictions.
- **Persistent Record Logging (`ml/storage.py`):** Every analyzed email is stored in `data/mailzen_records.db` (SQLite) indexed by canonical thread subject key for auditability and automatic prior-context lookup on subsequent replies.

---

## 2. Dataset Discovery, Provenance, & Licensing

All datasets were acquired programmatically from Hugging Face (`ml/dataset_pipeline.py`) and inspected prior to training:

| Dataset | License | Provenance & Role |
|---|---|---|
| [`kudzaiprichard/aura-phishing-email-corpus`](https://huggingface.co/datasets/kudzaiprichard/aura-phishing-email-corpus) | `CC-BY-4.0` | Verbatim Zenodo (`10.5281/zenodo.8339691`) mirror of `CEAS_08`, `Nazario_5`, `Nigerian_5`, and `SpamAssasin` real historical phishing/spam & legitimate emails. |
| [`DaveyD347/synthetic-phishing-emails`](https://huggingface.co/datasets/DaveyD347/synthetic-phishing-emails) | `Apache-2.0` | Template-disjoint splits (`train`, `validation`, `test`) covering modern `bec`, `credential_harvest`, `malware`, `collaboration`, `finance`, etc., plus 40 hand-written adversarial `challenge` emails. |
| [`Tamarillo/agent-phishing-scam-2026`](https://huggingface.co/datasets/Tamarillo/agent-phishing-scam-2026) | `Apache-2.0` | English email subset (`930` records) of modern spear-phishing vs. benign IT/transactional notifications. |
| [`sidhq/email-thread-summary`](https://huggingface.co/datasets/sidhq/email-thread-summary) | Enron derivative (unspecified on HF card) | Real multi-turn Enron corporate email threads (`3,750` train / `417` test threads) used to extract genuine `(turn t-1, turn t)` legitimate continuations. |
| [`argilla/FinePersonas-Synthetic-Email-Conversations`](https://huggingface.co/datasets/argilla/FinePersonas-Synthetic-Email-Conversations) | `Llama 3.1` Community | Modern multi-turn persona email threads (`4,000` sampled threads) providing contemporary legitimate reply continuations. |

### Preprocessing & Leakage Prevention
- Normalized whitespace, quoted-printable artifacts (`=20`, `=09`, soft line breaks), reply-quote stripping on multi-turn thread messages, and missing-value handling (`sender`, `subject`, `body`, `timestamp`).
- Canonical SHA-256 `text_hash` deduplication reduced `42,169` raw single emails to `40,449` unique emails.
- Preserved template-disjoint splits (`DaveyD347`) and thread-disjoint splits (`sidhq`, `argilla`).
- Automated leakage checks in `data/processed/dataset_manifest.json` verified **0 cross-split text-hash overlaps** and **0 cross-split `thread_id` overlaps**.

### Processed Split Summary (`data/processed/dataset_manifest.json`)
- **Train:** `49,700` (`25,605` Legitimate / `24,095` Phishing; `30,686` single-email / `19,014` conversation-context)
- **Validation:** `7,054` (`3,722` Legitimate / `3,332` Phishing; `4,528` single-email / `2,526` conversation-context)
- **Test:** `7,651` (`4,022` Legitimate / `3,629` Phishing; `5,235` single-email / `2,416` conversation-context)
- **Challenge Test:** `40` hand-written adversarial emails (`20` Legitimate / `20` Phishing)

---

## 3. Model Configuration & Evaluation Results

### Training Configuration (`ml/train_unified.py`)
- Base checkpoint: `distilbert-base-uncased`
- Epochs: `3`, Batch size: `32`, Learning rate: `2e-5`, Weight decay: `0.01`, Warmup steps: `279`, `fp16=True` on NVIDIA GeForce RTX 5050 Laptop GPU (`1,672.76s` total).

### Unified DistilBERT Evaluation (`reports/unified_distilbert_metrics.json`)

| Evaluation Split | Count | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR | Confusion Matrix `[[TN,FP],[FN,TP]]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Validation** | 7,054 | 99.02% | 99.10% | 98.83% | 0.9896 | 0.9995 | 0.81% | `[[3692, 30], [39, 3293]]` |
| **Test (Overall)** | 7,651 | 87.47% | 99.52% | 73.93% | 0.8484 | 0.9594 | 0.32% | `[[4009, 13], [946, 2683]]` |
| **Test (Current-Email-Only)** | 5,235 | 84.15% | 99.20% | 66.25% | 0.7945 | 0.9395 | 0.46% | `[[2801, 13], [817, 1604]]` |
| **Test (Conversation-Context)** | 2,416 | 94.66% | 100.00% | 89.32% | 0.9436 | 0.9975 | 0.00% | `[[1208, 0], [129, 1079]]` |
| **Challenge Set (Hand-Written)** | 40 | 90.00% | 100.00% | 80.00% | 0.8889 | 0.9375 | 0.00% | `[[20, 0], [4, 16]]` |

### Comparison Against Legacy Baseline (`reports/model_comparison.json`)
Evaluated on the exact same held-out test splits (`7,651` test / `40` challenge) via the real runtime extraction path:

| Model | Test Overall Acc / F1 | Current-Email-Only Acc / F1 | Conversation-Context Acc / F1 | Challenge (40) Acc / F1 |
|---|---|---|---|---|
| **Legacy LogisticRegression** (`phishing_model.joblib`) | 52.79% / 0.0190 | 54.06% / 0.0275 | 50.04% / 0.0017 | 50.00% / 0.0000 |
| **Unified DistilBERT (New)** | **87.47% / 0.8484** | **84.15% / 0.7945** | **94.66% / 0.9436** | **90.00% / 0.8889** |

### Real-Time Latency (`reports/evaluation_summary.json`, RTX 5050 GPU)
- **Forward-only inference:** `5.43 ms` mean (`6.79 ms` p95)
- **With gradient token attribution:** `17.04 ms` mean (`25.04 ms` p95)

---

## 4. Overfitting Analysis & Limitations / Known Data Gaps

1. **Generalization Gap on Unseen Synthetic Templates:** Training sample accuracy (`99.86%`) and validation accuracy (`99.02%`) exceed overall test accuracy (`87.47%`, gap `0.1239`). Breakdown by source (`test_by_source`) shows near-perfect generalization on all real email corpora (`aura_ceas_08`: `99.20%`, `aura_nazario_5`: `100.0%`, `aura_nigerian_5`: `100.0%`, `aura_spamassasin`: `99.12%`, `sidhq_enron_threads`: `100.0%`), while recall drops to `49.25%` (`98.75%` precision, `0.9351` ROC-AUC) on `DaveyD347` test's 9 completely unseen synthetic template patterns—indicating conservative probability calibration on novel synthetic phishing templates at the `0.50` threshold.
2. **Contextual-Shift Data Gap (Honest Provenance Disclosure):** No publicly available Hugging Face dataset contains naturally captured, labelled multi-turn thread-hijacked phishing emails. While all `Legitimate` conversation pairs (`real_thread_continuation` and `modern_thread_continuation`) come from authentic multi-turn threads, positive contextual pairs (`constructed_hijack_pair`) were constructed within each split by pairing benign prior turns with BEC/phishing current emails. True in-the-wild conversational hijacking generalization therefore remains bounded by the realism of those constructed pairs until labelled real-world BEC thread captures become available.
3. **Class Balance:** Splits are well-balanced (`51.5%–52.6%` Legitimate, `47.4%–48.5%` Phishing overall; exact `50/50` in `test_conversation_context` and `challenge_test`).

---

## 5. Quick Start & Commands

### Run on Standard / Low-Spec Laptop (CPU-Only Lightweight Setup)
Install lightweight runtime dependencies (~550 MB `.venv` instead of ~5 GB CUDA):
```cmd
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

Launch the Streamlit dashboard:
```cmd
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Run tests, dataset pipeline, training, or benchmarks:
```cmd
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ml.dataset_pipeline
.\.venv\Scripts\python.exe -m ml.train_unified
.\.venv\Scripts\python.exe -m evaluation.benchmark
```
