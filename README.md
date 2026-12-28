# MailZen: Phishing and Contextual Threat Detection for Email

MailZen is an email security tool that classifies a message as **Legitimate** or **Phishing**. It can judge an email on its own or together with the message that came before it in the thread, which helps in cases where an attacker replies inside an existing conversation.

The system uses one fine-tuned `distilbert-base-uncased` classifier, supported by rule-based checks for explanation and a SQLite store for audit records.

## Contents

- [Design](#design)
- [Datasets](#datasets)
- [Data preparation](#data-preparation)
- [Training](#training)
- [Results](#results)
- [Limitations](#limitations)
- [Getting started](#getting-started)
- [Authors](#authors)

## Design

### Single classifier

The model is stored in `models/mailzen_distilbert/` (`DistilBertForSequenceClassification`, `num_labels=2`) and returns a label with a softmax confidence score. An earlier design used a separate intent model (`intent_model.joblib`) and secondary classification heads. We removed them so that one model handles both input types.

### Input format

Input construction is implemented in `ml/preprocessing.py`. The total length is limited to 512 tokens.

| Case | Input sequence |
|---|---|
| No prior message | `[CLS] Sender + Subject + Body (up to 384 tokens) [SEP]` |
| With prior message | `[CLS] Current email (up to 300 tokens) [SEP] Previous email (up to 209 tokens) [SEP]` |

Separate token budgets ensure that both the current and the previous message are represented.

### Explanations

Each verdict is explained in two ways (`ml/explain.py`, `ml/threads.py`):

1. **Token attribution:** input-gradient saliency identifies the most influential tokens in the current email and, if present, in the previous one.
2. **Rule-based checks:** sender-domain continuity, word overlap, urgency cues and URLs are inspected. These are deterministic heuristics, not model predictions, and are labelled as such in the interface and API output.

### Record keeping

`ml/storage.py` saves every analysed email to `data/mailzen_records.db` (SQLite), indexed by a normalised thread subject. This supports auditing and lets the system retrieve the previous message automatically when a reply arrives.

## Datasets

All datasets were downloaded from Hugging Face through `ml/dataset_pipeline.py` and inspected before training.

| Dataset | Licence | Contents and use |
|---|---|---|
| [`kudzaiprichard/aura-phishing-email-corpus`](https://huggingface.co/datasets/kudzaiprichard/aura-phishing-email-corpus) | CC-BY-4.0 | Mirror of a Zenodo release (`10.5281/zenodo.8339691`) containing `CEAS_08`, `Nazario_5`, `Nigerian_5` and `SpamAssasin`: historical phishing, spam and legitimate emails |
| [`DaveyD347/synthetic-phishing-emails`](https://huggingface.co/datasets/DaveyD347/synthetic-phishing-emails) | Apache-2.0 | Template-disjoint train, validation and test splits (BEC, credential harvesting, malware, collaboration, finance and others), plus 40 hand-written adversarial emails |
| [`Tamarillo/agent-phishing-scam-2026`](https://huggingface.co/datasets/Tamarillo/agent-phishing-scam-2026) | Apache-2.0 | 930 English records of spear-phishing and benign IT or transactional notices |
| [`sidhq/email-thread-summary`](https://huggingface.co/datasets/sidhq/email-thread-summary) | Not specified on the dataset card (Enron derivative) | Real Enron email threads (3,750 train, 417 test), used for legitimate reply pairs |
| [`argilla/FinePersonas-Synthetic-Email-Conversations`](https://huggingface.co/datasets/argilla/FinePersonas-Synthetic-Email-Conversations) | Llama 3.1 Community | 4,000 sampled synthetic conversations, used for modern legitimate reply pairs |

## Data preparation

**Cleaning**

- Normalised whitespace and quoted-printable artefacts (`=20`, `=09`, soft line breaks).
- Removed quoted reply text from thread messages.
- Handled missing `sender`, `subject`, `body` and `timestamp` values.

**Leakage prevention**

- SHA-256 hashing of the text reduced 42,169 raw single emails to 40,449 unique emails.
- Template-disjoint splits (`DaveyD347`) and thread-disjoint splits (`sidhq`, `argilla`) were preserved.
- Automated checks recorded in `data/processed/dataset_manifest.json` found no text-hash or `thread_id` overlap between splits.

**Final splits**

| Split | Total | Legitimate | Phishing | Single email | With context |
|---|---:|---:|---:|---:|---:|
| Train | 49,700 | 25,605 | 24,095 | 30,686 | 19,014 |
| Validation | 7,054 | 3,722 | 3,332 | 4,528 | 2,526 |
| Test | 7,651 | 4,022 | 3,629 | 5,235 | 2,416 |
| Challenge (hand-written) | 40 | 20 | 20 | n/a | n/a |

The context-pair test subset and the challenge set are balanced 50/50.

## Training

Training is run by `ml/train_unified.py`.

| Setting | Value |
|---|---|
| Base checkpoint | `distilbert-base-uncased` |
| Epochs | 3 |
| Batch size | 32 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Warm-up steps | 279 |
| Precision | FP16 |
| Hardware | NVIDIA GeForce RTX 5050 Laptop GPU |
| Training time | 1,672.76 s |

## Results

### Classification performance

Source: `reports/unified_distilbert_metrics.json`

| Split | Count | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Validation | 7,054 | 99.02% | 99.10% | 98.83% | 0.9896 | 0.9995 | 0.81% | `[[3692, 30], [39, 3293]]` |
| Test, overall | 7,651 | 87.47% | 99.52% | 73.93% | 0.8484 | 0.9594 | 0.32% | `[[4009, 13], [946, 2683]]` |
| Test, current email only | 5,235 | 84.15% | 99.20% | 66.25% | 0.7945 | 0.9395 | 0.46% | `[[2801, 13], [817, 1604]]` |
| Test, with context | 2,416 | 94.66% | 100.00% | 89.32% | 0.9436 | 0.9975 | 0.00% | `[[1208, 0], [129, 1079]]` |
| Challenge set | 40 | 90.00% | 100.00% | 80.00% | 0.8889 | 0.9375 | 0.00% | `[[20, 0], [4, 16]]` |

### Comparison with the earlier baseline

Both models were evaluated on the same held-out data through the runtime feature-extraction path (`reports/model_comparison.json`). Values are accuracy / F1.

| Model | Test, overall | Current email only | With context | Challenge set |
|---|---|---|---|---|
| Logistic regression (`phishing_model.joblib`) | 52.79% / 0.0190 | 54.06% / 0.0275 | 50.04% / 0.0017 | 50.00% / 0.0000 |
| DistilBERT (current) | 87.47% / 0.8484 | 84.15% / 0.7945 | 94.66% / 0.9436 | 90.00% / 0.8889 |

### Inference latency

Measured on an RTX 5050 GPU (`reports/evaluation_summary.json`).

| Mode | Mean | 95th percentile |
|---|---:|---:|
| Prediction only | 5.43 ms | 6.79 ms |
| Prediction with token attribution | 17.04 ms | 25.04 ms |

## Limitations

### Generalisation to unseen templates

Accuracy falls from 99.86% on training samples and 99.02% on validation to 87.47% on the test set, a gap of 12.39 points from training to test.

By source, the model performs well on the real email corpora:

| Source | Accuracy |
|---|---:|
| `aura_ceas_08` | 99.20% |
| `aura_nazario_5` | 100.0% |
| `aura_nigerian_5` | 100.0% |
| `aura_spamassasin` | 99.12% |
| `sidhq_enron_threads` | 100.0% |

The weakness is in the `DaveyD347` test split, which contains nine synthetic template patterns not seen in training. Recall there is 49.25% (precision 98.75%, ROC-AUC 0.9351). This suggests that the model is too conservative on new templates at the 0.50 decision threshold.

### Constructed hijacking examples

We found no public Hugging Face dataset of labelled, real multi-turn thread-hijacking attacks. Legitimate conversation pairs come from existing threads (real Enron threads and synthetic persona threads). Phishing pairs were constructed within each split by placing a BEC or phishing email after a benign message.

Results on context pairs therefore show performance on constructed attacks. Performance on real hijacked threads is still unknown.

## Getting started

The commands below are for Windows Command Prompt.

**1. Set up the environment (CPU only, about 550 MB instead of about 5 GB with CUDA)**

```cmd
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

**2. Start the dashboard**

```cmd
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**3. Run tests, the data pipeline, training or benchmarks**

```cmd
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ml.dataset_pipeline
.\.venv\Scripts\python.exe -m ml.train_unified
.\.venv\Scripts\python.exe -m evaluation.benchmark
```

## Authors

| Name | Responsibility |
|---|---|
| Lalith Tejas M Hiremath (R23EA063) | Data pipeline, model training and inference engine |
| Srushtita Sangamesh Banoshi (R23EQ114) | Telemetry, thread context, explainability, storage and dashboard |

Guide: Prof. Ashrin Parween, Assistant Professor, REVA University