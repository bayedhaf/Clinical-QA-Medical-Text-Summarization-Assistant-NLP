# Amharic Clinical QA and Medical Text Summarization

## Technical Project Documentation

| Field | Detail |
|---|---|
| Project | Clinical QA & Medical Text Summarization Assistant (NLP) |
| Language focus | Amharic (Ethiopic / Geʽez script) |
| Primary tasks | Abstractive summarization · open-domain medical QA |
| Modeling approach | Fine-tuned pretrained sequence-to-sequence model (not trained from scratch) |
| Base model | `google/mt5-base` (Multilingual T5) |
| Training environment | Kaggle (GPU) |
| Status | Research prototype — **not** a clinical decision-support product |

> **Disclaimer.** This system is an academic NLP prototype. It does not provide validated medical advice and must not replace a qualified health professional.

---

## Table of contents

1. [Executive summary](#1-executive-summary)
2. [Problem statement and objectives](#2-problem-statement-and-objectives)
3. [System overview](#3-system-overview)
4. [Data sources](#4-data-sources)
5. [Data processing pipeline](#5-data-processing-pipeline)
6. [Dataset statistics](#6-dataset-statistics)
7. [Tokenization](#7-tokenization)
8. [Model architecture](#8-model-architecture)
9. [Training methodology](#9-training-methodology)
10. [Evaluation](#10-evaluation)
11. [Error analysis](#11-error-analysis)
12. [Export and quantization](#12-export-and-quantization)
13. [Repository structure](#13-repository-structure)
14. [Reproducibility](#14-reproducibility)
15. [Limitations and future work](#15-limitations-and-future-work)
16. [Ethical and licensing notes](#16-ethical-and-licensing-notes)
17. [References](#17-references)

---

## 1. Executive summary

This project builds an Amharic natural language processing pipeline that:

1. Collects and cleans public health and medical text.
2. Prepares paired data for **summarization** and **question answering**.
3. Fine-tunes a pretrained multilingual encoder–decoder model (**mT5-base**) in a **multitask** setting.
4. Evaluates generations with an **Amharic-aware ROUGE** metric and manual error labels.
5. Provides an optional **int8 quantization** path for lighter deployment.

The model is **not built from scratch**. Training starts from Google’s publicly released `google/mt5-base` checkpoint and adapts it to Amharic medical summarization and QA using task-prefixed examples (`summarize:` / `answer:`).

---

## 2. Problem statement and objectives

### 2.1 Motivation

Amharic is a high-resource language within Ethiopia but remains relatively under-served in open clinical NLP tooling. Public health communication and patient-facing Q&A often appear as long articles or fragmented web content. Automatic summarization and question answering can help researchers and students study how sequence-to-sequence models behave on Ethiopic script medical text.

### 2.2 Objectives

| Objective | How it is addressed in this repo |
|---|---|
| Gather Amharic health-related text | Web collection (MoH / hospital pages) + public datasets |
| Normalize orthographic noise | Fidel homophone mapping, NFC, noise stripping |
| Support two NLP tasks | XL-Sum → summarization; AmharicHQA → QA |
| Train a single generative model | Multitask JSONL with task prefixes |
| Measure quality | Amharic-tokenized ROUGE + manual error sample |
| Document design choices | This document |

### 2.3 Non-goals

- Clinical certification or patient-facing medical advice.
- Training a Transformer architecture from random initialization.
- Guaranteeing factual medical correctness of model outputs.

---

## 3. System overview

```text
┌────────────────────┐     ┌─────────────────────┐     ┌──────────────────────┐
│  01_collect        │────▶│  02_clean           │────▶│  Multitask JSONL     │
│  MoH / hospital    │     │  normalize, filter  │     │  summarize: / answer:│
│  XL-Sum / AmharicHQA│    │  split, dedupe      │     │  train/val/test      │
└────────────────────┘     └─────────────────────┘     └──────────┬───────────┘
                                                                   │
                     ┌────────────────────┐                        │
                     │  03_tokenizer      │◀── comparison only ────┤
                     │  custom Amharic BPE│                        │
                     └────────────────────┘                        │
                                                                   ▼
┌────────────────────┐     ┌─────────────────────┐     ┌──────────────────────┐
│  05_eval           │◀────│  04_train           │◀────│  google/mt5-base     │
│  ROUGE + errors    │     │  finetune_mt5.py    │     │  pretrained weights  │
└─────────┬──────────┘     │  (Kaggle GPU)       │     └──────────────────────┘
          │                └─────────────────────┘
          ▼
┌────────────────────┐
│  export/quantize   │  optional CTranslate2 int8
└────────────────────┘
```

**End-to-end flow:** collect → clean → multitask format → fine-tune mT5 → generate on test → score → optional quantize.

---

## 4. Data sources

Three complementary sources were used. Each fills a different role.

### 4.1 Ethiopian Ministry of Health (MoH) pages

| Attribute | Detail |
|---|---|
| Role | Domain adaptation corpus (raw Amharic health prose) |
| Collection | URL list in `data/raw/urls.txt` (371 URLs); earlier MoH article crawler is preserved as commented code in `src/01_collect/raw.py` |
| Extraction | Trafilatura (`src/01_collect/text.py`) |
| Raw file | `data/raw/raw_moh.jsonl` — **371** pages |
| Why this source | Official public-health wording, disease-response language, and Amharic medical terminology that news-only data under-represents |

### 4.2 Ethio Tebib Hospital website

| Attribute | Detail |
|---|---|
| Role | Additional clinical / hospital-facing Amharic pages |
| Collection | Sitemap crawl of `ethiotebibhospital.com` → `urls1.txt` (**315** URLs) |
| Extraction | `private_text.py` (HTTP + Trafilatura) |
| Raw file | `data/raw/raw_private.jsonl` — **314** pages |
| Why this source | Hospital-site content complements MoH advisories with patient-oriented clinical language |

Scraped MoH + hospital documents are **not** the primary supervised summarization pairs. After cleaning they yield **125** unique Amharic documents and **567** sentences (`clean_amharic.jsonl`, `clean_sentences.txt`), used mainly for normalization experiments and custom BPE training text.

### 4.3 Amharic XL-Sum (summarization)

| Attribute | Detail |
|---|---|
| Role | Primary **supervised summarization** dataset |
| Upstream | Hugging Face `csebuetnlp/xlsum` (Amharic subset), loaded via `src/01_collect/xl_sum.py` |
| Raw counts | Train **5,761** · Validation **719** · Test **719** |
| Cleaned counts | Train **5,756** · Validation **719** · Test **718** |
| Why this source | Large, peer-used abstractive summarization resource with article–summary pairs; enables standard seq2seq fine-tuning without inventing summaries by hand |

### 4.4 AmharicHQA (question answering)

| Attribute | Detail |
|---|---|
| Role | Primary **supervised QA** dataset |
| Upstream | `data/raw/AmharicHQA.xlsx` (columns: question type, question, answer) |
| Raw scale | **2,051** rows before filtering (per preparation script log) |
| Cleaned counts | Train **1,615** · Validation **197** · Test **206** (total **2,018**) |
| Why this source | Provides Amharic question–answer pairs with typed questions, aligned with the project’s clinical QA goal |

### 4.5 Design rationale for the data mix

| Need | Source choice |
|---|---|
| Labeled summaries at scale | XL-Sum |
| Labeled answers at scale | AmharicHQA |
| Extra Amharic health prose / tokenizer text | MoH + hospital scrape |
| Avoid inventing synthetic medical answers | Prefer existing QA dataset over generative data synthesis |

---

## 5. Data processing pipeline

Processing is implemented under `src/02_clean/`. Each step has an explicit quality or leakage-control reason.

### 5.1 Shared Amharic normalization (`normalize_amharic.py`)

Applied to scraped documents and reused by XL-Sum / QA preparation.

| Step | What is done | Why |
|---|---|---|
| Unicode NFC | `unicodedata.normalize("NFC", …)` | Canonicalize equivalent Ethiopic code points |
| Strip zero-width / BOM | Remove U+200B/C/D, U+FEFF | Invisible characters break matching and tokenization |
| Remove HTML tags | Regex strip of `<…>` | Scraped pages often retain markup fragments |
| Remove URLs, emails, phones | Pattern substitution | Non-content noise; privacy and length control |
| Fidel homophone folding | Map ሐ/ኀ→ሀ, ሠ→ሰ, ዐ→አ, ፀ→ጸ (all 7 orders) | Amharic orthographic variants that should share one form for modeling |
| Punctuation cleanup | Normalize quotes; collapse repeated Ethiopic punctuation; standardize separators | Reduce superficial string variation |
| Geʽez-ratio filter | Keep lines with ≥ **70%** Ethiopic letters among alphabetic chars | Drop English menus, scripts, and bilingual noise |
| Deduplication | MD5 on lines and full documents | Remove repeated headers/footers and duplicate pages |
| Length filter | Documents need ≥ **20** words | Discard near-empty extractions |

**Scraped output:** 371 + 314 raw pages → **125** cleaned documents · **567** sentences.

### 5.2 Summarization preparation (`prepare_xlsum.py`)

| Step | Rule | Why |
|---|---|---|
| Normalize article & summary | Same line normalizer as above | Consistent script and punctuation |
| Language gate | `geez_ratio(text) ≥ 0.7` and `geez_ratio(summary) ≥ 0.7` | Keep Amharic-dominant pairs |
| Length gate | Article ≥ **30** words | Too-short “articles” are poor summarization supervision |
| Preserve upstream splits | Write `sum_{train,validation,test}.jsonl` | Respect XL-Sum’s official split structure |

### 5.3 QA preparation (`prepare_qa.py`)

| Step | Rule | Why |
|---|---|---|
| Normalize fields | NFC + whitespace collapse | Same orthographic policy |
| Drop empty / tiny answers | Answer ≥ **5** words | Uninformative targets hurt generation |
| Language gates | Question Geʽez ratio ≥ **0.4**; answer ≥ **0.7** | Questions may be short; answers must be clearly Amharic |
| Deduplicate | Drop duplicate `(question, answer)` | Reduce train leakage and overweighting |
| Group by question text | Identical questions stay in one split | Prevents the same question appearing in train and test with different answers |
| Split | 80% / 10% / 10% by **question groups**, seed **42** | Reproducible, leakage-aware split |

### 5.4 Multitask formatting (`build_multitask.py`)

Each example becomes a seq2seq record:

```json
{"task":"summarize","input":"summarize: <article>","target":"<summary>"}
{"task":"answer","input":"answer: <question>","target":"<answer>","qtype":"<type>"}
```

| Design choice | Why |
|---|---|
| Task prefixes (`summarize:` / `answer:`) | Classic T5/mT5 multitask control so one model serves both tasks |
| Shuffle train only (seed 42) | Mix tasks within batches; keep val/test order stable for analysis |
| Shared train/val/test files | `multitask_*.jsonl` feed training and evaluation directly |

---

## 6. Dataset statistics

From `data/stats/dataset_stats.json` (checked-in snapshot):

### 6.1 Example counts

| Split | Summarize | Answer | Total |
|---|---:|---:|---:|
| Train | 5,756 | 1,615 | **7,371** |
| Validation | 719 | 197 | **916** |
| Test | 718 | 206 | **924** |

### 6.2 Length profile (words, median / max)

| Split | Task | Input median | Input max | Target median | Target max |
|---|---|---:|---:|---:|---:|
| Train | summarize | 322.5 | 3,748 | 19 | 95 |
| Train | answer | 7 | 25 | 89 | 1,720 |
| Validation | summarize | 296 | 802 | 19 | 39 |
| Validation | answer | 7 | 21 | 91 | 1,257 |
| Test | summarize | 286 | 782 | 18 | 36 |
| Test | answer | 7.5 | 13 | 101 | 1,009 |

### 6.3 Implications for sequence lengths

| Observation | Modeling consequence |
|---|---|
| Summarization inputs are long (median ~300 words ≈ ~1,080 mT5 tokens) | `max_in=512` keeps roughly the **lead** of the article (~150 words); acceptable for news-style leads, but truncates long medical narratives |
| Summaries are short (median ~19 words ≈ ~65 mT5 tokens) | Generation `max_new_tokens=128` for summarization is sufficient |
| QA answers are long (median ~89–101 words ≈ ~300 tokens) | Training `max_out=384`; eval generation uses `max_new_tokens=256` (may still truncate very long answers) |

---

## 7. Tokenization

Two tokenizers are relevant; only the **mT5 tokenizer** is used for the fine-tuned model.

### 7.1 Custom Amharic BPE (experiment)

| Attribute | Detail |
|---|---|
| Script | `src/03_tokenizer/train_bpe.py` |
| Algorithm | Byte-Pair Encoding (BPE) via Hugging Face `tokenizers` |
| Vocab size | **16,000** |
| Training text | Cleaned sentences/documents + **train** XL-Sum and QA text |
| Artifact | `tokenizer/amharic_bpe.json` |
| Why build it | Measure how efficiently a language-specific vocab encodes Amharic vs mT5’s large multilingual vocab |

### 7.2 mT5 SentencePiece tokenizer (used in training)

| Attribute | Detail |
|---|---|
| Source | Bundled with `google/mt5-base` |
| Vocab size | **250,112** (config) / ~250,100 in comparison CSV |
| Why keep it for the model | Fine-tuning a pretrained checkpoint requires its **original** vocabulary and embedding matrix; swapping in a custom 16k BPE would break pretrained weights |

### 7.3 Comparison results (`results/tokenizer_comparison.csv`)

Sample: up to 2,000 validation passages (~271,875 words).

| Tokenizer | Vocab | Tokens / word | UNK rate |
|---|---:|---:|---:|
| Custom BPE (16k) | 16,000 | **1.553** | ~0.002% |
| mT5-base | 250,100 | **3.356** | ~0.001% |

**Interpretation:** The custom BPE is more compact on Amharic text, but the production model still uses mT5’s tokenizer to preserve pretrained representations. Efficiency of tokenization is **not** a direct measure of summarization or QA quality.

---

## 8. Model architecture

### 8.1 From scratch or pretrained?

**Pretrained, then fine-tuned.**

The project does **not** train a Transformer from random weights. It loads `google/mt5-base` (`MT5ForConditionalGeneration`) and continues supervised training on the Amharic multitask files.

| Alternative | Why not chosen here |
|---|---|
| Train encoder–decoder from scratch | Requires far more Amharic data and compute; unstable for ~7k multitask examples |
| Encoder-only classifier | Cannot generate free-form summaries/answers |
| Decoder-only LLM | Heavier serving footprint; project targets classical seq2seq multitask T5-style setup |

### 8.2 Why mT5?

| Reason | Explanation |
|---|---|
| Multilingual pretraining | mT5 includes Amharic and many other languages in pretraining |
| Native text-to-text API | Natural fit for `summarize:` / `answer:` prefixes |
| Encoder–decoder inductive bias | Strong baseline for abstractive summarization and generative QA |
| Practical size | `mt5-base` balances quality and single-GPU fine-tuning cost |

### 8.3 Architecture summary (`models/mt5-amharic-medical/config.json`)

mT5 follows the T5 encoder–decoder design with relative position bias and multilingual SentencePiece inputs.

```text
Input token IDs  →  Encoder (12 layers)  →  cross-attention  →  Decoder (12 layers)  →  vocab logits
                         ↑                                         ↑
                   self-attention + FFN                    masked self-attn + FFN
```

| Hyperparameter | Value | Meaning |
|---|---:|---|
| Architecture class | `MT5ForConditionalGeneration` | Seq2seq LM head |
| `d_model` | 768 | Hidden size |
| `d_ff` | 2048 | Feed-forward width |
| `d_kv` | 64 | Per-head key/value dim |
| `num_heads` | 12 | Attention heads |
| `num_layers` | 12 | Encoder depth |
| `num_decoder_layers` | 12 | Decoder depth |
| Activation | gated-GELU (`gelu_new`) | mT5 feed-forward |
| Dropout | 0.1 | Regularization |
| Relative attention buckets | 32 (max distance 128) | T5-style positions |
| Vocab size | 250,112 | Shared tied embeddings |
| Special IDs | pad=0, eos=1, decoder_start=0 | Generation control |

Conceptually, each block uses multi-head self-attention (decoder: causal), encoder–decoder cross-attention in the decoder, layer normalization, residual connections, and a gated feed-forward network.

### 8.4 What fine-tuning changes

Fine-tuning updates the pretrained weights so that:

- Prefix `summarize:` steers the decoder toward short abstractive Amharic summaries.
- Prefix `answer:` steers the decoder toward Amharic answers conditioned on the question text.

No new architectural layers were added (no custom heads beyond the standard LM head). Optional LoRA / bitsandbytes dependencies exist in `requirements.txt` but the checked-in trainer uses full fine-tuning with Adafactor.

---

## 9. Training methodology

**Script:** `src/04_train/finetune_mt5.py`  
**Environment:** Kaggle GPU workflow (project history also references Colab-compatible flags; primary documented runtime is Kaggle).

### 9.1 Objective

Standard seq2seq cross-entropy / teacher-forced negative log-likelihood on target token sequences (labels padded with `-100`).

### 9.2 Default hyperparameters

| Setting | Default | Rationale |
|---|---|---|
| Base checkpoint | `google/mt5-base` | See §8 |
| Epochs | 3 | Short adaptation pass on 7.3k train examples |
| Learning rate | `5e-4` | Typical Adafactor range for T5-family fine-tuning |
| Optimizer | **Adafactor** | Memory-efficient, stable for T5/mT5 |
| Batch size | 2 | Fits mid-range GPUs with long sequences |
| Gradient accumulation | 8 | Effective batch ≈ 16 |
| Max input length | 512 | Memory + lead-biased truncation |
| Max target length | 384 | Cover long QA answers better than a 128-token cap |
| Warmup | ~5% of total steps | Stabilize early updates |
| Precision | fp32 (fp16/bf16 off) | Script notes **NaN losses** with mT5 in fp16 |
| Gradient checkpointing | On | Trade speed for memory (e.g., 16 GB T4-class GPUs) |
| Eval / save | Each epoch | Track `eval_loss`; keep limited checkpoints (~2.4 GB each) |
| Seed | 42 | Reproducibility |

### 9.3 Checked-in training snapshot (`results/training_log.json`)

| Metric | Value |
|---|---|
| Epochs completed | 3.0 |
| Optimizer steps | 1,383 |
| Mean train loss | ≈ 22.34 (early steps much higher; late steps ~16.5) |
| Final `eval_loss` | ≈ **1.89** |
| Wall time | ≈ 7,353 s (~2.0 hours) |
| Approx. throughput | ~3.0 samples/s |

Loss values early in Adafactor + mT5 runs can appear large before settling; the validation loss near ~1.9 after three epochs indicates successful optimization on the multitask mixture, separate from ROUGE generation quality.

### 9.4 Why multitask training?

| Benefit | Explanation |
|---|---|
| Shared encoder | Amharic medical language features transfer across tasks |
| Single deployable artifact | One checkpoint serves summarize + answer |
| Data efficiency | QA set is smaller; summarization data regularizes the encoder |

---

## 10. Evaluation

**Script:** `src/05_eval/rouge_eval.py`

### 10.1 Protocol

1. Load fine-tuned weights from `models/mt5-amharic-medical/`.
2. Generate on `multitask_test.jsonl` separately per task.
3. Decoding: beam search **4**, `no_repeat_ngram_size=3`, early stopping.
4. Max new tokens: **128** (summarize), **256** (answer).
5. Score with ROUGE-1 / ROUGE-2 / ROUGE-L using a **custom Amharic tokenizer** that splits on whitespace and Ethiopic/Latin punctuation (default ROUGE word tokenization drops Geʽez letters).

### 10.2 Baseline

For summarization only: **first sentence** of the article after the `summarize:` prefix (lead-1 extractive baseline).

### 10.3 Results (`results/rouge_scores.csv`)

Scores are F1 × 100.

| Task | System | N | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---:|---:|---:|---:|
| summarize | Fine-tuned mT5 | 718 | **16.32** | **6.13** | **14.75** |
| summarize | Baseline: first sentence | 718 | 11.56 | 3.53 | 10.23 |
| answer | Fine-tuned mT5 | 206 | 10.55 | 2.94 | 8.52 |

**Reading the numbers:** The fine-tuned model beats the lead-1 baseline on summarization, showing learned abstraction beyond copying the first sentence. Absolute ROUGE remains modest—expected for Amharic generation with truncation, domain shift, and ROUGE’s surface n-gram bias. QA scores are lower still, consistent with long free-form answers and questions that lack retrieved context passages.

Artifacts: `results/predictions_test.jsonl`, `results/rouge_scores.csv`.

---

## 11. Error analysis

**Scripts:** `src/05_eval/error_analysis.py`, `data/label.py`  
**Artifacts:** `results/error_analysis_sample.csv`, `results/error_analysis_labeled.csv`

### 11.1 Automatic diagnostics

The error script reports median prediction vs reference lengths, very short outputs, trigram-repetition loops, and (for summarization) lexical overlap with the source. For QA it breaks ROUGE-L down by question type.

### 11.2 Manual sample (15 summarize + 15 answer)

Label inventory used: `faithful` · `missing info` · `wrong fact` · `repetition` · `copy` · `off-topic` · `other`.

| Task | Label | Count (of 15) |
|---|---|---:|
| summarize | wrong fact | 9 |
| summarize | faithful | 3 |
| summarize | missing info | 2 |
| summarize | copy | 1 |
| answer | off-topic | 7 |
| answer | wrong fact | 6 |
| answer | missing info | 2 |

**Interpretation:** Factual drift and off-topic answers are the dominant failure modes. This reinforces that the system is a **research demo**, not a safe medical advisor. Improving faithfulness (retrieval grounding, constrained decoding, human review) is a priority for any follow-on work.

---

## 12. Export and quantization

**Script:** `src/export/quantize.py`

| Step | Detail |
|---|---|
| Method | CTranslate2 conversion with **int8** quantization |
| Input | Fine-tuned Transformers checkpoint |
| Output directory (intended) | `models/mt5-ct2-int8/` |
| Comparison | Optional timing + ROUGE-L on up to N summarization test examples vs original fp32 |
| Why | Reduce disk footprint and enable CPU-friendly inference for demos |

Full model weight binaries may be omitted from git due to size; configs/tokenizers under `models/mt5-amharic-medical/` document the architecture even when weights are stored externally (e.g., Kaggle / Drive).

---

## 13. Repository structure

```text
.
├── data/
│   ├── raw/                 # MoH/hospital scrapes, XL-Sum, AmharicHQA.xlsx, URL lists
│   ├── clean/               # Normalized task + multitask JSONL, cleaned docs/sentences
│   ├── stats/               # dataset_stats.json
│   └── label.py             # Applies manual error labels to the analysis sample
├── docs/
│   └── PROJECT_DOCUMENTATION.md   # This document
├── models/
│   └── mt5-amharic-medical/ # Config, tokenizer files; weights may be external
├── results/                 # ROUGE, predictions, tokenizer comparison, training log, error labels
├── src/
│   ├── 01_collect/          # URL discovery + download scripts
│   ├── 02_clean/            # Normalize, prepare XL-Sum/QA, build multitask
│   ├── 03_tokenizer/        # Custom BPE train + comparison
│   ├── 04_train/            # finetune_mt5.py
│   ├── 05_eval/             # rouge_eval.py, error_analysis.py
│   ├── 06_export/           # Scaffold
│   ├── 07_app/              # Scaffold
│   └── export/quantize.py   # CTranslate2 int8 export
├── tokenizer/
│   └── amharic_bpe.json
├── requirements.txt
└── README.md
```

---

## 14. Reproducibility

### 14.1 Environment

```bash
python -m pip install -r requirements.txt
```

GPU recommended for training and full test generation. Some optional packages (e.g., `bitsandbytes`) are Linux/GPU oriented.

### 14.2 Rebuild cleaned data

From the repository root (raw files must already exist under `data/raw/`):

```bash
python src/02_clean/normalize_amharic.py
python src/02_clean/prepare_xlsum.py
python src/02_clean/prepare_qa.py
python src/02_clean/build_multitask.py
```

### 14.3 Tokenizer experiment

```bash
python src/03_tokenizer/train_bpe.py
python src/03_tokenizer/compare_tokenizers.py
```

### 14.4 Fine-tune (smoke test then full)

```bash
python src/04_train/finetune_mt5.py --root . --max_train 64 --epochs 1
python src/04_train/finetune_mt5.py --root .
```

### 14.5 Evaluate

```bash
python src/05_eval/rouge_eval.py --root . --model_dir models/mt5-amharic-medical --limit 20
python src/05_eval/error_analysis.py --root . --n 15
```

### 14.6 Quantize (optional)

```bash
python src/export/quantize.py --root . --n 100
```

**Seeds:** dataset shuffle / QA split / trainer use seed **42**; error-analysis sampling uses seed **7**.

---

## 15. Limitations and future work

| Limitation | Impact | Possible next step |
|---|---|---|
| Input truncation at 512 mT5 tokens | Long articles lose later details | Long-context models, hierarchical summarization, or chunk-then-merge |
| QA without retrieved passages | Model answers from parametric memory only | Add Amharic retrieval (BM25/dense) over MoH corpus |
| Modest ROUGE / frequent factual errors | Unsafe for clinical use | Factuality metrics, human eval at larger scale, refusal policies |
| Custom BPE not used in the deployed model | Misses more compact Amharic encoding | Vocabulary adaptation / embedding surgery research |
| App / serving scaffolds incomplete | No production UI yet | Gradio/FastAPI wiring to quantized model |
| Upstream data licenses | Redistribution constraints | Verify XL-Sum, AmharicHQA, and site ToS before release |

---

## 16. Ethical and licensing notes

- Outputs may be **fluent but wrong**. Never use them as medical guidance.
- Scraped content comes from public websites; respect robots/ToS and attribution expectations of each publisher.
- XL-Sum and AmharicHQA have their own licenses and citation requirements—consult the original releases before commercial use.
- Patient privacy: this project uses public web/news/QA resources, not private EHR data. Do not fine-tune on identifiable clinical records without ethics approval and legal clearance.

---

## 17. References

1. Xue et al., *mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer*, NAACL 2021. Model card: [`google/mt5-base`](https://huggingface.co/google/mt5-base).
2. Hasan et al., *XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages*, Findings of ACL 2021. Dataset: [`csebuetnlp/xlsum`](https://huggingface.co/datasets/csebuetnlp/xlsum).
3. AmharicHQA dataset (project file `data/raw/AmharicHQA.xlsx`) — cite the original AmharicHQA authors/release when publishing.
4. Lin, *ROUGE: A Package for Automatic Evaluation of Summaries*, ACL Workshop 2004.
5. Trafilatura documentation — main-content extraction for web pages.
6. CTranslate2 — optimized inference and quantization for Transformer models.

---

## Document control

| Item | Value |
|---|---|
| Document | `docs/PROJECT_DOCUMENTATION.md` |
| Based on | Full repository state on `main` (data stats, training log, ROUGE, model config, source scripts) |
| Intended audience | Course instructors, collaborators, reviewers merging feature branches |

*End of documentation.*
