# Amharic Clinical QA and Medical Text Summarization

## Technical Project Documentation (Full Edition)

| Field | Detail |
|---|---|
| Project | Clinical QA & Medical Text Summarization Assistant (NLP) |
| Language focus | Amharic (Ethiopic / Geʽez script) |
| Primary tasks | Abstractive summarization · generative medical question answering |
| Modeling approach | Fine-tuned **pretrained** sequence-to-sequence Transformer (not trained from scratch) |
| Base model | `google/mt5-base` (Multilingual Text-to-Text Transfer Transformer) |
| Core deep-learning ideas | Transformer architecture · self-attention · multi-head attention · cross-attention |
| Training environment | **Kaggle** notebook with GPU |
| Evaluation | Amharic-aware ROUGE-1/2/L · lead-1 baseline · manual error labels |
| Status | Academic research prototype — **not** a clinical product |

> **Disclaimer.** This system is an academic NLP prototype. Generated text can be fluent but factually wrong. It does not provide validated medical advice and must not replace a qualified health professional.

This document is written from the **full repository on `main`**: data files, cleaning/training/evaluation scripts, model config, training log, and result snapshots. It is intended for course review, oral defense, and collaborators who need every design choice explained.

---

## Table of contents

1. [Executive summary](#1-executive-summary)
   - 1.1 What this project delivers
   - 1.2 What this project does not claim
2. [Problem statement and objectives](#2-problem-statement-and-objectives)
   - 2.1 Motivation
   - 2.2 Research questions
   - 2.3 Objectives
   - 2.4 Non-goals
3. [System overview](#3-system-overview)
   - 3.1 End-to-end pipeline diagram
   - 3.2 Stage-by-stage responsibilities
4. [Background: Transformers and attention](#4-background-transformers-and-attention)
   - 4.1 Why Transformers replaced older sequence models
   - 4.2 High-level Transformer structure
   - 4.3 Tokens, embeddings, and positional information
   - 4.4 Scaled dot-product attention (the core formula)
   - 4.5 Multi-head attention
   - 4.6 Self-attention vs cross-attention vs causal attention
   - 4.7 Encoder–decoder stack used by mT5
   - 4.8 Feed-forward layers, residuals, and layer normalization
   - 4.9 How attention supports summarization
   - 4.10 How attention supports question answering
   - 4.11 Why we fine-tune instead of training from scratch
5. [How summarization works in this project](#5-how-summarization-works-in-this-project)
   - 5.1 Task definition (abstractive vs extractive)
   - 5.2 Input/output format
   - 5.3 Inference-time generation flow
   - 5.4 Truncation and the “lead bias” of news-style text
   - 5.5 Decoding choices (beams, repetition control)
   - 5.6 Baseline used for comparison
6. [How question answering works in this project](#6-how-question-answering-works-in-this-project)
   - 6.1 Task definition (generative QA)
   - 6.2 Input/output format and question types
   - 6.3 Inference-time generation flow
   - 6.4 Differences from retrieval-augmented QA
   - 6.5 Length challenges for long Amharic answers
7. [Data sources](#7-data-sources)
   - 7.1 Ethiopian Ministry of Health pages
   - 7.2 Ethio Tebib Hospital website
   - 7.3 Amharic XL-Sum (summarization pairs)
   - 7.4 AmharicHQA (QA pairs)
   - 7.5 Why this data mix was chosen
8. [Data processing pipeline](#8-data-processing-pipeline)
   - 8.1 Shared Amharic normalization
   - 8.2 Cleaning scraped health documents
   - 8.3 Preparing XL-Sum for summarization
   - 8.4 Preparing AmharicHQA for QA
   - 8.5 Building the multitask training files
9. [Dataset statistics](#9-dataset-statistics)
   - 9.1 Raw vs cleaned counts
   - 9.2 Multitask split sizes
   - 9.3 Length distributions and modeling consequences
10. [Tokenization](#10-tokenization)
    - 10.1 Role of tokenization
    - 10.2 Custom Amharic BPE experiment
    - 10.3 mT5 SentencePiece tokenizer (used by the model)
    - 10.4 Comparison results and interpretation
11. [Model architecture (mT5-base fine-tune)](#11-model-architecture-mt5-base-fine-tune)
    - 11.1 Pretrained vs from-scratch decision
    - 11.2 Why mT5 was selected
    - 11.3 Exact architectural hyperparameters
    - 11.4 Text-to-text multitask formulation
    - 11.5 What fine-tuning updates
12. [Kaggle training workflow (step by step)](#12-kaggle-training-workflow-step-by-step)
    - 12.1 Why Kaggle
    - 12.2 Account and notebook setup
    - 12.3 GPU and package installation
    - 12.4 Uploading or mounting the project data
    - 12.5 Smoke test before the full run
    - 12.6 Full fine-tuning command and settings
    - 12.7 Monitoring loss and checkpoints
    - 12.8 Saving the final model so it survives session reset
    - 12.9 Running evaluation on Kaggle
    - 12.10 Optional quantization step
    - 12.11 Practical tips and failure modes
13. [Training methodology (algorithmic detail)](#13-training-methodology-algorithmic-detail)
    - 13.1 Loss function
    - 13.2 Optimizer and learning-rate schedule
    - 13.3 Batching, accumulation, and memory tricks
    - 13.4 Checked-in training log summary
14. [Evaluation](#14-evaluation)
    - 14.1 Why ROUGE and why Amharic-aware tokenization
    - 14.2 Evaluation protocol
    - 14.3 Quantitative results
    - 14.4 How to read the scores
15. [Error analysis](#15-error-analysis)
    - 15.1 Automatic diagnostics
    - 15.2 Manual labeling scheme
    - 15.3 Labeled sample outcomes
16. [Export and quantization](#16-export-and-quantization)
17. [Repository structure](#17-repository-structure)
18. [Reproducibility checklist](#18-reproducibility-checklist)
19. [Limitations and future work](#19-limitations-and-future-work)
20. [Ethical and licensing notes](#20-ethical-and-licensing-notes)
21. [Glossary](#21-glossary)
22. [References](#22-references)

---

## 1. Executive summary

### 1.1 What this project delivers

This repository implements a complete academic pipeline for Amharic **clinical/public-health oriented** NLP with two generation tasks:

1. **Abstractive summarization** of Amharic articles (mainly from XL-Sum, with additional health-domain scraped text for language exposure and tokenizer experiments).
2. **Generative question answering** on Amharic medical/health questions (AmharicHQA).

The modeling backbone is **mT5-base**, a multilingual **Transformer** encoder–decoder. The project explains and uses the same ideas teachers emphasize in modern NLP courses:

- the **Transformer** architecture as a stack of attention and feed-forward blocks;
- **scaled dot-product attention** and **multi-head attention**;
- **encoder self-attention**, **decoder masked (causal) self-attention**, and **encoder–decoder cross-attention**;
- **text-to-text** fine-tuning, where both summarization and QA are cast as “input text → output text”.

Concrete engineering deliverables include:

- collection scripts for public web sources and Hugging Face XL-Sum;
- Amharic normalization, filtering, deduplication, and leakage-aware QA splits;
- multitask JSONL files with `summarize:` and `answer:` prefixes;
- a custom 16k Amharic BPE tokenizer for comparison (not swapped into the fine-tuned model);
- `finetune_mt5.py` for Kaggle GPU fine-tuning;
- Amharic-aware ROUGE evaluation, prediction dumps, and manual error analysis;
- optional CTranslate2 int8 quantization.

### 1.2 What this project does not claim

- It is **not** clinically validated.
- It is **not** a substitute for a physician, nurse, or pharmacist.
- It does **not** guarantee factual correctness of generated medical statements.
- Full binary weight files may be stored outside git; configs and logs document what was trained.

---

## 2. Problem statement and objectives

### 2.1 Motivation

Amharic is widely used in Ethiopian public communication, yet open tooling for **Amharic medical summarization and QA** is still limited compared with English clinical NLP. Public health pages and news-style health articles are often long; patients and students also ask concise questions that need longer explanatory answers. A single generative model that can both **compress** an article and **answer** a question is a natural course project that connects theory (Transformers, attention) to practice (data cleaning, fine-tuning, evaluation).

### 2.2 Research questions

1. Can a multilingual pretrained Transformer (mT5) be adapted to Amharic summarization and QA with modest GPU resources (Kaggle)?
2. Does fine-tuned abstractive summarization beat a simple extractive **first-sentence** baseline under Amharic-aware ROUGE?
3. What error types dominate after fine-tuning (faithfulness, omission, off-topic answers)?
4. How does a language-specific BPE compare with mT5’s large multilingual vocabulary on Amharic token efficiency?

### 2.3 Objectives

| Objective | Implementation in this repository |
|---|---|
| Collect Amharic health-related text | MoH URL list + hospital sitemap crawl + Trafilatura extraction |
| Obtain supervised summarization pairs | Amharic subset of XL-Sum |
| Obtain supervised QA pairs | AmharicHQA spreadsheet |
| Normalize Ethiopic orthography and noise | NFC, Fidel homophone map, URL/email/phone/HTML stripping, Geʽez-ratio filters |
| Train one multitask generative model | Prefixes `summarize:` / `answer:` into mT5 |
| Explain Transformers & attention in project terms | Section 4 of this document |
| Evaluate rigorously | Amharic ROUGE + baseline + human error labels |
| Document Kaggle procedure | Section 12 step-by-step |

### 2.4 Non-goals

- Training a Transformer **from random initialization**.
- Building a hospital-integrated EHR system.
- Guaranteeing medical safety or regulatory compliance.
- Replacing retrieval-augmented generation (RAG) for grounded clinical QA (future work).

---

## 3. System overview

### 3.1 End-to-end pipeline diagram

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                           DATA LAYER                                     │
│  MoH pages · Hospital pages · XL-Sum (am) · AmharicHQA.xlsx              │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │ collect (01_collect)
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                        PROCESSING LAYER                                  │
│  Normalize Amharic · filter · dedupe · split · multitask prefixes          │
│  (02_clean) → data/clean/multitask_{train,validation,test}.jsonl         │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
              ┌─────────────────┴─────────────────┐
              ▼                                   ▼
┌─────────────────────────┐           ┌─────────────────────────┐
│ Tokenizer experiment    │           │ Modeling layer          │
│ Custom Amharic BPE 16k  │           │ google/mt5-base         │
│ (03_tokenizer)          │           │ Transformer enc–dec     │
│ comparison CSV only     │           │ fine-tune on Kaggle     │
└─────────────────────────┘           │ (04_train/finetune_mt5) │
                                      └────────────┬────────────┘
                                                   │
                                                   ▼
                                      ┌─────────────────────────┐
                                      │ Evaluation / analysis   │
                                      │ ROUGE · predictions     │
                                      │ error labels (05_eval)  │
                                      └────────────┬────────────┘
                                                   │ optional
                                                   ▼
                                      ┌─────────────────────────┐
                                      │ Export                  │
                                      │ CTranslate2 int8        │
                                      │ (src/export/quantize)   │
                                      └─────────────────────────┘
```

### 3.2 Stage-by-stage responsibilities

| Stage | Folder / script | Responsibility |
|---|---|---|
| Collect | `src/01_collect/` | Discover URLs, download page text, export XL-Sum JSONL |
| Clean | `src/02_clean/` | Normalize Amharic, build sum/QA/multitask splits + stats |
| Tokenizer study | `src/03_tokenizer/` | Train 16k BPE; compare tokens/word vs mT5 |
| Train | `src/04_train/finetune_mt5.py` | Fine-tune mT5 on multitask JSONL (Kaggle GPU) |
| Evaluate | `src/05_eval/` | Generate, ROUGE, error sample |
| Export | `src/export/quantize.py` | int8 conversion and size/speed comparison |
| App | `src/07_app/` | Scaffold for future UI |

---

## 4. Background: Transformers and attention

This section is the theoretical core your teacher asked for. It connects classroom Transformer theory to **exactly how this project’s mT5 model works**.

### 4.1 Why Transformers replaced older sequence models

Before Transformers, many NLP systems used **RNNs**, **LSTMs**, or **GRUs**. Those models read tokens mainly from left to right (or bidirectionally with two passes). Problems include:

- long-range dependencies are hard to keep in a single hidden vector;
- training is sequential and harder to parallelize on GPUs;
- alignment between input and output in classical seq2seq relied on a compressed “context vector,” which bottlenecks long documents.

The **Transformer** (Vaswani et al., 2017, *Attention Is All You Need*) replaces recurrence with **attention**: every position can directly look at every other position (subject to masking). That is ideal for:

- **summarization**, where the summary must selectively focus on important sentences anywhere in the article;
- **QA**, where the answer generator must focus on question tokens (and, in richer systems, on evidence passages).

### 4.2 High-level Transformer structure

A full Transformer for generation (like T5/mT5) has two stacks:

1. **Encoder** — reads the full input (`summarize: …` or `answer: …`) and builds contextual representations.
2. **Decoder** — generates the output tokens one by one (summary or answer), attending to previous output tokens and to the encoder states.

Each stack is a repeated block:

```text
[ Multi-Head Attention ] → add & norm → [ Feed-Forward Network ] → add & norm
```

mT5-base uses **12 encoder layers** and **12 decoder layers** with hidden size **768**.

### 4.3 Tokens, embeddings, and positional information

1. Raw Amharic text is converted to **token IDs** by the mT5 SentencePiece tokenizer (vocabulary ≈ 250k pieces).
2. Each ID is mapped to a learned **embedding vector** of size `d_model = 768`.
3. Transformers need order information. T5/mT5 use **relative position bias** inside attention (not absolute sinusoidal positions only). Config fields `relative_attention_num_buckets = 32` and `relative_attention_max_distance = 128` control how relative distances are binned.

So the model never “sees letters” directly; it sees sequences of subword pieces and learns which pieces co-occur in Amharic medical text during fine-tuning.

### 4.4 Scaled dot-product attention (the core formula)

Attention computes a weighted average of **values** `V`, where weights come from similarity between **queries** `Q` and **keys** `K`:

\[
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
\]

| Symbol | Role in plain language |
|---|---|
| \(Q\) | “What am I looking for?” (from the current token) |
| \(K\) | “What do I contain?” (from every token being looked at) |
| \(V\) | “What information do I pass if selected?” |
| \(d_k\) | Key dimension (64 in mT5-base); scaling stabilizes softmax |
| softmax | Turns scores into positive weights that sum to 1 |

**Intuition:** if a decoder token representing “symptoms” has a query similar to encoder keys for a sentence about fever, that sentence’s value vectors get high weight in the next representation.

### 4.5 Multi-head attention

Instead of one attention distribution, mT5 runs **several heads in parallel** (`num_heads = 12`). Each head has its own projections:

\[
\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)W^O
\]

**Why multiple heads?**

- one head may track syntactic agreement;
- another may track medical entities;
- another may track section-level topic.

Empirically, multi-head attention improves expressiveness without making each head very wide (`d_kv = 64` per head).

### 4.6 Self-attention vs cross-attention vs causal attention

These three appear inside mT5 and matter for oral exams:

| Attention type | Where | What attends to what | Masking |
|---|---|---|---|
| **Encoder self-attention** | Encoder layers | Every input token ↔ every input token | Usually full (bidirectional) |
| **Decoder masked self-attention** | Decoder layers | Output token ↔ **previous** output tokens only | **Causal mask** so the model cannot cheat by seeing future answer words during training |
| **Cross-attention** | Decoder layers | Output token queries ↔ **encoder** keys/values | Lets the generator read the article or question encoding |

Without cross-attention, the decoder would generate from its own history only and could not condition on the article/question. Without causal masking, teacher-forced training would leak future tokens.

### 4.7 Encoder–decoder stack used by mT5

```text
 INPUT IDS  (e.g. "summarize: <article>" or "answer: <question>")
      │
      ▼
 ┌──────────── Encoder (×12) ────────────┐
 │ self-attention (bidirectional)         │
 │ gated-GELU feed-forward                │
 └─────────────────┬──────────────────────┘
                   │ encoder hidden states
                   ▼
 ┌──────────── Decoder (×12) ────────────┐
 │ masked self-attention (causal)         │
 │ cross-attention to encoder states      │
 │ gated-GELU feed-forward                │
 └─────────────────┬──────────────────────┘
                   │
                   ▼
            vocab logits → next token
```

Config confirms: `is_encoder_decoder = true`, `architectures = ["MT5ForConditionalGeneration"]`.

### 4.8 Feed-forward layers, residuals, and layer normalization

After attention, each layer applies a position-wise **feed-forward network**. mT5 uses a **gated-GELU** projection (`feed_forward_proj = "gated-gelu"`, `d_ff = 2048`).

**Residual connections** add the block input back to its output; **layer normalization** stabilizes deep stacks (`layer_norm_epsilon = 1e-6`). **Dropout** (`0.1`) reduces overfitting during both pretraining and fine-tuning.

### 4.9 How attention supports summarization

For an input `summarize: <long article>`:

1. Encoder self-attention builds a contextual memory of the whole (truncated) article—who did what, which disease, which numbers.
2. While generating the summary, decoder cross-attention repeatedly **selects** salient encoder positions (often lead sentences and key entities).
3. Causal self-attention in the decoder keeps the summary coherent word-by-word in Amharic.

Abstractive summarization is therefore not “copy the first sentence” by force; attention *can* copy when useful, but the LM head can also paraphrase. Our ROUGE results show improvement over a pure first-sentence baseline, which is consistent with learned attention-driven abstraction (while error analysis still shows factual mistakes).

### 4.10 How attention supports question answering

For an input `answer: <question>`:

1. Encoder self-attention contextualizes the question tokens (question type cues, disease names, care-seeking phrasing).
2. Decoder cross-attention focuses on those encoded question states while producing a long answer.
3. Because this project does **not** concatenate a retrieved evidence document into the input, the decoder relies heavily on **parametric knowledge** stored in the fine-tuned weights—attention still aligns answer tokens to the question, but cannot “point” to an external passage that was never provided.

That is why many QA errors are **off-topic** or **wrong fact** in the manual sample: attention routes information well structurally, but the factual content may be hallucinated.

### 4.11 Why we fine-tune instead of training from scratch

Training a 12×12 Transformer with a 250k vocabulary from scratch needs enormous text and compute. Fine-tuning starts from **mT5 pretraining** (massively multilingual text-to-text), then specializes on ~7.3k Amharic multitask examples. Attention patterns and Amharic subwords already exist; fine-tuning reshapes them toward medical summarization and QA prefixes.

---

## 5. How summarization works in this project

### 5.1 Task definition (abstractive vs extractive)

| Type | Definition | In this project |
|---|---|---|
| Extractive | Select and copy sentences from the source | Used only as **baseline** (first sentence) |
| Abstractive | Generate new wording that may paraphrase | **Main model** (fine-tuned mT5) |

### 5.2 Input/output format

From `build_multitask.py`:

```json
{
  "task": "summarize",
  "input": "summarize: <normalized article text>",
  "target": "<normalized reference summary>"
}
```

The literal prefix `summarize:` is part of the T5/mT5 text-to-text interface. It tells the shared model which behavior to run, analogous to a soft task ID.

Supervised pairs come primarily from **Amharic XL-Sum** after cleaning (`sum_train/validation/test.jsonl` → multitask files).

### 5.3 Inference-time generation flow

Implemented in `src/05_eval/rouge_eval.py`:

1. Load tokenizer + `MT5ForConditionalGeneration` from `models/mt5-amharic-medical/`.
2. Take test rows with `task == "summarize"`.
3. Encode `input` with truncation/padding at **512** tokens.
4. Call `model.generate(...)` with beam search.
5. Decode token IDs back to Amharic text.
6. Compare prediction vs `target` with Amharic-aware ROUGE.

Inside the network, each generated token is chosen from the softmax over the vocabulary, conditioned on encoder states via **cross-attention**.

### 5.4 Truncation and the “lead bias” of news-style text

XL-Sum articles are long: training median input ≈ **322.5 words**, which is roughly **~1,080 mT5 tokens**. The trainer uses `max_in = 512`, so only about the first ~150 words survive. For many news articles, the opening carries the main event; that makes truncation *acceptable for a student baseline*, but it can drop later clinical details. This tradeoff should be stated explicitly in reports.

### 5.5 Decoding choices (beams, repetition control)

| Setting | Value | Purpose |
|---|---|---|
| `num_beams` | 4 | Explore multiple candidate summaries |
| `max_new_tokens` | 128 | Enough for short XL-Sum-style summaries (median ~19 words) |
| `no_repeat_ngram_size` | 3 | Reduce looping phrases common in neural generation |
| `early_stopping` | True | Stop when all beams finish |

### 5.6 Baseline used for comparison

`lead1()` takes the article body after the `summarize:` prefix and splits on Ethiopic/Latin sentence end markers, keeping the **first sentence**. If the fine-tuned model cannot beat this cheap baseline, attention-based abstraction is not buying much. In the checked-in results, fine-tuned mT5 **does** beat lead-1 on ROUGE-1/2/L.

---

## 6. How question answering works in this project

### 6.1 Task definition (generative QA)

The model receives a question and must **generate** a free-form Amharic answer. This is closer to “essay-style” medical FAQ answering than to extractive span selection (SQuAD-style start/end pointers).

### 6.2 Input/output format and question types

```json
{
  "task": "answer",
  "input": "answer: <normalized question>",
  "target": "<normalized answer>",
  "qtype": "<question type from AmharicHQA>"
}
```

`qtype` is preserved for analysis (error script groups ROUGE-L by question type) but is not required as a separate model input beyond what appears in the question text itself.

### 6.3 Inference-time generation flow

Same generator as summarization, with task-specific length:

1. Filter test rows with `task == "answer"`.
2. Encode `answer: ...` (still max 512 input tokens; questions are short—median ~7 words).
3. Generate with `max_new_tokens = 256`, beams = 4, no-repeat trigrams.
4. Score with the same Amharic ROUGE tokenizer.

Attention path: question → encoder self-attention → decoder cross-attention while producing each answer token.

### 6.4 Differences from retrieval-augmented QA

| Setup | Input to encoder | Factual grounding |
|---|---|---|
| **This project** | Question only | Mostly model parameters (memory) |
| RAG-style future system | Question + retrieved MoH/hospital passages | Can attend to evidence via cross-attention |

Scraped MoH/hospital text is valuable as domain language and tokenizer data, but the current QA fine-tune does **not** concatenate those documents into each training example.

### 6.5 Length challenges for long Amharic answers

AmharicHQA answers are long: training median ≈ **89 words**, test median ≈ **101**, maxima over **1,000** words. Training uses `max_out = 384` target tokens; evaluation generates up to **256** new tokens. Very long gold answers will be truncated in both supervision and metrics, which partially explains lower QA ROUGE.

---

## 7. Data sources

All counts below are taken from files present on **`main`**.

### 7.1 Ethiopian Ministry of Health pages

| Attribute | Detail |
|---|---|
| Purpose | Public-health Amharic prose for domain language |
| URL list | `data/raw/urls.txt` — **371** URLs |
| Collection notes | Earlier paginated MoH crawler remains in comments inside `src/01_collect/raw.py` |
| Extraction | `src/01_collect/text.py` using Trafilatura |
| Raw output | `data/raw/raw_moh.jsonl` — **371** pages |
| Quality check | `src/01_collect/check.py` reports page count and Geʽez-ratio “mostly Amharic” subset |

**Why:** Official advisories contribute terminology (outbreaks, prevention, care pathways) that general news may under-represent.

### 7.2 Ethio Tebib Hospital website

| Attribute | Detail |
|---|---|
| Purpose | Hospital-facing Amharic web content |
| URL discovery | Sitemap walk in `raw.py` → `urls1.txt` (**315** URLs) |
| Extraction | `private_text.py` (HTTP + Trafilatura) |
| Raw output | `data/raw/raw_private.jsonl` — **314** pages |

**Why:** Complements MoH with patient-oriented hospital site language.

### 7.3 Amharic XL-Sum (summarization pairs)

| Attribute | Detail |
|---|---|
| Purpose | Supervised abstractive summarization |
| Loader | `src/01_collect/xl_sum.py` from `csebuetnlp/xlsum` Amharic parquet |
| Raw | Train **5,761** · Val **719** · Test **719** |
| Cleaned | Train **5,756** · Val **719** · Test **718** |

**Why:** Large, standard summarization benchmark with article–summary pairs; avoids hand-writing thousands of summaries.

### 7.4 AmharicHQA (QA pairs)

| Attribute | Detail |
|---|---|
| Purpose | Supervised generative QA |
| File | `data/raw/AmharicHQA.xlsx` |
| Columns used | question type, question, answer |
| Before filter | **2,051** rows (script log) |
| After filter/split | Train **1,615** · Val **197** · Test **206** (total **2,018**) |

**Why:** Provides Amharic medical/health Q–A supervision aligned with the course goal.

### 7.5 Why this data mix was chosen

| Need | Source |
|---|---|
| Labeled summaries at scale | XL-Sum |
| Labeled answers at scale | AmharicHQA |
| Extra in-domain Amharic health text | MoH + hospital scrape |
| Avoid fabricating clinical answers | Prefer existing QA dataset |

---

## 8. Data processing pipeline

### 8.1 Shared Amharic normalization

Module: `src/02_clean/normalize_amharic.py` (functions reused by XL-Sum and QA prep).

| Step | Mechanism | Why it matters |
|---|---|---|
| Unicode NFC | `unicodedata.normalize("NFC")` | Same visible syllable → same code point sequence |
| Remove zero-width / BOM | Strip U+200B/C/D, FEFF | Hidden characters create false “different” strings |
| Strip HTML | Tag regex | Scrapes leave markup crumbs |
| Strip URLs / emails / phones | Regexes | Noise; privacy; length |
| Fidel homophone folding | Map ሐ/ኀ→ሀ, ሠ→ሰ, ዐ→አ, ፀ→ጸ across 7 orders | Standardize common Amharic spelling variants |
| Punctuation normalization | Quotes, repeated `።፧…`, Ethiopic separators | Reduce superficial variation |
| Geʽez ratio | Ethiopic letters / all letters | Language ID proxy for filtering |

### 8.2 Cleaning scraped health documents

Same script’s `main()` over `raw_moh.jsonl` + `raw_private.jsonl`:

| Step | Rule | Why |
|---|---|---|
| Line filter | Keep lines with Geʽez ratio ≥ **0.7** | Drop English chrome / menus |
| Line dedupe | MD5 per line | Remove repeated headers/footers |
| Document length | ≥ **20** words | Drop failed extractions |
| Document dedupe | MD5 on full text | Unique pages only |
| Sentence export | Split on `።፧!?`, keep ≥3-word Amharic sentences | Corpus for BPE |

**Result on main:** **125** cleaned documents · **567** sentences.

### 8.3 Preparing XL-Sum for summarization

Script: `prepare_xlsum.py`

| Rule | Threshold | Why |
|---|---|---|
| Normalize article/summary | shared normalizer | Consistency with scraped text |
| Amharic gate | ratio ≥ 0.7 on text and summary | Keep Amharic-dominant pairs |
| Minimum article length | ≥ 30 words | Usable summarization supervision |
| Splits | preserve XL-Sum train/val/test | Comparable to literature splits |

### 8.4 Preparing AmharicHQA for QA

Script: `prepare_qa.py`

| Rule | Detail | Why |
|---|---|---|
| Answer length | ≥ 5 words | Skip tiny targets |
| Question Amharic-ness | Geʽez ratio ≥ 0.4 | Short questions may include digits/Latin |
| Answer Amharic-ness | Geʽez ratio ≥ 0.7 | Answers must be clearly Amharic |
| Deduplicate | unique (question, answer) | Avoid overweighting |
| Group by question | all answers for one question stay together | **Leakage control** across splits |
| Split | 80/10/10 on groups, `Random(42)` | Reproducible |

### 8.5 Building the multitask training files

Script: `build_multitask.py`

- Maps summaries → `summarize:` examples.
- Maps QA → `answer:` examples (keeps `qtype`).
- Shuffles **train** with seed 42; leaves val/test unshuffled for stable analysis.
- Writes `multitask_{train,validation,test}.jsonl` and `data/stats/dataset_stats.json`.

This is the file consumed by `finetune_mt5.py` and by ROUGE evaluation.

---

## 9. Dataset statistics

### 9.1 Raw vs cleaned counts

| Resource | Raw (approx.) | Cleaned / kept |
|---|---:|---:|
| MoH pages | 371 | part of 125 docs combined |
| Hospital pages | 314 | part of 125 docs combined |
| Cleaned health docs | — | **125** docs · **567** sentences |
| XL-Sum train/val/test | 5761 / 719 / 719 | 5756 / 719 / 718 |
| AmharicHQA | 2051 rows | 2018 pairs → 1615 / 197 / 206 |

### 9.2 Multitask split sizes

| Split | Summarize | Answer | Total |
|---|---:|---:|---:|
| Train | 5,756 | 1,615 | **7,371** |
| Validation | 719 | 197 | **916** |
| Test | 718 | 206 | **924** |

### 9.3 Length distributions and modeling consequences

From `dataset_stats.json`:

| Split | Task | Input median words | Target median words |
|---|---|---:|---:|
| Train | summarize | 322.5 | 19 |
| Train | answer | 7 | 89 |
| Test | summarize | 286 | 18 |
| Test | answer | 7.5 | 101 |

Consequences already reflected in code: `max_in=512`, `max_out=384`, generate 128 vs 256 new tokens by task.

---

## 10. Tokenization

### 10.1 Role of tokenization

Tokenization is the bridge between Amharic Unicode text and the Transformer’s embedding table. Bad tokenization inflates sequence length (more GPU memory) or raises unknown-token rates.

### 10.2 Custom Amharic BPE experiment

| Item | Detail |
|---|---|
| Script | `train_bpe.py` |
| Algorithm | Byte-Pair Encoding |
| Vocab | 16,000 + special tokens `<pad> </s> <unk>` |
| Normalizer | NFC |
| Data | cleaned sentences/docs + **training** sum/QA text |
| Artifact | `tokenizer/amharic_bpe.json` |

Purpose: measure Amharic-specific compression—**not** to replace mT5’s embedding matrix.

### 10.3 mT5 SentencePiece tokenizer (used by the model)

Fine-tuning **must** keep the pretrained tokenizer. Replacing it with 16k BPE would misalign embedding rows and destroy pretrained knowledge.

### 10.4 Comparison results and interpretation

From `results/tokenizer_comparison.csv` (~2,000 validation passages, 271,875 words):

| Tokenizer | Vocab | Tokens / word | UNK rate |
|---|---:|---:|---:|
| Custom BPE (16k) | 16,000 | **1.553** | ~0.002% |
| mT5-base | 250,100 | **3.356** | ~0.001% |

Custom BPE is more compact; mT5 is still required for fine-tuning. Token efficiency ≠ summary/QA quality.

---

## 11. Model architecture (mT5-base fine-tune)

### 11.1 Pretrained vs from-scratch decision

| Approach | Used? | Reason |
|---|---|---|
| Train Transformer from scratch | **No** | Too little Amharic labeled data / compute |
| Fine-tune `google/mt5-base` | **Yes** | Multilingual pretrained weights + text-to-text API |

Checkpoint class: `MT5ForConditionalGeneration`.

### 11.2 Why mT5 was selected

- Amharic included in mT5-style multilingual pretraining.
- Native multitask prefixes.
- Encoder–decoder suitable for both summarization and generative QA.
- `base` size is trainable on a single Kaggle GPU with checkpointing.

### 11.3 Exact architectural hyperparameters

From `models/mt5-amharic-medical/config.json` on main:

| Hyperparameter | Value |
|---|---|
| `d_model` | 768 |
| `d_ff` | 2048 |
| `d_kv` | 64 |
| `num_heads` | 12 |
| `num_layers` (encoder) | 12 |
| `num_decoder_layers` | 12 |
| Activation | gated-GELU |
| Dropout | 0.1 |
| Vocab size | 250,112 |
| Relative attention buckets | 32 (max distance 128) |
| Tie word embeddings | true |
| Pad / EOS / decoder_start | 0 / 1 / 0 |

These numbers are what you should cite when describing “our Transformer.”

### 11.4 Text-to-text multitask formulation

One set of weights; behavior selected by prefix strings. This is the T5 design pattern applied to Amharic medical NLP.

### 11.5 What fine-tuning updates

All (or effectively all) model parameters are updated with Adafactor under the defaults in `finetune_mt5.py`. No custom task heads were added beyond the standard LM head. `requirements.txt` lists optional LoRA/bitsandbytes, but the checked-in trainer path is full fine-tuning with gradient checkpointing.

---

## 12. Kaggle training workflow (step by step)

This section documents the **practical Kaggle procedure** aligned with `finetune_mt5.py`, evaluation scripts, and the project’s Kaggle-oriented workflow.

### 12.1 Why Kaggle

| Reason | Detail |
|---|---|
| Free GPU access | Needed for mT5-base fine-tuning |
| Persistent datasets | Project zip/dataset can be attached across sessions |
| Notebook reproducibility | Cells document installs + commands for graders |

### 12.2 Account and notebook setup

1. Create or sign in to a Kaggle account.
2. Open **Code → New Notebook**.
3. In notebook settings, set language to **Python**.
4. Enable **Internet** if you must download `google/mt5-base` and packages on first run.
5. Keep the notebook private until your team decides otherwise.

### 12.3 GPU and package installation

1. **Settings → Accelerator → GPU** (T4/P100 depending on availability).
2. Verify:

```python
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
```

3. Install dependencies (match `requirements.txt` as closely as the image allows), for example:

```bash
pip install -q transformers datasets accelerate sentencepiece protobuf rouge-score
```

4. **Do not enable fp16** for this project’s trainer defaults: the script explicitly disables fp16/bf16 because mT5 fine-tuning produced **NaN losses** in fp16 in the authors’ setup.

### 12.4 Uploading or mounting the project data

You need at least:

- `data/clean/multitask_train.jsonl`
- `data/clean/multitask_validation.jsonl`
- `data/clean/multitask_test.jsonl` (for later eval)
- training script `src/04_train/finetune_mt5.py`
- optionally the whole repo for cleaning/eval scripts

Typical approaches:

1. **Upload a Dataset** on Kaggle containing the repo (or at least `data/clean` + scripts), then **Add data** to the notebook.
2. Or upload a zip and unzip in the first cell:

```bash
unzip -q /kaggle/input/your-dataset/project.zip -d /kaggle/working/project
```

Set `ROOT` to that folder in later commands (`--root`).

### 12.5 Smoke test before the full run

Always validate the pipeline on a tiny subset:

```bash
python src/04_train/finetune_mt5.py \
  --root /kaggle/working/project \
  --max_train 64 \
  --epochs 1 \
  --out /kaggle/working/mt5-smoke
```

Confirm:

- datasets load;
- tokenization runs;
- one epoch completes without NaNs;
- files appear under the output directory.

### 12.6 Full fine-tuning command and settings

```bash
python src/04_train/finetune_mt5.py \
  --root /kaggle/working/project \
  --model google/mt5-base \
  --epochs 3 \
  --lr 5e-4 \
  --batch 2 \
  --accum 8 \
  --max_in 512 \
  --max_out 384 \
  --out /kaggle/working/mt5-amharic-medical \
  --final /kaggle/working/mt5-amharic-medical-final
```

| Flag | Meaning in Kaggle practice |
|---|---|
| `--batch 2` + `--accum 8` | Effective batch 16 under memory limits |
| `--max_in 512` | Fits GPU; truncates long articles |
| `--max_out 384` | Allows longer QA targets than a 128 cap |
| `optim=adafactor` (in script) | Memory-friendly for T5-family |
| `gradient_checkpointing=True` | Essential on 16 GB-class GPUs |
| `--resume` | Continue after Kaggle session reconnect if checkpoints remain |

### 12.7 Monitoring loss and checkpoints

- The Hugging Face `Seq2SeqTrainer` logs every 25 steps.
- Evaluation runs **each epoch** (`eval_strategy="epoch"`).
- Checkpoints save each epoch; `save_total_limit` keeps disk under control (each checkpoint is large, on the order of ~2.4 GB as noted in the script comments).
- After training, `results/training_log.json` is written (checked-in copy on main shows ~3 epochs, 1383 steps, final `eval_loss ≈ 1.89`).

### 12.8 Saving the final model so it survives session reset

Kaggle `/kaggle/working` can be wiped when the session ends unless you persist artifacts:

1. Use `--final` to write a clean final copy.
2. **Notebook → Save Version → Quick Save / Save & Run All** after exporting.
3. Or zip the model directory and **Upload as a new Kaggle Dataset** for evaluation notebooks:

```bash
cd /kaggle/working && zip -r mt5-amharic-medical.zip mt5-amharic-medical-final
```

Also save tokenizer files (`tokenizer.save_pretrained`)—the script already does this.

### 12.9 Running evaluation on Kaggle

Attach the trained model dataset and project data, enable GPU, then:

```bash
python src/05_eval/rouge_eval.py \
  --root /kaggle/working/project \
  --model_dir /kaggle/working/mt5-amharic-medical-final \
  --limit 20
```

Remove `--limit` for the full test set (718 summaries + 206 answers). Then:

```bash
python src/05_eval/error_analysis.py --root /kaggle/working/project --n 15
```

Download `results/rouge_scores.csv`, `predictions_test.jsonl`, and `error_analysis_sample.csv` for the report.

### 12.10 Optional quantization step

On a machine with `ctranslate2` installed (can be Kaggle if build succeeds):

```bash
python src/export/quantize.py --root /kaggle/working/project --n 100
```

This writes an int8 CTranslate2 model and a comparison CSV (size, speed, ROUGE-L sample).

### 12.11 Practical tips and failure modes

| Problem | Likely cause | Mitigation |
|---|---|---|
| CUDA OOM | batch/seq too large | lower `--batch`, keep checkpointing, shorten `--max_in` |
| NaN loss | fp16 instability with mT5 | keep fp32 as in script |
| Session timeout | Kaggle limit | `--resume`, save checkpoints often, persist dataset |
| Slow first run | model download | enable internet once; cache model in a dataset |
| ROUGE = 0 weirdness | default Latin tokenizer | use project’s AmharicTok in `rouge_eval.py` |

---

## 13. Training methodology (algorithmic detail)

### 13.1 Loss function

Training minimizes token-level cross-entropy (negative log-likelihood) of the gold target under teacher forcing. Padding positions are marked `-100` so they do not contribute to the loss (`DataCollatorForSeq2Seq`).

### 13.2 Optimizer and learning-rate schedule

- **Adafactor** with learning rate `5e-4`.
- Linear warmup for ~5% of total updates.
- Three epochs over 7,371 training examples.

Adafactor is a standard choice for T5/mT5 fine-tuning because it reduces optimizer-state memory versus AdamW.

### 13.3 Batching, accumulation, and memory tricks

| Technique | Setting | Effect |
|---|---|---|
| Micro-batch | 2 | Fits activations for long sequences |
| Accumulation | 8 | Stabilizes updates (effective batch 16) |
| Gradient checkpointing | on | Recompute activations instead of storing all |
| `use_cache=False` | on | Compatible with checkpointing |

### 13.4 Checked-in training log summary

From `results/training_log.json` on main:

| Metric | Value |
|---|---|
| Steps | 1,383 |
| Epochs | 3.0 |
| Mean train loss | ≈ 22.34 (starts very high, ends ~16.5) |
| Final eval loss | ≈ **1.887** |
| Runtime | ≈ 7,353 seconds |

Early Adafactor + mT5 logged losses can look large; the important trend is decreasing train loss and a finite, improving eval loss without NaNs.

---

## 14. Evaluation

### 14.1 Why ROUGE and why Amharic-aware tokenization

ROUGE measures n-gram overlap between prediction and reference. Standard ROUGE tokenizers assume Latin whitespace/punctuation and can **delete Geʽez letters**. This project’s `AmharicTok` splits on whitespace and Ethiopic punctuation (`።፣፤…`), preserving Amharic tokens.

ROUGE does **not** measure medical factuality; it is a surface overlap metric used with a human error study.

### 14.2 Evaluation protocol

1. Generate on all (or limited) test multitask rows.
2. Score summarize and answer separately.
3. Add lead-1 baseline for summarization only.
4. Save CSV + JSONL predictions.

### 14.3 Quantitative results

From `results/rouge_scores.csv` (F1 × 100):

| Task | System | N | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---:|---:|---:|---:|
| summarize | Fine-tuned mT5 | 718 | **16.32** | **6.13** | **14.75** |
| summarize | Baseline: first sentence | 718 | 11.56 | 3.53 | 10.23 |
| answer | Fine-tuned mT5 | 206 | 10.55 | 2.94 | 8.52 |

### 14.4 How to read the scores

- Summarization beats lead-1 → model learns more than copying sentence one.
- Absolute scores are modest → expected for Amharic generation, truncation, and domain shift.
- QA < summarization → long answers, no retrieved context, harder free-form generation.

---

## 15. Error analysis

### 15.1 Automatic diagnostics

`error_analysis.py` reports:

- median prediction/reference lengths;
- count of very short predictions;
- trigram repetition loops;
- for summarization, fraction of prediction words also in the article;
- for QA, mean ROUGE-L by `qtype`.

### 15.2 Manual labeling scheme

Labels used in `data/label.py` / labeled CSV:

`faithful` · `missing info` · `wrong fact` · `copy` · `off-topic` · (schema also allows `repetition` / `other`).

### 15.3 Labeled sample outcomes

30 manually labeled examples (15 + 15):

| Task | Dominant issues |
|---|---|
| Summarize | **wrong fact** (9/15); some faithful (3), missing info (2), copy (1) |
| Answer | **off-topic** (7/15) and **wrong fact** (6/15); missing info (2) |

These results must be emphasized in any demo: fluent Amharic ≠ safe medical content.

---

## 16. Export and quantization

`src/export/quantize.py` converts the fine-tuned Hugging Face model to **CTranslate2 int8**, saves the tokenizer beside it, and optionally compares:

- disk size (MB);
- seconds per summary;
- ROUGE-L on up to N summarization test examples.

Goal: lighter CPU-friendly inference for demos—not higher accuracy.

---

## 17. Repository structure

```text
.
├── data/
│   ├── raw/                  # urls, scrapes, XL-Sum, AmharicHQA.xlsx
│   ├── clean/                # sum_*, qa_*, multitask_*, clean_amharic*
│   ├── stats/dataset_stats.json
│   └── label.py
├── docs/PROJECT_DOCUMENTATION.md
├── models/mt5-amharic-medical/   # config + tokenizer; weights may be external
├── results/                      # ROUGE, preds, logs, error labels, tokenizer CSV
├── src/
│   ├── 01_collect/
│   ├── 02_clean/
│   ├── 03_tokenizer/
│   ├── 04_train/finetune_mt5.py
│   ├── 05_eval/
│   ├── 06_export/   # scaffold
│   ├── 07_app/      # scaffold
│   └── export/quantize.py
├── tokenizer/amharic_bpe.json
├── requirements.txt
└── README.md
```

---

## 18. Reproducibility checklist

```bash
python -m pip install -r requirements.txt
python src/02_clean/normalize_amharic.py
python src/02_clean/prepare_xlsum.py
python src/02_clean/prepare_qa.py
python src/02_clean/build_multitask.py
python src/03_tokenizer/train_bpe.py
python src/03_tokenizer/compare_tokenizers.py
python src/04_train/finetune_mt5.py --root . --max_train 64 --epochs 1   # smoke
python src/04_train/finetune_mt5.py --root .                              # full
python src/05_eval/rouge_eval.py --root . --model_dir models/mt5-amharic-medical
python src/05_eval/error_analysis.py --root . --n 15
python src/export/quantize.py --root . --n 100                            # optional
```

Seeds: **42** (data/train), **7** (error sample), **1** (tokenizer comparison sample).

---

## 19. Limitations and future work

| Limitation | Impact | Future direction |
|---|---|---|
| 512-token input cap | Drops late article content | Long-context models; chunk-and-merge summarization |
| QA without retrieved passages | Hallucinated / off-topic answers | RAG over MoH + hospital corpus with cross-attention over evidence |
| ROUGE-only automatic metric | Misses factual errors | Factuality metrics; larger human eval |
| Custom BPE unused in final model | Misses tighter Amharic encoding | Vocabulary adaptation research |
| App scaffold empty | No production UI | Gradio/FastAPI on quantized model |
| Medical safety unproven | Cannot deploy clinically | Expert review protocols; refusal for diagnosis requests |

---

## 20. Ethical and licensing notes

- Treat all model outputs as **untrusted**.
- Respect website terms and dataset licenses (XL-Sum, AmharicHQA, MoH/hospital pages).
- Do not fine-tune on private identifiable patient records without ethics approval.
- When publishing, cite mT5, XL-Sum, AmharicHQA, and this repository.

---

## 21. Glossary

| Term | Meaning |
|---|---|
| Transformer | Neural architecture built from attention + feed-forward blocks |
| Self-attention | Tokens in one sequence attend to each other |
| Cross-attention | Decoder queries attend to encoder states |
| Causal mask | Prevents attending to future output tokens |
| Multi-head attention | Parallel attention heads with different projections |
| mT5 | Multilingual T5 encoder–decoder LM |
| Abstractive summary | Generated paraphrase, not only copied sentences |
| ROUGE | N-gram overlap metric for generated text |
| Adafactor | Memory-efficient optimizer used in fine-tuning |
| BPE | Byte-Pair Encoding subword algorithm |
| Kaggle | Cloud notebook platform used for GPU training |

---

## 22. References

1. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
2. Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5), JMLR 2020.
3. Xue et al., *mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer*, NAACL 2021. [`google/mt5-base`](https://huggingface.co/google/mt5-base)
4. Hasan et al., *XL-Sum*, Findings of ACL 2021. [`csebuetnlp/xlsum`](https://huggingface.co/datasets/csebuetnlp/xlsum)
5. Lin, *ROUGE*, ACL Workshop 2004.
6. AmharicHQA original authors/release (cite when publishing; data file `AmharicHQA.xlsx`).
7. Trafilatura documentation; CTranslate2 documentation; Hugging Face Transformers `Seq2SeqTrainer` docs.

---

## Document control

| Item | Value |
|---|---|
| Path | `docs/PROJECT_DOCUMENTATION.md` |
| Source of truth for facts | Repository **`main`** (scripts, stats, logs, configs, results) |
| Audience | Instructors, teammates, PR reviewers |
| Edition | Full (Transformers/attention + Kaggle steps + task deep-dives) |

*End of documentation.*
