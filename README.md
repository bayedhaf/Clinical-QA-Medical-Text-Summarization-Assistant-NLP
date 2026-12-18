# Amharic Clinical Question Answering and Summarization

An academic natural language processing project for preparing Amharic medical and
health-related text for two language tasks: article summarization and question
answering. The repository currently focuses on collecting source material,
normalizing Amharic text, preparing reproducible dataset splits, and comparing a
custom byte-pair encoding (BPE) tokenizer with the mT5 tokenizer.

> **Project status:** The repository contains data preparation and tokenizer
> experiments, plus an experimental Kaggle Notebook for full mT5-base
> fine-tuning. The notebook is a research baseline, not a clinically validated
> system. A general inference application, formal task-quality evaluation,
> quantization, and deployment are not implemented.

## Project goals

- Prepare Amharic health articles and question-answer examples for NLP research.
- Normalize common Amharic orthographic variants and remove noisy or irrelevant
  text.
- Create train, validation, and test datasets for summarization and question
  answering.
- Combine both tasks into a multitask JSONL format for the experimental
  sequence-to-sequence fine-tuning notebook.
- Compare the token counts of a project-trained Amharic BPE tokenizer and the
  pretrained mT5 tokenizer.

This is a research prototype, not a medical product. It does not provide
validated medical advice or replace a qualified health professional.

## What is implemented

| Area | Current implementation |
|---|---|
| Source collection | Scripts for retrieving URLs and text from public health websites, and downloading the Amharic XL-Sum dataset |
| Text normalization | Unicode NFC normalization, selected Fidel homophone mapping, removal of URLs, emails, phone numbers, HTML tags and zero-width characters, and filtering of non-Amharic text |
| Dataset preparation | Cleaned article-summary and question-answer datasets with train, validation, and test splits |
| Multitask data | JSONL records with `summarize:` and `answer:` task prefixes |
| Tokenization | A custom 16,000-token BPE tokenizer and a comparison script for custom BPE versus mT5 |
| Kaggle training | An experimental full fine-tuning notebook for mT5-base using the prepared multitask JSONL files |

The notebook reports validation and test loss and displays a few generated
examples; it does not implement a formal Amharic ROUGE evaluation. The repository
does not include a standalone training script, general inference application,
model export, or deployment workflow. Although `requirements.txt` lists some
packages intended for possible future stages, their presence does not mean those
stages are available.

## Repository layout

```text
.
├── data/
│   ├── raw/                    # Source datasets and collected text
│   ├── clean/                  # Normalized datasets and task splits
│   └── stats/                  # Dataset length and example-count statistics
├── notebooks/
│   └── kaggle_mt5_training.ipynb # Experimental Kaggle training workflow
├── results/
│   └── tokenizer_comparison.csv
├── src/
│   ├── 01_collect/             # Source and dataset collection scripts
│   ├── 02_clean/               # Normalization and dataset preparation
│   └── 03_tokenizer/           # BPE training and tokenizer comparison
├── tokenizer/
│   └── amharic_bpe.json        # Saved custom BPE tokenizer
├── requirements.txt
└── README.md
```

### Main scripts

| Script | Purpose |
|---|---|
| `src/01_collect/raw.py` | Retrieves URLs from the ethiotebibhospital.com sitemap. Its earlier Ministry of Health crawler is commented out. |
| `src/01_collect/private_text.py` | Fetches URLs from `urls1.txt` and extracts page text with Trafilatura. |
| `src/01_collect/text.py` | Extracts page text from URLs in `urls.txt` using Trafilatura. |
| `src/01_collect/xl_sum.py` | Loads the Amharic XL-Sum dataset from Hugging Face and writes its raw splits. |
| `src/01_collect/check.py` | Reports the size and Amharic-language ratio of `raw_moh.jsonl`. |
| `src/02_clean/normalize_amharic.py` | Normalizes and deduplicates collected Amharic text; writes cleaned documents and sentences. |
| `src/02_clean/prepare_xlsum.py` | Normalizes XL-Sum article-summary records and writes cleaned splits. |
| `src/02_clean/prepare_qa.py` | Normalizes, filters, deduplicates, and splits the AmharicHQA question-answer data. |
| `src/02_clean/build_multitask.py` | Combines summary and QA splits into task-prefixed multitask JSONL files and writes statistics. |
| `src/03_tokenizer/train_bpe.py` | Trains and saves a 16,000-token BPE tokenizer. |
| `src/03_tokenizer/compare_tokenizers.py` | Compares custom BPE and mT5 tokenization on validation text and writes a CSV snapshot. |

Some collection scripts read and write files relative to the current working
directory, rather than locating the repository root. Check their expected input
and output paths before running them; the cleaning and tokenizer scripts resolve
their paths from the repository location.

## Data and processing

### Sources

- **Amharic health and medical pages:** collected from public websites including
  the Ethiopian Ministry of Health and ethiotebibhospital.com.
- **Amharic XL-Sum:** article and summary examples from
  `csebuetnlp/xlsum` for the summarization task.
- **AmharicHQA:** question-answer examples supplied as
  `data/raw/AmharicHQA.xlsx`.

The raw and cleaned files are included in this repository. Before reusing or
redistributing any source data, check the terms and permissions of the original
sources.

### Cleaning and splits

The normalization utilities apply Unicode NFC normalization, map selected
Fidel homophones to a common form, remove URLs, emails, phone numbers, HTML tags
and zero-width characters, and standardize selected punctuation. The collected
document pipeline also filters lines with a low proportion of Ethiopic
characters and removes duplicate lines and documents.

The XL-Sum preparation script keeps records with sufficiently Amharic text and
summaries and an article of at least 30 words. The QA preparation script filters
short answers and low-Amharic-content questions or answers, removes duplicate
question-answer pairs, and groups identical questions so they do not cross
dataset splits. Split generation uses a fixed random seed.

`build_multitask.py` produces records in this general format:

```json
{"task":"summarize","input":"summarize: <article text>","target":"<summary>"}
{"task":"answer","input":"answer: <question>","target":"<answer>","qtype":"<question type>"}
```

The checked-in statistics report 5,756 / 719 / 718 summarization examples and
1,615 / 197 / 206 QA examples in the train / validation / test splits,
respectively. These counts describe the current generated files and may change
if the source data or preprocessing changes.

## Setup

Use Python with `pip`. From the repository root, install the declared
dependencies:

```bash
python -m pip install -r requirements.txt
```

The dependency list includes packages for planned model-training and deployment
work. Some optional packages, such as `bitsandbytes`, may require a compatible
Linux and GPU environment.

## Rebuild the prepared data

Ensure the raw files are present under `data/raw/`, then run these commands from
the repository root:

```bash
python src/02_clean/normalize_amharic.py
python src/02_clean/prepare_xlsum.py
python src/02_clean/prepare_qa.py
python src/02_clean/build_multitask.py
```

The scripts write cleaned documents, sentences, task splits, multitask splits,
and dataset statistics under `data/clean/` and `data/stats/`.

## Train and compare tokenizers

After preparing the cleaned data, train the custom BPE tokenizer:

```bash
python src/03_tokenizer/train_bpe.py
```

The script saves `tokenizer/amharic_bpe.json`. It reads the unpartitioned
`clean_amharic.jsonl` and `clean_sentences.txt` as well as the training splits.
Consequently, the tokenizer corpus is not limited strictly to the task training
splits; take this into account if adapting the pipeline for leakage-sensitive
experiments.

Compare tokenization on validation text with:

```bash
python src/03_tokenizer/compare_tokenizers.py
```

This comparison samples up to 2,000 text passages from the validation files.
Loading the mT5 tokenizer may require an internet connection the first time.
Results are written to `results/tokenizer_comparison.csv`. The checked-in CSV
reports 1.553 tokens per word for the custom BPE tokenizer and 3.356 for mT5
on its sampled text. Tokenization efficiency is not a measure of summarization
or question-answering quality.

## Fine-tune the baseline in Kaggle

Open the [`kaggle_mt5_training.ipynb` notebook](./notebooks/kaggle_mt5_training.ipynb)
from branch `Ab` in Kaggle (import the notebook or create a Kaggle Notebook and
copy its cells). In notebook settings, enable a GPU accelerator and Internet
access. Internet is needed to clone the repository, install packages, and
download the mT5 checkpoint. Run the cells from top to bottom. The notebook
clones branch `Ab` into `/kaggle/working`, verifies GPU availability, and loads
the checked-in multitask train and validation files.

Before training, inspect the printed input and target truncation rates. The
starter limits are 1,024 source tokens and 512 target tokens; long articles and
answers may be truncated. The baseline fully fine-tunes `google/mt5-base` for
one epoch with a per-device batch size of one, gradient accumulation, mixed
precision when supported, and gradient checkpointing. These settings are a
starting point, not a guarantee that every Kaggle GPU has enough memory or time.

The notebook monitors validation loss, shows sample generations for both tasks,
evaluates the held-out test split only after training, and saves the model and
tokenizer under `/kaggle/working/amharic-mt5-multitask/`. Use Kaggle's Save
Version workflow to retain notebook outputs, and download or attach important
model artifacts before the session ends. Sample generations and loss values
are not clinical validation; do not use the model to make medical decisions.

## Current limitations and next steps

- The Kaggle fine-tuning notebook is experimental; there is no standalone
  training script or general inference application.
- No formal Amharic ROUGE or other task-quality evaluation pipeline is present.
- No quantization, export, Gradio application, or hosted demo is present.
- Collection scripts use working-directory-relative paths and may require
  path adjustments when run from a different directory.
- The custom tokenizer training script includes unpartitioned cleaned text as
  well as training splits; design a split-isolated corpus before using it in a
  strict leakage-sensitive experiment.

Potential next steps are to harden the experimental notebook into a reusable
training pipeline, add task-appropriate Amharic evaluation, and only then
consider export or deployment.
