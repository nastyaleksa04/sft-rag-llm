# LLM-Sentiment-Bench + SFT + RAG

> Three-part NLP study project: (1) benchmarking small LLMs on sentiment analysis with Zero-/Few-shot prompting, (2) SFT of YandexGPT-5-Lite-8B with LoRA via Unsloth, and (3) building a minimal RAG pipeline with LangChain + FAISS over an arXiv paper.

---

## Overview

This notebook covers three interconnected NLP topics in a single pipeline:

| Part | Task | Key Technique |
|---|---|---|
| **Part 1** | Sentiment classification on IMDB reviews | Zero-shot / Few-shot prompting with Qwen2.5-3B and Llama-3.2-1B |
| **Part 2** | Instruction fine-tuning of a Russian LLM | SFT + LoRA (PEFT) on filtered Saiga-style dataset |
| **Part 3** | Question answering over a research paper | RAG pipeline with FAISS vector store + LangChain |

---

## Part 1 — LLM Sentiment Benchmark (IMDB)

**Models:** `Qwen/Qwen2.5-3B` and `unsloth/Llama-3.2-1B-Instruct`, served via **vLLM** for batched inference.

**Approaches compared:**

```
Zero-shot  — instruction only, no examples
Few-shot   — k=4 balanced examples (2 positive + 2 negative) prepended to the prompt
```

**Dataset:** `scikit-learn/imdb` · 2000-sample validation subsample · labels: `positive` / `negative`

**Metrics:** Accuracy, F1 (macro), Precision, Recall · unknown outputs (neither "positive" nor "negative") tracked separately.

**Key finding:** Llama-3.2-1B achieves higher accuracy than Qwen2.5-3B on this task. Both models show negligible gain from Zero-shot → Few-shot, suggesting the task is well-solved by instruction at this scale.

---

## Part 2 — SFT of YandexGPT-5-Lite-8B (LoRA)

**Base model:** `yandex/YandexGPT-5-Lite-8B-pretrain` (pretrained, no instruction tuning)

**Dataset:** [Saiga-style](https://habr.com/ru/companies/bothub/articles/823580/) mixed Russian instruction dataset — filtered to ~2–3k high-quality single-turn Russian dialogues.

**Filtering heuristics applied:**
- Language: Russian only
- Single-turn dialogues only (`turns == 1`)
- Quality score ≥ 7 (LLM-assigned)
- Response length: 20–600 words
- Instruction length: 5–300 words

**Training setup:**

```
Method              LoRA via Unsloth (FastLanguageModel)
LoRA rank (r)       16
LoRA alpha          32
Target modules      q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
Quantization        4-bit (load_in_4bit=True)
Chat template       llama-3 format (applied via unsloth.chat_templates)
Max sequence len    2048
Batch size          2 (grad accumulation steps = 4 → effective batch = 8)
Learning rate       2e-4
Optimizer           AdamW 8-bit
Steps               100
Loss masking        DataCollatorForCompletionOnlyLM — trains only on assistant replies
```

Before SFT the base model produces raw text continuations. After 100 steps of LoRA fine-tuning it follows the chat format and answers user instructions in Russian.

---

## Part 3 — Minimal RAG Pipeline

**LLM:** `Qwen/Qwen2.5-0.5B-Instruct` (via HuggingFace `transformers.pipeline`)

**Knowledge source:** arXiv paper `2603.20184` (KAN — Kolmogorov-Arnold Networks), loaded via `ArxivLoader`.

**Pipeline:**

```
1. Load document (ArxivLoader)
      ↓
2. Chunk text (RecursiveCharacterTextSplitter, chunk_size=512, overlap=128)
      ↓
3. Embed chunks (HuggingFaceEmbeddings)
      ↓
4. Store in FAISS vector index (cosine similarity)
      ↓
5. Query → retrieve top-k=4 relevant chunks → inject as context into prompt → generate answer
```

**LangChain components used:**
`ArxivLoader` · `RecursiveCharacterTextSplitter` · `HuggingFaceEmbeddings` · `FAISS` · `HuggingFacePipeline` · `PromptTemplate` · `RunnablePassthrough` · `StrOutputParser`

**Key finding:** Without RAG context, the model confuses "KAN" with "Knowledge-Aware Attention Networks". With retrieved context from the correct paper, it accurately answers questions about Kolmogorov-Arnold Networks — demonstrating the core value of retrieval augmentation.

---

## Stack

```
Python                  3.x
vLLM                    batched LLM inference (Part 1)
Unsloth                 fast LoRA training + quantized loading (Part 2)
TRL                     SFTTrainer, DataCollatorForCompletionOnlyLM (Part 2)
PEFT / LoRA             parameter-efficient fine-tuning (Part 2)
LangChain               RAG pipeline orchestration (Part 3)
FAISS                   vector similarity search (Part 3)
HuggingFace             transformers, datasets, sentence-transformers
Models                  Qwen2.5-3B, Llama-3.2-1B-Instruct, YandexGPT-5-Lite-8B, Qwen2.5-0.5B
Dataset (Part 1)        scikit-learn/imdb
Dataset (Part 2)        Saiga-style Russian instruction dataset
Knowledge base (Part 3) arXiv:2603.20184 (KAN paper)
Platform                Google Colab (CUDA, A100 recommended for SFT)
```

---

## How to Run

**1. Install dependencies**
```bash
pip install unsloth vllm trl transformers datasets \
            langchain langchain-community langchain-core \
            faiss-cpu sentence-transformers torch
```

**2. Run the notebook**
```bash
jupyter notebook SFT_RAG.ipynb
```

> **Note:** Part 2 (SFT) requires significant GPU memory. A100 or equivalent recommended for 4-bit quantized 8B model training.

---

*Author: Anastasia Alexandrova · MIPT · 2025*
