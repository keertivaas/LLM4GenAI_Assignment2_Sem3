# LLM4GenAI Assignment 2B — RAG Pipeline

This repository contains Group 81's submission for Assignment 2B of **Large Language Models for Generative AI (AIML ZG536)**.

The project implements and evaluates a regulatory compliance question-answering assistant based on a Basel Committee / Bank for International Settlements (BCBS/BIS) corpus.

## Repository contents

| File | Description |
|:---|:---|
| [`Group_81_assignment_2B_RAG_Pipeline.ipynb`](Group_81_assignment_2B_RAG_Pipeline.ipynb) | Main executable notebook containing the complete RAG pipeline, experiments, metrics, results, and submission checklist. |
| [`Group_81_assignment_2B_RAG_Pipeline.html`](Group_81_assignment_2B_RAG_Pipeline.html) | Static HTML export of the notebook for viewing the rendered assignment without a notebook environment. |
| [`Assignment 2B — RAG Pipeline.pdf`](Assignment%202B%20%E2%80%94%20RAG%20Pipeline.pdf) | PDF export of the assignment submission. |

## What the notebook covers

- **Dense retrieval:** FAISS cosine-similarity search using `BAAI/bge-base-en-v1.5`
- **Chunking:** Comparison of fixed-size 100-token and 400-token chunks, with a 500-token configuration included for the assignment table
- **Keyword retrieval:** BM25 Okapi search
- **Hybrid retrieval:** Reciprocal rank fusion across dense and keyword search
- **Reranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Generation:** Mistral 7B with the Assignment 1 QLoRA adapter, with Qwen 2.5 7B Instruct as a fallback
- **Evaluation:** Hit@1 and Hit@3 retrieval metrics, grounded-answer generation, an out-of-corpus query, and LLM-based answer judging
- **Hardware-aware execution:** Models are loaded one at a time in 4-bit and released after use

The notebook uses 10 held-out evaluation pairs from Assignment 1 plus one out-of-corpus query, and retrieves evidence from five cleaned BCBS/BIS text documents.

## Running the notebook

The notebook expects the following inputs to be available next to it or in an `Assignment 1 prereq for Assignment 2/` directory:

- Five corpus `.txt` files: BCBS 113, 189, 230, 238, and BIS d424
- The Assignment 1 evaluation data
- The Assignment 1 epoch-2 QLoRA checkpoint, or a final adapter fallback

Open `Group_81_assignment_2B_RAG_Pipeline.ipynb` in Jupyter/Kubeflow and run the cells in order. The first setup cell installs and imports the required libraries and configures the Hugging Face cache.

The Llama 3.1 8B judge is gated on Hugging Face. Set a personal `HF_TOKEN` accepted for that model before rerunning; if access is unavailable, the notebook automatically falls back to `microsoft/Phi-3.5-mini-instruct`.