# RAG Chatbot Framework for Domain-Specific Applications

A Retrieval-Augmented Generation (RAG) pipeline that turns any curated set of web pages into a multilingual conversational assistant, evaluated with an LLM-as-judge framework across four quality dimensions on two contrasting knowledge domains.

Built as a project for the *Business and Project Management* course, University of Pisa (2024–2025), by [Francesco Galardi](https://github.com/) and [Andrea Vagnoli](https://github.com/AndreaVGN).

---

## Motivation

Cultural, historical and thematic websites publish large volumes of valuable content, but that content is often verbose, unstructured and hard to navigate. This project demonstrates that virtually any website can be adapted to the RAG paradigm and turned into an interactive information retrieval system, letting users query the underlying corpus in natural language — in any language the LLM supports — instead of browsing dozens of pages.

The approach is aimed at public institutions, cultural foundations and organizations that want to turn static archives into conversational, user-centered experiences.

---

## Architecture

The pipeline is built on **LangChain**, with **LangGraph** orchestrating the online retrieval-and-generation flow so that it stays cleanly separated from the offline indexing step.

### Indexing (offline)

| Stage | Implementation |
|---|---|
| **Load** | Selected HTML pages are downloaded and converted to plain `.txt` (`preprocessing.ipynb`) |
| **Split** | `RecursiveCharacterTextSplitter` — recursive splitting on paragraph/line/word boundaries up to a target chunk size |
| **Embed** | `sentence-transformers` model via HuggingFace |
| **Store** | `InMemoryVectorStore` — kept in memory rather than on disk to minimise retrieval latency, since the system is informational rather than transactional |

### Retrieval and generation (online)

| Stage | Implementation |
|---|---|
| **Retrieve** | Top-20 chunks by **cosine similarity** between the query embedding and the chunk embeddings |
| **Generate** | `gpt-4o-mini` (OpenAI), prompted with the user query plus the retrieved context |

A lightweight web GUI (`main.py` + `static/`) exposes the pipeline as a chat interface.

---

## Evaluation

Evaluating a RAG system means evaluating more than the final answer. We adopted a two-dimensional framework — *what* is being evaluated versus *what it is evaluated against* — using an LLM (`gpt-4o-mini`) as judge on four axes:

| Metric | Compares | Detects |
|---|---|---|
| **Correctness** | Response vs. reference answer | Factual errors against ground truth |
| **Relevance** | Response vs. input query | Answers that miss the user's intent |
| **Groundedness** | Response vs. retrieved documents | Hallucinations and unsupported claims |
| **Retrieval Relevance** | Retrieved documents vs. input query | Retrieval failures upstream of generation |

Methodology adapted from the [LangSmith RAG evaluation tutorial](https://docs.smith.langchain.com/evaluation/tutorials/rag).

### Datasets

Two corpora were chosen for their deliberately contrasting characteristics:

- **[ilpalio.org](https://www.ilpalio.org)** — 10 pages on the historic horse race of Siena. Dense historical terminology, fragmented and non-discursive prose, complex informational structure.
- **[giallozafferano.it](https://www.giallozafferano.it)** — 10 recipe pages. Clean layout, instructional narrative style, highly structured.

50 questions were generated per domain (`QA_Palio.csv`, `QA_Cucina.csv`).

### Results

Number of `True` judgements out of 50 questions per domain:

| Metric | ilpalio.org | giallozafferano.it |
|---|---|---|
| Groundedness | 46/50 (92%) | **50/50 (100%)** |
| Relevance | 46/50 (92%) | **50/50 (100%)** |
| Retrieval Relevance | 47/50 (94%) | **50/50 (100%)** |
| Correctness | 38/50 (76%) | 42/50 (84%) |

**Reading the results.** Retrieval and groundedness are strong on both domains, which indicates the retrieved context aligns well with user questions and the model rarely hallucinates outside its context. Correctness is consistently the weakest axis, and the gap between the two domains tracks the structure of the source material: the Palio pages are less discursive and more terminology-dense, which makes it harder for the system to extract clean, contextually grounded facts. In other words, the bottleneck sits in **answer formulation**, not in retrieval.

Raw per-question judgements are in `experiment_results_palio.csv` and `experiment_results_cucina.csv`; the evaluation runs themselves are in `batch_evaluation_palio.ipynb` and `batch_evaluation.ipynb`.

---

## Repository structure

```
├── main.py                        # Web GUI entry point
├── rag_pipeline.py                # Indexing, retrieval and generation pipeline
├── preprocessing.ipynb            # HTML download and conversion to plain text
├── batch_evaluation.ipynb         # LLM-as-judge evaluation (GialloZafferano)
├── batch_evaluation_palio.ipynb   # LLM-as-judge evaluation (IlPalio)
├── QA_Cucina.csv                  # 50 evaluation questions + reference answers
├── QA_Palio.csv                   # 50 evaluation questions + reference answers
├── experiment_results_cucina.csv  # Per-question judgements
├── experiment_results_palio.csv   # Per-question judgements
├── html_pages/                    # Raw scraped source pages
├── cleaned/                       # Preprocessed .txt corpus
├── static/                        # GUI assets
└── requirements.txt
```

---

## Getting started

```bash
git clone https://github.com/AndreaVGN/BPMN-ChatBot.git
cd BPMN-ChatBot
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY="your-key-here"
```

Then run the chat interface:

```bash
python main.py
```

To index a different corpus, add your pages to `html_pages/` and re-run `preprocessing.ipynb`.

---

## Future work

- Expand the knowledge base to a larger number of pages.
- Implement a more sophisticated retrieval strategy (reranking, hybrid sparse/dense retrieval).
- Extend chunk retrieval beyond plain text to tabular and other structured content.
- Support multi-hop question answering, where the evidence needed for an answer is spread across several chunks.
- Close the correctness gap identified in the evaluation — the clearest priority for the next iteration.

---

## References

- [LangSmith — RAG evaluation tutorial](https://docs.smith.langchain.com/evaluation/tutorials/rag)
- [LangChain — RAG tutorial](https://python.langchain.com/docs/tutorials/rag/)

Full project documentation: [`BPMN_Project_Documentation_Galardi_Vagnoli.pdf`](BPMN_Project_Documentation_Galardi_Vagnoli.pdf)
