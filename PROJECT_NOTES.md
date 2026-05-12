# LLM Agents Evaluation

## Overview

This repository evaluates LLM Agents, benchmarks LLMs, and compares agent frameworks for a **Retrieval-Augmented Generation (RAG) support system**. The system assists customers by retrieving relevant knowledge base documents and generating answers to support cases.

---

## Architecture

The core agent follows a multi-step agentic RAG pipeline:

```
┌─────────┐     ┌────────────────┐     ┌─────────────────────────────┐
│  Router │────▶│ Auto Response  │────▶│  Confidence Check           │
└────┬────┘     └────────────────┘     └──────────────┬──────────────┘
     │                                                 │
     │          ┌────────────────┐              High / Low
     ├─────────▶│ Query Rewriter │                     │
     │          └───────┬────────┘              ┌──────┴──────┐
     │                  │                       │             │
     │                  ▼                       ▼             │
     │          ┌───────────────────────────────────┐         │
     ├─────────▶│ Incident-Solution Matching (ISM)  │         │
     │          └───────────────┬───────────────────┘         │
     │                          │                             │
     │                          ▼                             │
     │          ┌───────────────────────────────────┐         │
     │          │       Context Grader              │         │
     │          └───────────────┬───────────────────┘         │
     │                          │                             │
     │                   Relevant / Not                       │
     │                          │                             │
     │                          ▼                             │
     │          ┌───────────────────────────────────┐         │
     │          │      Answer Generator             │◀────────┘
     │          └───────────────┬───────────────────┘
     │                          │
     │                          ▼
     │          ┌───────────────────────────────────┐
     └─────────│         Customer Feedback          │
                └───────────────────────────────────┘
```

### Agent Nodes

| Node | Description |
|------|-------------|
| **Router** | Decides the next tool/step based on turn count and previous node |
| **Auto Response** | High-confidence retrieval service for specific product categories |
| **Query Rewriter** | LLM-based query expansion (multiple strategies: Q2D, Q2E, Q2Q, CoT) |
| **Incident-Solution Matching** | Semantic retrieval of relevant knowledge base documents |
| **Context Grader** | LLM judge that determines if retrieved documents are relevant (`<yes>`/`<no>`) |
| **Answer Generator** | Generates a concise answer using retrieved context |
| **Customer** | Human-in-the-loop feedback to determine if the case is resolved |

### Routing Logic

- **Turn 0**: Route to Auto Response → if confident, show to customer; else continue
- **Turn 1**: Route to Incident-Solution Matching → grade context → generate answer
- **Turn 2+**: Route to Query Rewriter → ISM → grade → generate answer
- **Turn 3**: Max iterations reached, end

---

## Frameworks Compared

The same RAG agent is implemented across **6 frameworks** for comparison:

| Framework | Version | Implementation Style |
|-----------|---------|---------------------|
| **LangGraph** | 0.3.18 | `StateGraph` with nodes, edges, conditional routing, and checkpointer |
| **CrewAI** | 0.114.0 | `Flow` with crews (one agent/one task per crew), `@router`/`@listen` decorators |
| **Haystack** | 2.13.1 | Pipeline-based with custom components |
| **LlamaIndex** | 0.10.50 | `Workflow` with `@step` decorators and event-driven architecture |
| **AutoGen** | — | Multi-agent conversation pattern |
| **Vanilla** | — | Pure Python with LangChain runnables, no orchestration framework |

### Common Shared Components (per framework)

Each framework implementation includes:
- `datalake_llm.py` — Custom LLM wrapper with sync/async/streaming support and exponential backoff
- `ias_client.py` — Identity & Authentication Service client for OAuth token retrieval
- `language_models.py` — Pre-configured LLM instances
- `retrievers.py` — ISM retriever and Auto Response retriever (LangChain `BaseRetriever`)
- `tools.py` — ISM RAG tool (LangChain `BaseTool`)
- `prompts.py` — All prompt templates
- `output_parsers.py` / `parsers.py` — Output parsing logic
- `prompt_templates.py` — LangChain prompt template definitions

---

## Experiments

### Query Rewriting Strategies

Benchmarked across multiple LLMs:
- **GPT-4o**
- **Llama 3.1 70B Instruct**
- **Llama 3.1 8B Instruct**

Query rewriting variants tested:
| Strategy | Description |
|----------|-------------|
| Q2D (Zero-Shot) | Generate a resolution passage for the case |
| Q2D (PRF) | Generate resolution passage with pseudo-relevance feedback context |
| Q2E (Zero-Shot) | Generate keyword list for query expansion |
| Q2E (PRF) | Generate keywords with pseudo-relevance feedback |
| Q2Q (Zero-Shot) | Rewrite case description |
| Q2Q (PRF) | Rewrite case description with context |
| CoT (Zero-Shot) | Chain-of-thought reasoning (Key Issues, Possible Causes, Required Info) |
| CoT (PRF) | Chain-of-thought with pseudo-relevance feedback |

### Context Grader Experiments

- Zero-shot and few-shot LLM judge configurations
- Tested with GPT-4o, Llama 3.1 70B, Llama 3.1 8B

### Reranking Experiments

- Embedding-based reranking scores
- ISM-based reranking scores
- Reciprocal Rank Fusion (RRF) with various k values
- Logistic regression fitted reranking

---

## LLM Access

The project uses a custom LLM proxy service with:
- OAuth2 token-based authentication via an Identity Authentication Service (IAS)
- Support for multiple model backends (GPT-4o, GPT-4o-mini, Llama 3.1 variants, Mistral variants)
- Service plan-based routing (e.g., `BTP-gpt-4o-mini`, `inHouse-Llama-3.1-70B-Instruct`)
- TLS certificate verification for cluster-internal communication

---

## Data Pipeline

- **Data Source**: Support cases retrieved via a data lake (S3-compatible storage with Delta Lake format)
- **Search Index**: OpenSearch for solution indexing and retrieval
- **Case Fields**: Title, description, component, product, attached solutions, communication logs
- **Evaluation**: Solutions are validated against spam detection, creation dates, and communication log analysis (solving vs. prerequisite solutions)

---

## MLflow Integration

Examples demonstrate:
- Logging benchmarking experiments to MLflow
- Loading and inference with the custom LLM via MLflow model registry
- MLflow tracing for observability

---

## Project Structure

```
.
├── src/                         # Core shared modules
│   ├── datalake_llm.py          # Custom LLM class
│   ├── helpers.py               # Data pipeline helpers (Spark, OpenSearch)
│   ├── prompts.py               # All prompt templates
│   ├── retrievers.py            # ISM & Auto Response retrievers
│   ├── tools.py                 # ISM RAG tool
│   └── templates.txt            # Noise templates for text cleaning
├── frameworks/                  # Agent implementations per framework
│   ├── autogen/
│   ├── crewai/
│   ├── haystack/
│   ├── langgraph/
│   ├── llamaindex/
│   └── vanilla/
├── experiments/                 # Benchmarking notebooks
│   ├── agents/                  # Agent interaction experiments
│   ├── context_grader/          # Context grading experiments
│   ├── detail_extractor/        # Detail extraction
│   └── query_rewriter/          # Query rewriting experiments
├── examples/                    # Usage examples
│   ├── datalake_llm/            # LLM client usage
│   └── mlflow/                  # MLflow integration examples
├── results/                     # Results analysis notebooks
└── data/                        # Architecture diagrams
```

---

## Development Setup

- **Python**: 3.12
- **Pre-commit hooks**: trailing whitespace, YAML check, Black formatter, isort, Hadolint, pyupgrade, Bandit (security), Ruff (linting)
- **Environment variables**: Authentication credentials loaded from `.env` file

### Key Dependencies

| Package | Purpose |
|---------|---------|
| langchain / langchain-core | LLM abstractions, prompt templates, retrievers, tools |
| httpx | Async HTTP client |
| pydantic | Data validation and state management |
| Authlib | OAuth2 client for authentication |
| Framework-specific (langgraph, crewai, haystack-ai, llama-index) | Agent orchestration |

---

## Evaluation Metrics

The system is evaluated on:
- **Retrieval quality**: Hit rate at various k values
- **Context relevance**: LLM judge accuracy (zero-shot vs few-shot)
- **Query expansion effectiveness**: Comparing rewriting strategies
- **Reranking performance**: RRF, embedding scores, ISM scores
- **End-to-end**: Answer quality with human-in-the-loop feedback
