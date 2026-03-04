# 🧠 AICompanyPolicyRAG

> **Production-grade Retrieval-Augmented Generation (RAG) system** for intelligent company policy querying. Built with a focus on speed, precision, and agentic reasoning.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red.svg)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-green.svg)](https://chromadb.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🚀 Overview

**AICompanyPolicyRAG** is an advanced RAG engine designed to transform static company documents into an interactive knowledge base. It uses hybrid search, neural reranking, and self-corrective loops to provide accurate, cited answers to complex policy questions.

### ✨ Key Features

- **Hybrid Search**: Combines Dense Vector retrieval (semantic) with Sparse BM25 (keyword) search.
- **Neural Reranking**: Uses Cross-Encoders to prioritize the most relevant context chunks.
- **Agentic Reasoning**: ReAct loop (Thought-Action-Observation) for multi-step information retrieval and web search fallback.
- **Multi-Provider LLM**: Supports Groq (Llama 3), Google Gemini, and OpenRouter with automatic failover.
- **Self-Corrective RAG**: Evaluates retrieval quality in real-time and expands queries if confidence is low.
- **Tenant Isolation**: High-security multi-tenant support with per-user knowledge bases.

---

## 🛠️ Architecture

```mermaid
graph TD
    A[User Query] --> B[Query Transformation]
    B --> C{Hybrid Retriever}
    C --> D[Vector Store - ChromaDB]
    C --> E[Sparse Search - BM25]
    D & E --> F[Reciprocal Rank Fusion]
    F --> G[Cross-Encoder Reranker]
    G --> H[Self-Corrective Loop]
    H --> I[Multi-Provider LLM]
    I --> J[Streaming Response + Sources]
```

---

## 🏁 Quick Start

### 1. Installation

```bash
git clone https://github.com/maliklogix/AICompanyPolicyRAG.git
cd AICompanyPolicyRAG
pip install -r requirements.txt
```

### 2. Configuration

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_key_here
GEMINI_API_KEY=your_key_here
```

### 3. Run the App

```bash
streamlit run src/ui/advanced_app.py
```

---

## 📁 Project Structure

- `src/agents`: Agentic reasoning loops.
- `src/retrieval`: Main RAG pipeline, hybrid search, and reranking.
- `src/llm`: Multi-provider LLM clients.
- `src/ui`: Streamlit-based user interface.
- `src/vectordb`: ChromaDB integration.

---

## 🤝 Contact

**Malik Logix**
- **GitHub**: [maliklogix](https://github.com/maliklogix)
- **Website**: [maliklogix.com](https://maliklogix.com)

---
*Created with ❤️ for Advanced Agentic Workflows.*
