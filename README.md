
# 🎓 Student Support AI Assistant (RAG System)

An intelligent campus support chatbot built with **Streamlit**, **LangChain (LCEL)**, and **Google Gemini**. The system implements **Retrieval-Augmented Generation (RAG)** using local vector embeddings (`FAISS` + `all-MiniLM-L6-v2`) to deliver context-aware, accurate answers directly from verified university documentation.

---

## 🌟 Key Features
* **Retrieval-Augmented Generation (RAG):** Eliminates hallucinations by retrieving factual answers directly from `college_faq.txt`.
* **Privacy & Cost Optimization:** Embeddings are generated locally using HuggingFace's `all-MiniLM-L6-v2`, requiring zero third-party embedding API costs.
* **Modern Orchestration:** Built with LangChain Expression Language (LCEL) for modular pipeline execution.
* **Interactive UI:** Session-persistent web interface built using Streamlit.

---

## 🏗️ System Architecture

```text
[ User Query ]
      │
      ▼
[ FAISS Vector Store ] ──(Similarity Search)──► [ Relevant Document Chunks ]
      │                                                     │
      └─────────────────────┬───────────────────────────────┘
                            ▼
                [ Context-Injected Prompt ]
                            │
                            ▼
              [ Gemini Engine ]
                            │
                            ▼
                 [ Structured Response ]
