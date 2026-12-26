# 🌾 TNAU Paddy Schemes Chatbot (Vector, KG & Hybrid RAG)

An interactive **Streamlit** chatbot built with **LangChain** that answers questions about **TNAU Paddy Schemes** (scraped via Playwright into `tnau_paddy_schemes.md`) using three switchable retrieval modes:

- **Vector RAG** — Local semantic search powered by **HuggingFace Embeddings** (`sentence-transformers/all-MiniLM-L6-v2`) and **FAISS**.
- **Knowledge Graph RAG (KG RAG)** — Structured relationship retrieval powered by **Neo4j** and `LLMGraphTransformer`.
- **Hybrid RAG** — Combines both FAISS vector chunks and Neo4j graph triples into a single grounded prompt for **OpenAI (`gpt-4o-mini`)**.

---

## 🏗️ Architecture Flowchart

```mermaid
flowchart TD
    A[TNAU Agritech Website] -->|Playwright + markdownify| B[tnau_paddy_schemes.md]

    B --> C[Vector RAG Pipeline<br/>rag_vector.py]
    B --> D[KG RAG Pipeline<br/>rag_kg.py]

    subgraph Vector Indexing
        C --> C1[TextLoader]
        C1 --> C2[RecursiveCharacterTextSplitter]
        C2 --> C3[HuggingFace Embeddings<br/>all-MiniLM-L6-v2]
        C3 --> C4[(FAISS Vector DB<br/>faiss_index/)]
    end

    subgraph Knowledge Graph Indexing
        D --> D1[TextLoader + Splitter]
        D1 --> D2[LLMGraphTransformer<br/>gpt-4o-mini]
        D2 --> D3[(Neo4j AuraDB<br/>71 Nodes, 68 Relationships)]
    end

    U[User Question] --> UI[Streamlit UI<br/>app.py]
    UI -->|Checkbox: Vector RAG| C4
    UI -->|Checkbox: KG RAG| D3
    UI -->|Both Checked: Hybrid RAG| C4
    UI -->|Both Checked: Hybrid RAG| D3

    C4 -->|Top-k Chunks| LLM[OpenAI gpt-4o-mini]
    D3 -->|Graph Triples| LLM
    LLM --> ANS[Grounded Answer +<br/>Optional Context View]
