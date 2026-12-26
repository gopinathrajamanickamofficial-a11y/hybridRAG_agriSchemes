import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

DATA_FILE = Path("tnau_paddy_schemes.md")
FAISS_DIR = Path("faiss_index")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def build_or_load_vectorstore(force_rebuild: bool = False) -> FAISS:
    embeddings = get_embeddings()

    if FAISS_DIR.exists() and not force_rebuild:
        return FAISS.load_local(
            str(FAISS_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Could not find {DATA_FILE.resolve()}")

    # 1. Load Markdown file
    loader = TextLoader(str(DATA_FILE), encoding="utf-8")
    documents = loader.load()

    # 2. Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    # 3. Embed with HuggingFace & store in FAISS
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(FAISS_DIR))

    print(f"Indexed {len(chunks)} chunks into '{FAISS_DIR}/'.")
    return vectorstore

STOP_WORDS = {
    "about", "after", "again", "could", "doing", "during", "every",
    "first", "found", "great", "have", "having", "hello", "other",
    "please", "should", "since", "small", "state", "still", "their",
    "there", "these", "thing", "think", "those", "under", "using",
    "where", "which", "while", "whose", "would", "schemes", "scheme",
    "paddy", "farmers", "farmer", "tamil", "nadu", "central",
}


def retrieve_vector_context(question: str, k: int = 8) -> str:
    """Return top-k matching text chunks, plus chunks matching rare keywords (excluding stop words)."""
    vectorstore = build_or_load_vectorstore()
    docs = vectorstore.similarity_search(question, k=k)
    seen = {d.page_content for d in docs}

    # Extract meaningful keywords (> 4 chars, not in stop words)
    keywords = {
        w.strip("?.,!\"'()").lower()
        for w in question.split()
        if len(w.strip("?.,!\"'()")) > 4
        and w.strip("?.,!\"'()").lower() not in STOP_WORDS
    }

    if keywords:
        keyword_hits = []
        for doc in vectorstore.docstore._dict.values():
            if doc.page_content in seen:
                continue
            text_lower = doc.page_content.lower()
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                keyword_hits.append((score, doc))

        # Put highest-matching keyword chunks FIRST so the LLM never misses them
        keyword_hits.sort(key=lambda x: x[0], reverse=True)
        for _, doc in keyword_hits[:6]:
            docs.insert(0, doc)
            seen.add(doc.page_content)

    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def answer_with_vector_rag(question: str, k: int = 8) -> tuple[str, str]:
    """Run standard Vector RAG and return (answer, context)."""
    context = retrieve_vector_context(question, k=k)

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant answering questions about TNAU Paddy Schemes (State and Central Schemes).
Answer the question using ONLY the provided context. If the answer is not in the context, say you don't know based on the document.

Context:
{context}

Question: {question}

Answer:"""
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer, context

if __name__ == "__main__":
    # Quick standalone test: builds the FAISS index and runs one query
    build_or_load_vectorstore(force_rebuild=True)
    test_q = "What are the major State and Central schemes available for paddy farmers?"
    print(f"\nQuestion: {test_q}\n")
    ans, _ = answer_with_vector_rag(test_q)
    print(f"Answer:\n{ans}")