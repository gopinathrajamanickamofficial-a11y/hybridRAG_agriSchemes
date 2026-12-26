import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag_vector import retrieve_vector_context, answer_with_vector_rag
from rag_kg import retrieve_kg_context, answer_with_kg_rag

load_dotenv()

st.set_page_config(
    page_title="TNAU Paddy Schemes Chatbot",
    layout="wide",
)

st.title("TNAU Paddy Schemes Chatbot")
st.caption("Query State & Central paddy schemes using Vector RAG (FAISS), Knowledge Graph RAG (Neo4j), or Hybrid RAG.")


def answer_with_hybrid_rag(question: str, k: int = 4) -> tuple[str, str, str]:
    """Combine FAISS Vector context and Neo4j KG context into one prompt."""
    vector_ctx = retrieve_vector_context(question, k=k)
    kg_ctx = retrieve_kg_context(question)

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant answering questions about TNAU Paddy Schemes (State and Central Schemes).
Answer the question using ONLY the combined context below (Vector DB chunks + Knowledge Graph triples).
If neither source contains the answer, say you don't know based on the available data.

Vector RAG Context (FAISS):
{vector_context}

Knowledge Graph Context (Neo4j):
{kg_context}

Question: {question}

Answer:"""
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "vector_context": vector_ctx,
            "kg_context": kg_ctx,
            "question": question,
        }
    )
    return answer, vector_ctx, kg_ctx


# Sidebar: Mode selection checkboxes
with st.sidebar:
    st.header("Retrieval Mode")
    use_vector = st.checkbox("Vector RAG (FAISS + HuggingFace)", value=True)
    use_kg = st.checkbox("KG RAG (Neo4j Knowledge Graph)", value=False)
    show_context = st.checkbox("Show retrieved context", value=False)

    st.divider()
    if use_vector and use_kg:
        active_mode = "Hybrid RAG (Vector + KG)"
        st.success(f"Active Mode: **{active_mode}**")
    elif use_vector:
        active_mode = "Vector RAG"
        st.info(f"Active Mode: **{active_mode}**")
    elif use_kg:
        active_mode = "KG RAG"
        st.info(f"Active Mode: **{active_mode}**")
    else:
        active_mode = None
        st.warning("Select at least one checkbox to chat.")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("mode"):
            st.caption(f"Mode: {msg['mode']}")
        st.markdown(msg["content"])
        if show_context and msg.get("context"):
            with st.expander("View retrieved context"):
                st.text(msg["context"])

# Handle user input
if prompt := st.chat_input("Ask about TNAU Paddy Schemes (e.g., Kisan Credit Card, Crop Loan, MSP)..."):
    if not active_mode:
        st.error("Please select **Vector RAG**, **KG RAG**, or both in the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        st.caption(f"Mode: {active_mode}")
        with st.spinner(f"Thinking using {active_mode}..."):
            if use_vector and use_kg:
                answer, v_ctx, k_ctx = answer_with_hybrid_rag(prompt)
                combined_ctx = f"=== VECTOR RAG (FAISS) ===\n{v_ctx}\n\n=== KG RAG (NEO4J) ===\n{k_ctx}"
            elif use_vector:
                answer, combined_ctx = answer_with_vector_rag(prompt)
            else:
                answer, combined_ctx = answer_with_kg_rag(prompt)

        st.markdown(answer)
        if show_context:
            with st.expander("View retrieved context"):
                st.text(combined_ctx)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "mode": active_mode,
            "content": answer,
            "context": combined_ctx,
        }
    )