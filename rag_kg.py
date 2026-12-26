import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

DATA_FILE = Path("tnau_paddy_schemes.md")


def get_graph() -> Neo4jGraph:
    return Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
    )


def build_knowledge_graph(clear_existing: bool = True) -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Could not find {DATA_FILE.resolve()}")

    graph = get_graph()

    if clear_existing:
        graph.query("MATCH (n) DETACH DELETE n")
        print("Cleared existing nodes in Neo4j.")

    # 1. Load & split markdown into manageable chunks for entity extraction
    loader = TextLoader(str(DATA_FILE), encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(documents)

    # 2. Extract nodes & relationships with an LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=[
            "Scheme",
            "SchemeType",
            "Benefit",
            "Subsidy",
            "Eligibility",
            "Department",
            "Crop",
            "TargetGroup",
        ],
        allowed_relationships=[
            "BELONGS_TO",
            "PROVIDES",
            "HAS_SUBSIDY",
            "REQUIRES",
            "IMPLEMENTED_BY",
            "APPLIES_TO",
            "FOR_GROUP",
        ],
    )

    print(f"Extracting graph entities from {len(chunks)} chunks...")
    graph_docs = transformer.convert_to_graph_documents(chunks)

    # 3. Store in Neo4j
    graph.add_graph_documents(
        graph_docs,
        baseEntityLabel=True,
        include_source=False,
    )
    graph.refresh_schema()

    node_count = graph.query("MATCH (n) RETURN count(n) AS count")[0]["count"]
    rel_count = graph.query("MATCH ()-[r]->() RETURN count(r) AS count")[0]["count"]
    print(f"Graph built: {node_count} nodes, {rel_count} relationships.")

def retrieve_kg_context(question: str) -> str:
    """Return relationships from the Neo4j knowledge graph."""
    graph = get_graph()
    records = graph.query(
        """
        MATCH (a)-[r]->(b)
        RETURN a.id AS source, type(r) AS relationship, b.id AS target
        LIMIT 500
        """
    )

    if not records:
        return "No relationships found in Neo4j."

    lines = [
        f"- ({row['source']}) --[{row['relationship']}]--> ({row['target']})"
        for row in records
    ]
    return "\n".join(lines)


def answer_with_kg_rag(question: str) -> tuple[str, str]:
    """Run Knowledge Graph RAG and return (answer, graph_context)."""
    context = retrieve_kg_context(question)

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant answering questions about TNAU Paddy Schemes (State and Central Schemes).
Answer the question using ONLY the Knowledge Graph relationships below. Include details from any directly connected parent or child nodes if relevant. Only say you don't know if the topic is completely absent from the relationships.

Knowledge Graph Context:
{context}

Question: {question}

Answer:"""
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer, context

if __name__ == "__main__":
    # Standalone test: builds the Neo4j graph once and runs a test query
    # build_knowledge_graph(clear_existing=True)

    graph = get_graph()
    print(
        "Sample nodes:",
        graph.query(
            "MATCH (n) RETURN labels(n) AS labels, properties(n) AS props LIMIT 10"
        ),
    )
    test_q = "What State schemes are available for paddy farmers?"
    print(f"\nQuestion: {test_q}\n")
    ans, ctx = answer_with_kg_rag(test_q)
    print(f"Context:\n{ctx}\n")
    print(f"Answer:\n{ans}")
