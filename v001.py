import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import tempfile
import warnings
from typing import TypedDict, List

# Suppress the LangChain Community sunset warnings to keep the console clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Observability Imports
import mlflow
from langsmith import Client

# Ingestion & Chunking
from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Retrieval Imports
from langchain_community.retrievers import TFIDFRetriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Core LangChain Imports (Highly Stable)
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document

# LangGraph & LLM Imports
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

# ==========================================
# 0. CUSTOM HYBRID RETRIEVER (Bypasses missing modules)
# ==========================================
class CustomHybridRetriever(BaseRetriever):
    """
    A robust custom retriever that fuses sparse (TF-IDF) and dense (FAISS) 
    retrievers using Reciprocal Rank Fusion (RRF). 
    This entirely replaces the buggy EnsembleRetriever import.
    """
    sparse_retriever: BaseRetriever
    dense_retriever: BaseRetriever
    k: int = 4

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        
        # Get top results from both methods
        sparse_docs = self.sparse_retriever.invoke(query)
        dense_docs = self.dense_retriever.invoke(query)

        # Apply Reciprocal Rank Fusion (RRF)
        # RRF formula: score = 1 / (rank + 60)
        doc_scores = {}
        
        for rank, doc in enumerate(sparse_docs):
            doc_scores[doc.page_content] = doc_scores.get(doc.page_content, 0) + (1 / (rank + 60))
            
        for rank, doc in enumerate(dense_docs):
            doc_scores[doc.page_content] = doc_scores.get(doc.page_content, 0) + (1 / (rank + 60))

        # Sort documents by their combined RRF score
        sorted_docs = sorted(doc_scores.items(), key=lambda item: item[1], reverse=True)

        # Rebuild and return the top K documents
        final_docs = [Document(page_content=content) for content, score in sorted_docs[:self.k]]
        return final_docs

# ==========================================
# 1. OBSERVABILITY SETUP
# ==========================================
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGCHAIN_API_KEY"] = "YOUR_LANGSMITH_API_KEY" # Replace this
os.environ["LANGCHAIN_PROJECT"] = "Docling-Hybrid-RAG"

mlflow.set_tracking_uri("http://localhost:5000") 
mlflow.set_experiment("LangGraph_Reflexion_Agents")
mlflow.langchain.autolog()

# ==========================================
# 2. STATE DEFINITION
# ==========================================
class AgentState(TypedDict):
    question: str
    context: str
    draft_answer: str
    feedback: str
    reflexion_loops: int
    max_loops: int
    is_passing: bool

# ==========================================
# 3. ULTRA-LIGHTWEIGHT LLM SETUP
# ==========================================
from langchain_ollama import ChatOllama

# Option A: The Sweet Spot (Requires ~2.2GB VRAM)
# model_name = "llama3.2"

# Option B: The Ultra-Lightweight (Requires ~1GB VRAM)
model_name = "qwen2.5:1.5b"

print(f"--- [SYSTEM] Booting highly optimized {model_name} model ---")

# The Generator: Temperature 0.2 gives it a tiny bit of creativity to write natural answers
llm = ChatOllama(
    model=model_name, 
    temperature=0.2
)

# The Grader: Temperature 0.0 makes it strictly analytical for the Reflexion loop
grader_llm = ChatOllama(
    model=model_name, 
    temperature=0.0
)
# ==========================================
# 4. DOCLING INGESTION & RETRIEVAL
# ==========================================
def build_hybrid_retriever(file_path: str):
    print("\n--- [INGESTION] Parsing document with Docling ---")
    converter = DocumentConverter()
    result = converter.convert(file_path)
    full_text = result.document.export_to_markdown()
    
    print("--- [INGESTION] Chunking text ---")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_text(full_text)
    
    print("--- [RETRIEVAL] Building Index (TF-IDF + FAISS Vectors) ---")
    # Sparse Retrieval
    sparse_retriever = TFIDFRetriever.from_texts(chunks)
    sparse_retriever.k = 4
    
    # Dense Retrieval
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(chunks, embeddings)
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    # Fuse them using our custom, error-free class
    hybrid_retriever = CustomHybridRetriever(
        sparse_retriever=sparse_retriever,
        dense_retriever=dense_retriever,
        k=4
    )
    return hybrid_retriever

# ==========================================
# 5. AGENT PROMPTS & CHAINS
# ==========================================
generate_prompt = PromptTemplate.from_template(
    "You are a helpful teaching assistant. Answer the question using ONLY the provided context.\n"
    "If you received previous feedback, improve your answer based on it.\n\n"
    "Question: {question}\n"
    "Context: {context}\n"
    "Feedback from previous attempt: {feedback}\n\n"
    "Answer:"
)
generate_chain = generate_prompt | llm | StrOutputParser()

reflect_prompt = PromptTemplate.from_template(
    "You are an expert grader evaluating an AI's answer against source material.\n"
    "Question: {question}\n"
    "Source Context: {context}\n"
    "Draft Answer: {draft_answer}\n\n"
    "Does the draft answer the question accurately using ONLY the context?\n"
    "If the answer is perfect, reply EXACTLY with 'GRADE: PASS'.\n"
    "If it is flawed, reply with 'GRADE: FAIL' and provide 1 sentence of constructive feedback."
)
reflect_chain = reflect_prompt | grader_llm | StrOutputParser()

# ==========================================
# 6. LANGGRAPH NODES
# ==========================================
def retrieve_node(state: AgentState, retriever):
    print(f"\n--- [NODE: RETRIEVE] Fetching hybrid context for: {state['question']} ---")
    docs = retriever.invoke(state['question'])
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"context": context}

def generate_node(state: AgentState):
    print(f"\n--- [NODE: GENERATE] Drafting Answer (Loop {state['reflexion_loops']}) ---")
    draft = generate_chain.invoke({
        "question": state["question"],
        "context": state["context"],
        "feedback": state["feedback"]
    })
    return {"draft_answer": draft}

def reflect_node(state: AgentState):
    print("\n--- [NODE: REFLECT] Evaluating quality ---")
    evaluation = reflect_chain.invoke({
        "question": state["question"],
        "context": state["context"],
        "draft_answer": state["draft_answer"]
    })
    
    print(f"--- [EVALUATION] {evaluation} ---")
    
    if "GRADE: PASS" in evaluation.upper():
        return {"is_passing": True, "feedback": "Passed."}
    else:
        return {
            "is_passing": False, 
            "feedback": evaluation, 
            "reflexion_loops": state["reflexion_loops"] + 1
        }

# ==========================================
# 7. ROUTING LOGIC
# ==========================================
def reflection_gate(state: AgentState):
    if state["is_passing"]:
        return "end"
    elif state["reflexion_loops"] >= state["max_loops"]:
        print("--- [GATE] Max loops reached. Ending. ---")
        return "end"
    else:
        print("--- [GATE] Answer failed quality check. Routing back to generate. ---")
        return "generate"

# ==========================================
# 8. EXECUTION
# ==========================================
def run_system():
    # 1. Create a dummy assignment file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt", mode="w") as f:
        f.write("Machine Learning Operations (MLOps) relies heavily on tracking tools. MLflow is an open-source platform for managing the end-to-end machine learning lifecycle. LangSmith is a platform by LangChain for debugging, testing, evaluating, and monitoring LLM applications.")
        dummy_file = f.name

    # 2. Initialize Hybrid Retriever
    hybrid_retriever = build_hybrid_retriever(dummy_file)

    # 3. Build Graph
    workflow = StateGraph(AgentState)
    workflow.add_node("retrieve", lambda state: retrieve_node(state, hybrid_retriever))
    workflow.add_node("generate", generate_node)
    workflow.add_node("reflect", reflect_node)
    
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "reflect")
    workflow.add_conditional_edges(
        "reflect",
        reflection_gate,
        {"generate": "generate", "end": END}
    )
    app = workflow.compile()

    # 4. Execute inside MLflow run
    with mlflow.start_run(run_name="Hybrid_RAG_Assignment_Run"):
        print("\n=== STARTING MULTI-AGENT EXECUTION ===")
        initial_state = {
            "question": "What is the purpose of LangSmith according to the text?",
            "context": "",
            "draft_answer": "",
            "feedback": "",
            "reflexion_loops": 0,
            "max_loops": 3,
            "is_passing": False
        }
        
        final_state = app.invoke(initial_state)
        
        print("\n" + "="*50)
        print("FINAL OUTPUT:")
        print("="*50)
        print(f"Loops executed: {final_state['reflexion_loops']}")
        print(f"Final Answer: {final_state['draft_answer']}")

    os.remove(dummy_file)

if __name__ == "__main__":
    run_system()