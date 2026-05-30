import os
import tempfile
import warnings
from typing import List

# Windows Workarounds to prevent DLL crashes and keep the terminal clean
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore", category=DeprecationWarning)

from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import TFIDFRetriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document

# ==========================================
# 1. THE HYBRID ALGORITHM (RRF)
# ==========================================
class CustomHybridRetriever(BaseRetriever):
    """
    Combines exact keyword matching (TF-IDF) with semantic meaning (Dense Vectors)
    using the Reciprocal Rank Fusion (RRF) algorithm.
    """
    sparse_retriever: BaseRetriever
    dense_retriever: BaseRetriever
    k: int = 4

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        
        # 1. Fetch top documents from both methods independently
        sparse_docs = self.sparse_retriever.invoke(query)
        dense_docs = self.dense_retriever.invoke(query)

        # 2. Apply Reciprocal Rank Fusion (RRF)
        # Formula: Score = 1 / (Rank + Penalty Constant)
        # We use 60 as the constant, which is the industry standard for RRF.
        doc_scores = {}
        doc_contents = {} # Store contents to rebuild documents later
        
        # Process Sparse (Keyword) results
        for rank, doc in enumerate(sparse_docs):
            content = doc.page_content
            doc_contents[content] = doc.metadata
            doc_scores[content] = doc_scores.get(content, 0.0) + (1.0 / (rank + 60))
            
        # Process Dense (Semantic) results
        for rank, doc in enumerate(dense_docs):
            content = doc.page_content
            doc_contents[content] = doc.metadata # Merge metadata
            doc_scores[content] = doc_scores.get(content, 0.0) + (1.0 / (rank + 60))

        # 3. Sort by the new fused score
        sorted_docs = sorted(doc_scores.items(), key=lambda item: item[1], reverse=True)

        # 4. Rebuild the LangChain Document objects and inject the RRF score
        final_docs = []
        for content, score in sorted_docs[:self.k]:
            metadata = doc_contents[content]
            metadata["rrf_score"] = round(score, 4) # Add score for observability
            final_docs.append(Document(page_content=content, metadata=metadata))
            
        return final_docs

# ==========================================
# 2. DOCLING INGESTION & CHUNKING
# ==========================================
def ingest_and_chunk(file_path: str) -> List[str]:
    print(f"\n--- [DOCLING] Extracting document: {os.path.basename(file_path)} ---")
    
    # Docling extracts tables, layouts, and text accurately
    converter = DocumentConverter()
    result = converter.convert(file_path)
    
    # Exporting to Markdown is crucial. Markdown preserves headers (##), 
    # which helps the text splitter make logical cuts instead of cutting mid-sentence.
    markdown_text = result.document.export_to_markdown()
    print("--- [DOCLING] Extraction complete. ---")
    
    print("--- [CHUNKING] Splitting text into chunks ---")
    # We use a Recursive split. It tries to split by paragraphs first, then sentences.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400, 
        chunk_overlap=50
    )
    chunks = text_splitter.split_text(markdown_text)
    print(f"--- [CHUNKING] Created {len(chunks)} chunks. ---")
    
    return chunks

# ==========================================
# 3. BUILD THE INDEX
# ==========================================
def build_hybrid_index(chunks: List[str]) -> CustomHybridRetriever:
    print("\n--- [INDEXING] Building Sparse (TF-IDF) Index ---")
    sparse_retriever = TFIDFRetriever.from_texts(chunks)
    sparse_retriever.k = 4 # Retrieve top 4 keyword matches
    
    print("--- [INDEXING] Building Dense (FAISS) Index ---")
    # Using the fast, lightweight 80MB embedding model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(chunks, embeddings)
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 4}) # Retrieve top 4 semantic matches
    
    print("--- [INDEXING] Fusing Retrievers via RRF ---")
    hybrid_retriever = CustomHybridRetriever(
        sparse_retriever=sparse_retriever,
        dense_retriever=dense_retriever,
        k=3 # Final output: Return the absolute best 3 chunks
    )
    
    return hybrid_retriever

# ==========================================
# 4. EXECUTION SCRIPT
# ==========================================
if __name__ == "__main__":
    # Create a dummy textbook file for testing
    # In a real scenario, you would pass the path to a PDF or Word Doc here.
    test_file_path = "sample_textbook.md"
    with open(test_file_path, "w", encoding="utf-8") as f:
        f.write("""# Chapter 1: Machine Learning Basics
Machine learning algorithms build a mathematical model based on sample data, known as "training data", in order to make predictions or decisions without being explicitly programmed to do so.

## 1.1 Support Vector Machines
In machine learning, support-vector machines (SVMs) are supervised learning models with associated learning algorithms that analyze data for classification and regression analysis. 

## 1.2 Deep Learning
Deep learning is part of a broader family of machine learning methods based on artificial neural networks with representation learning. Learning can be supervised, semi-supervised or unsupervised.

## 1.3 Natural Language Processing
NLP is a subfield of linguistics, computer science, and AI concerned with the interactions between computers and human language, in particular how to program computers to process and analyze large amounts of natural language data.
""")

    try:
        # 1. Ingest and Chunk
        document_chunks = ingest_and_chunk(test_file_path)
        
        # 2. Build the Index
        retriever = build_hybrid_index(document_chunks)
        
        # 3. Test a Query
        query = "How do computers process human language data?"
        print(f"\n==================================================")
        print(f"TEST QUERY: '{query}'")
        print(f"==================================================")
        
        results = retriever.invoke(query)
        
        # Display the results with their RRF scores
        for i, doc in enumerate(results, 1):
            print(f"\n[Result {i} | RRF Score: {doc.metadata.get('rrf_score', 'N/A')}]")
            print(doc.page_content.strip())
            
    finally:
        # Clean up the test file
        if os.path.exists(test_file_path):
            os.remove