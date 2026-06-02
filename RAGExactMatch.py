import os
import re
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever


# =========================================================
# 1. LOAD ENVIRONMENT VARIABLES (SECURE CONFIG)
# =========================================================
load_dotenv()

AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")


# =========================================================
# 2. INITIALIZE AZURE OPENAI EMBEDDINGS
# =========================================================
# This converts text into vector embeddings for semantic search
embeddings = AzureOpenAIEmbeddings(
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_API_KEY,
    api_version=AZURE_API_VERSION,
    azure_deployment="text-embedding-3-small"  # Must match Azure deployment name
)


# =========================================================
# 3. QUERY CLASSIFICATION (HYBRID ROUTING LOGIC)
# =========================================================
def is_exact_id_query(query: str) -> bool:
    """
    Detects whether query is an exact ID-based lookup (e.g., Order #1234).

    This helps route queries to BM25 (keyword search) instead of vector search.
    """
    pattern = r'\b(order|invoice|ticket)?\s*#?\d+\b'
    return bool(re.search(pattern, query.lower()))


# =========================================================
# 4. SAMPLE DOCUMENT STORE (CAN BE REPLACED WITH FILE/DB)
# =========================================================
docs = [
    Document(page_content="""
        Order #1766
        Customer: John Doe
        Status: Delivered
        Item: Laptop
        Delivery Date: 2025-02-10
    """),

    Document(page_content="""
        Order #1767
        Customer: Alice Smith
        Status: Processing
        Item: Phone Charger
        Delivery Date: 2025-02-15
    """),

    Document(page_content="""
        Leave Policy V3 (2025 - Current)
        Employees are entitled to:
        - 25 days annual leave
        - 10 sick leaves
        - 5 casual leaves

        This policy replaces previous versions
    """)
]


# =========================================================
# 5. BUILD RETRIEVERS (ONE-TIME INITIALIZATION)
# =========================================================

# Keyword-based retrieval (fast for IDs, exact matches)
bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k = 1

# Semantic vector search (meaning-based retrieval)
vectorstore = FAISS.from_documents(docs, embeddings)


# =========================================================
# 6. HYBRID SEARCH ENGINE
# =========================================================
def hybrid_search(query: str, k: int = 1):
    """
    Routes query to best retrieval method:
    - BM25 for exact IDs (Order #, Invoice #)
    - FAISS for semantic meaning search
    """

    if is_exact_id_query(query):
        print("\nUsing BM25 (Keyword Search)")
        results = bm25_retriever.get_relevant_documents(query)
    else:
        print("\nUsing FAISS (Semantic Search)")
        results = vectorstore.similarity_search(query, k=k)

    return results


# =========================================================
# 7. MAIN EXECUTION (TEST)
# =========================================================
if __name__ == "__main__":

    query = "Order #1766"

    results = hybrid_search(query, k=1)

    print("\n================ RESULTS ================\n")

    for i, doc in enumerate(results):
        print(f"Result {i+1}")
        print(doc.page_content)
        print("----------------------------------------")