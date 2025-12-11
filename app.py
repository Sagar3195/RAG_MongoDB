"""
app.py
Simple RAG (Retrieval-Augmented Generation) pipeline using:
- MongoDB as a vector store
- LangChain for embeddings and retrieval
- Google GenAI model for text generation
"""

# -------------------------------
# 1. Install dependencies (run once)
# -------------------------------
# pip install langchain pymongo sentence-transformers google-generativeai

# -------------------------------
# 2. Imports
# -------------------------------
from langchain.vectorstores import MongoDBAtlasVectorSearch
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.chat_models import ChatGooglePalm
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document
from pymongo import MongoClient
import google.generativeai as genai

# -------------------------------
# 3. Configuration
# -------------------------------
# MongoDB connection
MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "rag_db"
COLLECTION_NAME = "documents"
client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

# Google GenAI API key
genai.configure(api_key="YOUR_GOOGLE_GENAI_API_KEY")

# -------------------------------
# 4. Initialize embedding and vector store
# -------------------------------
embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = MongoDBAtlasVectorSearch(
    embedding_function=embedding_model,
    connection_string=MONGO_URI,
    db_name=DB_NAME,
    collection_name=COLLECTION_NAME,
)

# -------------------------------
# 5. Initialize Google GenAI LLM
# -------------------------------
chat_model = ChatGooglePalm(model_name="chat-bison-001")

# -------------------------------
# 6. Define RAG helper functions
# -------------------------------
def add_documents(texts):
    """
    Add a list of text documents to MongoDB vector store
    """
    docs = [Document(page_content=text) for text in texts]
    vectorstore.add_documents(docs)
    print(f"{len(docs)} documents added to vector store.")

def get_rag_answer(query, k=2):
    """
    Retrieve top-k relevant documents and generate answer using Google GenAI
    """
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})
    qa_chain = RetrievalQA.from_chain_type(
        llm=chat_model,
        chain_type="stuff",
        retriever=retriever,
    )
    return qa_chain.run(query)

# -------------------------------
# 7. Add sample documents (only once)
# -------------------------------
sample_docs = [
    "Python is a versatile programming language.",
    "MongoDB is a popular NoSQL database used for storing JSON-like documents.",
    "Google GenAI provides advanced generative AI APIs for natural language tasks."
]

add_documents(sample_docs)

# -------------------------------
# 8. Ask questions using RAG
# -------------------------------
query = "Tell me about NoSQL databases"
answer = get_rag_answer(query)
print("Answer:", answer)


"""✅ How this script works:

Connects to MongoDB to store embeddings.

Embeds documents using SentenceTransformer.

Retrieves top-k relevant documents for a query.

Generates answer with Google GenAI (chat-bison-001).

Reusable functions: add_documents(texts) and get_rag_answer(query) make it easy to expand."""