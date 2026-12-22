import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv
from httpx2 import query
from langchain_classic.schema import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.retrievers import ( EnsembleRetriever , BM25Retriever)
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import  TextLoader
from langchain_google_genai import  GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ( GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI)
from langchain_core.callbacks import UsageMetadataCallbackHandler

callback = UsageMetadataCallbackHandler()




env_path = Path(__file__).resolve().parent / ".env"

load_dotenv(dotenv_path=env_path, override=True)

API_key = os.getenv("GEMINI_api_key")

print("ENV FILE EXISTS:", env_path.exists())
print("API KEY LOADED:", bool(API_key)) 
with  tempfile.TemporaryDirectory() as temp_dir:

# loading document from pdf file
    loader = PyPDFLoader("./data/rag_video_transcript_study_notes (2).pdf")
    doc= loader.load()

# splitting the document into chunks

    chunk_size =700 
    chunk_overlap = 50

# crteating a RecursiveCharacterTextSplitter instance to split the document into chunks
    txt_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size , 
                                                    chunk_overlap=chunk_overlap ,
                                                    length_function=len ,
                                                    separators="\n") 


# chunking doc  using the RecursiveCharacterTextSplitter instance
chunks = txt_splitter.split_documents(doc)
# print(f"Number of chunks created: {len(chunks)}")
# print(f"First chunk: {chunks[0]}")

# print(f"Number of chunks created: {len(chunks)}")
# print(f"First chunk: {chunks[0]}")




#  embedding the chunks using gemeni

# - Similarity search
# - MMR (Maximum Marginal Relevance)
# - Metadata-filtered retrieval
# - A custom retriever
# - Hybrid retrieval


embeddings = GoogleGenerativeAIEmbeddings(   model="models/gemini-embedding-001" , google_api_key=API_key) 

vectorstore = FAISS.from_documents(chunks, embeddings  
)

vector_retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

bm25_retriever = BM25Retriever.from_documents(chunks)

bm25_retriever.k = 5

hybrid_retriever = EnsembleRetriever(retrievers=[vector_retriever, bm25_retriever], weights=[0.7, 0.3])

LLM = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=API_key,
        temperature=0.2,
)

# promt 
prompt  = ChatPromptTemplate.from_messages([
"""
You are a helpful assistant.

Answer the question using ONLY the provided context.

If the answer is not present in the context,
say: I don't know based on the provided documents.

Context:
{context}

Question:
{question}

Answer:
"""]
)

query = "What is the main topic of the document?"
retrieved_docs = hybrid_retriever.invoke(query)

# print(f"Retrieved {len(retrieved_docs)} documents for the query: '{retrieved_docs   }'")

# 10. Format retrieved documents
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )

# 11. Create RAG chain
rag_chain = (
    {
        "context": lambda x: format_docs(
            hybrid_retriever.invoke(x["question"])
        ),
        "question": lambda x: x["question"]
    }
    | prompt
    | LLM
    | StrOutputParser()
)

# 12. Invoke chain
response = rag_chain.invoke({
    "question": "What is this file about?"},
        config={"callbacks": [callback]}

)
print("ANSWER:", response)
print("TOKEN USAGE:", callback.usage_metadata)