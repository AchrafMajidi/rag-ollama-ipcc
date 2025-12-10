from fastapi import FastAPI
from pydantic import BaseModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

app = FastAPI()

# Initialize embeddings
embedding_fn = OllamaEmbeddings(model="nomic-embed-text")

# Initialize Chroma vector store
vectordb = Chroma(
    collection_name="my_collection",
    persist_directory="vectordb",
    embedding_function=embedding_fn
)

# Create retriever
retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# Initialize LLM
llm = ChatOllama(model="llama3.1", temperature=0.0)

# Define prompt template
template = """Use the context to answer the question.
If you don't know, say "I don't know."

Context:
{context}

Question: {question}

Answer:"""

prompt = ChatPromptTemplate.from_template(template)

# Helper function to format docs
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Create the RAG chain using LCEL (LangChain Expression Language)
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# Pydantic model for input
class QueryIn(BaseModel):
    question: str

# FastAPI route
@app.post("/ask")
def ask(q: QueryIn):
    # Get the answer
    answer = rag_chain.invoke(q.question)
    
    # Get source documents separately
    source_docs = retriever.invoke(q.question)
    
    return {
        "answer": answer,
        "sources": [doc.metadata for doc in source_docs]
    }
