from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
import json, os
from tqdm import tqdm  # progress bar

def embed_and_store(chunks_dir="chunks", persist_directory="vectordb"):
    embedder = OllamaEmbeddings(model="nomic-embed-text")
    documents = []

    # Load documents
    for fn in os.listdir(chunks_dir):
        if not fn.endswith(".json"):
            continue

        with open(os.path.join(chunks_dir, fn), "r", encoding="utf8") as f:
            items = json.load(f)

        for it in items:
            documents.append(
                Document(
                    page_content=it["page_content"],
                    metadata=it.get("metadata", {})
                )
            )

    print(f"Total chunks to embed: {len(documents)}")

    # Embed documents chunk by chunk with progress
    texts = [doc.page_content for doc in documents]
    metadatas = [doc.metadata for doc in documents]

    embeddings = []
    for text in tqdm(texts, desc="Embedding chunks"):
        embeddings.append(embedder.embed_documents([text])[0])

    # Create Chroma vector DB
    vectordb = Chroma.from_texts(
        texts,
        embedding=embedder,
        metadatas=metadatas,
        persist_directory=persist_directory
    )

    vectordb.persist()
    print("Vector DB created.")

if __name__ == "__main__":
    embed_and_store()

