from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os, glob, json

def load_and_split(pdf_path, chunk_size=1000, chunk_overlap=200):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    return splitter.split_documents(docs)

def main():
    os.makedirs("chunks", exist_ok=True)

    for p in glob.glob("data/*.pdf"):
        print("Processing:", p)

        docs = load_and_split(p)

        # Convert documents to a JSON-serializable structure
        out = [
            {"page_content": d.page_content, "metadata": d.metadata}
            for d in docs
        ]

        # Output filename
        fn = os.path.join("chunks", os.path.basename(p) + ".json")

        with open(fn, "w", encoding="utf8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

        print("Saved:", fn)

if __name__ == "__main__":
    main()

