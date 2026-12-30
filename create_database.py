from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
pdf_path = BASE_DIR / "DAA_Notes.pdf"

if not pdf_path.exists():
    raise FileNotFoundError(f"PDF not found: {pdf_path}")

reader = PdfReader(str(pdf_path))
docs = []
for page_number, page in enumerate(reader.pages):
    text = (page.extract_text() or "").strip()
    if text:
        docs.append(Document(
            page_content=text,
            metadata={"source": str(pdf_path), "page": page_number},
        ))

if not docs:
    raise ValueError("No text found in the PDF. It may be scanned and need OCR.")

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Fixed IDs stop duplicate entries when you run the script again
ids = [f"{pdf_path.name}-{i}" for i in range(len(chunks))]

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    ids=ids,
    persist_directory=str(BASE_DIR / "Chroma_db"),
)

print(f"Stored {len(chunks)} chunks.")

# Quick test
for doc in vectorstore.similarity_search("What is the Master Theorem?", k=2):
    print("\n---", doc.metadata["page"], "---")
    print(doc.page_content[:300])