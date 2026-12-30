import hashlib
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

st.set_page_config(page_title="PDF Study Board", page_icon="📚")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Kalam:wght@700&family=Atkinson+Hyperlegible&display=swap');
.stApp p, .stApp li, .stApp textarea {font-family: 'Atkinson Hyperlegible', sans-serif;}
.stApp h1 {font-family: 'Kalam', cursive; font-size: 2.8rem;
           border-bottom: 3px dashed #F2C14E; padding-bottom: .4rem;}
[data-testid="stChatMessage"] {border: 1px solid #3D6656; border-radius: 6px; padding: 1rem;}
</style>
""", unsafe_allow_html=True)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant.\n"
               "Use ONLY the provided context to answer the question.\n"
               "If the answer is not present in the context, say: "
               "\"I could not find the answer in the document.\""),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
])


@st.cache_resource(show_spinner="Getting ready...")
def load_models():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embeddings, ChatGroq(model="openai/gpt-oss-20b")


def read_pdf(file):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    pages = [
        Document(page_content=page.extract_text() or "",
                 metadata={"file": file.name, "page": number})
        for number, page in enumerate(PdfReader(file).pages, start=1)
    ]
    return splitter.split_documents(pages)


def show_sources(sources):
    if sources:
        with st.expander("Passages searched"):
            for label, text in sources:
                st.markdown(f"**{label}**")
                st.text(text)


def reset():
    if st.session_state.get("store"):
        st.session_state.store.delete_collection()
    st.session_state.store = None
    st.session_state.round = st.session_state.get("round", 0) + 1
    st.session_state.files = {}
    st.session_state.messages = []


st.title("PDF Study Board")
st.write("Upload your PDFs, then ask anything about them.")

try:
    embeddings, llm = load_models()
except Exception as error:
    st.error(f"Could not start. Check your .env file and packages.\n\n{error}")
    st.stop()

if "files" not in st.session_state:
    reset()

uploads = st.file_uploader(
    "Upload your PDFs", type=["pdf"], accept_multiple_files=True,
    key=f"uploader{st.session_state.get('round', 0)}")
query = (st.chat_input("Ask a question about your PDFs") or "").strip()

for file in uploads or []:
    key = hashlib.sha256(file.getvalue()).hexdigest()
    if key in st.session_state.files:
        continue
    try:
        with st.spinner(f"Reading {file.name}..."):
            chunks = read_pdf(file)
            if not chunks:
                st.error(f"No text found in {file.name}. It may be a scanned PDF.")
                continue
            if st.session_state.store is None:
                st.session_state.store = Chroma(
                    collection_name=f"s{uuid.uuid4().hex}",
                    embedding_function=embeddings)
            st.session_state.store.add_documents(chunks)
            st.session_state.files[key] = file.name
    except Exception as error:
        st.error(f"Could not read {file.name}.\n\n{error}")

with st.sidebar:
    st.header("Your PDFs")
    for name in st.session_state.files.values():
        st.success(name)
    if not st.session_state.files:
        st.write("Nothing added yet.")
    st.button("Remove all and clear chat", on_click=reset, use_container_width=True)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

if query:
    if st.session_state.store is None:
        st.info("Upload a PDF first, then ask your question again.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your PDFs..."):
                docs = st.session_state.store.max_marginal_relevance_search(
                    query, k=4, fetch_k=10, lambda_mult=0.5)
                context = "\n\n".join(d.page_content for d in docs)
                answer = llm.invoke(PROMPT.invoke(
                    {"context": context, "question": query})).content
            sources = [(f"{d.metadata['file']}, page {d.metadata['page']}",
                        d.page_content) for d in docs]
            st.markdown(answer)
            show_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources})
        except Exception as error:
            st.error(f"Could not get an answer. Please try again.\n\n{error}")