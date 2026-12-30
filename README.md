# PDF Study Board

Upload your PDFs and ask questions about them. PDF Study Board is a Retrieval-Augmented Generation (RAG) app that answers from the passages it finds in your documents.

## Features

- Upload one or more PDFs in the browser
- Ask questions in a chat interface
- See the retrieved passages with file name and page number
- Optional terminal chatbot backed by a saved Chroma database

## Tech stack

Python, Streamlit, LangChain, Chroma, Hugging Face embeddings (`all-MiniLM-L6-v2`), Groq (`openai/gpt-oss-20b`) and pypdf.

## Setup

1. Clone the repository and open its folder.
2. Install the packages:

   ```bash
   pip install -U streamlit python-dotenv pypdf sentence-transformers langchain-core langchain-chroma langchain-groq langchain-huggingface langchain-text-splitters
   ```

3. Create a `.env` file:

   ```
   GROQ_API_KEY=your_key_here
   ```

## Run the web app

```bash
streamlit run app.py --theme.base dark --theme.primaryColor "#F2C14E" --theme.backgroundColor "#163029" --theme.secondaryBackgroundColor "#1F4238" --theme.textColor "#EEF3EC"
```

## Run the terminal chatbot (optional)

Put `DAA_Notes.pdf` in the project folder, then run:

```bash
python rag.py
python main.py
```

Enter `0` to exit.

## How it works

1. Text is extracted from each PDF and split into overlapping chunks.
2. The chunks are turned into embeddings and stored in Chroma.
3. MMR search picks relevant, varied chunks for your question.
4. The model is instructed to answer only from those chunks.

## Limitations

- Scanned or image-only PDFs are not supported.
- Web app uploads are cleared when the page is refreshed.
- Each question is answered independently, without chat history.
- Answers can be wrong, so check them against the retrieved passages.

Retrieved passages and your question are sent to Groq to generate answers, so avoid uploading confidential documents.
