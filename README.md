# Rag_Chatbot | PortfolioGPT RAG Workshop

PortfolioGPT is a learn-by-building retrieval-augmented generation (RAG) application in Python. It reads `.txt`, `.md`, and `.pdf` files from a local knowledge base, creates Gemini embeddings, stores those vectors in a local FAISS index, retrieves relevant text for a question, and asks Gemini to answer using that text.

The project demonstrates a complete RAG workflow with FastAPI, Gemini, FAISS, NumPy, and PyMuPDF. A fictional portfolio profile is included so beginners can explore the app safely before replacing it with their own permitted source material.

## Three Main Learning Resources

### 01. End-to-End Implementation

This repository contains the complete, working implementation. You can:

- Explore the source code for ingestion, retrieval, generation, and the browser interface.
- Run the application locally.
- Build the FAISS index from a `.txt`, `.md`, or `.pdf` knowledge base.
- Ask questions through a FastAPI endpoint or the browser chat.
- Experiment with chunk size, overlap, retrieval distance, identities, and source documents.
- Fork and customise the app for another single-person or domain-specific knowledge base.

### 02. Code Walkthrough - Your Implementation Companion

Follow the [Code Walkthrough](./WALKTHROUGH.md) to understand the implementation and build your own version step by step. It explains the RAG idea, setup, build-time and question-time flows, important scripts and functions, practical exercises, and common troubleshooting.

It is intended to be used alongside the code, not as a substitute for reading and running it.

### 03. Companion PDF - Project and RAG Concepts

A companion PDF covering this project and RAG concepts will be published as an asset on this repository's GitHub Releases page. Release assets keep versioned PDFs separate from the source code. The PDF will be available after the first release is published. Until then, the [Code Walkthrough](./WALKTHROUGH.md) provides the project guide.

## How to Use This Repository

1. Until the companion PDF is released, start with the walkthrough's [Mental model](./WALKTHROUGH.md#mental-model) and [Who does what?](./WALKTHROUGH.md#who-does-what).
2. Explore this README and the working implementation to see the complete system.
3. Follow the [Code Walkthrough](./WALKTHROUGH.md) for implementation checkpoints and exercises.
4. Experiment with the sample profile, retrieval settings, interface, tests, and knowledge sources.

Experienced developers can go directly to [Architecture and Workflow](#architecture-and-workflow) and [Project Structure](#project-structure).

## Getting Started

### Prerequisites

- Python 3.10 or newer. The source uses type syntax such as `str | None`.
- `pip` and `venv`.
- A Google Gemini API key for indexing and live chat.
- Internet access for Gemini embedding and generation requests.
- A local browser for the chat interface.

The offline `pytest` suite does not require an API key or network access.

### Clone the Repository

Clone the public repository:

```sh
git clone https://github.com/Vejaysundaram-Rajkumar/Rag_Chatbot.git
cd Rag_Chatbot
```

### Install Dependencies

The project uses `requirements.txt` and a local virtual environment.

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS or Linux:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### Environment Configuration

Copy the tracked example file:

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS or Linux:

```sh
cp .env.example .env
```

Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/apikey), then open `.env` and replace the placeholder:

```dotenv
GEMINI_API_KEY=your_api_key_here
```

The other settings are optional and have defaults in the application. Add them to `.env` only when you want to customise them.

The available settings are:

| Variable | Required | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | Yes, for live indexing and chat | Authenticates to Gemini. |
| `GEMINI_MODEL` | No | Generation model. Defaults to `gemini-3.5-flash-lite`. |
| `EMBEDDING_MODEL` | No | Embedding model. Defaults to `gemini-embedding-001`. |
| `OWNER_NAME` | No | Primary identity used in the system prompt. |
| `OWNER_ALIASES` | No | Alternate names for the same identity. |
| `CHUNK_SIZE` | No | Maximum characters per source chunk. Defaults to `800`. |
| `CHUNK_OVERLAP` | No | Repeated characters between adjacent chunks. Defaults to `120`. |

Keep your own credentials in `.env`. `.env`, `knowledge_base/*`, and `faiss_index/` are ignored by Git. Never commit API keys or private source documents. The `.env.example` file contains only a placeholder for the required API key.

### Prepare a Knowledge Base

Copy the fictional sample into the ignored knowledge-base folder:

Windows PowerShell:

```powershell
Copy-Item examples\sample_profile.md knowledge_base\profile.md
```

macOS or Linux:

```sh
cp examples/sample_profile.md knowledge_base/profile.md
```

You can replace or add `.txt`, `.md`, or `.pdf` files. Use fictional or explicitly shareable information. Live indexing sends document text to Gemini and uses API quota.

### Run the Application

Run the offline tests:

Windows:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

macOS or Linux:

```sh
.venv/bin/python -m pytest -q
```

Build the local index:

Windows:

```powershell
.\.venv\Scripts\python.exe ingest.py
```

macOS or Linux:

```sh
.venv/bin/python ingest.py
```

Start the FastAPI server:

Windows:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

macOS or Linux:

```sh
.venv/bin/python -m uvicorn main:app --reload
```

Open <http://127.0.0.1:8000>. Try:

- "What app did Jordan build?"
- "What education did Jordan complete?"
- "What is Jordan looking for?"

Stop Uvicorn with `Ctrl+C`. The app does not build or update the index when the server starts, and no index is included in a fresh clone.

The API is available at `GET /`, `POST /api/rag`, and the generated FastAPI documentation at <http://127.0.0.1:8000/docs>. `POST /api/rag` accepts `{"query":"your question"}` and returns `{"answer":"..."}`. Queries must contain 1 to 1,000 characters.

## Architecture and Workflow

There are two separate workflows:

1. `ingest.py` reads source files, normalizes text, creates chunks, embeds them with Gemini, and writes a FAISS index plus the matching chunk strings.
2. `main.py` serves the browser and API. `rag.py` embeds the question, searches the local index, optionally adds normalized intent text, and sends relevant context to Gemini for generation.

```mermaid
flowchart LR
    source["knowledge_base: TXT, MD, or PDF"]
    ingest["ingest.py"]
    geminiEmbed["Gemini embedding API"]
    index[("faiss_index/kb.index")]
    chunks[("faiss_index/chunks.pkl")]

    browser["Browser and JavaScript"]
    fastapi["main.py: GET / and POST /api/rag"]
    rag["rag.py: retrieval"]
    geminiAnswer["Gemini generation API"]

    source --> ingest
    ingest --> geminiEmbed
    geminiEmbed --> index
    ingest --> chunks

    browser -->|"POST /api/rag"| fastapi
    fastapi --> rag
    rag -->|"Embed question"| geminiEmbed
    rag -->|"Search"| index
    chunks -->|"Map positions to text"| rag
    rag -->|"Context and question"| geminiAnswer
    geminiAnswer -->|"Answer JSON"| browser
```

Important components:

- `ingest.py` extracts PDF text with PyMuPDF, chunks text, and builds `IndexFlatL2`.
- `gemini_client.py` creates the Gemini client, calls embedding APIs, and retries HTTP 429 responses.
- `rag.py` detects simple portfolio intents, normalizes selected queries, retrieves nearby chunks, and creates the grounded generation prompt.
- `main.py` validates requests with Pydantic and exposes the chat page and RAG endpoint.
- `templates/chatbot.html`, `static/chatbot.css`, and `static/chatbot.js` provide the browser interface.

Retrieval returns up to three chunks. The nearest L2 distance must be at or below `1.5` or the app reports that no context is available. `rag.py` loads the index and chunk file during import, so Uvicorn must start after successful ingestion.

## Technologies Used

| Technology | Role |
| --- | --- |
| Python 3.10+ | Core ingestion, retrieval, generation, and server code. |
| FastAPI | ASGI application and REST endpoints. |
| Uvicorn | Local development server. |
| Pydantic | Validates the `RAGQuery` request body. |
| Google Gen AI SDK (`google-genai`) | Gemini embeddings and content generation. |
| FAISS | Stores vectors locally and performs nearest-vector search. |
| NumPy | Converts Gemini embedding values into a float array. |
| PyMuPDF (`pymupdf`) | Extracts text from PDF knowledge-base files. |
| python-dotenv | Loads local environment settings. |
| HTML, CSS, and JavaScript | Renders the browser chat and calls `/api/rag`. |
| pytest | Runs deterministic offline chunking tests. |

## Project Structure

```text
Rag_Chatbot/
|-- examples/
|   `-- sample_profile.md       # Fictional, tracked source document
|-- knowledge_base/
|   `-- .gitkeep                # Local TXT, MD, and PDF sources; ignored
|-- faiss_index/                # Generated index and chunks; ignored
|-- static/
|   |-- chatbot.css             # Browser chat styles
|   `-- chatbot.js              # POSTs questions and renders answers
|-- templates/
|   `-- chatbot.html            # Chat interface
|-- tests/
|   `-- test_ingest.py          # Offline chunking tests
|-- .env.example                # Non-secret environment template
|-- .gitignore
|-- gemini_client.py            # Gemini client, retry, and embeddings
|-- ingest.py                   # Source ingestion and index creation
|-- main.py                     # FastAPI routes
|-- rag.py                      # Intent detection, retrieval, and generation
|-- pytest.ini
|-- requirements.txt
|-- README.md
|-- WALKTHROUGH.md
`-- LICENSE
```

The `.venv/` directory is created locally and ignored. A fresh clone does not contain `knowledge_base/profile.md` or `faiss_index/`.

## Testing

The current automated suite tests chunk creation and validation in [test_ingest.py](./tests/test_ingest.py):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

It covers short text, chunk size, overlap, and invalid chunk settings. It does not require Gemini, an index, or Uvicorn. There are no configured browser or API integration tests yet.

## Limitations and Future Improvements

Implemented boundaries:

- The app serves a single fixed identity whose details come from environment variables and source documents.
- Retrieval uses a basic intent match and an `IndexFlatL2` distance threshold.
- It has no authentication, authorization, persistent chat history, audit trail, or production service controls.
- PDF support depends on text extraction and may not preserve tables or complex layouts reliably.
- The app keeps generated FAISS files locally and sends source text and questions to Gemini during live use.
- A prompt instructs the model and limits context use, but does not create a security boundary.
- The model and retrieval output can still be wrong or incomplete.

Potential improvements:

- Add API integration and browser tests.
- Add configurable retrieval thresholds and chunk settings through a validated interface.
- Support richer document metadata and citations.
- Replace basic intent normalization with more advanced query routing.
- Add authentication and deployment controls.
- Add persistent or rate-limited chat storage.
- Evaluate retrieval quality with a fixed question-and-answer dataset.
- Add a dedicated concept handbook covering RAG, embeddings, vector search, prompt grounding, privacy, and trade-offs.

These improvements are suggestions, not implemented features.

## About VJ Builds

VJ Builds is about learning by building - understanding the concepts, exploring practical implementations, and developing the skills to create real-world technology solutions.

Explore the code, run it locally, fork the repository, experiment safely, and build your own version.
