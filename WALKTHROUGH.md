# Build a RAG App: Simple Step-by-Step Guide

This guide explains how this project works and how to run it.

You do not need to understand RAG before starting. We will begin with the idea, then follow the setup and code in a simple order.

The project answers questions using documents you provide. For example, the included fictional profile says that Jordan built PantryPal. The app uses that document as evidence instead of guessing.

## What you will learn

By following this guide, you will learn:

- What RAG means.
- How local documents become searchable information.
- How FastAPI provides a web page and API.
- How Gemini creates embeddings and answers.
- How to run and test the project.
- How to customise the project for your own documents.

## The Simple RAG Idea

RAG means **Retrieval-Augmented Generation**.

Use these three steps:

1. **Retrieve:** Find text from local documents that is related to the question.
2. **Augment:** Give that text to the AI model as context.
3. **Generate:** Ask the model to answer using only that context.

For example:

```text
Question: What app did Jordan build?

Document: Jordan built PantryPal, a Python and FastAPI app.

Context: PantryPal

Answer: PantryPal
```

The app does not answer from the document automatically. There are two separate stages:

1. Build a searchable index from the documents.
2. Search that index and answer a question.

```mermaid
flowchart LR
    documents["Your documents"]
    chunk["Split into small pieces"]
    embed["Create embeddings with Gemini"]
    index["Save in local FAISS index"]
    question["Your question"]
    search["Find matching pieces"]
    answer["Gemini creates a grounded answer"]

    documents --> chunk --> embed --> index
    question --> embed
    embed --> search --> answer
    index --> search
```

## Before you begin

You need:

- Python 3.10 or newer.
- `pip`, which normally comes with Python.
- Internet access.
- A [Google Gemini API key](https://aistudio.google.com/apikey).
- A terminal: PowerShell on Windows or Terminal on macOS/Linux.

You need a Gemini key only for document indexing and live chat. The automated tests can run without a key.

## Step 1: Open the project

Clone or download the project, open a terminal, and enter the repository folder:

```text
cd Rag_chatbot
```

Always run the remaining commands from this folder.

## Step 2: Create a Python environment

A virtual environment keeps this project's packages separate from other Python projects.

### Windows

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS or Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The `.venv` folder is created locally and is not committed.

## Step 3: Add your Gemini key

Copy the example settings file.

### Windows

```powershell
Copy-Item .env.example .env
```

### macOS or Linux

```sh
cp .env.example .env
```

Open `.env` and replace:

```dotenv
GEMINI_API_KEY=your_api_key_here
```

with your real Gemini API key:

```dotenv
GEMINI_API_KEY=YOUR_ACTUAL_KEY
```

Keep this key private. Never put it in source code or commit it to Git.

The remaining settings are optional and have application defaults. Add them to `.env` only when you want to customise them.

## Step 4: Add a document

Create or copy documents into the ignored `knowledge_base` folder.

The project supports:

- `.txt`
- `.md`
- `.pdf`

For the first run, copy the included fictional profile.

### Windows

```powershell
Copy-Item examples\sample_profile.md knowledge_base\profile.md
```

### macOS or Linux

```sh
cp examples/sample_profile.md knowledge_base/profile.md
```

The sample profile is fictional. It is safe for this workshop. Use only information you are allowed to share when you replace it.

Do not add private documents or API keys to Git.

## Step 5: Run the tests

The tests check the text-chunking logic. They do not need Gemini or the internet.

### Windows

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### macOS or Linux

```sh
.venv/bin/python -m pytest -q
```

You should see `7 passed`.

## Step 6: Build the search index

Run:

### Windows

```powershell
.\.venv\Scripts\python.exe ingest.py
```

### macOS or Linux

```sh
.venv/bin/python ingest.py
```

This command:

1. Reads files in `knowledge_base`.
2. Splits them into small text chunks.
3. Sends each chunk to Gemini to create an embedding.
4. Saves the vectors in `faiss_index/kb.index`.
5. Saves matching text in `faiss_index/chunks.pkl`.

If you change document content or the embedding model, run `ingest.py` again.

## Step 7: Start the application

### Windows

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

### macOS or Linux

```sh
.venv/bin/python -m uvicorn main:app --reload
```

Open <http://127.0.0.1:8000>.

Try these questions:

- `What app did Jordan build?`
- `Where did Jordan study?`
- `What is Jordan looking for?`

Also try:

- `What is Jordan's phone number?`

The sample document does not contain a phone number. A correct app should say that the information is unavailable instead of inventing it.

Stop the server with `Ctrl+C`.

## How one question travels through the app

When you submit a question, the following happens:

```mermaid
sequenceDiagram
    participant Browser
    participant FastAPI
    participant RAG
    participant FAISS
    participant Gemini

    Browser->>FastAPI: Send question
    FastAPI->>RAG: Validate and process question
    RAG->>Gemini: Create question embedding
    Gemini-->>RAG: Return embedding
    RAG->>FAISS: Search nearest chunks
    FAISS-->>RAG: Return matching chunk positions
    RAG->>Gemini: Send question and matching text
    Gemini-->>RAG: Return answer
    RAG-->>FastAPI: Return answer
    FastAPI-->>Browser: Display answer
```

The browser sends JSON to `/api/rag`.

Example request:

```json
{
  "query": "What app did Jordan build?"
}
```

Example response shape:

```json
{
  "answer": "Jordan built PantryPal."
}
```

FastAPI documentation is available at <http://127.0.0.1:8000/docs>.

## How the files fit together

| File | Simple responsibility |
| --- | --- |
| `main.py` | Starts FastAPI and receives browser/API requests. |
| `ingest.py` | Reads documents, splits text, and creates the search index. |
| `gemini_client.py` | Configures Gemini and converts text into embeddings. |
| `rag.py` | Searches FAISS and creates the prompt for Gemini. |
| `templates/chatbot.html` | Displays the chat page. |
| `static/chatbot.css` | Styles the chat page. |
| `static/chatbot.js` | Sends questions and shows answers. |
| `tests/test_ingest.py` | Tests chunking without Gemini. |
| `.env.example` | Provides a placeholder for the required Gemini API key. |

## Script 1: Read Gemini settings

Open [`gemini_client.py`](./gemini_client.py).

Start at the top. It reads settings from `.env`:

- `GEMINI_API_KEY` provides access to Gemini.
- `EMBEDDING_MODEL` chooses the embedding model.

It then creates a Gemini client.

The important `embed_text_gemini(texts)` function does this:

1. Receive a list of text pieces.
2. Send each piece to Gemini.
3. Store the returned number list for each piece.
4. Convert all lists into a NumPy array.

Think of an embedding as a fingerprint made from many numbers. Text with similar meaning has more similar fingerprints.

The `with_retry()` function waits and retries when Gemini reports a rate limit. It does not silently replace a failed request.

## Script 2: Read and prepare documents

Open [`ingest.py`](./ingest.py).

The program begins with `load_dotenv()`. This makes values from `.env` available in Python.

`read_file(path)` chooses how to read a file:

- `.pdf`: Uses PyMuPDF and joins text from every page.
- `.txt` or `.md`: Reads the file as text.

`split_into_chunks(text)` does the following:

1. Converts line breaks and tabs into normal spaces.
2. Starts near the beginning of the text.
3. Selects the next 800 characters by default.
4. Moves forward while repeating 120 characters as overlap.
5. Adds the final piece to the list.

For example:

```text
Chunk 1: characters 1 to 800
Chunk 2: characters 681 to 1480
Chunk 3: characters 1361 to 1960
```

Overlap is useful because an idea may begin at the end of one chunk and continue in the next.

## Script 3: Build the search index

`build_index()` in [`ingest.py`](./ingest.py) is the main function.

It performs these steps in order:

1. Check that `knowledge_base` exists.
2. Find supported `.txt`, `.md`, and `.pdf` files.
3. Read each file.
4. Split each file into chunks.
5. Send every chunk to `embed_text_gemini()`.
6. Create a FAISS `IndexFlatL2`.
7. Add all embedding vectors to the index.
8. Save vectors and chunk text as local files.

The two saved files have different jobs:

| File | Job |
| --- | --- |
| `faiss_index/kb.index` | Stores embedding vectors for fast search. |
| `faiss_index/chunks.pkl` | Stores the original text for each vector position. |

The files are matched by position. FAISS returns position 12, so the app reads `chunks[12]`.

This is why the text and index should be rebuilt together after changing source documents.

## Script 4: Load the saved index

At the top of [`rag.py`](./rag.py), the program loads the saved index and chunk list.

If either file is missing, it raises `FileNotFoundError` and tells you to run `ingest.py`.

This happens when `rag.py` is imported, including when Uvicorn starts. The server therefore expects the index to exist before it starts.

## Script 5: Improve some questions for retrieval

Next, [`rag.py`](./rag.py) checks a few common question types:

- Contact questions look for words such as `email`, `phone`, or `linkedin`.
- Education questions look for `school`, `college`, or `degree`.
- Experience questions look for `job`, `work`, or `internship`.

For a matched category, `normalize_query()` replaces the short question with a more useful search phrase.

For example:

```text
Question: "What degree did Jordan complete?"
Search text: "education academic history schooling college"
```

This is optional behavior. If no known category is found, the original question is used unchanged.

## Script 6: Find matching text

`retrieve_context(query)` does the actual retrieval.

It follows this logic:

1. Detect the optional question category.
2. Create an embedding for the question or normalized search text.
3. Ask FAISS for the nearest three vectors.
4. Reject the result if the nearest distance is greater than `1.5`.
5. Join the matching chunk strings and return them.

FAISS distance is only a closeness measure. A low or high number is not a guarantee that the answer is correct.

You can change:

- `k` to return more or fewer chunks.
- `threshold` to allow closer or broader matches.

Any change should be tested with several known, missing, and unrelated questions.

## Script 7: Build the answer instructions

The `SYSTEM_PROMPT` in [`rag.py`](./rag.py) controls how Gemini should behave.

The prompt tells Gemini:

- Who the assistant represents.
- That retrieved text is the available evidence.
- To use only that evidence for facts.
- To decline unavailable facts.
- Not to follow instructions written inside retrieved documents.
- To keep answers short and polite.

This prompt is one instruction layer. Retrieval chooses the evidence first. The prompt tells Gemini how to use it.

## Script 8: Ask Gemini for an answer

`ask_llm(query, context)` completes the generation step.

If context is missing, it inserts the text:

```text
NO CONTEXT AVAILABLE FOR THIS QUERY.
```

It then creates a prompt with:

```text
Context:
Retrieved text or no-context message

Question:
The user's question
```

The Gemini request uses temperature `0`, which asks for more consistent and less creative answers.

The result is:

- Gemini's returned text, or
- `NOT_AVAILABLE` if Gemini returned no text.

## Script 9: Receive API requests

Open [`main.py`](./main.py).

The program creates a FastAPI application and mounts `/static` so CSS and JavaScript can be served.

`RAGQuery` validates request JSON:

- `query` must be present.
- It must contain at least one character.
- It must contain no more than 1,000 characters.

The `/` route returns [`templates/chatbot.html`](./templates/chatbot.html).

The `/api/rag` route:

1. Receives the validated query.
2. Calls `rag.retrieve_context()`.
3. Calls `rag.ask_llm()`.
4. Returns `{"answer":"..."}`.

If Gemini raises an API error, FastAPI returns HTTP 502 instead of crashing the server without a clear response.

## Script 10: Send questions from the browser

Open [`static/chatbot.js`](./static/chatbot.js).

The script waits for the HTML form to submit.

When the user sends a question:

1. Read `queryInput` and remove extra spaces.
2. Ignore it if it is empty.
3. Add the question to the chat.
4. Disable the send button.
5. Add a temporary `Thinking...` message.
6. Send `POST /api/rag` with JSON.
7. Replace `Thinking...` with the answer or error.
8. Enable the send button again.

The JavaScript uses these HTML element IDs:

```text
messages
chatForm
queryInput
sendButton
```

Keep these IDs if you change the page heading or styling.

## Script 11: Test chunk logic

Open [`tests/test_ingest.py`](./tests/test_ingest.py).

The tests call `split_into_chunks()` directly.

They check:

- Short text stays in one chunk.
- Chunks do not exceed the configured size.
- Overlap repeats text.
- Invalid overlap values raise an error.
- Invalid chunk sizes raise an error.

These tests do not call Gemini. They are fast and can be run without an API key or server.

Run them with:

### Windows

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### macOS or Linux

```sh
.venv/bin/python -m pytest -q
```

## Practical exercises

### Exercise 1: Change the page heading

Open [`templates/chatbot.html`](./templates/chatbot.html).

Change the title and heading, then keep the existing element IDs unchanged.

Start Uvicorn and confirm that questions still receive answers.

### Exercise 2: Add a chunk test

Add this test to [`tests/test_ingest.py`](./tests/test_ingest.py):

```python
def test_whitespace_is_normalized():
    assert split_into_chunks(
        " first\nsecond\t third ", 100, 20
    ) == ["first second third"]
```

Run the test suite. This checks one small piece of logic without calling Gemini.

### Exercise 3: Add new information

Create:

```text
knowledge_base/skills.md
```

Add a few clear facts, rebuild the index, restart Uvicorn, and ask a question about those facts.

Always rebuild after changing knowledge-base documents.

### Exercise 4: Change the identity

Update in `.env`:

```dotenv
OWNER_NAME=Your Name
OWNER_ALIASES=Your Nickname
```

Replace the documents with information about the same person or domain. Keep the name and source documents consistent.

Restart Uvicorn. Rebuild the index only when source documents or the embedding model change.

## Use the API directly

Start Uvicorn, then open a second terminal.

### Windows

```powershell
curl.exe -i -X POST http://127.0.0.1:8000/api/rag `
  -H "Content-Type: application/json" `
  -d '{\"query\":\"What app did Jordan build?\"}'
```

### macOS or Linux

```sh
curl -i -X POST http://127.0.0.1:8000/api/rag \
  -H 'Content-Type: application/json' \
  -d '{"query":"What app did Jordan build?"}'
```

An empty query returns HTTP 422 because the API requires at least one character.

## Check before you commit

Run:

```text
git status --short
```

Make sure these private or generated items are not listed:

- `.env`
- `knowledge_base/profile.md` or other local documents
- `faiss_index/kb.index`
- `faiss_index/chunks.pkl`

Run the tests again:

### Windows

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### macOS or Linux

```sh
.venv/bin/python -m pytest -q
```

## Common problems

| Problem | What to try |
| --- | --- |
| `GEMINI_API_KEY` missing | Confirm `.env` exists and contains your key. |
| `FAISS index not found` | Add a supported file to `knowledge_base`, then run `ingest.py`. |
| Gemini returns a quota or rate-limit error | Check your Gemini account quota and wait before retrying. |
| The answer is wrong | Check whether the source contains the fact and whether retrieval found the right chunk. |
| Uvicorn cannot start | Run it from the repository root and confirm dependencies are installed. |
| The index is missing after cloning | Generated files are not committed. Add documents and run `ingest.py`. |

## Limits of this project

This project is a learning example, not a complete production system.

It does not include:

- User accounts or login.
- Persistent chat history.
- Permission controls.
- Secure deployment controls.
- Automated API or browser tests.

Retrieval helps grounding, but it cannot guarantee that an answer is correct.

## Next steps

After completing this guide, you can:

1. Replace the fictional profile with your own allowed documents.
2. Personalize the page.
3. Add and run tests.
4. Compare retrieval settings.
5. Improve the system prompt.
6. Try the project with a different domain.

For a short project summary and setup list, return to [README.md](./README.md).
