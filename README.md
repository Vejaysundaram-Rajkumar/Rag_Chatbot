# Build a RAG App — Hands-on Workshop

This public repository is a **learn-by-building workshop** and a working RAG reference app. Fork it to your GitHub account, clone your fork, then customize the app and its knowledge, test what it gets right or wrong, and commit your progress on your own branch.

The [workshop guide](./WALKTHROUGH.md) explains how the codebase works, then gives concrete coding tasks with files to edit, checks to run, and suggested commits. It ends with an answer key that maps concepts to the reference implementation. Try each task before consulting it.

## What you will build

A Python, FastAPI, Gemini, and FAISS assistant that retrieves relevant text from your own files before answering. The workshop uses a fictional portfolio, then explains how to adapt the same RAG pattern to other domains—including what must change for a library catalog.

## Start here

1. Select **Fork** on this repository's GitHub page, then clone your fork.
2. Read [WALKTHROUGH.md](./WALKTHROUGH.md), create a workshop branch, set up Python, and run the offline tests.
3. Use the quick demo below to confirm the sample app works with your Gemini API key.
4. Complete the coding checkpoints: personalize the interface, write testable knowledge, add a chunking test, experiment with retrieval, and improve the domain instructions.
5. Verify each milestone, commit to your branch, and push to your fork—not the original repository.

## Quick demo

The repository includes a clearly fictional [sample profile](./examples/sample_profile.md). It is safe to copy into the ignored `knowledge_base/` folder; no real user data or generated FAISS index is included in the repository.

From the repository root, create a virtual environment and install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
Copy-Item examples\sample_profile.md knowledge_base\profile.md
```

Open `.env`, add your own value for `GEMINI_API_KEY`, and save it. The example owner name already matches the fictional profile. If you need a key, follow [the API-key steps in the walkthrough](./WALKTHROUGH.md#create-a-gemini-api-key-and-keep-it-private). Never commit `.env`.

Build the local index, then start the app:

```powershell
.\.venv\Scripts\python.exe ingest.py
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Open <http://127.0.0.1:8000> and ask **“What app did Jordan build?”** The answer should mention PantryPal and should be grounded in the sample profile. The first indexing and chat requests send text to Gemini and use your API quota. Stop the server with `Ctrl+C`.

On macOS or Linux, use `python3 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt`, `cp .env.example .env`, `cp examples/sample_profile.md knowledge_base/profile.md`, then `.venv/bin/python ingest.py` and `.venv/bin/python -m uvicorn main:app --reload`.

For the full explanation, coding tasks, verification steps, and answer key, continue with [WALKTHROUGH.md](./WALKTHROUGH.md).

## Important before running or sharing

Live indexing and chat use a Gemini API key and send text to the configured Gemini service. Keep your key in local `.env`, never in Git. Each learner creates `.venv` locally; it is ignored and does not belong in the repository. Generated FAISS indexes and local knowledge-base files are also ignored by default; use only fictional or shareable material and review `git status` before every commit.

The app is a learning reference, not a production-ready public service. Review the walkthrough's privacy, evaluation, and publishing guidance before deploying or sharing it. This repository is licensed under the [MIT License](./LICENSE), which permits reuse subject to its attribution and warranty terms.
