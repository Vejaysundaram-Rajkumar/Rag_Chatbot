import os
import time
from collections.abc import Callable

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY or GEMINI_API_KEY == "your_api_key_here":
    raise ValueError("Set GEMINI_API_KEY in .env before running the app")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
client = genai.Client(api_key=GEMINI_API_KEY)


def with_retry(call: Callable[[], object], attempts: int = 4) -> object:
    """Retry Gemini requests when the API reports a rate limit."""
    for attempt in range(attempts):
        try:
            return call()
        except errors.APIError as error:
            if error.code == 429 and attempt < attempts - 1:
                time.sleep(5 * 2**attempt)
                continue
            raise
    raise RuntimeError("Gemini request failed after all retry attempts")


def embed_text_gemini(texts: list[str]) -> np.ndarray:
    embeddings = []
    for text in texts:
        response = with_retry(
            lambda: client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=text,
            )
        )
        embeddings.append(response.embeddings[0].values)
    return np.array(embeddings, dtype="float32")
