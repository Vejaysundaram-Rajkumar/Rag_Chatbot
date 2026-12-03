import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google.genai import errors
from pydantic import BaseModel, Field

import rag

logger = logging.getLogger("rag")

app = FastAPI(title="PortfolioGPT")
app.mount("/static", StaticFiles(directory="static"), name="static")


class RAGQuery(BaseModel):
    query: str = Field(min_length=1, max_length=1000)


@app.get("/")
def chatbot_page() -> FileResponse:
    return FileResponse("templates/chatbot.html")


@app.post("/api/rag")
def rag_endpoint(request: RAGQuery) -> dict[str, str]:
    try:
        context = rag.retrieve_context(request.query)
        answer = rag.ask_llm(request.query, context)
    except errors.APIError as error:
        logger.exception("Gemini API call failed")
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API error ({error.code}). Check your key, model names and quota.",
        ) from error
    return {"answer": answer}
