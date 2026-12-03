import os
import pickle
import sys

from dotenv import load_dotenv

load_dotenv()

KB_DIR = "knowledge_base"
INDEX_DIR = "faiss_index"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))


def read_file(path: str) -> str:
    if path.lower().endswith(".pdf"):
        import pymupdf

        with pymupdf.open(path) as document:
            return "\n".join(page.get_text() for page in document)
    with open(path, "r", encoding="utf-8", errors="replace") as file:
        return file.read()


def split_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    text = " ".join(text.split())
    result, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start, end)
            if cut > start + overlap:
                end = cut
        piece = text[start:end].strip()
        if piece:
            result.append(piece)
        if end >= len(text):
            break
        start = end - overlap
    return result


def build_index() -> None:
    import faiss

    from gemini_client import embed_text_gemini

    if not os.path.isdir(KB_DIR):
        sys.exit(f"Create a {KB_DIR}/ folder and add your files first.")
    names = sorted(
        name
        for name in os.listdir(KB_DIR)
        if name.lower().endswith((".txt", ".md", ".pdf"))
    )
    if not names:
        sys.exit(f"No .txt, .md or .pdf files found in {KB_DIR}/")

    chunks = []
    for name in names:
        pieces = split_into_chunks(read_file(os.path.join(KB_DIR, name)))
        print(f"{name}: {len(pieces)} chunks")
        chunks.extend(pieces)
    if not chunks:
        sys.exit("No text could be extracted from your files.")

    print(f"Embedding {len(chunks)} chunks...")
    vectors = embed_text_gemini(chunks)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)

    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss.write_index(index, os.path.join(INDEX_DIR, "kb.index"))
    with open(os.path.join(INDEX_DIR, "chunks.pkl"), "wb") as file:
        pickle.dump(chunks, file)
    print(f"Saved {index.ntotal} vectors (dimension {vectors.shape[1]}).")


if __name__ == "__main__":
    build_index()
