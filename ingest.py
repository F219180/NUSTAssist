"""Step 1 (offline): read PDFs -> clean -> chunk -> tag -> embed -> store in Chroma.

Run:
    python ingest.py            # full build (re-run whenever you add or change a PDF)
    python ingest.py --dry-run  # only extract + chunk and show stats (no model download)

PDFs go in data/raw/<school>/ . The folder name becomes the chunk's 'school' tag,
which is what makes school-scoped retrieval work later.
"""
import argparse
import re
import sys
from datetime import date
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from core import config

# Lines that repeat on every page (footers, page numbers) add noise to chunks.
NOISE_PATTERNS = [
    re.compile(r"^TEST DATA:.*$", re.I),
    re.compile(r"^.*page \d+\s*$", re.I),
    re.compile(r"^\s*\d+\s*$"),              # a line that is only a page number
]


# ---------- 1. Extract text page by page (pymupdf if installed, else pdfplumber) ----------
def read_pdf_pages(path: Path):
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf      # older pymupdf versions
        except ImportError:
            pymupdf = None
    if pymupdf:
        with pymupdf.open(path) as doc:
            return [page.get_text() for page in doc]
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        return [(page.extract_text() or "") for page in pdf.pages]


# ---------- 2. Clean ----------
def clean(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line or any(p.match(line) for p in NOISE_PATTERNS):
            continue
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------- 3. Chunk + tag ----------
def build_chunks():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    schools = [config.UNIVERSITY] + config.SCHOOLS
    for school in schools:
        folder = config.RAW_DIR / school
        pdfs = sorted(folder.glob("*.pdf"))
        for pdf in pdfs:
            doc_date = date.fromtimestamp(pdf.stat().st_mtime).isoformat()
            pages = read_pdf_pages(pdf)
            for page_no, raw in enumerate(pages, start=1):
                text = clean(raw)
                if len(text) < 40:          # skip blank / image-only pages
                    continue
                # The page's first line (e.g. "CS-438 ... - Dr. Sohail Iqbal") is added to
                # every chunk so no chunk loses track of whose rule it is.
                title = text.splitlines()[0][:150]
                for i, piece in enumerate(splitter.split_text(text)):
                    body = piece if piece.startswith(title) else f"[{title}]\n{piece}"
                    chunks.append({
                        "id": f"{school}:{pdf.name}:p{page_no}:c{i}",
                        "text": body,
                        "meta": {"school": school, "source": pdf.name,
                                 "page": page_no, "doc_date": doc_date},
                    })
        print(f"  {school:<11} {len(pdfs)} PDF(s)")
    return chunks


# ---------- 4. Embed + store ----------
def store(chunks):
    import chromadb
    from core.embedder import embed

    print(f"\nEmbedding with {config.EMBED_MODEL} via Ollama...")
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection(config.COLLECTION)   # rebuild from scratch each time
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION)

    batch = 16
    for start in range(0, len(chunks), batch):
        part = chunks[start:start + batch]
        vecs = embed([c["text"] for c in part])
        col.add(ids=[c["id"] for c in part], documents=[c["text"] for c in part],
                embeddings=vecs, metadatas=[c["meta"] for c in part])
        print(f"  embedded {min(start + batch, len(chunks))}/{len(chunks)}", end="\r")
    print(f"\nStored {col.count()} chunks in {config.CHROMA_DIR}")
    return col


# ---------- 5. Quick sanity test ----------
def sanity_check(col):
    from core.embedder import embed
    query = "late submission penalty Dr. Sohail Iqbal"
    res = col.query(query_embeddings=embed([query], is_query=True), n_results=3,
                    where={"school": {"$in": ["seecs", config.UNIVERSITY]}})
    print(f'\nSanity test: "{query}" (school = seecs)')
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        cosine = 1 - dist / 2        # squared L2 on unit vectors -> cosine similarity
        print(f"  score {cosine:.2f} | {meta['source']} p.{meta['page']} | {doc[:90]!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="extract + chunk only")
    args = ap.parse_args()

    print("Reading PDFs:")
    chunks = build_chunks()
    if not chunks:
        sys.exit("No text found. Put PDFs in data/raw/<school>/ first.")
    sizes = [len(c["text"]) for c in chunks]
    print(f"\n{len(chunks)} chunks, avg {sum(sizes)//len(sizes)} chars, max {max(sizes)} chars")

    if args.dry_run:
        print("\nExample chunk:\n" + "-" * 60 + f"\n{chunks[2]['text']}\n" + "-" * 60)
        print(chunks[2]["meta"])
    else:
        col = store(chunks)
        sanity_check(col)
