"""Step 1 (offline): read PDFs -> clean -> chunk -> tag -> embed -> save storage/index.npz + chunks.json.

Run:
    python ingest.py            # full build (re-run whenever you add or change a PDF)
    python ingest.py --dry-run  # only extract + chunk and show stats (no model download)

PDFs go in data/raw/<school>/ . The folder name becomes the chunk's 'school' tag,
which is what makes school-scoped retrieval work later.
"""
import argparse
import time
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
    import json
    import numpy as np
    from core.embedder import embed

    print(f"\nEmbedding with {config.EMBED_MODEL}...")
    batch = 16
    vecs = []
    for start in range(0, len(chunks), batch):
        part = chunks[start:start + batch]
        for attempt in range(6):              # free tiers rate-limit bursts: wait and retry
            try:
                vecs.extend(embed([c["text"] for c in part]))
                break
            except Exception as e:
                if attempt == 5:
                    raise
                print(f"\n  {type(e).__name__}, waiting 30s and retrying...")
                time.sleep(30)
        print(f"  embedded {min(start + batch, len(chunks))}/{len(chunks)}", end="\r")
    config.INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.INDEX_FILE, vectors=np.asarray(vecs, dtype=np.float32))
    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    print(f"\nStored {len(chunks)} chunks in {config.INDEX_FILE.parent}")


# ---------- 5. Quick sanity test ----------
def sanity_check():
    from core.retriever import search
    query = "late submission penalty Dr. Sohail Iqbal"
    res = search(query, "seecs", rewrite=False, k=3)
    print(f'\nSanity test: "{query}" (school = seecs)')
    for h in res["hits"]:
        print(f"  score {h['score']:.2f} | {h['source']} p.{h['page']} | {h['text'][:90]!r}")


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
        store(chunks)
        sanity_check()
