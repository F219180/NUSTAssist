"""NUSTAssist web app (FastAPI). Works on Vercel and locally.

Run locally:   uvicorn app:app --reload      then open http://localhost:8000
On Vercel:     Vercel finds the top-level `app` below automatically.
"""
import re
import time
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from core import config
from core.generator import stream_answer
from core.retriever import search
from core.router import route

app = FastAPI(title="NUSTAssist")
PAGE = Path(__file__).parent / "public" / "index.html"

# ---------------- answer layout (same rules as the old Streamlit app) ----------------
SECTIONS = ["answer", "general advice", "what to try first", "who to contact", "what to attach", "draft email"]
HEADING_RE = re.compile(r"^\s*(?:#+\s*)?\*\*(.+?)\*\*\s*:?\s*(.*)$")


def split_sections(text):
    """Split the model's reply into its known headings. Unknown bold text stays in the body."""
    parts, name, buf = {}, None, []
    for line in text.splitlines():
        m = HEADING_RE.match(line)
        key = m.group(1).strip().rstrip(":").lower() if m else ""
        known = next((s for s in SECTIONS if key.startswith(s)), None)
        if m and known:
            if name or "".join(buf).strip():
                parts[name or "answer"] = "\n".join(buf).strip()
            name, buf = known, ([m.group(2)] if m.group(2) else [])
        else:
            buf.append(line)
    if name or "".join(buf).strip():
        parts[name or "answer"] = "\n".join(buf).strip()
    return parts


def email_parts(body):
    clean = body.replace("**", "").strip().strip("`").strip()
    subject, lines = "", clean.splitlines()
    for i, line in enumerate(lines):
        if line.lower().startswith("subject:"):
            subject = line.split(":", 1)[1].strip()
            lines = lines[:i] + lines[i + 1:]
            break
    return subject, "\n".join(lines).strip()


# ---------------- API ----------------
class Turn(BaseModel):
    role: str
    content: str


class Ask(BaseModel):
    question: str
    school: str = config.SCHOOLS[0]
    history: list[Turn] = []


@app.get("/")
def home():
    return FileResponse(PAGE)


@app.get("/api/schools")
def schools():
    return {"schools": config.SCHOOLS, "names": config.SCHOOL_NAMES}


@app.post("/api/ask")
def ask(req: Ask):
    school = req.school if req.school in config.SCHOOLS else config.SCHOOLS[0]
    question = req.question.strip()[:1000]
    if not question:
        return JSONResponse({"error": "Please type a question."}, status_code=400)
    history = [t.model_dump() for t in req.history][-8:]
    previous = [t["content"] for t in history if t["role"] == "user"]

    t0 = time.perf_counter()
    try:
        result = search(question, school, previous_questions=previous)
        row = route(question + " " + result["search_query"], school)
        first, pieces = None, []
        for piece in stream_answer(question, school, result, row, history):
            first = first or time.perf_counter()
            pieces.append(piece)
        reply = "".join(pieces)
    except Exception as e:
        return JSONResponse({"error": "The answer couldn't be generated. Check the API keys and model "
                                      "names in the environment variables, then ask again.",
                             "detail": f"{type(e).__name__}: {e}"}, status_code=500)
    t2 = time.perf_counter()

    parts = split_sections(reply)
    email = None
    if parts.get("draft email"):
        subject, body = email_parts(parts.pop("draft email"))
        email = {"subject": subject, "body": body,
                 "mailto": f"mailto:?subject={quote(subject)}&body={quote(body)}"}

    hits = [{"source": h["source"].removesuffix(".pdf"), "page": h["page"],
             "school_specific": h["school"] != config.UNIVERSITY} for h in result["hits"][:4]]
    return {
        "reply": reply,
        "sections": parts,
        "email": email,
        "info": {"found": result["found"], "hits": hits, "top_score": result["top_score"],
                 "query": result["search_query"], "office": row["office"] if row else "none",
                 "total": round(t2 - t0, 1), "ttft": round((first or t2) - t0, 1)},
    }
