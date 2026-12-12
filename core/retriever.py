"""Query rewrite (Roman Urdu -> English) + school-scoped search over a numpy index.

The index is two files written by ingest.py: storage/index.npz (unit-length vectors)
and storage/chunks.json (text + school/source/page tags). Small enough for Vercel."""
import json
import re
from functools import lru_cache

import numpy as np

from core import config
from core.embedder import embed
from core.llm import chat
from core.prompts import REWRITE_SYSTEM, REWRITE_FOLLOWUP_NOTE

_index = None

SCHOOL_BONUS = 0.02   # tie-breaker: school rule > university rule (precedence)

# Common Roman Urdu words. If a question has 2+ of them, it gets rewritten; English skips the LLM.
ROMAN_URDU = set("""hai hay hain ho hoga hogaya hogya hogai raha rahi rahe kya kia kaise kese kesay mera meri
mere mujhe muje ka ki ke ko nahi nai nhi kab kitne kitna kitni gaya gayi gya gyi ghante ghanta ghantay karun
karna karo kar chahiye chahye se aur bhi tha thi agar kyun kyu kis kisko kisse wala wali dun milega milegi
milta katenge katay ab abhi yeh ye woh wo apna apni par pe tak liye lie""".split())


TITLE_BONUS = 0.10    # question names the teacher / course in this chunk's page title

# Words too common to identify a teacher or course.
GENERIC = set("""what when where which about assignment assignments submit submitted submission late penalty
marks deducted deduction hours hour minutes policy rule rules course class teacher professor quiz quizzes grade
query extension sick medical exam exams final attendance fee hostel student students please there their this
that with from have does will would should could after before""".split()) | ROMAN_URDU


def _keywords(text: str) -> set:
    """Distinctive words (names, course words) plus course codes like CS-438."""
    text = text.lower()
    codes = set(re.findall(r"\b[a-z]{2,4}-?\d{3}\b", text))
    words = {w for w in re.findall(r"[a-z]{4,}", text) if w not in GENERIC}
    return words | {c.replace("-", "") for c in codes}


def _title_match(query_words: set, chunk_text: str) -> bool:
    first = chunk_text.split("\n", 1)[0].lower()          # "[CS-438 ... - Dr. Sohail Iqbal]"
    if not first.startswith("["):
        return False
    return bool(query_words & _keywords(first))


def is_roman_urdu(text: str) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    return sum(w in ROMAN_URDU for w in words) >= 2


def _load():
    """Load vectors + chunks once (fails if ingest.py was not run)."""
    global _index
    if _index is None:
        vecs = np.load(config.INDEX_FILE)["vectors"].astype(np.float32)
        with open(config.CHUNKS_FILE, encoding="utf-8") as f:
            chunks = json.load(f)
        _index = (vecs, chunks)
    return _index


def _query(query_vecs, n_results, schools=None):
    """Cosine search. Returns the same shape Chroma did: lists per query."""
    vecs, chunks = _load()
    allowed = np.array([schools is None or c["meta"]["school"] in schools for c in chunks])
    out = {"ids": [], "documents": [], "metadatas": [], "scores": []}
    for q in np.asarray(query_vecs, dtype=np.float32):
        sims = vecs @ q
        sims[~allowed] = -np.inf
        top = np.argsort(-sims)[:n_results]
        top = [i for i in top if np.isfinite(sims[i])]
        out["ids"].append([chunks[i]["id"] for i in top])
        out["documents"].append([chunks[i]["text"] for i in top])
        out["metadatas"].append([chunks[i]["meta"] for i in top])
        out["scores"].append([float(sims[i]) for i in top])
    return out


@lru_cache(maxsize=512)          # same question twice -> instant (helps a lot during evaluation)
def rewrite_query(question: str, previous: str = "") -> str:
    """Ask the LLM for a clean English search query. Falls back to the original on any error."""
    try:
        resp = chat(
            model=config.REWRITE_MODEL, temperature=0, max_tokens=60,
            messages=[{"role": "system", "content": REWRITE_SYSTEM + (REWRITE_FOLLOWUP_NOTE if previous else "")},
                      {"role": "user", "content": (f"PREVIOUS QUESTIONS: {previous}\n" if previous else "")
                       + f"Message: {question}\nQuery:"}],
        )
        text = resp.choices[0].message.content or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)   # in case a model 'thinks' out loud
        text = text.strip().splitlines()[0].removeprefix("Query:").strip().strip('"')
        return text or question
    except Exception as e:
        print(f"[retriever] rewrite failed, using original question ({type(e).__name__})")
        return question


def search(question: str, school: str, scoped: bool = True, rewrite: bool = True, k: int = None,
           previous_questions=None):
    """Return the top-k chunks for a question.

    scoped=False searches every school (this is baseline B2, 'flat RAG').
    The original AND the rewritten query are both searched; each chunk keeps its best score.
    """
    k = k or config.TOP_K
    queries = [question]
    previous = " | ".join((previous_questions or [])[-2:])     # last 2 user questions for follow-ups
    needs_rewrite = rewrite and (is_roman_urdu(question) or bool(previous))
    rewritten = rewrite_query(question, previous) if needs_rewrite else question
    if rewritten.lower() != question.lower():
        queries.append(rewritten)

    schools = {school, config.UNIVERSITY} if scoped else None
    # fetch extra candidates so the name boost has something to re-rank
    res = _query(embed(queries, is_query=True), n_results=k * 4, schools=schools)

    query_words = _keywords(question) | _keywords(rewritten)
    best = {}
    for ids, docs, metas, sims in zip(res["ids"], res["documents"], res["metadatas"], res["scores"]):
        for cid, doc, meta, score in zip(ids, docs, metas, sims):
            rank = score + (SCHOOL_BONUS if meta["school"] == school else 0)
            if _title_match(query_words, doc):
                rank += TITLE_BONUS
            if cid not in best or rank > best[cid]["rank"]:
                best[cid] = {"id": cid, "text": doc, "score": round(score, 3), "rank": rank, **meta}

    hits = sorted(best.values(), key=lambda h: h["rank"], reverse=True)[:k]
    top = hits[0]["score"] if hits else 0.0
    return {"question": question, "search_query": rewritten, "school": school,
            "hits": hits, "top_score": top, "found": top >= config.MIN_SCORE}
