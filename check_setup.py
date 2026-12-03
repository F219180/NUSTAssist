"""Run this once after setup:  python check_setup.py
It tells you exactly what is missing before you start coding."""
import importlib, importlib.util, sys
from pathlib import Path

ok = True
def report(good, msg):
    global ok
    ok &= good
    print(("  [OK]   " if good else "  [FAIL] ") + msg)

print("1. Python version")
report(sys.version_info >= (3, 10), f"Python {sys.version.split()[0]} (need 3.10+)")

print("2. Libraries")
pdf_ok = any(importlib.util.find_spec(m) for m in ["pymupdf", "pdfplumber"])
report(pdf_ok, "PDF reader (pymupdf or pdfplumber)")
for mod in ["langchain_text_splitters", "chromadb", "openai", "streamlit", "dotenv", "pandas", "numpy"]:
    try:
        importlib.import_module(mod); report(True, mod)
    except ImportError:
        report(False, f"{mod} missing -> run: pip install -r requirements.txt")

print("3. Config and folders")
report(Path(".env").exists(), ".env exists (copy .env.example to .env)")
try:
    from core import config
    for school in [config.UNIVERSITY] + config.SCHOOLS:
        pdfs = list((config.RAW_DIR / school).glob("*.pdf"))
        report(True, f"data/raw/{school}: {len(pdfs)} PDF(s)")
    report(config.ROUTING_CSV.exists(), "routing table found")
    report(config.EVAL_CSV.exists(), "test questions found")
except ImportError as e:
    report(False, f"cannot load core/config.py ({e})")
    sys.exit(1)

print("4. Embedding server (Ollama)")
try:
    from core.embedder import embed
    v = embed(["test"])[0]
    report(True, f"embedding works with {config.EMBED_MODEL} ({len(v)} dimensions)")
except Exception as e:
    report(False, f"embedding failed -> is Ollama running and '{config.EMBED_MODEL}' pulled? ({type(e).__name__}: {e})")

print("5. LLM server")
try:
    import time
    from core.llm import chat
    t = time.perf_counter()
    r = chat([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=20)
    report(True, f"{config.LLM_MODEL} at {config.LLM_BASE_URL} replied in {time.perf_counter() - t:.1f}s: "
                 f"{(r.choices[0].message.content or '').strip()[:40]!r}")
except Exception as e:
    report(False, f"LLM call failed -> check LLM_BASE_URL / LLM_API_KEY / LLM_MODEL in .env ({type(e).__name__}: {e})")

print("\nAll good, ready for ingest.py!" if ok else "\nFix the [FAIL] lines above, then run again.")
