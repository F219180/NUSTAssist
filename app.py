"""NUSTAssist chat app.  Run:  streamlit run app.py"""
import re
import time
from urllib.parse import quote

import streamlit as st

from core import config
from core.embedder import embed
from core.generator import stream_answer
from core.retriever import search
from core.router import route

st.set_page_config(page_title="NUSTAssist", page_icon="🎓", layout="centered")

NAVY, GOLD, TEAL, SLATE, MIST = "#0B2A4A", "#A8741A", "#2E7D6B", "#5B6B80", "#EEF2F7"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&family=Lato:wght@400;700&display=swap');
html, body, [class*="st-"], .stMarkdown, button, input, textarea {{
  font-family: 'Lato', 'Helvetica Neue', Arial, sans-serif;
}}
h1, h2, h3, .na-wordmark {{ font-family: 'Source Serif 4', Georgia, serif !important; color: {NAVY}; }}
.block-container {{ padding-top: 4.5rem; max-width: 760px; }}

.na-wordmark {{ font-size: 2rem; font-weight: 700; line-height: 1.1; margin: 0; }}
.na-sub {{ color: {SLATE}; font-size: 0.98rem; margin: 0.25rem 0 1.4rem; }}
.na-school {{ display: inline-block; background: {NAVY}; color: #fff; border-radius: 6px;
  padding: 2px 10px; font-size: 0.8rem; font-weight: 700; margin-left: 10px; vertical-align: middle; }}

.na-label {{ font-weight: 700; color: {NAVY}; font-size: 0.92rem; margin: 0.9rem 0 0.25rem; }}
.na-fallback {{ background: #FBF4E6; border-left: 3px solid {GOLD}; color: #6B4A10;
  padding: 0.55rem 0.8rem; border-radius: 4px; font-size: 0.9rem; margin-bottom: 0.4rem; }}
.na-chip {{ display: inline-block; background: {MIST}; color: {NAVY}; border-radius: 999px;
  padding: 2px 10px; margin: 2px 6px 2px 0; font-size: 0.8rem; }}
.na-chip.school {{ background: #E3F0EC; color: {TEAL}; }}
.na-meta {{ color: {SLATE}; font-size: 0.8rem; margin-top: 0.3rem; }}
.na-email-subject {{ font-weight: 700; color: {NAVY}; margin-bottom: 0.3rem; }}

[data-testid="stChatMessage"] {{ background: transparent; }}
[data-testid="stChatMessageContent"] p {{ line-height: 1.6; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 10px; }}
button:focus-visible {{ outline: 2px solid {GOLD} !important; outline-offset: 2px; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Starting the search engine...")
def warm_up():
    embed(["warm up"], is_query=True)     # loads the embedding model once
    return True


warm_up()

# ---------------- answer layout ----------------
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
    subject = ""
    lines = clean.splitlines()
    for i, line in enumerate(lines):
        if line.lower().startswith("subject:"):
            subject = line.split(":", 1)[1].strip()
            lines = lines[:i] + lines[i + 1:]
            break
    return subject, "\n".join(lines).strip()


def label(text):
    st.markdown(f'<div class="na-label">{text}</div>', unsafe_allow_html=True)


def render_answer(text, info=None, key=""):
    info = info or {}
    if info.get("found") is False:
        st.markdown('<div class="na-fallback">This isn\'t covered in the documents I have, '
                    'so treat the advice below as general guidance and confirm with the office.</div>',
                    unsafe_allow_html=True)
    parts = split_sections(text)
    if len(parts) <= 1:
        st.markdown(text)
    else:
        for name in ("answer", "general advice"):
            if parts.get(name):
                if name == "general advice":
                    label("General advice (not from NUST documents)")
                st.markdown(parts[name])
        if parts.get("what to try first"):
            label("What to try first")
            st.markdown(parts["what to try first"])
        if parts.get("who to contact") or parts.get("what to attach"):
            c1, c2 = st.columns(2)
            for col, name, title in ((c1, "who to contact", "Who to contact"),
                                     (c2, "what to attach", "What to attach")):
                if parts.get(name):
                    with col.container(border=True):
                        label(title)
                        st.markdown(parts[name])
        if parts.get("draft email"):
            subject, body = email_parts(parts["draft email"])
            with st.container(border=True):
                label("Draft email")
                if subject:
                    st.markdown(f'<div class="na-email-subject">Subject: {subject}</div>', unsafe_allow_html=True)
                st.code(body, language=None, wrap_lines=True)
                mailto = f"mailto:?subject={quote(subject)}&body={quote(body)}"
                st.link_button("Open in Mail app", mailto, key=f"mail{key}")

    if info.get("hits") and st.session_state.get("show_details", True):
        with st.expander("Sources and details"):
            chips = "".join(
                f'<span class="na-chip{" school" if h["school"] != config.UNIVERSITY else ""}">'
                f'{h["source"].removesuffix(".pdf")}, p. {h["page"]}</span>'
                for h in info["hits"][:4])
            st.markdown(chips, unsafe_allow_html=True)
            st.markdown(
                f'<div class="na-meta">Answered in {info["total"]:.1f}s (first words after {info["ttft"]:.1f}s). '
                f'Search query: “{info["query"]}”. Best match {info["top_score"]:.2f}. '
                f'Routed to: {info["office"]}.</div>', unsafe_allow_html=True)


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown('<p class="na-wordmark">NUSTAssist</p>', unsafe_allow_html=True)
    st.caption("Your first stop for LMS, course and campus problems at NUST Islamabad.")
    school = st.segmented_control("Your school", config.SCHOOLS, default=config.SCHOOLS[0],
                                  format_func=str.upper, key="school") or config.SCHOOLS[0]
    st.toggle("Show sources and timing", value=True, key="show_details")
    if st.button("Start a new chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption("Write in English or Roman Urdu. Answers come only from official NUST and "
               f"{school.upper()} documents. Course rules marked (test data) are dummy rules.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- header + empty state ----------------
st.markdown(f'<p class="na-wordmark">What went wrong?<span class="na-school">{school.upper()}</span></p>'
            '<p class="na-sub">Describe your problem in your own words. You\'ll get the rule, '
            'the office that handles it, and an email ready to send.</p>', unsafe_allow_html=True)

STARTERS = [
    ("LMS upload is failing", "Assignment upload fail ho rahi hai, deadline 11:59 hai"),
    ("Submitted an assignment late", "Sohail sir ka assignment 5 ghante late submit hua, kitne marks katenge?"),
    ("Attendance is short", "What is the attendance requirement to sit the final exam?"),
    ("Missed a deadline while sick", "I was sick and missed my CS-470 assignment deadline. Can I get an extension?"),
]
if not st.session_state.messages:
    cols = st.columns(2)
    for i, (title, q) in enumerate(STARTERS):
        if cols[i % 2].button(title, key=f"starter{i}", use_container_width=True):
            st.session_state.pending = q
            st.rerun()

# ---------------- history ----------------
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🎓"):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg["content"], msg.get("info"), key=str(i))

# ---------------- new question ----------------
question = st.chat_input("e.g. Fee challan update nahi hua, kya karun?") or st.session_state.pop("pending", None)
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    previous_questions = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🎓"):
        t0, first = time.perf_counter(), {}
        try:
            with st.spinner("Checking NUST documents..."):
                result = search(question, school, previous_questions=previous_questions)
                row = route(question + " " + result["search_query"], school)

            def timed(gen):
                for piece in gen:
                    first.setdefault("t", time.perf_counter())
                    yield piece

            live = st.empty()
            with live.container():
                reply = st.write_stream(timed(stream_answer(question, school, result, row, history)))
            live.empty()                                  # swap the raw stream for the laid-out answer
            t2 = time.perf_counter()
            info = {"found": result["found"], "hits": result["hits"], "top_score": result["top_score"],
                    "query": result["search_query"], "office": row["office"] if row else "none",
                    "total": t2 - t0, "ttft": first.get("t", t2) - t0}
            render_answer(reply, info, key=str(len(st.session_state.messages)))
        except Exception as e:
            reply, info = "", None
            st.error("The answer couldn't be generated. Check that Ollama is open, and that "
                     "LLM_MODEL and LLM_API_KEY in .env are correct, then ask again.")
            st.caption(f"{type(e).__name__}: {e}")

    if reply:
        st.session_state.messages.append({"role": "assistant", "content": reply, "info": info})
