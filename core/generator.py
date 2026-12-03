"""Build the grounded prompt and stream the answer (normal mode + fallback mode)."""
from core import config
from core.guard import guarded_stream
from core.llm import chat
from core.prompts import ANSWER_SYSTEM, FALLBACK_MODE, FOUND_MODE
from core.retriever import is_roman_urdu
from core.router import format_row, verified_emails


def build_messages(question, school, retrieval, route_row, history=None):
    found = retrieval["found"]
    if found:
        context = "\n\n".join(
            f"[{i}] (Source: {h['source']}, p. {h['page']}; school: {h['school']})\n{h['text']}"
            for i, h in enumerate(retrieval["hits"], 1))
    else:
        context = "(no relevant passage found in the documents)"

    language = "Roman Urdu (simple, friendly)" if is_roman_urdu(question) else "English"
    system = ANSWER_SYSTEM.format(school=config.SCHOOL_NAMES.get(school, school.upper()),
                                  language=language,
                                  mode_instructions=FOUND_MODE if found else FALLBACK_MODE)
    messages = [{"role": "system", "content": system}]
    for turn in (history or [])[-4:]:                 # short memory for follow-up questions
        messages.append({"role": turn["role"], "content": turn["content"][:800]})
    messages.append({"role": "user", "content":
                     f"CONTEXT:\n{context}\n\nROUTING:\n{format_row(route_row)}\n\nSTUDENT QUESTION: {question}"})
    return messages


def stream_answer(question, school, retrieval, route_row, history=None):
    """Yields the answer piece by piece (already passed through the email guard)."""
    messages = build_messages(question, school, retrieval, route_row, history)
    stream = chat(messages, stream=True)

    def pieces():
        for event in stream:
            if event.choices and event.choices[0].delta.content:
                yield event.choices[0].delta.content

    yield from guarded_stream(pieces(), verified_emails())


def answer(question, school, retrieval, route_row, history=None) -> str:
    """Non-streaming version (used by evaluate.py)."""
    return "".join(stream_answer(question, school, retrieval, route_row, history))
