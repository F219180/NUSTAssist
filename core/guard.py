"""Safety filter on the LLM output, applied while it streams.

1. Removes any email address that is not in the verified list.
2. Hides any <think>...</think> reasoning a model might print."""
import re

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
REPLACEMENT = "[email not verified - check the official NUST/SEECS directory]"


def clean(text: str, allowed: set) -> str:
    return EMAIL_RE.sub(lambda m: m.group(0) if m.group(0).lower().rstrip(".") in allowed else REPLACEMENT, text)


def guarded_stream(pieces, allowed: set):
    """Yield safe text as it streams. Holds back the last partial word so an email
    is always checked whole before it is shown."""
    buf = ""
    for piece in pieces:
        buf += piece
        buf = re.sub(r"<think>.*?</think>", "", buf, flags=re.S)
        if "<think>" in buf:                  # still inside a thinking block: wait
            continue
        cut = max(buf.rfind(" "), buf.rfind("\n"))
        if cut > 0:
            yield clean(buf[:cut + 1], allowed)
            buf = buf[cut + 1:]
    buf = re.sub(r"<think>.*?(</think>|$)", "", buf, flags=re.S)
    if buf:
        yield clean(buf, allowed)
