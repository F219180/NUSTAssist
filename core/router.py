"""Match a question to the best row in data/routing/routing_table.csv."""
import csv
import re
from functools import lru_cache

from core import config


@lru_cache(maxsize=1)
def load_rows():
    with open(config.ROUTING_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verified_emails() -> set:
    """Only emails from rows marked verified=yes may appear in answers."""
    return {r["contact_email"].strip().lower() for r in load_rows()
            if r.get("verified", "").strip().lower() == "yes" and "@" in r.get("contact_email", "")}


def route(text: str, school: str):
    """Score each row by how many of its keyword phrases appear in the text."""
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    best, best_score = None, 0.0
    for row in load_rows():
        if row["school"] not in (school, config.UNIVERSITY):
            continue
        score = 0.0
        for phrase in row["keywords"].split(","):
            kw = set(re.findall(r"[a-z0-9]+", phrase.lower()))
            if kw:
                overlap = len(kw & words) / len(kw)
                if overlap >= 0.6:
                    score += overlap * len(kw)
        if score and row["school"] == school:
            score += 0.5                      # school-specific row beats university row
        if score > best_score:
            best, best_score = row, score
    return best


def format_row(row) -> str:
    if not row:
        return "(no matching routing entry)"
    email = row["contact_email"] if row.get("verified", "").lower() == "yes" else "[not verified - check official directory]"
    return (f"Problem type: {row['problem_type']}\nOffice: {row['office']}\nContact: {email}\n"
            f"Channel: {row['channel']}\nWhat to attach: {row['what_to_attach']}")
