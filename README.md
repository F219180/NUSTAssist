# NUSTAssist

**Your first stop for LMS, course and campus problems at NUST Islamabad.**

NUSTAssist is a retrieval-augmented (RAG) assistant for NUST students. Describe your problem in your own words, in English or Roman Urdu, and it gives you:

- **The rule** that applies, taken from official NUST and school documents and cited with the file name and page number
- **What to try first**: steps you can take yourself before contacting anyone
- **Who to contact**: the office that handles this kind of issue
- **What to attach**: the details or documents that office will ask for
- **A draft email** ready to send, with an **Open in Mail app** button

<p align="center">
  <img src="docs/screenshots/answer.png" alt="NUSTAssist answering a question about the attendance requirement" width="900">
</p>

<p align="center">
  <img src="docs/screenshots/draft-email.png" alt="NUSTAssist draft email with Open in Mail app button" width="900">
</p>

---

## Features

- **Grounded answers only**: every answer comes from official NUST and school documents and cites the document and page. If the documents don't cover a question, the assistant says so instead of guessing.
- **School-aware**: choose your school (**SEECS** or **S3H**) in the sidebar, and answers and routing use that school's rules and offices.
- **English and Roman Urdu**: for example, *"Fee challan update nahi hua, kya karun?"*
- **Office routing**: a routing table matches each type of issue to the office responsible and the attachments it needs.
- **Guardrails**: keep the assistant on campus topics and mark contact details that haven't been verified (`[not verified - check official directory]`) instead of making them up.
- **Quick-start prompts**: *LMS upload is failing*, *Submitted an assignment late*, *Attendance is short*, *Missed a deadline while sick*.
- **Show sources and timing**: a sidebar toggle that shows where each answer came from and how long it took.

## How it works

1. **Guard** (`core/guard.py`): checks the question first. Off-topic or unsafe questions get a polite refusal.
2. **Embed and retrieve** (`core/embedder.py`, `core/retriever.py`): the official PDFs in `data/raw/` are split into chunks and embedded into a vector index. The question is embedded the same way, and the closest passages are returned with their source file and page number.
3. **Route** (`core/router.py`): the issue is matched against `data/routing/routing_table.csv` to find which office handles it and what the student should attach.
4. **Generate** (`core/generator.py`, `core/prompts.py`, `core/llm.py`): the retrieved passages and routing information go to the LLM with a strict prompt. It may answer only from those passages, must cite them, and must return a structured answer: the rule, steps to try, who to contact, what to attach, and a draft email.
5. **Display** (`app.py`): Streamlit shows the answer as cards, with a `mailto:` button for the email.

```
Question -> guard -> retriever (vector index of data/raw) -> router (routing_table.csv)
         -> generator + prompts -> LLM -> rule + citation | steps | contact | attachments | email
```

## Project structure

```
nustassist/
├── app.py                  # Streamlit UI
├── .streamlit/config.toml  # Theme and Streamlit settings
├── core/
│   ├── config.py           # Settings and paths
│   ├── embedder.py         # Builds embeddings for the document index
│   ├── retriever.py        # Finds the most relevant passages
│   ├── router.py           # Matches an issue to the right office
│   ├── guard.py            # Input and output guardrails
│   ├── prompts.py          # Prompt templates
│   ├── generator.py        # Builds the structured answer
│   └── llm.py              # LLM client wrapper
└── data/
    ├── raw/                # Official handbooks, schedules and policy PDFs
    └── routing/routing_table.csv
```

## Getting started

```bash
git clone https://github.com/F219180/NUSTAssist.git
cd NUSTAssist
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root (git ignores it) and put your LLM API key in it, using the variable name that `core/config.py` reads.

Put the official PDFs in `data/raw/`, fill in `data/routing/routing_table.csv`, then run:

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Disclaimer

- Answers come only from the documents in `data/raw/`. Confirm with the relevant office before acting on any rule.
- Course rules marked **(test data)** are dummy rules used for testing, not real policy.
- Contact details marked **not verified** should be checked against the official NUST directory.

NUSTAssist is a student project and is not an official NUST service.
