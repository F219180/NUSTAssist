"""One place that talks to the LLM (Groq or Ollama), with a safe retry."""
from openai import BadRequestError, OpenAI

from core import config

client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, timeout=30)
_reasoning_ok = bool(config.LLM_REASONING_EFFORT)   # flips to False if the provider rejects it


def chat(messages, model=None, stream=False, max_tokens=None, temperature=0.2):
    global _reasoning_ok
    kwargs = dict(model=model or config.LLM_MODEL, messages=messages, stream=stream,
                  max_tokens=max_tokens or config.MAX_ANSWER_TOKENS, temperature=temperature)
    if _reasoning_ok:
        try:
            return client.chat.completions.create(
                **kwargs, extra_body={"reasoning_effort": config.LLM_REASONING_EFFORT})
        except BadRequestError:
            _reasoning_ok = False          # provider doesn't support it: never send it again
    return client.chat.completions.create(**kwargs)
