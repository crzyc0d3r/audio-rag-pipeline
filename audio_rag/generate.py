"""Answer generation with DeepSeek V3.2 served via OpenRouter.

OpenRouter exposes an OpenAI-compatible API, so the standard `openai` client
works with a swapped base URL. The model is configurable through LLM_MODEL
(default `deepseek/deepseek-v3.2`) — adjust it if the provider renames the
slug.

Docs: https://openrouter.ai/docs/quickstart
"""

from __future__ import annotations

from .config import Settings

SYSTEM_PROMPT = """\
You answer questions about an audio recording using ONLY the transcript
excerpts provided. Each excerpt is tagged with speaker labels like [S1] and
a time range. Cite speakers and timestamps when relevant. If the excerpts
do not contain the answer, say so plainly instead of guessing.
"""


def build_user_prompt(question: str, contexts: list[dict]) -> str:
    blocks = []
    for ctx in contexts:
        window = f"{_fmt_ts(ctx.get('start'))}-{_fmt_ts(ctx.get('end'))}"
        blocks.append(f"--- excerpt ({window}) ---\n{ctx['text']}")
    joined = "\n\n".join(blocks) if blocks else "(no excerpts retrieved)"
    return f"Transcript excerpts:\n\n{joined}\n\nQuestion: {question}"


def _fmt_ts(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class OpenRouterLLM:
    def __init__(self, settings: Settings):
        from openai import OpenAI

        if not settings.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        self._client = OpenAI(
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
        )
        self._model = settings.llm_model

    def answer(self, question: str, contexts: list[dict]) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, contexts)},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""
