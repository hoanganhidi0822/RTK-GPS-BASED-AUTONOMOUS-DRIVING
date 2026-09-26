"""Voice assistant intent layer (speech capture itself stays in the legacy assistant).

``classify_destination`` is the prototype's keyword classifier (robust to typical Vietnamese
speech-recognition variants). An optional LLM backend can be plugged in for free-form
requests; its answer is only accepted if it is one of the known destination keys, so the
model output can never produce an arbitrary command.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable

from rtkad.msgs.system import Command, CommandType

KEYWORDS: dict[str, tuple[str, ...]] = {
    "khu_c": ("khu c", "khu xi", "kêu xi", "xê"),
    "khu_d": ("khu d", "khu dê", "đê"),
    "viet_duc": ("việt đức", "việt đứt", "tòa nhà đức", "đứt", "đức", "trung tâm việt đức"),
    "trung_tam_truoc": ("trung tâm", "tòa nhà chính", "nhà trung tâm"),
    "go": ("xưởng gỗ", "xưởng mộc", "chỗ làm gỗ"),
}


def classify_destination(text: str) -> str | None:
    """Keyword intent (same order and keywords as the prototype)."""
    lowered = text.lower()
    for key, words in KEYWORDS.items():
        if any(w in lowered for w in words):
            return key
    return None


IntentBackend = Callable[[str, Iterable[str]], str | None]


def openai_backend(model: str = "gpt-4.1-nano") -> IntentBackend:
    """LLM fallback (requires ``OPENAI_API_KEY`` in the environment, never in code)."""

    def backend(text: str, destinations: Iterable[str]) -> str | None:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            return None
        from openai import OpenAI

        allowed = sorted(destinations)
        prompt = (
            "You map a passenger request on the HCMUTE campus to exactly one destination key "
            f"from {allowed}, or 'none'. Answer with the key only."
        )
        reply = OpenAI(api_key=key).chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": prompt}, {"role": "user", "content": text}],
        )
        answer = (reply.choices[0].message.content or "").strip().lower()
        return answer if answer in allowed else None

    return backend


class VoiceIntent:
    def __init__(self, destinations: Iterable[str], backend: IntentBackend | None = None) -> None:
        self.destinations = set(destinations)
        self.backend = backend

    def to_command(self, transcript: str, now: float) -> Command | None:
        dest = classify_destination(transcript)
        if dest is None and self.backend is not None:
            dest = self.backend(transcript, self.destinations)
        if dest is None or dest not in self.destinations:
            return None
        return Command(CommandType.SET_DESTINATION, now, "voice", destination=dest)
