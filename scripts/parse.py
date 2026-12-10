"""Answer extraction, kept free of vLLM so it can be tested anywhere."""

from __future__ import annotations

import re

THINKING = "<|content_thinking|>"
TEXT = "<|content_text|>"
_MARKER = re.compile(r"<\|?[a-z_]+\|?>|</?think>")
# Thinking-on formats: (opener, closer) of the reasoning block. Qwen4's opener sits in the prompt.
FORMATS = {"qwen4": ("<think>", "</think>"), "gemma4": ("<|channel>", "<channel|>")}


def parse_answer(raw: str, fmt: str | None = None) -> str:
    """The text of the last answer block; empty if the output stopped inside reasoning.

    fmt names a thinking-on format: the answer is what follows the last closer, and the output
    counts as unanswered if it has no closer or reopens reasoning after it."""
    if fmt:
        opener, closer = FORMATS[fmt]
        end = raw.rfind(closer)
        if end < 0 or raw.rfind(opener) > end:
            return ""
        return _MARKER.sub("", raw[end + len(closer):]).strip()
    if THINKING in raw or TEXT in raw:
        last_text = raw.rfind(TEXT)
        if last_text < raw.rfind(THINKING):  # still reasoning when it stopped
            return ""
        raw = raw[last_text + len(TEXT):]
    return _MARKER.sub("", raw).strip()


def match_name(answer: str, names: list[str]) -> tuple[str, str]:
    """(class name, how): "exact" if the answer is a name; "suffix" if markers were lost and the
    output ends with a name (the lock makes the last characters a name), longest wins; else ("", "none")."""
    if answer in names:
        return answer, "exact"
    hits = [n for n in names if answer.endswith(n)]
    return (max(hits, key=len), "suffix") if hits else ("", "none")


def answer_for(raw: str, names: list[str], fmt: str | None) -> tuple[str, str]:
    """Class name from a reasoning output. With a thinking-on format the lock makes the answer a name
    exactly, so no suffix fallback (the off arm has none either); Inkling keeps its fallback."""
    ans = parse_answer(raw, fmt)
    if fmt:
        return (ans, "exact") if ans in names else ("", "none")
    return match_name(ans, names)
