from __future__ import annotations
import re
import unicodedata
from typing import Any


def _norm(text: Any) -> str:
    value = str(text or "")
    value = "".join(c for c in unicodedata.normalize("NFKD", value) if not unicodedata.combining(c))
    value = re.sub(r"[^a-zA-Z0-9]+", " ", value.lower())
    return re.sub(r"\s+", " ", value).strip()


def _candidate_label(candidate: dict[str, Any]) -> str:
    return str(
        candidate.get("name")
        or candidate.get("full_name")
        or candidate.get("constructor_name")
        or candidate.get("circuit_name")
        or candidate
    )


def build_clarification_message(slot: str, candidates: list[dict[str, Any]]) -> str:
    names = [_candidate_label(c) for c in candidates]
    if not names:
        return f"I need a more specific {slot}. Please clarify."
    numbered = ", ".join(f"{i + 1}) {name}" for i, name in enumerate(names))
    return f"Which {slot} do you mean? {numbered}"


def _aliases(candidate: dict[str, Any]) -> set[str]:
    aliases: set[str] = set()
    for key in ("id", "driverId", "constructorId", "circuitId", "raceId"):
        if candidate.get(key) is not None:
            aliases.add(_norm(candidate[key]))
    for key in ("name", "full_name", "forename", "surname", "constructor_name", "circuit_name", "city"):
        value = candidate.get(key)
        if not value:
            continue
        full = _norm(value)
        if full:
            aliases.add(full)
            aliases.update(part for part in full.split() if len(part) >= 2)
    return {x for x in aliases if x}


def resolve_clarification(user_text: str, pending: dict[str, Any] | None) -> dict[str, Any] | None:
    """Resolve a short clarification reply safely.

    Accepts option numbers, full names, first names and other *unique* aliases. A
    shared surname such as ``Schumacher`` intentionally does not resolve because it
    matches more than one candidate. Natural replies such as ``I meant Michael`` also
    work because aliases are matched as complete token sequences inside the reply.
    """
    if not pending:
        return None
    candidates = pending.get("candidates", [])
    if not candidates:
        return None

    text = _norm(user_text)
    if not text:
        return None
    if text.isdigit():
        n = int(text)
        if 1 <= n <= len(candidates):
            return candidates[n - 1]

    alias_sets = [_aliases(c) for c in candidates]
    # Only aliases belonging to exactly one candidate may resolve a clarification.
    owners: dict[str, set[int]] = {}
    for i, aliases in enumerate(alias_sets):
        for alias in aliases:
            owners.setdefault(alias, set()).add(i)

    matched: set[int] = set()
    padded = f" {text} "
    for alias, idxs in owners.items():
        if len(idxs) != 1:
            continue
        if text == alias or f" {alias} " in padded:
            matched.update(idxs)

    return candidates[next(iter(matched))] if len(matched) == 1 else None
