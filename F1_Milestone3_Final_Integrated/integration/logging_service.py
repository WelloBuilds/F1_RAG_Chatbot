
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Any

def append_jsonl(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp_unix": time.time(), **payload}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

def log_model_turn(
    *,
    path: str | Path,
    user_message: str,
    intent: str | None,
    entities: dict,
    template: str | None,
    cypher: str | None,
    parameters: dict | None,
    retrieved_results: list,
    prompt: str,
    answer: str,
    model: str,
    latency_seconds: float | None,
    input_tokens: int | None,
    output_tokens: int | None,
    status: str = "answer",
) -> None:
    append_jsonl(path, {
        "status": status,
        "user_message": user_message,
        "intent": intent,
        "entities": entities,
        "template": template,
        "cypher": cypher,
        "parameters": parameters,
        "retrieved_results": retrieved_results,
        "prompt": prompt,
        "answer": answer,
        "model": model,
        "latency_seconds": latency_seconds,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    })

def log_non_llm_turn(
    *,
    path: str | Path,
    user_message: str,
    intent: str | None,
    entities: dict,
    status: str,
    answer: str,
) -> None:
    log_model_turn(
        path=path,
        user_message=user_message,
        intent=intent,
        entities=entities,
        template=None,
        cypher=None,
        parameters=None,
        retrieved_results=[],
        prompt="",
        answer=answer,
        model="",
        latency_seconds=None,
        input_tokens=None,
        output_tokens=None,
        status=status,
    )
