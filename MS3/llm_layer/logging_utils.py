"""One JSON line per turn (section 3.b): user message, intent, entities, template, Cypher, retrieved results, prompt, answer, model,
latency, token counts. API keys never reach this file because they never enter any of these objects."""
import datetime
import json
from pathlib import Path

REQUIRED_FIELDS = ["user_message", "intent", "entities", "template", "cypher", "params", "retrieved_results", "prompt", "answer", "model",
                   "latency_s", "input_tokens", "output_tokens"]


def _default(value):
    if hasattr(value, "iso_format"):                    # neo4j date / datetime
        return value.iso_format()
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return str(value)


class TurnLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, **fields):
        record = {name: fields.pop(name, None) for name in REQUIRED_FIELDS}
        record.update(fields)                                       # extra fields (status, style, used_fallback ...)
        record["timestamp"] = datetime.datetime.now().isoformat(timespec="seconds")
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=_default) + "\n")
        return record
