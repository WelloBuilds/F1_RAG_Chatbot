"""Evaluation items = (question, intent, entities, RETRIEVED ROWS, scope). The rows must come from Member 2's templates at evaluation
time (the milestone says gold facts are 'the results returned by the correct template', never hand-written numbers).
`build_items_from_pipeline` turns a list of questions into items by running the real pipeline; the fixture file shipped with
this repo is only a dry-run example with illustrative values."""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

KINDS = ("qa", "empty", "out_of_scope", "explanation")


@dataclass
class EvalItem:
    id: str
    kind: str                                  # qa | empty | out_of_scope | explanation
    intent: str
    question: str
    template: str = ""
    entities: Dict[str, Any] = field(default_factory=dict)
    rows: List[Dict[str, Any]] = field(default_factory=list)
    scope_note: str = ""
    gold_rows: int = 3                         # how many leading rows form the headline answer; 0 = all rows
    gold_fields: Optional[List[str]] = None     # runtime row columns that directly answer the question; dotted paths allowed
    gold_row_count: bool = False                # include len(rows) as a required runtime fact
    gold: Optional[Dict[str, Any]] = None      # optional literal override for fixtures/tests only; do not use for real facts
    ctx: Optional[Dict[str, Any]] = None       # explanation items: driver, race, probability, features [...] (see prompts.build_explanation_prompt)
    qualitative: bool = True                   # may appear in the qualitative sheet
    fixture: bool = False                      # True = illustrative dry-run data, replace before reporting


def jsonable(value):
    """Rows from Neo4j may contain Date objects: convert them so the item can be saved and replayed."""
    if hasattr(value, "iso_format"):
        return value.iso_format()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def load_items(path) -> List[EvalItem]:
    items, seen = [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        data = json.loads(line)
        item = EvalItem(**data)
        if item.kind not in KINDS:
            raise ValueError(f"{path}:{number}: kind must be one of {KINDS}")
        if item.kind == "explanation" and not item.ctx:
            raise ValueError(f"{path}:{number}: an explanation item needs a ctx (driver, race, probability, threshold, features ...)")
        if item.id in seen:
            raise ValueError(f"{path}:{number}: duplicate id {item.id}")
        seen.add(item.id)
        items.append(item)
    return items


def save_items(path, items: List[EvalItem]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(jsonable(asdict(item)), ensure_ascii=False) + "\n")


def build_items_from_pipeline(questions: List[Dict[str, Any]], pipeline: Callable[[str], Dict[str, Any]], out_path) -> List[EvalItem]:
    """questions: [{"id": "q01", "text": "...", "kind": "qa"}]. pipeline(text) must return the dict
    {"intent", "template", "entities", "rows", "scope_note"} produced by Member 1's classifier + Member 2's template (rows = list of dicts)."""
    items = []
    for q in questions:
        out = pipeline(q["text"])
        kind = q.get("kind") or ("qa" if out.get("rows") else "empty")
        items.append(EvalItem(id=q["id"], kind=kind, intent=out["intent"], question=q["text"], template=out.get("template", ""),
                              entities=jsonable(out.get("entities", {})), rows=jsonable(out.get("rows", [])), scope_note=out.get("scope_note", "")))
    save_items(out_path, items)
    return items
