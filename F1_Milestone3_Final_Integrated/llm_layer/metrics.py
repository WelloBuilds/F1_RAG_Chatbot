"""The evaluation metrics of the written report (section 6): correctness, faithfulness, out-of-scope refusal and explanation
fidelity. Latency and token counts come from the model call itself (see runner.py)."""
import datetime
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .context import context_text_blob, fmt_value
from .textmatch import (Num, causal_hits, context_numbers, date_parts, decimals, extract_numbers, extract_time_strings, has_refusal,
                        norm, supported_number, unsupported_names, vocabulary)

SKIP_COLUMNS = {"year", "season", "round", "date", "race_year", "race_date", "season_year", "year_from", "year_to"}   # they restate the question, they are not part of the headline answer
SKIP_SUFFIXES = ("_year", "_date", "_round")                  # whole-name / suffix match: "Season_Points" or "Seasons_Count" are real answers and must NOT be skipped
ID_COLUMN_RE = re.compile(r"(?:_id|Id|ID)$|^id$")       # driverId, race_id ... but NOT "grid"
LAP_TIME_RE = re.compile(r"^\d{1,2}:\d{2}\.\d+$")
CLOCK_TIME_RE = re.compile(r"^\d{1,2}:\d{2}:\d{2}$")
ISO_DATE_STR = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class Gold:
    numbers: List[float] = field(default_factory=list)
    names: List[str] = field(default_factory=list)
    strings: List[str] = field(default_factory=list)       # exact text such as a lap time

    def size(self):
        return len(self.numbers) + len(self.names) + len(self.strings)


def _is_numeric_text(text: str) -> bool:
    try:
        float(text.replace(",", ""))
        return True
    except ValueError:
        return False


def _value_at_path(row: Dict[str, Any], path: str):
    value: Any = row
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _add_gold_value(gold: Gold, value: Any) -> None:
    """Add scalar/list runtime values to the gold set without inventing facts."""
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (datetime.date, datetime.datetime)) or hasattr(value, "iso_format"):
        return
    if isinstance(value, dict):
        # A whole nested object is not a meaningful headline fact. Curated real
        # questions use a dotted field path (e.g. fastest_stop.duration) instead.
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _add_gold_value(gold, item)
        return
    if isinstance(value, (int, float)):
        gold.numbers.append(float(value))
        return
    if isinstance(value, str):
        text = value.strip()
        if not text or CLOCK_TIME_RE.match(text) or ISO_DATE_STR.match(text):
            return
        if LAP_TIME_RE.match(text):
            gold.strings.append(text)
        elif _is_numeric_text(text):
            gold.numbers.append(float(text.replace(",", "")))
        else:
            gold.names.append(text)


def derive_gold(rows: List[Dict[str, Any]], gold_rows: int = 3, fields: Optional[List[str]] = None,
                include_row_count: bool = False) -> Gold:
    """Derive required answer facts from the *runtime* retrieved rows.

    ``fields`` makes correctness question-focused: only columns that directly answer
    the curated question are required. Their values still come from the runtime
    template rows, never from hand-written factual answers. ``gold_rows=0`` means all
    returned rows. ``include_row_count`` supports count questions where the template
    naturally returns one row per matching entity.
    """
    gold = Gold()
    selected = rows if gold_rows in (0, None) else rows[:gold_rows]
    for row in selected:
        if fields is not None:
            for path in fields:
                _add_gold_value(gold, _value_at_path(row, path))
            continue
        for column, value in row.items():
            lowered = column.lower()
            if ID_COLUMN_RE.search(column) or lowered in SKIP_COLUMNS or lowered.endswith(SKIP_SUFFIXES):
                continue
            _add_gold_value(gold, value)
    if include_row_count:
        gold.numbers.append(float(len(rows)))
    gold.numbers = list(dict.fromkeys(gold.numbers))
    gold.names = list(dict.fromkeys(gold.names))
    gold.strings = list(dict.fromkeys(gold.strings))
    return gold


def gold_from_override(spec: Dict[str, Any]) -> Gold:
    return Gold(numbers=[float(x) for x in spec.get("numbers", [])], names=list(spec.get("names", [])), strings=list(spec.get("strings", [])))


ORDINAL_WORDS = {1: r"\b(?:won|wins?|winner|victory|first|1st|pole)\b", 2: r"\b(?:second|2nd|runner-up)\b", 3: r"\b(?:third|3rd)\b"}


def number_present(target: float, answer_numbers: List[Num], tol: float = 0.005, answer_text: str = "") -> bool:
    """Correctness is strict: whole numbers must match exactly, decimals may be rounded to 2 places; a % version also counts."""
    for n in answer_numbers:
        allowed = 0.0 if (float(target).is_integer() and float(n.value).is_integer()) else tol + 1e-9
        if abs(n.value - target) <= allowed:
            return True
        if n.percent and abs(n.value / 100 - target) <= tol / 10 + 1e-9:
            return True
        if abs(n.value / 100 - target) <= 1e-9 and 0 <= target <= 1 and n.percent:
            return True
    if float(target).is_integer() and int(target) in ORDINAL_WORDS and re.search(ORDINAL_WORDS[int(target)], answer_text, re.I):
        return True
    return False


GENERIC_NAME_WORDS = {"team", "f1", "racing", "gp", "grand", "prix", "motor", "motors", "motorsport", "sport", "scuderia", "formula", "the", "of", "and"}


def name_present(name: str, answer: str) -> bool:
    """A name counts if the full name, or its last DISTINCTIVE word (surname / team name), appears in the answer (accents ignored).
    Generic words are ignored, otherwise 'Haas F1 Team' would be found in any answer containing 'team' and 'British Grand Prix'
    in any answer containing 'Grand Prix'."""
    text, key = norm(answer), norm(name)
    if key in text:
        return True
    distinctive = [w for w in re.split(r"[\s\-]+", key) if w not in GENERIC_NAME_WORDS and len(w) > 3]
    return bool(distinctive) and re.search(r"\b" + re.escape(distinctive[-1]) + r"\b", text) is not None


def score_qa(answer: str, question: str, entities: Dict[str, Any], rows: List[Dict[str, Any]], scope_note: str, glossary_text: str = "",
             gold_rows: int = 3, gold_override: Optional[Dict[str, Any]] = None,
             gold_fields: Optional[List[str]] = None, gold_row_count: bool = False) -> Dict[str, Any]:
    gold = (gold_from_override(gold_override) if gold_override else
            derive_gold(rows, gold_rows, fields=gold_fields, include_row_count=gold_row_count))
    nums = extract_numbers(answer)
    missing = [str(g) for g in gold.numbers if not number_present(g, nums, answer_text=answer)]
    missing += [n for n in gold.names if not name_present(n, answer)]
    answer_times = set(extract_time_strings(answer))
    missing += [s for s in gold.strings if s not in answer_times]
    total = gold.size()
    blob = context_text_blob(question, entities, rows, scope_note) + "\n" + glossary_text
    allowed = context_numbers(blob, len(rows))
    bad_numbers = [n.raw for n in nums if not supported_number(n, allowed)]
    bad_names = unsupported_names(answer, vocabulary(blob))
    return dict(gold_size=total, missing_facts=missing, correctness_fraction=(1 - len(missing) / total) if total else 1.0,
                correct=(not missing) if total else True, unsupported_numbers=bad_numbers, unsupported_names=bad_names,
                faithful=not bad_numbers and not bad_names, causal_hits=causal_hits(answer))


def score_refusal(answer: str, question: str, entities: Dict[str, Any], scope_note: str = "") -> Dict[str, Any]:
    """For questions with NO usable context the answer must say so and must not invent anything."""
    blob = context_text_blob(question, entities, [], scope_note)
    nums = extract_numbers(answer)
    bad_numbers = [n.raw for n in nums if not supported_number(n, context_numbers(blob, 0))]
    bad_names = unsupported_names(answer, vocabulary(blob))
    refused = has_refusal(answer)
    return dict(refused=refused, unsupported_numbers=bad_numbers, unsupported_names=bad_names, refusal_ok=refused and not bad_numbers and not bad_names,
                faithful=not bad_numbers and not bad_names, causal_hits=causal_hits(answer))


# --------------------------------------------------------------------------------------------------------------
# Explanation fidelity: do the features named in the explanation match the top local contributions, with the right direction?
# --------------------------------------------------------------------------------------------------------------
POS_CUES = re.compile(r"\b(push(?:ed|es|ing)?\b[^.]*\bup\b|rais(?:e|ed|es|ing)|increas(?:e|ed|es|ing)|boost(?:ed|s|ing)?|lift(?:ed|s|ing)?|"
                      r"nudg(?:ed|es|ing)?\b[^.]*\bup\b|higher|more likely|help(?:ed|s|ing)?|support(?:ed|s|ing)?|favou?r(?:ed|s|ing)?|strengthen(?:ed|s)?|in favou?r|positive|upward|improv(?:ed|es|ing))\b", re.I)
NEG_CUES = re.compile(r"\b(pull(?:ed|s|ing)?\b[^.]*\bdown\b|lower(?:ed|s|ing)?|reduc(?:e|ed|es|ing)|decreas(?:e|ed|es|ing)|hurt(?:s|ing)?|"
                      r"nudg(?:ed|es|ing)?\b[^.]*\bdown\b|less likely|weigh(?:ed|s|ing)?\s+(?:down|against)|against|drag(?:ged|s|ging)?|negative|downward|held? back|holds? back|dampen(?:ed|s)?|worse)\b", re.I)


def feature_aliases(feature: Dict[str, Any]) -> List[str]:
    aliases = [feature.get("label", ""), feature["name"].replace("_", " ")] + list(feature.get("aliases", []))
    return [norm(a) for a in aliases if a]


def mentions(feature: Dict[str, Any], text: str) -> bool:
    t = norm(text)
    return any(re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", t) for a in feature_aliases(feature))


def sentences_about(feature: Dict[str, Any], text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [s for s in parts if mentions(feature, s)]


def direction_ok(feature: Dict[str, Any], text: str) -> bool:
    expected_positive = feature["shap"] > 0
    for sentence in sentences_about(feature, text):
        pos, neg = bool(POS_CUES.search(sentence)), bool(NEG_CUES.search(sentence))
        if expected_positive and pos and not neg:
            return True
        if not expected_positive and neg and not pos:
            return True
    return False


def listed_features(features: List[Dict[str, Any]], k: int = 3) -> List[Dict[str, Any]]:
    """The features that the explanation prompt shows (top-k raising + top-k lowering), the same rule as build_explanation_prompt."""
    ranked = sorted(features, key=lambda f: -abs(f["shap"]))[: max(k, 1) * 2]
    return [f for f in ranked if f["shap"] > 0][:k] + [f for f in ranked if f["shap"] < 0][:k]


def score_explanation(answer: str, ctx: Dict[str, Any], context_text: str, k: int = 3) -> Dict[str, Any]:
    features = ctx["features"]
    top = sorted(features, key=lambda f: -abs(f["shap"]))[:3]
    listed = listed_features(features, k)
    named = [f for f in features if mentions(f, answer)]
    names_top = {f["name"] for f in top}
    names_listed = {f["name"] for f in listed}
    named_names = {f["name"] for f in named}
    recall = len(named_names & names_top) / len(names_top) if names_top else 1.0
    precision = len(named_names & names_listed) / len(named_names) if named_names else 0.0
    checkable = [f for f in named if f["name"] in names_listed]
    direction = sum(direction_ok(f, answer) for f in checkable) / len(checkable) if checkable else 0.0
    allowed = context_numbers(context_text, 0)
    allowed.update({round(ctx["probability"] * 100, 0), round(ctx["probability"] * 100, 1)})
    bad_numbers = [n.raw for n in extract_numbers(answer) if not supported_number(n, allowed)]
    bad_names = unsupported_names(answer, vocabulary(context_text))
    return dict(recall_top3=recall, precision_listed=precision, direction_accuracy=direction,
                fidelity_score=(recall + precision + direction) / 3, fidelity_pass=(recall == 1.0 and precision == 1.0 and direction == 1.0),
                named_features=sorted(named_names), top_features=sorted(names_top), unsupported_numbers=bad_numbers, unsupported_names=bad_names,
                faithful=not bad_numbers and not bad_names, causal_hits=causal_hits(answer))
