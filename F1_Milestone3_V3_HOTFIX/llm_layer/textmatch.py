"""Small text tools for the evaluation: find numbers and names in an answer and compare them with the retrieved context.
These are HEURISTICS (regular expressions, no model): good enough to rank models and to flag problems, and every flag is
inspectable in the results file. Their limits are listed in README_MEMBER3.md."""
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, List, Set

WORD_NUM = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
COUNT_NOUNS = r"(?:wins?|races?|points?|podiums?|poles?|stops?|drivers?|teams?|seasons?|laps?|times|titles?|finish(?:es)?|retirements?|entries|places?|positions?)"
ADVERB_NUM_RE = re.compile(r"\b(once|twice)\b", re.I)      # "won once", "finished ahead twice"
WORD_NUM_RE = re.compile(r"\b(" + "|".join(WORD_NUM) + r")\s+(?:(?:\w+)\s+)?" + COUNT_NOUNS + r"\b", re.I)

TIME_RE = re.compile(r"(?<![\w.])\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?(?!\w)")
ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
NUM_RE = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
NAME_RE = re.compile(r"(?<!\w)[A-ZÀ-ÖØ-Þ][\w'’\-]+")

COMMON = set("""the a an in on at for from to of and but or based according overall however there this that these those he she they his her their it its
i we you yes no between during with over across only most both each per after before since until note scope sorry unfortunately here answer context
results result formula one grand prix gp f1 neo4j knowledge graph shap lime january february march april may june july august september october
november december monday tuesday wednesday thursday friday saturday sunday which who what when where how why while although also then thus so as by is are was
were has have had will would can could may might must should if not than into out up down more less many much some any all other another same such
looking notably specifically additionally furthermore meanwhile currently certainly sure thanks hello hey great finally lastly ultimately first second third next last
overall in total together interestingly importantly otherwise instead still yet even just very quite really actually
season seasons race races qualifying earlier smaller despite three conversely first secondly thirdly summary performance figures figure
record records data retrieved driver drivers constructor constructors circuit circuits prediction probability threshold actual finish finished
podium non-podium positive negative contribution contributions model models grand grands prix""".split())

REFUSAL_PATTERNS = [r"don'?t have (?:the )?(?:knowledge|data|information)", r"do not have (?:the )?(?:knowledge|data|information)",
                    r"cannot answer", r"can'?t answer", r"unable to answer", r"not able to answer", r"no data", r"insufficient",
                    r"not (?:in|part of) (?:the )?(?:knowledge graph|context|retrieved)", r"outside (?:the )?(?:scope|what)", r"has no data",
                    r"isn'?t covered", r"no information", r"cannot be answered", r"can'?t be answered"]
REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.I)

CAUSAL_RE = re.compile(r"\b(because of|because|caused|causes?|causing|due to|owing to|thanks to|result(?:s|ed)? in|leads? to|led to|"
                       r"responsible for|is why|explains? why|the reason (?:for|why)|decided)\b", re.I)


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(text).lower()).strip()


@dataclass
class Num:
    value: float
    raw: str
    percent: bool = False


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "").rstrip("%"))


def extract_numbers(text: str) -> List[Num]:
    """Numbers written with digits (and counts written as words such as 'three wins'). Times (1:28.617) and ISO dates are
    removed first so their fragments are not counted as separate numbers."""
    cleaned = ISO_DATE_RE.sub(" ", TIME_RE.sub(" ", text))
    numbers = []
    for match in NUM_RE.finditer(cleaned):
        raw = match.group(0)
        value = _to_float(raw)
        start = match.start()
        if start >= 1 and cleaned[start - 1] == "-" and (start == 1 or cleaned[start - 2] in " ("):
            value = -value
        numbers.append(Num(value, raw, raw.endswith("%")))
    for match in WORD_NUM_RE.finditer(cleaned):
        numbers.append(Num(float(WORD_NUM[match.group(1).lower()]), match.group(0)))
    for match in ADVERB_NUM_RE.finditer(cleaned):
        numbers.append(Num(1.0 if match.group(1).lower() == "once" else 2.0, match.group(0)))
    return numbers


def extract_time_strings(text: str) -> List[str]:
    return TIME_RE.findall(text)


def date_parts(text: str) -> Set[float]:
    parts = set()
    for iso in ISO_DATE_RE.findall(text):
        parts.update(float(p) for p in iso.split("-"))
    return parts


def decimals(value: float) -> int:
    text = repr(round(value, 6))
    return len(text.split(".")[1].rstrip("0")) if "." in text else 0


def context_numbers(blob: str, n_rows: int = 0) -> Set[float]:
    values = {n.value for n in extract_numbers(blob)} | date_parts(blob)
    values.update(float(i) for i in range(0, max(n_rows, 1) + 1))        # row numbers / counts of rows are allowed
    return values


def supported_number(num: Num, allowed: Set[float]) -> bool:
    """A number in the answer is supported if it equals a context number, or is a rounding of one (e.g. 93.1 for 93.13),
    or (with a % sign) equals a context fraction times 100."""
    x = abs(num.value)
    for c in allowed:
        c_abs = abs(c)
        if abs(x - c_abs) <= 1e-9:
            return True
        d = decimals(x)
        if decimals(c_abs) > d and abs(round(c_abs, d) - x) <= 1e-9:
            return True
        if num.percent and 0 <= c_abs <= 1.0000001 and abs(x - c_abs * 100) <= 0.51:
            return True
        if num.percent and abs(x - c_abs) <= 0.51:
            return True
    return False


def vocabulary(blob: str) -> Set[str]:
    words = set(re.findall(r"[\w'’]+", norm(blob)))
    words.update(w for token in re.findall(r"[\w'’\-]+", norm(blob)) for w in re.split(r"[-_]", token))      # also split column names such as Avg_Finish
    words = {re.sub(r"['’]s$", "", w) for w in words}
    # Common race-name adjective -> place-name variants are grounded paraphrases,
    # not invented entities (e.g. Australian Grand Prix -> "in Australia").
    geographic_variants = {
        "austrian": "austria", "australian": "australia", "japanese": "japan",
        "chinese": "china", "arabian": "arabia", "british": "britain",
    }
    for adjective, place in geographic_variants.items():
        if adjective in words:
            words.add(place)
        if place in words:
            words.add(adjective)
    return words


def _sentence_start(answer: str, pos: int) -> bool:
    prefix = answer[:pos].rstrip()
    return not prefix or prefix[-1] in ".!?\n"


def unsupported_names(answer: str, vocab: Set[str]) -> List[str]:
    """Flag likely unsupported named entities without treating ordinary capitalised prose as hallucination.

    The old heuristic flagged every unknown capitalised token, so harmless sentence
    starters such as ``Season``, ``Earlier`` and ``Despite`` counted as hallucinated
    names. This version keeps the check intentionally conservative:

    * context vocabulary always wins;
    * common discourse/metric words are ignored;
    * a lone capitalised sentence starter is ignored unless it behaves like an entity
      subject (e.g. ``Ferrari won...``);
    * capitalised multi-word names (``Lewis Hamilton``) remain checkable because the
      first token is followed by another capitalised token and the second token is not
      a sentence starter.
    """
    bad = []
    entity_subject_verb = re.compile(
        r"^\s+(?:won|wins|scored|scores|finished|finishes|recorded|records|took|takes|had|has|raced|races|"
        r"joined|joins|left|leaves|was|is|were|are|earned|earns|achieved|achieves)\b", re.I)
    next_capital = re.compile(r"^\s+[A-ZÀ-ÖØ-Þ][\w'’\-]+")

    for match in NAME_RE.finditer(answer):
        token = re.sub(r"['’]s$", "", match.group(0))
        if len(token) < 2 or token.isupper():
            continue
        key = norm(token)
        parts = key.split("-")
        if key in COMMON or key in vocab or parts[0] in vocab or all(p in COMMON or p in vocab for p in parts):
            continue

        after = answer[match.end():]
        if _sentence_start(answer, match.start()) and not next_capital.match(after) and not entity_subject_verb.match(after):
            # Most false positives were ordinary sentence-opening words. A genuine
            # one-token entity subject is still checked when followed by an entity-like verb.
            continue
        if token not in bad:
            bad.append(token)
    return bad


def has_refusal(text: str) -> bool:
    return bool(REFUSAL_RE.search(text))


def causal_hits(text: str) -> List[str]:
    return [m.group(0).lower() for m in CAUSAL_RE.finditer(text)]
