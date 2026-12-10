"""Plain-language scope sentences and column meanings that go into the prompt. Looked up by template name OR intent name
(substring match, so Member 2's exact names do not matter much). Scope sentences contain no numbers on purpose: every number
the model repeats must come from the retrieved rows."""
from typing import List

DEFAULT_SCOPE = "Grand Prix results only (sprint races are not included), as stored in the Formula 1 knowledge graph."

# (keywords, scope sentence): first match wins
SCOPE_RULES = [
    (("pit",), "Pit-stop figures cover only the races for which the knowledge graph has recorded stops; Grand Prix races only."),
    (("qualif", "grid", "pole", "q3"), "Qualifying figures cover only the seasons for which the knowledge graph has qualifying data; Grand Prix races only."),
    (("reliab", "classified", "retire"), "Reliability counts race entries in Grand Prix races only; a classified finish means the status is Finished or a lap-down finish."),
    (("head", "teammate", "ahead", "versus"), "Only races in which both drivers drove for the same constructor are compared, by finishing order; Grand Prix races only."),
    (("circuit", "race_fact", "winner", "podium_at"), "Race and circuit facts come from Grand Prix races stored in the knowledge graph; sprint races are not included."),
    (("season", "history", "change"), "Season figures count Grand Prix races only (sprint points are excluded)."),
]

# column name (lower case) -> meaning
COLUMN_MEANINGS = {
    "driver": "full name of the driver", "constructor": "name of the team (constructor)", "points": "championship points from Grand Prix races (sprints excluded)",
    "wins": "races won (finishing position 1)", "podiums": "finishes in positions 1 to 3", "poles": "pole positions (first on the starting grid)",
    "entries": "race entries (one per driver per race)", "classified": "entries that ended with a classified finish (status Finished or a lap down)",
    "reliability": "classified finishes divided by entries, a value from 0 to 1", "shared_races": "races in which both drivers drove for the same constructor",
    "starts": "races actually started", "avg_finish": "average finishing position (lower is better)", "grid": "starting grid position",
    "finish": "final classified order", "places_gained": "grid position minus finishing position (positive = gained places)",
    "duration": "pit-stop duration in seconds", "lap": "lap number", "stops": "number of pit stops", "avg_stops": "average pit stops per driver",
    "q3_appearances": "number of races in which the driver reached the third qualifying part",
    "drivers_changed": "number of drivers whose main team changed", "drivers": "names of the drivers",
    "drivers_count": "number of different drivers", "constructors_count": "number of different constructors", "races": "number of races", "winners": "number of different race winners",
    "non_classified": "entries that were not classified as Finished or a lap-down finish", "non_classified_rate": "non-classified entries divided by entries, from 0 to 1",
    "shared_qualifying_sessions": "qualifying sessions in which both drivers drove for the same constructor", "constructors": "names of the constructors",
    "position": "finishing position", "location": "city or area of the circuit", "country": "country of the circuit", "circuit": "name of the circuit",
}
SUFFIX_MEANINGS = [("_ahead", "number of shared races in which that driver finished ahead of the other (by finishing order)")]


def scope_for(key: str, scope_note: str = "") -> str:
    """The scope sentence for the prompt: the template's own scope_note if it has one, otherwise a generic sentence."""
    if scope_note and scope_note.strip():
        return scope_note.strip()
    lowered = (key or "").lower()
    for words, sentence in SCOPE_RULES:
        if any(w in lowered for w in words):
            return sentence
    return DEFAULT_SCOPE


def glossary_lines(key: str, columns: List[str]) -> List[str]:
    """One 'Column = meaning' line per result column we know how to explain (key kept for symmetry / future per-template wording)."""
    lines = []
    for column in columns:
        lowered = column.lower()
        meaning = COLUMN_MEANINGS.get(lowered)
        if meaning is None:
            meaning = next((text for suffix, text in SUFFIX_MEANINGS if lowered.endswith(suffix)), None)
        if meaning:
            lines.append(f"{column} = {meaning}")
    return lines
