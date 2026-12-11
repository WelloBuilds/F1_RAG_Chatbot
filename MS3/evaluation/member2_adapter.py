"""Glue between Member 2's code (her repo files at the repository root: nlu.py from Member 1, retrieval.py / queries.py, prediction_service.py,
explainer.py) and this evaluation. It only CALLS her public functions; nothing of hers is changed.

  python -m evaluation.build_real_items --pipeline evaluation.member2_adapter:run_question --explain evaluation.member2_adapter:explain_case

Run it from the folder that contains her files (or set MEMBER2_DIR=that folder). It needs Neo4j reachable (her config.txt) and her
milestone3_artifacts/ folder (saved model, metadata, global SHAP csv)."""
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

for _path in (os.environ.get("MEMBER2_DIR"), os.getcwd()):
    if _path and _path not in sys.path:
        sys.path.insert(0, _path)

# name -> (plain-English label, aliases people may use). Aliases that would match several features at once are left out on purpose.
FEATURE_LABELS: Dict[str, Tuple[str, List[str]]] = {
    "n_entrants": ("Number of drivers in the race", ["field size", "number of entrants"]),
    "pit_lane_start": ("Pit-lane start", ["pit lane start", "starting from the pit lane"]),
    "grid_eff": ("Starting grid position", ["grid position", "starting position", "grid slot", "starting grid", "starts from"]),
    "quali_pos": ("Qualifying position", ["qualifying result", "qualifying", "qualified"]),
    "quali_missing": ("Qualifying data missing", ["no qualifying data"]),
    "con_podium_rate_l5": ("Team podium rate, last 5 races", ["team podium rate"]),
    "con_avg_finish_l5": ("Team average finish, last 5 races", ["team average finish"]),
    "con_dnf_rate_l5": ("Team retirement rate, last 5 races", ["team retirement rate"]),
    "con_mech_dnf_rate_l10": ("Team mechanical-failure rate, last 10 races", ["mechanical failure rate", "team mechanical"]),
    "con_n_prior_races": ("Team races so far", ["team experience"]),
    "drv_pts_before": ("Driver championship points before the race", ["driver points before"]),
    "drv_pos_before": ("Driver championship position before the race", ["driver standing", "championship position"]),
    "drv_wins_before": ("Driver wins this season before the race", ["wins before the race", "season wins"]),
    "drv_pts_share_before": ("Driver share of the points before the race", ["points share"]),
    "con_pts_before": ("Team championship points before the race", ["team points before"]),
    "con_pos_before": ("Team championship position before the race", ["team standing"]),
    "con_pts_share_before": ("Team share of the points before the race", ["team points share"]),
    "is_season_opener": ("Season opener", ["first race of the season", "opening race"]),
    "form_podium_rate_3": ("Driver podium rate, last 3 races", []),
    "form_podium_rate_5": ("Driver podium rate, last 5 races", []),
    "form_podium_rate_10": ("Driver podium rate, last 10 races", []),
    "form_avg_finish_5": ("Driver average finish, last 5 races", []),
    "form_classified_rate_5": ("Driver classified-finish rate, last 5 races", []),
    "form_career_podium_rate": ("Driver career podium rate", ["career podium rate"]),
    "n_prior_races": ("Driver races so far", ["driver experience", "career races"]),
    "form_is_debut": ("Debut race", ["first career race", "debut"]),
}
RACE_RE = re.compile(r"^\s*(\d{4})\s+(.+?)\s*$")


def _clean(value: Any) -> Any:
    return value.isoformat() if hasattr(value, "isoformat") else value


def run_question(text: str) -> Dict[str, Any]:
    """Question text -> Member 1's NLU, then Member 2's retrieval."""

    from nlu import analyze
    from retrieval import retrieve

    nlu = analyze(text, classifier="rule")

    if nlu.get("status") != "ok":
        return {
            "intent": nlu.get("intent") or "unknown",
            "template": "",
            "entities": {},
            "rows": [],
            "scope_note": ""
        }

    intent = nlu["intent"]
    slots = dict(nlu["slots"])

    intent_mapping = {
        "driver_circuit_record": "driver_circuit_performance",
        "head_to_head": "teammate_head_to_head",
        "season_history": "out_of_scope",
        "race_circuit_facts": "race_results",
        "pit_stops": "pit_stop_analysis",
    }

    intent = intent_mapping.get(intent, intent)

    if nlu["intent"] == "race_circuit_facts":
        slots["question_type"] = "circuit_details"

    result = retrieve(intent, slots)

    intent = intent_mapping.get(intent, intent)

    result = retrieve(intent, nlu["slots"])

    rows = [
        {k: _clean(v) for k, v in row.items()}
        for row in (result.get("results") or [])
    ]

    return {
        "intent": result["intent"],
        "template": result.get("template") or "",
        "entities": dict(result.get("parameters") or {}),
        "rows": rows,
        "scope_note": ""
    }


def _first_row(intent: str, entities: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    from retrieval import retrieve
    try:
        rows = retrieve(intent, entities).get("results") or []
        return rows[0] if rows else None
    except Exception:                              # graph facts are optional: never break the explanation because of them
        return None


def _format_row(row: Dict[str, Any]) -> str:
    return ", ".join(f"{k.replace('_', ' ')}: {_clean(v)}" for k, v in row.items() if v not in (None, ""))


def explain_case(spec: Dict[str, str]) -> Dict[str, Any]:
    """{'driver': 'Lando Norris', 'race': '2024 Miami Grand Prix'} -> the explanation context used by llm_layer.prompts.build_explanation_prompt."""
    from prediction_service import predict_from_driver_race
    from explainer import explain_prediction
    from retrieval import retrieve
    match = RACE_RE.match(spec["race"])
    if not match:
        raise ValueError(f"race must look like '2024 Miami Grand Prix', got {spec['race']!r}")
    year, race = int(match.group(1)), match.group(2)
    result = predict_from_driver_race(spec["driver"], race, year)
    pred, values, local = result["prediction"], result["features"], result["local_explanation"]
    contributions = local.get("all_contributions") or explain_prediction(values)["all_contributions"]       # all 26 SHAP values, not only the top 3 + 3
    shap = {c["feature"]: float(c["contribution"]) for c in contributions}
    features = [{"name": name, "label": FEATURE_LABELS.get(name, (name.replace("_", " "), []))[0], "value": values[name], "shap": shap.get(name, 0.0),
                 "aliases": FEATURE_LABELS.get(name, ("", []))[1]} for name in values]
    actual = None
    row = _first_row("race_results", {"driver": spec["driver"], "race": race, "year": year})
    if row and row.get("positionOrder") is not None:
        actual = f"P{int(row['positionOrder'])}"
    facts = []
    try:
        facts = _graph_facts_before(spec["driver"], race, year, row, retrieve)
    except Exception:
        facts = []
    return {"driver": spec["driver"], "race": spec["race"], "probability": float(pred["podium_probability"]), "threshold": float(pred["threshold"]),
            "predicted_class": str(pred["predicted_class"]).lower().replace("_", " "), "actual": actual, "top_k": 3, "shap_units": local.get("shap_units", ""),
            "features": features, "global_importance": _global(result.get("global_shap_importance") or []), "graph_facts": facts}


def _graph_facts_before(driver: str, race: str, year: int, own_result: Optional[Dict[str, Any]], retrieve) -> List[str]:
    details = _first_row("race_results", {"race": race, "year": year, "question_type": "circuit_details"})
    if not details:
        return []
    date, circuit = str(details.get("date", ""))[:10], details.get("circuit")
    facts: List[str] = []
    if circuit and date:
        record = _first_row("driver_circuit_performance", {"driver": driver, "circuit": circuit, "before_date": date})
        if record:
            facts.append(f"{driver}'s record at {circuit} before {date}: {_format_row(record)}")
    constructor = (own_result or {}).get("constructor")
    if constructor and date:
        rel = _first_row("constructor_performance", {"constructor": constructor, "start_year": year - 3, "end_year": year, "metric": "reliability", "before_date": date})
        if rel:
            facts.append(f"{constructor}'s reliability from {year - 3} to {year}, races before {date}: {_format_row(rel)}")
    return facts


def _global(records: List[Dict[str, Any]], top: int = 5) -> List[Dict[str, Any]]:
    """Member 2's global_shap_importance.csv rows -> [{'label', 'importance'}]; the column names are not fixed, so be tolerant."""
    out = []
    for rec in records[:top]:
        text = [v for v in rec.values() if isinstance(v, str)]
        numbers = [(k, v) for k, v in rec.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if not text or not numbers:
            continue
        key, value = next(((k, v) for k, v in numbers if any(w in k.lower() for w in ("shap", "import", "mean"))), numbers[0])
        out.append({"label": FEATURE_LABELS.get(text[0], (text[0].replace("_", " "), []))[0], "importance": round(float(value), 4)})
    return out
