from __future__ import annotations
from typing import Any
from nlu import member1_nlu as nlu

class Member1NLUBridge:
    """Thin adapter around Member 1's published analyze()/check_required() API."""

    def analyze(self, text: str) -> dict[str, Any]:
        raw = nlu.analyze(text)
        ent = raw["entities"]
        slots = {k: v for k, v in raw["slots"].items() if v is not None}

        ambiguous = {}
        for item in ent.get("ambiguous", []):
            ambiguous[item["slot"]] = item.get("options", [])

        labels: dict[str, str] = {}
        drivers = ent.get("drivers", [])
        if len(drivers) >= 1:
            labels["driver"] = drivers[0]["name"]
        if len(drivers) >= 2:
            labels["driver2"] = drivers[1]["name"]
        if ent.get("constructors"):
            labels["constructor"] = ent["constructors"][0]["name"]
        if ent.get("circuits"):
            labels["circuit"] = ent["circuits"][0]["name"]
        if ent.get("race") and ent["race"].get("status") == "found":
            race = ent["race"]
            labels["race"] = f"{race['year']} {race['gp'].title()} Grand Prix"
        if raw["slots"].get("year") is not None:
            labels["year"] = str(raw["slots"]["year"])
        if raw["slots"].get("year_range") is not None:
            r = raw["slots"]["year_range"]
            labels["year_range"] = f"{r['start']}–{r['end']}"

        return {
            "raw": raw,
            "status": raw["status"],
            "intent": raw["intent"],
            "message": raw["message"],
            "slots": slots,
            "labels": labels,
            "ambiguous": ambiguous,
            "followup_candidate": bool(raw.get("followup_candidate")),
            "pronoun": bool(raw.get("pronoun")),
            "prediction_fields": dict(raw.get("prediction_fields") or {}),
        }

    def check_required(self, intent: str, merged_slots: dict[str, Any], analysis: dict | None = None, *, ignore_ambiguity: bool = False) -> str | None:
        ent = None
        if analysis:
            ent = dict(analysis["raw"]["entities"])
            if ignore_ambiguity:
                ent["ambiguous"] = []
        return nlu.check_required(intent, merged_slots, ent)
