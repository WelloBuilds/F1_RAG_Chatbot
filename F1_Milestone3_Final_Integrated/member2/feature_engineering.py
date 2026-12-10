"""Leakage-safe Milestone 1 feature reconstruction for a driver/race prediction.

This module mirrors the feature definitions in the executed Milestone 1 notebook.
It expects the original Ergast/Kaggle CSV files in the project root and the
exported Milestone 3 metadata in ./milestone3_artifacts/metadata.json.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = Path(os.getenv("M3_ARTIFACTS_DIR", ROOT / "milestone3_artifacts"))
CSV_DIR = Path(os.getenv("F1_DATA", ROOT))

with (ARTIFACTS_DIR / "metadata.json").open(encoding="utf-8") as f:
    FEATURES: list[str] = json.load(f)["features"]

# Same hand-reviewed status mapping and keyword rules as Milestone 1.
EXACT_STATUS = {
    "Retired": "ambiguous", "Puncture": "ambiguous", "Tyre": "ambiguous",
    "Wheel": "ambiguous", "Wheel nut": "ambiguous", "Damage": "ambiguous",
    "Debris": "ambiguous", "Front wing": "ambiguous", "Rear wing": "ambiguous",
    "Broken wing": "ambiguous", "Undertray": "ambiguous", "Driver Seat": "ambiguous",
    "Seat": "ambiguous", "Out of fuel": "non_mechanical", "Driver unwell": "non_mechanical",
    "Illness": "non_mechanical", "Safety concerns": "non_mechanical", "Safety": "non_mechanical",
}
NONMECH = re.compile(
    r"collision|accident|spun off|crash|disqualif|exclu|withdr|illness|unwell|safety|did not|driver|fatal",
    re.I,
)
MECH = re.compile(
    r"engine|gearbox|transmission|clutch|hydraulic|brake|power unit|power loss|electrical|electronic|suspension|"
    r"overheat|\boil|fuel|turbo|water|exhaust|drive ?shaft|differential|radiator|mechanical|battery|\bers\b|"
    r"energy recovery|throttle|technical|vibration|steering|cooling|pneumatic|drivetrain|ignition|spark|halfshaft|"
    r"axle|alternator|magneto|injection|supercharger|distributor|cv joint|wheel bearing|heat shield|track rod|misfire",
    re.I,
)


def classify_status(value: Any) -> str:
    if pd.isna(value):
        return "unmapped"
    value = str(value).strip()
    if value == "Finished" or value.startswith("+"):
        return "finished"
    if value in EXACT_STATUS:
        return EXACT_STATUS[value]
    if NONMECH.search(value):
        return "non_mechanical"
    if MECH.search(value):
        return "mechanical"
    return "unmapped"


def _read_csv(name: str) -> pd.DataFrame:
    path = CSV_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    return pd.read_csv(path, na_values=[r"\N"], keep_default_na=True, low_memory=False)


def _numeric(df: pd.DataFrame, columns: list[str]) -> None:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


@lru_cache(maxsize=1)
def load_source_tables() -> dict[str, pd.DataFrame]:
    """Load only the CSV tables used by the Milestone 1 feature builders."""
    tables = {
        name: _read_csv(name)
        for name in [
            "results", "races", "circuits", "drivers", "constructors", "status",
            "qualifying", "driver_standings", "constructor_standings",
        ]
    }

    _numeric(tables["results"], [
        "resultId", "raceId", "driverId", "constructorId", "grid", "positionOrder", "statusId"
    ])
    _numeric(tables["races"], ["raceId", "year", "round", "circuitId"])
    _numeric(tables["circuits"], ["circuitId"])
    _numeric(tables["drivers"], ["driverId"])
    _numeric(tables["constructors"], ["constructorId"])
    _numeric(tables["status"], ["statusId"])
    _numeric(tables["qualifying"], ["qualifyId", "raceId", "driverId", "position"])
    _numeric(tables["driver_standings"], ["raceId", "driverId", "points", "position", "wins"])
    _numeric(tables["constructor_standings"], ["raceId", "constructorId", "points", "position", "wins"])

    tables["races"]["date"] = pd.to_datetime(tables["races"]["date"], errors="coerce")
    return tables


def _build_base(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Recreate Milestone 1's unique driver-race base, before feature creation."""
    results = t["results"].copy()
    # Milestone 1's approved shared-drive rule: retain the lowest resultId.
    results = results.sort_values("resultId").drop_duplicates(["raceId", "driverId"], keep="first")

    races = t["races"][
        ["raceId", "year", "round", "circuitId", "date", "name"]
    ].rename(columns={"name": "race_name"})
    circuits = t["circuits"][
        ["circuitId", "name" ]
    ].rename(columns={"name": "circuit_name"})
    statuses = t["status"][ ["statusId", "status"] ].rename(columns={"status": "status_text"})

    q = t["qualifying"].copy()
    q = q.sort_values(["raceId", "driverId", "qualifyId"])
    q = q.drop_duplicates(["raceId", "driverId"], keep="first")
    q = q.rename(columns={"position": "quali_pos"})[["raceId", "driverId", "quali_pos"]]

    base = (
        results.merge(races, on="raceId", how="left")
        .merge(circuits, on="circuitId", how="left")
        .merge(statuses, on="statusId", how="left")
        .merge(q, on=["raceId", "driverId"], how="left")
    )

    # Same exclusions as Milestone 1.
    position_text = base["positionText"].astype("string").fillna("")
    base = base[~position_text.isin(["F", "W"])].copy()
    indy = base["circuit_name"].astype("string").str.contains("Indianapolis", case=False, na=False)
    base = base[~(indy & (base["year"] <= 1960))].copy()

    base["podium"] = base["positionOrder"].le(3).fillna(False).astype(int)
    status_text = base["status_text"].astype("string").fillna("")
    base["finished"] = status_text.eq("Finished") | status_text.str.startswith("+", na=False)
    base["dnf"] = (~base["finished"]).astype(int)
    base["classified"] = position_text.reindex(base.index).str.fullmatch(r"\d+").fillna(False).astype(int)

    base = base.sort_values(["date", "round", "raceId", "driverId"]).reset_index(drop=True)
    return base


def _normalise_name(value: str) -> str:
    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _resolve_driver(t: dict[str, pd.DataFrame], driver: str | int) -> int:
    drivers = t["drivers"].copy()
    if isinstance(driver, (int, np.integer)) or str(driver).isdigit():
        driver_id = int(driver)
        if drivers[drivers.driverId == driver_id].empty:
            raise ValueError(f"Unknown driverId: {driver_id}")
        return driver_id

    drivers["full_name"] = drivers["forename"].fillna("").astype(str) + " " + drivers["surname"].fillna("").astype(str)
    target = _normalise_name(str(driver))
    exact = drivers[drivers.full_name.map(_normalise_name) == target]
    if exact.empty:
        exact = drivers[drivers.surname.map(_normalise_name) == target]
    if exact.empty:
        raise ValueError(f"Driver '{driver}' was not found in drivers.csv")
    if len(exact) > 1:
        choices = exact.full_name.tolist()
        raise ValueError(f"Driver name '{driver}' is ambiguous. Matches: {choices}")
    return int(exact.iloc[0].driverId)


def _resolve_race(t: dict[str, pd.DataFrame], race: str, year: int) -> int:
    races = t["races"]
    candidates = races[races.year == int(year)].copy()
    target = _normalise_name(race)
    exact = candidates[candidates.name.map(_normalise_name) == target]
    if exact.empty:
        exact = candidates[candidates.name.map(lambda x: target in _normalise_name(x) or _normalise_name(x) in target)]
    if exact.empty:
        raise ValueError(f"Race '{race}' in {year} was not found in races.csv")
    if len(exact) > 1:
        raise ValueError(f"Race name '{race}' is ambiguous in {year}: {exact.name.tolist()}")
    return int(exact.iloc[0].raceId)


def _is_before(df: pd.DataFrame, target: pd.Series) -> pd.Series:
    # Matches Milestone 1's chronological [date, round, raceId] ordering.
    return (
        (df.date < target.date)
        | ((df.date == target.date) & (df["round"] < target["round"]))
        | ((df.date == target.date) & (df["round"] == target["round"]) & (df.raceId < target.raceId))
    )


def _standing_values(
    table: pd.DataFrame, races: pd.DataFrame, key: str, entity_id: int,
    year: int, round_number: int,
) -> tuple[float, float, float, float]:
    joined = table.merge(races[["raceId", "year", "round"]], on="raceId", how="inner")
    same_entity = joined[(joined[key] == entity_id) & (joined.year == year) & (joined["round"] < round_number)]
    if same_entity.empty:
        points, position, wins = 0.0, np.nan, 0.0
    else:
        latest = same_entity.sort_values(["round", "raceId"]).iloc[-1]
        points = float(latest.points) if pd.notna(latest.points) else 0.0
        position = float(latest.position) if pd.notna(latest.position) else np.nan
        wins = float(latest.wins) if pd.notna(latest.wins) else 0.0

    all_prior = joined[(joined.year == year) & (joined["round"] < round_number)]
    if all_prior.empty:
        leader_points = 0.0
    else:
        last_round = all_prior["round"].max()
        leader_points = float(all_prior.loc[all_prior["round"] == last_round, "points"].max())
        if not np.isfinite(leader_points):
            leader_points = 0.0
    share = points / leader_points if leader_points > 0 else 0.0
    return points, position, wins, share


def build_features_for_driver_race(
    driver: str | int,
    race: str,
    year: int,
) -> dict[str, float | int | None]:
    """Build the exact 26 Milestone 1 pre-race features for a known driver/race.

    `race` is the Grand Prix name (for example, "British Grand Prix").
    This automatic path requires the target race/driver entry to exist in the
    local historical CSVs. For an upcoming race absent from the data, use the
    manual-feature route or supply defaults/input values through the prediction UI.
    """
    t = load_source_tables()
    base = _build_base(t)
    driver_id = _resolve_driver(t, driver)
    race_id = _resolve_race(t, race, int(year))

    target_rows = base[(base.raceId == race_id) & (base.driverId == driver_id)]
    if len(target_rows) != 1:
        raise ValueError(
            f"Expected one started driver-race row for driver={driver!r}, race={race!r} {year}; "
            f"found {len(target_rows)}. The automatic path requires this entry in results.csv."
        )
    target = target_rows.iloc[0]
    constructor_id = int(target.constructorId)

    # 1) GRID: same definitions as Milestone 1.
    race_entries = base[base.raceId == race_id]
    n_entrants = int(race_entries.driverId.nunique())
    grid = float(target.grid) if pd.notna(target.grid) else np.nan
    pit_lane_start = int(pd.notna(grid) and grid == 0)
    grid_eff = grid if pd.notna(grid) and grid > 0 else float(n_entrants + 1)

    # 2) QUALIFYING: same quali_pos and explicit missingness flag.
    quali_pos = float(target.quali_pos) if pd.notna(target.quali_pos) else np.nan
    quali_missing = int(pd.isna(quali_pos))

    # Historical rows strictly before the target race.
    prior_driver = base[(base.driverId == driver_id) & _is_before(base, target)].sort_values(
        ["date", "round", "raceId"]
    )

    # 3) CONSTRUCTOR FORM: aggregate the cars to one row per constructor/race first.
    mech = base.status_text.map(classify_status).eq("mechanical").astype(int)
    constructor_rows = base[base.constructorId == constructor_id].copy()
    constructor_rows["mech"] = mech.loc[constructor_rows.index]
    per_race = (
        constructor_rows.groupby(["constructorId", "raceId"], as_index=False)
        .agg(
            date=("date", "first"), round=("round", "first"),
            podium=("podium", "mean"), finish=("positionOrder", "mean"),
            dnf=("dnf", "mean"), mech=("mech", "mean"),
        )
        .sort_values(["date", "round", "raceId"])
    )
    prior_constructor = per_race[
        (per_race.date < target.date)
        | ((per_race.date == target.date) & (per_race["round"] < target["round"]))
        | ((per_race.date == target.date) & (per_race["round"] == target["round"]) & (per_race.raceId < target.raceId))
    ]

    def prior_mean(series: pd.Series, window: int) -> float:
        return float(series.tail(window).mean()) if len(series) else np.nan

    con_podium_rate_l5 = prior_mean(prior_constructor.podium, 5)
    con_avg_finish_l5 = prior_mean(prior_constructor.finish, 5)
    con_dnf_rate_l5 = prior_mean(prior_constructor.dnf, 5)
    con_mech_dnf_rate_l10 = prior_mean(prior_constructor.mech, 10)
    con_n_prior_races = int(len(prior_constructor))

    # 4) STANDINGS: latest standings from an earlier round of the same season.
    year_value, round_value = int(target.year), int(target["round"])
    drv_pts, drv_pos, drv_wins, drv_share = _standing_values(
        t["driver_standings"], t["races"], "driverId", driver_id, year_value, round_value
    )
    con_pts, con_pos, _con_wins, con_share = _standing_values(
        t["constructor_standings"], t["races"], "constructorId", constructor_id, year_value, round_value
    )
    has_constructor_standings = year_value >= 1958

    # 5) DRIVER FORM: only previous driver races; same shift-before-window semantics.
    prior_podium = prior_driver.podium.astype(float)
    prior_positions = pd.to_numeric(prior_driver.positionOrder, errors="coerce")
    prior_classified = prior_driver.classified.astype(float)

    form_podium_rate_3 = prior_mean(prior_podium, 3)
    form_podium_rate_5 = prior_mean(prior_podium, 5)
    form_podium_rate_10 = prior_mean(prior_podium, 10)
    form_avg_finish_5 = prior_mean(prior_positions, 5)
    form_classified_rate_5 = prior_mean(prior_classified, 5)
    form_career_podium_rate = float(prior_podium.mean()) if len(prior_podium) else np.nan
    n_prior_races = int(len(prior_driver))
    form_is_debut = int(n_prior_races == 0)

    values: dict[str, float | int | None] = {
        "n_entrants": n_entrants,
        "pit_lane_start": pit_lane_start,
        "grid_eff": grid_eff,
        "quali_pos": quali_pos,
        "quali_missing": quali_missing,
        "con_podium_rate_l5": con_podium_rate_l5,
        "con_avg_finish_l5": con_avg_finish_l5,
        "con_dnf_rate_l5": con_dnf_rate_l5,
        "con_mech_dnf_rate_l10": con_mech_dnf_rate_l10,
        "con_n_prior_races": con_n_prior_races,
        "drv_pts_before": drv_pts,
        "drv_pos_before": drv_pos,
        "drv_wins_before": drv_wins,
        "drv_pts_share_before": drv_share,
        "con_pts_before": con_pts if has_constructor_standings else np.nan,
        "con_pos_before": con_pos if has_constructor_standings else np.nan,
        "con_pts_share_before": con_share if has_constructor_standings else np.nan,
        "is_season_opener": int(round_value == 1),
        "form_podium_rate_3": form_podium_rate_3,
        "form_podium_rate_5": form_podium_rate_5,
        "form_podium_rate_10": form_podium_rate_10,
        "form_avg_finish_5": form_avg_finish_5,
        "form_classified_rate_5": form_classified_rate_5,
        "form_career_podium_rate": form_career_podium_rate,
        "n_prior_races": n_prior_races,
        "form_is_debut": form_is_debut,
    }

    # Use metadata's exact order and guard against missing/extra definitions.
    if set(values) != set(FEATURES):
        raise RuntimeError(
            f"Feature definition mismatch. Missing={set(FEATURES)-set(values)}, "
            f"extra={set(values)-set(FEATURES)}"
        )
    return {feature: values[feature] for feature in FEATURES}
