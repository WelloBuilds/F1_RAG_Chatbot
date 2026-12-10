"""Build Member 4 chat defaults and observed ranges from the exact M1 feature definitions.

Defaults are derived from the Milestone 1 TRAIN split (year <= 2019).
Observed ranges are reported for both the training split and the complete historical
modeling table so the UI can enforce data-justified limits without silently using
arbitrary constants.

Run:
    F1_DATA=/path/to/f1/csvs python setup/build_feature_defaults.py

Outputs:
    config/feature_defaults.json
    config/feature_schema.json   (adds x-training-default / observed range metadata)
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("F1_DATA", ROOT))
SCHEMA_PATH = ROOT / "config" / "feature_schema.json"
OUT_PATH = ROOT / "config" / "feature_defaults.json"


def read(name: str) -> pd.DataFrame:
    p = DATA / f"{name}.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing required CSV: {p}")
    return pd.read_csv(p, na_values=[r"\N"], keep_default_na=True, low_memory=False)


def numeric(df: pd.DataFrame, cols: list[str]) -> None:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")


EXACT_STATUS = {
    "Retired": "ambiguous", "Puncture": "ambiguous", "Tyre": "ambiguous",
    "Wheel": "ambiguous", "Wheel nut": "ambiguous", "Damage": "ambiguous",
    "Debris": "ambiguous", "Front wing": "ambiguous", "Rear wing": "ambiguous",
    "Broken wing": "ambiguous", "Undertray": "ambiguous", "Driver Seat": "ambiguous",
    "Seat": "ambiguous", "Out of fuel": "non_mechanical", "Driver unwell": "non_mechanical",
    "Illness": "non_mechanical", "Safety concerns": "non_mechanical", "Safety": "non_mechanical",
}
NONMECH = re.compile(r"collision|accident|spun off|crash|disqualif|exclu|withdr|illness|unwell|safety|did not|driver|fatal", re.I)
MECH = re.compile(
    r"engine|gearbox|transmission|clutch|hydraulic|brake|power unit|power loss|electrical|electronic|suspension|"
    r"overheat|\boil|fuel|turbo|water|exhaust|drive ?shaft|differential|radiator|mechanical|battery|\bers\b|"
    r"energy recovery|throttle|technical|vibration|steering|cooling|pneumatic|drivetrain|ignition|spark|halfshaft|"
    r"axle|alternator|magneto|injection|supercharger|distributor|cv joint|wheel bearing|heat shield|track rod|misfire",
    re.I,
)


def classify_status(v):
    if pd.isna(v):
        return "unmapped"
    v = str(v).strip()
    if v == "Finished" or v.startswith("+"):
        return "finished"
    if v in EXACT_STATUS:
        return EXACT_STATUS[v]
    if NONMECH.search(v):
        return "non_mechanical"
    if MECH.search(v):
        return "mechanical"
    return "unmapped"


def build_feature_table() -> pd.DataFrame:
    results, races, circuits, status, qualifying = [read(x) for x in ["results", "races", "circuits", "status", "qualifying"]]
    driver_standings, constructor_standings = read("driver_standings"), read("constructor_standings")

    for df, cols in [
        (results, ["resultId", "raceId", "driverId", "constructorId", "grid", "positionOrder", "statusId"]),
        (races, ["raceId", "year", "round", "circuitId"]),
        (circuits, ["circuitId"]),
        (status, ["statusId"]),
        (qualifying, ["qualifyId", "raceId", "driverId", "position"]),
        (driver_standings, ["raceId", "driverId", "points", "position", "wins"]),
        (constructor_standings, ["raceId", "constructorId", "points", "position", "wins"]),
    ]:
        numeric(df, cols)
    races["date"] = pd.to_datetime(races["date"], errors="coerce")

    res = results.sort_values("resultId").drop_duplicates(["raceId", "driverId"], keep="first").copy()
    q = (qualifying.sort_values(["raceId", "driverId", "qualifyId"])
         .drop_duplicates(["raceId", "driverId"], keep="first")
         .rename(columns={"position": "quali_pos"})[["raceId", "driverId", "quali_pos"]])
    base = (res
            .merge(races[["raceId", "year", "round", "circuitId", "date", "name"]], on="raceId", how="left")
            .merge(circuits[["circuitId", "name"]].rename(columns={"name": "circuit_name"}), on="circuitId", how="left")
            .merge(status[["statusId", "status"]].rename(columns={"status": "status_text"}), on="statusId", how="left")
            .merge(q, on=["raceId", "driverId"], how="left"))

    pt = base["positionText"].astype("string").fillna("")
    base = base[~pt.isin(["F", "W"])].copy()
    indy = base["circuit_name"].astype("string").str.contains("Indianapolis", case=False, na=False)
    base = base[~(indy & (base["year"] <= 1960))].copy()
    base["podium"] = base["positionOrder"].le(3).fillna(False).astype(int)
    st = base["status_text"].astype("string").fillna("")
    base["finished"] = st.eq("Finished") | st.str.startswith("+", na=False)
    base["dnf"] = (~base["finished"]).astype(int)
    base["classified"] = base["positionText"].astype("string").fillna("").str.fullmatch(r"\d+").fillna(False).astype(int)
    base = base.sort_values(["date", "round", "raceId", "driverId"]).reset_index(drop=True)

    # Grid + qualifying
    base["n_entrants"] = base.groupby("raceId")["driverId"].transform("nunique").astype(int)
    grid = pd.to_numeric(base["grid"], errors="coerce")
    base["pit_lane_start"] = (grid.eq(0) & grid.notna()).astype(int)
    base["grid_eff"] = grid.where(grid > 0, base["n_entrants"] + 1)
    base["quali_pos"] = pd.to_numeric(base["quali_pos"], errors="coerce")
    base["quali_missing"] = base["quali_pos"].isna().astype(int)

    # Constructor form: aggregate cars -> constructor/race; shift first, then rolling windows.
    base["mech"] = base["status_text"].map(classify_status).eq("mechanical").astype(int)
    per_race = (base.groupby(["constructorId", "raceId"], as_index=False)
                .agg(date=("date", "first"), round=("round", "first"), podium=("podium", "mean"),
                     finish=("positionOrder", "mean"), dnf=("dnf", "mean"), mech=("mech", "mean"))
                .sort_values(["constructorId", "date", "round", "raceId"], kind="mergesort"))
    cg = per_race.groupby("constructorId", sort=False)
    for src, out, window in [
        ("podium", "con_podium_rate_l5", 5), ("finish", "con_avg_finish_l5", 5),
        ("dnf", "con_dnf_rate_l5", 5), ("mech", "con_mech_dnf_rate_l10", 10),
    ]:
        shifted = cg[src].shift(1)
        per_race[out] = shifted.groupby(per_race["constructorId"]).transform(lambda s: s.rolling(window, min_periods=1).mean())
    per_race["con_n_prior_races"] = cg.cumcount()
    base = base.merge(
        per_race[["constructorId", "raceId", "con_podium_rate_l5", "con_avg_finish_l5", "con_dnf_rate_l5",
                  "con_mech_dnf_rate_l10", "con_n_prior_races"]],
        on=["constructorId", "raceId"], how="left",
    )

    # Driver form: shift before every rolling/expanding calculation.
    base = base.sort_values(["driverId", "date", "round", "raceId"], kind="mergesort")
    dg = base.groupby("driverId", sort=False)
    p_podium = dg["podium"].shift(1).astype(float)
    p_pos = dg["positionOrder"].shift(1).astype(float)
    p_cls = dg["classified"].shift(1).astype(float)
    for w in (3, 5, 10):
        base[f"form_podium_rate_{w}"] = p_podium.groupby(base["driverId"]).transform(lambda s: s.rolling(w, min_periods=1).mean())
    base["form_avg_finish_5"] = p_pos.groupby(base["driverId"]).transform(lambda s: s.rolling(5, min_periods=1).mean())
    base["form_classified_rate_5"] = p_cls.groupby(base["driverId"]).transform(lambda s: s.rolling(5, min_periods=1).mean())
    base["form_career_podium_rate"] = p_podium.groupby(base["driverId"]).transform(lambda s: s.expanding(min_periods=1).mean())
    base["n_prior_races"] = dg.cumcount()
    base["form_is_debut"] = (base["n_prior_races"] == 0).astype(int)

    # Standings strictly before target round.
    race_order = races[["raceId", "year", "round"]].dropna().copy()
    ds = driver_standings.merge(race_order, on="raceId", how="left").sort_values(["driverId", "year", "round", "raceId"])
    cs = constructor_standings.merge(race_order, on="raceId", how="left").sort_values(["constructorId", "year", "round", "raceId"])
    dmap = {(int(k1), int(k2)): df[["round", "points", "position", "wins"]].dropna(subset=["round"]).sort_values("round")
            for (k1, k2), df in ds.groupby(["driverId", "year"], dropna=True)}
    cmap = {(int(k1), int(k2)): df[["round", "points", "position", "wins"]].dropna(subset=["round"]).sort_values("round")
            for (k1, k2), df in cs.groupby(["constructorId", "year"], dropna=True)}
    dleader = {int(y): {int(r): float(v) for r, v in df.groupby("round")["points"].max().items()} for y, df in ds.groupby("year")}
    cleader = {int(y): {int(r): float(v) for r, v in df.groupby("round")["points"].max().items()} for y, df in cs.groupby("year")}

    def prev_values(table_map, entity, year, rnd, leaders):
        df = table_map.get((int(entity), int(year)))
        if df is None:
            points, position, wins = 0.0, np.nan, 0.0
        else:
            prior = df[df["round"] < rnd]
            if prior.empty:
                points, position, wins = 0.0, np.nan, 0.0
            else:
                row = prior.iloc[-1]
                points = float(row["points"]) if pd.notna(row["points"]) else 0.0
                position = float(row["position"]) if pd.notna(row["position"]) else np.nan
                wins = float(row["wins"]) if pd.notna(row["wins"]) else 0.0
        lm = leaders.get(int(year), {})
        prior_rounds = [r for r in lm if r < rnd]
        leader = float(lm[max(prior_rounds)]) if prior_rounds else 0.0
        share = points / leader if leader > 0 else 0.0
        return points, position, wins, share

    dvals = [prev_values(dmap, d, y, r, dleader) for d, y, r in zip(base.driverId, base.year, base["round"])]
    base[["drv_pts_before", "drv_pos_before", "drv_wins_before", "drv_pts_share_before"]] = pd.DataFrame(dvals, index=base.index)
    cvals = [prev_values(cmap, c, y, r, cleader) for c, y, r in zip(base.constructorId, base.year, base["round"])]
    tmp = pd.DataFrame(cvals, index=base.index, columns=["con_pts_before", "con_pos_before", "_con_wins", "con_pts_share_before"])
    for c in ["con_pts_before", "con_pos_before", "con_pts_share_before"]:
        base[c] = tmp[c]
    base.loc[base["year"] < 1958, ["con_pts_before", "con_pos_before", "con_pts_share_before"]] = np.nan
    base["is_season_opener"] = (base["round"] == 1).astype(int)
    return base.sort_values(["date", "round", "raceId", "driverId"]).reset_index(drop=True)


def json_number(value):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    return float(value)


def main():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    features = list(schema["x-feature-order"])
    table = build_feature_table()
    missing = [f for f in features if f not in table.columns]
    if missing:
        raise RuntimeError(f"Feature reconstruction is incomplete: {missing}")

    train = table[table["year"] <= 2019].copy()
    binary = {"pit_lane_start", "quali_missing", "is_season_opener", "form_is_debut"}
    integers = {"n_entrants", "grid_eff", "quali_pos", "con_n_prior_races", "drv_pos_before", "drv_wins_before", "con_pos_before", "n_prior_races"} | binary

    records = {}
    for f in features:
        tr = pd.to_numeric(train[f], errors="coerce").dropna()
        full = pd.to_numeric(table[f], errors="coerce").dropna()
        if tr.empty:
            raise RuntimeError(f"No non-missing training values for {f}")
        if f in binary:
            default = int(tr.mode().iloc[0])
        elif f in integers:
            default = int(round(float(tr.median())))
        else:
            default = float(tr.median())
        records[f] = {
            "default": default,
            "training_min": json_number(tr.min()),
            "training_max": json_number(tr.max()),
            "historical_min": json_number(full.min()),
            "historical_max": json_number(full.max()),
            "training_non_missing": int(len(tr)),
            "training_missing_rate": round(float(1 - train[f].notna().mean()), 6),
        }

        prop = schema["properties"][f]
        prop["x-training-default"] = default
        prop["x-training-observed-min"] = records[f]["training_min"]
        prop["x-training-observed-max"] = records[f]["training_max"]
        prop["x-historical-observed-min"] = records[f]["historical_min"]
        prop["x-historical-observed-max"] = records[f]["historical_max"]
        # For features with no semantic maximum, enforce the complete historical
        # modeling range so known historical/held-out cases remain valid.
        if "maximum" not in prop and records[f]["historical_max"] is not None:
            prop["maximum"] = records[f]["historical_max"]
            prop["x-maximum-source"] = "complete historical M1 modeling table"
        if "minimum" not in prop and records[f]["historical_min"] is not None:
            prop["minimum"] = records[f]["historical_min"]
            prop["x-minimum-source"] = "complete historical M1 modeling table"

    # Make linked defaults internally consistent. Qualifying is structurally
    # missing in most pre-2020 training rows, so when the training missingness
    # rate is at least 50% we use the semantically valid pair
    # (quali_missing=1, quali_pos=None) instead of combining two independent
    # marginal defaults that contradict each other.
    if records["quali_pos"]["training_missing_rate"] >= 0.5:
        records["quali_pos"]["default"] = None
        records["quali_missing"]["default"] = 1
        schema["properties"]["quali_pos"]["x-training-default"] = None
        schema["properties"]["quali_missing"]["x-training-default"] = 1
    else:
        records["quali_missing"]["default"] = 0
        schema["properties"]["quali_missing"]["x-training-default"] = 0

    # Keep the debut flag aligned with the count default.
    debut_default = int(records["n_prior_races"]["default"] == 0)
    records["form_is_debut"]["default"] = debut_default
    schema["properties"]["form_is_debut"]["x-training-default"] = debut_default

    payload = {
        "source": "Milestone 1 leakage-safe feature table",
        "default_split": "training rows with year <= 2019",
        "range_policy": "semantic bounds where defined; otherwise complete historical modeling-table min/max",
        "training_rows": int(len(train)),
        "historical_rows": int(len(table)),
        "features": records,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    SCHEMA_PATH.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    print(f"Updated {SCHEMA_PATH}")
    print(f"Training rows: {len(train)} | historical rows: {len(table)} | features: {len(features)}")


if __name__ == "__main__":
    main()
